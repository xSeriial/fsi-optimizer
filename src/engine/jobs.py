"""Persistent job records in a SQLite database.

Each job is a row in ``jobs.sqlite`` next to the job directories
(``<root>/<job id>/``). The store is used from one thread (the engine's
event loop); it does not hold results or fields, only the metadata needed to
list, filter and resume work.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args

JobStatus = Literal["queued", "running", "done", "failed", "cancelled", "interrupted"]
JOB_STATUSES: tuple[str, ...] = get_args(JobStatus)
TERMINAL: frozenset[str] = frozenset({"done", "failed", "cancelled", "interrupted"})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    created REAL NOT NULL,
    started REAL,
    finished REAL,
    phase TEXT,
    step INTEGER NOT NULL DEFAULT 0,
    converged INTEGER NOT NULL DEFAULT 0,
    coefficients TEXT NOT NULL DEFAULT '{}',
    error TEXT
)
"""


@dataclass
class JobRecord:
    """Metadata of one job.

    Attributes:
        id: Job id (also the job directory name).
        name: Case name.
        status: ``queued``, ``running``, ``done``, ``failed``, ``cancelled``
            or ``interrupted``.
        created: Submission time (Unix seconds).
        started: Start time of the worker, if started.
        finished: End time, if finished.
        phase: Latest coupling phase reported by the worker.
        step: Latest LBM step.
        converged: Whether the flow reached the steady state.
        coefficients: Latest ``{body name: [cd, cl]}``.
        error: Error message of a failed job.
    """

    id: str
    name: str
    status: JobStatus = "queued"
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    phase: str | None = None
    step: int = 0
    converged: bool = False
    coefficients: dict[str, list[float]] = field(default_factory=dict)
    error: str | None = None

    @property
    def terminal(self) -> bool:
        """Whether the job has ended (successfully or not)."""
        return self.status in TERMINAL

    @property
    def runtime(self) -> float | None:
        """Returns the run time in s, up to now for a running job."""
        if self.started is None:
            return None
        return (self.finished or time.time()) - self.started

    def to_dict(self) -> dict[str, Any]:
        """Serialises the record.

        Returns:
            JSON-compatible dictionary including ``runtime``.
        """
        return {**asdict(self), "runtime": self.runtime}


class JobStore:
    """SQLite-backed table of ``JobRecord`` rows.

    Attributes:
        path: Database file.
    """

    def __init__(self, path: str | Path) -> None:
        """Opens (and creates) the database.

        Args:
            path: Database file; parent directories are created.
        """
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(_SCHEMA)

    def close(self) -> None:
        """Closes the database connection."""
        self._db.close()

    @staticmethod
    def _from_row(row: sqlite3.Row) -> JobRecord:
        data = dict(row)
        data["converged"] = bool(data["converged"])
        data["coefficients"] = json.loads(data["coefficients"])
        return JobRecord(**data)

    def add(self, record: JobRecord) -> None:
        """Inserts a new job.

        Args:
            record: The job.

        Raises:
            ValueError: If the id already exists.
        """
        data = asdict(record)
        data["coefficients"] = json.dumps(data["coefficients"])
        data["converged"] = int(data["converged"])
        cols = ", ".join(data)
        marks = ", ".join(f":{k}" for k in data)
        try:
            self._db.execute(f"INSERT INTO jobs ({cols}) VALUES ({marks})", data)
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"job {record.id!r} already exists") from exc

    def update(self, job_id: str, **changes: Any) -> JobRecord:
        """Changes fields of a job.

        Args:
            job_id: The job id.
            **changes: ``JobRecord`` fields to set.

        Returns:
            The updated record.

        Raises:
            KeyError: If the job does not exist.
            ValueError: If a field or status is unknown.
        """
        known = set(JobRecord.__dataclass_fields__) - {"id"}
        if set(changes) - known:
            raise ValueError(f"unknown job fields {sorted(set(changes) - known)}")
        if "status" in changes and changes["status"] not in JOB_STATUSES:
            raise ValueError(f"unknown job status {changes['status']!r}")
        if "coefficients" in changes:
            changes["coefficients"] = json.dumps(changes["coefficients"])
        if "converged" in changes:
            changes["converged"] = int(changes["converged"])
        if changes:
            sets = ", ".join(f"{k} = :{k}" for k in changes)
            cur = self._db.execute(
                f"UPDATE jobs SET {sets} WHERE id = :id", {**changes, "id": job_id}
            )
            if cur.rowcount == 0:
                raise KeyError(job_id)
        return self.get(job_id)

    def get(self, job_id: str) -> JobRecord:
        """Reads one job.

        Args:
            job_id: The job id.

        Returns:
            The record.

        Raises:
            KeyError: If the job does not exist.
        """
        row = self._db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return self._from_row(row)

    def list(
        self, status: str | None = None, limit: int | None = None
    ) -> list[JobRecord]:
        """Lists jobs, newest first.

        Args:
            status: Only jobs with this status.
            limit: Maximum number of jobs.

        Returns:
            The records.
        """
        sql, args = "SELECT * FROM jobs", []
        if status is not None:
            sql += " WHERE status = ?"
            args.append(status)
        sql += " ORDER BY created DESC, rowid DESC"
        if limit is not None:
            sql += " LIMIT ?"
            args.append(int(limit))
        return [self._from_row(r) for r in self._db.execute(sql, args)]

    def delete(self, job_id: str) -> None:
        """Removes a job row.

        Args:
            job_id: The job id.

        Raises:
            KeyError: If the job does not exist.
        """
        if self._db.execute("DELETE FROM jobs WHERE id = ?", (job_id,)).rowcount == 0:
            raise KeyError(job_id)

    def mark_interrupted(self) -> list[str]:
        """Marks jobs left queued or running by a previous engine.

        Returns:
            Ids of the jobs that were marked ``interrupted``.
        """
        ids = [
            r["id"]
            for r in self._db.execute(
                "SELECT id FROM jobs WHERE status IN ('queued', 'running')"
            )
        ]
        now = time.time()
        for job_id in ids:
            self.update(
                job_id,
                status="interrupted",
                finished=now,
                error="engine stopped before the job finished",
            )
        return ids
