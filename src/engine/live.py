"""Live state of a job: the coefficient history and the latest flow field.

The engine turns every worker progress message into a ``LiveUpdate``, sends
it to the subscribers and folds it into the job's ``LiveState``. The state is
mirrored to the job directory (``live.json`` and ``live_field.npz``, written
atomically) so other processes, and a later engine, can read it.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

LIVE_JSON = "live.json"
LIVE_FIELD = "live_field.npz"


@dataclass
class LiveUpdate:
    """One live update of a job.

    Attributes:
        job_id: The job id.
        status: Job status after this update.
        phase: Coupling phase (``spin_up``, ``averaging``, ``structure``,
            ``done``), or ``None`` before the first progress event.
        step: LBM step.
        index: Running progress event number (-1 for status-only updates).
        converged: Whether the spin-up steady-state test has passed.
        coefficients: ``{body name: (cd, cl)}``.
        u: Velocity field (2, nx, ny) in lattice units (float32), if attached.
        error: Error message of a failed job.
        time: Wall-clock time of the update (Unix seconds).
    """

    job_id: str
    status: str
    phase: str | None = None
    step: int = 0
    index: int = -1
    converged: bool = False
    coefficients: dict[str, tuple[float, float]] = field(default_factory=dict)
    u: np.ndarray | None = field(default=None, repr=False)
    error: str | None = None
    time: float = field(default_factory=time.time)

    @property
    def terminal(self) -> bool:
        """Whether this update ends the job."""
        return self.status in ("done", "failed", "cancelled", "interrupted")

    def to_dict(self) -> dict[str, Any]:
        """Serialises the update without the field.

        Returns:
            JSON-compatible dictionary; ``has_field`` tells if ``u`` is set.
        """
        return {
            "job_id": self.job_id,
            "status": self.status,
            "phase": self.phase,
            "step": self.step,
            "index": self.index,
            "converged": self.converged,
            "coefficients": {k: list(v) for k, v in self.coefficients.items()},
            "has_field": self.u is not None,
            "error": self.error,
            "time": self.time,
        }


@dataclass
class LiveState:
    """Accumulated live data of one job.

    Attributes:
        job_id: The job id.
        steps: LBM step of every progress event.
        phases: Phase of every progress event.
        coefficients: ``{body name: {"cd": [...], "cl": [...]}}`` per event.
        latest: The latest update.
        u: The latest velocity field, if any.
        field_step: LBM step of ``u``.
    """

    job_id: str
    steps: list[int] = field(default_factory=list)
    phases: list[str] = field(default_factory=list)
    coefficients: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    latest: LiveUpdate | None = None
    u: np.ndarray | None = field(default=None, repr=False)
    field_step: int | None = None

    def apply(self, update: LiveUpdate) -> None:
        """Folds an update into the state.

        Args:
            update: The update; progress events (``index >= 0``) extend the
                history, status-only updates only replace ``latest``.
        """
        if update.index >= 0 and update.phase is not None:
            self.steps.append(update.step)
            self.phases.append(update.phase)
            for name, (cd, cl) in update.coefficients.items():
                series = self.coefficients.setdefault(name, {"cd": [], "cl": []})
                series["cd"].append(float(cd))
                series["cl"].append(float(cl))
        if update.u is not None:
            self.u = update.u
            self.field_step = update.step
        self.latest = update

    def to_dict(self) -> dict[str, Any]:
        """Serialises the state without the field.

        Returns:
            JSON-compatible dictionary.
        """
        return {
            "job_id": self.job_id,
            "steps": self.steps,
            "phases": self.phases,
            "coefficients": self.coefficients,
            "latest": None if self.latest is None else self.latest.to_dict(),
            "field_step": self.field_step,
        }

    def save(self, directory: str | Path, with_field: bool = True) -> None:
        """Writes ``live.json`` (and ``live_field.npz``) atomically.

        Args:
            directory: The job directory.
            with_field: Whether to (re)write the field file.
        """
        out = Path(directory)
        _atomic_write(out / LIVE_JSON, json.dumps(self.to_dict()).encode())
        if with_field and self.u is not None:
            tmp = out / f".{LIVE_FIELD}.tmp.npz"
            np.savez(tmp, u=self.u, step=np.int64(self.field_step or 0))
            os.replace(tmp, out / LIVE_FIELD)

    @staticmethod
    def load(directory: str | Path, job_id: str) -> LiveState:
        """Reads a saved state; missing files give an empty state.

        Args:
            directory: The job directory.
            job_id: The job id.

        Returns:
            The state (``latest.u`` is not restored).
        """
        out = Path(directory)
        state = LiveState(job_id)
        path = out / LIVE_JSON
        if path.exists():
            data = json.loads(path.read_text())
            state.steps = data["steps"]
            state.phases = data["phases"]
            state.coefficients = data["coefficients"]
            state.field_step = data["field_step"]
            if data["latest"] is not None:
                latest = dict(data["latest"])
                latest.pop("has_field")
                latest["coefficients"] = {
                    k: tuple(v) for k, v in latest["coefficients"].items()
                }
                state.latest = LiveUpdate(**latest)
        if (out / LIVE_FIELD).exists():
            with np.load(out / LIVE_FIELD) as data:
                state.u = data["u"]
                state.field_step = int(data["step"])
        return state


def _atomic_write(path: Path, data: bytes) -> None:
    """Writes a file through a temporary file and a rename.

    Args:
        path: Target file.
        data: Content.
    """
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
