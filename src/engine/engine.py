"""Asynchronous job engine for case runs with live results.

``Engine`` runs every submitted ``CaseSpec`` in its own process (see
``src.engine.worker``), at most ``max_workers`` at a time; further jobs wait
in a FIFO queue. The asyncio API is meant for the UI, the MCP server and
agents::

    async with Engine("data/jobs") as engine:
        job = await engine.submit(case)
        async for update in engine.subscribe(job.id):
            print(update.phase, update.step, update.coefficients)
        result = engine.result(job.id)

Job metadata lives in ``<root>/jobs.sqlite``; each job has a directory
``<root>/<job id>/`` with ``case.json``, the live files and, when done, the
``CouplingResult`` in ``result/``. Jobs left queued or running by a previous
engine are marked ``interrupted`` on start-up and can be resubmitted.

All methods must be called from the event loop thread.
"""

from __future__ import annotations

import asyncio
import fcntl
import multiprocessing as mp
import shutil
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from src.engine.jobs import JobRecord, JobStore
from src.engine.live import LiveState, LiveUpdate
from src.engine.worker import RESULT_DIR, run_job
from src.physics.case import CaseSpec, derive
from src.physics.coupling import CouplingResult

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "jobs"
ERROR_FILE = "error.txt"
LOCK_FILE = "engine.lock"


def _acquire_lock(path: Path) -> Any:
    """Takes the exclusive engine lock of a job root.

    Args:
        path: The lock file.

    Returns:
        The open lock file (keep it open to hold the lock).

    Raises:
        RuntimeError: If another engine holds the lock.
    """
    handle = path.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(f"another engine is using {path.parent}") from exc
    return handle


@dataclass
class _Run:
    """A running job process."""

    process: Any
    receiver: Any
    reader: threading.Thread


def new_job_id() -> str:
    """Creates a sortable, file-name-safe job id.

    Returns:
        ``YYYYmmdd-HHMMSS-<6 hex>``.
    """
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


class Engine:
    """Runs case jobs in worker processes and streams their live results.

    Attributes:
        root: Directory of the job store and the job directories.
        max_workers: Maximum number of jobs running at once.
        field_every: Velocity field on every ``field_every``-th progress event.
        threads_per_job: Numba threads per job (``None``: numba's default).
        save_interval: Minimum seconds between live-file writes of a job.
        subscriber_buffer: Updates buffered per subscriber; the oldest are
            dropped when a subscriber falls behind.
        store: The job store.
        interrupted: Ids of jobs marked ``interrupted`` at start-up.
    """

    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        max_workers: int = 1,
        field_every: int = 10,
        threads_per_job: int | None = None,
        save_interval: float = 1.0,
        subscriber_buffer: int = 256,
        start_method: str = "spawn",
    ) -> None:
        """Opens the job store and recovers from a previous engine.

        Args:
            root: Directory of the job store and the job directories.
            max_workers: Maximum number of jobs running at once.
            field_every: Velocity field on every ``field_every``-th event.
            threads_per_job: Numba threads per job.
            save_interval: Minimum seconds between live-file writes.
            subscriber_buffer: Updates buffered per subscriber.
            start_method: ``multiprocessing`` start method (``spawn`` is safe
                with numba's thread pools).

        Raises:
            ValueError: If a count is not positive.
            RuntimeError: If another engine uses the same root.
        """
        if max_workers < 1 or field_every < 0 or subscriber_buffer < 1:
            raise ValueError("need max_workers >= 1, field_every >= 0, buffer >= 1")
        self.root = Path(root)
        self.max_workers = max_workers
        self.field_every = field_every
        self.threads_per_job = threads_per_job
        self.save_interval = save_interval
        self.subscriber_buffer = subscriber_buffer
        self._ctx = mp.get_context(start_method)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = _acquire_lock(self.root / LOCK_FILE)
        try:
            self.store = JobStore(self.root / "jobs.sqlite")
            self.interrupted = self.store.mark_interrupted()
        except BaseException:
            self._lock.close()
            raise
        self._pending: deque[str] = deque()
        self._active: dict[str, _Run] = {}
        self._live: dict[str, LiveState] = {}
        self._last_save: dict[str, float] = {}
        self._subscribers: dict[str, set[asyncio.Queue]] = {}
        self._finished: dict[str, asyncio.Event] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._closing = False
        self._stopping: dict[str, asyncio.Future] = {}

    # --- context manager ----------------------------------------------------
    async def __aenter__(self) -> Engine:
        """Binds the engine to the running loop.

        Returns:
            The engine.
        """
        self._loop = asyncio.get_running_loop()
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Closes the engine.

        Args:
            *exc: Exception information (ignored).
        """
        await self.close()

    # --- queries ------------------------------------------------------------
    def job_dir(self, job_id: str) -> Path:
        """Returns the directory of a job.

        Args:
            job_id: The job id.

        Returns:
            ``<root>/<job id>``.
        """
        return self.root / job_id

    def get(self, job_id: str) -> JobRecord:
        """Reads a job record.

        Args:
            job_id: The job id.

        Returns:
            The record.

        Raises:
            KeyError: If the job does not exist.
        """
        return self.store.get(job_id)

    def list(self, status: str | None = None, limit: int | None = None) -> list:
        """Lists jobs, newest first.

        Args:
            status: Only jobs with this status.
            limit: Maximum number of jobs.

        Returns:
            ``JobRecord`` list.
        """
        return self.store.list(status, limit)

    def case(self, job_id: str) -> CaseSpec:
        """Reads the case of a job.

        Args:
            job_id: The job id.

        Returns:
            The case.
        """
        return CaseSpec.load(self.job_dir(job_id) / "case.json")

    def snapshot(self, job_id: str) -> LiveState:
        """Returns the live state: coefficient history and latest field.

        Args:
            job_id: The job id.

        Returns:
            The in-memory state of an active job, or the saved one.

        Raises:
            KeyError: If the job does not exist.
        """
        self.store.get(job_id)
        if job_id in self._live:
            return self._live[job_id]
        return LiveState.load(self.job_dir(job_id), job_id)

    def result(self, job_id: str) -> CouplingResult:
        """Loads the result of a finished job.

        Args:
            job_id: The job id.

        Returns:
            The coupled result.

        Raises:
            KeyError: If the job does not exist.
            ValueError: If the job is not ``done``.
        """
        record = self.store.get(job_id)
        if record.status != "done":
            raise ValueError(f"job {job_id} is {record.status}, not done")
        return CouplingResult.load(self.job_dir(job_id) / RESULT_DIR)

    # --- commands -----------------------------------------------------------
    async def submit(self, case: CaseSpec | dict[str, Any]) -> JobRecord:
        """Validates a case and queues it.

        Args:
            case: The case or its dictionary.

        Returns:
            The new job record (``queued`` or already ``running``).

        Raises:
            RuntimeError: If the engine is closed.
            ValueError: If the case is invalid or has no structure.
        """
        self._bind()
        if self._closed or self._closing:
            raise RuntimeError("engine is closed")
        if isinstance(case, dict):
            case = CaseSpec.from_dict(case)
        derive(case)
        if all(b.structure is None for b in case.bodies):
            raise ValueError("give at least one body a structure to run the case")
        record = JobRecord(id=new_job_id(), name=case.name)
        case.save(self.job_dir(record.id) / "case.json")
        self.store.add(record)
        self._finished[record.id] = asyncio.Event()
        self._live[record.id] = LiveState(record.id)
        self._pending.append(record.id)
        self._schedule()
        return self.store.get(record.id)

    async def resubmit(self, job_id: str) -> JobRecord:
        """Submits the case of an earlier job again as a new job.

        Args:
            job_id: The earlier job.

        Returns:
            The new job record.
        """
        return await self.submit(self.case(job_id))

    async def cancel(self, job_id: str) -> JobRecord:
        """Cancels a queued or running job.

        Args:
            job_id: The job id.

        Returns:
            The record; unchanged if the job had already ended.

        Raises:
            KeyError: If the job does not exist.
        """
        record = self.store.get(job_id)
        if record.terminal:
            return record
        final = await self._stop(job_id, "cancelled", None)
        return final if final is not None else self.store.get(job_id)

    async def wait(self, job_id: str, timeout: float | None = None) -> JobRecord:
        """Waits until a job has ended.

        Args:
            job_id: The job id.
            timeout: Maximum seconds to wait.

        Returns:
            The final record.

        Raises:
            KeyError: If the job does not exist.
            TimeoutError: If the timeout expires.
        """
        record = self.store.get(job_id)
        if record.terminal:
            return record
        event = self._finished.get(job_id)
        if event is None:  # ended between the check and here
            return self.store.get(job_id)
        await asyncio.wait_for(event.wait(), timeout)
        return self.store.get(job_id)

    async def subscribe(self, job_id: str) -> AsyncIterator[LiveUpdate]:
        """Streams the live updates of a job.

        The first update is the current state (with the latest field), so a
        late subscriber can draw at once; the stream ends with the terminal
        update.

        Args:
            job_id: The job id.

        Yields:
            ``LiveUpdate`` objects.

        Raises:
            KeyError: If the job does not exist.
        """
        record = self.store.get(job_id)
        state = self.snapshot(job_id)
        base = state.latest or LiveUpdate(job_id, record.status)
        initial = replace(base, status=record.status, u=state.u, error=record.error)
        if record.terminal:
            yield initial
            return
        queue: asyncio.Queue = asyncio.Queue(self.subscriber_buffer)
        subs = self._subscribers.setdefault(job_id, set())
        subs.add(queue)
        try:
            yield initial
            while True:
                update = await queue.get()
                yield update
                if update.terminal:
                    return
        finally:
            subs.discard(queue)

    def delete(self, job_id: str) -> None:
        """Removes an ended job and its directory.

        Args:
            job_id: The job id.

        Raises:
            KeyError: If the job does not exist.
            ValueError: If the job has not ended.
        """
        if not self.store.get(job_id).terminal:
            raise ValueError("cancel the job before deleting it")
        shutil.rmtree(self.job_dir(job_id), ignore_errors=True)
        self.store.delete(job_id)
        self._live.pop(job_id, None)

    async def close(self) -> None:
        """Stops all jobs (marked ``interrupted``) and closes the store."""
        if self._closed:
            return
        self._closing = True
        for job_id in [*self._pending, *self._active]:
            await self._stop(job_id, "interrupted", "engine closed")
        # stops started by cancel() calls
        await asyncio.gather(*self._stopping.values(), return_exceptions=True)
        self._closed = True
        self.store.close()
        self._lock.close()

    # --- internals ----------------------------------------------------------
    def _bind(self) -> None:
        """Remembers the running event loop for the reader threads."""
        if self._loop is None:
            self._loop = asyncio.get_running_loop()

    def _schedule(self) -> None:
        """Starts queued jobs while workers are free."""
        while self._pending and len(self._active) < self.max_workers:
            self._start(self._pending.popleft())

    def _start(self, job_id: str) -> None:
        """Starts the worker process and reader thread of a job."""
        try:
            case = self.case(job_id).to_dict()
            receiver, sender = self._ctx.Pipe(duplex=False)
            process = self._ctx.Process(
                target=run_job,
                args=(
                    str(self.job_dir(job_id)),
                    case,
                    sender,
                    self.field_every,
                    self.threads_per_job,
                ),
                name=f"fsi-job-{job_id}",
                daemon=True,
            )
            process.start()
            sender.close()  # the reader sees EOF once the worker is gone
        except Exception as exc:  # noqa: BLE001 - any start failure fails the job
            self._finish(job_id, "failed", f"could not start the worker: {exc}")
            return
        reader = threading.Thread(
            target=self._read, args=(job_id, process, receiver), daemon=True
        )
        self._active[job_id] = _Run(process, receiver, reader)
        record = self.store.update(job_id, status="running", started=time.time())
        self._publish(job_id, LiveUpdate(job_id, record.status))
        reader.start()

    def _read(self, job_id: str, process: Any, receiver: Any) -> None:
        """Forwards worker messages to the loop (reader thread).

        Each message is handled on the loop before the next one is read, so a
        busy loop throttles the worker through the pipe instead of piling up
        fields in memory. A worker that dies, even mid-message, closes the
        pipe and is reported as ``("exit", exitcode)``.
        """
        loop = self._loop
        assert loop is not None
        try:
            while True:
                try:
                    message = receiver.recv()
                except EOFError, OSError:
                    process.join(timeout=5.0)
                    message = ("exit", process.exitcode)
                future = asyncio.run_coroutine_threadsafe(
                    self._deliver(job_id, message), loop
                )
                while True:
                    try:
                        future.result(timeout=0.5)
                        break
                    except TimeoutError:
                        if loop.is_closed():
                            future.cancel()
                            return
                if message[0] in ("done", "error", "exit"):
                    return
        except RuntimeError:  # loop closed
            return
        finally:
            receiver.close()
            _reap(process, timeout=10.0)

    async def _deliver(self, job_id: str, message: tuple[str, Any]) -> None:
        """Handles a forwarded worker message on the loop."""
        self._handle(job_id, message)

    def _handle(self, job_id: str, message: tuple[str, Any]) -> None:
        """Processes one worker message on the loop thread."""
        if self._closed or job_id not in self._active:
            return  # cancelled or closed meanwhile
        kind, payload = message
        if kind == "progress":
            update = LiveUpdate(
                job_id,
                "running",
                phase=payload["phase"],
                step=payload["step"],
                index=payload["index"],
                converged=payload["converged"],
                coefficients=payload["coefficients"],
                u=payload["u"],
            )
            self.store.update(
                job_id,
                phase=update.phase,
                step=update.step,
                converged=update.converged,
                coefficients={k: list(v) for k, v in update.coefficients.items()},
            )
            self._publish(job_id, update)
        elif kind == "done":
            self._finish(job_id, "done", None)
        elif kind == "error":
            (self.job_dir(job_id) / ERROR_FILE).write_text(payload["traceback"])
            self._finish(job_id, "failed", payload["message"])
        elif kind == "exit":
            self._finish(job_id, "failed", f"worker exited with code {payload}")

    def _publish(self, job_id: str, update: LiveUpdate, force: bool = False) -> None:
        """Folds an update into the live state, saves it and fans it out."""
        state = self._live.setdefault(job_id, LiveState(job_id))
        previous = state.latest
        state.apply(update)
        now = time.monotonic()
        phase_change = previous is None or previous.phase != update.phase
        if (
            force
            or phase_change
            or now - self._last_save.get(job_id, -1e9) >= self.save_interval
        ):
            if self.job_dir(job_id).exists():
                state.save(self.job_dir(job_id))
            self._last_save[job_id] = now
        for queue in self._subscribers.get(job_id, ()):
            if queue.full():
                queue.get_nowait()  # drop the oldest
            queue.put_nowait(update)

    def _finish(self, job_id: str, status: str, error: str | None) -> JobRecord:
        """Ends a job once: record, final update, wake waiters, start the next."""
        run = self._active.pop(job_id, None)
        if job_id in self._pending:
            self._pending.remove(job_id)
        current = self.store.get(job_id)
        if current.terminal:
            return current
        if run is not None and status != "done" and run.process.is_alive():
            run.process.terminate()  # the reader thread reaps it
        record = self.store.update(
            job_id, status=status, finished=time.time(), error=error
        )
        state = self._live.get(job_id)
        last = state.latest if state is not None and state.latest else None
        final = (
            replace(last, status=status, error=error, u=None, index=-1)
            if last is not None
            else LiveUpdate(job_id, status, error=error)
        )
        final = replace(final, time=time.time(), step=record.step)
        self._publish(job_id, final, force=True)
        self._live.pop(job_id, None)
        self._last_save.pop(job_id, None)
        self._subscribers.pop(job_id, None)
        event = self._finished.pop(job_id, None)
        if event is not None:
            event.set()
        if not (self._closed or self._closing):
            self._schedule()
        return record

    async def _stop(
        self, job_id: str, status: str, error: str | None
    ) -> JobRecord | None:
        """Stops a queued or running job with the given terminal status.

        Concurrent calls for the same job share one stop; the first status
        wins.
        """
        task = self._stopping.get(job_id)
        if task is None:
            if job_id not in self._active and job_id not in self._pending:
                return None  # already ended
            task = asyncio.ensure_future(self._stop_now(job_id, status, error))
            self._stopping[job_id] = task
        return await asyncio.shield(task)

    async def _stop_now(self, job_id: str, status: str, error: str | None) -> JobRecord:
        """Terminates and reaps a job's worker, then finishes the job."""
        try:
            return await self._terminate(job_id, status, error)
        finally:
            self._stopping.pop(job_id, None)

    async def _terminate(
        self, job_id: str, status: str, error: str | None
    ) -> JobRecord:
        """Terminates and reaps a job's worker, then finishes the job."""
        run = self._active.pop(job_id, None)  # its reader's messages are ignored
        if run is not None:
            run.process.terminate()
            await asyncio.get_running_loop().run_in_executor(
                None, _reap, run.process, 5.0
            )
        return self._finish(job_id, status, error)


def _reap(process: Any, timeout: float) -> None:
    """Joins a worker process, killing it if it does not exit in time.

    Args:
        process: The process.
        timeout: Seconds to wait before and after the kill.
    """
    process.join(timeout)
    if process.is_alive():
        process.kill()
        process.join(timeout)
