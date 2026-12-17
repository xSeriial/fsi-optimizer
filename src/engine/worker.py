"""Job worker: runs one case in a child process.

``run_job`` is the target of the job process. It builds the case, runs the
coupling and saves the result in ``<job dir>/result``. Progress goes back to
the engine over a ``multiprocessing`` queue as plain picklable tuples:

* ``("started", {"lattice": ..., "body_ids": ...})``
* ``("progress", {"phase", "step", "index", "converged", "coefficients",
  "u"})`` with ``coefficients`` keyed by body name and ``u`` as float32 or
  ``None``;
* ``("done", {"steps", "converged", "bodies"})`` once the result is saved;
* ``("error", message)`` if anything raised.
"""

from __future__ import annotations

import traceback
import warnings
from pathlib import Path
from typing import Any

from src.physics.case import CaseSpec, build_case, save_case_files
from src.physics.coupling import ProgressEvent

RESULT_DIR = "result"


def _send(queue: Any, kind: str, payload: Any) -> None:
    queue.put((kind, payload))


def run_job(
    job_dir: str,
    case_data: dict[str, Any],
    queue: Any,
    field_every: int = 10,
    threads: int | None = None,
) -> None:
    """Runs a case and reports progress (child-process entry point).

    Args:
        job_dir: The job directory; the result goes to ``<job_dir>/result``.
        case_data: ``CaseSpec.to_dict`` output.
        queue: ``multiprocessing`` queue for the messages to the engine.
        field_every: Attach the velocity field to every ``field_every``-th
            progress event (0: never).
        threads: Numba thread count for this job; ``None`` keeps the default.
    """
    try:
        if threads is not None:
            import numba

            numba.set_num_threads(threads)
        case = CaseSpec.from_dict(case_data)
        build = build_case(case)
        if not build.coupler.structures:
            raise ValueError("give at least one body a structure to run the case")
        out = Path(job_dir) / RESULT_DIR
        save_case_files(build, out)
        names = {i: name for name, i in build.body_ids.items()}
        _send(
            queue,
            "started",
            {"lattice": build.setup.to_dict(), "body_ids": build.body_ids},
        )

        def on_progress(event: ProgressEvent) -> None:
            _send(
                queue,
                "progress",
                {
                    "phase": event.phase,
                    "step": event.step,
                    "index": event.index,
                    "converged": event.converged,
                    "coefficients": {
                        names[i]: (float(cd), float(cl))
                        for i, (cd, cl) in event.coefficients.items()
                    },
                    "u": None if event.u is None else event.u.astype("float32"),
                },
            )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            result = build.coupler.run(on_progress=on_progress, field_every=field_every)
        result.save(out)
        _send(
            queue,
            "done",
            {
                "steps": result.steps,
                "converged": result.converged,
                "bodies": {
                    names[i]: {"cd": b.cd, "cl": b.cl} for i, b in result.bodies.items()
                },
                "warnings": [str(w.message) for w in caught],
            },
        )
    except BaseException as exc:  # noqa: BLE001 - report everything to the engine
        message = f"{type(exc).__name__}: {exc}"
        _send(queue, "error", {"message": message, "traceback": traceback.format_exc()})
