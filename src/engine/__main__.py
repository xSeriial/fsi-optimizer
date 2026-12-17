"""Command line for the job engine.

* ``run CASE.json [--report] [--live PNG]``: submit a case and follow it
  until it ends (Ctrl-C cancels it);
* ``list [--status S]``: list the jobs;
* ``show JOB``: print a job record and its latest coefficients;
* ``delete JOB``: remove an ended job.

All commands take ``--root`` (default ``data/jobs``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from src.engine.engine import DEFAULT_ROOT, Engine
from src.engine.jobs import JobStore
from src.engine.worker import RESULT_DIR
from src.physics.case import CaseSpec


def _format_coefficients(coefficients: dict) -> str:
    """Formats ``{name: (cd, cl)}`` for a progress line."""
    return "  ".join(
        f"{name}: Cd {cd:.4f} Cl {cl:.4f}" for name, (cd, cl) in coefficients.items()
    )


async def _run(args: argparse.Namespace) -> int:
    case = CaseSpec.load(args.case)
    async with Engine(args.root, threads_per_job=args.threads) as engine:
        job = await engine.submit(case)
        print(f"job {job.id} ({engine.job_dir(job.id)})")
        try:
            async for update in engine.subscribe(job.id):
                line = f"[{update.status}] {update.phase or '-'} step {update.step}"
                if update.coefficients:
                    line += "  " + _format_coefficients(update.coefficients)
                print(line, flush=True)
                if args.live and update.u is not None:
                    _save_live_png(engine, job.id, update.u, Path(args.live))
        except KeyboardInterrupt, asyncio.CancelledError:
            await engine.cancel(job.id)
            print("cancelled")
            return 130
        record = engine.get(job.id)
        if record.status != "done":
            print(f"job {record.status}: {record.error}", file=sys.stderr)
            return 1
        if args.report:
            from src.visualization import save_report

            save_report(engine.job_dir(job.id) / RESULT_DIR)
        print(f"result in {engine.job_dir(job.id) / RESULT_DIR}")
        return 0


def _save_live_png(engine: Engine, job_id: str, u, path: Path) -> None:
    """Draws the latest speed field of a job to a PNG."""
    import matplotlib.pyplot as plt
    import numpy as np

    lattice = json.loads(
        (engine.job_dir(job_id) / RESULT_DIR / "lattice.json").read_text()
    )
    dx = lattice["dx"]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    speed = np.hypot(u[0], u[1]).T * engine.case(job_id).inflow.velocity
    speed /= lattice["u_lattice"]
    extent = (0, u.shape[1] * dx, 0, u.shape[2] * dx)
    im = ax.imshow(speed, origin="lower", extent=extent, cmap="Blues")
    fig.colorbar(im, ax=ax, label="|u| [m/s]")
    ax.set(xlabel="x [m]", ylabel="y [m]")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _store(root: Path) -> JobStore:
    """Opens the job store read-only in spirit: no recovery, no lock."""
    return JobStore(root / "jobs.sqlite")


def _list(args: argparse.Namespace) -> int:
    for r in _store(args.root).list(args.status, args.limit):
        runtime = "" if r.runtime is None else f"{r.runtime:7.1f} s"
        print(f"{r.id}  {r.status:<11} {r.name:<24} step {r.step:>7} {runtime}")
    return 0


def _show(args: argparse.Namespace) -> int:
    try:
        record = _store(args.root).get(args.job)
    except KeyError:
        print(f"no job {args.job}", file=sys.stderr)
        return 2
    print(json.dumps(record.to_dict(), indent=2))
    return 0


async def _adelete(args: argparse.Namespace) -> None:
    """Deletes a job with a properly closed engine."""
    async with Engine(args.root) as engine:
        engine.delete(args.job)


def _delete(args: argparse.Namespace) -> int:
    try:
        asyncio.run(_adelete(args))
    except (KeyError, ValueError, RuntimeError) as exc:
        print(f"cannot delete {args.job}: {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    """Runs the command line interface.

    Args:
        argv: Arguments; ``sys.argv[1:]`` if ``None``.

    Returns:
        The exit code.
    """
    parser = argparse.ArgumentParser(prog="python -m src.engine")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="submit a case and follow it")
    run.add_argument("case", type=Path)
    run.add_argument("--report", action="store_true", help="save plots at the end")
    run.add_argument("--live", help="PNG to overwrite with the live speed field")
    run.add_argument("--threads", type=int, help="numba threads for the job")
    ls = sub.add_parser("list", help="list jobs")
    ls.add_argument("--status")
    ls.add_argument("--limit", type=int)
    for name in ("show", "delete"):
        sub.add_parser(name).add_argument("job")
    args = parser.parse_args(argv)
    if args.command == "run":
        try:
            return asyncio.run(_run(args))
        except KeyboardInterrupt:  # the job was cancelled in _run
            print("cancelled", file=sys.stderr)
            return 130
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 3
        except (OSError, ValueError) as exc:
            print(f"invalid case: {exc}", file=sys.stderr)
            return 2
    return {"list": _list, "show": _show, "delete": _delete}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
