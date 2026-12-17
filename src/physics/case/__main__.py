"""Command line: check or run a case file.

``poetry run python -m src.physics.case CASE.json [--check] [--out DIR]
[--max-steps N] [--report]``. ``--check`` only derives and builds the case
and prints the lattice set-up; otherwise the case runs and the result is saved
to ``--out`` (default ``data/cases/<name>``), optionally with the plots.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.physics.case.runner import build_case, run_case
from src.physics.case.spec import CaseSpec

DATA = Path(__file__).resolve().parents[3] / "data" / "cases"


def main(argv: list[str] | None = None) -> int:
    """Runs the command line interface.

    Args:
        argv: Arguments; ``sys.argv[1:]`` if ``None``.

    Returns:
        The exit code (0 on success, 2 for an invalid case).
    """
    parser = argparse.ArgumentParser(prog="python -m src.physics.case")
    parser.add_argument("case", type=Path, help="case JSON file")
    parser.add_argument("--check", action="store_true", help="validate only")
    parser.add_argument("--out", type=Path, help="output directory")
    parser.add_argument("--max-steps", type=int, help="override spin-up cap")
    parser.add_argument("--report", action="store_true", help="also save plots")
    args = parser.parse_args(argv)
    try:
        case = CaseSpec.load(args.case)
        build = build_case(case)
        if not build.coupler.structures:
            raise ValueError("give at least one body a structure to run the case")
    except (OSError, ValueError) as exc:
        print(f"invalid case: {exc}", file=sys.stderr)
        return 2
    print(build.setup.summary())
    if args.check:
        return 0
    out = args.out or DATA / case.name
    run_case(case, out=out, progress=True, max_steps=args.max_steps)
    if args.report:
        from src.visualization import save_report

        save_report(out)
    print(f"saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
