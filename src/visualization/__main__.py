"""Command line: render the report of a saved coupling result.

Usage: ``poetry run python -m src.visualization <result_dir> [--animate]``.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")

from src.physics.coupling import CouplingResult  # noqa: E402
from src.visualization.report import save_report  # noqa: E402
from src.visualization.snapshots import animate_snapshots  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    """Parses arguments and writes the figures.

    Args:
        argv: Command-line arguments (``sys.argv[1:]`` if ``None``).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", help="directory written by CouplingResult.save")
    parser.add_argument("--out", help="output directory (default: result_dir)")
    parser.add_argument("--body", type=int, default=None, help="body id")
    parser.add_argument("--formats", default="png", help="comma list, e.g. png,svg")
    parser.add_argument("--animate", action="store_true", help="also write a GIF")
    args = parser.parse_args(argv)

    out = args.out or args.result_dir
    paths = save_report(args.result_dir, out, args.formats.split(","),
                        body_id=args.body)  # fmt: skip
    if args.animate:
        result = CouplingResult.load(args.result_dir)
        paths.append(animate_snapshots(result, f"{out}/snapshots.gif", args.body))
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
