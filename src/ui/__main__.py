"""Starts the web app: ``poetry run python -m src.ui``.

Options: ``--root`` (job directory, default ``data/jobs``), ``--host``
(default ``127.0.0.1``), ``--port`` (default 8080), ``--workers`` (jobs run
at once, default 1), ``--show`` (open a browser tab).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from nicegui import ui

from src.engine import DEFAULT_ROOT
from src.ui.app import TITLE, create_app


def main(argv: list[str] | None = None) -> None:
    """Parses the options and runs the server (blocks).

    Args:
        argv: Arguments; ``sys.argv[1:]`` if ``None``.
    """
    parser = argparse.ArgumentParser(prog="python -m src.ui")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--show", action="store_true", help="open a browser tab")
    args = parser.parse_args(argv)
    create_app(args.root, args.workers)
    ui.run(
        title=TITLE,
        host=args.host,
        port=args.port,
        reload=False,
        show=args.show,
        show_welcome_message=True,
    )


if __name__ == "__main__":  # spawned engine workers must not start a server
    main()
