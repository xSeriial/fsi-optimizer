"""NiceGUI application: pages, shared state and the engine lifecycle.

``create_app`` registers the pages and creates one ``Engine`` when the server
starts (inside NiceGUI's event loop) and closes it on shutdown, which marks
running jobs ``interrupted``. The app is meant for one local user, so the
editor draft is shared by all browser tabs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from nicegui import app, ui

from src.engine import DEFAULT_ROOT, Engine
from src.ui.state import CaseDraft

TITLE = "FSI optimizer"


@dataclass
class AppState:
    """State shared by the pages.

    Attributes:
        root: Job root of the engine.
        workers: Maximum concurrent jobs.
        engine: The engine (set on startup).
        draft: The case being edited.
    """

    root: Path = DEFAULT_ROOT
    workers: int = 1
    engine: Engine | None = None
    draft: CaseDraft = field(default_factory=CaseDraft.example)

    def require_engine(self) -> Engine:
        """Returns the engine.

        Returns:
            The running engine.

        Raises:
            RuntimeError: If the app has not started.
        """
        if self.engine is None:
            raise RuntimeError("the engine is not running")
        return self.engine


def header(active: str) -> None:
    """Draws the shared page header with the navigation.

    Args:
        active: ``"editor"`` or ``"jobs"``.
    """
    with ui.header().classes("items-center bg-white text-black shadow-sm"):
        ui.label(TITLE).classes("text-lg font-medium mr-6")
        for key, label, path in (("editor", "Editor", "/"), ("jobs", "Jobs", "/jobs")):
            link = ui.link(label, path).classes("no-underline px-2")
            link.classes("font-bold text-primary" if key == active else "text-black")


def create_app(root: str | Path = DEFAULT_ROOT, workers: int = 1) -> AppState:
    """Registers the pages and the engine lifecycle.

    Args:
        root: Job root of the engine.
        workers: Maximum concurrent jobs.

    Returns:
        The shared state (its engine is set once the server starts).
    """
    from src.ui import editor, job_view, jobs_view

    state = AppState(Path(root), workers)

    async def start() -> None:
        state.engine = Engine(state.root, max_workers=state.workers)
        await state.engine.__aenter__()

    async def stop() -> None:
        if state.engine is not None:
            await state.engine.close()

    app.on_startup(start)
    app.on_shutdown(stop)

    @ui.page("/", title=TITLE)
    async def editor_page() -> None:
        header("editor")
        await editor.build(state)

    @ui.page("/jobs", title=f"Jobs · {TITLE}")
    async def jobs_page() -> None:
        header("jobs")
        jobs_view.build(state)

    @ui.page("/jobs/{job_id}", title=f"Job · {TITLE}")
    async def job_page(job_id: str) -> None:
        header("jobs")
        await job_view.build(state, job_id)

    return state
