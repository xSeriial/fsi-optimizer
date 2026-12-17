"""Jobs page (``/jobs``): all jobs with status and actions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from nicegui import ui

from src.engine import JobRecord
from src.ui.state import CaseDraft

if TYPE_CHECKING:
    from src.ui.app import AppState

STATUS_COLORS = {
    "queued": "grey",
    "running": "primary",
    "done": "positive",
    "failed": "negative",
    "cancelled": "warning",
    "interrupted": "warning",
}
STATUS_ICONS = {
    "queued": "schedule",
    "running": "sync",
    "done": "check_circle",
    "failed": "error",
    "cancelled": "block",
    "interrupted": "pause_circle",
}


def status_badge(status: str) -> ui.badge:
    """Creates a status badge with an icon (status is never colour alone).

    Args:
        status: Job status.

    Returns:
        The badge.
    """
    badge = ui.badge(color=STATUS_COLORS.get(status, "grey")).classes("px-2 py-1")
    with badge:
        ui.icon(STATUS_ICONS.get(status, "help")).classes("mr-1")
        ui.label(status)
    return badge.mark(f"status-{status}")


def coefficient_text(record: JobRecord) -> str:
    """Formats the latest coefficients of a job.

    Args:
        record: The job record.

    Returns:
        E.g. ``"pin: Cd 6.05, Cl 0.008"``; empty without coefficients.
    """
    return "; ".join(
        f"{name}: Cd {cd:.3f}, Cl {cl:.3f}"
        for name, (cd, cl) in record.coefficients.items()
    )


def build(state: AppState) -> None:
    """Builds the jobs page.

    Args:
        state: The shared app state.
    """
    engine = state.require_engine()

    async def cancel(job_id: str) -> None:
        await engine.cancel(job_id)
        jobs.refresh()

    async def resubmit(job_id: str) -> None:
        job = await engine.resubmit(job_id)
        ui.navigate.to(f"/jobs/{job.id}")

    def delete(job_id: str) -> None:
        try:
            engine.delete(job_id)
        except (KeyError, ValueError) as exc:  # e.g. it started meanwhile
            ui.notify(str(exc), type="warning")
        jobs.refresh()

    def edit(job_id: str) -> None:
        state.draft = CaseDraft.from_case(engine.case(job_id))
        ui.navigate.to("/")

    @ui.refreshable
    def jobs() -> None:
        records = engine.list()
        if not records:
            ui.label("No jobs yet: define a case in the editor and press Run.")
            return
        with ui.grid(columns="auto auto auto auto auto 1fr auto").classes(
            "w-full items-center gap-x-6 gap-y-2"
        ):
            for title in ("Job", "Case", "Status", "Step", "Runtime", "Latest", ""):
                ui.label(title).classes("text-gray-600 text-sm")
            for r in records:
                ui.link(r.id, f"/jobs/{r.id}").mark(f"job-{r.id}")
                ui.label(r.name)
                status_badge(r.status)
                ui.label(f"{r.step:,}")
                ui.label("" if r.runtime is None else f"{r.runtime:.0f} s")
                ui.label(coefficient_text(r)).classes("text-sm")
                with ui.row().classes("gap-0 no-wrap"):
                    if not r.terminal:
                        ui.button(icon="stop", on_click=lambda j=r.id: cancel(j)).props(
                            "flat round dense"
                        ).tooltip("Cancel")
                    else:
                        ui.button(
                            icon="replay", on_click=lambda j=r.id: resubmit(j)
                        ).props("flat round dense").tooltip("Run again")
                        ui.button(
                            icon="delete", on_click=lambda j=r.id: delete(j)
                        ).props("flat round dense").tooltip("Delete")
                    ui.button(icon="edit", on_click=lambda j=r.id: edit(j)).props(
                        "flat round dense"
                    ).tooltip("Edit case")

    with ui.column().classes("w-full max-w-6xl mx-auto"):
        ui.label("Jobs").classes("text-xl")
        jobs()
    ui.timer(2.0, jobs.refresh)
