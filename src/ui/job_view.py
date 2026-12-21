"""Job page (``/jobs/{id}``): live progress and the results.

While the job runs, a per-client task follows ``Engine.subscribe``: the
force coefficients go into an ECharts line chart (Cd and Cl are both
dimensionless, so they share one axis, as in ``plot_convergence``), and the
latest velocity field is rendered with matplotlib at most every 0.5 s. Once
the job is done, the result tabs reuse the ``src.visualization`` plots.
"""

from __future__ import annotations

import asyncio
import copy
import io
import json
import tempfile
import weakref
import zipfile
from collections.abc import Awaitable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nicegui import background_tasks, ui

from src.engine import LiveState, LiveUpdate
from src.engine.engine import ERROR_FILE
from src.engine.worker import RESULT_DIR
from src.physics.case import derive
from src.physics.coupling import CouplingResult
from src.ui import forms, render
from src.ui.jobs_view import status_badge
from src.ui.widgets import re_badge
from src.visualization import (
    plot_flow,
    plot_overview,
    plot_snapshots,
    plot_structure,
    save_report,
    style,
)
from src.visualization.structure import QUANTITIES

if TYPE_CHECKING:
    from src.engine import Engine
    from src.ui.app import AppState

BODY_DASHES = ("solid", "dashed", "dotted", "dashDot")


def chart_options(state: LiveState) -> dict[str, Any]:
    """Builds the ECharts options of the coefficient chart.

    Colour follows the coefficient (Cd: series 1, Cl: series 2); bodies are
    told apart by the line dash and named in the legend.

    Args:
        state: The live state.

    Returns:
        ECharts options.
    """
    series = []
    for k, (name, values) in enumerate(state.coefficients.items()):
        for key, color in (("cd", style.SERIES[0]), ("cl", style.SERIES[1])):
            series.append(
                {
                    "name": f"{name} {key.capitalize()}",
                    "type": "line",
                    "showSymbol": False,
                    "lineStyle": {
                        "width": 2,
                        "color": color,
                        "type": BODY_DASHES[k % len(BODY_DASHES)],
                    },
                    "itemStyle": {"color": color},
                    "data": [
                        list(p) for p in zip(state.steps, values[key], strict=True)
                    ],
                }
            )
    averaging = next(
        (s for s, p in zip(state.steps, state.phases, strict=True) if p == "averaging"),
        None,
    )
    if series and averaging is not None:
        series[0]["markArea"] = {
            "silent": True,
            "itemStyle": {"color": "rgba(0,0,0,0.05)"},
            "label": {"color": style.INK_SECONDARY},
            "data": [[{"name": "averaging", "xAxis": averaging}, {"xAxis": "max"}]],
        }
    return {
        "animation": False,
        "grid": {"left": 50, "right": 20, "top": 40, "bottom": 40},
        "legend": {"top": 0, "textStyle": {"color": style.INK}},
        "tooltip": {"trigger": "axis", "valueFormatter": None},
        "xAxis": {
            "type": "value",
            "name": "LBM step",
            "nameLocation": "middle",
            "nameGap": 25,
            "axisLine": {"lineStyle": {"color": style.AXIS}},
            "axisLabel": {"color": style.INK_SECONDARY},
            "splitLine": {"show": False},
        },
        "yAxis": {
            "type": "value",
            "name": "coefficient [-]",
            "axisLabel": {"color": style.INK_SECONDARY},
            "splitLine": {"lineStyle": {"color": style.GRID}},
            "scale": True,
        },
        "series": series,
    }


def status_line(update: LiveUpdate | None, record: Any) -> str:
    """Formats the phase, step and runtime of a job.

    Args:
        update: The latest live update, if any.
        record: The job record.

    Returns:
        A short text.
    """
    phase = (update.phase if update else None) or record.phase or "-"
    step = update.step if update else record.step
    runtime = "" if record.runtime is None else f" · {record.runtime:.0f} s"
    converged = " · steady" if (update and update.converged) else ""
    return f"{phase.replace('_', ' ')} · step {step:,}{converged}{runtime}"


async def build(state: AppState, job_id: str) -> None:
    """Builds the job page.

    Args:
        state: The shared app state.
        job_id: The job id.
    """
    engine = state.require_engine()
    try:
        record = engine.get(job_id)
    except KeyError:
        ui.label(f"No job {job_id}.").classes("text-negative")
        ui.link("Back to the jobs", "/jobs")
        return
    try:
        case = engine.case(job_id)
        setup = derive(case)
    except (OSError, ValueError) as exc:
        ui.label(f"Cannot read the case of job {job_id}: {exc}").classes(
            "text-negative"
        )
        ui.link("Back to the jobs", "/jobs")
        return
    # a private copy: the engine applies every update to its own live state
    live = copy.deepcopy(engine.snapshot(job_id))
    view: dict[str, Any] = {
        "update": live.latest,
        "u": live.u,
        "chart_dirty": False,
        "field_dirty": live.u is not None,
        "rendering": False,
        "mask": None,
    }

    with ui.column().classes("w-full max-w-6xl mx-auto"):
        with ui.row().classes("items-center w-full"):
            ui.label(f"{record.name}").classes("text-xl")
            ui.label(job_id).classes("text-gray-500")
            badge_slot = ui.row()
            note = forms.re_override_note(setup.re_simulated, setup.re_physical)
            if note:
                re_badge(note).mark("re-override")
            ui.space()
            actions = ui.row()
        info = ui.label().classes("text-gray-600").mark("job-info")
        error_box = ui.column().classes("w-full")
        live_box = ui.column().classes("w-full")
        results_box = ui.column().classes("w-full")

    def draw_header() -> None:
        rec = engine.get(job_id)
        badge_slot.clear()
        with badge_slot:
            status_badge(rec.status)
        info.set_text(status_line(view["update"], rec))
        actions.clear()
        with actions:
            if not rec.terminal:
                ui.button("Cancel", icon="stop", on_click=cancel).props("outline")
            else:
                ui.button("Run again", icon="replay", on_click=resubmit).props("flat")
            ui.button("Edit case", icon="edit", on_click=edit).props("flat")

    async def cancel() -> None:
        await engine.cancel(job_id)

    async def resubmit() -> None:
        job = await engine.resubmit(job_id)
        ui.navigate.to(f"/jobs/{job.id}")

    def edit() -> None:
        from src.ui.state import CaseDraft

        state.draft = CaseDraft.from_case(case)
        ui.navigate.to("/")

    # --- live section -------------------------------------------------------
    with live_box:
        ui.label("Force coefficients").classes("text-lg")
        chart = ui.echart(chart_options(live)).classes("w-full h-72").mark("chart")
        with ui.row().classes("items-center"):
            ui.label("Flow field").classes("text-lg")
            quantity = ui.toggle(
                {"speed": "speed", "vorticity": "vorticity"}, value="speed"
            ).mark("field-quantity")
            field_step = ui.label().classes("text-gray-500")
        field_image = (
            ui.image()
            .props("no-transition no-spinner")
            .classes("w-full border rounded")
            .mark("field")
        )

    def mark_field() -> None:
        view["field_dirty"] = view["u"] is not None

    quantity.on_value_change(mark_field)

    async def flush() -> None:
        if view["chart_dirty"]:
            view["chart_dirty"] = False
            chart.options.update(chart_options(live))
            chart.update()
        if view["field_dirty"] and not view["rendering"]:
            view["field_dirty"], view["rendering"] = False, True
            try:
                if view["mask"] is None:
                    view["mask"] = await asyncio.to_thread(
                        render.solid_mask, case, setup
                    )
                field_image.set_source(
                    await render.arender_axes(
                        render.draw_live_field,
                        view["u"],
                        setup,
                        quantity.value,
                        view["mask"],
                        figsize=(10, 10 * setup.ny / setup.nx + 0.8),
                    )
                )
                if live.field_step is not None:
                    field_step.set_text(f"step {live.field_step:,}")
            finally:
                view["rendering"] = False

    def apply(update: LiveUpdate, replay: bool) -> None:
        if not replay:
            live.apply(update)
        view["update"] = update
        if update.index >= 0:
            view["chart_dirty"] = True
        if update.u is not None:
            view["u"] = update.u
            view["field_dirty"] = True

    async def follow() -> None:
        first = True
        async for update in engine.subscribe(job_id):
            apply(update, replay=first)  # the first update repeats the snapshot
            first = False
            draw_header()
            if update.terminal:
                break
        draw_header()
        await show_results()

    # --- results ------------------------------------------------------------
    async def show_results() -> None:
        rec = engine.get(job_id)
        error_box.clear()
        if rec.status == "failed":
            with error_box:
                with ui.row().classes("items-center text-negative no-wrap"):
                    ui.icon("error")
                    ui.label(rec.error or "failed").mark("job-error")
                trace = engine.job_dir(job_id) / ERROR_FILE
                if trace.exists():
                    with ui.expansion("Traceback").classes("w-full"):
                        ui.code(trace.read_text(), language="text").classes("w-full")
        if rec.status != "done":
            return
        results_box.clear()
        # the store is loop-thread only: load the files directly in the thread
        try:
            result = await asyncio.to_thread(
                CouplingResult.load, engine.job_dir(job_id) / RESULT_DIR
            )
        except (OSError, ValueError, KeyError) as exc:
            with results_box:
                ui.label(f"Cannot load the result: {exc}").classes("text-negative")
            return
        with results_box:
            results_tabs(result, engine, job_id)

    draw_header()
    ui.timer(0.5, flush)  # also redraws the field when the quantity changes
    if record.terminal:
        await flush()
        await show_results()
        return
    task = background_tasks.create(follow(), name=f"follow-{job_id}")
    ui.context.client.on_delete(task.cancel)


def results_tabs(result: CouplingResult, engine: Engine, job_id: str) -> None:
    """Builds the result tabs of a finished job.

    Args:
        result: The coupled result.
        engine: The engine (for the job directory).
        job_id: The job id.
    """
    directory = engine.job_dir(job_id) / RESULT_DIR
    names = _body_names(directory, result)
    dx = result.lbm["dx"]
    ui.label("Results").classes("text-lg mt-4")
    with ui.tabs().classes("w-full") as tabs:
        overview_tab = ui.tab("Overview")
        flow_tab = ui.tab("Flow")
        structure_tab = ui.tab("Structure")
        snapshot_tab = ui.tab("Snapshots")
        download_tab = ui.tab("Downloads")
    with ui.tab_panels(tabs, value=overview_tab).classes("w-full"):
        with ui.tab_panel(overview_tab):
            overview = (
                ui.image()
                .props("no-transition no-spinner")
                .classes("w-full")
                .mark("overview")
            )
            background_tasks.create(
                _set(overview, render.arender_figure(plot_overview, result))
            )
        with ui.tab_panel(flow_tab):
            with ui.row().classes("items-center"):
                flow_q = ui.toggle(["speed", "vorticity", "pressure"], value="speed")
                which = ui.toggle({"mean": "mean", "final": "final"}, value="mean")
                lines = ui.checkbox("streamlines", value=True)
            flow_img = (
                ui.image()
                .props("no-transition no-spinner")
                .classes("w-full")
                .mark("flow")
            )

            async def draw_flow() -> None:
                await _set(
                    flow_img,
                    render.arender_axes(
                        plot_flow,
                        result,
                        flow_q.value,
                        which.value,
                        lines.value,
                        figsize=(10, 10 * result.u.shape[2] / result.u.shape[1] + 0.8),
                    ),
                )

            for w in (flow_q, which, lines):
                w.on_value_change(draw_flow)
            background_tasks.create(draw_flow())
        with ui.tab_panel(structure_tab):
            with ui.row().classes("items-center"):
                body = ui.select(names, value=next(iter(names)), label="Body")
                quantity = ui.select(
                    {k: q.label for k, q in QUANTITIES.items()},
                    value="von_mises",
                    label="Quantity",
                ).classes("w-48")
                envelope = ui.checkbox("envelope (peak)")
                deformed = ui.checkbox("deformed", value=True)
            structure_img = (
                ui.image()
                .props("no-transition no-spinner")
                .classes("w-full max-w-3xl")
                .mark("structure")
            )

            async def draw_structure() -> None:
                b = result.bodies[body.value]
                q = quantity.value
                env = envelope.value and QUANTITIES[q].envelope is not None
                await _set(
                    structure_img,
                    render.arender_axes(
                        plot_structure,
                        b,
                        dx,
                        q,
                        env,
                        deformed.value,
                        loads=not env,
                        figsize=(7, 6),
                    ),
                )

            for w in (body, quantity, envelope, deformed):
                w.on_value_change(draw_structure)
            background_tasks.create(draw_structure())
        with ui.tab_panel(snapshot_tab):
            snap_body = ui.select(names, value=next(iter(names)), label="Body")
            snap_img = (
                ui.image()
                .props("no-transition no-spinner")
                .classes("w-full max-w-4xl")
                .mark("snapshots")
            )

            def build_snapshots(body_id: int) -> Any:
                from matplotlib.figure import Figure

                fig = Figure(figsize=(10, 3.6), layout="constrained")
                axes = fig.subplots(1, 2)
                plot_snapshots(tuple(axes), result.bodies[body_id])
                return fig

            async def draw_snapshots() -> None:
                await _set(
                    snap_img, render.arender_figure(build_snapshots, snap_body.value)
                )

            snap_body.on_value_change(draw_snapshots)
            background_tasks.create(draw_snapshots())
        with ui.tab_panel(download_tab):
            with ui.row():
                for name in ("case.json", "summary.json", "lattice.json"):
                    path = directory / name
                    if path.exists():
                        ui.button(
                            name,
                            icon="download",
                            on_click=lambda p=path: ui.download.file(p),
                        ).props("flat")

                async def download_report() -> None:
                    data = await asyncio.to_thread(_report_zip, directory)
                    ui.download.content(data, f"{job_id}-report.zip", "application/zip")

                ui.button(
                    "Report (PNG zip)", icon="archive", on_click=download_report
                ).props("flat")


_GENERATIONS: weakref.WeakKeyDictionary[ui.image, int] = weakref.WeakKeyDictionary()


async def _set(image: ui.image, source: Awaitable[str]) -> None:
    """Awaits a rendered data URL and shows it unless a newer render started.

    Renders share one lock that is not FIFO, so an older render can finish
    after a newer one; its result is dropped.

    Args:
        image: Target image.
        source: The pending render.
    """
    generation = _GENERATIONS.get(image, 0) + 1
    _GENERATIONS[image] = generation
    url = await source
    if _GENERATIONS.get(image) == generation:
        image.set_source(url)


def _body_names(directory: Path, result: CouplingResult) -> dict[int, str]:
    """Maps the result's body ids to the case's body names."""
    path = directory / "lattice.json"
    names = {i: f"body {i}" for i in result.bodies}
    if path.exists():
        ids = json.loads(path.read_text()).get("body_ids", {})
        names.update({int(i): n for n, i in ids.items() if int(i) in result.bodies})
    return names


def _report_zip(directory: Path) -> bytes:
    """Renders the report PNGs and zips them."""
    with tempfile.TemporaryDirectory() as tmp:
        with render._LOCK:  # noqa: SLF001 - share the matplotlib lock
            paths = save_report(directory, out_dir=tmp)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in paths:
                zf.write(path, Path(path).name)
        return buffer.getvalue()


__all__ = ["build", "chart_options", "results_tabs", "status_line"]
