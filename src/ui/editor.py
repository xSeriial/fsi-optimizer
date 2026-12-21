"""Case editor page (``/``).

The left column holds the forms, which write straight into the shared
``CaseDraft``; the right column shows the preview, the derived lattice and the
validation messages. Every change sets a dirty flag; a timer revalidates and
redraws at most every 0.25 s, rendering off the event loop.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from nicegui import events, ui

from src.physics.case import build_case
from src.ui import forms, preview, render
from src.ui.state import CaseDraft, Validation
from src.ui.widgets import help_icon, re_badge, with_help

if TYPE_CHECKING:
    from src.ui.app import AppState


def setter(target: Any, key: Any, changed: Callable[[], None]) -> Callable[[Any], None]:
    """Creates a callback that stores a value and marks the draft changed.

    Args:
        target: Dictionary or list to write into.
        key: Key or index.
        changed: Marks the draft as changed.

    Returns:
        ``f(value)``.
    """

    def store(value: Any) -> None:
        target[key] = value
        changed()

    return store


def value_setter(
    target: Any, key: Any, changed: Callable[[], None]
) -> Callable[[events.ValueChangeEventArguments], None]:
    """Like ``setter`` but for value-change events.

    Args:
        target: Dictionary or list to write into.
        key: Key or index.
        changed: Marks the draft as changed.

    Returns:
        ``f(event)``.
    """
    store = setter(target, key, changed)
    return lambda e: store(e.value)


def support_setter(
    support: dict[str, Any], key: str, changed: Callable[[], None]
) -> Callable[[Any], None]:
    """Creates a callback that stores a support field.

    Args:
        support: The support dictionary.
        key: Field key (``center_x``/``center_y`` map to ``center``).
        changed: Marks the draft as changed.

    Returns:
        ``f(value)``.
    """

    def store(value: Any) -> None:
        CaseDraft.set_support_value(support, key, value)
        changed()

    return store


def number_input(
    field: forms.Field,
    value: Any,
    on_set: Callable[[Any], None],
    marker: str | None = None,
) -> ui.number:
    """Creates a numeric input bound to a setter.

    Args:
        field: The field description.
        value: Current value.
        on_set: Called with the new value (``None`` when empty).
        marker: Test marker.

    Returns:
        The input.
    """
    widget = ui.number(
        field.title,
        value=value,
        min=field.minimum,
        step=field.step,
        on_change=lambda e: on_set(e.value),
    ).classes("w-40")
    if field.optional:
        widget.props("clearable")
    with_help(widget, field.help)
    if marker:
        widget.mark(marker)
    return widget


def section(title: str, icon: str, opened: bool = True) -> ui.expansion:
    """Creates a full-width form section.

    Args:
        title: Section title.
        icon: Material icon name.
        opened: Whether it starts expanded.

    Returns:
        The expansion (use as a context manager).
    """
    return ui.expansion(title, icon=icon, value=opened).classes("w-full")


async def build(state: AppState) -> None:
    """Builds the editor page.

    Args:
        state: The shared app state.
    """
    dirty = {"value": True, "busy": False}
    shown: dict[str, CaseDraft | None] = {"draft": None}  # draft the form edits
    validation: dict[str, Validation] = {"value": Validation()}

    def changed() -> None:
        dirty["value"] = True

    def draft() -> CaseDraft:
        return state.draft

    # --- left: forms --------------------------------------------------------
    @ui.refreshable
    def form() -> None:
        d = draft()
        shown["draft"] = d
        data = d.data
        with section("Case", "description"):
            ui.input(
                "Name",
                value=data.get("name", ""),
                on_change=value_setter(data, "name", changed),
            ).mark("case-name")
        with ui.expansion("Domain", icon="crop_landscape", value=True).classes(
            "w-full"
        ):
            domain = data.setdefault("domain", {})
            with ui.row():
                for key, label in (("length", "Length"), ("height", "Height")):
                    number_input(
                        forms.Field(key, label, "m", None, 0.0),
                        domain.get(key),
                        setter(domain, key, changed),
                        marker=f"domain-{key}",
                    )
        with ui.expansion("Fluid and inflow", icon="water", value=True).classes(
            "w-full"
        ):
            fluid_section(d, changed)
        with ui.expansion("Boundaries", icon="border_outer", value=True).classes(
            "w-full"
        ):
            boundary_section(d, changed)
        with section("Bodies", "category"):
            bodies_section(d, changed, form.refresh)
        with section("Numerics", "grid_on", opened=False):
            numerics_section(d, changed)

    # --- right: preview, summary, messages, toolbar -------------------------
    with ui.row().classes("w-full no-wrap items-start gap-6"):
        with ui.column().classes("w-1/2 min-w-[28rem]"):
            form()
        with ui.column().classes("w-1/2 sticky top-20"):
            with ui.row().classes("items-center gap-2"):
                examples = forms.example_cases()
                example = (
                    ui.select(
                        {k: k.replace("_", " ") for k in examples},
                        label="Example",
                        value=next(iter(examples), None),
                    )
                    .classes("w-56")
                    .mark("example")
                )

                def load_example() -> None:
                    state.draft = CaseDraft.example(example.value)
                    form.refresh()
                    changed()

                ui.button("Load", icon="file_open", on_click=load_example).props(
                    "flat"
                ).mark("load-example")

                async def on_upload(e: events.UploadEventArguments) -> None:
                    try:
                        state.draft = CaseDraft.load(await e.file.read())
                    except ValueError as exc:
                        ui.notify(f"Invalid case file: {exc}", type="negative")
                        return
                    finally:
                        upload.reset()
                    form.refresh()
                    changed()

                upload = (
                    ui.upload(auto_upload=True, on_upload=on_upload)
                    .props("accept=.json")
                    .classes("hidden")
                    .mark("upload")
                )
                ui.button(
                    "Upload",
                    icon="upload",
                    on_click=lambda: upload.run_method("pickFiles"),
                ).props("flat")
                ui.button(
                    "Download",
                    icon="download",
                    on_click=lambda: ui.download.content(
                        draft().to_json(), f"{draft().data.get('name') or 'case'}.json"
                    ),
                ).props("flat")
            image = (
                ui.image()
                .props("no-transition no-spinner")
                .classes("w-full border rounded")
                .mark("preview")
            )
            summary = ui.column().classes("w-full gap-0").mark("summary")
            messages = ui.column().classes("w-full gap-1").mark("messages")
            with ui.row().classes("items-center"):
                run_button = ui.button("Run", icon="play_arrow").mark("run")
                spinner = ui.spinner(size="md")
                spinner.visible = False

    def show(v: Validation) -> None:
        summary.clear()
        with summary:
            if v.setup is not None:
                for label, value in v.setup.rows():
                    with ui.row().classes("gap-2 items-center"):
                        with ui.row().classes("w-40 gap-1 items-center no-wrap"):
                            ui.label(label).classes("text-gray-600")
                            if label in forms.SUMMARY_HELP:
                                help_icon(forms.SUMMARY_HELP[label])
                        ui.label(value)
                note = forms.re_override_note(v.setup.re_simulated, v.setup.re_physical)
                if note:
                    re_badge(note).mark("re-override")
        messages.clear()
        with messages:
            for error in v.errors:
                with ui.row().classes("items-center gap-1 text-negative no-wrap"):
                    ui.icon("error")
                    ui.label(error).mark("error")
            for warning in v.warnings:
                with ui.row().classes("items-center gap-1 text-amber-800 no-wrap"):
                    ui.icon("warning")
                    ui.label(warning).mark("warning")
        run_button.set_enabled(v.ok)

    async def refresh() -> None:
        if shown["draft"] is not state.draft:  # another tab loaded a case
            form.refresh()
            dirty["value"] = True
        if not dirty["value"] or dirty["busy"]:
            return
        dirty["value"], dirty["busy"] = False, True
        try:
            v = draft().validate()
            validation["value"] = v
            show(v)
            image.set_source(
                await render.arender_axes(
                    preview.draw_case_preview,
                    copy.deepcopy(draft().data),  # edits continue meanwhile
                    v.setup,
                    figsize=preview.preview_size(draft().data),
                )
            )
        finally:
            dirty["busy"] = False

    async def run() -> None:
        v = draft().validate()
        if not v.ok or v.case is None:
            show(v)
            return
        if all(b.structure is None for b in v.case.bodies):
            ui.notify("Give at least one body a structure to run.", type="warning")
            return
        run_button.disable()
        spinner.visible = True
        try:
            await asyncio.to_thread(build_case, v.case)  # overlaps, supports
            job = await state.require_engine().submit(v.case)
        except (ValueError, RuntimeError) as exc:
            ui.notify(str(exc), type="negative", multi_line=True)
            v.errors.append(str(exc))
            show(v)
            return
        finally:
            spinner.visible = False
            run_button.set_enabled(validation["value"].ok)
        ui.navigate.to(f"/jobs/{job.id}")

    run_button.on_click(run)
    ui.timer(0.25, refresh)
    await refresh()


def fluid_section(d: CaseDraft, changed: Callable[[], None]) -> None:
    """Builds the fluid and inflow inputs.

    Args:
        d: The draft.
        changed: Marks the draft as changed.
    """
    data = d.data
    with ui.row():
        select = ui.select(forms.FLUID_OPTIONS, label="Fluid", value=d.fluid_choice())
        with_help(select.classes("w-72").mark("fluid"), forms.FLUID_HELP)
    custom = ui.row()

    def draw_custom() -> None:
        custom.clear()
        fluid = data.get("fluid")
        if d.fluid_choice() != "custom" or not isinstance(fluid, dict):
            return
        with custom:
            for key, label, unit in (
                ("density", "Density", "kg/m³"),
                ("kinematic_viscosity", "Kinematic viscosity", "m²/s"),
            ):
                number_input(
                    forms.Field(key, label, unit, None, 0.0),
                    fluid.get(key),
                    setter(fluid, key, changed),
                )

    def pick(e: events.ValueChangeEventArguments) -> None:
        d.set_fluid(e.value)
        draw_custom()
        changed()

    select.on_value_change(pick)
    draw_custom()
    inflow = data.setdefault("inflow", {})
    with ui.row():
        number_input(
            forms.Field(
                "velocity",
                "Inflow velocity",
                "m/s",
                None,
                0.0,
                help=forms.INFLOW_VELOCITY_HELP,
            ),
            inflow.get("velocity"),
            setter(inflow, "velocity", changed),
            marker="inflow-velocity",
        )
        with_help(
            ui.select(
                forms.INLET_OPTIONS,
                label="Profile",
                value=inflow.get("profile", "uniform"),
                on_change=value_setter(inflow, "profile", changed),
            )
            .classes("w-44")
            .mark("inflow-profile"),
            forms.PROFILE_HELP,
        )


def boundary_section(d: CaseDraft, changed: Callable[[], None]) -> None:
    """Builds the wall and outlet selects.

    Args:
        d: The draft.
        changed: Marks the draft as changed.
    """
    b = d.data.setdefault("boundaries", {})

    def set_value(key: str, value: str | None) -> None:
        b[key] = None if value == "auto" else value
        changed()

    with ui.row():
        for key, label in (("top", "Top wall"), ("bottom", "Bottom wall")):
            with_help(
                ui.select(
                    forms.WALL_OPTIONS,
                    label=label,
                    value=b.get(key, "free_slip"),
                    on_change=lambda e, k=key: set_value(k, e.value),
                )
                .classes("w-40")
                .mark(f"wall-{key}"),
                forms.WALL_HELP,
            )
        with_help(
            ui.select(
                forms.OUTLET_OPTIONS,
                label="Outlet",
                value=b.get("outlet") or "auto",
                on_change=lambda e: set_value("outlet", e.value),
            )
            .classes("w-44")
            .mark("outlet"),
            forms.OUTLET_HELP,
        )
    ui.label(
        "Periodic walls are set on both sides together; 'auto' uses a pressure "
        "outlet next to no-slip walls."
    ).classes("text-xs text-gray-500")


def bodies_section(
    d: CaseDraft, changed: Callable[[], None], refresh: Callable[[], None]
) -> None:
    """Builds one card per body plus the add button.

    Args:
        d: The draft.
        changed: Marks the draft as changed.
        refresh: Rebuilds the form after structural edits.
    """

    def structural(action: Callable[[], Any]) -> Callable[[], None]:
        def run() -> None:
            action()
            refresh()
            changed()

        return run

    for i, body in enumerate(d.bodies):
        with ui.card().classes("w-full").mark(f"body-{i}"):
            with ui.row().classes("items-center w-full"):
                ui.input(
                    "Name",
                    value=body.get("name", ""),
                    on_change=value_setter(body, "name", changed),
                ).classes("w-40").mark(f"body-{i}-name")
                ui.select(
                    list(forms.GEOMETRY_FIELDS),
                    label="Geometry",
                    value=body["geometry"].get("type"),
                    on_change=lambda e, j=i: structural(
                        lambda: d.set_geometry_type(j, e.value)
                    )(),
                ).classes("w-36").mark(f"body-{i}-type")
                ui.space()
                ui.button(
                    icon="content_copy",
                    on_click=structural(lambda j=i: d.duplicate_body(j)),
                ).props("flat round dense").tooltip("Duplicate")
                ui.button(
                    icon="delete", on_click=structural(lambda j=i: d.remove_body(j))
                ).props("flat round dense").tooltip("Remove")
            geometry_inputs(d, i, changed)
            with ui.row():
                for axis, label in ((0, "Position x"), (1, "Position y")):
                    number_input(
                        forms.Field("position", label, "m", None),
                        body["position"][axis],
                        setter(body["position"], axis, changed),
                        marker=f"body-{i}-pos{axis}",
                    )
                number_input(
                    forms.Field("angle_of_attack", "Angle of attack", "°", 0.0),
                    body.get("angle_of_attack", 0.0),
                    setter(body, "angle_of_attack", changed),
                    marker=f"body-{i}-aoa",
                )
            ui.switch(
                "Structural model",
                value=body.get("structure") is not None,
                on_change=lambda e, j=i: structural(
                    lambda: d.set_structure(j, e.value)
                )(),
            ).mark(f"body-{i}-structure")
            if body.get("structure") is not None:
                structure_inputs(d, i, changed, structural)
    with ui.row():
        for kind in forms.GEOMETRY_FIELDS:
            ui.button(
                f"Add {kind}",
                icon="add",
                on_click=structural(lambda k=kind: d.add_body(k)),
            ).props("flat dense").mark(f"add-{kind}")


def geometry_inputs(d: CaseDraft, i: int, changed: Callable[[], None]) -> None:
    """Builds the type-specific geometry inputs of a body.

    Args:
        d: The draft.
        i: Body index.
        changed: Marks the draft as changed.
    """
    geometry = d.bodies[i]["geometry"]
    kind = geometry.get("type")
    with ui.row():
        if kind == "NACA4":

            def set_code(e: events.ValueChangeEventArguments) -> None:
                try:
                    d.set_naca_code(i, e.value or "")
                except ValueError:
                    return  # keep typing; validation shows the old shape
                changed()

            ui.input(
                "NACA code",
                value=forms.naca_code(geometry),
                on_change=set_code,
                validation={"4 digits": lambda v: len(v or "") == 4 and v.isdigit()},
            ).classes("w-28").mark(f"body-{i}-naca")
        for field in forms.GEOMETRY_FIELDS.get(kind, ()):
            number_input(
                field,
                geometry.get(field.key),
                setter(geometry, field.key, changed),
                marker=f"body-{i}-{field.key}",
            )


def structure_inputs(
    d: CaseDraft,
    i: int,
    changed: Callable[[], None],
    structural: Callable[[Callable[[], Any]], Callable[[], None]],
) -> None:
    """Builds the material, analysis and support inputs of a body.

    Args:
        d: The draft.
        i: Body index.
        changed: Marks the draft as changed.
        structural: Wraps an action that needs a form rebuild.
    """
    s = d.bodies[i]["structure"]
    with ui.row():
        ui.select(
            forms.material_options(),
            label="Material",
            value=CaseDraft.material_choice(s["material"]),
            on_change=lambda e: structural(lambda: d.set_material(i, e.value))(),
        ).classes("w-56").mark(f"body-{i}-material")
        with_help(
            ui.select(
                forms.MODE_OPTIONS,
                label="Analysis",
                value=s.get("mode", "plane_strain"),
                on_change=value_setter(s, "mode", changed),
            ).classes("w-40"),
            forms.MODE_HELP,
        )
        number_input(
            forms.Field(
                "thickness", "Thickness", "m", 1.0, 0.0, help=forms.THICKNESS_HELP
            ),
            s.get("thickness", 1.0),
            setter(s, "thickness", changed),
        )
        number_input(
            forms.Field(
                "mesh_size",
                "Mesh size",
                "m",
                None,
                0.0,
                optional=True,
                help=forms.MESH_SIZE_HELP,
            ),
            s.get("mesh_size"),
            setter(s, "mesh_size", changed),
        )
    if CaseDraft.material_choice(s["material"]) == forms.CUSTOM_MATERIAL:
        material = s["material"]
        with ui.row():
            for field in forms.MATERIAL_FIELDS:
                number_input(
                    field,
                    material.get(field.key),
                    setter(material, field.key, changed),
                    marker=f"body-{i}-{field.key}",
                )
    with ui.row().classes("items-center gap-1"):
        ui.label(
            "Supports (body frame, m; 'Clamp at wall' fixes a body touching a wall)"
        ).classes("text-sm text-gray-600")
        help_icon(forms.SUPPORTS_HELP)
    for j, support in enumerate(s["supports"]):
        with ui.row().classes("items-center"):
            ui.select(
                forms.SUPPORT_LABELS,
                value=support.get("type"),
                on_change=lambda e, k=j: structural(
                    lambda: d.set_support_type(i, k, e.value)
                )(),
            ).classes("w-36")
            choices = forms.SUPPORT_CHOICES.get(support.get("type"), {})
            for key, options in choices.items():
                ui.select(
                    options,
                    value=support.get(key, next(iter(options))),
                    on_change=value_setter(support, key, changed),
                ).classes("w-32").mark(f"body-{i}-support-{j}-{key}")
            for field in forms.SUPPORT_FIELDS.get(support.get("type"), ()):
                number_input(
                    field,
                    CaseDraft.support_value(support, field.key),
                    support_setter(support, field.key, changed),
                    marker=f"body-{i}-support-{j}-{field.key}",
                ).classes("w-28")
            for key, label in (("fix_x", "fix x"), ("fix_y", "fix y")):
                ui.checkbox(
                    label,
                    value=support.get(key, True),
                    on_change=value_setter(support, key, changed),
                )
            ui.button(
                icon="close", on_click=structural(lambda k=j: d.remove_support(i, k))
            ).props("flat round dense")
    ui.button(
        "Add support", icon="add", on_click=structural(lambda: d.add_support(i))
    ).props("flat dense").mark(f"body-{i}-add-support")


def numerics_section(d: CaseDraft, changed: Callable[[], None]) -> None:
    """Builds the resolution and run-setting inputs.

    Args:
        d: The draft.
        changed: Marks the draft as changed.
    """
    numerics = d.data.setdefault("numerics", {})
    run = numerics.setdefault("run", {})
    with ui.row():
        for field in forms.NUMERICS_FIELDS:
            number_input(
                field,
                numerics.get(field.key, field.default),
                setter(numerics, field.key, changed),
                marker=f"numerics-{field.key}",
            )
    with (
        ui.expansion("About Re override", icon="info")
        .classes("w-full")
        .mark("re-override-help")
    ):
        ui.markdown(forms.RE_OVERRIDE_TEXT).classes("text-sm")
    with ui.expansion("Run settings", icon="tune").classes("w-full"):
        with ui.row():
            for field in forms.RUN_FIELDS:
                number_input(
                    field,
                    run.get(field.key, field.default),
                    setter(run, field.key, changed),
                    marker=f"run-{field.key}",
                )
