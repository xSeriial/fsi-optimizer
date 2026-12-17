"""Structural plots on the T6 mesh: stress, strain and displacement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm

from src.physics.fem import TriMesh6, support_from_dict
from src.physics.fem.elements import equivalent_strain
from src.visualization import fields, style
from src.visualization.flow import FlowQuantity, plot_flow
from src.visualization.geometry import (
    boundary_polygon,
    deformation_scale,
    mesh_triangulation,
    to_world,
    vectors_to_world,
)


@dataclass(frozen=True)
class Quantity:
    """A plottable structural quantity.

    Attributes:
        label: Axis or colour-bar label without unit.
        unit: SI unit; strain uses ``"ε"`` so that it gets prefixes (µε).
        signed: Whether the values have a sign (diverging colours).
        envelope: Name of the envelope array of ``BodyCouplingResult``, if any.
    """

    label: str
    unit: str
    signed: bool
    envelope: str | None = None


QUANTITIES: dict[str, Quantity] = {
    "von_mises": Quantity("von Mises stress", "Pa", False, "von_mises_envelope"),
    "equivalent_strain": Quantity("equivalent strain", "ε", False, "strain_envelope"),
    "displacement": Quantity("|displacement|", "m", False, "displacement_envelope"),
    "sxx": Quantity("σxx", "Pa", True),
    "syy": Quantity("σyy", "Pa", True),
    "sxy": Quantity("σxy", "Pa", True),
    "exx": Quantity("εxx", "ε", True),
    "eyy": Quantity("εyy", "ε", True),
    "gxy": Quantity("γxy", "ε", True),
}

StructureQuantity = Literal[
    "von_mises", "equivalent_strain", "displacement",
    "sxx", "syy", "sxy", "exx", "eyy", "gxy",
]  # fmt: skip


def quantity_values(source, spec: dict, quantity: str) -> np.ndarray:
    """Extracts nodal values of a quantity.

    Args:
        source: Anything with ``displacement``, ``stress`` and ``strain``
            arrays (``BodyCouplingResult`` or ``FEMResult``).
        spec: ``StructureSpec.to_dict`` (material and mode for the strain).
        quantity: A key of ``QUANTITIES``.

    Returns:
        Nodal values, shape (n,).

    Raises:
        ValueError: If ``quantity`` is unknown.
    """
    if quantity not in QUANTITIES:
        raise ValueError(f"unknown structural quantity {quantity!r}")
    if quantity == "von_mises":
        return np.asarray(source.von_mises)
    if quantity == "displacement":
        return np.linalg.norm(source.displacement, axis=1)
    if quantity == "equivalent_strain":
        nu = spec["material"]["poisson_ratio"]
        return equivalent_strain(source.strain, nu, spec["mode"] == "plane_strain")
    component = {"sxx": 0, "syy": 1, "sxy": 2, "exx": 0, "eyy": 1, "gxy": 2}
    array = source.stress if quantity.startswith("s") else source.strain
    return np.asarray(array[:, component[quantity]])


def body_mesh(body, dx: float) -> TriMesh6:
    """Rebuilds the FEM mesh object of a stored body result.

    Args:
        body: A ``BodyCouplingResult``.
        dx: Cell size in m.

    Returns:
        The mesh.
    """
    return TriMesh6(body.nodes, body.elements, body.boundary_edges, dx=dx)


def color_norm(values: np.ndarray, signed: bool, vmax: float | None = None):
    """Builds the colour normalisation and colormap for nodal values.

    Args:
        values: The values.
        signed: Diverging around zero if True, sequential from zero otherwise.
        vmax: Fixed upper bound (e.g. shared across animation frames).

    Returns:
        ``(cmap, norm)``.
    """
    top = vmax if vmax is not None else float(np.max(np.abs(values), initial=0.0))
    top = top or 1.0
    if signed:
        return style.DIVERGING_CMAP, TwoSlopeNorm(0.0, -top, top)
    return style.STRUCTURE_CMAP, Normalize(0.0, top)


def plot_structure(
    ax: Axes,
    body,
    dx: float,
    quantity: StructureQuantity = "von_mises",
    envelope: bool = False,
    deformed: bool = True,
    frame: Literal["body", "world"] = "body",
    loads: bool = False,
    supports: bool = True,
    colorbar: bool = True,
    source=None,
    vmax: float | None = None,
    magnification: float | None = None,
) -> ScalarMappable:
    """Plots a structural quantity on the (deformed) mesh.

    Args:
        ax: Target axis.
        body: A ``BodyCouplingResult``.
        dx: Cell size in m (``CouplingResult.config["scale"]["dx"]``).
        quantity: A key of ``QUANTITIES``.
        envelope: Plot the maximum over mean and snapshots instead of the
            mean-load values (only for quantities with an envelope).
        deformed: Draw the magnified deformed shape (the scale is noted in the
            title) over the dashed undeformed outline.
        frame: ``"body"`` coordinates or ``"world"`` (placed in the flow).
        loads: Draw the mean marker loads as arrows.
        supports: Mark the supported nodes.
        colorbar: Whether to add a colour bar.
        source: Alternative result with ``displacement``/``stress``/``strain``
            (e.g. a snapshot ``FEMResult``); defaults to ``body``.
        vmax: Fixed colour-scale maximum in SI units.
        magnification: Fixed deformation magnification; automatic (peak
            displacement shown as 10 % of the body size) if ``None``.

    Returns:
        The contour mappable.

    Raises:
        ValueError: If the quantity has no envelope but ``envelope`` is set,
            or ``envelope`` and ``source`` are combined.
    """
    q = QUANTITIES[quantity]
    src = body if source is None else source
    if envelope:
        if source is not None:
            raise ValueError("envelope plots use the stored envelope, not source")
        if q.envelope is None:
            raise ValueError(f"{quantity} has no envelope")
        values = np.asarray(getattr(body, q.envelope))
    else:
        values = quantity_values(src, body.spec, quantity)
    top = vmax if vmax is not None else float(np.max(np.abs(values), initial=0.0))
    factor, unit = style.si_prefix(top, q.unit)
    shown = values / factor

    nodes, disp = body.nodes, np.asarray(src.displacement)
    if not deformed:
        mag = 0.0
    elif magnification is not None:
        mag = magnification
    else:
        mag = deformation_scale(nodes, disp)
    if frame == "world":
        nodes, disp = to_world(body, nodes, dx), vectors_to_world(body, disp)
    plotted = nodes + mag * disp
    tri = mesh_triangulation(plotted, body.elements)
    cmap, norm = color_norm(shown, q.signed, None if vmax is None else vmax / factor)
    levels = np.linspace(norm.vmin, norm.vmax, 17)
    cs = ax.tricontourf(tri, np.clip(shown, norm.vmin, norm.vmax), levels=levels,
                        cmap=cmap, norm=norm)  # fmt: skip

    outline = boundary_polygon(nodes, body.boundary_edges)
    if mag > 0:
        ax.plot(outline[:, 0], outline[:, 1], color=style.INK_SECONDARY,
                linewidth=0.8, linestyle="--")  # fmt: skip
    bound = boundary_polygon(plotted, body.boundary_edges)
    ax.plot(bound[:, 0], bound[:, 1], color=style.INK, linewidth=0.8)

    if supports:
        mesh = body_mesh(body, dx)
        fixed = np.unique(
            np.concatenate(
                [support_from_dict(s).nodes(mesh) for s in body.spec["supports"]]
            )
        )
        ax.plot(plotted[fixed, 0], plotted[fixed, 1], linestyle="none", marker="o",
                markersize=1.5, color=style.INK, label="support")  # fmt: skip
    if loads:
        pts = body.marker_points
        vec = body.marker_loads
        if frame == "world":
            pts, vec = to_world(body, pts, dx), vectors_to_world(body, vec)
        step = max(1, len(pts) // 40)
        longest = float(np.linalg.norm(vec, axis=1).max(initial=0.0)) or 1.0
        size = float(np.ptp(nodes, axis=0).max())
        ax.quiver(pts[::step, 0], pts[::step, 1], vec[::step, 0], vec[::step, 1],
                  color=style.SERIES[0], width=0.003, angles="xy",
                  scale_units="xy", scale=longest / (0.12 * size),
                  label="fluid load")  # fmt: skip
    if frame == "body":
        style.field_axis(ax)
        ax.set_xlabel("x body [m]")
        ax.set_ylabel("y body [m]")
    title = f"{q.label}{' envelope' if envelope else ''}"
    if mag > 0:
        title += f" (deformation ×{mag:.3g})"
    ax.set_title(title)
    if colorbar:
        label = f"{q.label} [{unit}]"
        ax.figure.colorbar(cs, ax=ax, label=label, shrink=0.85, pad=0.02)
    return cs


def plot_structure_in_flow(
    ax: Axes,
    result,
    quantity: StructureQuantity = "von_mises",
    flow_quantity: FlowQuantity = "speed",
) -> tuple[ScalarMappable, list[ScalarMappable]]:
    """Overlays the structural field of every body on the flow field.

    The flow uses the blue ramp and the structure the orange ramp, so both
    colour bars stay distinguishable.

    Args:
        ax: Target axis.
        result: A ``CouplingResult``.
        quantity: Structural quantity.
        flow_quantity: Flow quantity in the background.

    Returns:
        ``(flow_mappable, structure_mappables)``.
    """
    dx = fields.scale_of(result).dx
    flow = plot_flow(ax, result, flow_quantity, bodies=False)
    # one colour scale for all bodies so that the single colour bar holds
    vmax = max(
        float(np.max(np.abs(quantity_values(b, b.spec, quantity)), initial=0.0))
        for b in result.bodies.values()
    )
    parts = [
        plot_structure(
            ax, body, dx, quantity, deformed=False, frame="world",
            supports=False, colorbar=i == 0, vmax=vmax or None,
        )
        for i, body in enumerate(result.bodies.values())
    ]  # fmt: skip
    ax.set_title(f"{flow_quantity} (mean) and {QUANTITIES[quantity].label}")
    return flow, parts
