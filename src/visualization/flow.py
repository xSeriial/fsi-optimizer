"""Flow-field plots on the lattice."""

from __future__ import annotations

from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm

from src.visualization import fields, style
from src.visualization.geometry import outline_world

FlowQuantity = Literal["speed", "vorticity", "pressure"]

_LABELS = {
    "speed": ("|u|", "m/s"),
    "vorticity": ("vorticity ω", "1/s"),
    "pressure": ("gauge pressure p", "Pa"),
}


def flow_values(result, quantity: FlowQuantity = "speed", which: str = "mean"):
    """Computes a flow quantity of a coupling result in SI units.

    Args:
        result: A ``CouplingResult``.
        quantity: ``"speed"``, ``"vorticity"`` or ``"pressure"``.
        which: ``"mean"`` (time-averaged velocity) or ``"final"`` (last
            step). Pressure is always from the final density.

    Returns:
        Masked array (nx, ny) with solid nodes masked.

    Raises:
        ValueError: If ``quantity`` or ``which`` is unknown.
    """
    if which not in ("mean", "final"):
        raise ValueError("which must be 'mean' or 'final'")
    scale = fields.scale_of(result)
    u = result.u_mean if which == "mean" else result.u
    mask = result.solid_mask.astype(bool)
    if quantity == "speed":
        return fields.speed(u, scale, mask)
    if quantity == "vorticity":
        return fields.vorticity(u, scale, mask)
    if quantity == "pressure":
        return fields.pressure(result.rho, scale, mask)
    raise ValueError(f"unknown flow quantity {quantity!r}")


def draw_field(
    ax: Axes,
    values: np.ndarray,
    dx: float,
    quantity: FlowQuantity,
    solid: np.ndarray | None = None,
    colorbar: bool = True,
) -> ScalarMappable:
    """Draws a lattice field with the colormap that fits the quantity.

    Args:
        ax: Target axis.
        values: Field, shape (nx, ny), indexed ``[x, y]``.
        dx: Cell size (axis units per cell).
        quantity: Decides sequential (speed) or diverging (signed) colours.
        solid: Optional solid mask, drawn in neutral grey.
        colorbar: Whether to add a colour bar.

    Returns:
        The image mappable.
    """
    nx, ny = values.shape
    x, y = fields.lattice_axes(nx, ny, dx)
    if quantity == "speed":
        cmap, norm = style.FLOW_CMAP, Normalize(0, float(np.ma.max(values)) or 1.0)
    else:
        bound = float(np.ma.max(np.abs(values))) or 1.0
        cmap, norm = style.DIVERGING_CMAP, TwoSlopeNorm(0.0, -bound, bound)
    mesh = ax.pcolormesh(x, y, values.T, cmap=cmap, norm=norm, shading="auto")
    if solid is not None and solid.any():
        ax.contourf(x, y, solid.T.astype(float), levels=[0.5, 1.5], colors=style.SOLID)
    style.field_axis(ax)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    if colorbar:
        name, unit = _LABELS[quantity]
        ax.figure.colorbar(mesh, ax=ax, label=f"{name} [{unit}]", shrink=0.85, pad=0.02)
    return mesh


def plot_flow(
    ax: Axes,
    result,
    quantity: FlowQuantity = "speed",
    which: str = "mean",
    streamlines: bool = True,
    bodies: bool = True,
    colorbar: bool = True,
) -> ScalarMappable:
    """Plots a flow quantity of a coupling result in metres.

    Args:
        ax: Target axis.
        result: A ``CouplingResult``.
        quantity: ``"speed"``, ``"vorticity"`` or ``"pressure"``.
        which: ``"mean"`` or ``"final"`` velocity field.
        streamlines: Whether to overlay streamlines.
        bodies: Whether to outline the bodies.
        colorbar: Whether to add a colour bar.

    Returns:
        The field mappable.
    """
    scale = fields.scale_of(result)
    dx = scale.dx
    values = flow_values(result, quantity, which)
    mesh = draw_field(ax, values, dx, quantity, result.solid_mask, colorbar)
    if streamlines:
        u = result.u_mean if which == "mean" else result.u
        x, y = fields.lattice_axes(*u.shape[1:], dx)
        ax.streamplot(
            x, y, u[0].T, u[1].T, color=style.INK_SECONDARY, linewidth=0.5,
            density=1.4, arrowsize=0.6,
        )  # fmt: skip
    if bodies:
        for body in result.bodies.values():
            o = outline_world(body, dx)
            ax.plot(o[:, 0], o[:, 1], color=style.INK, linewidth=0.8)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    return mesh
