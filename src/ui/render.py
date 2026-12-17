"""Server-side matplotlib rendering for the pages.

Figures are drawn off the event loop (``asyncio.to_thread``) and serialised
as PNG data URLs for ``ui.image``. Matplotlib's global state (rcParams, the
pyplot figure registry) is not thread-safe, so all renders share one lock,
and every figure is closed after rendering.
"""

from __future__ import annotations

import asyncio
import base64
import io
import threading
from collections.abc import Callable
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from src.physics.case import CaseSpec, LatticeSetup  # noqa: E402
from src.visualization import fields, style  # noqa: E402
from src.visualization.flow import draw_field  # noqa: E402

_LOCK = threading.Lock()


def to_data_url(fig: Figure, dpi: int = 110) -> str:
    """Serialises a figure as a PNG data URL.

    Args:
        fig: The figure.
        dpi: Resolution.

    Returns:
        ``data:image/png;base64,...``.
    """
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def render_axes(
    draw: Callable[..., Any],
    *args: Any,
    figsize: tuple[float, float] = (8.0, 4.0),
    dpi: int = 110,
    **kwargs: Any,
) -> str:
    """Draws into a single new axis and returns the PNG data URL.

    Args:
        draw: Function called as ``draw(ax, *args, **kwargs)``.
        *args: Positional arguments of ``draw``.
        figsize: Figure size in inches.
        dpi: Resolution.
        **kwargs: Keyword arguments of ``draw``.

    Returns:
        The PNG data URL.
    """

    def build() -> Figure:
        fig = Figure(figsize=figsize, layout="constrained")
        draw(fig.add_subplot(), *args, **kwargs)
        return fig

    return render_figure(build, dpi=dpi)


def render_figure(
    build: Callable[..., Figure], *args: Any, dpi: int = 110, **kwargs: Any
) -> str:
    """Builds a figure, serialises it and closes it.

    Args:
        build: Function returning a ``Figure`` (pyplot figures are allowed).
        *args: Positional arguments of ``build``.
        dpi: Resolution.
        **kwargs: Keyword arguments of ``build``.

    Returns:
        The PNG data URL.
    """
    with _LOCK, style.styled():
        fig = build(*args, **kwargs)
        try:
            return to_data_url(fig, dpi)
        finally:
            plt.close(fig)


async def arender_axes(draw: Callable[..., Any], *args: Any, **kwargs: Any) -> str:
    """Runs ``render_axes`` in a worker thread.

    Args:
        draw: Draw function.
        *args: Positional arguments of ``render_axes``.
        **kwargs: Keyword arguments of ``render_axes``.

    Returns:
        The PNG data URL.
    """
    return await asyncio.to_thread(render_axes, draw, *args, **kwargs)


async def arender_figure(
    build: Callable[..., Figure], *args: Any, **kwargs: Any
) -> str:
    """Runs ``render_figure`` in a worker thread.

    Args:
        build: Figure builder.
        *args: Positional arguments of ``render_figure``.
        **kwargs: Keyword arguments of ``render_figure``.

    Returns:
        The PNG data URL.
    """
    return await asyncio.to_thread(render_figure, build, *args, **kwargs)


def solid_mask(case: CaseSpec, setup: LatticeSetup) -> np.ndarray:
    """Rasterises the bodies of a case on its lattice.

    Args:
        case: The case.
        setup: Its lattice set-up.

    Returns:
        Boolean mask, shape (nx, ny).
    """
    mask = np.zeros((setup.nx, setup.ny), dtype=bool)
    for body, placement in zip(case.bodies, setup.bodies, strict=True):
        placed = body.lattice_geometry(setup.dx).placed(
            placement.position, placement.angle
        )
        mask |= placed.sdf_grid(setup.nx, setup.ny) <= 0.0
    return mask


def draw_live_field(
    ax: Axes,
    u: np.ndarray,
    setup: LatticeSetup,
    quantity: str = "speed",
    mask: np.ndarray | None = None,
) -> None:
    """Draws a live velocity field in SI units.

    Args:
        ax: Target axis.
        u: Velocity, shape (2, nx, ny), lattice units.
        setup: Lattice set-up of the job (gives the scale).
        quantity: ``"speed"`` or ``"vorticity"``.
        mask: Solid nodes drawn in grey.
    """
    u = np.asarray(u, dtype=np.float64)
    if quantity == "vorticity":
        values = fields.vorticity(u, setup.scale, mask)
    else:
        values = fields.speed(u, setup.scale, mask)
    draw_field(ax, values, setup.dx, quantity, solid=mask)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
