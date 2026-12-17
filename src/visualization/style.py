"""Shared colours, colormaps and figure styling for all plots.

Colour is assigned by the job it does:

* sequential (magnitude): one hue, light to dark. Flow quantities use the blue
  ramp, structural quantities (stress, strain, displacement) the orange ramp,
  so the two never read as the same scale when overlaid;
* diverging (signed: vorticity, pressure, stress and strain components): blue
  and red arms with equal steps around a neutral grey midpoint at zero;
* categorical (series): fixed order, Cd = slot 1 (blue), Cl = slot 2 (orange).

Text stays in the ink colours; marks carry the colour.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
SOLID = "#b4b4b4"

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")  # categorical order

BLUE_RAMP = (
    "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"
)  # fmt: skip
ORANGE_RAMP = (
    "#fde5d6", "#fbc6a5", "#f9a273", "#f47230", "#d65a1c", "#a94511", "#7a300a"
)  # fmt: skip
DIVERGING = (
    "#0e3d7e", "#2370cd", "#84b9f3", "#efefef", "#f5a3a3", "#ec4647", "#8f1d1e"
)  # fmt: skip

FLOW_CMAP = LinearSegmentedColormap.from_list("fsi_flow", BLUE_RAMP)
STRUCTURE_CMAP = LinearSegmentedColormap.from_list("fsi_structure", ORANGE_RAMP)
DIVERGING_CMAP = LinearSegmentedColormap.from_list("fsi_diverging", DIVERGING)

LINE_WIDTH = 1.5  # points (~2 px at 100 dpi)
MARKER_SIZE = 6.0  # points (~8 px)

RC = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.titlelocation": "left",
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "font.family": "sans-serif",
    "text.color": INK,
    "lines.linewidth": LINE_WIDTH,
    "lines.markersize": MARKER_SIZE,
    "savefig.facecolor": SURFACE,
}


@contextmanager
def styled() -> Iterator[None]:
    """Applies the project style for the duration of a ``with`` block.

    Yields:
        Nothing; figures created inside use the style.
    """
    with mpl.rc_context(RC):
        yield


def value_axis(ax: Axes) -> None:
    """Styles an axis of a line chart: horizontal hairline grid only.

    Args:
        ax: The axis.
    """
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def field_axis(ax: Axes) -> None:
    """Styles an axis showing a 2D field: equal aspect, full frame.

    Args:
        ax: The axis.
    """
    ax.set_aspect("equal")
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)


def si_prefix(values_max: float, unit: str) -> tuple[float, str]:
    """Chooses an SI prefix so that the largest value reads well.

    Args:
        values_max: Largest absolute value.
        unit: Base unit, e.g. ``"Pa"`` or ``"m"``; an empty unit gets no
            prefix.

    Returns:
        ``(factor, label)``: divide values by ``factor`` and label with
        ``label`` (e.g. ``(1e6, "MPa")``).
    """
    if not unit or values_max == 0:
        return 1.0, unit
    for factor, prefix in ((1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, "")):
        if values_max >= factor:
            return factor, prefix + unit
    for factor, prefix in ((1e-3, "m"), (1e-6, "µ"), (1e-9, "n")):
        if values_max >= factor:
            return factor, prefix + unit
    return 1e-12, "p" + unit
