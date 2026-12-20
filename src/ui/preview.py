"""Case preview: the domain, boundaries, bodies and supports in metres.

``draw_case_preview`` draws whatever parts of a (possibly invalid) draft
dictionary it can, so the editor always shows something while the user types.
Walls are drawn by type (solid: no-slip, dashed: free-slip, dotted:
periodic), the inlet as velocity arrows (uniform or parabolic), bodies in the
neutral solid grey and supports in the structural orange.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Polygon

from src.geometry import Geometry
from src.physics.case import LatticeSetup
from src.physics.fem import ClampWall, support_from_dict
from src.physics.lbm.boundaries import default_outlet, parabolic_profile
from src.ui import forms
from src.visualization import style

WALL_STYLES = {"no_slip": "-", "free_slip": "--", "periodic": ":"}
SUPPORT_COLOR = style.ORANGE_RAMP[3]
FLOW_COLOR = style.BLUE_RAMP[4]


def _number(value: Any) -> float | None:
    """Returns a finite float or ``None``."""
    try:
        number = float(value)
    except TypeError, ValueError:
        return None
    return number if math.isfinite(number) else None


def _rotation(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def body_outline(body: dict[str, Any], n: int = 256) -> np.ndarray | None:
    """Computes a body's placed outline in metres.

    Args:
        body: Body dictionary (geometry lengths and position in m).
        n: Outline resolution.

    Returns:
        Closed polygon, shape (m + 1, 2), or ``None`` if the body is invalid.
    """
    try:
        geometry = Geometry.from_dict(body["geometry"])
        x, y = (float(v) for v in body["position"])
        angle = -math.radians(float(body.get("angle_of_attack") or 0.0))
        pts = geometry.placed((x, y), angle).outline(n)
    except KeyError, TypeError, ValueError:
        return None
    return np.vstack([pts, pts[:1]])


def support_polygons(
    body: dict[str, Any], height: float | None = None
) -> list[np.ndarray]:
    """Computes the support regions of a body in world metres.

    Boxes with open sides are clipped to the body's bounding box. A wall
    clamp is drawn as a band along the wall, under the body, ``depth`` deep
    (at least a sliver so it stays visible).

    Args:
        body: Body dictionary with a structure.
        height: Domain height in m (places the top wall); top-wall clamps are
            skipped without it.

    Returns:
        One closed polygon per valid support.
    """
    structure = body.get("structure")
    try:
        geometry = Geometry.from_dict(body["geometry"])
        origin = np.array([float(v) for v in body["position"]])
        angle = -math.radians(float(body.get("angle_of_attack") or 0.0))
    except KeyError, TypeError, ValueError:
        return []
    if not structure:
        return []
    local = geometry.outline(256)
    lo, hi = local.min(axis=0), local.max(axis=0)
    rot = _rotation(angle)
    world = local @ rot.T + origin
    out = []
    for data in structure.get("supports", []):
        try:
            support = support_from_dict(data)
        except TypeError, ValueError:
            continue
        if isinstance(support, ClampWall):
            if support.wall == "top" and height is None:
                continue
            x0, x1 = world[:, 0].min(), world[:, 0].max()
            span = world[:, 1].max() - world[:, 1].min()
            band = max(support.depth, 0.04 * span)
            if support.wall == "bottom":
                y0, y1 = 0.0, band
            else:
                y0, y1 = height - band, height
            out.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]))
            continue
        if data.get("type") == "ClampCircle":
            t = np.linspace(0, 2 * np.pi, 64)
            pts = (
                np.asarray(support.center)
                + support.radius * np.c_[np.cos(t), np.sin(t)]
            )
        else:
            x0 = lo[0] if support.xmin is None else support.xmin
            x1 = hi[0] if support.xmax is None else support.xmax
            y0 = lo[1] if support.ymin is None else support.ymin
            y1 = hi[1] if support.ymax is None else support.ymax
            pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
        out.append(pts @ rot.T + origin)
    return out


def preview_size(data: dict[str, Any], width: float = 9.0) -> tuple[float, float]:
    """Chooses a figure size that fits the domain's aspect ratio.

    Args:
        data: Case dictionary.
        width: Figure width in inches.

    Returns:
        ``(width, height)`` in inches; the height stays in [2.5, 6].
    """
    domain = data.get("domain") or {}
    length = _number(domain.get("length")) or 2.0
    height = _number(domain.get("height")) or 1.0
    aspect = height / length if length > 0 and height > 0 else 0.5
    return width, min(6.0, max(2.5, (width - 1.0) * aspect * 1.27 + 1.0))


def draw_case_preview(
    ax: Axes, data: dict[str, Any], setup: LatticeSetup | None = None
) -> None:
    """Draws the case set-up.

    Args:
        ax: Target axis.
        data: Case dictionary (``CaseSpec.to_dict`` format, may be invalid).
        setup: Derived lattice, used for the cell-size scale bar.
    """
    domain = data.get("domain") or {}
    length = _number(domain.get("length"))
    height = _number(domain.get("height"))
    if not length or not height or length <= 0 or height <= 0:
        length, height = 1.0, 0.5
        ax.text(
            0.5,
            0.5,
            "set the domain size",
            transform=ax.transAxes,
            ha="center",
            color=style.INK_SECONDARY,
        )
    boundaries = data.get("boundaries") or {}
    top = boundaries.get("top", "free_slip")
    bottom = boundaries.get("bottom", "free_slip")
    for y, kind in ((height, top), (0.0, bottom)):
        ax.plot(
            [0, length],
            [y, y],
            WALL_STYLES.get(kind, "-"),
            color=style.INK,
            lw=2 if kind == "no_slip" else 1.2,
        )
        label = forms.WALL_OPTIONS.get(kind, str(kind))
        ax.text(
            length / 2,
            y,
            f" {label} ",
            ha="center",
            va="bottom" if y > 0 else "top",
            fontsize=8,
            color=style.INK_SECONDARY,
        )
    ax.plot([0, 0], [0, height], color=FLOW_COLOR, lw=1)
    ax.plot([length, length], [0, height], color=style.AXIS, lw=1)

    inflow = data.get("inflow") or {}
    velocity = _number(inflow.get("velocity")) or 0.0
    profile = inflow.get("profile", "uniform")
    ys = (np.arange(9) + 0.5) / 9 * height
    shape = parabolic_profile(9, 1.0) / 1.5 if profile == "parabolic" else np.ones(9)
    arrow = 0.06 * length
    for y, s in zip(ys, shape, strict=True):
        if s > 1e-3:
            ax.annotate(
                "",
                xy=(arrow * s, y),
                xytext=(0, y),
                arrowprops={"arrowstyle": "-|>", "color": FLOW_COLOR, "lw": 1.2},
            )
    ax.text(
        0,
        height * 1.02,
        f"inlet {velocity:g} m/s ({profile})",
        fontsize=8,
        color=style.INK_SECONDARY,
        va="bottom",
    )
    outlet = boundaries.get("outlet") or default_outlet(top, bottom)
    outlet_label = forms.OUTLET_OPTIONS.get(outlet, outlet)
    ax.text(
        length,
        height * 1.02,
        f"outlet ({outlet_label})",
        fontsize=8,
        color=style.INK_SECONDARY,
        va="bottom",
        ha="right",
    )

    for body in data.get("bodies") or []:
        outline = body_outline(body)
        if outline is None:
            continue
        ax.add_patch(Polygon(outline, closed=True, fc=style.SOLID, ec=style.INK, lw=1))
        for poly in support_polygons(body, height):
            ax.add_patch(
                Polygon(
                    poly, closed=True, fc="none", ec=SUPPORT_COLOR, lw=1.2, hatch="////"
                )
            )
        top_y = outline[:, 1].max()
        ax.text(
            outline[:, 0].mean(),
            top_y,
            f"{body.get('name', '')}\n",
            ha="center",
            va="bottom",
            fontsize=8,
            color=style.INK,
        )

    if setup is not None:
        bar = 10 * setup.dx
        x0, y0 = length - bar - 0.02 * length, -0.08 * height
        ax.plot([x0, x0 + bar], [y0, y0], color=style.INK, lw=2, clip_on=False)
        ax.text(
            x0 + bar / 2,
            y0,
            "10 cells",
            ha="center",
            va="top",
            fontsize=7,
            color=style.INK_SECONDARY,
        )

    ax.set_aspect("equal")
    ax.set_xlim(-0.02 * length, 1.02 * length)
    ax.set_ylim(-0.15 * height, 1.12 * height)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    style.field_axis(ax)
