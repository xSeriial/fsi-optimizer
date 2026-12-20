"""Wake diagnostics of a steady flow past a circular cylinder.

All functions take the velocity field ``u`` (shape (2, nx, ny), lattice units,
e.g. from ``LBMSolver.macroscopic``) and the cylinder's ``center`` and
``diameter`` in lattice units.
"""

from __future__ import annotations

import numpy as np


def bilinear(field: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinearly interpolates a lattice field at fractional positions.

    Args:
        field: Scalar field, shape (nx, ny), node ``(i, j)`` at ``(i, j)``.
        x: Sample x positions in lattice units.
        y: Sample y positions in lattice units.

    Returns:
        Interpolated values with the shape of ``x``.
    """
    i = np.floor(x).astype(np.int64)
    j = np.floor(y).astype(np.int64)
    fx, fy = x - i, y - j
    return (
        (1 - fx) * (1 - fy) * field[i, j]
        + fx * (1 - fy) * field[i + 1, j]
        + (1 - fx) * fy * field[i, j + 1]
        + fx * fy * field[i + 1, j + 1]
    )


def recirculation_length(
    u: np.ndarray, center: tuple[float, float], diameter: float
) -> float:
    """Measures the recirculation length along the wake centreline.

    The zero crossing of the streamwise velocity is located by linear
    interpolation between lattice nodes, so the result is not quantised to
    whole cells.

    Args:
        u: Velocity field, shape (2, nx, ny).
        center: Cylinder centre ``(x, y)``.
        diameter: Cylinder diameter.

    Returns:
        Distance from the cylinder rear surface to the first sign change of
        the streamwise velocity, in cylinder diameters, or NaN if none is
        found.
    """
    j = int(round(center[1]))
    rear = center[0] + diameter / 2
    i0 = int(np.ceil(rear))
    ux = u[0, i0:, j]
    # sign changes from reversed (<= 0) to forward (> 0) flow, skipping the
    # first two nodes next to the surface where the IBM smears the field
    cross = np.nonzero((ux[:-1] <= 0) & (ux[1:] > 0))[0]
    cross = cross[cross >= 2]
    if cross.size == 0:
        return float("nan")
    k = cross[0]
    frac = -ux[k] / (ux[k + 1] - ux[k])
    return float(i0 + k + frac - rear) / diameter


def closed_streamline_length(
    u: np.ndarray, center: tuple[float, float], diameter: float
) -> float:
    """Measures the recirculation bubble length from its closed streamline.

    The stream function relative to the wake axis,
    ``psi_rel(x, y) = integral of u_x dy`` from the axis upward, is negative
    inside the recirculation bubble and zero outside. The bubble ends at the
    last column where ``min_y psi_rel < 0``. Near the tip ``min psi_rel`` falls
    off as the 3/2 power of the distance to it, so the tip is located by
    extrapolating ``|min psi_rel|^(2/3)`` linearly to zero over the last three
    negative columns. For a steady symmetric flow this agrees with
    ``recirculation_length`` (the downstream stagnation point on the axis); it
    is an independent check of the wake-length convention.

    Args:
        u: Velocity field, shape (2, nx, ny).
        center: Cylinder centre ``(x, y)``.
        diameter: Cylinder diameter.

    Returns:
        Distance from the cylinder rear surface to the bubble tip, in cylinder
        diameters, or NaN if there is no bubble.
    """
    nx = u.shape[1]
    j0 = int(round(center[1]))
    rear = center[0] + diameter / 2
    i0 = int(np.ceil(rear))
    ux = u[0, :, j0 : j0 + int(diameter) + 1]  # up to 1 D above the axis
    psi = np.concatenate(
        [np.zeros((nx, 1)), np.cumsum(0.5 * (ux[:, :-1] + ux[:, 1:]), axis=1)],
        axis=1,
    )
    depth = psi.min(axis=1)[i0:]  # <= 0; negative inside the bubble
    inside = depth < 0
    if not inside.any():
        return float("nan")
    start = int(np.argmax(inside))
    outside = np.nonzero(~inside[start:])[0]
    end = start + (int(outside[0]) if outside.size else len(inside) - start)
    last = np.arange(max(start, end - 3), end)  # last negative columns
    if last.size < 2:
        x_tip = end - 0.5
    else:
        slope, icpt = np.polyfit(last, np.abs(depth[last]) ** (2.0 / 3.0), 1)
        x_tip = -icpt / slope if slope < 0 else end - 0.5
    # the tip lies between the last negative column and the first non-negative
    x_tip = float(np.clip(x_tip, end - 1, end))
    return float(i0 + x_tip - rear) / diameter


def separation_angle(
    u: np.ndarray,
    center: tuple[float, float],
    diameter: float,
    offsets: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0),
) -> float:
    """Measures the flow separation angle from the rear stagnation point.

    On circles concentric with the cylinder the tangential velocity is
    negative where the flow is attached (it runs from the front to the rear
    over the upper half) and positive inside the wake bubble. At the surface
    the zero of the tangential velocity is the zero of the wall vorticity,
    i.e. the separation point. Within about two cells of the markers the field
    is smeared by the delta function, so the circles sit at
    ``radius + offset`` and the crossing angle is extrapolated linearly back to
    the surface. (Tested on a 256x128 case: 48.8-50.0 degrees across five
    offset choices. Sampling the vorticity itself was not robust.)

    Args:
        u: Velocity field, shape (2, nx, ny).
        center: Cylinder centre ``(x, y)``.
        diameter: Cylinder diameter.
        offsets: Distances outside the surface, in lattice units, of the
            sampling circles.

    Returns:
        Separation angle in degrees, measured from the rear point over the
        upper half of the cylinder, or NaN if the flow is attached down to the
        rear point (no separation) or not attached at 135 degrees.
    """
    theta = np.radians(np.linspace(0.0, 180.0, 721))
    i_ref = int(np.searchsorted(theta, np.radians(135.0)))
    # u_theta vanishes by symmetry at the rear point itself; ignore the first
    # 2 degrees so noise there is not mistaken for a separation point
    i_lo = int(np.searchsorted(theta, np.radians(2.0)))
    crossings = []
    for off in offsets:
        r = diameter / 2 + off
        x = center[0] + r * np.cos(theta)
        y = center[1] + r * np.sin(theta)
        # u_theta with the sign flipped so that attached flow is positive
        seg = np.sin(theta) * bilinear(u[0], x, y) - np.cos(theta) * bilinear(
            u[1], x, y
        )
        if seg[i_ref] <= 0:  # not attached at the reference angle
            return float("nan")
        flips = np.nonzero(seg[i_lo : i_ref + 1] <= 0)[0]
        if flips.size == 0:
            return float("nan")
        i = i_lo + int(flips[-1])  # always < i_ref because seg[i_ref] > 0
        t = theta[i] + (0.0 - seg[i]) * (theta[i + 1] - theta[i]) / (
            seg[i + 1] - seg[i]
        )
        crossings.append(np.degrees(t))
    return float(np.polyfit(offsets, crossings, 1)[1])
