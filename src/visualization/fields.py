"""Derived flow quantities on the lattice (no plotting).

Fields are indexed ``[x, y]`` like the solver. With a ``UnitScale`` the values
are converted to SI; without one they stay in lattice units.
"""

from __future__ import annotations

import numpy as np

from src.physics.fem import UnitScale

CS2 = 1.0 / 3.0


def scale_of(result) -> UnitScale:
    """Rebuilds the unit scale stored in a coupling result.

    Args:
        result: A ``CouplingResult``.

    Returns:
        The run's ``UnitScale``.
    """
    return UnitScale(**result.config["scale"])


def lattice_axes(nx: int, ny: int, dx: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Builds the node coordinates of the lattice.

    Args:
        nx: Nodes in x.
        ny: Nodes in y.
        dx: Cell size (1 for lattice units, m for SI).

    Returns:
        ``(x, y)`` with shapes (nx,) and (ny,).
    """
    return np.arange(nx) * dx, np.arange(ny) * dx


def _masked(field: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    return field if mask is None else np.ma.masked_array(field, mask=mask)


def speed(
    u: np.ndarray, scale: UnitScale | None = None, mask: np.ndarray | None = None
) -> np.ndarray:
    """Computes the velocity magnitude.

    Args:
        u: Velocity, shape (2, nx, ny), lattice units.
        scale: Converts to m/s if given.
        mask: Solid nodes to mask out, shape (nx, ny).

    Returns:
        Speed, shape (nx, ny) (masked where ``mask`` is True).
    """
    s = np.hypot(u[0], u[1])
    return _masked(s if scale is None else scale.velocity(s), mask)


def vorticity(
    u: np.ndarray, scale: UnitScale | None = None, mask: np.ndarray | None = None
) -> np.ndarray:
    """Computes the out-of-plane vorticity ``dv/dx - du/dy``.

    Args:
        u: Velocity, shape (2, nx, ny), lattice units.
        scale: Converts to 1/s if given.
        mask: Solid nodes to mask out, shape (nx, ny).

    Returns:
        Vorticity, shape (nx, ny); positive is counter-clockwise.
    """
    w = np.gradient(u[1], axis=0) - np.gradient(u[0], axis=1)
    return _masked(w if scale is None else w / scale.dt, mask)


def pressure(
    rho: np.ndarray, scale: UnitScale | None = None, mask: np.ndarray | None = None
) -> np.ndarray:
    """Computes the gauge pressure ``cs^2 (rho - 1)``.

    Args:
        rho: Density, shape (nx, ny), lattice units.
        scale: Converts to Pa if given.
        mask: Solid nodes to mask out, shape (nx, ny).

    Returns:
        Gauge pressure relative to the reference density, shape (nx, ny).
    """
    p = CS2 * (rho - 1.0)
    return _masked(p if scale is None else scale.pressure(p), mask)
