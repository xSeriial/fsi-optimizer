"""Channel boundary conditions of the LBM solver.

* Top and bottom walls, each ``"free_slip"`` (specular reflection),
  ``"no_slip"`` (half-way bounce-back) or ``"periodic"`` (both walls together:
  the periodic streaming is left as is).
* A ``"uniform"`` or ``"parabolic"`` inlet velocity. The parabolic profile has
  the mean velocity ``u_inf`` and vanishes on the walls, which lie half a cell
  outside the first and last node rows (``y = -0.5`` and ``y = ny - 0.5``).
* The outlet: ``"zero_gradient"`` (populations copied from the last interior
  column, with an equilibrium inlet at unit density) or ``"pressure"`` (unit
  density with the velocity extrapolated, and an inlet whose density floats to
  carry the pressure drop; both by non-equilibrium extrapolation, Guo et al.
  2002). Wall friction needs a pressure drop, so an unset outlet becomes
  ``"pressure"`` when a wall is no-slip and ``"zero_gradient"`` otherwise.
"""

from __future__ import annotations

from typing import Literal, get_args

import numpy as np

from src.physics.lbm.lattice import FLIP_Y, OPPOSITE, C, equilibrium

WallType = Literal["free_slip", "no_slip", "periodic"]
InletProfile = Literal["uniform", "parabolic"]
OutletType = Literal["zero_gradient", "pressure"]
WALL_TYPES: tuple[str, ...] = get_args(WallType)
INLET_PROFILES: tuple[str, ...] = get_args(InletProfile)
OUTLET_TYPES: tuple[str, ...] = get_args(OutletType)


def parabolic_profile(ny: int, u_mean: float) -> np.ndarray:
    """Computes a Poiseuille profile between walls at ``-0.5`` and ``ny - 0.5``.

    Args:
        ny: Number of node rows.
        u_mean: Mean velocity over the channel height.

    Returns:
        Velocity at each node row, shape (ny,); its peak is ``1.5 u_mean``.
    """
    s = (np.arange(ny) + 0.5) / ny
    return 6.0 * u_mean * s * (1.0 - s)


def default_outlet(top: str, bottom: str) -> OutletType:
    """Chooses the outlet type for the given walls.

    Args:
        top: Top wall type.
        bottom: Bottom wall type.

    Returns:
        ``"pressure"`` if a wall is no-slip, else ``"zero_gradient"``.
    """
    return "pressure" if "no_slip" in (top, bottom) else "zero_gradient"


def resolve(
    top: str, bottom: str, inlet_profile: str, outlet: str | None, u_inf: float
) -> OutletType:
    """Validates a boundary combination and fills in the default outlet.

    Args:
        top: Top wall type.
        bottom: Bottom wall type.
        inlet_profile: Inlet velocity profile.
        outlet: Outlet type, or ``None`` for ``default_outlet``.
        u_inf: Mean inlet velocity in lattice units.

    Returns:
        The outlet type to use.

    Raises:
        ValueError: If a type is unknown, only one wall is periodic, or a
            parabolic inlet is combined with periodic walls or a peak velocity
            of 0.3 or more (low-Mach limit).
    """
    if outlet is None:
        outlet = default_outlet(top, bottom)
    for name, value, allowed in (
        ("outlet", outlet, OUTLET_TYPES),
        ("top", top, WALL_TYPES),
        ("bottom", bottom, WALL_TYPES),
        ("inlet_profile", inlet_profile, INLET_PROFILES),
    ):
        if value not in allowed:
            raise ValueError(f"unknown {name} {value!r}; choose from {allowed}")
    if (top == "periodic") != (bottom == "periodic"):
        raise ValueError("periodic walls must be set on top and bottom together")
    if inlet_profile == "parabolic" and top == "periodic":
        raise ValueError("a parabolic inlet needs walls, not periodic boundaries")
    if inlet_profile == "parabolic" and 1.5 * u_inf >= 0.3:
        raise ValueError("peak inlet velocity 1.5 u_inf must stay below 0.3")
    return outlet  # type: ignore[return-value]


def inlet_velocity(ny: int, u_inf: float, profile: str) -> np.ndarray:
    """Computes the inlet x velocity at each node row.

    Args:
        ny: Number of node rows.
        u_inf: Mean inlet velocity.
        profile: ``"uniform"`` or ``"parabolic"``.

    Returns:
        Velocity profile, shape (ny,).
    """
    if profile == "parabolic":
        return parabolic_profile(ny, u_inf)
    return np.full(ny, u_inf)


def apply_walls(fs: np.ndarray, fc: np.ndarray, top: str, bottom: str) -> None:
    """Imposes the top and bottom wall conditions in place.

    Args:
        fs: Streamed populations, shape (9, nx, ny), modified in place.
        fc: Post-collision populations that were streamed.
        top: Top wall type.
        bottom: Bottom wall type.
    """
    for q in range(9):
        if C[q, 1] == 1:  # enters through the bottom wall
            _wall(fs, fc, q, row=0, kind=bottom)
        elif C[q, 1] == -1:  # enters through the top wall
            _wall(fs, fc, q, row=-1, kind=top)


def _wall(fs: np.ndarray, fc: np.ndarray, q: int, row: int, kind: str) -> None:
    """Replaces the wrapped population ``q`` on one wall row.

    Args:
        fs: Streamed populations, modified in place.
        fc: Post-collision populations.
        q: Index of a population entering the domain through the wall.
        row: Node row next to the wall (0 or -1).
        kind: Wall type.
    """
    if kind == "free_slip":
        fs[q][:, row] = np.roll(fc[FLIP_Y[q]][:, row], C[q, 0])
    elif kind == "no_slip":
        fs[q][:, row] = fc[OPPOSITE[q]][:, row]
    # periodic: keep the wrapped population from the opposite wall


def apply_inlet_outlet(fs: np.ndarray, u_inlet: np.ndarray, outlet: str) -> None:
    """Imposes the inlet velocity and the outlet in place.

    Args:
        fs: Streamed populations, shape (9, nx, ny), modified in place.
        u_inlet: Inlet x velocity per node row, shape (ny,).
        outlet: ``"zero_gradient"`` or ``"pressure"``.
    """
    ny = fs.shape[2]
    u_in = np.zeros((2, ny))
    u_in[0] = u_inlet
    if outlet == "zero_gradient":
        fs[:, 0, :] = equilibrium(np.ones((1, ny)), u_in[:, None])[:, 0]
        fs[:, -1, :] = fs[:, -2, :]
        return
    rho_in, _ = _column_moments(fs[:, 1, :])
    fs[:, 0, :] = _nee(fs[:, 1, :], rho_in, u_in)
    _, u_out = _column_moments(fs[:, -2, :])
    fs[:, -1, :] = _nee(fs[:, -2, :], np.ones(ny), u_out)


def _column_moments(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Computes density and velocity of one lattice column.

    Args:
        f: Populations of the column, shape (9, ny).

    Returns:
        ``(rho, u)`` with shapes (ny,) and (2, ny).
    """
    rho = f.sum(axis=0)
    return rho, np.einsum("qd,qy->dy", C, f) / rho


def _nee(f_ref: np.ndarray, rho: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Builds boundary populations by non-equilibrium extrapolation.

    Args:
        f_ref: Populations of the neighbouring interior column, shape (9, ny).
        rho: Boundary density, shape (ny,).
        u: Boundary velocity, shape (2, ny).

    Returns:
        ``f_eq(rho, u) + (f_ref - f_eq(rho_ref, u_ref))``, shape (9, ny).
    """
    rho_ref, u_ref = _column_moments(f_ref)
    neq = f_ref - equilibrium(rho_ref[None], u_ref[:, None])[:, 0]
    return equilibrium(rho[None], u[:, None])[:, 0] + neq
