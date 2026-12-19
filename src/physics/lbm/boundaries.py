"""LBM-IBM channel solver with selectable boundary conditions.

``ConfigurableLBMSolver`` extends ``LBMIBMSolver`` (left untouched, so the
benchmark source hashes stay valid) with:

* top and bottom walls, each ``"free_slip"`` (specular reflection, the base
  solver's behaviour), ``"no_slip"`` (half-way bounce-back) or ``"periodic"``
  (both walls together: the periodic streaming is left as is);
* a ``"uniform"`` or ``"parabolic"`` inlet velocity. The parabolic profile
  has the mean velocity ``u_inf`` and vanishes on the walls, which lie half a
  cell outside the first and last node rows (``y = -0.5`` and
  ``y = ny - 0.5``);
* the outlet: ``"zero_gradient"`` (populations copied from the last interior
  column, with an equilibrium inlet at unit density, as in the base solver)
  or ``"pressure"`` (unit density with the velocity extrapolated, and an inlet
  whose density floats to carry the pressure drop; both by non-equilibrium
  extrapolation, Guo et al. 2002). Wall friction needs a pressure drop, so
  ``outlet=None`` picks ``"pressure"`` when a wall is no-slip and
  ``"zero_gradient"`` otherwise.

The defaults reproduce ``LBMIBMSolver`` exactly.
"""

from __future__ import annotations

from typing import Literal, get_args

import numpy as np

from src.physics.lbm.solver import FLIP_Y, C, LBMIBMSolver, equilibrium

WallType = Literal["free_slip", "no_slip", "periodic"]
InletProfile = Literal["uniform", "parabolic"]
OutletType = Literal["zero_gradient", "pressure"]
WALL_TYPES: tuple[str, ...] = get_args(WallType)
INLET_PROFILES: tuple[str, ...] = get_args(InletProfile)
OUTLET_TYPES: tuple[str, ...] = get_args(OutletType)

# index of the population with the opposite velocity (bounce-back)
OPPOSITE = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])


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


class ConfigurableLBMSolver(LBMIBMSolver):
    """``LBMIBMSolver`` with selectable wall and inlet boundary conditions.

    Attributes:
        top: Boundary type of the top wall (``y = ny - 1``).
        bottom: Boundary type of the bottom wall (``y = 0``).
        inlet_profile: ``"uniform"`` or ``"parabolic"`` inlet velocity.
        outlet: ``"zero_gradient"`` or ``"pressure"``.
    """

    def __init__(
        self,
        *args: object,
        top: WallType = "free_slip",
        bottom: WallType = "free_slip",
        inlet_profile: InletProfile = "uniform",
        outlet: OutletType | None = None,
        **kwargs: object,
    ) -> None:
        """Validates the boundary types and initialises the base solver.

        Args:
            *args: Positional arguments of ``LBMIBMSolver``.
            top: Top wall type.
            bottom: Bottom wall type.
            inlet_profile: Inlet velocity profile.
            outlet: Outlet type; ``None`` uses ``default_outlet``.
            **kwargs: Keyword arguments of ``LBMIBMSolver``.

        Raises:
            ValueError: If a type is unknown, only one wall is periodic, or a
                parabolic inlet is combined with periodic walls or a peak
                velocity of 0.3 or more (low-Mach limit).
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
        self.top, self.bottom, self.inlet_profile = top, bottom, inlet_profile
        self.outlet: OutletType = outlet
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        if inlet_profile == "parabolic" and 1.5 * self.u_inf >= 0.3:
            raise ValueError("peak inlet velocity 1.5 u_inf must stay below 0.3")

    @property
    def default_boundaries(self) -> bool:
        """Tells whether the boundaries equal those of ``LBMIBMSolver``.

        Returns:
            ``True`` for free-slip walls, a uniform inlet and a zero-gradient
            outlet.
        """
        return (self.top, self.bottom, self.inlet_profile, self.outlet) == (
            "free_slip",
            "free_slip",
            "uniform",
            "zero_gradient",
        )

    def inlet_velocity(self) -> np.ndarray:
        """Computes the inlet x velocity at each node row.

        Returns:
            Velocity profile, shape (ny,).
        """
        if self.inlet_profile == "parabolic":
            return parabolic_profile(self.ny, self.u_inf)
        return np.full(self.ny, self.u_inf)

    def reset(self) -> None:
        """Resets the fluid to the inlet profile everywhere and clears forces."""
        super().reset()
        if self.inlet_profile != "uniform":
            u = np.zeros((2, self.nx, self.ny))
            u[0] = self.inlet_velocity()[None, :]
            self.f = equilibrium(np.ones((self.nx, self.ny)), u)
            self.post_collision = self.f

    def apply_walls(self, fs: np.ndarray, fc: np.ndarray) -> None:  # type: ignore[override]
        """Imposes the selected top and bottom wall conditions in place.

        Args:
            fs: Streamed populations, modified in place.
            fc: Post-collision populations that were streamed.
        """
        if self.default_boundaries:
            LBMIBMSolver.apply_walls(fs, fc)
            return
        for q in range(9):
            if C[q, 1] == 1:  # enters through the bottom wall
                self._wall(fs, fc, q, row=0, kind=self.bottom)
            elif C[q, 1] == -1:  # enters through the top wall
                self._wall(fs, fc, q, row=-1, kind=self.top)

    @staticmethod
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

    def apply_inlet_outlet(self, fs: np.ndarray) -> None:
        """Imposes the selected inlet and outlet in place.

        Args:
            fs: Streamed populations, modified in place.
        """
        if self.default_boundaries:
            super().apply_inlet_outlet(fs)
            return
        u_in = np.zeros((2, self.ny))
        u_in[0] = self.inlet_velocity()
        if self.outlet == "zero_gradient":
            fs[:, 0, :] = equilibrium(np.ones((1, self.ny)), u_in[:, None])[:, 0]
            fs[:, -1, :] = fs[:, -2, :]
            return
        rho_in, _ = _column_moments(fs[:, 1, :])
        fs[:, 0, :] = _nee(fs[:, 1, :], rho_in, u_in)
        _, u_out = _column_moments(fs[:, -2, :])
        fs[:, -1, :] = _nee(fs[:, -2, :], np.ones(self.ny), u_out)

    def boundaries(self) -> dict[str, str]:
        """Describes the boundary conditions.

        Returns:
            ``{"top", "bottom", "inlet_profile", "outlet"}`` types.
        """
        return {
            "top": self.top,
            "bottom": self.bottom,
            "inlet_profile": self.inlet_profile,
            "outlet": self.outlet,
        }
