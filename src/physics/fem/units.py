"""Conversion between LBM lattice units and SI units.

The LBM solver works with ``dx = dt = 1`` and unit reference density. A
``UnitScale`` fixes the physical cell size, the physical free-stream velocity
and the fluid density, which determines the time step and all derived scales.
Forces in 2D are per unit depth (N/m).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UnitScale:
    """Lattice-to-SI scale of a 2D LBM run.

    Attributes:
        dx: Physical size of one lattice cell in m.
        u_phys: Physical free-stream velocity in m/s.
        u_lattice: Free-stream velocity of the LBM run in lattice units.
        rho_fluid: Physical fluid density in kg/m^3 (lattice density 1).
    """

    dx: float
    u_phys: float
    u_lattice: float
    rho_fluid: float = 1.225

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If any parameter is not positive.
        """
        for name in ("dx", "u_phys", "u_lattice", "rho_fluid"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive")

    @property
    def dt(self) -> float:
        """Returns the physical time step ``u_lattice dx / u_phys`` in s."""
        return self.u_lattice * self.dx / self.u_phys

    def length(self, value: float | np.ndarray) -> float | np.ndarray:
        """Converts lengths from lattice cells to m.

        Args:
            value: Length(s) in lattice cells.

        Returns:
            Length(s) in m.
        """
        return value * self.dx

    def velocity(self, value: float | np.ndarray) -> float | np.ndarray:
        """Converts velocities from lattice units to m/s.

        Args:
            value: Velocity in lattice units.

        Returns:
            Velocity in m/s.
        """
        return value * self.dx / self.dt

    def pressure(self, value: float | np.ndarray) -> float | np.ndarray:
        """Converts pressure / stress from lattice units to Pa.

        Args:
            value: Pressure in lattice units.

        Returns:
            Pressure in Pa (``rho dx^2 / dt^2`` per lattice unit).
        """
        return value * self.rho_fluid * self.dx**2 / self.dt**2

    def force_per_depth(self, value: float | np.ndarray) -> float | np.ndarray:
        """Converts 2D lattice forces to physical force per unit depth.

        Args:
            value: Force (e.g. marker force times marker volume) in lattice
                units.

        Returns:
            Force per unit span in N/m (``rho dx^3 / dt^2`` per lattice unit).
        """
        return value * self.rho_fluid * self.dx**3 / self.dt**2

    def viscosity(self, value: float) -> float:
        """Converts kinematic viscosity from lattice units to m^2/s.

        Args:
            value: Kinematic viscosity in lattice units.

        Returns:
            Kinematic viscosity in m^2/s.
        """
        return value * self.dx**2 / self.dt
