"""Derivation of the lattice set-up from a physical case.

The cell size follows from the resolution, ``dx = L_ref / cells_per_length``,
and the time step from the lattice velocity, ``dt = u_lattice dx / U``. The
lattice viscosity reproduces the physical Reynolds number unless
``numerics.re_override`` sets another one; both numbers and their ratio are
reported so the mismatch is visible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.physics.case.spec import CaseSpec
from src.physics.coupling import CouplingConfig, StructureSpec
from src.physics.fem import UnitScale

CS2 = 1.0 / 3.0
TAU_MIN = 0.51  # BGK stability margin above 0.5
MIN_CELLS = 8  # smallest lattice extent
MIN_BODY_CELLS = 10.0  # warn below this resolution of a body
EDGE_CLEARANCE = 2.0  # IBM stencil clearance to the lattice edge in cells


@dataclass(frozen=True)
class BodyPlacement:
    """A body converted to lattice units.

    Attributes:
        name: Body name.
        position: Reference point in lattice cells.
        angle: Counter-clockwise rotation in radians (solver convention).
        reference_length: Reference length in cells.
        bbox: Placed bounding box ``(xmin, ymin, xmax, ymax)`` in cells.
    """

    name: str
    position: tuple[float, float]
    angle: float
    reference_length: float
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class LatticeSetup:
    """Lattice parameters derived from a ``CaseSpec``.

    Attributes:
        dx: Cell size in m.
        dt: Time step in s.
        nx: Lattice nodes in x.
        ny: Lattice nodes in y.
        l_ref: Reference length in cells.
        u_lattice: Inlet (mean) velocity in lattice units.
        re_physical: Reynolds number of the physical case.
        re_simulated: Reynolds number of the lattice run.
        nu: Lattice kinematic viscosity.
        tau: BGK relaxation time.
        mach: Peak inlet Mach number.
        scale: Lattice-to-SI scale.
        bodies: Bodies in lattice units, in case order.
        warnings: Non-fatal remarks (Re override, coarse bodies).
    """

    dx: float
    dt: float
    nx: int
    ny: int
    l_ref: float
    u_lattice: float
    re_physical: float
    re_simulated: float
    nu: float
    tau: float
    mach: float
    scale: UnitScale
    bodies: tuple[BodyPlacement, ...]
    warnings: tuple[str, ...] = field(default=())

    @property
    def re_ratio(self) -> float:
        """Returns ``re_simulated / re_physical`` (1 when they match)."""
        return self.re_simulated / self.re_physical

    @property
    def cells(self) -> int:
        """Returns the number of lattice nodes."""
        return self.nx * self.ny

    @property
    def nu_simulated_physical(self) -> float:
        """Returns the lattice viscosity converted to m^2/s."""
        return float(self.scale.viscosity(self.nu))

    def to_dict(self) -> dict[str, Any]:
        """Serialises the set-up for reports, the UI and agents.

        Returns:
            JSON-compatible dictionary.
        """
        return {
            "dx": self.dx,
            "dt": self.dt,
            "nx": self.nx,
            "ny": self.ny,
            "cells": self.cells,
            "l_ref": self.l_ref,
            "u_lattice": self.u_lattice,
            "re_physical": self.re_physical,
            "re_simulated": self.re_simulated,
            "re_ratio": self.re_ratio,
            "nu": self.nu,
            "nu_simulated_physical": self.nu_simulated_physical,
            "tau": self.tau,
            "mach": self.mach,
            "bodies": [
                {
                    "name": b.name,
                    "position": list(b.position),
                    "angle": b.angle,
                    "reference_length": b.reference_length,
                    "bbox": list(b.bbox),
                }
                for b in self.bodies
            ],
            "warnings": list(self.warnings),
        }

    def rows(self) -> list[tuple[str, str]]:
        """Formats the key numbers as labelled rows (CLI report and UI table).

        Returns:
            ``(label, value)`` rows, without the warnings.
        """
        return [
            ("Lattice", f"{self.nx} × {self.ny} ({self.cells:,} cells)"),
            ("dx / dt", f"{self.dx:.4g} m / {self.dt:.4g} s"),
            ("Reference length", f"{self.l_ref:.4g} cells"),
            ("Lattice velocity", f"{self.u_lattice:.4g}"),
            ("Mach / tau", f"{self.mach:.3f} / {self.tau:.4f}"),
            ("Re physical", f"{self.re_physical:.4g}"),
            ("Re simulated", f"{self.re_simulated:.4g} (ratio {self.re_ratio:.3g})"),
        ]

    def summary(self) -> str:
        """Formats a short human-readable report.

        Returns:
            Multi-line text: one aligned line per ``rows()`` entry, then one
            line per warning.
        """
        rows = self.rows()
        width = max(len(label) for label, _ in rows)
        lines = [f"{label:<{width}}  {value}" for label, value in rows]
        lines += [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)


def max_reynolds(l_ref: float, u_lattice: float, tau_min: float = TAU_MIN) -> float:
    """Computes the highest Reynolds number a lattice can run stably.

    Args:
        l_ref: Reference length in cells.
        u_lattice: Velocity in lattice units.
        tau_min: Smallest admissible relaxation time.

    Returns:
        ``u l_ref / nu_min`` with ``nu_min = (tau_min - 0.5) cs^2``.
    """
    return u_lattice * l_ref / ((tau_min - 0.5) * CS2)


def derive(case: CaseSpec) -> LatticeSetup:
    """Converts a physical case to lattice parameters and checks them.

    Args:
        case: The case.

    Returns:
        The lattice set-up.

    Raises:
        ValueError: If the lattice is too small, the relaxation time is too
            close to 0.5 (unstable), the peak Mach number is too high, or a
            body comes within ``EDGE_CLEARANCE`` cells of the lattice edge.
    """
    num = case.numerics
    l_ref_m = case.reference_length
    dx = l_ref_m / num.cells_per_length
    l_ref = float(num.cells_per_length)
    nx = round(case.domain.length / dx)
    ny = round(case.domain.height / dx)
    notes: list[str] = []
    sizes = (("length", case.domain.length, nx), ("height", case.domain.height, ny))
    for label, size, n in sizes:
        if not math.isclose(n * dx, size, rel_tol=1e-6):
            notes.append(
                f"domain {label} {size:.4g} m is not a multiple of dx; "
                f"the lattice spans {n * dx:.4g} m"
            )
    if min(nx, ny) < MIN_CELLS:
        raise ValueError(f"lattice {nx} x {ny} is too small; increase cells_per_length")
    u = num.u_lattice
    peak = 1.5 * u if case.inflow.profile == "parabolic" else u
    mach = peak / math.sqrt(CS2)
    if peak >= 0.3:
        raise ValueError(
            f"peak inlet velocity {peak:.3g} (lattice) exceeds the low-Mach "
            "limit 0.3; lower u_lattice"
        )
    re_phys = case.reynolds
    re_sim = num.re_override if num.re_override is not None else re_phys
    nu = u * l_ref / re_sim
    tau = 0.5 + nu / CS2
    if tau < TAU_MIN:
        raise ValueError(
            f"tau = {tau:.5f} < {TAU_MIN} is unstable for Re = {re_sim:.4g}: "
            f"this lattice runs at most Re = {max_reynolds(l_ref, u):.4g}. "
            "Set numerics.re_override or raise cells_per_length/u_lattice."
        )
    scale = UnitScale(
        dx=dx, u_phys=case.inflow.velocity, u_lattice=u, rho_fluid=case.fluid.density
    )
    if case.inflow.profile == "parabolic" and "free_slip" in (
        case.boundaries.top,
        case.boundaries.bottom,
    ):
        notes.append("a parabolic inlet next to a free-slip wall will flatten")
    if not math.isclose(re_sim, re_phys, rel_tol=1e-9):
        notes.append(
            f"Re override: simulating Re = {re_sim:.4g} instead of the physical "
            f"{re_phys:.4g} (viscosity x{re_phys / re_sim:.3g})"
        )
    bodies = []
    for body in case.bodies:
        geom = body.lattice_geometry(dx)
        # the domain [0, L] spans node indices -0.5 .. n - 0.5 (half-way walls)
        pos = (body.position[0] / dx - 0.5, body.position[1] / dx - 0.5)
        angle = -np.deg2rad(body.angle_of_attack)
        bbox = tuple(float(v) for v in geom.placed(pos, angle).bbox())
        c = EDGE_CLEARANCE
        if bbox[0] < c or bbox[1] < c or bbox[2] > nx - 1 - c or bbox[3] > ny - 1 - c:
            raise ValueError(
                f"body {body.name!r} must lie at least {c:g} cells "
                f"({c * dx:.3g} m) inside the domain; its box spans "
                f"x {bbox[0] * dx:.4g}..{bbox[2] * dx:.4g} m, "
                f"y {bbox[1] * dx:.4g}..{bbox[3] * dx:.4g} m"
            )
        if geom.reference_length < MIN_BODY_CELLS:
            notes.append(
                f"body {body.name!r} spans only {geom.reference_length:.3g} cells; "
                "raise cells_per_length for accurate forces"
            )
        bodies.append(
            BodyPlacement(
                body.name, pos, float(angle), float(geom.reference_length), bbox
            )
        )
    return LatticeSetup(
        dx=dx,
        dt=scale.dt,
        nx=nx,
        ny=ny,
        l_ref=l_ref,
        u_lattice=u,
        re_physical=re_phys,
        re_simulated=re_sim,
        nu=nu,
        tau=tau,
        mach=mach,
        scale=scale,
        bodies=tuple(bodies),
        warnings=tuple(notes),
    )


def coupling_config(case: CaseSpec, setup: LatticeSetup) -> CouplingConfig:
    """Builds the coupling run settings of a case.

    Args:
        case: The case.
        setup: Its derived lattice set-up.

    Returns:
        The coupling configuration.
    """
    run = case.numerics.run
    return CouplingConfig(
        setup.scale,
        max_steps=run.max_steps,
        chunk=run.chunk,
        window=run.window,
        rtol=run.rtol,
        average_steps=run.average_steps,
        sample_every=run.sample_every,
        snapshot_every=run.snapshot_every,
    )


def structure_specs(case: CaseSpec, setup: LatticeSetup) -> dict[str, StructureSpec]:
    """Converts the structural models of a case to lattice-frame specs.

    Args:
        case: The case.
        setup: Its derived lattice set-up.

    Returns:
        ``StructureSpec`` by body name, for bodies with a structure.
    """
    out = {}
    for body in case.bodies:
        s = body.structure
        if s is None:
            continue
        mesh_h = 1.0 if s.mesh_size is None else s.mesh_size / setup.dx
        out[body.name] = StructureSpec(
            material=s.material,
            supports=body.lattice_supports(setup.dx),
            mode=s.mode,
            thickness=s.thickness,
            mesh_h=mesh_h,
        )
    return out
