"""Demo of the one-way coupling: a NACA2412 wing section in air.

A 0.1 m chord aluminium section at 5 deg angle of attack in a 20 m/s air
stream (lattice: chord 40 cells, Re 100 for a cheap run), clamped around the
quarter-chord point. The result is written to ``data/coupling/naca2412_demo``
for the visualization module.

Run with ``poetry run python -m src.physics.coupling.demo``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.geometry import NACA4
from src.physics.coupling import (
    CouplingConfig,
    CouplingResult,
    OneWayCoupler,
    StructureSpec,
)
from src.physics.fem import ClampCircle, UnitScale, get_material
from src.physics.lbm.solver import LBMIBMSolver

OUT = Path(__file__).resolve().parents[3] / "data" / "coupling" / "naca2412_demo"


def run_demo(out: Path = OUT, max_steps: int = 20000) -> CouplingResult:
    """Runs the demo case and saves the result.

    Args:
        out: Output directory.
        max_steps: Cap on the spin-up steps.

    Returns:
        The coupled result.
    """
    chord, u_lat = 40.0, 0.05
    sim = LBMIBMSolver(nx=240, ny=121, re=100.0, u_inf=u_lat, l_ref=chord)
    body = sim.add_body(NACA4.from_code("2412", chord), (80.0, 60.0), -np.deg2rad(5))
    scale = UnitScale(dx=0.1 / chord, u_phys=20.0, u_lattice=u_lat, rho_fluid=1.225)
    coupler = OneWayCoupler(sim, CouplingConfig(scale, max_steps=max_steps))
    coupler.attach(
        body,
        StructureSpec(
            material=get_material("aluminium_6061_t6"),
            supports=(ClampCircle(radius=2.0),),
        ),
    )
    result = coupler.run(progress=True)
    result.save(out)
    return result


def main() -> None:
    """Runs the demo and prints the summary."""
    result = run_demo()
    print(json.dumps(result.to_dict(), indent=2))
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
