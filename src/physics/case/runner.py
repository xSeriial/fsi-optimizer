"""Building and running a case.

``build_case`` derives the lattice set-up, creates an ``LBMSolver``
with the case's boundary conditions, places the bodies and attaches their
structural models to a ``OneWayCoupler``. ``run_case`` runs it and optionally
saves the result together with ``case.json`` and ``lattice.json``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from src.physics.case.setup import (
    LatticeSetup,
    coupling_config,
    derive,
    structure_specs,
)
from src.physics.case.spec import CaseSpec
from src.physics.coupling import CouplingResult, OneWayCoupler, ProgressCallback
from src.physics.lbm.solver import LBMSolver


@dataclass
class CaseBuild:
    """A case ready to run.

    Attributes:
        case: The case.
        setup: Its lattice set-up.
        sim: The fluid solver with all bodies placed.
        coupler: The coupler with the structural models attached.
        body_ids: Solver body id by body name.
    """

    case: CaseSpec
    setup: LatticeSetup
    sim: LBMSolver
    coupler: OneWayCoupler
    body_ids: dict[str, int]


def build_case(case: CaseSpec) -> CaseBuild:
    """Sets up the solver and coupler of a case without running it.

    This also validates what ``derive`` cannot: body overlaps and supports
    that fix no mesh node.

    Args:
        case: The case.

    Returns:
        The built case.

    Raises:
        ValueError: If the case is invalid.
    """
    setup = derive(case)
    sim = LBMSolver(
        nx=setup.nx,
        ny=setup.ny,
        re=setup.re_simulated,
        u_inf=setup.u_lattice,
        l_ref=setup.l_ref,
        ibm_iterations=case.numerics.ibm_iterations,
        marker_spacing=case.numerics.marker_spacing,
        top=case.boundaries.top,
        bottom=case.boundaries.bottom,
        inlet_profile=case.inflow.profile,
        outlet=case.boundaries.resolved_outlet,
    )
    body_ids = {}
    for body, placement in zip(case.bodies, setup.bodies, strict=True):
        try:
            body_ids[body.name] = sim.add_body(
                body.lattice_geometry(setup.dx),
                placement.position,
                placement.angle,
                anchors=placement.anchors,
            )
        except ValueError as exc:
            raise ValueError(f"body {body.name!r}: {exc}") from exc
    coupler = OneWayCoupler(sim, coupling_config(case, setup))
    for name, spec in structure_specs(case, setup).items():
        try:
            coupler.attach(body_ids[name], spec)
        except ValueError as exc:
            raise ValueError(f"structure of body {name!r}: {exc}") from exc
    return CaseBuild(case, setup, sim, coupler, body_ids)


def save_case_files(build: CaseBuild, directory: str | Path) -> Path:
    """Writes ``case.json`` and ``lattice.json`` (with the body id map).

    Args:
        build: The built case.
        directory: Output directory; created if missing.

    Returns:
        The directory path.
    """
    out = Path(directory)
    build.case.save(out / "case.json")
    lattice = {**build.setup.to_dict(), "body_ids": build.body_ids}
    (out / "lattice.json").write_text(json.dumps(lattice, indent=2) + "\n")
    return out


def run_case(
    case: CaseSpec,
    out: str | Path | None = None,
    progress: bool = False,
    on_progress: ProgressCallback | None = None,
    field_every: int = 10,
    max_steps: int | None = None,
) -> CouplingResult:
    """Builds and runs a case.

    Args:
        case: The case.
        out: Optional output directory for the result and the case files.
        progress: Whether to show progress bars.
        on_progress: Optional ``OneWayCoupler.run`` progress callback.
        field_every: Velocity field every ``field_every``-th event.
        max_steps: Optional override of ``numerics.run.max_steps``.

    Returns:
        The coupled result (body ids as in ``CaseBuild.body_ids``).

    Raises:
        ValueError: If the case is invalid or no body has a structure.
    """
    if max_steps is not None:
        run = replace(case.numerics.run, max_steps=max_steps)
        case = replace(case, numerics=replace(case.numerics, run=run))
    build = build_case(case)
    if not build.coupler.structures:
        raise ValueError("give at least one body a structure to run a coupled case")
    result = build.coupler.run(
        progress=progress, on_progress=on_progress, field_every=field_every
    )
    if out is not None:
        result.save(out)
        save_case_files(build, out)
    return result
