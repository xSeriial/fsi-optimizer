import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.geometry import Cylinder
from src.physics.coupling import (
    CouplingConfig,
    CouplingResult,
    OneWayCoupler,
    StructureSpec,
)
from src.physics.fem import ClampCircle, UnitScale, get_material
from src.physics.lbm.solver import LBMIBMSolver
from src.visualization import (
    QUANTITIES,
    animate_snapshots,
    plot_convergence,
    plot_flow,
    plot_overview,
    plot_snapshots,
    plot_structure,
    plot_structure_in_flow,
    rebuild_solver,
    save_report,
)
from src.visualization.__main__ import main as cli

SCALE = UnitScale(dx=1e-3, u_phys=1.0, u_lattice=0.05, rho_fluid=1000.0)


@pytest.fixture(scope="module")
def result():
    sim = LBMIBMSolver(nx=80, ny=41, re=20.0, u_inf=0.05, l_ref=10.0)
    body = sim.add_body(Cylinder(10.0), (25.0, 20.0))
    cfg = CouplingConfig(
        SCALE,
        max_steps=200,
        chunk=50,
        window=100,
        average_steps=60,
        sample_every=10,
        snapshot_every=20,
    )
    coupler = OneWayCoupler(sim, cfg)
    coupler.attach(body, StructureSpec(get_material("pla"), (ClampCircle(radius=2.0),)))
    with pytest.warns(RuntimeWarning):
        return coupler.run()


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


@pytest.mark.parametrize("quantity", ["speed", "vorticity", "pressure"])
def test_plot_flow(ax, result, quantity):
    mesh = plot_flow(ax, result, quantity, which="final")
    assert mesh.get_array().size == 80 * 41


@pytest.mark.parametrize("quantity", sorted(QUANTITIES))
def test_plot_structure_every_quantity(ax, result, quantity):
    body = result.bodies[0]
    cs = plot_structure(ax, body, SCALE.dx, quantity, loads=True)
    assert cs.levels.size > 1
    if QUANTITIES[quantity].envelope:
        plot_structure(ax, body, SCALE.dx, quantity, envelope=True, frame="world")
    else:
        with pytest.raises(ValueError, match="envelope"):
            plot_structure(ax, body, SCALE.dx, quantity, envelope=True)


def test_overlay_history_and_overview(ax, result):
    flow, parts = plot_structure_in_flow(ax, result, "equivalent_strain")
    assert len(parts) == 1
    fig, axes = plt.subplots(1, 3)
    plot_convergence(axes[0], result)
    plot_snapshots((axes[1], axes[2]), result.bodies[0])
    assert len(axes[1].get_lines()) >= 2
    plt.close(fig)
    overview = plot_overview(result)
    assert len(overview.axes) >= 5
    plt.close(overview)


def test_report_cli_and_animation(result, tmp_path):
    run_dir = result.save(tmp_path / "run")
    written = save_report(run_dir, formats=("png",))
    names = {p.name for p in written}
    assert {
        "overview.png",
        "flow_speed.png",
        "structure_von_mises.png",
        "structure_equivalent_strain_envelope.png",
    } <= names
    assert all(p.stat().st_size > 0 for p in written)
    with pytest.raises(ValueError):
        save_report(result)
    cli([str(run_dir), "--out", str(tmp_path / "cli"), "--animate"])
    assert (tmp_path / "cli" / "overview.png").exists()
    gif = animate_snapshots(result, tmp_path / "a.gif", quantity="displacement")
    assert gif.stat().st_size > 0


def test_rebuilt_solver_reproduces_mean_solution(result):
    body = result.bodies[0]
    solver = rebuild_solver(body, SCALE.dx)
    solver.apply_surface_forces(body.marker_points, body.marker_loads)
    res = solver.solve()
    np.testing.assert_allclose(
        res.displacement, body.displacement, atol=1e-9 * np.abs(body.displacement).max()
    )
    np.testing.assert_allclose(
        res.strain, body.strain, atol=1e-9 * np.abs(body.strain).max()
    )
    json.dumps(result.to_dict(), allow_nan=False)
    assert isinstance(
        CouplingResult.load(result.save(__import__("tempfile").mkdtemp())),
        CouplingResult,
    )


def test_envelope_with_source_is_rejected(ax, result):
    body = result.bodies[0]
    with pytest.raises(ValueError, match="source"):
        plot_structure(ax, body, SCALE.dx, "von_mises", envelope=True, source=body)
