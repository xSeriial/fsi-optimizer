"""Physical consistency of the one-way LBM -> FEM coupling."""

import numpy as np
import pytest

from src.geometry import Cylinder, Rectangle
from src.physics.coupling import CouplingConfig, OneWayCoupler, StructureSpec
from src.physics.fem import ClampCircle, ClampWall, UnitScale, get_material
from src.physics.lbm.solver import LBMSolver

SPEC = StructureSpec(get_material("aluminium_6061_t6"), (ClampCircle(radius=2.0),))


def _run(u_phys=1.0, snapshot_every=10):
    sim = LBMSolver(nx=100, ny=51, re=20.0, u_inf=0.05, l_ref=12.0)
    body = sim.add_body(Cylinder(12.0), (30.0, 25.0))
    scale = UnitScale(dx=1e-3, u_phys=u_phys, u_lattice=0.05, rho_fluid=1000.0)
    cfg = CouplingConfig(
        scale,
        max_steps=300,
        chunk=50,
        window=100,
        average_steps=100,
        sample_every=10,
        snapshot_every=snapshot_every,
    )
    coupler = OneWayCoupler(sim, cfg)
    coupler.attach(body, SPEC)
    with pytest.warns(RuntimeWarning, match="not steady"):
        result = coupler.run()
    return coupler, result


@pytest.fixture(scope="module")
def run():
    return _run()


def test_reactions_balance_mean_hydrodynamic_force(run):
    coupler, result = run
    body = result.bodies[0]
    mean = coupler._solve(0, body.marker_loads)
    reaction = mean.reaction.reshape(-1, 2).sum(0)
    scale = np.abs(body.force_mean).max()
    np.testing.assert_allclose(reaction, -body.force_mean, atol=1e-9 * scale)
    # the mean drag matches the mean Cd: F = Cd q D (N per m span, unit thickness)
    q_d = 0.5 * 1000.0 * 1.0**2 * 12 * 1e-3
    assert body.force_mean[0] == pytest.approx(body.cd * q_d, rel=0.02)


def test_mean_solution_equals_mean_of_snapshots(run):
    coupler, result = run
    body = result.bodies[0]
    assert len(body.snapshots) == 10  # every sample is a snapshot
    np.testing.assert_allclose(body.snapshot_loads.mean(0), body.marker_loads)
    disp = [coupler._solve(0, f).displacement for f in body.snapshot_loads]
    np.testing.assert_allclose(
        np.mean(disp, axis=0), body.displacement, atol=1e-9 * np.abs(disp).max()
    )
    assert np.all(body.von_mises_envelope >= body.von_mises)
    assert body.peak["max_von_mises_pa"] >= body.mean_summary["max_von_mises_pa"]
    assert body.peak["max_displacement_m"] == pytest.approx(
        max(r["max_displacement_m"] for r in body.snapshots + [body.mean_summary])
    )


def test_doubling_velocity_quadruples_loads_and_stress(run):
    _, slow = run
    _, fast = _run(u_phys=2.0)
    a, b = slow.bodies[0], fast.bodies[0]
    np.testing.assert_allclose(b.force_mean, 4 * a.force_mean, rtol=1e-10)
    np.testing.assert_allclose(b.von_mises, 4 * a.von_mises, rtol=1e-8)
    np.testing.assert_allclose(
        b.displacement, 4 * a.displacement, rtol=1e-8, atol=1e-20
    )
    assert b.cd == pytest.approx(a.cd)


def test_wall_mounted_flap_bends_downstream_from_its_clamped_base():
    sim = LBMSolver(nx=120, ny=40, re=20.0, u_inf=0.05, l_ref=8.0, bottom="no_slip")
    flap = sim.add_body(Rectangle(4.0, 20.0), (30.0, 9.5), anchors=("bottom",))
    scale = UnitScale(dx=1e-3, u_phys=0.01, u_lattice=0.05, rho_fluid=1000.0)
    cfg = CouplingConfig(scale, max_steps=400, chunk=100, window=200, average_steps=100)
    clamp = ClampWall("bottom").resolve((30.0, 9.5), 0.0, -0.25)
    coupler = OneWayCoupler(sim, cfg)
    coupler.attach(flap, StructureSpec(get_material("pla"), (clamp,)))
    with pytest.warns(RuntimeWarning, match="not steady"):
        result = coupler.run()
    body = result.bodies[flap]
    assert body.force_mean[0] > 0
    disp = np.linalg.norm(body.displacement, axis=1)
    y = body.nodes[:, 1]
    assert disp[np.isclose(y, y.min())].max() == 0.0  # fixed at the wall
    tip = np.isclose(y, y.max())
    assert disp[tip].min() > 0.5 * disp.max()  # the free tip moves most
    assert body.displacement[tip, 0].min() > 0  # downstream
