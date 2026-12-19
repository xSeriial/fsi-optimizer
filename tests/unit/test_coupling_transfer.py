import numpy as np
import pytest

from src.geometry import NACA4, Cylinder
from src.physics.coupling import ForceAccumulator, body_loads
from src.physics.fem import UnitScale
from src.physics.lbm.solver import LBMIBMSolver

SCALE = UnitScale(dx=0.01, u_phys=2.0, u_lattice=0.05, rho_fluid=1000.0)


@pytest.fixture(scope="module")
def airfoil_sim():
    sim = LBMIBMSolver(nx=120, ny=61, re=20.0, u_inf=0.05, l_ref=30.0)
    body = sim.add_body(NACA4.from_code("2412", 30.0), (40.0, 30.0), -0.2)
    sim.run(200)
    return sim, body


def test_loads_conserve_force_and_torque(airfoil_sim):
    sim, body_id = airfoil_sim
    body = sim.bodies[body_id]
    points, forces = body_loads(body, SCALE)
    fx, fy, torque = sim.forces(body_id)
    c, s = np.cos(body.placed.angle), np.sin(body.placed.angle)
    expected = np.array([c * fx + s * fy, -s * fx + c * fy])  # rotate into body
    np.testing.assert_allclose(forces.sum(0), SCALE.force_per_depth(expected))
    moment = np.sum(points[:, 0] * forces[:, 1] - points[:, 1] * forces[:, 0])
    assert moment == pytest.approx(SCALE.force_per_depth(torque) * SCALE.dx)
    # markers sit on the outline in the body frame (in metres)
    geom = body.placed.geometry
    sdf = geom.sdf(points[:, 0] / SCALE.dx, points[:, 1] / SCALE.dx)
    assert np.abs(sdf).max() < 0.05


def test_drag_points_downstream():
    sim = LBMIBMSolver(nx=100, ny=51, re=20.0, u_inf=0.05, l_ref=10.0)
    body = sim.add_body(Cylinder(10.0), (30.0, 25.0))
    sim.run(100)
    _, forces = body_loads(sim.bodies[body], SCALE)
    assert forces.sum(0)[0] > 0


def test_accumulator_mean_and_validation():
    acc = ForceAccumulator()
    with pytest.raises(ValueError):
        acc.mean()
    acc.add(np.ones((3, 2)))
    acc.add(3 * np.ones((3, 2)))
    np.testing.assert_allclose(acc.mean(), 2.0)
    assert acc.count == 2
    with pytest.raises(ValueError):
        acc.add(np.ones((4, 2)))
