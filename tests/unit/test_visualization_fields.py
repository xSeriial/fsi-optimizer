import numpy as np
import pytest

from src.physics.fem import UnitScale
from src.visualization import lattice_axes, pressure, speed, vorticity

SCALE = UnitScale(dx=0.01, u_phys=2.0, u_lattice=0.05, rho_fluid=1000.0)


def _grid(nx=21, ny=17):
    x, y = np.meshgrid(np.arange(nx) - 10.0, np.arange(ny) - 8.0, indexing="ij")
    return x, y


def test_vorticity_of_solid_body_rotation_and_uniform_flow():
    x, y = _grid()
    omega = 1e-3
    u = np.stack([-omega * y, omega * x])
    np.testing.assert_allclose(vorticity(u), 2 * omega)
    np.testing.assert_allclose(vorticity(u, SCALE), 2 * omega / SCALE.dt)
    uniform = np.stack([np.full_like(x, 0.05), np.zeros_like(x)])
    np.testing.assert_allclose(vorticity(uniform), 0.0, atol=1e-15)


def test_speed_pressure_and_mask():
    x, _ = _grid()
    u = np.stack([np.full_like(x, 0.03), np.full_like(x, 0.04)])
    assert np.allclose(speed(u), 0.05)
    assert np.allclose(speed(u, SCALE), 2.0)
    mask = np.zeros_like(x, dtype=bool)
    mask[3, 4] = True
    assert speed(u, mask=mask).mask[3, 4]
    rho = np.full_like(x, 1.003)
    np.testing.assert_allclose(pressure(rho), 0.001)
    assert pressure(rho, SCALE)[0, 0] == pytest.approx(SCALE.pressure(0.001))


def test_lattice_axes():
    x, y = lattice_axes(4, 3, 0.5)
    np.testing.assert_allclose(x, [0, 0.5, 1.0, 1.5])
    np.testing.assert_allclose(y, [0, 0.5, 1.0])
