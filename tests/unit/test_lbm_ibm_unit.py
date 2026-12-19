"""Unit tests: individual LBM and IBM components in isolation."""

import numpy as np
import pytest

from src.physics.lbm.ibm import peskin_delta
from src.physics.lbm.lattice import CS2, FLIP_Y, C, W, equilibrium
from src.physics.lbm.solver import LBMIBMCylinder


@pytest.fixture
def sim() -> LBMIBMCylinder:
    return LBMIBMCylinder(nx=64, ny=48, diameter=8.0, center=(24.0, 24.0))


def test_default_lattice_and_reynolds():
    s = LBMIBMCylinder()
    assert (s.nx, s.ny) == (256, 128)
    assert s.u_inf * s.diameter / s.nu == pytest.approx(40.0)
    assert s.tau == pytest.approx(0.5 + 3 * s.nu)


def test_lattice_isotropy():
    # Weights sum to 1; first moment 0; second moment is cs^2 * identity.
    assert W.sum() == pytest.approx(1.0)
    assert np.allclose((W[:, None] * C).sum(axis=0), 0)
    assert np.allclose(np.einsum("q,qa,qb->ab", W, C, C), CS2 * np.eye(2))


def test_equilibrium_moments():
    rng = np.random.default_rng(0)
    rho = 1 + 0.1 * rng.random((5, 4))
    u = 0.05 * rng.standard_normal((2, 5, 4))
    feq = equilibrium(rho, u)
    assert np.allclose(feq.sum(axis=0), rho)
    assert np.allclose(np.einsum("qd,qxy->dxy", C, feq), rho * u)
    # Momentum flux: rho*cs^2*delta_ab + rho*u_a*u_b
    pi = np.einsum("qa,qb,qxy->abxy", C, C, feq)
    expected = rho * (np.eye(2)[:, :, None, None] / 3 + u[:, None] * u[None])
    assert np.allclose(pi, expected, atol=1e-12)


def test_streaming_moves_each_population_along_its_velocity(sim):
    for q in range(9):
        fc = np.zeros((9, sim.nx, sim.ny))
        fc[q, 10, 10] = 1.0
        fs = sim.stream(fc)
        assert fs[q, 10 + C[q, 0], 10 + C[q, 1]] == 1.0
        assert fs.sum() == 1.0


def test_collision_conserves_mass_and_momentum(sim):
    rng = np.random.default_rng(1)
    f = equilibrium(np.ones((sim.nx, sim.ny)), np.zeros((2, sim.nx, sim.ny)))
    f = f * (1 + 0.05 * rng.standard_normal(f.shape))
    fc = sim.collide(f)
    assert np.allclose(fc.sum(axis=0), f.sum(axis=0))
    assert np.allclose(np.einsum("qd,qxy->dxy", C, fc), np.einsum("qd,qxy->dxy", C, f))


def test_equilibrium_is_collision_fixed_point(sim):
    u = np.zeros((2, sim.nx, sim.ny))
    u[0], u[1] = 0.04, -0.01
    f = equilibrium(np.ones((sim.nx, sim.ny)), u)
    assert np.allclose(sim.collide(f), f)


def test_peskin_delta_partition_of_unity_and_first_moment():
    x = np.linspace(0, 1, 11)
    nodes = range(-1, 3)
    assert np.allclose(sum(peskin_delta(x - k) for k in nodes), 1.0)
    assert np.allclose(sum((k - x) * peskin_delta(x - k) for k in nodes), 0, atol=1e-12)
    assert peskin_delta(np.array([2.0, -2.5]))[0] == pytest.approx(0, abs=1e-12)


def test_interpolation_is_exact_for_linear_fields(sim):
    x, y = np.meshgrid(np.arange(sim.nx), np.arange(sim.ny), indexing="ij")
    field = np.stack([1.0 + 0.3 * x - 0.2 * y, -2.0 + 0.1 * x + 0.5 * y])
    got = sim._interpolate(field, sim._stencil())
    mx, my = sim.markers.T
    assert np.allclose(got[:, 0], 1.0 + 0.3 * mx - 0.2 * my)
    assert np.allclose(got[:, 1], -2.0 + 0.1 * mx + 0.5 * my)


def test_spreading_conserves_total_force(sim):
    rng = np.random.default_rng(2)
    marker_values = rng.standard_normal((len(sim.markers), 2))
    grid = sim._spread(marker_values, sim._stencil())
    assert np.allclose(
        grid.sum(axis=(1, 2)), (marker_values * sim.marker_volume[:, None]).sum(axis=0)
    )


def test_interpolation_and_spreading_are_adjoint(sim):
    rng = np.random.default_rng(3)
    st = sim._stencil()
    u = rng.standard_normal((2, sim.nx, sim.ny))
    F = rng.standard_normal((len(sim.markers), 2))
    lhs = (sim._interpolate(u, st) * F * sim.marker_volume[:, None]).sum()
    rhs = (u * sim._spread(F, st)).sum()
    assert lhs == pytest.approx(rhs)


def test_free_slip_wall_reflects_wall_normal_populations(sim):
    # A population heading into the bottom wall (0,-1) at y=0 re-enters as (0,+1).
    fc = np.zeros((9, sim.nx, sim.ny))
    q_down, q_up = 4, 2
    assert FLIP_Y[q_down] == q_up
    fc[q_down, 7, 0] = 1.0
    fs = sim.stream(fc)
    sim.apply_walls(fs, fc)
    assert fs[q_up, 7, 0] == 1.0
    # ...and tangential momentum is unchanged: a diagonal one keeps its cx.
    fc = np.zeros((9, sim.nx, sim.ny))
    fc[8, 7, 0] = 1.0  # (+1,-1)
    fs = sim.stream(fc)
    sim.apply_walls(fs, fc)
    assert fs[5, 8, 0] == 1.0  # (+1,+1)


def test_inlet_imposes_freestream_velocity(sim):
    fs = np.random.default_rng(4).random((9, sim.nx, sim.ny))
    sim.apply_inlet_outlet(fs)
    rho = fs[:, 0].sum(axis=0)
    ux = np.einsum("q,qy->y", C[:, 0], fs[:, 0]) / rho
    assert np.allclose(ux, sim.u_inf)
    assert np.allclose(fs[:, -1], fs[:, -2])


@pytest.mark.parametrize("spacing", [1.0, 0.75, 0.5])
def test_marker_weights_give_near_unit_operator_gain(spacing):
    """interp(spread(c)) ~ c within 3% and all weights positive, any spacing."""
    s = LBMIBMCylinder(marker_spacing=spacing)
    st = s._stencil()
    ones = np.ones((len(s.markers), 2))
    gain = s._interpolate(s._spread(ones, st), st)
    assert np.allclose(gain, 1.0, atol=0.03)
    assert (s.marker_volume > 0).all()


def test_dense_markers_do_not_make_the_solver_diverge():
    """Regression: an exact A v = 1 solve gave weights of +-800 at spacing 0.5."""
    s = LBMIBMCylinder(
        nx=96, ny=64, diameter=10.0, center=(28.0, 32.0), marker_spacing=0.5
    )
    s.run(150)
    assert np.isfinite(s.f).all()
    assert s.max_mach() < 0.3


def test_recirculation_length_interpolates_the_zero_crossing(sim):
    """A linear u_x profile crossing zero at a known sub-cell position."""
    rear = sim.center[0] + sim.diameter / 2
    x_zero = rear + 3.37
    ux = 0.01 * (np.arange(sim.nx) - x_zero)[:, None] * np.ones((1, sim.ny))
    u = np.zeros((2, sim.nx, sim.ny))
    u[0] = ux
    sim.f = equilibrium(np.ones((sim.nx, sim.ny)), u)
    assert sim.recirculation_length() == pytest.approx(3.37 / sim.diameter, abs=1e-6)


def test_recirculation_length_is_nan_without_a_crossing(sim):
    u = np.zeros((2, sim.nx, sim.ny))
    u[0] = -0.01
    sim.f = equilibrium(np.ones((sim.nx, sim.ny)), u)
    assert np.isnan(sim.recirculation_length())


def test_closed_streamline_length_recovers_a_known_bubble_tip(sim):
    """psi_rel = eps (eta^2 - delta(x) eta), bubble height delta -> 0 at the tip.

    The depth falls off like (x_tip - x)^(3/2), as for a real recirculation zone.
    """
    rear = sim.center[0] + sim.diameter / 2
    x_tip = rear + 10.4
    x = np.arange(sim.nx)[:, None] * np.ones((1, sim.ny))
    eta = np.abs(np.arange(sim.ny) - sim.center[1])[None, :] * np.ones((sim.nx, 1))
    delta = 3.0 * np.sign(x_tip - x) * np.abs(x_tip - x) ** 0.75  # < 0 past the tip
    u = np.zeros((2, sim.nx, sim.ny))
    u[0] = 1e-4 * (2 * eta - delta)  # u_x = d psi_rel / d eta
    sim.f = equilibrium(np.ones((sim.nx, sim.ny)), u)
    length = sim.closed_streamline_length()
    assert length * sim.diameter == pytest.approx(10.4, abs=0.5)


def test_closed_streamline_length_agrees_with_the_axis_stagnation_point(sim):
    """For the same synthetic bubble the axis u_x also changes sign at the tip."""
    rear = sim.center[0] + sim.diameter / 2
    x_tip = rear + 10.4
    x = np.arange(sim.nx)[:, None] * np.ones((1, sim.ny))
    eta = np.abs(np.arange(sim.ny) - sim.center[1])[None, :] * np.ones((sim.nx, 1))
    delta = 3.0 * np.sign(x_tip - x) * np.abs(x_tip - x) ** 0.75  # < 0 past the tip
    u = np.zeros((2, sim.nx, sim.ny))
    u[0] = 1e-4 * (2 * eta - delta)
    sim.f = equilibrium(np.ones((sim.nx, sim.ny)), u)
    assert sim.closed_streamline_length() == pytest.approx(
        sim.recirculation_length(), abs=0.5 / sim.diameter
    )


def test_closed_streamline_length_is_nan_without_a_bubble(sim):
    u = np.zeros((2, sim.nx, sim.ny))
    u[0] = 0.01
    sim.f = equilibrium(np.ones((sim.nx, sim.ny)), u)
    assert np.isnan(sim.closed_streamline_length())


def test_separation_angle_ignores_the_symmetry_zero_at_the_rear_point(sim):
    """Attached flow has u_theta = 0 at theta = 0 by symmetry; that is no separation.

    Regression: this used to be reported as a separation angle of about 0 degrees.
    """
    _tangential_flow(sim, lambda phi: -0.01 * np.sin(phi))
    assert np.isnan(sim.separation_angle())


def test_separation_angle_is_nan_not_an_error_when_reversed_at_135_degrees(sim):
    """Regression: a reversed flow at the reference angle raised an IndexError."""
    _tangential_flow(sim, lambda phi: np.full_like(phi, 0.01))
    assert np.isnan(sim.separation_angle())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"diameter": 0.0},
        {"re": 0.0},
        {"marker_spacing": 0.0},
        {"marker_spacing": -1.0},
        {"u_inf": 0.0},
        {"u_inf": 0.5},
        {"diameter": 0.5},  # fewer than 3 markers
        {"center": (2.0, 24.0)},  # stencil would be clipped at x = 0
        {"center": (62.0, 24.0)},  # ... at x = nx - 1
        {"center": (24.0, 3.0)},  # ... at y = 0
        {"center": (24.0, 45.0)},  # ... at y = ny - 1
    ],
)
def test_invalid_configurations_are_rejected(kwargs):
    base = {"nx": 64, "ny": 48, "diameter": 8.0, "center": (24.0, 24.0)}
    with pytest.raises(ValueError):
        LBMIBMCylinder(**{**base, **kwargs})


def test_cylinder_just_inside_the_margin_is_accepted():
    # smallest marker x is 6 - 4 = 2 -> stencil starts at node 1 (on the lattice)
    LBMIBMCylinder(nx=64, ny=48, diameter=8.0, center=(6.0, 24.0))


def test_kernel_wrappers_return_float64_for_integer_input(sim):
    """Integer arrays must not be silently truncated inside the numba kernels."""
    f = np.zeros((9, sim.nx, sim.ny), dtype=np.int64)
    f[1, 3, 3] = 1
    assert sim.stream(f).dtype == np.float64
    assert sim.stream(f)[1, 4, 3] == 1.0
    assert sim.collide(f).dtype == np.float64
    rho, mom = sim._moments(np.ones((9, sim.nx, sim.ny), dtype=np.int64))
    assert rho.dtype == np.float64 and np.allclose(rho, 9.0)


def _tangential_flow(sim, u_theta):
    """Sets a purely tangential flow ``u_theta(phi) e_theta`` about the cylinder."""
    x, y = np.meshgrid(np.arange(sim.nx), np.arange(sim.ny), indexing="ij")
    phi = np.arctan2(y - sim.center[1], x - sim.center[0])
    ut = u_theta(phi)
    u = np.stack([-np.sin(phi) * ut, np.cos(phi) * ut])
    sim.f = equilibrium(np.ones((sim.nx, sim.ny)), u)


@pytest.mark.parametrize("theta0", [40.0, 53.8, 70.0])
def test_separation_angle_recovers_a_known_zero_of_the_tangential_velocity(sim, theta0):
    """u_theta < 0 (attached) for phi > theta0 and > 0 (reversed) for phi < theta0."""
    theta0_rad = np.radians(theta0)
    _tangential_flow(sim, lambda phi: -0.01 * (phi - theta0_rad))
    assert sim.separation_angle() == pytest.approx(theta0, abs=0.5)


def test_separation_angle_is_nan_for_fully_attached_flow(sim):
    _tangential_flow(sim, lambda phi: np.full_like(phi, -0.01))
    assert np.isnan(sim.separation_angle())
