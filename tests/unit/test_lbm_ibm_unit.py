"""Unit tests: individual LBM and IBM components in isolation."""

import numpy as np
import pytest

from src.physics.lbm_ibm import FLIP_Y, C, LBMIBMCylinder, equilibrium, peskin_delta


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
    from src.physics.lbm_ibm import CS2, W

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
