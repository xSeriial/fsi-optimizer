"""Unit tests: individual LBM and IBM components in isolation."""

import numpy as np
import pytest

from src.geometry import Cylinder
from src.physics.lbm import kernels
from src.physics.lbm.ibm import peskin_delta
from src.physics.lbm.lattice import CS2, FLIP_Y, C, W, equilibrium
from src.physics.lbm.solver import LBMSolver


def _cylinder(nx=64, ny=48, diameter=8.0, center=(24.0, 24.0), **kwargs):
    """A solver with one cylinder and the plain volume calibration."""
    sim = LBMSolver(nx, ny, l_ref=diameter, regularization=0.0, **kwargs)
    sim.add_body(Cylinder(diameter), center)
    return sim


def _interpolate(body, field):
    ix, iy, w = body.stencil
    return kernels.interpolate(np.ascontiguousarray(field, dtype=float), ix, iy, w)


def _spread(sim, body, values):
    ix, iy, w = body.stencil
    return kernels.spread(
        np.ascontiguousarray(values, dtype=float),
        ix,
        iy,
        w,
        body.marker_volume,
        sim.nx,
        sim.ny,
    )


@pytest.fixture
def sim() -> LBMSolver:
    return _cylinder()


def test_default_lattice_and_reynolds():
    s = LBMSolver()
    assert (s.nx, s.ny) == (256, 128)
    assert s.u_inf * s.l_ref / s.nu == pytest.approx(40.0)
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
    body = sim.bodies[0]
    x, y = np.meshgrid(np.arange(sim.nx), np.arange(sim.ny), indexing="ij")
    field = np.stack([1.0 + 0.3 * x - 0.2 * y, -2.0 + 0.1 * x + 0.5 * y])
    got = _interpolate(body, field)
    mx, my = body.markers.T
    assert np.allclose(got[:, 0], 1.0 + 0.3 * mx - 0.2 * my)
    assert np.allclose(got[:, 1], -2.0 + 0.1 * mx + 0.5 * my)


def test_spreading_conserves_total_force(sim):
    body = sim.bodies[0]
    rng = np.random.default_rng(2)
    values = rng.standard_normal((len(body.markers), 2))
    grid = _spread(sim, body, values)
    assert np.allclose(
        grid.sum(axis=(1, 2)), (values * body.marker_volume[:, None]).sum(axis=0)
    )


def test_interpolation_and_spreading_are_adjoint(sim):
    body = sim.bodies[0]
    rng = np.random.default_rng(3)
    u = rng.standard_normal((2, sim.nx, sim.ny))
    F = rng.standard_normal((len(body.markers), 2))
    lhs = (_interpolate(body, u) * F * body.marker_volume[:, None]).sum()
    rhs = (u * _spread(sim, body, F)).sum()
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
    s = _cylinder(256, 128, 20.0, (64.0, 64.0), marker_spacing=spacing)
    body = s.bodies[0]
    ones = np.ones((len(body.markers), 2))
    gain = _interpolate(body, _spread(s, body, ones))
    assert np.allclose(gain, 1.0, atol=0.03)
    assert (body.marker_volume > 0).all()


def test_dense_markers_do_not_make_the_solver_diverge():
    """Regression: an exact A v = 1 solve gave weights of +-800 at spacing 0.5."""
    s = _cylinder(96, 64, 10.0, (28.0, 32.0), marker_spacing=0.5)
    s.run(150)
    assert np.isfinite(s.f).all()
    assert s.max_mach() < 0.3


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
    with pytest.raises(ValueError):
        _cylinder(**kwargs)


def test_cylinder_just_inside_the_margin_is_accepted():
    # smallest marker x is 6 - 4 = 2 -> stencil starts at node 1 (on the lattice)
    _cylinder(center=(6.0, 24.0))


def test_kernel_wrappers_return_float64_for_integer_input(sim):
    """Integer arrays must not be silently truncated inside the numba kernels."""
    f = np.zeros((9, sim.nx, sim.ny), dtype=np.int64)
    f[1, 3, 3] = 1
    assert sim.stream(f).dtype == np.float64
    assert sim.stream(f)[1, 4, 3] == 1.0
    assert sim.collide(f).dtype == np.float64
    rho, mom = sim._moments(np.ones((9, sim.nx, sim.ny), dtype=np.int64))
    assert rho.dtype == np.float64 and np.allclose(rho, 9.0)
