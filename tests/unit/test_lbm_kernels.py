"""Unit tests: numba kernels must reproduce the plain-NumPy reference."""

import numpy as np
import pytest

from src.physics import lbm_kernels
from src.physics.lbm_ibm import LBMIBMCylinder
from tests.unit import numpy_reference as ref

ATOL = 1e-12


@pytest.fixture(scope="module")
def sim() -> LBMIBMCylinder:
    return LBMIBMCylinder(nx=48, ny=40, diameter=10.0, center=(20.0, 20.0))


@pytest.fixture(scope="module")
def state(sim):
    rng = np.random.default_rng(7)
    u = 0.05 * rng.standard_normal((2, sim.nx, sim.ny))
    rho = 1 + 0.05 * rng.random((sim.nx, sim.ny))
    f = ref.equilibrium(rho, u) * (1 + 0.02 * rng.standard_normal((9, sim.nx, sim.ny)))
    force = 1e-3 * rng.standard_normal((2, sim.nx, sim.ny))
    return f, force


def test_moments_match_reference(state):
    f, _ = state
    for got, want in zip(lbm_kernels.moments(f), ref.moments(f), strict=True):
        assert np.allclose(got, want, atol=ATOL)


def test_collide_matches_reference(sim, state):
    f, force = state
    got = lbm_kernels.collide(f, force, sim.tau)
    assert np.allclose(got, ref.collide(f, force, sim.tau), atol=ATOL)


def test_collide_without_force_matches_reference(sim, state):
    f, _ = state
    zero = np.zeros((2, sim.nx, sim.ny))
    assert np.allclose(
        lbm_kernels.collide(f, zero, sim.tau), ref.collide(f, zero, sim.tau), atol=ATOL
    )


def test_stream_matches_reference_and_is_a_permutation(state):
    f, _ = state
    got = lbm_kernels.stream(f)
    assert np.array_equal(got, ref.stream(f))
    assert got.sum() == pytest.approx(f.sum())


def test_interpolate_matches_reference(sim, state):
    _, force = state
    ix, iy, w = sim._stencil()
    assert np.allclose(
        lbm_kernels.interpolate(force, ix, iy, w),
        ref.interpolate(force, ix, iy, w),
        atol=ATOL,
    )


def test_spread_matches_reference(sim):
    rng = np.random.default_rng(8)
    values = rng.standard_normal((len(sim.markers), 2))
    ix, iy, w = sim._stencil()
    args = (ix, iy, w, sim.marker_volume, sim.nx, sim.ny)
    assert np.allclose(
        lbm_kernels.spread(values, *args), ref.spread(values, *args), atol=ATOL
    )


@pytest.mark.parametrize("iterations", [1, 3, 8])
def test_multi_direct_forcing_matches_reference(sim, state, iterations):
    f, _ = state
    rho, mom = ref.moments(f)
    u_star = mom / rho
    ix, iy, w = sim._stencil()
    args = (ix, iy, w, sim.marker_volume, iterations)
    got_force, got_mf = lbm_kernels.multi_direct_forcing(rho, u_star, *args)
    want_force, want_mf = ref.multi_direct_forcing(rho, u_star, *args)
    assert np.allclose(got_force, want_force, atol=ATOL)
    assert np.allclose(got_mf, want_mf, atol=ATOL)


def test_full_solver_tracks_numpy_reference_over_many_steps(sim, monkeypatch):
    """The wired-in solver and an all-NumPy solver stay together for 100 steps."""
    fast = LBMIBMCylinder(nx=64, ny=40, diameter=8.0, center=(20.0, 20.0))
    fast.run(100)

    slow = LBMIBMCylinder(nx=64, ny=40, diameter=8.0, center=(20.0, 20.0))
    for name in (
        "moments",
        "collide",
        "stream",
        "interpolate",
        "spread",
        "multi_direct_forcing",
    ):
        monkeypatch.setattr(lbm_kernels, name, getattr(ref, name))
    slow.run(100)

    assert np.allclose(fast.f, slow.f, atol=1e-10)
    assert fast.drag_coefficient() == pytest.approx(slow.drag_coefficient(), rel=1e-8)
