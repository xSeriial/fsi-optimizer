"""Physics validation tests against analytic solutions (fast, periodic box)."""

import numpy as np
import pytest

from src.geometry import Cylinder
from src.physics.lbm import kernels
from src.physics.lbm.lattice import C, equilibrium
from src.physics.lbm.solver import LBMSolver


def _periodic_box(re: float = 10.0) -> LBMSolver:
    # No body: only collide()/stream() on a periodic box.
    return LBMSolver(64, 16, re, l_ref=4.0)


def _cylinder(center: tuple[float, float]) -> LBMSolver:
    sim = LBMSolver(96, 48, l_ref=8.0, regularization=0.0)
    sim.add_body(Cylinder(8.0), center)
    return sim


def test_shear_wave_decays_at_the_viscous_rate():
    """u_y = A sin(kx) must decay as exp(-nu k^2 t): validates tau -> nu."""
    sim = _periodic_box()
    x = np.arange(sim.nx)
    k = 2 * np.pi / sim.nx
    amp0 = 0.01
    u = np.zeros((2, sim.nx, sim.ny))
    u[1] = amp0 * np.sin(k * x)[:, None]
    f = equilibrium(np.ones((sim.nx, sim.ny)), u)

    steps = 1500
    for _ in range(steps):
        f = sim.stream(sim.collide(f))

    rho = f.sum(axis=0)
    uy = np.einsum("q,qxy->xy", C[:, 1], f) / rho
    measured = 2 * (uy.mean(axis=1) * np.sin(k * x)).mean()
    expected = amp0 * np.exp(-sim.nu * k**2 * steps)
    assert measured == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize("re", [5.0, 40.0])
def test_uniform_body_force_accelerates_fluid_independent_of_tau(re):
    """Guo forcing: momentum grows by exactly F per step, any relaxation time."""
    sim = _periodic_box(re)
    force = np.zeros((2, sim.nx, sim.ny))
    force[0] = 1e-5
    f = equilibrium(np.ones((sim.nx, sim.ny)), np.zeros((2, sim.nx, sim.ny)))
    steps = 200
    for _ in range(steps):
        f = sim.stream(sim.collide(f, force))

    rho = f.sum(axis=0)
    mom_x = np.einsum("q,qxy->xy", C[:, 0], f)
    assert np.allclose(mom_x, steps * 1e-5, rtol=1e-9)
    # Half-step-corrected velocity is what the solver reports as physical.
    assert np.allclose((mom_x + 0.5 * 1e-5) / rho, (steps + 0.5) * 1e-5)
    assert np.allclose(np.einsum("q,qxy->xy", C[:, 1], f), 0, atol=1e-14)


def test_periodic_box_conserves_mass_and_momentum():
    sim = _periodic_box()
    rng = np.random.default_rng(5)
    f = equilibrium(np.ones((sim.nx, sim.ny)), np.zeros((2, sim.nx, sim.ny)))
    f = f * (1 + 0.02 * rng.standard_normal(f.shape))
    mass0, mom0 = f.sum(), np.einsum("qd,qxy->d", C, f)
    for _ in range(100):
        f = sim.stream(sim.collide(f))
    assert f.sum() == pytest.approx(mass0, rel=1e-12)
    assert np.allclose(np.einsum("qd,qxy->d", C, f), mom0, atol=1e-9)


def test_uniform_flow_is_preserved_by_free_slip_walls():
    """Flow parallel to a free-slip wall must not be decelerated."""
    sim = _periodic_box()
    u = np.zeros((2, sim.nx, sim.ny))
    u[0] = 0.05
    f = equilibrium(np.ones((sim.nx, sim.ny)), u)
    for _ in range(50):
        fc = sim.collide(f)
        f = sim.stream(fc)
        sim.apply_walls(f, fc)
    assert np.allclose(f, equilibrium(np.ones((sim.nx, sim.ny)), u), atol=1e-12)


def test_ibm_enforces_no_slip_and_opposes_the_flow():
    """Uniform flow past the marker ring: markers end at rest, body is dragged."""
    sim = _cylinder((32.0, 24.0))
    sim.run(400)
    rho, u = sim.macroscopic()
    ix, iy, w = sim.bodies[0].stencil
    # With 3 multi-direct iterations the residual slip is ~0.2% of u_inf in steady
    # state (measured 0.0022 at D=10); 1% leaves headroom but catches a regression.
    assert np.abs(kernels.interpolate(u, ix, iy, w)).max() < 0.01 * sim.u_inf
    fx, fy, _ = sim.forces(0)
    assert fx > 0  # drag acts downstream on the body
    assert abs(fy) < 0.05 * fx  # no net lift on a symmetric steady wake
    assert sim.max_mach() < 0.3
    assert np.isfinite(rho).all()


def _x_momentum_flux(fc: np.ndarray, x: int) -> float:
    """x-momentum carried in +x across the interface x|x+1 (post-collision)."""
    return float(fc[C[:, 0] == 1][:, x, :].sum() + fc[C[:, 0] == -1][:, x + 1, :].sum())


def test_momentum_balance_is_exact_every_step():
    """d(momentum)/dt of the interior = flux in - flux out + IBM force, exactly.

    Interior = columns x1+1..x2, away from the inlet/outlet columns. Free-slip
    walls conserve x-momentum, so they add no term. This verifies that the force
    the IBM applies is precisely the momentum it injects into the fluid.
    """
    sim = _cylinder((32.0, 24.0))
    x1, x2 = 6, sim.nx - 7
    interior = slice(x1 + 1, x2 + 1)
    for _ in range(60):
        f_old = sim.f.copy()
        sim.step()
        fc, force = sim.post_collision, sim._force_grid
        d_mom = np.einsum("q,qxy->", C[:, 0], sim.f[:, interior]) - np.einsum(
            "q,qxy->", C[:, 0], f_old[:, interior]
        )
        expected = (
            _x_momentum_flux(fc, x1)
            - _x_momentum_flux(fc, x2)
            + force[0, interior].sum()
        )
        assert d_mom == pytest.approx(expected, abs=1e-9)


def test_ibm_drag_matches_far_field_momentum_flux():
    """At steady state the marker-force drag equals the net momentum flux.

    The flux difference between two columns bracketing the body is computed from
    the populations alone, independent of how the IBM force is computed, so this
    is an independent check of the drag. Averaged over a window to remove noise.
    """
    sim = _cylinder((28.0, 24.0))
    sim.run(1500)
    x1, x2 = 6, sim.nx - 7
    flux, ibm = [], []
    for _ in range(200):
        sim.step()
        flux.append(
            _x_momentum_flux(sim.post_collision, x1)
            - _x_momentum_flux(sim.post_collision, x2)
        )
        ibm.append(sim.forces(0)[0])
    assert np.mean(ibm) == pytest.approx(np.mean(flux), rel=0.03)
