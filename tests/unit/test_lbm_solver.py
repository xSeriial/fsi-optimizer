"""Unit tests: multi-body LBMIBMSolver."""

import numpy as np
import pytest

from src.geometry import NACA4, Cylinder, Rectangle
from src.physics.lbm.solver import LBMIBMCylinder, LBMIBMSolver


@pytest.fixture
def solver() -> LBMIBMSolver:
    return LBMIBMSolver(nx=96, ny=64, re=40.0, u_inf=0.05, l_ref=10.0)


def test_body_lifecycle(solver):
    a = solver.add_body(Cylinder(10.0), (30.0, 32.0))
    b = solver.add_body(Rectangle(10.0, 6.0), (60.0, 32.0))
    assert a != b and set(solver.bodies) == {a, b}
    solver.move_body(b, (62.0, 30.0), 0.2)
    assert np.allclose(solver.bodies[b].marker_set.centroid, [62.0, 30.0])
    solver.remove_body(a)
    assert set(solver.bodies) == {b}
    with pytest.raises(KeyError):
        solver.remove_body(a)


def test_overlap_and_edge_are_rejected_and_leave_state_untouched(solver):
    a = solver.add_body(Cylinder(10.0), (30.0, 32.0))
    b = solver.add_body(Cylinder(10.0), (60.0, 32.0))
    with pytest.raises(ValueError, match="closer"):
        solver.add_body(Cylinder(10.0), (38.0, 32.0))
    with pytest.raises(ValueError, match="inside the lattice"):
        solver.add_body(Cylinder(10.0), (3.0, 32.0))
    before = solver.bodies[b].markers.copy()
    with pytest.raises(ValueError, match="closer"):
        solver.move_body(b, (38.0, 32.0))
    assert np.array_equal(solver.bodies[b].markers, before)
    assert set(solver.bodies) == {a, b}


def test_solid_mask_is_union_of_bodies(solver):
    solver.add_body(Cylinder(10.0), (30.0, 32.0))
    solver.add_body(Cylinder(10.0), (60.0, 32.0))
    assert solver.solid_mask().sum() == pytest.approx(2 * np.pi * 25, rel=0.1)


def test_empty_domain_keeps_uniform_flow(solver):
    f0 = solver.f.copy()
    solver.run(20)
    assert np.allclose(solver.f, f0, atol=1e-12)


def test_two_bodies_run_stably_with_separate_forces(solver):
    a = solver.add_body(Cylinder(10.0), (30.0, 32.0))
    b = solver.add_body(NACA4.from_code("2412", 24.0), (64.0, 32.0), -0.1)
    solver.run(150)
    assert np.isfinite(solver.f).all() and solver.max_mach() < 0.3
    fa, fb = solver.forces(a), solver.forces(b)
    assert fa[0] > 0 and fb[0] > 0 and fa != fb
    cd_a, _ = solver.force_coefficients(a)
    assert cd_a == pytest.approx(2 * fa[0] / (0.05**2 * 10.0))


def test_airfoil_at_incidence_generates_lift():
    s = LBMIBMSolver(nx=128, ny=64, re=40.0, u_inf=0.05, l_ref=24.0)
    up = s.add_body(NACA4.from_code("0012", 24.0), (40.0, 32.0), -np.deg2rad(8))
    s.run(400)
    assert s.force_coefficients(up)[1] > 0  # nose-up -> positive lift


def test_reset_restores_free_stream(solver):
    a = solver.add_body(Cylinder(10.0), (30.0, 32.0))
    solver.run(30)
    solver.reset()
    assert solver.step_count == 0
    assert solver.forces(a) == (0.0, 0.0, 0.0)
    assert np.allclose(solver.macroscopic()[1][0], 0.05)


def test_cylinder_wrapper_uses_the_solver_and_matches_coefficients():
    sim = LBMIBMCylinder(nx=96, ny=48, diameter=8.0, center=(32.0, 24.0))
    assert isinstance(sim, LBMIBMSolver)
    sim.run(50)
    cd, _ = sim.force_coefficients(0)
    assert cd == pytest.approx(sim.drag_coefficient())


def test_cylinder_move_keeps_exact_ring_and_updates_center():
    kw = dict(nx=96, ny=48, diameter=8.0)
    sim = LBMIBMCylinder(**kw, center=(32.0, 24.0))
    sim.move_body(0, (40.0, 20.0))
    fresh = LBMIBMCylinder(**kw, center=(40.0, 20.0))
    assert sim.center == (40.0, 20.0)
    assert np.array_equal(sim.markers, fresh.markers)
    assert np.array_equal(sim.marker_volume, fresh.marker_volume)
    sim.run(20)
    assert np.isfinite(sim.f).all()


def test_cylinder_move_out_of_bounds_leaves_it_in_place():
    sim = LBMIBMCylinder(nx=96, ny=48, diameter=8.0, center=(32.0, 24.0))
    before = sim.markers.copy()
    with pytest.raises(ValueError, match="inside the lattice"):
        sim.move_body(0, (2.0, 24.0))
    assert sim.center == (32.0, 24.0)
    assert np.array_equal(sim.markers, before)
    with pytest.raises(KeyError):
        sim.move_body(5, (40.0, 24.0))


def test_cylinder_cannot_be_removed():
    sim = LBMIBMCylinder(nx=96, ny=48, diameter=8.0, center=(32.0, 24.0))
    with pytest.raises(ValueError, match="always keeps"):
        sim.remove_body(0)
    assert len(sim.markers) > 0


def test_overlap_error_names_the_body_ids(solver):
    solver.add_body(Cylinder(10.0), (20.0, 32.0))
    b = solver.add_body(Cylinder(10.0), (60.0, 32.0))
    solver.remove_body(0)
    c = solver.add_body(Cylinder(10.0), (30.0, 32.0))
    with pytest.raises(ValueError, match=rf"bodies {b} and {c} are closer"):
        solver.move_body(c, (50.0, 32.0))


def test_cylinder_wrapper_rejects_extra_bodies():
    sim = LBMIBMCylinder(nx=96, ny=48, diameter=8.0, center=(32.0, 24.0))
    with pytest.raises(ValueError, match="exactly one cylinder"):
        sim.add_body(Cylinder(8.0), (70.0, 24.0))
    assert set(sim.bodies) == {0}


def test_changing_the_body_set_clears_the_stored_force(solver):
    a = solver.add_body(Cylinder(10.0), (30.0, 32.0))
    solver.run(10)
    _, with_force = solver.macroscopic()
    assert np.abs(solver._force_grid).max() > 0
    solver.move_body(a, (40.0, 32.0))
    assert not solver._force_grid.any()
    rho, cleared = solver.macroscopic()
    # the half-step correction 0.5 F / rho is gone, so the velocity changed
    assert np.abs(cleared - with_force).max() > 1e-6
    assert np.allclose(cleared, solver._moments(solver.f)[1] / rho)
    solver.run(5)
    assert solver._force_grid.any()
    solver.remove_body(a)
    assert not solver._force_grid.any()


def test_cylinder_move_clears_the_stored_force():
    sim = LBMIBMCylinder(nx=96, ny=48, diameter=8.0, center=(32.0, 24.0))
    sim.run(10)
    assert sim._force_grid.any()
    sim.move_body(0, (40.0, 24.0))
    assert not sim._force_grid.any()


def test_add_body_with_precomputed_markers_and_regularization(solver):
    from src.geometry import MarkerSet

    ring = Cylinder(10.0).markers(1.0)
    pts = ring.points + [30.0, 32.0]
    ms = MarkerSet(pts, ring.normals, ring.ds, 10.0, np.array([30.0, 32.0]))
    a = solver.add_body(Cylinder(10.0), (30.0, 32.0), marker_set=ms, regularization=0.0)
    assert np.array_equal(solver.bodies[a].markers, pts)
    assert solver.bodies[a].regularization == 0.0
    b = solver.add_body(Cylinder(10.0), (60.0, 32.0))
    assert solver.bodies[b].regularization == solver.regularization


@pytest.mark.parametrize(
    "kwargs",
    [
        {"l_ref": 0.0},
        {"re": -1.0},
        {"marker_spacing": 0.0},
        {"u_inf": 0.0},
        {"u_inf": 0.3},
    ],
)
def test_solver_validates_inputs(kwargs):
    with pytest.raises(ValueError):
        LBMIBMSolver(nx=64, ny=48, **kwargs)
