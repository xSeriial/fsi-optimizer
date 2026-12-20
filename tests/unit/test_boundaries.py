import numpy as np
import pytest

from src.geometry import Cylinder
from src.physics.lbm.boundaries import default_outlet, parabolic_profile
from src.physics.lbm.solver import LBMSolver


def test_explicit_defaults_are_bitwise_identical_to_implicit_ones():
    kw = dict(nx=64, ny=33, re=20.0, u_inf=0.05, l_ref=8.0)
    implicit = LBMSolver(**kw)
    explicit = LBMSolver(
        **kw,
        top="free_slip",
        bottom="free_slip",
        inlet_profile="uniform",
        outlet="zero_gradient",
    )
    assert implicit.boundary_types() == explicit.boundary_types()
    for s in (implicit, explicit):
        s.add_body(Cylinder(8.0), (20.0, 16.3))
        s.run(40)
    np.testing.assert_array_equal(explicit.f, implicit.f)


@pytest.mark.parametrize(
    "bc",
    [
        {"top": "wall"},
        {"inlet_profile": "plug"},
        {"outlet": "open"},
        {"top": "periodic"},
        {"top": "periodic", "bottom": "periodic", "inlet_profile": "parabolic"},
    ],
)
def test_invalid_combinations_raise(bc):
    with pytest.raises(ValueError):
        LBMSolver(nx=16, ny=16, **bc)


def test_parabolic_peak_mach_limit():
    with pytest.raises(ValueError, match="peak"):
        LBMSolver(nx=16, ny=16, u_inf=0.25, inlet_profile="parabolic")


def test_default_outlet():
    assert default_outlet("no_slip", "free_slip") == "pressure"
    assert default_outlet("free_slip", "free_slip") == "zero_gradient"
    assert default_outlet("periodic", "periodic") == "zero_gradient"
    s = LBMSolver(nx=16, ny=16, top="no_slip", bottom="no_slip")
    assert s.boundary_types() == {
        "top": "no_slip",
        "bottom": "no_slip",
        "inlet_profile": "uniform",
        "outlet": "pressure",
    }


def test_parabolic_profile_mean_peak_and_wall_zeros():
    ny = 400
    p = parabolic_profile(ny, 0.04)
    assert p.mean() == pytest.approx(0.04, rel=1e-4)
    assert p.max() == pytest.approx(0.06, rel=1e-4)
    # extrapolates to zero at the half-way walls
    assert np.polyval(np.polyfit(np.arange(ny), p, 2), -0.5) == pytest.approx(
        0.0, abs=1e-12
    )


def test_parabolic_reset_initialises_profile():
    s = LBMSolver(nx=16, ny=21, inlet_profile="parabolic")
    _, u = s.macroscopic()
    np.testing.assert_allclose(u[0], np.tile(parabolic_profile(21, 0.05), (16, 1)))


@pytest.mark.parametrize("wall", ["periodic", "free_slip"])
def test_uniform_flow_without_bodies_stays_uniform(wall):
    s = LBMSolver(nx=24, ny=12, top=wall, bottom=wall, outlet="pressure")
    s.run(50)
    rho, u = s.macroscopic()
    np.testing.assert_allclose(u[0], 0.05, atol=1e-12)
    np.testing.assert_allclose(u[1], 0.0, atol=1e-12)
    np.testing.assert_allclose(rho, 1.0, atol=1e-12)


def test_no_slip_walls_conserve_mass_and_brake_the_wall_rows():
    s = LBMSolver(
        nx=12, ny=15, top="no_slip", bottom="no_slip", inlet_profile="parabolic"
    )
    s.apply_inlet_outlet = lambda fs: None  # closed periodic box in x
    m0 = s.f.sum()
    s.run(100)
    _, u = s.macroscopic()
    assert s.f.sum() == pytest.approx(m0, rel=1e-12)
    assert u[0, :, 0].max() < u[0, :, 7].min()
    np.testing.assert_allclose(u[0, :, 0], u[0, :, -1], atol=1e-14)  # symmetric
