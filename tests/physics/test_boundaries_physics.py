import numpy as np
import pytest

from src.physics.lbm.boundaries import ConfigurableLBMSolver, parabolic_profile


@pytest.mark.parametrize("profile", ["parabolic", "uniform"])
def test_channel_flow_develops_poiseuille_profile(profile):
    """No-slip walls with a pressure outlet give the analytical profile.

    The uniform inlet develops into the same parabola downstream; the mass flux
    is conserved along the channel.
    """
    ny, u0 = 21, 0.05
    s = ConfigurableLBMSolver(
        nx=80,
        ny=ny,
        re=10.0,
        u_inf=u0,
        l_ref=21.0,
        top="no_slip",
        bottom="no_slip",
        inlet_profile=profile,
    )
    s.run(3000)
    rho, u = s.macroscopic()
    ref = parabolic_profile(ny, u0)
    # 3 %: the lattice is weakly compressible (3.5 % density drop)
    assert np.abs(u[0, 60] - ref).max() < 0.03 * ref.max()
    flux = (rho * u[0]).sum(axis=1)
    np.testing.assert_allclose(flux[5:-5], flux[40], rtol=5e-3)
    assert rho[-1].mean() == pytest.approx(1.0, abs=1e-12)  # pressure outlet
    assert rho[0].mean() > 1.01  # inlet carries the pressure drop


def test_periodic_channel_keeps_free_stream_with_body():
    """Periodic walls see no wall friction: far from a body the stream is free."""
    from src.geometry import Cylinder

    s = ConfigurableLBMSolver(
        nx=120,
        ny=60,
        re=20.0,
        u_inf=0.05,
        l_ref=10.0,
        top="periodic",
        bottom="periodic",
    )
    s.add_body(Cylinder(10.0), (40.0, 30.0))
    s.run(1500)
    _, u = s.macroscopic()
    cd, cl = s.force_coefficients(0)
    assert 1.5 < cd < 4.0
    assert abs(cl) < 0.05
    # the top and bottom rows are neighbours across the periodic seam
    assert abs(u[0, 100, 0] - u[0, 100, -1]) < 1e-3
