"""Physics validation of airfoil forces on a small domain (fast).

The foil sits on the channel centreline y = (ny - 1) / 2 (the walls are on the
node rows 0 and ny - 1). The lattice, the walls and the marker ring are then
exactly mirror symmetric, so +alpha and -alpha give mirrored forces and 0 deg
gives no lift up to floating-point summation order (observed 1e-14, even though
the 1500-step run is not converged). The bands are therefore tight, 1e-6, only
leaving room for a different summation order on another machine. Placing the
foil half a cell off the centreline (y = ny / 2) breaks this by about 5%.
The converged, larger-domain version of these checks is in
``tests/benchmarks/test_naca0012.py``.
"""

import numpy as np
import pytest

from src.geometry import NACA4
from src.physics.lbm.solver import LBMIBMSolver


def _coefficients(alpha_deg: float, steps: int = 1500) -> tuple[float, float]:
    ny = 64
    sim = LBMIBMSolver(nx=160, ny=ny, re=60.0, u_inf=0.05, l_ref=16.0)
    body = sim.add_body(
        NACA4.from_code("0012", 16.0), (50.0, (ny - 1) / 2), -np.deg2rad(alpha_deg)
    )
    sim.run(steps)
    assert np.isfinite(sim.f).all() and sim.max_mach() < 0.3
    return sim.force_coefficients(body)


@pytest.fixture(scope="module")
def sweep() -> dict[float, tuple[float, float]]:
    return {a: _coefficients(a) for a in (-6.0, 0.0, 6.0)}


def test_symmetric_foil_at_zero_incidence_has_negligible_lift(sweep):
    cd, cl = sweep[0.0]
    assert cd > 0
    assert abs(cl) < 1e-6 * cd


def test_mirrored_incidence_mirrors_the_forces(sweep):
    (cd_up, cl_up), (cd_dn, cl_dn) = sweep[6.0], sweep[-6.0]
    assert cl_up > 0 > cl_dn
    assert cl_up == pytest.approx(-cl_dn, rel=1e-6)
    assert cd_up == pytest.approx(cd_dn, rel=1e-6)


def test_incidence_adds_lift_and_drag(sweep):
    assert sweep[-6.0][1] < sweep[0.0][1] < sweep[6.0][1]
    assert sweep[6.0][0] > sweep[0.0][0]
