"""Physics validation of airfoil forces on a small domain (fast).

The run is short (1500 steps on a 160x64 lattice with a 16-cell chord), so it is
not converged: damped pressure waves still add to the forces. The bands are
numerical tolerances taken from the observed, bit-reproducible values with a
margin of about 1.5: lift mismatch between +-6 deg 5.3% (band 8%), drag mismatch
0.4% (band 5%) and |Cl(0)| / Cd 1.1% (band 2%). The converged, larger-domain
version of these checks is in ``tests/benchmarks/test_naca0012.py``.
"""

import numpy as np
import pytest

from src.geometry import NACA4
from src.physics.lbm_ibm import LBMIBMSolver


def _coefficients(alpha_deg: float, steps: int = 1500) -> tuple[float, float]:
    sim = LBMIBMSolver(nx=160, ny=64, re=60.0, u_inf=0.05, l_ref=16.0)
    body = sim.add_body(
        NACA4.from_code("0012", 16.0), (50.0, 32.0), -np.deg2rad(alpha_deg)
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
    assert abs(cl) < 0.02 * cd


def test_mirrored_incidence_mirrors_the_forces(sweep):
    (cd_up, cl_up), (cd_dn, cl_dn) = sweep[6.0], sweep[-6.0]
    assert cl_up > 0 > cl_dn
    assert cl_up == pytest.approx(-cl_dn, rel=0.08)
    assert cd_up == pytest.approx(cd_dn, rel=0.05)


def test_incidence_adds_lift_and_drag(sweep):
    assert sweep[-6.0][1] < sweep[0.0][1] < sweep[6.0][1]
    assert sweep[6.0][0] > sweep[0.0][0]
