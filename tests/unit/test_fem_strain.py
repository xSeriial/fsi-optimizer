import numpy as np
import pytest

from src.geometry import Cylinder
from src.physics.fem import ClampBox, FEMSolver, Material, mesh_geometry, pressure_load
from src.physics.fem.elements import equivalent_strain

MAT = Material.custom(200e9, 0.3, 7800.0, 250e6)


@pytest.mark.parametrize("mode", ["plane_stress", "plane_strain"])
def test_disk_strain_matches_lame(mode):
    r, p, eps = 20.0, 1e6, 1e-6
    mesh = mesh_geometry(Cylinder(2 * r), 2 * np.pi * r / 64, dx=1e-3)
    sup = [
        ClampBox(ymin=-eps, ymax=eps, fix_x=False),
        ClampBox(xmin=-eps, xmax=eps, fix_y=False),
    ]
    res = FEMSolver(mesh, MAT, sup, mode=mode).solve_static(pressure_load(mesh, p))
    nu, e = MAT.poisson_ratio, MAT.youngs_modulus
    radial = (
        -p * (1 - nu) / e
        if mode == "plane_stress"
        else -p * (1 + nu) * (1 - 2 * nu) / e
    )
    np.testing.assert_allclose(res.strain[:, :2], radial, rtol=1e-8)
    np.testing.assert_allclose(res.strain[:, 2], 0.0, atol=1e-8 * abs(radial))
    np.testing.assert_allclose(
        res.strain @ res.material.elasticity_matrix(mode).T,
        res.stress,
        rtol=1e-10,
        atol=1e-6,
    )
    assert res.to_dict()["max_equivalent_strain"] == pytest.approx(
        res.max_equivalent_strain
    )


def test_equivalent_strain_cases():
    gamma = 2e-3
    shear = np.array([0.0, 0.0, gamma])
    assert equivalent_strain(shear) == pytest.approx(gamma / np.sqrt(3))
    # uniaxial stress state in plane stress: exx = s/E, eyy = -nu s/E
    nu, e = 0.3, 1e-3
    uni = np.array([e, -nu * e, 0.0])
    # incompressible-like check: eq. strain of uniaxial stress = 2(1+nu)/3 * exx
    assert equivalent_strain(uni, nu, plane_strain=False) == pytest.approx(
        2 * (1 + nu) / 3 * e
    )
    assert equivalent_strain(np.zeros(3)) == 0.0
