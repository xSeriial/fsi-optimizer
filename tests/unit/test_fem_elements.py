import numpy as np
import pytest

from src.geometry import Ellipse
from src.physics.fem import FEMSolver, Material, mesh_geometry
from src.physics.fem.elements import (
    GAUSS3,
    GAUSS6,
    NODE_COORDS,
    element_mass,
    element_stiffness,
    shape_derivatives,
    shape_functions,
)

MAT = Material.custom(70e9, 0.3, 2700.0, 200e6)


def test_shape_functions_kronecker_and_partition():
    n = shape_functions(NODE_COORDS[:, 0], NODE_COORDS[:, 1])
    np.testing.assert_allclose(n, np.eye(6), atol=1e-14)
    pts = np.random.default_rng(0).random((20, 2)) * 0.5
    np.testing.assert_allclose(shape_functions(pts[:, 0], pts[:, 1]).sum(1), 1.0)
    np.testing.assert_allclose(
        shape_derivatives(pts[:, 0], pts[:, 1]).sum(2), 0.0, atol=1e-13
    )


def test_shape_derivatives_match_finite_differences():
    xi, eta, eps = np.array([0.2]), np.array([0.3]), 1e-7
    d = shape_derivatives(xi, eta)[0]
    fd_xi = (shape_functions(xi + eps, eta) - shape_functions(xi - eps, eta)) / (
        2 * eps
    )
    fd_eta = (shape_functions(xi, eta + eps) - shape_functions(xi, eta - eps)) / (
        2 * eps
    )
    np.testing.assert_allclose(d[0], fd_xi[0], atol=1e-7)
    np.testing.assert_allclose(d[1], fd_eta[0], atol=1e-7)


@pytest.mark.parametrize("rule", [GAUSS3, GAUSS6])
def test_quadrature_weights_sum_to_triangle_area(rule):
    assert rule[1].sum() == pytest.approx(0.5)


@pytest.fixture(scope="module")
def solver():
    mesh = mesh_geometry(Ellipse(12.0, 6.0), h=2.0, dx=1e-2)
    return FEMSolver(mesh, MAT, mode="plane_stress", thickness=0.1)


def test_mass_sums_to_total_mass(solver):
    m = solver.mass
    total = MAT.density * solver.thickness * solver.mesh.area()
    ones_x = np.zeros(solver.mesh.n_dofs)
    ones_x[0::2] = 1.0
    assert ones_x @ m @ ones_x == pytest.approx(total, rel=1e-12)
    np.testing.assert_allclose((m - m.T).toarray(), 0.0, atol=1e-15)


def test_rigid_body_modes_are_in_the_null_space(solver):
    k = solver.stiffness
    x, y = solver.mesh.nodes.T
    for ux, uy in [(np.ones_like(x), 0 * x), (0 * x, np.ones_like(x)), (-y, x)]:
        u = np.stack([ux, uy], axis=1).ravel()
        assert np.abs(k @ u).max() < 1e-9 * np.abs(k).max() * np.abs(u).max()


def test_element_matrices_are_symmetric():
    coords = np.array([[[0, 0], [1, 0], [0, 1], [0.5, 0], [0.5, 0.5], [0, 0.5]]])
    ke = element_stiffness(coords.astype(float), MAT.elasticity_matrix())
    me = element_mass(coords.astype(float), MAT.density)
    np.testing.assert_allclose(ke, ke.transpose(0, 2, 1), atol=1e-12 * abs(ke).max())
    np.testing.assert_allclose(me, me.transpose(0, 2, 1), atol=1e-12 * abs(me).max())
    with pytest.raises(ValueError):
        element_stiffness(
            coords[:, [0, 2, 1, 5, 4, 3]].astype(float), MAT.elasticity_matrix()
        )


def test_patch_test_linear_field_is_exact(solver):
    """Prescribe a linear field on the outline; the interior must reproduce it."""
    mesh = solver.mesh
    a = np.array([[1e-4, 2e-4], [-3e-4, 5e-5]])
    u_exact = mesh.nodes @ a.T + [1e-5, -2e-5]
    bnd = mesh.boundary_nodes()
    fixed = np.sort(np.concatenate([2 * bnd, 2 * bnd + 1]))
    free = np.setdiff1d(np.arange(mesh.n_dofs), fixed)
    k = solver.stiffness.tocsr()
    u = u_exact.ravel().copy()
    from scipy.sparse.linalg import spsolve

    u[free] = spsolve(k[free][:, free], -k[free][:, fixed] @ u[fixed])
    np.testing.assert_allclose(u, u_exact.ravel(), atol=1e-12)
    stress, _ = solver._stresses(u)
    strain = np.array([a[0, 0], a[1, 1], a[0, 1] + a[1, 0]])
    np.testing.assert_allclose(
        stress, np.tile(solver.d_matrix @ strain, (len(stress), 1)), rtol=1e-8
    )
