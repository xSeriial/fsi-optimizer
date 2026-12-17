"""Quadratic 6-node triangle (T6) element routines, vectorised over elements.

Local node order: corners 0, 1, 2 (counter-clockwise), then the mid-side nodes
3 (edge 0-1), 4 (edge 1-2) and 5 (edge 2-0). The reference triangle has
corners ``(0, 0)``, ``(1, 0)``, ``(0, 1)`` in ``(xi, eta)``. Element degrees of
freedom are ordered ``[u0x, u0y, u1x, u1y, ...]``; strains and stresses use
Voigt notation ``[xx, yy, xy]`` with engineering shear strain.
"""

from __future__ import annotations

import numpy as np

# Natural coordinates of the six nodes.
NODE_COORDS = np.array(
    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]
)

# Local edges as (corner, corner, mid-side) triples, counter-clockwise.
EDGES = np.array([[0, 1, 3], [1, 2, 4], [2, 0, 5]])


def _gauss3() -> tuple[np.ndarray, np.ndarray]:
    pts = np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]])
    return pts, np.full(3, 1 / 6)


def _gauss6() -> tuple[np.ndarray, np.ndarray]:
    a, b = 0.445948490915965, 0.091576213509771
    wa, wb = 0.223381589678011 / 2, 0.109951743655322 / 2
    pts = np.array(
        [
            [a, a],
            [1 - 2 * a, a],
            [a, 1 - 2 * a],
            [b, b],
            [1 - 2 * b, b],
            [b, 1 - 2 * b],
        ]
    )
    return pts, np.array([wa, wa, wa, wb, wb, wb])


GAUSS3 = _gauss3()  # exact for degree 2
GAUSS6 = _gauss6()  # exact for degree 4


def shape_functions(xi: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Evaluates the T6 shape functions.

    Args:
        xi: First natural coordinate, shape (p,).
        eta: Second natural coordinate, shape (p,).

    Returns:
        Shape function values, shape (p, 6).
    """
    xi, eta = np.atleast_1d(xi), np.atleast_1d(eta)
    l1, l2, l3 = 1 - xi - eta, xi, eta
    return np.stack(
        [
            l1 * (2 * l1 - 1),
            l2 * (2 * l2 - 1),
            l3 * (2 * l3 - 1),
            4 * l1 * l2,
            4 * l2 * l3,
            4 * l3 * l1,
        ],
        axis=-1,
    )


def shape_derivatives(xi: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Evaluates the natural derivatives of the T6 shape functions.

    Args:
        xi: First natural coordinate, shape (p,).
        eta: Second natural coordinate, shape (p,).

    Returns:
        ``dN/d(xi, eta)``, shape (p, 2, 6).
    """
    xi, eta = np.atleast_1d(xi), np.atleast_1d(eta)
    l1 = 1 - xi - eta
    z = np.zeros_like(xi)
    dxi = np.stack(
        [1 - 4 * l1, 4 * xi - 1, z, 4 * (l1 - xi), 4 * eta, -4 * eta], axis=-1
    )
    deta = np.stack(
        [1 - 4 * l1, z, 4 * eta - 1, -4 * xi, 4 * xi, 4 * (l1 - eta)], axis=-1
    )
    return np.stack([dxi, deta], axis=1)


def jacobians(coords: np.ndarray, xi: np.ndarray, eta: np.ndarray) -> tuple:
    """Computes Jacobian determinants and physical shape-function gradients.

    Args:
        coords: Element node coordinates, shape (m, 6, 2).
        xi: Natural coordinates of the evaluation points, shape (p,).
        eta: Natural coordinates of the evaluation points, shape (p,).

    Returns:
        A tuple ``(det, grad)`` with ``det`` of shape (m, p) and the gradients
        ``dN/d(x, y)`` of shape (m, p, 2, 6).
    """
    dn = shape_derivatives(xi, eta)  # (p, 2, 6)
    jac = np.einsum("pan,mnb->mpab", dn, coords)  # (m, p, 2, 2) d(x,y)/d(xi,eta)
    det = jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]
    inv = np.empty_like(jac)
    inv[..., 0, 0] = jac[..., 1, 1]
    inv[..., 1, 1] = jac[..., 0, 0]
    inv[..., 0, 1] = -jac[..., 0, 1]
    inv[..., 1, 0] = -jac[..., 1, 0]
    inv /= det[..., None, None]
    grad = np.einsum("mpab,pbn->mpan", inv, dn)
    return det, grad


def strain_matrix(grad: np.ndarray) -> np.ndarray:
    """Builds the strain-displacement matrix ``B``.

    Args:
        grad: Shape-function gradients, shape (..., 2, 6).

    Returns:
        ``B`` of shape (..., 3, 12) mapping element DOFs to Voigt strain.
    """
    b = np.zeros((*grad.shape[:-2], 3, 12))
    b[..., 0, 0::2] = grad[..., 0, :]
    b[..., 1, 1::2] = grad[..., 1, :]
    b[..., 2, 0::2] = grad[..., 1, :]
    b[..., 2, 1::2] = grad[..., 0, :]
    return b


def element_stiffness(
    coords: np.ndarray, d_matrix: np.ndarray, thickness: float = 1.0
) -> np.ndarray:
    """Computes element stiffness matrices with a 6-point rule.

    Args:
        coords: Element node coordinates in m, shape (m, 6, 2).
        d_matrix: Constitutive matrix in Pa, shape (3, 3).
        thickness: Out-of-plane thickness in m.

    Returns:
        Stiffness matrices in N/m, shape (m, 12, 12).

    Raises:
        ValueError: If any element has a non-positive Jacobian.
    """
    pts, wts = GAUSS6
    det, grad = jacobians(coords, pts[:, 0], pts[:, 1])
    if (det <= 0).any():
        raise ValueError("element with non-positive Jacobian (inverted or flat)")
    b = strain_matrix(grad)  # (m, p, 3, 12)
    return thickness * np.einsum("mpai,ab,mpbj,mp,p->mij", b, d_matrix, b, det, wts)


def element_mass(
    coords: np.ndarray, density: float, thickness: float = 1.0
) -> np.ndarray:
    """Computes consistent element mass matrices with a 6-point rule.

    Args:
        coords: Element node coordinates in m, shape (m, 6, 2).
        density: Mass density in kg/m^3.
        thickness: Out-of-plane thickness in m.

    Returns:
        Mass matrices in kg, shape (m, 12, 12).
    """
    pts, wts = GAUSS6
    det, _ = jacobians(coords, pts[:, 0], pts[:, 1])
    n = shape_functions(pts[:, 0], pts[:, 1])  # (p, 6)
    scalar = density * thickness * np.einsum("pi,pj,mp,p->mij", n, n, det, wts)
    mass = np.zeros((len(coords), 12, 12))
    mass[:, 0::2, 0::2] = scalar
    mass[:, 1::2, 1::2] = scalar
    return mass


def element_areas(coords: np.ndarray) -> np.ndarray:
    """Integrates the area of each (possibly curved) element.

    Args:
        coords: Element node coordinates, shape (m, 6, 2).

    Returns:
        Areas, shape (m,).
    """
    pts, wts = GAUSS6
    det, _ = jacobians(coords, pts[:, 0], pts[:, 1])
    return det @ wts


def nodal_strains(coords: np.ndarray, u_elem: np.ndarray) -> np.ndarray:
    """Evaluates the strain at the six nodes of every element.

    The T6 strain is linear on straight-sided elements, so evaluating it at the
    nodes is exact element by element (no Gauss-point extrapolation needed).

    Args:
        coords: Element node coordinates, shape (m, 6, 2).
        u_elem: Element DOF vectors, shape (m, 12).

    Returns:
        Voigt strains, shape (m, 6, 3).
    """
    _, grad = jacobians(coords, NODE_COORDS[:, 0], NODE_COORDS[:, 1])
    b = strain_matrix(grad)  # (m, 6, 3, 12)
    return np.einsum("mpai,mi->mpa", b, u_elem)


def von_mises(
    stress: np.ndarray, poisson_ratio: float = 0.0, plane_strain: bool = False
) -> np.ndarray:
    """Computes the von Mises equivalent stress.

    Args:
        stress: Voigt stresses ``[sxx, syy, sxy]``, shape (..., 3).
        poisson_ratio: Needed for the out-of-plane stress in plane strain.
        plane_strain: Whether ``szz = nu (sxx + syy)`` (plane strain) or 0.

    Returns:
        Equivalent stress, shape (...).
    """
    sxx, syy, sxy = stress[..., 0], stress[..., 1], stress[..., 2]
    szz = poisson_ratio * (sxx + syy) if plane_strain else np.zeros_like(sxx)
    return np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * sxy**2
    )


def equivalent_strain(
    strain: np.ndarray, poisson_ratio: float = 0.0, plane_strain: bool = True
) -> np.ndarray:
    """Computes the von Mises equivalent strain ``sqrt(2/3 e':e')``.

    Args:
        strain: Voigt strains ``[exx, eyy, gxy]`` (engineering shear), shape
            (..., 3).
        poisson_ratio: Needed for the out-of-plane strain in plane stress.
        plane_strain: Whether ``ezz = 0`` (plane strain) or
            ``ezz = -nu / (1 - nu) (exx + eyy)`` (plane stress).

    Returns:
        Equivalent strain, shape (...); ``gxy / sqrt(3)`` for pure shear.
    """
    exx, eyy, gxy = strain[..., 0], strain[..., 1], strain[..., 2]
    if plane_strain:
        ezz = np.zeros_like(exx)
    else:
        ezz = -poisson_ratio / (1 - poisson_ratio) * (exx + eyy)
    return (np.sqrt(2) / 3) * np.sqrt(
        (exx - eyy) ** 2 + (eyy - ezz) ** 2 + (ezz - exx) ** 2 + 1.5 * gxy**2
    )
