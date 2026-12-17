"""Geometry helpers for plotting bodies and T6 meshes."""

from __future__ import annotations

import numpy as np
from matplotlib.tri import Triangulation

from src.geometry import Geometry

# The four linear sub-triangles of a T6 element (corners 0-2, mid-sides 3-5).
T6_SUBTRIANGLES = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]])


def _rotation(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def outline_world(body, dx: float = 1.0, n: int = 256) -> np.ndarray:
    """Rebuilds the placed outline of a body from its stored geometry.

    Args:
        body: A ``BodyCouplingResult``.
        dx: Multiplier for the coordinates (1: lattice cells, m per cell: SI).
        n: Outline resolution.

    Returns:
        Closed polygon in world coordinates, shape (m + 1, 2).
    """
    geometry = Geometry.from_dict(body.geometry)
    pts = geometry.placed(tuple(body.position), body.angle).outline(n)
    return np.vstack([pts, pts[:1]]) * dx


def to_world(body, points_m: np.ndarray, dx: float) -> np.ndarray:
    """Maps body-frame points in m to world coordinates in m.

    Args:
        body: A ``BodyCouplingResult`` (placement in lattice cells).
        points_m: Body-frame points in m, shape (p, 2).
        dx: Cell size in m.

    Returns:
        World points in m, shape (p, 2).
    """
    return points_m @ _rotation(body.angle).T + np.asarray(body.position) * dx


def vectors_to_world(body, vectors: np.ndarray) -> np.ndarray:
    """Rotates body-frame vectors (displacements, forces) into the world frame.

    Args:
        body: A ``BodyCouplingResult``.
        vectors: Vectors, shape (p, 2).

    Returns:
        Rotated vectors, shape (p, 2).
    """
    return vectors @ _rotation(body.angle).T


def mesh_triangulation(nodes: np.ndarray, elements: np.ndarray) -> Triangulation:
    """Splits every T6 element into four linear triangles for matplotlib.

    All six nodal values of an element are then used by ``tricontourf`` and
    ``tripcolor``.

    Args:
        nodes: Node coordinates, shape (n, 2).
        elements: T6 connectivity, shape (m, 6).

    Returns:
        Triangulation with ``4 m`` triangles.
    """
    triangles = elements[:, T6_SUBTRIANGLES].reshape(-1, 3)
    return Triangulation(nodes[:, 0], nodes[:, 1], triangles)


def boundary_polygon(nodes: np.ndarray, boundary_edges: np.ndarray) -> np.ndarray:
    """Builds the closed outline polygon through corner and mid-side nodes.

    Args:
        nodes: Node coordinates, shape (n, 2).
        boundary_edges: Ordered outline edges ``(a, b, mid)``, shape (k, 3).

    Returns:
        Closed polygon, shape (2 k + 1, 2).
    """
    order = boundary_edges[:, [0, 2]].ravel()
    return np.vstack([nodes[order], nodes[order[:1]]])


def deformation_scale(
    nodes: np.ndarray, displacement: np.ndarray, fraction: float = 0.1
) -> float:
    """Chooses a display magnification for the deformed shape.

    Args:
        nodes: Node coordinates, shape (n, 2).
        displacement: Nodal displacement, same units, shape (n, 2).
        fraction: Peak displayed displacement as a fraction of the body size.

    Returns:
        Magnification factor; 0 if the body does not move.
    """
    peak = float(np.linalg.norm(displacement, axis=1).max(initial=0.0))
    size = float(np.ptp(nodes, axis=0).max())
    return 0.0 if peak == 0 else fraction * size / peak
