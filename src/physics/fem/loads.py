"""Boundary loads for the FEM solver.

``surface_loads`` is the entry point for the fluid-structure coupling: point
forces at arbitrary positions on (or near) the outline, e.g. IBM marker forces
transformed to the body frame, are projected onto the nearest boundary edge and
distributed consistently with the quadratic edge shape functions. This
preserves the total force exactly and the moment for points on the outline.
"""

from __future__ import annotations

import numpy as np

from src.physics.fem.mesh import TriMesh6


def _edge_shape(t: np.ndarray) -> np.ndarray:
    """Evaluates the 1D quadratic edge shape functions ``(a, b, mid)``.

    Args:
        t: Edge parameter in [0, 1], shape (p,).

    Returns:
        Weights, shape (p, 3).
    """
    return np.stack([(1 - t) * (1 - 2 * t), t * (2 * t - 1), 4 * t * (1 - t)], axis=1)


def project_to_boundary(
    mesh: TriMesh6, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Finds the nearest boundary edge and edge parameter for each point.

    The parameter is that of the orthogonal projection on the edge chord, which
    matches the arc-length position on the (nearly straight) quadratic edge.

    Args:
        mesh: The mesh.
        points: Positions in m (body frame), shape (p, 2).

    Returns:
        A tuple ``(edge, t)``: boundary edge indices of shape (p,) and edge
        parameters in [0, 1] of shape (p,).
    """
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    a = mesh.nodes[mesh.boundary_edges[:, 0]]
    ab = mesh.nodes[mesh.boundary_edges[:, 1]] - a
    ab2 = np.maximum((ab**2).sum(axis=1), 1e-300)
    edge = np.empty(len(pts), dtype=np.int64)
    t_out = np.empty(len(pts))
    for s in range(0, len(pts), 1024):
        p = pts[s : s + 1024]
        ap = p[:, None, :] - a[None]
        t = np.clip((ap * ab[None]).sum(axis=2) / ab2[None], 0.0, 1.0)
        d2 = ((ap - t[..., None] * ab[None]) ** 2).sum(axis=2)
        k = d2.argmin(axis=1)
        edge[s : s + 1024] = k
        t_out[s : s + 1024] = t[np.arange(len(p)), k]
    return edge, t_out


def boundary_interpolation(
    mesh: TriMesh6, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Builds the interpolation from boundary nodes to arbitrary points.

    Args:
        mesh: The mesh.
        points: Positions in m (body frame), shape (p, 2).

    Returns:
        A tuple ``(nodes, weights)`` of shape (p, 3) each: the three nodes of
        the nearest boundary edge and their quadratic shape-function weights.
    """
    edge, t = project_to_boundary(mesh, points)
    return mesh.boundary_edges[edge], _edge_shape(t)


def surface_loads(
    mesh: TriMesh6,
    points: np.ndarray,
    forces: np.ndarray,
    max_distance: float | None = None,
) -> np.ndarray:
    """Distributes point forces on the outline to consistent nodal loads.

    Args:
        mesh: The mesh.
        points: Force application points in m (body frame), shape (p, 2).
        forces: Forces in N (per unit depth for plane strain with unit
            thickness), shape (p, 2), in the body frame.
        max_distance: Largest allowed distance of a point from the outline
            in m; defaults to 3 lattice cells (``3 * mesh.dx``), which covers
            IBM markers while catching points given in the wrong units or
            frame.

    Returns:
        Global load vector, shape (2 n_nodes,).

    Raises:
        ValueError: If ``points`` and ``forces`` have different shapes or a
            point lies farther than ``max_distance`` from the outline.
    """
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    f = np.atleast_2d(np.asarray(forces, dtype=float))
    if pts.shape != f.shape or pts.shape[1] != 2:
        raise ValueError("points and forces must both have shape (p, 2)")
    edge, t = project_to_boundary(mesh, pts)
    a = mesh.nodes[mesh.boundary_edges[edge, 0]]
    b = mesh.nodes[mesh.boundary_edges[edge, 1]]
    dist = np.linalg.norm(pts - (a + t[:, None] * (b - a)), axis=1)
    limit = 3.0 * mesh.dx if max_distance is None else max_distance
    if len(dist) and dist.max() > limit:
        raise ValueError(
            f"load point {dist.max():.3g} m from the outline (limit {limit:.3g} m); "
            "check units (m) and frame (body)"
        )
    nodes, w = mesh.boundary_edges[edge], _edge_shape(t)
    load = np.zeros(mesh.n_dofs)
    for c in range(2):
        np.add.at(load, 2 * nodes + c, w * f[:, c, None])
    return load


def pressure_load(
    mesh: TriMesh6, pressure: float, thickness: float = 1.0
) -> np.ndarray:
    """Builds the nodal loads of a uniform pressure on the whole outline.

    Args:
        mesh: The mesh.
        pressure: Pressure in Pa; positive values push into the body.
        thickness: Out-of-plane thickness in m.

    Returns:
        Global load vector in N, shape (2 n_nodes,).
    """
    gp = np.array([0.5 - np.sqrt(15) / 10, 0.5, 0.5 + np.sqrt(15) / 10])
    gw = np.array([5 / 18, 8 / 18, 5 / 18])
    n = _edge_shape(gp)  # (g, 3)
    dn = np.stack([4 * gp - 3, 4 * gp - 1, 4 - 8 * gp], axis=1)  # dN/dt
    xe = mesh.nodes[mesh.boundary_edges]  # (k, 3, 2)
    tangent = np.einsum("gi,kic->kgc", dn, xe)  # dx/dt
    # outward normal times ds for a counter-clockwise outline: (y', -x')
    nds = np.stack([tangent[..., 1], -tangent[..., 0]], axis=-1)
    fe = -pressure * thickness * np.einsum("gi,kgc,g->kic", n, nds, gw)
    load = np.zeros(mesh.n_dofs)
    for c in range(2):
        np.add.at(load, 2 * mesh.boundary_edges + c, fe[..., c])
    return load
