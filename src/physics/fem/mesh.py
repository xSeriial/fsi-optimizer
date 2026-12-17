"""Quadratic triangle meshes of the parametric geometries.

``mesh_geometry`` builds a T6 mesh of any ``Geometry`` in its body frame:

1. The outline is resampled with a uniform spacing ``h`` per smooth piece;
   sharp corners (rectangle corners, the airfoil trailing edge) are kept as
   vertices.
2. Hex-packed interior points are kept where the signed distance is below
   ``-0.6 h``.
3. A Delaunay triangulation (``scipy.spatial``) is made conforming to the
   outline: boundary segments missing from it are split at their midpoint until
   all are present. Triangles whose centroid lies outside the body are dropped.
4. Interior nodes are Laplace-smoothed and the corner mesh is promoted to T6;
   boundary mid-side nodes are placed on the exact outline.

Coordinates are scaled by ``dx`` (m per lattice cell), so the mesh is in SI
units while ``h`` and the geometry stay in lattice cells.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from src.geometry.base import Geometry
from src.physics.fem.elements import element_areas

_DENSE = 8192
_CORNER_ANGLE = np.deg2rad(20.0)


@dataclass(frozen=True)
class TriMesh6:
    """A mesh of quadratic 6-node triangles in the body frame.

    Attributes:
        nodes: Node coordinates in m, shape (n, 2).
        elements: Node indices per element, shape (m, 6), counter-clockwise
            corners followed by the mid-side nodes of edges 0-1, 1-2, 2-0.
        boundary_edges: Boundary edges ``(a, b, mid)`` ordered
            counter-clockwise along the outline, shape (k, 3).
        dx: Length of one lattice cell in m (body frame scale).
        geometry_area: Area of the exact geometry in m^2, for quality checks.
    """

    nodes: np.ndarray
    elements: np.ndarray
    boundary_edges: np.ndarray
    dx: float = 1.0
    geometry_area: float = field(default=float("nan"))

    @property
    def n_nodes(self) -> int:
        """Returns the number of nodes."""
        return len(self.nodes)

    @property
    def n_dofs(self) -> int:
        """Returns the number of degrees of freedom (2 per node)."""
        return 2 * len(self.nodes)

    def element_coords(self) -> np.ndarray:
        """Gathers the node coordinates of every element.

        Returns:
            Coordinates, shape (m, 6, 2).
        """
        return self.nodes[self.elements]

    def area(self) -> float:
        """Integrates the meshed area.

        Returns:
            Area in m^2.
        """
        return float(element_areas(self.element_coords()).sum())

    def boundary_nodes(self) -> np.ndarray:
        """Lists the nodes on the outline.

        Returns:
            Sorted unique node indices.
        """
        return np.unique(self.boundary_edges)

    def min_angle(self) -> float:
        """Finds the smallest corner angle of the straight-sided elements.

        Returns:
            Minimum angle in degrees.
        """
        p = self.nodes[self.elements[:, :3]]
        angles = []
        for i in range(3):
            a = p[:, (i + 1) % 3] - p[:, i]
            b = p[:, (i + 2) % 3] - p[:, i]
            norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            cos = (a * b).sum(1) / norm
            angles.append(np.arccos(np.clip(cos, -1, 1)))
        return float(np.rad2deg(np.min(angles)))

    def quality(self) -> dict[str, float]:
        """Summarises the mesh quality.

        Returns:
            Node and element counts, minimum angle in degrees and the relative
            area error against the exact geometry.
        """
        return {
            "nodes": float(self.n_nodes),
            "elements": float(len(self.elements)),
            "min_angle_deg": self.min_angle(),
            "area_rel_error": abs(self.area() / self.geometry_area - 1.0),
        }


class _Outline:
    """Arc-length parametrisation of a dense closed outline."""

    def __init__(self, geometry: Geometry) -> None:
        dense = geometry.outline(_DENSE)
        self.closed = np.vstack([dense, dense[:1]])
        seg = np.linalg.norm(np.diff(self.closed, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.s[-1])
        # turning angle at every dense vertex
        t_out = np.diff(self.closed, axis=0)
        t_in = np.roll(t_out, 1, axis=0)
        cross = t_in[:, 0] * t_out[:, 1] - t_in[:, 1] * t_out[:, 0]
        turn = np.abs(np.arctan2(cross, (t_in * t_out).sum(1)))
        self.corners = self.s[:-1][turn > _CORNER_ANGLE]

    def at(self, s: np.ndarray) -> np.ndarray:
        """Evaluates outline points at arc-length positions (wrapped)."""
        s = np.mod(s, self.length)
        return np.stack(
            [np.interp(s, self.s, self.closed[:, k]) for k in range(2)], axis=1
        )

    def sample(self, h: float) -> np.ndarray:
        """Returns arc-length positions with spacing about ``h``, corners kept."""
        breaks = np.sort(self.corners) if len(self.corners) else np.array([0.0])
        stops = np.append(breaks, breaks[0] + self.length)
        out = []
        for a, b in zip(stops[:-1], stops[1:], strict=True):
            n = max(1, int(round((b - a) / h)))
            out.append(a + (b - a) * np.arange(n) / n)
        return np.sort(np.mod(np.concatenate(out), self.length))


def _hex_points(lo: np.ndarray, hi: np.ndarray, h: float) -> np.ndarray:
    dy = h * np.sqrt(3) / 2
    ys = np.arange(lo[1], hi[1] + dy, dy)
    rows = []
    for i, y in enumerate(ys):
        xs = np.arange(lo[0] + (h / 2) * (i % 2), hi[0] + h, h)
        rows.append(np.stack([xs, np.full(len(xs), y)], axis=1))
    return np.vstack(rows)


def _orient_ccw(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    p = points[tris]
    area2 = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (
        p[:, 2, 0] - p[:, 0, 0]
    ) * (p[:, 1, 1] - p[:, 0, 1])
    tris = tris.copy()
    flip = area2 < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return tris


def _edge_set(tris: np.ndarray) -> set[tuple[int, int]]:
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e.sort(axis=1)
    return set(map(tuple, e.tolist()))


def _triangulate(
    geometry: Geometry, outline: _Outline, h: float, max_splits: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds a boundary-conforming linear triangulation.

    Returns:
        ``(points, triangles, s_boundary)``; the first ``len(s_boundary)``
        points are the outline points in counter-clockwise order.
    """
    s_b = outline.sample(h)
    boundary = outline.at(s_b)
    lo, hi = boundary.min(0), boundary.max(0)
    interior = _hex_points(lo, hi, h)
    interior = interior[geometry.sdf(interior[:, 0], interior[:, 1]) < -0.6 * h]
    for _ in range(max_splits):
        boundary = outline.at(s_b)
        nb = len(boundary)
        # drop interior points that encroach a boundary segment
        nxt = np.roll(boundary, -1, axis=0)
        mid, rad = (boundary + nxt) / 2, np.linalg.norm(nxt - boundary, axis=1) / 2
        if len(interior):
            tree = cKDTree(interior)
            hits = tree.query_ball_point(mid, rad * 1.05)
            drop = np.unique(np.concatenate([np.asarray(h, int) for h in hits]))
            interior = np.delete(interior, drop, axis=0)
        points = np.vstack([boundary, interior])
        tris = Delaunay(points).simplices
        c = points[tris].mean(axis=1)
        tris = tris[geometry.sdf(c[:, 0], c[:, 1]) < 0]
        edges = _edge_set(tris)
        idx = np.arange(nb)
        pairs = np.sort(np.stack([idx, (idx + 1) % nb], axis=1), axis=1)
        missing = np.array([tuple(p) not in edges for p in pairs.tolist()])
        if not missing.any():
            return points, _orient_ccw(points, tris), s_b
        s_next = np.where(idx + 1 < nb, s_b[(idx + 1) % nb], s_b[0] + outline.length)
        new = (s_b[missing] + s_next[missing]) / 2
        s_b = np.sort(np.mod(np.concatenate([s_b, new]), outline.length))
    raise ValueError(
        f"could not recover the outline in {max_splits} refinements; reduce h"
    )


def _smooth(
    points: np.ndarray, tris: np.ndarray, n_boundary: int, iterations: int
) -> np.ndarray:
    """Laplace-smooths interior points, rejecting moves that invert elements."""
    n = len(points)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    deg = np.bincount(e[:, 0], minlength=n).astype(float)
    pts = points.copy()
    for _ in range(iterations):
        acc = np.zeros_like(pts)
        np.add.at(acc, e[:, 0], pts[e[:, 1]])
        trial = pts.copy()
        trial[n_boundary:] = acc[n_boundary:] / deg[n_boundary:, None]
        p = trial[tris]
        area2 = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (
            p[:, 2, 0] - p[:, 0, 0]
        ) * (p[:, 1, 1] - p[:, 0, 1])
        if (area2 <= 0).any():
            break
        pts = trial
    return pts


def mesh_geometry(
    geometry: Geometry,
    h: float,
    dx: float = 1.0,
    smoothing: int = 5,
    max_splits: int = 12,
) -> TriMesh6:
    """Meshes a geometry with quadratic triangles.

    Args:
        geometry: The body, in its own frame (lattice cells).
        h: Target element size in lattice cells.
        dx: Physical size of one lattice cell in m; node coordinates are
            multiplied by it.
        smoothing: Laplace smoothing iterations for interior nodes.
        max_splits: Maximum boundary refinements to recover the outline.

    Returns:
        The T6 mesh in m.

    Raises:
        ValueError: If ``h`` or ``dx`` is not positive, the body is too small
            for ``h``, or the outline cannot be recovered.
    """
    if h <= 0 or dx <= 0:
        raise ValueError("h and dx must be positive")
    outline = _Outline(geometry)
    if outline.length / h < 6:
        raise ValueError(f"body too small for element size h={h}")
    points, tris, s_b = _triangulate(geometry, outline, h, max_splits)
    nb = len(s_b)
    points = _smooth(points, tris, nb, smoothing)

    # promote to T6: one mid-side node per unique edge
    local = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    key = np.sort(local, axis=1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    mids = points[uniq].mean(axis=1)
    # boundary edges join consecutive outline points: place mid-nodes on it
    idx = np.arange(nb)
    s_next = np.where(idx + 1 < nb, s_b[(idx + 1) % nb], s_b[0] + outline.length)
    b_pairs = np.sort(np.stack([idx, (idx + 1) % nb], axis=1), axis=1)
    lookup = {tuple(p): i for i, p in enumerate(uniq.tolist())}
    b_edge_ids = np.array([lookup[tuple(p)] for p in b_pairs.tolist()])
    mids[b_edge_ids] = outline.at((s_b + s_next) / 2)

    n_corner = len(points)
    nodes = np.vstack([points, mids])
    m = len(tris)
    mid_idx = n_corner + inv.reshape(3, m).T  # edges 0-1, 1-2, 2-0
    elements = np.hstack([tris, mid_idx])
    boundary_edges = np.stack([idx, (idx + 1) % nb, n_corner + b_edge_ids], axis=1)
    return TriMesh6(
        nodes=nodes * dx,
        elements=elements.astype(np.int64),
        boundary_edges=boundary_edges.astype(np.int64),
        dx=float(dx),
        geometry_area=float(geometry.area()) * dx**2,
    )
