"""Body-agnostic immersed-boundary description of a placed geometry.

``ImmersedBody`` turns a ``PlacedGeometry`` into everything the IBM kernels
need: Lagrangian marker positions with per-marker arc length, the 4x4 Peskin
stencil on the lattice, calibrated Lagrangian volume weights and the force
bookkeeping. It carries no fluid state, so several bodies can share a solver.

Arrays are indexed ``[x, y]`` and all lengths are in lattice cells.

A body may be anchored to the bottom or top channel wall: it then touches or
reaches into the wall, its markers outside the fluid are dropped and the wall
condition holds the fluid there. Walls lie half a cell outside the first and
last node rows (``y = -0.5`` and ``y = ny - 0.5``).
"""

from __future__ import annotations

import numpy as np

from src.geometry.base import MarkerSet, PlacedGeometry

WALL_MARGIN = 0.25  # markers closer than this to an anchored wall line are dropped


def wall_y(wall: str, ny: int) -> float:
    """Returns the lattice y coordinate of a channel wall line.

    Args:
        wall: ``"bottom"`` or ``"top"``.
        ny: Lattice nodes in y.

    Returns:
        ``-0.5`` for the bottom wall, ``ny - 0.5`` for the top wall.

    Raises:
        ValueError: If the wall is unknown.
    """
    if wall == "bottom":
        return -0.5
    if wall == "top":
        return ny - 0.5
    raise ValueError(f"unknown wall {wall!r}; choose 'bottom' or 'top'")


def peskin_delta(r: np.ndarray) -> np.ndarray:
    """Evaluates Peskin's 4-point regularised 1D delta function.

    Args:
        r: Distances in lattice units between a marker and grid nodes.

    Returns:
        Delta weights with the same shape as ``r``; zero for ``|r| >= 2``.
    """
    a = np.abs(r)
    inner = (3 - 2 * a + np.sqrt(np.maximum(1 + 4 * a - 4 * a**2, 0))) / 8
    outer = (5 - 2 * a - np.sqrt(np.maximum(-7 + 12 * a - 4 * a**2, 0))) / 8
    return np.where(a <= 1, inner, np.where(a <= 2, outer, 0.0))


def build_stencil(
    markers: np.ndarray, nx: int, ny: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds the 4x4 interpolation stencil around each marker.

    Args:
        markers: Marker positions in lattice units, shape (n, 2).
        nx: Lattice nodes in x.
        ny: Lattice nodes in y.

    Stencil nodes off the lattice (markers next to an anchored wall) get zero
    weight, and the weights of such a marker are rescaled to sum to one, a
    one-sided delta. Stencils fully on the lattice are left untouched.

    Returns:
        A tuple ``(ix, iy, weights)``, each of shape (n, 4, 4): the node indices
        (clipped to the lattice) and the delta weights.
    """
    base = np.floor(markers).astype(np.int64)
    off = np.arange(-1, 3)
    ix = base[:, 0, None] + off[None]
    iy = base[:, 1, None] + off[None]
    wx = peskin_delta(markers[:, 0, None] - ix)
    wy = peskin_delta(markers[:, 1, None] - iy)
    weights = wx[:, :, None] * wy[:, None, :]
    ixx = np.broadcast_to(ix[:, :, None], weights.shape)
    iyy = np.broadcast_to(iy[:, None, :], weights.shape)
    off_lattice = (ixx < 0) | (ixx > nx - 1) | (iyy < 0) | (iyy > ny - 1)
    cut = off_lattice.any(axis=(1, 2))
    if cut.any():
        weights = np.where(off_lattice, 0.0, weights)
        total = weights[cut].sum(axis=(1, 2))
        if (total <= 0).any():
            raise ValueError("a marker stencil lies entirely off the lattice")
        weights[cut] /= total[:, None, None]
    return np.clip(ixx, 0, nx - 1), np.clip(iyy, 0, ny - 1), weights


def calibrate_volumes(
    stencil: tuple[np.ndarray, np.ndarray, np.ndarray],
    ds: np.ndarray,
    ny: int,
    regularization: float = 0.0,
) -> np.ndarray:
    """Calibrates the Lagrangian volume weight of every marker.

    The weights are proportional to the marker arc length, ``v = c * ds``, with
    one scalar ``c`` chosen by least squares so that interpolating a spread
    constant field returns that constant as closely as possible. With
    ``A_lk = sum_x delta(x - X_l) delta(x - X_k)`` the per-marker gain is
    ``(A v)_l``. The exact solve ``A v = 1`` is avoided because ``A`` becomes
    ill-conditioned for markers closer than about one lattice spacing.

    With ``regularization = lam > 0`` the scalar solution ``v0`` is refined by
    the Tikhonov solve ``min |A v - 1|^2 + lam |v - v0|^2``. This evens out the
    gain on bodies with corners or thin trailing edges (a NACA2412 trailing edge
    goes from gains of 0.82-1.50 to 0.89-1.07 at ``lam = 0.01``) while keeping
    the weights positive; if a weight would become non-positive the scalar
    solution is returned instead.

    Args:
        stencil: Output of ``build_stencil``.
        ds: Arc length of each marker, shape (n,); may be non-uniform.
        ny: Lattice nodes in y (for flattening node indices).
        regularization: Tikhonov weight ``lam``; 0 gives the plain scalar
            calibration (used by the cylinder benchmark).

    Returns:
        Positive volume weights, shape (n,).
    """
    ix, iy, w = stencil
    n = len(ds)
    flat = (ix * ny + iy).reshape(n, -1)
    nodes, inverse = np.unique(flat, return_inverse=True)
    mat = np.zeros((n, len(nodes)))
    rows = np.repeat(np.arange(n), flat.shape[1])
    np.add.at(mat, (rows, inverse.ravel()), w.reshape(-1))
    gram = mat @ mat.T
    gain = gram @ ds
    v0 = gain.sum() / (gain @ gain) * ds
    if regularization <= 0:
        return v0
    v = np.linalg.solve(
        gram.T @ gram + regularization * np.eye(n),
        gram.T @ np.ones(n) + regularization * v0,
    )
    return v if (v > 0).all() else v0


class ImmersedBody:
    """A placed geometry prepared for the immersed-boundary method.

    Attributes:
        placed: The geometry in world coordinates.
        nx: Lattice nodes in x.
        ny: Lattice nodes in y.
        spacing: Target marker spacing in lattice cells.
        regularization: Tikhonov weight of the volume calibration.
        anchors: Walls (``"bottom"``, ``"top"``) the body is fixed to.
        marker_set: World-frame markers (points, normals, arc length); on an
            anchored body only those inside the fluid.
        stencil: ``(ix, iy, weights)`` arrays of shape (n, 4, 4).
        marker_volume: Calibrated Lagrangian volume of each marker, shape (n,).
        marker_force: Force density applied to the fluid at each marker, shape
            (n, 2); written by the solver every step.
    """

    def __init__(
        self,
        placed: PlacedGeometry,
        nx: int,
        ny: int,
        spacing: float = 1.0,
        regularization: float = 0.01,
        marker_set: MarkerSet | None = None,
        anchors: tuple[str, ...] = (),
    ) -> None:
        """Builds markers, stencil and volumes for a placed geometry.

        Args:
            placed: The geometry, already placed in the lattice frame.
            nx: Lattice nodes in x.
            ny: Lattice nodes in y.
            spacing: Target marker arc-length spacing in lattice cells.
            regularization: Tikhonov weight for the volume calibration; use 0
                for the plain scalar calibration.
            marker_set: Optional precomputed world-frame markers that replace the
                resampling of ``placed``.
            anchors: Walls the body is fixed to; it must touch or reach into
                each, and its markers closer than ``WALL_MARGIN`` to the wall
                line, or beyond it, are dropped.

        Raises:
            ValueError: If the body is too small for ``spacing``, lies within
                2 cells of a lattice edge it is not anchored to (the delta
                stencil would be clipped), does not reach an anchor wall, or
                keeps no marker.
        """
        self.placed = placed
        self.nx, self.ny, self.spacing = nx, ny, spacing
        self.regularization = regularization
        self.anchors = tuple(dict.fromkeys(anchors))
        markers = marker_set if marker_set is not None else placed.markers(spacing)
        for wall in self.anchors:
            markers = self._cut_at_wall(markers, wall)
        self.marker_set: MarkerSet = markers
        self.validate_inside()
        self.stencil = build_stencil(self.marker_set.points, nx, ny)
        self.marker_volume = calibrate_volumes(
            self.stencil, self.ds, ny, regularization
        )
        self.marker_force = np.zeros((len(self.marker_set), 2))

    @property
    def markers(self) -> np.ndarray:
        """Returns the marker positions, shape (n, 2)."""
        return self.marker_set.points

    @property
    def ds(self) -> np.ndarray:
        """Returns the per-marker arc length, shape (n,)."""
        return self.marker_set.ds

    @property
    def reference_length(self) -> float:
        """Returns the length used to normalise force coefficients."""
        return self.marker_set.reference_length

    def _cut_at_wall(self, markers: MarkerSet, wall: str) -> MarkerSet:
        """Drops the markers on or beyond an anchor wall.

        Args:
            markers: World-frame markers.
            wall: ``"bottom"`` or ``"top"``.

        Returns:
            The markers inside the fluid.

        Raises:
            ValueError: If the body does not reach the wall or no marker is
                left.
        """
        y0 = wall_y(wall, self.ny)
        bbox = self.placed.bbox()
        sign = -1.0 if wall == "bottom" else 1.0  # into the wall
        reach = bbox[1] if wall == "bottom" else bbox[3]
        if sign * (reach - y0) < -WALL_MARGIN:
            raise ValueError(
                f"body anchored to the {wall} wall must touch or reach into it "
                f"(wall at y={y0:g}, body box {bbox})"
            )
        keep = sign * (markers.points[:, 1] - y0) < -WALL_MARGIN
        if not keep.any():
            raise ValueError(f"body anchored to the {wall} wall lies inside the wall")
        return markers.subset(keep)

    def validate_inside(self) -> None:
        """Checks that every marker stencil lies on the lattice.

        The stencil spans ``floor(x) - 1 .. floor(x) + 2``. Next to an anchor
        wall the stencil may be cut (see ``build_stencil``).

        Raises:
            ValueError: If any stencil would be clipped by an edge the body is
                not anchored to.
        """
        base = np.floor(self.markers).astype(np.int64)
        low_y = "bottom" not in self.anchors and base[:, 1].min() < 1
        high_y = "top" not in self.anchors and base[:, 1].max() > self.ny - 3
        if base[:, 0].min() < 1 or base[:, 0].max() > self.nx - 3 or low_y or high_y:
            raise ValueError(
                "body must lie at least 2 cells inside the lattice edges "
                f"(bbox={self.placed.bbox()}, lattice={self.nx}x{self.ny})"
            )

    def solid_mask(self) -> np.ndarray:
        """Marks the lattice nodes inside the body.

        Returns:
            Boolean array of shape (nx, ny), True where the signed distance is
            non-positive.
        """
        return self.placed.sdf_grid(self.nx, self.ny) <= 0.0

    def clearance_to(self, other: ImmersedBody) -> float:
        """Estimates the gap to another body from the marker signed distances.

        Args:
            other: Another body in the same lattice frame.

        Returns:
            The smallest signed distance of either body's markers to the other
            body; negative if the bodies overlap.
        """
        a = other.placed.sdf(self.markers[:, 0], self.markers[:, 1]).min()
        b = self.placed.sdf(other.markers[:, 0], other.markers[:, 1]).min()
        return float(min(a, b))

    def force_on_body(self) -> tuple[float, float]:
        """Computes the hydrodynamic force on the body.

        Returns:
            ``(Fx, Fy)`` in lattice units: minus the force the markers exert on
            the fluid.
        """
        total = (self.marker_force * self.marker_volume[:, None]).sum(axis=0)
        return float(-total[0]), float(-total[1])

    def torque_on_body(self) -> float:
        """Computes the hydrodynamic torque about the body reference point.

        Returns:
            The counter-clockwise torque in lattice units.
        """
        r = self.markers - self.marker_set.centroid
        f = -self.marker_force * self.marker_volume[:, None]
        return float((r[:, 0] * f[:, 1] - r[:, 1] * f[:, 0]).sum())


def check_no_overlap(
    bodies: list[ImmersedBody],
    clearance: float = 4.0,
    ids: list[int] | None = None,
) -> None:
    """Rejects bodies that overlap or sit closer than ``clearance`` cells.

    Args:
        bodies: Bodies in one lattice frame.
        ids: Labels used in the error message, one per body; the list
            positions if omitted.
        clearance: Minimum allowed gap in lattice cells (the delta stencils of
            two bodies must not share nodes, so keep this at least 4).

    Raises:
        ValueError: If any pair is closer than ``clearance``.
    """
    labels = ids if ids is not None else list(range(len(bodies)))
    for i, a in enumerate(bodies):
        for j in range(i + 1, len(bodies)):
            gap = a.clearance_to(bodies[j])
            if gap < clearance:
                raise ValueError(
                    f"bodies {labels[i]} and {labels[j]} are closer than "
                    f"{clearance} cells (gap {gap:.2f})"
                )
