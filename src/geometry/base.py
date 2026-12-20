"""Geometry base class, marker sets and rigid placement.

Bodies are defined in a *body frame* (lengths in lattice cells, origin at the
body's reference point, x along the flow) as a closed counter-clockwise outline
and a signed distance function (negative inside). ``PlacedGeometry`` applies a
rotation and translation to put the body into the fluid domain.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, ClassVar

import numpy as np

_DENSE = 4096  # outline resolution used for resampling and generic SDFs


def polygon_area(poly: np.ndarray) -> float:
    """Computes the signed area of a closed polygon (shoelace formula).

    Args:
        poly: Vertices, shape (n, 2), without a repeated closing point.

    Returns:
        Signed area, positive for counter-clockwise ordering.
    """
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def polyline_sdf(poly: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Evaluates the signed distance to a closed polygon.

    Args:
        poly: Vertices, shape (n, 2), without a repeated closing point.
        x: Query x positions, any shape.
        y: Query y positions, same shape as ``x``.

    Returns:
        Signed distance with the shape of ``x``; negative inside the polygon.
    """
    shape = np.shape(x)
    q = np.stack([np.ravel(x), np.ravel(y)], axis=1).astype(float)
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    ab2 = np.maximum((ab**2).sum(axis=1), 1e-300)
    out = np.empty(len(q))
    for s in range(0, len(q), 2048):
        p = q[s : s + 2048]
        ap = p[:, None, :] - a[None]
        t = np.clip((ap * ab[None]).sum(axis=2) / ab2[None], 0.0, 1.0)
        d = ap - t[..., None] * ab[None]
        dist = np.sqrt((d**2).sum(axis=2)).min(axis=1)
        # even-odd ray casting along +x for the inside test
        py = p[:, 1:2]
        cond = (a[None, :, 1] > py) != (b[None, :, 1] > py)
        xint = a[None, :, 0] + (py - a[None, :, 1]) * ab[None, :, 0] / np.where(
            ab[None, :, 1] == 0, 1.0, ab[None, :, 1]
        )
        inside = (cond & (p[:, 0:1] < xint)).sum(axis=1) % 2 == 1
        out[s : s + 2048] = np.where(inside, -dist, dist)
    return out.reshape(shape)


@dataclass(frozen=True)
class MarkerSet:
    """Lagrangian marker description of a body surface for the IBM.

    Attributes:
        points: Marker positions, shape (n, 2).
        normals: Outward unit normals, shape (n, 2).
        ds: Arc length associated with each marker, shape (n,).
        reference_length: Length used to normalise force coefficients.
        centroid: Body reference point (not the area centroid) in the same frame
            as ``points``.
    """

    points: np.ndarray
    normals: np.ndarray
    ds: np.ndarray
    reference_length: float
    centroid: np.ndarray

    def __len__(self) -> int:
        """Returns the number of markers."""
        return len(self.points)

    def subset(self, keep: np.ndarray) -> MarkerSet:
        """Selects some of the markers.

        Args:
            keep: Boolean mask or index array over the markers.

        Returns:
            A marker set with the selected markers and the same reference
            length and centroid.
        """
        return MarkerSet(
            points=self.points[keep],
            normals=self.normals[keep],
            ds=self.ds[keep],
            reference_length=self.reference_length,
            centroid=self.centroid,
        )


class Geometry(ABC):
    """A parametric closed 2D body (frozen dataclass subclasses).

    Subclasses are frozen dataclasses whose fields are the user parameters;
    they implement ``outline`` and ``reference_length`` and validate in
    ``__post_init__``. Every subclass is registered by name for ``from_dict``.
    """

    _registry: ClassVar[dict[str, type[Geometry]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the subclass by class name.

        Args:
            **kwargs: Forwarded to the parent implementation.
        """
        super().__init_subclass__(**kwargs)
        Geometry._registry[cls.__name__] = cls

    @property
    @abstractmethod
    def reference_length(self) -> float:
        """Length used to normalise force coefficients (chord, diameter, ...)."""

    @abstractmethod
    def outline(self, n: int = 512) -> np.ndarray:
        """Samples the closed outline in the body frame.

        Args:
            n: Approximate number of points.

        Returns:
            Counter-clockwise vertices, shape (m, 2), no repeated closing point.
        """

    def sdf(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evaluates the signed distance in the body frame.

        The default uses a dense polyline; subclasses may override analytically.

        Args:
            x: Query x positions, any shape.
            y: Query y positions, same shape as ``x``.

        Returns:
            Signed distance, negative inside the body.
        """
        return polyline_sdf(self.outline(1024), x, y)

    def area(self) -> float:
        """Computes the enclosed area.

        Returns:
            Polygon area of a dense outline.
        """
        return polygon_area(self.outline(_DENSE))

    def to_dict(self) -> dict[str, Any]:
        """Serialises the geometry for agents and the MCP interface.

        Returns:
            ``{"type": <class name>, <parameters>...}``.
        """
        return {"type": type(self).__name__, **asdict(self)}  # type: ignore[call-overload]

    @staticmethod
    def from_dict(data: dict[str, Any]) -> Geometry:
        """Builds a geometry from ``to_dict`` output.

        Args:
            data: Dictionary with a ``type`` key and the constructor parameters.

        Returns:
            The constructed geometry.

        Raises:
            ValueError: If ``type`` is missing or unknown, or parameters are
                invalid.
        """
        params = dict(data)
        name = params.pop("type", None)
        cls = Geometry._registry.get(name) if isinstance(name, str) else None
        if cls is None:
            raise ValueError(f"unknown geometry type {name!r}")
        try:
            return cls(**params)  # type: ignore[call-arg]
        except TypeError as exc:
            raise ValueError(f"invalid parameters for {name}: {exc}") from exc

    def markers(self, spacing: float = 1.0) -> MarkerSet:
        """Resamples the outline into equally spaced IBM markers.

        Args:
            spacing: Target arc-length spacing in lattice cells.

        Returns:
            Markers in the body frame with outward normals and uniform ``ds``.

        Raises:
            ValueError: If ``spacing`` is not positive or fewer than 3 markers
                would result.
        """
        if spacing <= 0:
            raise ValueError("spacing must be positive")
        dense = self.outline(_DENSE)
        closed = np.vstack([dense, dense[:1]])
        seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        perimeter = s[-1]
        n = int(round(perimeter / spacing))
        if n < 3:
            raise ValueError(f"body too small for spacing {spacing}: {n} markers")
        target = perimeter * np.arange(n) / n
        pts = np.stack([np.interp(target, s, closed[:, k]) for k in range(2)], axis=1)
        tangent = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        normals = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)  # CCW: outward
        return MarkerSet(
            points=pts,
            normals=normals,
            ds=np.full(n, perimeter / n),
            reference_length=float(self.reference_length),
            centroid=np.zeros(2),
        )

    def placed(
        self, position: tuple[float, float], angle: float = 0.0
    ) -> PlacedGeometry:
        """Places the body in the fluid domain.

        Args:
            position: World position of the body reference point.
            angle: Counter-clockwise rotation in radians about the reference
                point. For a body facing the +x flow (e.g. an airfoil) a positive
                angle pitches the nose down, so use ``-alpha`` for an angle of
                attack ``alpha``.

        Returns:
            The placed geometry.
        """
        return PlacedGeometry(self, (float(position[0]), float(position[1])), angle)


@dataclass(frozen=True)
class PlacedGeometry:
    """A geometry rigidly transformed into world coordinates.

    Attributes:
        geometry: The body-frame geometry.
        position: World position of the reference point.
        angle: Counter-clockwise rotation in radians.
    """

    geometry: Geometry
    position: tuple[float, float]
    angle: float = 0.0

    def _rot(self) -> np.ndarray:
        c, s = np.cos(self.angle), np.sin(self.angle)
        return np.array([[c, -s], [s, c]])

    def to_world(self, pts: np.ndarray) -> np.ndarray:
        """Transforms body-frame points to world coordinates.

        Args:
            pts: Points, shape (n, 2).

        Returns:
            Transformed points, shape (n, 2).
        """
        return pts @ self._rot().T + np.asarray(self.position)

    def outline(self, n: int = 512) -> np.ndarray:
        """Returns the outline in world coordinates.

        Args:
            n: Approximate number of points.

        Returns:
            Vertices, shape (m, 2).
        """
        return self.to_world(self.geometry.outline(n))

    def markers(self, spacing: float = 1.0) -> MarkerSet:
        """Returns IBM markers in world coordinates.

        Args:
            spacing: Target arc-length spacing in lattice cells.

        Returns:
            Marker set with world positions, rotated normals and centroid.
        """
        m = self.geometry.markers(spacing)
        return MarkerSet(
            points=self.to_world(m.points),
            normals=m.normals @ self._rot().T,
            ds=m.ds,
            reference_length=m.reference_length,
            centroid=np.asarray(self.position, dtype=float),
        )

    def sdf(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evaluates the signed distance in world coordinates.

        Args:
            x: Query x positions, any shape.
            y: Query y positions, same shape as ``x``.

        Returns:
            Signed distance, negative inside the body.
        """
        d = np.stack([np.ravel(x) - self.position[0], np.ravel(y) - self.position[1]])
        b = self._rot().T @ d  # inverse rotation
        return self.geometry.sdf(b[0], b[1]).reshape(np.shape(x))

    def sdf_grid(self, nx: int, ny: int) -> np.ndarray:
        """Evaluates the signed distance on the lattice nodes.

        Args:
            nx: Lattice nodes in x.
            ny: Lattice nodes in y.

        Returns:
            Signed distance, shape (nx, ny), indexed ``[x, y]``.
        """
        xs, ys = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        return self.sdf(xs.astype(float), ys.astype(float))

    def bbox(self) -> tuple[float, float, float, float]:
        """Computes the axis-aligned bounding box.

        Returns:
            ``(xmin, ymin, xmax, ymax)`` in world coordinates.
        """
        o = self.outline(_DENSE)
        return (*o.min(axis=0), *o.max(axis=0))
