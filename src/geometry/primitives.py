"""Primitive bodies: cylinder, ellipse and rectangle."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.geometry.base import Geometry, MarkerSet


@dataclass(frozen=True)
class Cylinder(Geometry):
    """A circle centred on the reference point.

    Attributes:
        diameter: Diameter in lattice cells.
    """

    diameter: float

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If ``diameter`` is not positive.
        """
        if self.diameter <= 0:
            raise ValueError("diameter must be positive")

    @property
    def reference_length(self) -> float:
        """Returns the diameter."""
        return self.diameter

    def outline(self, n: int = 512) -> np.ndarray:
        """Samples the circle counter-clockwise.

        Args:
            n: Number of points.

        Returns:
            Vertices, shape (n, 2).
        """
        t = 2 * np.pi * np.arange(n) / n
        r = self.diameter / 2
        return np.stack([r * np.cos(t), r * np.sin(t)], axis=1)

    def markers(self, spacing: float = 1.0) -> MarkerSet:
        """Places IBM markers exactly on the circle, evenly spaced in angle.

        Unlike the generic resampling of a polygonal outline, every marker lies
        on the true circle and has the exact arc length ``pi D / n``.

        Args:
            spacing: Target arc-length spacing in lattice cells.

        Returns:
            Markers in the body frame with radial normals and uniform ``ds``.

        Raises:
            ValueError: If ``spacing`` is not positive or fewer than 3 markers
                would result.
        """
        if spacing <= 0:
            raise ValueError("spacing must be positive")
        n = int(round(np.pi * self.diameter / spacing))
        if n < 3:
            raise ValueError(f"body too small for spacing {spacing}: {n} markers")
        theta = 2 * np.pi * np.arange(n) / n
        ring = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        return MarkerSet(
            points=0.5 * self.diameter * ring,
            normals=ring,
            ds=np.full(n, np.pi * self.diameter / n),
            reference_length=self.diameter,
            centroid=np.zeros(2),
        )

    def sdf(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evaluates the exact signed distance.

        Args:
            x: Query x positions.
            y: Query y positions.

        Returns:
            Signed distance, negative inside.
        """
        return np.hypot(x, y) - self.diameter / 2


@dataclass(frozen=True)
class Ellipse(Geometry):
    """An axis-aligned ellipse centred on the reference point.

    Attributes:
        a: Semi-axis along x (streamwise) in lattice cells.
        b: Semi-axis along y in lattice cells.
    """

    a: float
    b: float

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If ``a`` or ``b`` is not positive.
        """
        if self.a <= 0 or self.b <= 0:
            raise ValueError("a and b must be positive")

    @property
    def reference_length(self) -> float:
        """Returns the frontal height ``2 b``."""
        return 2 * self.b

    def outline(self, n: int = 512) -> np.ndarray:
        """Samples the ellipse counter-clockwise (uniform in the angle).

        Args:
            n: Number of points.

        Returns:
            Vertices, shape (n, 2).
        """
        t = 2 * np.pi * np.arange(n) / n
        return np.stack([self.a * np.cos(t), self.b * np.sin(t)], axis=1)


@dataclass(frozen=True)
class Rectangle(Geometry):
    """An axis-aligned rectangle centred on the reference point.

    Attributes:
        width: Extent along x (streamwise) in lattice cells.
        height: Extent along y in lattice cells.
    """

    width: float
    height: float

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If ``width`` or ``height`` is not positive.
        """
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")

    @property
    def reference_length(self) -> float:
        """Returns the frontal height."""
        return self.height

    def outline(self, n: int = 512) -> np.ndarray:
        """Samples the rectangle counter-clockwise, corners included.

        Args:
            n: Approximate number of points (split evenly over the edges).

        Returns:
            Vertices, shape (m, 2), starting at the lower-right corner.
        """
        w, h = self.width / 2, self.height / 2
        k = max(1, n // 4)
        u = np.arange(k) / k
        corners = [(w, -h), (w, h), (-w, h), (-w, -h)]
        pts = [
            np.stack([c0 + (c1 - c0) * u for c0, c1 in zip(a, b, strict=True)], axis=1)
            for a, b in zip(corners, corners[1:] + corners[:1], strict=True)
        ]
        return np.vstack(pts)

    def sdf(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evaluates the exact signed distance.

        Args:
            x: Query x positions.
            y: Query y positions.

        Returns:
            Signed distance, negative inside.
        """
        qx = np.abs(x) - self.width / 2
        qy = np.abs(y) - self.height / 2
        outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
        return outside + np.minimum(np.maximum(qx, qy), 0.0)
