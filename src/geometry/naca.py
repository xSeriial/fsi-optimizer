"""NACA 4-digit airfoil."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.geometry.base import Geometry


@dataclass(frozen=True)
class NACA4(Geometry):
    """A NACA 4-digit airfoil with a closed trailing edge.

    The reference point is the quarter-chord point, so the leading edge sits at
    ``x = -chord / 4`` and the trailing edge at ``x = 3 * chord / 4``. A placement
    angle of ``-alpha`` gives an angle of attack ``alpha`` (positive angles
    pitch the nose down).

    Attributes:
        m: Maximum camber as a fraction of the chord (first digit / 100).
        p: Chordwise position of maximum camber as a fraction (second digit / 10).
        t: Maximum thickness as a fraction of the chord (last two digits / 100).
        chord: Chord length in lattice cells.
    """

    m: float
    p: float
    t: float
    chord: float

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If the chord or thickness is not positive, camber is
                outside [0, 0.1], or a cambered foil has ``p`` outside (0, 1).
        """
        if self.chord <= 0 or not 0 < self.t <= 0.4:
            raise ValueError("chord must be positive and t in (0, 0.4]")
        if not 0 <= self.m <= 0.1:
            raise ValueError("m must be in [0, 0.1]")
        if self.m > 0 and not 0 < self.p < 1:
            raise ValueError("p must be in (0, 1) for a cambered airfoil")

    @classmethod
    def from_code(cls, code: str, chord: float) -> NACA4:
        """Builds an airfoil from its 4-digit designation.

        Args:
            code: Four digits, e.g. ``"2412"``.
            chord: Chord length in lattice cells.

        Returns:
            The airfoil.

        Raises:
            ValueError: If ``code`` is not four digits.
        """
        if len(code) != 4 or not code.isdigit():
            raise ValueError("NACA code must be four digits")
        return cls(int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100, chord)

    @property
    def reference_length(self) -> float:
        """Returns the chord."""
        return self.chord

    def outline(self, n: int = 512) -> np.ndarray:
        """Samples the airfoil counter-clockwise with cosine spacing.

        Starts at the leading edge, runs along the lower surface to the trailing
        edge and back along the upper surface.

        Args:
            n: Approximate total number of points.

        Returns:
            Vertices, shape (m, 2), no repeated points.
        """
        k = max(n // 2, 8)
        x = (1 - np.cos(np.pi * np.arange(k + 1) / k)) / 2  # 0 .. 1
        yt = (
            5
            * self.t
            * (
                0.2969 * np.sqrt(x)
                - 0.1260 * x
                - 0.3516 * x**2
                + 0.2843 * x**3
                - 0.1036 * x**4  # closed trailing edge
            )
        )
        if self.m > 0:
            p, m = self.p, self.m
            fore = x < p
            yc = np.where(
                fore,
                m / p**2 * (2 * p * x - x**2),
                m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2),
            )
            dyc = np.where(fore, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
        else:
            yc, dyc = np.zeros_like(x), np.zeros_like(x)
        th = np.arctan(dyc)
        xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
        xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
        lower = np.stack([xl, yl], axis=1)  # LE -> TE
        upper = np.stack([xu, yu], axis=1)[::-1][1:-1]  # TE -> LE, no duplicates
        return (np.vstack([lower, upper]) - [0.25, 0.0]) * self.chord
