"""Load transfer from the immersed-boundary markers to the structure.

The hydrodynamic force on a body at marker ``k`` is
``-marker_force[k] * marker_volume[k]`` (lattice units; see
``ImmersedBody.force_on_body``). ``body_loads`` converts these point forces to
SI (N per unit span) and to the body frame in which the FEM mesh and supports
are defined.
"""

from __future__ import annotations

import numpy as np

from src.physics.fem import UnitScale, to_body_frame
from src.physics.lbm.ibm import ImmersedBody


def body_loads(body: ImmersedBody, scale: UnitScale) -> tuple[np.ndarray, np.ndarray]:
    """Converts the current marker forces of a body to structural loads.

    Args:
        body: The immersed body after a solver step.
        scale: Lattice-to-SI scale.

    Returns:
        A tuple ``(points, forces)`` in the body frame: marker positions in m
        and hydrodynamic forces in N/m, each of shape (n_markers, 2).
    """
    f_lattice = -body.marker_force * body.marker_volume[:, None]
    points, forces = to_body_frame(body.placed, body.markers, f_lattice, dx=scale.dx)
    return points, np.asarray(scale.force_per_depth(forces))


class ForceAccumulator:
    """Running mean of marker loads for rigid bodies (fixed markers).

    Attributes:
        count: Number of samples added.
    """

    def __init__(self) -> None:
        """Starts an empty accumulator."""
        self._sum: np.ndarray | None = None
        self.count = 0

    def add(self, forces: np.ndarray) -> None:
        """Adds one sample.

        Args:
            forces: Marker loads, shape (n, 2); the same markers every time.

        Raises:
            ValueError: If the shape differs from earlier samples.
        """
        forces = np.asarray(forces, dtype=float)
        if self._sum is None:
            self._sum = np.zeros_like(forces)
        elif forces.shape != self._sum.shape:
            raise ValueError("marker count changed between samples")
        self._sum += forces
        self.count += 1

    def mean(self) -> np.ndarray:
        """Returns the mean of the samples.

        Returns:
            Mean loads, shape (n, 2).

        Raises:
            ValueError: If no sample was added.
        """
        if self._sum is None:
            raise ValueError("no samples accumulated")
        return self._sum / self.count
