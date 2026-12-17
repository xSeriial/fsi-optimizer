"""Interface between the fluid coupler and a structural model.

The fluid-structure coupler programs against ``StructuralModel`` only, so the
static ``FEMSolver`` used for one-way coupling can later be replaced by a
transient solver for two-way coupling of deformable bodies without changing the
coupler. All positions and forces are in SI units in the body frame; the
coupler converts lattice quantities with ``UnitScale`` and the body placement
with ``to_body_frame``.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

from src.geometry.base import PlacedGeometry


@runtime_checkable
class StructuralModel(Protocol):
    """A structure that takes surface forces and returns surface motion."""

    def apply_surface_forces(self, points: np.ndarray, forces: np.ndarray) -> None:
        """Adds point forces on the outline to the pending load.

        Args:
            points: Application points in m (body frame), shape (p, 2).
            forces: Forces in N (body frame), shape (p, 2).
        """
        ...

    def clear_loads(self) -> None:
        """Discards the pending load."""
        ...

    def solve(self) -> Any:
        """Solves for the pending load.

        Returns:
            A result object with at least ``displacement_at`` and ``to_dict``.
        """
        ...

    def surface_displacement(self, points: np.ndarray) -> np.ndarray:
        """Interpolates the latest displacement at outline points.

        Args:
            points: Positions in m (body frame), shape (p, 2).

        Returns:
            Displacements in m, shape (p, 2).
        """
        ...


def to_body_frame(
    placed: PlacedGeometry,
    points: np.ndarray,
    vectors: np.ndarray | None = None,
    dx: float = 1.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Transforms world points (and vectors) into a body's own frame.

    The inverse of ``PlacedGeometry.to_world``: used to bring IBM marker
    positions and forces into the frame the mesh and supports are defined in.
    The hydrodynamic force on the body at a marker is
    ``-marker_force * marker_volume`` (see ``ImmersedBody.force_on_body``).

    Args:
        placed: The placed body.
        points: World positions, shape (p, 2), in lattice cells.
        vectors: Optional world vectors (e.g. forces), shape (p, 2); only
            rotated, never scaled.
        dx: Size of a lattice cell in m; the body-frame points are multiplied
            by it (keep 1 for lattice cells, ``mesh.dx`` for the FEM).

    Returns:
        A tuple ``(points, vectors)`` in the body frame; ``vectors`` is
        ``None`` if not given.
    """
    c, s = np.cos(placed.angle), np.sin(placed.angle)
    rot = np.array([[c, -s], [s, c]])
    body = (np.asarray(points, dtype=float) - np.asarray(placed.position)) @ rot
    vec = None if vectors is None else np.asarray(vectors, dtype=float) @ rot
    return body * dx, vec
