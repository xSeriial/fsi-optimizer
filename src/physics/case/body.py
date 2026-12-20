"""Bodies of a case: geometry, placement and structural model, in SI units.

``GEOMETRY_LENGTHS`` and ``SUPPORT_LENGTHS`` name the length parameters of each
geometry and support type, so they can be converted between m (case) and
lattice cells (solver) with ``scale_lengths``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from src.geometry import Geometry
from src.physics.case._validate import build_dataclass, require_positive
from src.physics.fem import ClampWall, Material, Support, support_from_dict
from src.physics.fem.materials import AnalysisMode

# length parameters (in m in a case, in lattice cells in the solver)
GEOMETRY_LENGTHS: dict[str, tuple[str, ...]] = {
    "Cylinder": ("diameter",),
    "Ellipse": ("a", "b"),
    "Rectangle": ("width", "height"),
    "NACA4": ("chord",),
}
SUPPORT_LENGTHS: dict[str, tuple[str, ...]] = {
    "ClampCircle": ("center", "radius"),
    "ClampBox": ("xmin", "xmax", "ymin", "ymax"),
    "ClampWall": ("depth",),
}


def scale_lengths(data: dict[str, Any], keys: tuple[str, ...], factor: float) -> dict:
    """Multiplies the length entries of a serialised object.

    Args:
        data: ``to_dict``-style dictionary.
        keys: Keys holding a length or a point; missing or ``None`` entries are
            kept.
        factor: Scale factor.

    Returns:
        A scaled copy.
    """
    out = dict(data)
    for key in keys:
        value = out.get(key)
        if value is None:
            continue
        if isinstance(value, list | tuple):
            out[key] = [float(v) * factor for v in value]
        else:
            out[key] = float(value) * factor
    return out


@dataclass(frozen=True)
class BodyStructureSpec:
    """Structural model of a body in physical units.

    Attributes:
        material: Standard or custom material.
        supports: Supports in the body frame with lengths in m.
        mode: ``"plane_strain"`` or ``"plane_stress"``.
        thickness: Out-of-plane thickness in m.
        mesh_size: Target FEM element size in m; ``None`` means one lattice
            cell.
    """

    material: Material
    supports: tuple[Support, ...]
    mode: AnalysisMode = "plane_strain"
    thickness: float = 1.0
    mesh_size: float | None = None

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If there is no support, the mode is unknown, or the
                thickness or mesh size is not positive.
        """
        object.__setattr__(self, "supports", tuple(self.supports))
        if not self.supports:
            raise ValueError("a structure needs at least one support")
        for s in self.supports:
            if type(s).__name__ not in SUPPORT_LENGTHS:
                raise ValueError(f"support type {type(s).__name__} has no unit map")
        if self.mode not in ("plane_strain", "plane_stress"):
            raise ValueError(f"unknown analysis mode {self.mode!r}")
        require_positive("thickness", self.thickness)
        if self.mesh_size is not None:
            require_positive("mesh_size", self.mesh_size)

    def to_dict(self) -> dict[str, Any]:
        """Serialises the structure.

        Returns:
            JSON-compatible dictionary.
        """
        return {
            "material": self.material.to_dict(),
            "supports": [s.to_dict() for s in self.supports],
            "mode": self.mode,
            "thickness": self.thickness,
            "mesh_size": self.mesh_size,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> BodyStructureSpec:
        """Builds the structure from ``to_dict`` output.

        Args:
            data: The dictionary; the material may be ``{"name": <standard>}``.

        Returns:
            The structure.

        Raises:
            ValueError: If a key is missing or a value is invalid.
        """
        if not isinstance(data, dict):
            raise ValueError("structure must be an object")
        params = dict(data)
        try:
            material = Material.from_dict(params.pop("material"))
            supports = tuple(support_from_dict(s) for s in params.pop("supports"))
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid structure: missing {exc}") from exc
        return build_dataclass(
            BodyStructureSpec,
            {"material": material, "supports": supports, **params},
            "structure",
        )


@dataclass(frozen=True)
class BodySpec:
    """A body placed in the channel.

    Attributes:
        name: Unique body name.
        geometry: Shape with lengths in m (``Geometry.to_dict`` format).
        position: Reference point in m from the lower-left domain corner
            (the walls lie on ``y = 0`` and ``y = height``).
        angle_of_attack: Clockwise rotation in degrees (positive pitches the
            leading edge, on the ``-x`` side, up).
        structure: Structural model, or ``None`` for a rigid flow-only body.
    """

    name: str
    geometry: Geometry
    position: tuple[float, float]
    angle_of_attack: float = 0.0
    structure: BodyStructureSpec | None = None

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If the name is empty, the geometry type has no unit
                map or the placement is not finite.
        """
        if not self.name:
            raise ValueError("body name must not be empty")
        if type(self.geometry).__name__ not in GEOMETRY_LENGTHS:
            raise ValueError(f"geometry {type(self.geometry).__name__} has no unit map")
        position = tuple(float(p) for p in self.position)
        if len(position) != 2 or not all(map(math.isfinite, position)):
            raise ValueError("position must be two finite numbers")
        if not math.isfinite(self.angle_of_attack):
            raise ValueError("angle_of_attack must be finite")
        object.__setattr__(self, "position", position)

    @property
    def reference_length(self) -> float:
        """Returns the geometry's reference length in m."""
        return self.geometry.reference_length

    @property
    def wall_anchors(self) -> tuple[str, ...]:
        """Returns the walls the body's ``ClampWall`` supports fix it to."""
        if self.structure is None:
            return ()
        walls = (s.wall for s in self.structure.supports if isinstance(s, ClampWall))
        return tuple(dict.fromkeys(walls))

    def lattice_geometry(self, dx: float) -> Geometry:
        """Converts the geometry to lattice cells.

        Args:
            dx: Cell size in m.

        Returns:
            The geometry with every length divided by ``dx``.
        """
        name = type(self.geometry).__name__
        data = scale_lengths(self.geometry.to_dict(), GEOMETRY_LENGTHS[name], 1 / dx)
        return Geometry.from_dict(data)

    def lattice_supports(self, dx: float) -> tuple[Support, ...]:
        """Converts the supports to lattice cells.

        Args:
            dx: Cell size in m.

        Returns:
            Supports with every length divided by ``dx``.

        Raises:
            ValueError: If the body has no structure.
        """
        if self.structure is None:
            raise ValueError(f"body {self.name!r} has no structure")
        return tuple(
            support_from_dict(
                scale_lengths(s.to_dict(), SUPPORT_LENGTHS[type(s).__name__], 1 / dx)
            )
            for s in self.structure.supports
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialises the body.

        Returns:
            JSON-compatible dictionary.
        """
        return {
            "name": self.name,
            "geometry": self.geometry.to_dict(),
            "position": list(self.position),
            "angle_of_attack": self.angle_of_attack,
            "structure": None if self.structure is None else self.structure.to_dict(),
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> BodySpec:
        """Builds a body from ``to_dict`` output.

        Args:
            data: The dictionary.

        Returns:
            The body.

        Raises:
            ValueError: If a key is missing or a value is invalid.
        """
        if not isinstance(data, dict):
            raise ValueError("body must be an object")
        params = dict(data)
        if "geometry" not in params:
            raise ValueError("body needs a geometry")
        params["geometry"] = Geometry.from_dict(params["geometry"])
        if params.get("structure") is not None:
            params["structure"] = BodyStructureSpec.from_dict(params["structure"])
        return build_dataclass(BodySpec, params, "body")
