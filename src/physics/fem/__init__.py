"""Linear-elastic finite-element solver (quadratic triangles) for the bodies."""

from src.physics.fem.loads import pressure_load, surface_loads
from src.physics.fem.materials import (
    STANDARD_MATERIALS,
    Material,
    get_material,
    list_materials,
)
from src.physics.fem.mesh import TriMesh6, mesh_geometry
from src.physics.fem.solver import FEMResult, FEMSolver
from src.physics.fem.structure import StructuralModel, to_body_frame
from src.physics.fem.supports import (
    ClampBox,
    ClampCircle,
    ClampHalfPlane,
    ClampWall,
    Support,
    fixed_dofs,
    support_from_dict,
)
from src.physics.fem.units import UnitScale

__all__ = [
    "STANDARD_MATERIALS",
    "ClampBox",
    "ClampCircle",
    "ClampHalfPlane",
    "ClampWall",
    "FEMResult",
    "FEMSolver",
    "Material",
    "StructuralModel",
    "Support",
    "TriMesh6",
    "UnitScale",
    "fixed_dofs",
    "get_material",
    "list_materials",
    "mesh_geometry",
    "pressure_load",
    "support_from_dict",
    "surface_loads",
    "to_body_frame",
]
