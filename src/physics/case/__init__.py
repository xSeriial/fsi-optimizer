"""JSON case definition: physical spec, lattice derivation and runner."""

from src.physics.case.body import BodySpec, BodyStructureSpec
from src.physics.case.runner import CaseBuild, build_case, run_case, save_case_files
from src.physics.case.setup import (
    BodyPlacement,
    LatticeSetup,
    coupling_config,
    derive,
    max_reynolds,
    structure_specs,
)
from src.physics.case.spec import (
    CASE_SCHEMA_VERSION,
    FLUID_PRESETS,
    BoundarySpec,
    CaseSpec,
    DomainSpec,
    FluidSpec,
    InflowSpec,
    NumericsSpec,
    RunSpec,
)

__all__ = [
    "CASE_SCHEMA_VERSION",
    "FLUID_PRESETS",
    "BodyPlacement",
    "BodySpec",
    "BodyStructureSpec",
    "BoundarySpec",
    "CaseBuild",
    "CaseSpec",
    "DomainSpec",
    "FluidSpec",
    "InflowSpec",
    "LatticeSetup",
    "NumericsSpec",
    "RunSpec",
    "build_case",
    "coupling_config",
    "derive",
    "max_reynolds",
    "run_case",
    "save_case_files",
    "structure_specs",
]
