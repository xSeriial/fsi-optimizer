"""One-way fluid-structure coupling of the LBM-IBM and FEM solvers."""

from src.physics.coupling.config import CouplingConfig, StructureSpec
from src.physics.coupling.coupler import OneWayCoupler
from src.physics.coupling.events import ProgressCallback, ProgressEvent
from src.physics.coupling.monitor import SteadyStateMonitor
from src.physics.coupling.result import (
    SCHEMA_VERSION,
    BodyCouplingResult,
    CouplingResult,
)
from src.physics.coupling.transfer import ForceAccumulator, body_loads

__all__ = [
    "SCHEMA_VERSION",
    "BodyCouplingResult",
    "CouplingConfig",
    "CouplingResult",
    "ForceAccumulator",
    "OneWayCoupler",
    "ProgressCallback",
    "ProgressEvent",
    "SteadyStateMonitor",
    "StructureSpec",
    "body_loads",
]
