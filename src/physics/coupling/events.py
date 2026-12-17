"""Progress events emitted by ``OneWayCoupler.run`` for live monitoring.

A callback passed as ``on_progress`` receives one ``ProgressEvent`` after every
spin-up chunk and every averaging sample, one before the structural solves and
one at the end. Events are cheap: the velocity field is attached only to every
``field_every``-th event, and the full result only to the final one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from src.physics.coupling.result import CouplingResult

Phase = Literal["spin_up", "averaging", "structure", "done"]


@dataclass
class ProgressEvent:
    """Snapshot of a running coupled simulation.

    Attributes:
        phase: ``"spin_up"``, ``"averaging"``, ``"structure"`` or ``"done"``.
        step: LBM step count.
        coefficients: ``{body_id: (cd, cl)}`` at this step.
        converged: Whether the spin-up steady-state test has passed.
        index: Running event number, starting at 0.
        u: Velocity field (2, nx, ny) in lattice units, or ``None`` if not
            attached to this event.
        result: The final result; only on the ``"done"`` event.
    """

    phase: Phase
    step: int
    coefficients: dict[int, tuple[float, float]]
    converged: bool
    index: int
    u: np.ndarray | None = field(default=None, repr=False)
    result: CouplingResult | None = field(default=None, repr=False)


ProgressCallback = Callable[[ProgressEvent], None]
