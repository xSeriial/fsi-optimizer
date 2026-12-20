"""Steady-state detection from force-coefficient histories.

Uses the criterion of ``benchmarks.airfoil.run_case`` for every monitored body:
between the last two windows the mean Cd changed by less than ``rtol * Cd`` and
the mean Cl by less than ``rtol * Cd``, and inside the last window the standard
deviations are below ``1e-3 Cd`` (Cd) and ``2e-3 Cd`` (Cl).
"""

from __future__ import annotations

import numpy as np


class SteadyStateMonitor:
    """Tracks Cd/Cl of several bodies and reports when all are steady.

    Attributes:
        window: Steps per averaging window.
        chunk: Steps between samples.
        rtol: Convergence tolerance.
        steps: Step number of every sample.
        history: Per-body list of ``(cd, cl)`` samples.
    """

    def __init__(self, window: int = 1000, chunk: int = 100, rtol: float = 2e-3):
        """Sets up an empty history.

        Args:
            window: Steps per averaging window.
            chunk: Steps between samples.
            rtol: Convergence tolerance.

        Raises:
            ValueError: If ``chunk`` is not positive, ``window < chunk`` or
                ``rtol`` is not positive.
        """
        if chunk <= 0 or window < chunk or rtol <= 0:
            raise ValueError("need chunk > 0, window >= chunk and rtol > 0")
        self.window, self.chunk, self.rtol = window, chunk, rtol
        self.n_win = window // chunk
        self.steps: list[int] = []
        self.history: dict[int, list[tuple[float, float]]] = {}

    def update(self, step: int, coefficients: dict[int, tuple[float, float]]) -> bool:
        """Adds a sample and tests for a steady state.

        Args:
            step: Current step number.
            coefficients: ``{body_id: (cd, cl)}``.

        Returns:
            True if every body is steady.

        Raises:
            FloatingPointError: If a coefficient is not finite.
        """
        self.steps.append(step)
        for body_id, (cd, cl) in coefficients.items():
            if not (np.isfinite(cd) and np.isfinite(cl)):
                raise FloatingPointError(
                    f"non-finite force on body {body_id} at step {step}"
                )
            self.history.setdefault(body_id, []).append((float(cd), float(cl)))
        return all(self._steady(h) for h in self.history.values())

    def _steady(self, history: list[tuple[float, float]]) -> bool:
        n = self.n_win
        if len(history) < 2 * n:
            return False
        h = np.array(history[-2 * n :])
        last, prev = h[n:].mean(axis=0), h[:n].mean(axis=0)
        std = h[n:].std(axis=0)
        cd = abs(last[0])
        return bool(
            abs(last[0] - prev[0]) < self.rtol * cd
            and abs(last[1] - prev[1]) < self.rtol * cd
            and std[0] < 1e-3 * cd
            and std[1] < 2e-3 * cd
        )

    def to_dict(self) -> dict:
        """Serialises the history.

        Returns:
            ``{"steps": [...], "cd": {id: [...]}, "cl": {id: [...]}}`` with
            string body ids (JSON keys).
        """
        return {
            "steps": list(self.steps),
            "cd": {str(i): [c for c, _ in h] for i, h in self.history.items()},
            "cl": {str(i): [c for _, c in h] for i, h in self.history.items()},
        }
