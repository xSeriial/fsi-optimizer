"""Live monitoring of a running coupled simulation.

``LiveMonitor`` is a callable for ``OneWayCoupler.run(on_progress=...)``. It
keeps one figure with the current flow field and the Cd/Cl history and
refreshes it as events arrive: in a window with an interactive matplotlib
backend, and/or by overwriting a PNG (``save_to``) for headless runs. When the
run is done it switches to the overview dashboard.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from src.physics.coupling import ProgressEvent
from src.visualization import fields, style
from src.visualization.flow import FlowQuantity, draw_field
from src.visualization.report import plot_overview

_HEADLESS = {"agg", "pdf", "ps", "svg", "cairo", "template", "pgf"}


class LiveMonitor:
    """Updates a figure from coupling progress events.

    Attributes:
        quantity: Flow quantity of the field panel (lattice units).
        every: Redraw every ``every``-th event (fields still update when they
            arrive).
        save_to: PNG path overwritten on every redraw, or ``None``.
        interactive: Whether to refresh an on-screen window.
        figure: The current figure (the overview after the run).
        events: Number of events received.
    """

    def __init__(
        self,
        quantity: FlowQuantity = "speed",
        every: int = 1,
        save_to: str | Path | None = None,
        interactive: bool | None = None,
    ) -> None:
        """Sets up the monitor; the figure is created on the first event.

        Args:
            quantity: ``"speed"`` or ``"vorticity"`` (pressure needs the
                density, which events do not carry). Events carry no solid
                mask, so vorticity also shows the immersed-boundary layer at
                the body edges.
            every: Redraw interval in events.
            save_to: Optional PNG path for headless monitoring.
            interactive: Force on-screen refresh on or off; by default on when
                the matplotlib backend is interactive.

        Raises:
            ValueError: If ``every`` is not positive or ``quantity`` is not
                ``"speed"`` or ``"vorticity"``.
        """
        if every <= 0:
            raise ValueError("every must be positive")
        if quantity not in ("speed", "vorticity"):
            raise ValueError("live quantity must be 'speed' or 'vorticity'")
        self.quantity: FlowQuantity = quantity
        self.every = every
        self.save_to = Path(save_to) if save_to is not None else None
        backend = mpl.get_backend().lower()
        self.interactive = (
            backend not in _HEADLESS if interactive is None else interactive
        )
        self.figure = None
        self.events = 0
        self._steps: list[int] = []
        self._coeffs: dict[int, list[tuple[float, float]]] = {}
        self._phase_steps: dict[str, int] = {}

    def __call__(self, event: ProgressEvent) -> None:
        """Handles one progress event.

        Args:
            event: The event from ``OneWayCoupler.run``.
        """
        self.events += 1
        self._phase_steps.setdefault(event.phase, event.step)
        if event.phase in ("spin_up", "averaging"):
            self._steps.append(event.step)
            for body_id, cd_cl in event.coefficients.items():
                self._coeffs.setdefault(body_id, []).append(tuple(cd_cl))
        if event.phase == "done" and event.result is not None:
            self._finish(event)
            return
        if self.figure is None:
            with style.styled():
                self.figure, axes = plt.subplots(
                    2, 1, figsize=(10, 7), height_ratios=(1.3, 1), layout="constrained"
                )
            self._field_ax, self._coeff_ax = axes
            self._colorbar = None
        if event.u is not None:
            self._draw_field(event.u)
        if event.u is not None or self.events % self.every == 0:
            self._draw_history(event)
            self._refresh()

    def _draw_field(self, u: np.ndarray) -> None:
        with style.styled():
            ax = self._field_ax
            ax.clear()
            values = (
                fields.speed(u) if self.quantity == "speed" else fields.vorticity(u)
            )
            mesh = draw_field(ax, np.asarray(values), 1.0, self.quantity,
                              colorbar=False)  # fmt: skip
            label = "|u| [lattice]" if self.quantity == "speed" else "ω [1/step]"
            if self._colorbar is None:
                self._colorbar = self.figure.colorbar(mesh, ax=ax, label=label,
                                                      shrink=0.85)  # fmt: skip
            else:
                self._colorbar.update_normal(mesh)
            ax.set_xlabel("x [cells]")
            ax.set_ylabel("y [cells]")

    def _draw_history(self, event: ProgressEvent) -> None:
        with style.styled():
            ax = self._coeff_ax
            ax.clear()
            steps = np.asarray(self._steps)
            multi = len(self._coeffs) > 1
            for body_id, rows in self._coeffs.items():
                data = np.asarray(rows)
                for k, (name, color) in enumerate(
                    (("Cd", style.SERIES[0]), ("Cl", style.SERIES[1]))
                ):
                    label = f"{name} (body {body_id})" if multi else name
                    ax.plot(steps[: len(data)], data[:, k], color=color, label=label)
                    ax.annotate(label, (steps[len(data) - 1], data[-1, k]),
                                xytext=(4, 0), textcoords="offset points",
                                va="center", fontsize=8)  # fmt: skip
            if "averaging" in self._phase_steps:
                ax.axvline(self._phase_steps["averaging"], color=style.AXIS,
                           linewidth=1.0)  # fmt: skip
            ax.set_xlabel("LBM step")
            ax.set_ylabel("coefficient [-]")
            style.value_axis(ax)
            state = "steady" if event.converged else "not yet steady"
            self._field_ax.set_title(
                f"{event.phase.replace('_', '-')} - step {event.step} - {state}"
            )

    def _refresh(self) -> None:
        if self.save_to is not None:
            self.save_to.parent.mkdir(parents=True, exist_ok=True)
            self.figure.savefig(self.save_to, dpi=110)
        if self.interactive:
            self.figure.canvas.draw_idle()
            plt.pause(0.001)

    def close(self) -> None:
        """Closes the monitor's figure (e.g. after a failed run)."""
        if self.figure is not None:
            plt.close(self.figure)
            self.figure = None

    def _finish(self, event: ProgressEvent) -> None:
        if self.figure is not None:
            plt.close(self.figure)
        self.figure = plot_overview(event.result)
        self._refresh()
