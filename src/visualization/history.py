"""Convergence history and snapshot time series."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes

from src.visualization import style


def _end_label(ax: Axes, x: float, y: float, text: str, color: str) -> None:
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8, color=style.INK)  # fmt: skip
    ax.plot([x], [y], marker="o", markersize=4, color=color)


def plot_convergence(ax: Axes, result) -> None:
    """Plots Cd and Cl against the step during spin-up.

    Both are dimensionless coefficients, so they share one axis. The spin-up /
    averaging boundary is marked and the averaging window shaded.

    Args:
        ax: Target axis.
        result: A ``CouplingResult``.
    """
    mon = result.monitor or {}
    steps = np.asarray(mon.get("steps", []))
    multi = len(result.bodies) > 1
    for body_id in result.bodies:
        key = str(body_id)
        suffix = f" (body {body_id})" if multi else ""
        for name, color in (("cd", style.SERIES[0]), ("cl", style.SERIES[1])):
            values = np.asarray(mon.get(name, {}).get(key, []))
            if len(values) == 0:
                continue
            label = f"{'Cd' if name == 'cd' else 'Cl'}{suffix}"
            ax.plot(steps[: len(values)], values, color=color, label=label)
            _end_label(ax, steps[len(values) - 1], values[-1], label, color)
    start = result.steps - int(result.config["average_steps"])
    ax.axvspan(start, result.steps, color=style.GRID, zorder=0)
    ax.annotate("averaging", (start, 1.0), xycoords=("data", "axes fraction"),
                xytext=(4, -10), textcoords="offset points", fontsize=8,
                color=style.INK_SECONDARY)  # fmt: skip
    ax.set_xlabel("LBM step")
    ax.set_ylabel("coefficient [-]")
    ax.set_title("Force coefficients (spin-up)" + ("" if result.converged
                 else " - not converged"))  # fmt: skip
    if len(ax.get_lines()) > 2:
        ax.legend(loc="lower right")
    style.value_axis(ax)


def plot_snapshots(axes: tuple[Axes, Axes], body) -> None:
    """Plots peak von Mises stress and peak displacement per snapshot.

    Two measures with different units get two axes, never a dual axis. The
    mean-load value is drawn as a dashed reference line.

    Args:
        axes: ``(stress_axis, displacement_axis)``.
        body: A ``BodyCouplingResult``.
    """
    rows = body.snapshots
    steps = np.array([r["step"] for r in rows])
    for ax, key, mean_key, label, unit in (
        (axes[0], "max_von_mises_pa", "max_von_mises_pa", "peak von Mises", "Pa"),
        (axes[1], "max_displacement_m", "max_displacement_m", "peak displacement", "m"),
    ):
        values = np.array([r[key] for r in rows], dtype=float)
        mean = float(body.mean_summary[mean_key])
        top = max(float(values.max(initial=0.0)), mean)
        factor, shown_unit = style.si_prefix(top, unit)
        if len(values):
            ax.plot(steps, values / factor, color=style.SERIES[1], marker="o",
                    markersize=style.MARKER_SIZE, label="snapshot")  # fmt: skip
        ax.axhline(mean / factor, color=style.INK_SECONDARY, linestyle="--",
                   linewidth=1.0)  # fmt: skip
        ax.annotate("mean load", (1.0, mean / factor),
                    xycoords=("axes fraction", "data"), xytext=(-4, 4),
                    textcoords="offset points", ha="right", fontsize=8,
                    color=style.INK_SECONDARY)  # fmt: skip
        ax.set_xlabel("LBM step")
        ax.set_ylabel(f"{label} [{shown_unit}]")
        ax.set_title(f"{label} per snapshot")
        style.value_axis(ax)
