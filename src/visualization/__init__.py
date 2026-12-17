"""Plots, reports and live monitoring of coupled simulations (matplotlib)."""

from src.visualization.fields import lattice_axes, pressure, speed, vorticity
from src.visualization.flow import plot_flow
from src.visualization.history import plot_convergence, plot_snapshots
from src.visualization.live import LiveMonitor
from src.visualization.report import plot_overview, save_report
from src.visualization.snapshots import animate_snapshots, rebuild_solver
from src.visualization.structure import (
    QUANTITIES,
    plot_structure,
    plot_structure_in_flow,
)

__all__ = [
    "QUANTITIES",
    "LiveMonitor",
    "animate_snapshots",
    "lattice_axes",
    "plot_convergence",
    "plot_flow",
    "plot_overview",
    "plot_snapshots",
    "plot_structure",
    "plot_structure_in_flow",
    "pressure",
    "rebuild_solver",
    "save_report",
    "speed",
    "vorticity",
]
