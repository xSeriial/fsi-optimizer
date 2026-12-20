"""Shared parts of the benchmark runners: result location, source hash, images."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import ModuleType

import numpy as np

from src.geometry import base, naca, primitives
from src.physics.lbm import boundaries, ibm, kernels, lattice, solver

RESULT_DIR = Path(__file__).resolve().parents[3] / "data" / "benchmarks"

# Every module the stored results depend on: lattice, boundaries, IBM, kernels,
# time stepping and the geometry that places the markers.
SOLVER_MODULES: tuple[ModuleType, ...] = (
    lattice,
    boundaries,
    ibm,
    kernels,
    solver,
    base,
    primitives,
    naca,
)


def source_hash(*extra: ModuleType) -> str:
    """Hashes the solver sources and ``extra`` modules to detect stale results.

    Args:
        *extra: Further modules the result depends on, e.g. the runner itself.

    Returns:
        Hex SHA-256 digest of the source files.
    """
    digest = hashlib.sha256()
    for module in (*SOLVER_MODULES, *extra):
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()


def save_flow_image(
    sim: solver.LBMSolver, length: float, unit: str, title: str, path: Path
) -> None:
    """Saves a speed image with streamlines and the solid bodies.

    Args:
        sim: The converged simulation.
        length: Reference length that scales the axes, in lattice units.
        unit: Symbol of the reference length on the axis labels, e.g. ``"D"``.
        title: Figure title.
        path: Output PNG path.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, u = sim.macroscopic()
    speed = np.hypot(u[0], u[1]) / sim.u_inf
    x = np.arange(sim.nx) / length
    y = np.arange(sim.ny) / length
    fig, ax = plt.subplots(figsize=(10, 3 + 3 * sim.ny / sim.nx), dpi=150)
    im = ax.pcolormesh(x, y, speed.T, cmap="Blues", shading="auto", vmin=0)
    ax.streamplot(
        x, y, u[0].T, u[1].T, color="#1b2733", linewidth=0.5, density=1.8, arrowsize=0.6
    )
    ax.contourf(
        x, y, sim.solid_mask().T.astype(float), levels=[0.5, 1], colors="#8a8f94"
    )
    ax.set_aspect("equal")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_xlabel(f"x / {unit}")
    ax.set_ylabel(f"y / {unit}")
    ax.set_title(title, loc="left", fontsize=10)
    fig.colorbar(im, ax=ax, label="|u| / u_inf", shrink=0.9, pad=0.02)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
