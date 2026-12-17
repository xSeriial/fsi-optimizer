"""Re-solving and animating the stored load snapshots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from src.physics.coupling import CouplingResult, StructureSpec
from src.physics.fem import FEMResult, FEMSolver
from src.visualization import fields, style
from src.visualization.geometry import deformation_scale
from src.visualization.structure import body_mesh, plot_structure, quantity_values


def rebuild_solver(body, dx: float) -> FEMSolver:
    """Rebuilds the FEM solver of a stored body result.

    Args:
        body: A ``BodyCouplingResult``.
        dx: Cell size in m.

    Returns:
        A solver for the stored mesh, material, supports and mode.
    """
    spec = StructureSpec.from_dict(body.spec)
    return FEMSolver(
        body_mesh(body, dx), spec.material, list(spec.supports), spec.mode,
        spec.thickness,
    )  # fmt: skip


def solve_snapshots(body, dx: float) -> list[FEMResult]:
    """Solves the structure for every stored load snapshot.

    Args:
        body: A ``BodyCouplingResult``.
        dx: Cell size in m.

    Returns:
        One static result per snapshot (one LU factorisation, cached).
    """
    solver = rebuild_solver(body, dx)
    out = []
    for loads in body.snapshot_loads:
        solver.clear_loads()
        solver.apply_surface_forces(body.marker_points, loads)
        out.append(solver.solve())
    return out


def animate_snapshots(
    result: CouplingResult,
    path: str | Path,
    body_id: int | None = None,
    quantity: str = "von_mises",
    fps: int = 4,
) -> Path:
    """Writes a GIF of a structural quantity over the snapshots.

    The colour scale is fixed over all frames so frames are comparable.

    Args:
        result: The coupled result.
        path: Output ``.gif`` path.
        body_id: Body to animate; the first if ``None``.
        quantity: Structural quantity.
        fps: Frames per second.

    Returns:
        The written path.

    Raises:
        ValueError: If the body has no snapshots.
    """
    body = (
        result.bodies[body_id]
        if body_id is not None
        else next(iter(result.bodies.values()))
    )
    if len(body.snapshot_loads) == 0:
        raise ValueError("the result has no snapshots to animate")
    dx = fields.scale_of(result).dx
    frames = solve_snapshots(body, dx)
    vmax = max(
        float(np.max(np.abs(quantity_values(r, body.spec, quantity)))) for r in frames
    )
    # one magnification for all frames: the one that fits the largest motion
    scales = [deformation_scale(body.nodes, r.displacement) for r in frames]
    mag = min((s for s in scales if s > 0), default=0.0)
    with style.styled():
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")

        def draw(k: int) -> None:
            ax.clear()
            plot_structure(ax, body, dx, quantity, source=frames[k], vmax=vmax,
                           magnification=mag,
                           colorbar=k == 0 and not fig.axes[1:])  # fmt: skip
            ax.set_title(f"{ax.get_title()} - step {body.snapshot_steps[k]}")

        draw(0)
        anim = FuncAnimation(fig, draw, frames=len(frames), interval=1000 / fps)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        anim.save(out, writer=PillowWriter(fps=fps))
        plt.close(fig)
    return out
