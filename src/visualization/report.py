"""Overview dashboard and report files for a coupling result."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from src.physics.coupling import CouplingResult
from src.visualization import fields, style
from src.visualization.flow import plot_flow
from src.visualization.history import plot_convergence, plot_snapshots
from src.visualization.structure import plot_structure, plot_structure_in_flow


def _pick_body(result: CouplingResult, body_id: int | None):
    if body_id is None:
        return next(iter(result.bodies.values()))
    return result.bodies[body_id]


def _headline(result: CouplingResult, body) -> str:
    sf = body.peak.get("min_safety_factor")
    sf_text = "n/a" if sf is None else f"{sf:.3g}"
    factor, unit = style.si_prefix(body.peak["max_von_mises_pa"], "Pa")
    return (
        f"{body.geometry['type']} - {body.spec['material']['name']}   "
        f"Cd {body.cd:.3f}   Cl {body.cl:.3f}   "
        f"peak σvM {body.peak['max_von_mises_pa'] / factor:.3g} {unit}   "
        f"min safety factor {sf_text}"
    )


def plot_overview(
    result: CouplingResult,
    body_id: int | None = None,
    quantity: str = "von_mises",
) -> Figure:
    """Builds the overview dashboard of a coupled run.

    Rows: flow with the structural field overlaid; the deformed structure and
    the force-coefficient history; peak stress and displacement per snapshot.

    Args:
        result: The coupled result.
        body_id: Body for the detail panels; the first body if ``None``.
        quantity: Structural quantity for the overlay and detail plot.

    Returns:
        The figure (not shown).
    """
    body = _pick_body(result, body_id)
    dx = fields.scale_of(result).dx
    with style.styled():
        fig = plt.figure(figsize=(12, 11.5), layout="constrained")
        grid = fig.add_gridspec(3, 2, height_ratios=(1.5, 0.9, 0.75))
        plot_structure_in_flow(fig.add_subplot(grid[0, :]), result, quantity)
        plot_structure(fig.add_subplot(grid[1, 0]), body, dx, quantity, loads=True)
        plot_convergence(fig.add_subplot(grid[1, 1]), result)
        plot_snapshots((fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1])), body)
        fig.suptitle(_headline(result, body), x=0.01, ha="left", fontsize=11)
    return fig


def save_report(
    result: CouplingResult | str | Path,
    out_dir: str | Path | None = None,
    formats: Sequence[str] = ("png",),
    dpi: int = 150,
    body_id: int | None = None,
) -> list[Path]:
    """Writes the overview and single-quantity figures.

    Args:
        result: A result or the directory of a saved result.
        out_dir: Output directory; the result directory if ``None`` (required
            when passing a result object).
        formats: File formats, e.g. ``("png", "svg")``.
        dpi: Raster resolution.
        body_id: Body for the structure figures; the first if ``None``.

    Returns:
        Paths of the written files.

    Raises:
        ValueError: If neither a result directory nor ``out_dir`` is given.
    """
    if isinstance(result, CouplingResult):
        if out_dir is None:
            raise ValueError("out_dir is required when passing a result object")
    else:
        out_dir = Path(result) if out_dir is None else out_dir
        result = CouplingResult.load(result)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    body = _pick_body(result, body_id)
    dx = fields.scale_of(result).dx

    figures: dict[str, Figure] = {"overview": plot_overview(result, body_id)}
    with style.styled():
        for q in ("speed", "vorticity", "pressure"):
            fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
            plot_flow(ax, result, q, streamlines=q == "speed")
            ax.set_title(f"{q} ({'mean' if q != 'pressure' else 'final'})")
            figures[f"flow_{q}"] = fig
        for q in ("von_mises", "equivalent_strain", "displacement"):
            fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
            plot_structure(ax, body, dx, q, loads=q == "von_mises")
            figures[f"structure_{q}"] = fig
            fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
            plot_structure(ax, body, dx, q, envelope=True, deformed=False)
            figures[f"structure_{q}_envelope"] = fig

    written = []
    for name, fig in figures.items():
        for fmt in formats:
            path = out / f"{name}.{fmt}"
            fig.savefig(path, dpi=dpi)
            written.append(path)
        plt.close(fig)
    return written
