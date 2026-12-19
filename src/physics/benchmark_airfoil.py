"""NACA0012 validation benchmark for the multi-body LBM-IBM solver.

A symmetric NACA0012 at Re = 100 (based on the chord) in a 320x128 channel,
run to a steady state at several angles of attack. The stored results
(``data/benchmarks/naca0012_re100_a<alpha>.json`` and ``.png``) are *read* by
``tests/benchmarks/test_naca0012.py``. Regenerate them (about 5 s per angle)::

    poetry run python -m src.physics.benchmark_airfoil

These are consistency checks (symmetry, lift and drag trends), not a
comparison with published numbers.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from src.geometry import NACA4, base, naca, primitives
from src.physics.lbm import ibm, kernels, solver
from src.physics.lbm.solver import LBMIBMSolver

RESULT_DIR = Path(__file__).resolve().parents[2] / "data" / "benchmarks"
ALPHAS = (-4.0, 0.0, 4.0, 8.0)
_NY = 128
CASE = {
    "nx": 320,
    "ny": _NY,
    "chord": 32.0,
    "re": 100.0,
    "u_inf": 0.05,
    "x_quarter_chord": 96.0,
    # The walls sit on the node rows 0 and ny-1, so the channel centreline is at
    # (ny - 1) / 2; a body at ny / 2 breaks the mirror symmetry by half a cell.
    "y_center": (_NY - 1) / 2,
}


def source_hash() -> str:
    """Hashes everything the results depend on, to detect stale results.

    Covers the solver (``lbm/solver.py``, ``lbm/ibm.py``, ``lbm/kernels.py``), the
    geometry (``base.py``, ``primitives.py``, ``naca.py``) and this runner.

    Returns:
        Hex SHA-256 digest of the source files.
    """
    digest = hashlib.sha256()
    for module in (solver, ibm, kernels, base, primitives, naca):
        digest.update(Path(module.__file__).read_bytes())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def result_path(alpha: float, suffix: str = ".json") -> Path:
    """Returns the output file for an angle of attack.

    Args:
        alpha: Angle of attack in degrees.
        suffix: File extension, e.g. ``.json`` or ``.png``.

    Returns:
        Path inside ``data/benchmarks``, e.g. ``naca0012_re100_a4.json``.
    """
    tag = f"{alpha:g}".replace("-", "m")
    return RESULT_DIR / f"naca0012_re{CASE['re']:g}_a{tag}{suffix}"


def run_case(
    alpha: float,
    max_steps: int = 30000,
    chunk: int = 100,
    window: int = 1000,
    rtol: float = 2e-3,
) -> tuple[LBMIBMSolver, int, dict]:
    """Runs one angle of attack until the force coefficients are steady.

    Convergence means that, between the last two ``window`` steps, the mean Cd
    changed by less than ``rtol`` relative to Cd and the mean Cl by less than
    ``rtol * Cd``, *and* the fluctuations inside the last window have died out
    (std of Cd below ``1e-3 Cd``, std of Cl below ``2e-3 Cd``). The fluctuations
    are damped pressure waves in the channel; the means alone look converged
    long before they have decayed.

    Args:
        alpha: Angle of attack in degrees (positive is nose up).
        max_steps: Hard cap on time steps.
        chunk: Steps between coefficient samples.
        window: Steps per averaging window.
        rtol: Convergence tolerance.

    Returns:
        A tuple ``(solver, body_id, result)`` with the converged simulation and a
        JSON-serialisable result dictionary.

    Raises:
        ValueError: If ``chunk`` is not positive or ``max_steps`` or ``window`` is
            smaller than ``chunk`` (no coefficient would be sampled).
        FloatingPointError: If a coefficient becomes NaN or infinite.
    """
    if chunk <= 0 or max_steps < chunk or window < chunk:
        raise ValueError("chunk must be positive and max_steps, window >= chunk")
    c = CASE
    sim = LBMIBMSolver(
        nx=c["nx"], ny=c["ny"], re=c["re"], u_inf=c["u_inf"], l_ref=c["chord"]
    )
    body = sim.add_body(
        NACA4.from_code("0012", c["chord"]),
        (c["x_quarter_chord"], c["y_center"]),
        -np.deg2rad(alpha),
    )
    n_win = window // chunk
    history: list[tuple[int, float, float]] = []
    converged = False
    while sim.step_count < max_steps and not converged:
        sim.run(chunk)
        cd, cl = sim.force_coefficients(body)
        if not (np.isfinite(cd) and np.isfinite(cl)):
            raise FloatingPointError(f"non-finite force at step {sim.step_count}")
        history.append((sim.step_count, cd, cl))
        if len(history) >= 2 * n_win:
            h = np.array(history[-2 * n_win :])[:, 1:]
            last, prev = h[-n_win:].mean(axis=0), h[-2 * n_win : -n_win].mean(axis=0)
            std = h[-n_win:].std(axis=0)
            converged = bool(
                abs(last[0] - prev[0]) < rtol * abs(last[0])
                and abs(last[1] - prev[1]) < rtol * abs(last[0])
                and std[0] < 1e-3 * abs(last[0])
                and std[1] < 2e-3 * abs(last[0])
            )
    h = np.array(history)[-n_win:, 1:]
    result = {
        "case": f"naca0012_re{c['re']:g}",
        "alpha_deg": alpha,
        "params": {**c, "tau": sim.tau, "markers": len(sim.bodies[body].markers)},
        "steps": sim.step_count,
        "converged": converged,
        "cd": float(h[:, 0].mean()),
        "cd_std": float(h[:, 0].std()),
        "cl": float(h[:, 1].mean()),
        "cl_std": float(h[:, 1].std()),
        "max_mach": sim.max_mach(),
        "source_sha256": source_hash(),
    }
    return sim, body, result


def save_field_image(sim: LBMIBMSolver, alpha: float, result: dict, path: Path) -> None:
    """Saves a velocity-magnitude image with streamlines and the airfoil.

    Args:
        sim: The converged simulation.
        alpha: Angle of attack in degrees.
        result: The result dictionary from ``run_case``.
        path: Output PNG path.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, u = sim.macroscopic()
    chord = CASE["chord"]
    speed = np.hypot(u[0], u[1]) / sim.u_inf
    x = np.arange(sim.nx) / chord
    y = np.arange(sim.ny) / chord
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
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
    ax.set_xlabel("x / c")
    ax.set_ylabel("y / c")
    ax.set_title(
        f"NACA0012 Re={CASE['re']:g}, alpha={alpha:g} deg, step {sim.step_count} "
        f"(Cd={result['cd']:.3f}, Cl={result['cl']:.3f})",
        loc="left",
        fontsize=10,
    )
    fig.colorbar(im, ax=ax, label="|u| / u_inf", shrink=0.9, pad=0.02)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    """Runs every angle in ``ALPHAS`` and writes the JSON and PNG results.

    Raises:
        RuntimeError: If a case does not converge within its step cap; nothing
            is written for that case.
    """
    for alpha in ALPHAS:
        t0 = time.perf_counter()
        sim, _, result = run_case(alpha)
        runtime = time.perf_counter() - t0
        if not result["converged"]:
            raise RuntimeError(
                f"alpha={alpha:g} deg did not converge in {result['steps']} steps "
                f"(Cd={result['cd']:.4f}, Cl={result['cl']:.4f}); nothing written"
            )
        path = result_path(alpha)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2))
        save_field_image(sim, alpha, result, result_path(alpha, ".png"))
        print(
            f"alpha={alpha:+.0f} deg: steps={result['steps']} "
            f"Cd={result['cd']:.4f} Cl={result['cl']:.4f} ({runtime:.0f} s)"
        )


if __name__ == "__main__":
    main()
