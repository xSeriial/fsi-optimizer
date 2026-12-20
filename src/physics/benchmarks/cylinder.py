"""Steady cylinder-flow benchmarks for the LBM solver.

By default runs the 256x128 Re=40 case to a steady state and stores the result
in ``data/benchmarks/cylinder_re40.json``. The JSON and PNG results are tracked in
git; the large ``.npz`` field dumps are git-ignored.

The run is slow (minutes), so the test suite only *reads* stored results;
regenerate the default one with::

    poetry run python -m src.physics.benchmarks.cylinder

The set-up of Niu et al. (2006), Sec. 3.2 (800x800, D=20) is available as::

    poetry run python -m src.physics.benchmarks.cylinder --preset niu2006 --re 40
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.geometry import Cylinder
from src.physics.benchmarks import niu2006, wake
from src.physics.benchmarks.common import RESULT_DIR, save_flow_image
from src.physics.benchmarks.common import source_hash as _source_hash
from src.physics.lbm.solver import LBMSolver

RESULT_PATH = RESULT_DIR / "cylinder_re40.json"


def source_hash() -> str:
    """Hashes the sources the cylinder results depend on.

    Returns:
        Hex SHA-256 digest of the solver, the wake diagnostics and this runner.
    """
    return _source_hash(wake, sys.modules[__name__])


def cylinder_solver(
    nx: int = 256,
    ny: int = 128,
    re: float = 40.0,
    diameter: float = 20.0,
    u_inf: float = 0.05,
    center: tuple[float, float] = (64.0, 63.5),
    marker_spacing: float = 1.0,
) -> tuple[LBMSolver, int]:
    """Builds the reference set-up: one cylinder, plain volume calibration.

    Args:
        nx: Lattice nodes in x.
        ny: Lattice nodes in y.
        re: Reynolds number based on ``diameter`` and ``u_inf``.
        diameter: Cylinder diameter.
        u_inf: Free-stream lattice velocity.
        center: Cylinder centre ``(x, y)``.
        marker_spacing: Arc-length spacing of the IBM markers.

    Returns:
        ``(solver, body_id)``.
    """
    sim = LBMSolver(
        nx, ny, re, u_inf, diameter, marker_spacing=marker_spacing, regularization=0.0
    )
    return sim, sim.add_body(Cylinder(diameter), center)


def result_path(
    ny: int = 128,
    cx: float = 64.0,
    suffix: str = ".json",
    nx: int = 256,
    diameter: float = 20.0,
    u_inf: float = 0.05,
    marker_spacing: float = 1.0,
    re: float = 40.0,
) -> Path:
    """Returns the output file for a given domain, cylinder size and position.

    Args:
        ny: Lattice nodes in y. The default 128 adds nothing to the name.
        cx: Cylinder centre x. The default 64 adds nothing to the name.
        suffix: File extension, e.g. ``.json`` or ``.png``.
        nx: Lattice nodes in x. The default 256 adds nothing to the name.
        diameter: Cylinder diameter. The default 20 adds nothing to the name.
        u_inf: Free-stream lattice velocity. The default 0.05 adds nothing.
        marker_spacing: Marker spacing. The default 1.0 adds nothing.
        re: Reynolds number, which is part of the base name (``cylinder_re40``).

    Returns:
        Path of the output file; the default case maps to ``RESULT_PATH``.
    """
    tag = (
        ("" if diameter == 20 else f"_d{diameter:g}")
        + ("" if u_inf == 0.05 else f"_u{u_inf:g}")
        + ("" if marker_spacing == 1.0 else f"_ms{marker_spacing:g}")
        + ("" if nx == 256 else f"_nx{nx}")
        + ("" if ny == 128 else f"_ny{ny}")
        + ("" if cx == 64 else f"_x{cx:g}")
    )
    # Build the name in one go: with_suffix would eat a decimal like ".025".
    return RESULT_PATH.with_name(f"cylinder_re{re:g}{tag}{suffix}")


def run_case(
    ny: int = 128,
    cx: float = 64.0,
    nx: int = 256,
    diameter: float = 20.0,
    u_inf: float = 0.05,
    marker_spacing: float = 1.0,
    re: float = 40.0,
    max_steps: int | None = None,
    chunk: int = 100,
    window: int | None = None,
    rtol: float = 2e-3,
) -> tuple[LBMSolver, int, dict]:
    """Runs a cylinder case until Cd is steady.

    Convergence means the mean Cd of the last ``window`` steps differs from
    the mean of the preceding ``window`` steps by less than ``rtol``.

    Args:
        ny: Lattice nodes in y (the cylinder sits on the channel centreline
            ``(ny - 1) / 2``; blockage = D / ny).
        cx: Cylinder centre x position in lattice units.
        nx: Lattice nodes in x (domain length).
        diameter: Cylinder diameter in lattice units.
        u_inf: Free-stream lattice velocity. Re is held fixed, so the viscosity
            scales with it (``nu = u_inf * D / Re``).
        marker_spacing: Arc-length spacing of the IBM markers.
        re: Reynolds number based on ``diameter`` and ``u_inf``.
        max_steps: Hard cap on time steps. Defaults to ``20000 * s``, where
            ``s = (D / 20) * (0.05 / u_inf)``.
        chunk: Steps between Cd samples.
        window: Steps per averaging window. Defaults to ``1000 * s``, since the
            flow-through time grows with the cylinder size and falls with
            ``u_inf``.
        rtol: Relative tolerance on the change in windowed mean Cd.

    Returns:
        A tuple ``(sim, body_id, result)``: the converged simulation, the
        cylinder's body id and a JSON-serialisable dictionary with parameters
        and results.

    Raises:
        FloatingPointError: If the drag coefficient becomes NaN or infinite, so
            a diverged run is never written out as a result.
    """
    from tqdm import tqdm

    scale = (diameter / 20.0) * (0.05 / u_inf)
    max_steps = max_steps or int(20000 * scale)
    window = window or max(2 * chunk, int(round(1000 * scale / chunk)) * chunk)
    center = (cx, (ny - 1) / 2)  # the walls sit on rows 0 and ny-1
    sim, body = cylinder_solver(
        nx, ny, re, diameter, u_inf, center, marker_spacing=marker_spacing
    )
    n_win = window // chunk
    history: list[tuple[int, float, float]] = []  # (step, Cd, Cl)
    converged = False
    t0 = time.perf_counter()

    with tqdm(total=max_steps, desc=f"Cylinder Re={re:g} benchmark") as bar:
        while sim.step_count < max_steps and not converged:
            sim.run(chunk)
            bar.update(chunk)
            fx, fy, _ = sim.forces(body)
            norm = 0.5 * sim.u_inf**2 * diameter
            history.append((sim.step_count, fx / norm, fy / norm))
            if not np.isfinite(history[-1][1]):
                raise FloatingPointError(
                    f"Cd is not finite at step {sim.step_count}: the solver diverged"
                )
            bar.set_postfix(Cd=f"{history[-1][1]:.3f}")
            if len(history) >= 2 * n_win:
                cd = np.array([h[1] for h in history])
                last, prev = cd[-n_win:].mean(), cd[-2 * n_win : -n_win].mean()
                converged = abs(last - prev) / abs(last) < rtol

    cd = np.array([h[1] for h in history[-n_win:]])
    cl = np.array([h[2] for h in history[-n_win:]])
    _, u = sim.macroscopic()
    result = {
        "case": f"cylinder_re{re:g}",
        "params": {
            "nx": sim.nx,
            "ny": sim.ny,
            "re": sim.re,
            "diameter": diameter,
            "u_inf": sim.u_inf,
            "tau": sim.tau,
            "markers": len(sim.bodies[body].markers),
            "marker_spacing": sim.marker_spacing,
            "blockage": diameter / sim.ny,
            "center_x": cx,
            "center_y": center[1],
            "outlet_distance_over_d": (sim.nx - cx) / diameter,
        },
        "steps": sim.step_count,
        "converged": bool(converged),
        "cd": float(cd.mean()),
        "cd_std": float(cd.std()),
        "cl_mean": float(cl.mean()),
        "recirculation_length_over_d": wake.recirculation_length(u, center, diameter),
        "recirculation_length_streamline_over_d": wake.closed_streamline_length(
            u, center, diameter
        ),
        "separation_angle_deg": wake.separation_angle(u, center, diameter),
        "max_mach": sim.max_mach(),
        "runtime_s": time.perf_counter() - t0,
        "source_sha256": source_hash(),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "history": [list(h) for h in history],
    }
    return sim, body, result


def save_fields(sim: LBMSolver, result: dict, path: Path) -> None:
    """Saves the converged macroscopic fields so diagnostics can be redone.

    Args:
        sim: The converged simulation.
        result: The result dictionary from ``run_case``.
        path: Output ``.npz`` path; holds ``rho``, ``u`` and the geometry.
    """
    p = result["params"]
    rho, u = sim.macroscopic()
    np.savez_compressed(
        path,
        rho=rho,
        u=u,
        center=np.array([p["center_x"], p["center_y"]]),
        diameter=p["diameter"],
        u_inf=sim.u_inf,
    )


def main() -> None:
    """Runs the benchmark and writes the JSON result and a field image.

    Takes optional ``--diameter`` (the domain and cylinder position then scale
    to 12.8 D x 6.4 D with the cylinder at 3.2 D) and ``--nx``/``--ny``/``--cx``
    to override the domain size and cylinder x explicitly. ``--u-inf`` and
    ``--marker-spacing`` change the lattice velocity (Re is held fixed) and the
    IBM marker density, for sensitivity studies. ``--re`` sets the Reynolds
    number and ``--max-steps`` the step cap. ``--preset niu2006`` selects the
    40 D x 40 D, 800 x 800 domain of Niu et al. (2006) with the cylinder at 2L/5
    and prints a comparison with their Table 2 (use with ``--re 20`` or ``40``).
    """
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["niu2006"], help="named set-up")
    parser.add_argument("--re", type=float, default=40.0, help="Reynolds number")
    parser.add_argument("--max-steps", type=int, help="cap on time steps")
    parser.add_argument("--diameter", type=float, default=20.0, help="cylinder D")
    parser.add_argument("--u-inf", type=float, default=0.05, help="lattice velocity")
    parser.add_argument(
        "--marker-spacing", type=float, default=1.0, help="IBM marker spacing"
    )
    parser.add_argument("--nx", type=int, help="lattice nodes in x (default 12.8 D)")
    parser.add_argument("--ny", type=int, help="lattice nodes in y (default 6.4 D)")
    parser.add_argument("--cx", type=float, help="cylinder centre x (default 3.2 D)")
    args = parser.parse_args()
    d = args.diameter
    nx, ny, cx, max_steps = args.nx, args.ny, args.cx, args.max_steps
    if args.preset == "niu2006":
        d = niu2006.SETUP["diameter"]
        nx = nx or niu2006.SETUP["nx"]
        ny = ny or niu2006.SETUP["ny"]
        cx = cx if cx is not None else niu2006.SETUP["cx"]
        max_steps = max_steps or niu2006.SETUP["max_steps"]
    nx = nx or int(round(12.8 * d))
    ny = ny or int(round(6.4 * d))
    cx = cx if cx is not None else 3.2 * d
    sim, _, result = run_case(
        nx=nx,
        ny=ny,
        cx=cx,
        diameter=d,
        u_inf=args.u_inf,
        marker_spacing=args.marker_spacing,
        re=args.re,
        max_steps=max_steps,
    )
    tags = {
        "nx": nx,
        "diameter": d,
        "u_inf": args.u_inf,
        "marker_spacing": args.marker_spacing,
        "re": args.re,
    }
    path = result_path(ny, cx, **tags)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    image = result_path(ny, cx, ".png", **tags)
    title = (
        f"Re={sim.re:g} cylinder, {nx}x{ny}, step {sim.step_count}  "
        f"(Cd={result['cd']:.2f}, Lw/D={result['recirculation_length_over_d']:.2f})"
    )
    save_flow_image(sim, d, "D", title, image)
    fields = result_path(ny, cx, ".npz", **tags)
    save_fields(sim, result, fields)
    print(
        f"Saved {path}, {image} and {fields}\n"
        f"converged={result['converged']} steps={result['steps']} "
        f"Cd={result['cd']:.3f} "
        f"theta_s={result['separation_angle_deg']:.1f} deg\n"
        f"Lw/D: centre-line {result['recirculation_length_over_d']:.3f}, "
        f"closed streamline {result['recirculation_length_streamline_over_d']:.3f}"
    )
    if args.preset == "niu2006" and int(args.re) in niu2006.REFERENCE:
        print(niu2006.format_table(int(args.re), result))


if __name__ == "__main__":
    main()
