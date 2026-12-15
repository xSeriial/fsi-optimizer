"""Reference data and set-up of the Re=20/40 cylinder benchmark of Niu et al.

Source: X.D. Niu, C. Shu, Y.T. Chew, Y. Peng, "A momentum exchange-based
immersed boundary-lattice Boltzmann method for simulating incompressible
viscous flows", Physics Letters A 354 (2006) 173-182, Sec. 3.2 and Table 2.

Set-up (Sec. 3.2): a square domain ``L x W = 40 D x 40 D`` on an 800 x 800 mesh,
cylinder diameter ``D = 20 dx`` centred at ``(2L/5, W/2)``. The paper states no
outer boundary type, the free-stream lattice velocity or the relaxation time.

In Table 2 the recirculation length is ``Lw = 2L / D`` with ``L`` the wake
length, i.e. measured in cylinder *radii*. The "fdm" rows are the finite
difference results of Dennis & Chang (1970) quoted there as reference [28].
"""

from __future__ import annotations

SETUP = {"nx": 800, "ny": 800, "diameter": 20.0, "cx": 320.0, "max_steps": 40000}

REFERENCE: dict[int, dict[str, dict[str, float]]] = {
    20: {
        "fdm": {"cd": 2.045, "lw": 1.88, "theta_s": 43.7},
        "niu": {"cd": 2.144, "lw": 1.89, "theta_s": 42.95},
    },
    40: {
        "fdm": {"cd": 1.522, "lw": 4.69, "theta_s": 53.8},
        "niu": {"cd": 1.589, "lw": 4.52, "theta_s": 53.86},
    },
}


def our_values(result: dict) -> dict[str, float]:
    """Converts a stored benchmark result to the paper's quantities.

    Args:
        result: A result dictionary from ``benchmark_cylinder.run_case``.

    Returns:
        ``cd``, ``lw`` (= 2 L / D, as in the paper's Table 2) and ``theta_s``.
    """
    return {
        "cd": result["cd"],
        "lw": 2.0 * result["recirculation_length_over_d"],
        "theta_s": result["separation_angle_deg"],
    }


def format_table(re: int, result: dict) -> str:
    """Formats our result next to the paper's numbers and the FDM reference.

    Args:
        re: Reynolds number (20 or 40).
        result: A result dictionary from ``benchmark_cylinder.run_case``.

    Returns:
        A plain-text table with errors relative to the FDM reference.
    """
    ref = REFERENCE[re]
    ours = our_values(result)
    lines = [
        f"Re = {re}: Niu et al. (2006) Table 2 vs this solver",
        f"{'':14s}{'Cd':>9s}{'err %':>8s}{'Lw=2L/D':>10s}{'err %':>8s}"
        f"{'theta_s':>10s}{'err %':>8s}",
    ]
    for name, vals in (
        ("FDM [28]", ref["fdm"]),
        ("Niu et al.", ref["niu"]),
        ("this", ours),
    ):
        errs = [100 * (vals[k] - ref["fdm"][k]) / ref["fdm"][k] for k in vals]
        lines.append(
            f"{name:14s}{vals['cd']:9.3f}{errs[0]:8.1f}{vals['lw']:10.2f}{errs[1]:8.1f}"
            f"{vals['theta_s']:10.2f}{errs[2]:8.1f}"
        )
    return "\n".join(lines)
