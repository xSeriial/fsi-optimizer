"""Form schema of the case editor (data only, no widgets).

The editor builds its inputs from these tables, so adding a geometry or a
support type means adding a row here (and to ``GEOMETRY_LENGTHS`` /
``SUPPORT_LENGTHS`` in ``src.physics.case.body``, which a test cross-checks).
All lengths are in m, as in a ``CaseSpec``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.physics.case import FLUID_PRESETS
from src.physics.fem import list_materials
from src.physics.fem.supports import WALL_SIDES
from src.physics.lbm.boundaries import INLET_PROFILES, OUTLET_TYPES, WALL_TYPES

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "physics" / "case" / "examples"


@dataclass(frozen=True)
class Field:
    """One numeric input.

    Attributes:
        key: Key in the serialised object.
        label: Input label.
        unit: Unit shown next to the label (empty for none).
        default: Default value for a new object.
        minimum: Smallest allowed value, or ``None``.
        step: Spin step of the input.
        optional: Whether the value may be left empty (``None``).
        help: Short explanation shown as a tooltip: what the value does and
            when to change it (empty for none).
    """

    key: str
    label: str
    unit: str
    default: float | None
    minimum: float | None = None
    step: float | None = None
    optional: bool = False
    help: str = ""

    @property
    def title(self) -> str:
        """Returns the label with its unit, e.g. ``"Diameter [m]"``."""
        return f"{self.label} [{self.unit}]" if self.unit else self.label


GEOMETRY_FIELDS: dict[str, tuple[Field, ...]] = {
    "Cylinder": (Field("diameter", "Diameter", "m", 0.01, 0.0),),
    "Ellipse": (
        Field("a", "Semi-axis a (x)", "m", 0.01, 0.0),
        Field("b", "Semi-axis b (y)", "m", 0.005, 0.0),
    ),
    "Rectangle": (
        Field("width", "Width (x)", "m", 0.004, 0.0),
        Field("height", "Height (y)", "m", 0.01, 0.0),
    ),
    "NACA4": (Field("chord", "Chord", "m", 0.1, 0.0),),
}
DEFAULT_NACA_CODE = "2412"

SUPPORT_FIELDS: dict[str, tuple[Field, ...]] = {
    "ClampCircle": (
        Field("center_x", "Centre x", "m", 0.0),
        Field("center_y", "Centre y", "m", 0.0),
        Field("radius", "Radius", "m", 0.002, 0.0),
    ),
    "ClampBox": (
        Field("xmin", "x min", "m", None, optional=True),
        Field("xmax", "x max", "m", None, optional=True),
        Field("ymin", "y min", "m", None, optional=True),
        Field("ymax", "y max", "m", None, optional=True),
    ),
    "ClampWall": (Field("depth", "Depth from wall", "m", 0.0, 0.0),),
}
SUPPORT_LABELS = {
    "ClampCircle": "Clamp circle",
    "ClampBox": "Clamp box",
    "ClampWall": "Clamp at wall",
}
# choice inputs of a support type: {type: {key: {value: label}}}
SUPPORT_CHOICES: dict[str, dict[str, dict[str, str]]] = {
    "ClampWall": {"wall": {w: f"{w} wall" for w in WALL_SIDES}},
}

WALL_OPTIONS = {w: w.replace("_", "-") for w in WALL_TYPES}
INLET_OPTIONS = {p: p for p in INLET_PROFILES}
OUTLET_OPTIONS = {"auto": "auto", **{o: o.replace("_", "-") for o in OUTLET_TYPES}}
FLUID_OPTIONS = {
    **{
        name: f"{name} (ρ {f.density:g}, ν {f.kinematic_viscosity:.3g})"
        for name, f in FLUID_PRESETS.items()
    },
    "custom": "custom",
}
MODE_OPTIONS = {"plane_strain": "plane strain", "plane_stress": "plane stress"}

FLUID_HELP = (
    "Fluid properties at 20 °C. Density scales the loads, kinematic viscosity "
    "sets the Reynolds number Re = U L / ν."
)
INFLOW_VELOCITY_HELP = "Mean inflow speed; with the fluid and body size it sets Re."
PROFILE_HELP = (
    "uniform: free stream (open flow around a body). parabolic: fully developed "
    "channel flow (pair with no-slip walls); the peak is 1.5× the mean."
)
WALL_HELP = (
    "free-slip: no friction, mimics open flow far from the body. no-slip: a real "
    "channel wall. periodic: top and bottom connect (rows of bodies)."
)
OUTLET_HELP = (
    "zero-gradient: flow leaves freely (open flow). pressure: fixed outlet "
    "pressure, needed with no-slip walls. auto picks by the walls."
)
MODE_HELP = (
    "plane strain: a long body, deep out of the plane (beams, profiles). plane "
    "stress: a thin plate loaded in its plane."
)
THICKNESS_HELP = (
    "Depth out of the plane; forces are per this depth. Keep 1 m for per-metre results."
)
MESH_SIZE_HELP = (
    "FEM element size; empty uses one lattice cell. Smaller resolves stress "
    "peaks near supports better but solves slower."
)
SUPPORTS_HELP = (
    "Where the body is held. Clamp circle/box fix the nodes inside the region "
    "(body frame, m); clamp at wall fixes a body touching a wall."
)
# tooltips of the lattice summary rows (``LatticeSetup.rows`` labels)
SUMMARY_HELP = {
    "Lattice": "Grid size; the run time grows with the cell count.",
    "dx / dt": "Physical size of one cell and duration of one step.",
    "Reference length": "Reference length in cells; ~20+ for accurate forces.",
    "Lattice velocity": "Inflow speed in lattice units.",
    "Mach / tau": (
        "Mach: keep below ~0.1 for accuracy. tau: relaxation time; close to "
        "0.5 is unstable (needs tau >= 0.51), 0.55-1 is comfortable."
    ),
    "Re physical": "Reynolds number of the real flow, U L / ν.",
    "Re simulated": (
        "Reynolds number the lattice runs at. A ratio other than 1 means an Re "
        "override is active: see 'About Re override'."
    ),
}
RE_OVERRIDE_TEXT = """\
**Why.** A lattice can only run up to a maximum Re (tau must stay ≥ 0.51).
Above it, either add cells (cost grows about with the cube) or simulate a
lower Re with an override: the run then uses a higher viscosity.

**What you get.** Forces are scaled to SI with the dynamic pressure ρU², so
the results are effectively *force coefficients at the simulated Re*.

**Still useful for**

- ranking design variants against each other (optimization screening),
- pressure-dominated loads on bluff bodies (Cd changes little above Re ~10³),
- where stress peaks sit and how the structure deforms,
- checking the set-up before an expensive run.

**Not reliable for**

- absolute drag of streamlined bodies (friction drag depends strongly on Re),
- lift/drag ratio of airfoils, separation and stall,
- shedding frequency (Strouhal number) and transition effects.

A different flow regime (steady, vortex shedding, turbulent) is a different
flow, not a less accurate one: keep the simulated Re in the regime of the real
one, and check that results or rankings hold for 2–3 override values.
"""


def re_override_note(re_simulated: float, re_physical: float) -> str | None:
    """Describes an active Re override in one line.

    Args:
        re_simulated: Reynolds number of the lattice run.
        re_physical: Reynolds number of the physical case.

    Returns:
        E.g. ``"Re override: 100 instead of 1.33e+05"``, or ``None`` when the
        two match.
    """
    if math.isclose(re_simulated, re_physical, rel_tol=1e-9):
        return None
    return f"Re override: {re_simulated:.4g} instead of {re_physical:.4g}"


CUSTOM_MATERIAL = "custom"
MATERIAL_FIELDS: tuple[Field, ...] = (
    Field(
        "youngs_modulus",
        "Young's modulus",
        "Pa",
        70e9,
        0.0,
        help="Stiffness: sets how far the body deforms under the flow loads.",
    ),
    Field(
        "poisson_ratio",
        "Poisson's ratio",
        "",
        0.3,
        -0.99,
        0.01,
        help="Lateral contraction under tension; about 0.3 for metals, "
        "close to 0.5 for rubber.",
    ),
    Field(
        "density",
        "Density",
        "kg/m³",
        2700.0,
        0.0,
        help="Material density; not used by the static analysis yet.",
    ),
    Field(
        "yield_strength",
        "Yield strength",
        "Pa",
        None,
        0.0,
        optional=True,
        help="Stress at which the material yields; when set, results report "
        "the safety factor against it.",
    ),
)

NUMERICS_FIELDS: tuple[Field, ...] = (
    Field(
        "cells_per_length",
        "Cells per reference length",
        "",
        40.0,
        1.0,
        1.0,
        help="Resolution: lattice cells across the reference length. More "
        "cells are more accurate and reach a higher Re, but the cost grows "
        "about with its cube. Use at least ~20; raise it for thin bodies or "
        "high Re.",
    ),
    Field(
        "u_lattice",
        "Lattice velocity",
        "",
        0.05,
        0.001,
        0.01,
        help="Inflow speed in lattice units; sets the Mach number (u / 0.577) "
        "and the time step. Lower is more accurate but needs more steps; "
        "higher is faster and reaches a higher Re. Keep 0.02-0.1.",
    ),
    Field(
        "reference_length",
        "Reference length",
        "m",
        None,
        0.0,
        optional=True,
        help="Length that defines Re and the resolution. Empty uses the first "
        "body's size (diameter, chord, ...).",
    ),
    Field(
        "re_override",
        "Re override",
        "",
        None,
        0.0,
        optional=True,
        help="Reynolds number to simulate instead of the physical one. Leave "
        "empty to simulate the real Re; set it only when the lattice cannot "
        "reach it (tau error). See 'About Re override'.",
    ),
)
RUN_FIELDS: tuple[Field, ...] = (
    Field(
        "max_steps",
        "Max spin-up steps",
        "",
        30000,
        0.0,
        1000.0,
        help="Cap on the steps before averaging starts, steady or not. Raise "
        "it if forces are still drifting when averaging starts.",
    ),
    Field(
        "chunk",
        "Chunk",
        "steps",
        100,
        1.0,
        10.0,
        help="Steps between force samples during spin-up (and live updates). "
        "Rarely needs changing.",
    ),
    Field(
        "window",
        "Steady window",
        "steps",
        1000,
        1.0,
        100.0,
        help="Steady-state test compares the mean forces of two windows of "
        "this length. For vortex shedding, make it several shedding periods "
        "long.",
    ),
    Field(
        "rtol",
        "Steady tolerance",
        "",
        2e-3,
        0.0,
        1e-3,
        help="Relative change of the window-mean forces that counts as "
        "steady. Smaller is stricter and runs longer.",
    ),
    Field(
        "average_steps",
        "Averaging",
        "steps",
        2000,
        1.0,
        100.0,
        help="Steps over which the loads are averaged for the structure. For "
        "unsteady flow, cover several shedding periods.",
    ),
    Field(
        "sample_every",
        "Sample every",
        "steps",
        10,
        1.0,
        1.0,
        help="Steps between load samples in the averaging window.",
    ),
    Field(
        "snapshot_every",
        "Snapshot every",
        "steps",
        200,
        1.0,
        10.0,
        help="Steps between kept load snapshots, used for the peak stress of "
        "unsteady loads; a multiple of 'Sample every'.",
    ),
)
INTEGER_KEYS = frozenset(
    {"max_steps", "chunk", "window", "average_steps", "sample_every", "snapshot_every"}
)


def material_options() -> dict[str, str]:
    """Lists the material choices.

    Returns:
        ``{name: label}`` of the standard materials plus ``"custom"``.
    """
    options = {m["name"]: m["name"].replace("_", " ") for m in list_materials()}
    options[CUSTOM_MATERIAL] = "custom…"
    return options


def example_cases() -> dict[str, Path]:
    """Lists the bundled example case files.

    Returns:
        ``{stem: path}`` sorted by name.
    """
    return {p.stem: p for p in sorted(EXAMPLES_DIR.glob("*.json"))}


def naca_code(geometry: dict[str, Any]) -> str:
    """Formats the 4-digit code of a NACA4 geometry dictionary.

    Args:
        geometry: Dictionary with ``m``, ``p`` and ``t``.

    Returns:
        E.g. ``"2412"``.
    """
    m = round(float(geometry["m"]) * 100)
    p = round(float(geometry["p"]) * 10)
    t = round(float(geometry["t"]) * 100)
    return f"{m}{p}{t:02d}"


def naca_parameters(code: str) -> dict[str, float]:
    """Parses a 4-digit NACA code.

    Args:
        code: E.g. ``"0012"``.

    Returns:
        ``{"m", "p", "t"}`` fractions.

    Raises:
        ValueError: If the code is not four digits.
    """
    code = code.strip()
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"NACA code must be 4 digits, got {code!r}")
    return {"m": int(code[0]) / 100, "p": int(code[1]) / 10, "t": int(code[2:]) / 100}


def default_geometry(kind: str) -> dict[str, Any]:
    """Builds a geometry dictionary with default parameters.

    Args:
        kind: Geometry type name.

    Returns:
        ``Geometry.to_dict``-style dictionary in m.
    """
    data: dict[str, Any] = {"type": kind}
    if kind == "NACA4":
        data.update(naca_parameters(DEFAULT_NACA_CODE))
    data.update({f.key: f.default for f in GEOMETRY_FIELDS[kind]})
    return data


def default_support(kind: str = "ClampCircle") -> dict[str, Any]:
    """Builds a support dictionary with default parameters.

    Args:
        kind: Support type name.

    Returns:
        ``Support.to_dict``-style dictionary in m.
    """
    if kind == "ClampCircle":
        return {
            "type": kind,
            "center": [0.0, 0.0],
            "radius": 0.002,
            "fix_x": True,
            "fix_y": True,
        }
    if kind == "ClampWall":
        return {
            "type": kind,
            "wall": "bottom",
            "depth": 0.0,
            "fix_x": True,
            "fix_y": True,
        }
    return {"type": kind, "xmax": 0.0, "fix_x": True, "fix_y": True}


def default_structure() -> dict[str, Any]:
    """Builds a structure dictionary (aluminium, clamped at the origin).

    Returns:
        ``BodyStructureSpec.to_dict``-style dictionary.
    """
    return {
        "material": {"name": "aluminium_6061_t6"},
        "supports": [default_support()],
        "mode": "plane_strain",
        "thickness": 1.0,
        "mesh_size": None,
    }
