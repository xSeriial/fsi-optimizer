"""Form schema of the case editor (data only, no widgets).

The editor builds its inputs from these tables, so adding a geometry or a
support type means adding a row here (and to ``GEOMETRY_LENGTHS`` /
``SUPPORT_LENGTHS`` in ``src.physics.case.body``, which a test cross-checks).
All lengths are in m, as in a ``CaseSpec``.
"""

from __future__ import annotations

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
    """

    key: str
    label: str
    unit: str
    default: float | None
    minimum: float | None = None
    step: float | None = None
    optional: bool = False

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
CUSTOM_MATERIAL = "custom"
MATERIAL_FIELDS: tuple[Field, ...] = (
    Field("youngs_modulus", "Young's modulus", "Pa", 70e9, 0.0),
    Field("poisson_ratio", "Poisson's ratio", "", 0.3, -0.99, 0.01),
    Field("density", "Density", "kg/m³", 2700.0, 0.0),
    Field("yield_strength", "Yield strength", "Pa", None, 0.0, optional=True),
)

NUMERICS_FIELDS: tuple[Field, ...] = (
    Field("cells_per_length", "Cells per reference length", "", 40.0, 1.0, 1.0),
    Field("u_lattice", "Lattice velocity", "", 0.05, 0.001, 0.01),
    Field("reference_length", "Reference length", "m", None, 0.0, optional=True),
    Field("re_override", "Re override", "", None, 0.0, optional=True),
)
RUN_FIELDS: tuple[Field, ...] = (
    Field("max_steps", "Max spin-up steps", "", 30000, 0.0, 1000.0),
    Field("chunk", "Chunk", "steps", 100, 1.0, 10.0),
    Field("window", "Steady window", "steps", 1000, 1.0, 100.0),
    Field("rtol", "Steady tolerance", "", 2e-3, 0.0, 1e-3),
    Field("average_steps", "Averaging", "steps", 2000, 1.0, 100.0),
    Field("sample_every", "Sample every", "steps", 10, 1.0, 1.0),
    Field("snapshot_every", "Snapshot every", "steps", 200, 1.0, 10.0),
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
