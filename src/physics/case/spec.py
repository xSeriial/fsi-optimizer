"""JSON-serialisable definition of a whole fluid-structure case.

A ``CaseSpec`` holds everything needed to set up and run a case, in physical
SI units:

* ``domain``: channel length and height in m;
* ``fluid``: density and kinematic viscosity (``FLUID_PRESETS``: air, water);
* ``inflow``: inlet velocity in m/s and its profile;
* ``boundaries``: top/bottom wall types and the outlet type;
* ``bodies``: geometry (lengths in m), placement and the structural model;
* ``numerics``: lattice resolution, lattice velocity, an optional Reynolds
  number override and the run settings.

``src.physics.case.setup.derive`` turns a spec into lattice parameters. Every
part round-trips through ``to_dict``/``from_dict``; ``CaseSpec.load`` and
``CaseSpec.save`` read and write JSON files.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from src.geometry import Geometry
from src.physics.fem import Material, Support, support_from_dict
from src.physics.fem.materials import AnalysisMode
from src.physics.lbm.boundaries import (
    INLET_PROFILES,
    OUTLET_TYPES,
    WALL_TYPES,
    InletProfile,
    OutletType,
    WallType,
    default_outlet,
)

CASE_SCHEMA_VERSION = 1

# length parameters (in m in a case, in lattice cells in the solver)
GEOMETRY_LENGTHS: dict[str, tuple[str, ...]] = {
    "Cylinder": ("diameter",),
    "Ellipse": ("a", "b"),
    "Rectangle": ("width", "height"),
    "NACA4": ("chord",),
}
SUPPORT_LENGTHS: dict[str, tuple[str, ...]] = {
    "ClampCircle": ("center", "radius"),
    "ClampBox": ("xmin", "xmax", "ymin", "ymax"),
}


def _positive(name: str, *values: float) -> None:
    """Checks that values are finite and positive.

    Args:
        name: Name used in the error message.
        *values: The values.

    Raises:
        ValueError: If a value is not finite or not positive.
    """
    for value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a finite positive number, got {value!r}")


def _build(cls: type, data: Any, what: str) -> Any:
    """Builds a dataclass from a dictionary with a readable error.

    Args:
        cls: The dataclass.
        data: Its keyword arguments.
        what: Name used in the error message.

    Returns:
        The instance.

    Raises:
        ValueError: If ``data`` is not a dictionary or has unknown keys.
    """
    if not isinstance(data, dict):
        raise ValueError(f"{what} must be an object, got {type(data).__name__}")
    try:
        return cls(**data)
    except TypeError as exc:
        raise ValueError(f"invalid {what}: {exc}") from exc


def scale_lengths(data: dict[str, Any], keys: tuple[str, ...], factor: float) -> dict:
    """Multiplies the length entries of a serialised object.

    Args:
        data: ``to_dict``-style dictionary.
        keys: Keys holding a length or a point; missing or ``None`` entries are
            kept.
        factor: Scale factor.

    Returns:
        A scaled copy.
    """
    out = dict(data)
    for key in keys:
        value = out.get(key)
        if value is None:
            continue
        if isinstance(value, list | tuple):
            out[key] = [float(v) * factor for v in value]
        else:
            out[key] = float(value) * factor
    return out


@dataclass(frozen=True)
class DomainSpec:
    """Rectangular flow channel; the inlet is at ``x = 0``.

    Attributes:
        length: Streamwise extent in m.
        height: Cross-stream extent in m.
    """

    length: float
    height: float

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If a size is not positive.
        """
        _positive("domain length/height", self.length, self.height)


@dataclass(frozen=True)
class FluidSpec:
    """Newtonian fluid.

    Attributes:
        name: Display name (a preset name or ``"custom"``).
        density: Density in kg/m^3.
        kinematic_viscosity: Kinematic viscosity in m^2/s.
    """

    name: str
    density: float
    kinematic_viscosity: float

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If a property is not positive.
        """
        _positive("fluid density", self.density)
        _positive("fluid kinematic_viscosity", self.kinematic_viscosity)

    @staticmethod
    def from_dict(data: dict[str, Any] | str) -> FluidSpec:
        """Builds a fluid from a preset name or explicit properties.

        Args:
            data: A preset name, ``{"preset": name}`` (other keys override the
                preset), or ``{"name", "density", "kinematic_viscosity"}``.

        Returns:
            The fluid.

        Raises:
            ValueError: If the preset is unknown or a property is missing.
        """
        if isinstance(data, str):
            data = {"preset": data}
        if not isinstance(data, dict):
            raise ValueError("fluid must be a preset name or an object")
        params = dict(data)
        preset = params.pop("preset", None)
        if preset is not None:
            if preset not in FLUID_PRESETS:
                choices = list(FLUID_PRESETS)
                raise ValueError(f"unknown fluid preset {preset!r}; choose {choices}")
            params = {**asdict(FLUID_PRESETS[preset]), **params}
        params.setdefault("name", "custom")
        return _build(FluidSpec, params, "fluid")


FLUID_PRESETS: dict[str, FluidSpec] = {
    "air": FluidSpec("air", 1.204, 1.516e-5),  # 20 degC, 1 atm
    "water": FluidSpec("water", 998.2, 1.004e-6),  # 20 degC
}


@dataclass(frozen=True)
class InflowSpec:
    """Inlet condition.

    Attributes:
        velocity: Inlet velocity in m/s; the mean velocity for a parabolic
            profile (peak ``1.5 velocity``).
        profile: ``"uniform"`` or ``"parabolic"``.
    """

    velocity: float
    profile: InletProfile = "uniform"

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If the velocity is not positive or the profile unknown.
        """
        _positive("inflow velocity", self.velocity)
        if self.profile not in INLET_PROFILES:
            raise ValueError(
                f"unknown inflow profile {self.profile!r}; choose from {INLET_PROFILES}"
            )


@dataclass(frozen=True)
class BoundarySpec:
    """Wall and outlet boundary conditions.

    Attributes:
        top: ``"free_slip"``, ``"no_slip"`` or ``"periodic"``.
        bottom: ``"free_slip"``, ``"no_slip"`` or ``"periodic"``.
        outlet: ``"zero_gradient"``, ``"pressure"`` or ``None`` for automatic
            (``"pressure"`` if a wall is no-slip; see
            ``src.physics.lbm.boundaries``).
    """

    top: WallType = "free_slip"
    bottom: WallType = "free_slip"
    outlet: OutletType | None = None

    def __post_init__(self) -> None:
        """Validates the types.

        Raises:
            ValueError: If a type is unknown or only one wall is periodic.
        """
        for name in ("top", "bottom"):
            if getattr(self, name) not in WALL_TYPES:
                raise ValueError(
                    f"unknown {name} wall {getattr(self, name)!r}; "
                    f"choose from {WALL_TYPES}"
                )
        if self.outlet is not None and self.outlet not in OUTLET_TYPES:
            raise ValueError(
                f"unknown outlet {self.outlet!r}; choose from {OUTLET_TYPES}"
            )
        if (self.top == "periodic") != (self.bottom == "periodic"):
            raise ValueError("periodic walls must be set on top and bottom together")

    @property
    def resolved_outlet(self) -> OutletType:
        """Returns the outlet type with the automatic choice applied."""
        return self.outlet or default_outlet(self.top, self.bottom)


@dataclass(frozen=True)
class BodyStructureSpec:
    """Structural model of a body in physical units.

    Attributes:
        material: Standard or custom material.
        supports: Supports in the body frame with lengths in m.
        mode: ``"plane_strain"`` or ``"plane_stress"``.
        thickness: Out-of-plane thickness in m.
        mesh_size: Target FEM element size in m; ``None`` means one lattice
            cell.
    """

    material: Material
    supports: tuple[Support, ...]
    mode: AnalysisMode = "plane_strain"
    thickness: float = 1.0
    mesh_size: float | None = None

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If there is no support, the mode is unknown, or the
                thickness or mesh size is not positive.
        """
        object.__setattr__(self, "supports", tuple(self.supports))
        if not self.supports:
            raise ValueError("a structure needs at least one support")
        for s in self.supports:
            if type(s).__name__ not in SUPPORT_LENGTHS:
                raise ValueError(f"support type {type(s).__name__} has no unit map")
        if self.mode not in ("plane_strain", "plane_stress"):
            raise ValueError(f"unknown analysis mode {self.mode!r}")
        _positive("thickness", self.thickness)
        if self.mesh_size is not None:
            _positive("mesh_size", self.mesh_size)

    def to_dict(self) -> dict[str, Any]:
        """Serialises the structure.

        Returns:
            JSON-compatible dictionary.
        """
        return {
            "material": self.material.to_dict(),
            "supports": [s.to_dict() for s in self.supports],
            "mode": self.mode,
            "thickness": self.thickness,
            "mesh_size": self.mesh_size,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> BodyStructureSpec:
        """Builds the structure from ``to_dict`` output.

        Args:
            data: The dictionary; the material may be ``{"name": <standard>}``.

        Returns:
            The structure.

        Raises:
            ValueError: If a key is missing or a value is invalid.
        """
        if not isinstance(data, dict):
            raise ValueError("structure must be an object")
        params = dict(data)
        try:
            material = Material.from_dict(params.pop("material"))
            supports = tuple(support_from_dict(s) for s in params.pop("supports"))
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid structure: missing {exc}") from exc
        return _build(
            BodyStructureSpec,
            {"material": material, "supports": supports, **params},
            "structure",
        )


@dataclass(frozen=True)
class BodySpec:
    """A body placed in the channel.

    Attributes:
        name: Unique body name.
        geometry: Shape with lengths in m (``Geometry.to_dict`` format).
        position: Reference point in m from the lower-left domain corner
            (the walls lie on ``y = 0`` and ``y = height``).
        angle_of_attack: Clockwise rotation in degrees (positive pitches the
            leading edge, on the ``-x`` side, up).
        structure: Structural model, or ``None`` for a rigid flow-only body.
    """

    name: str
    geometry: Geometry
    position: tuple[float, float]
    angle_of_attack: float = 0.0
    structure: BodyStructureSpec | None = None

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If the name is empty, the geometry type has no unit
                map or the placement is not finite.
        """
        if not self.name:
            raise ValueError("body name must not be empty")
        if type(self.geometry).__name__ not in GEOMETRY_LENGTHS:
            raise ValueError(f"geometry {type(self.geometry).__name__} has no unit map")
        position = tuple(float(p) for p in self.position)
        if len(position) != 2 or not all(map(math.isfinite, position)):
            raise ValueError("position must be two finite numbers")
        if not math.isfinite(self.angle_of_attack):
            raise ValueError("angle_of_attack must be finite")
        object.__setattr__(self, "position", position)

    @property
    def reference_length(self) -> float:
        """Returns the geometry's reference length in m."""
        return self.geometry.reference_length

    def lattice_geometry(self, dx: float) -> Geometry:
        """Converts the geometry to lattice cells.

        Args:
            dx: Cell size in m.

        Returns:
            The geometry with every length divided by ``dx``.
        """
        name = type(self.geometry).__name__
        data = scale_lengths(self.geometry.to_dict(), GEOMETRY_LENGTHS[name], 1 / dx)
        return Geometry.from_dict(data)

    def lattice_supports(self, dx: float) -> tuple[Support, ...]:
        """Converts the supports to lattice cells.

        Args:
            dx: Cell size in m.

        Returns:
            Supports with every length divided by ``dx``.

        Raises:
            ValueError: If the body has no structure.
        """
        if self.structure is None:
            raise ValueError(f"body {self.name!r} has no structure")
        return tuple(
            support_from_dict(
                scale_lengths(s.to_dict(), SUPPORT_LENGTHS[type(s).__name__], 1 / dx)
            )
            for s in self.structure.supports
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialises the body.

        Returns:
            JSON-compatible dictionary.
        """
        return {
            "name": self.name,
            "geometry": self.geometry.to_dict(),
            "position": list(self.position),
            "angle_of_attack": self.angle_of_attack,
            "structure": None if self.structure is None else self.structure.to_dict(),
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> BodySpec:
        """Builds a body from ``to_dict`` output.

        Args:
            data: The dictionary.

        Returns:
            The body.

        Raises:
            ValueError: If a key is missing or a value is invalid.
        """
        if not isinstance(data, dict):
            raise ValueError("body must be an object")
        params = dict(data)
        if "geometry" not in params:
            raise ValueError("body needs a geometry")
        params["geometry"] = Geometry.from_dict(params["geometry"])
        if params.get("structure") is not None:
            params["structure"] = BodyStructureSpec.from_dict(params["structure"])
        return _build(BodySpec, params, "body")


@dataclass(frozen=True)
class RunSpec:
    """Steady-state detection and averaging settings (``CouplingConfig``).

    Attributes:
        max_steps: Cap on the spin-up steps.
        chunk: Steps between force-coefficient samples during spin-up.
        window: Steps per averaging window of the steady-state test.
        rtol: Steady-state tolerance.
        average_steps: Steps of the load-averaging window.
        sample_every: Steps between load samples.
        snapshot_every: Steps between peak-load snapshots.
    """

    max_steps: int = 30000
    chunk: int = 100
    window: int = 1000
    rtol: float = 2e-3
    average_steps: int = 2000
    sample_every: int = 10
    snapshot_every: int = 200

    def __post_init__(self) -> None:
        """Validates the settings with ``CouplingConfig``'s rules.

        Raises:
            ValueError: If the step counts are inconsistent.
        """
        from src.physics.coupling import CouplingConfig
        from src.physics.fem import UnitScale

        CouplingConfig(UnitScale(1.0, 1.0, 0.05), **asdict(self))


@dataclass(frozen=True)
class NumericsSpec:
    """Lattice resolution and solver settings.

    Attributes:
        cells_per_length: Lattice cells per reference length.
        u_lattice: Inlet velocity in lattice units (Mach ``u / 0.577``).
        reference_length: Reference length in m; ``None`` uses the first
            body's reference length.
        re_override: Reynolds number to simulate instead of the physical one
            (makes affordable runs of high-Re cases; the mismatch is reported).
        ibm_iterations: Multi-direct-forcing iterations per step.
        marker_spacing: Marker spacing in lattice cells.
        run: Steady-state and averaging settings.
    """

    cells_per_length: float = 40.0
    u_lattice: float = 0.05
    reference_length: float | None = None
    re_override: float | None = None
    ibm_iterations: int = 3
    marker_spacing: float = 1.0
    run: RunSpec = field(default_factory=RunSpec)

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If a value is not positive or ``u_lattice`` leaves the
                low-Mach range (0, 0.3).
        """
        _positive("cells_per_length", self.cells_per_length)
        _positive("marker_spacing", self.marker_spacing)
        if not 0 < self.u_lattice < 0.3:
            raise ValueError("u_lattice must be in (0, 0.3) (low-Mach limit)")
        if self.reference_length is not None:
            _positive("reference_length", self.reference_length)
        if self.re_override is not None:
            _positive("re_override", self.re_override)
        if (
            isinstance(self.ibm_iterations, bool)
            or not isinstance(self.ibm_iterations, int)
            or self.ibm_iterations < 1
        ):
            raise ValueError("ibm_iterations must be a positive integer")

    @staticmethod
    def from_dict(data: dict[str, Any]) -> NumericsSpec:
        """Builds the numerics from ``asdict`` output.

        Args:
            data: The dictionary; ``run`` holds the ``RunSpec`` fields.

        Returns:
            The numerics.

        Raises:
            ValueError: If a value is invalid.
        """
        if not isinstance(data, dict):
            raise ValueError("numerics must be an object")
        params = dict(data)
        params["run"] = _build(RunSpec, params.get("run", {}), "run settings")
        return _build(NumericsSpec, params, "numerics")


@dataclass(frozen=True)
class CaseSpec:
    """A complete fluid-structure case in physical units.

    Attributes:
        name: Case name (used for the output directory).
        domain: Channel size.
        fluid: Fluid properties.
        inflow: Inlet condition.
        bodies: Placed bodies with unique names.
        boundaries: Wall conditions.
        numerics: Resolution and run settings.
    """

    name: str
    domain: DomainSpec
    fluid: FluidSpec
    inflow: InflowSpec
    bodies: tuple[BodySpec, ...]
    boundaries: BoundarySpec = field(default_factory=BoundarySpec)
    numerics: NumericsSpec = field(default_factory=NumericsSpec)

    def __post_init__(self) -> None:
        """Validates the cross-field consistency.

        Raises:
            ValueError: If the name is empty, there is no body, body names
                repeat, or a parabolic inlet meets periodic walls.
        """
        object.__setattr__(self, "bodies", tuple(self.bodies))
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", self.name or ""):
            raise ValueError(
                f"case name {self.name!r} must be a plain file name "
                "(letters, digits, '_', '.', '-')"
            )
        if not self.bodies:
            raise ValueError("a case needs at least one body")
        names = [b.name for b in self.bodies]
        if len(set(names)) != len(names):
            raise ValueError(f"body names must be unique, got {names}")
        if self.inflow.profile == "parabolic" and self.boundaries.top == "periodic":
            raise ValueError("a parabolic inlet needs walls, not periodic boundaries")

    @property
    def reference_length(self) -> float:
        """Returns the reference length in m (numerics or first body)."""
        if self.numerics.reference_length is not None:
            return self.numerics.reference_length
        return self.bodies[0].reference_length

    @property
    def reynolds(self) -> float:
        """Returns the physical Reynolds number ``U L / nu``."""
        return (
            self.inflow.velocity
            * self.reference_length
            / self.fluid.kinematic_viscosity
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialises the case.

        Returns:
            JSON-compatible dictionary with ``schema_version``.
        """
        return {
            "schema_version": CASE_SCHEMA_VERSION,
            "name": self.name,
            "domain": asdict(self.domain),
            "fluid": asdict(self.fluid),
            "inflow": asdict(self.inflow),
            "boundaries": asdict(self.boundaries),
            "bodies": [b.to_dict() for b in self.bodies],
            "numerics": asdict(self.numerics),
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> CaseSpec:
        """Builds a case from ``to_dict`` output or a hand-written file.

        Missing ``boundaries`` and ``numerics`` take their defaults; the fluid
        may be a preset name.

        Args:
            data: The dictionary.

        Returns:
            The case.

        Raises:
            ValueError: If the schema version is unsupported, a key is missing
                or unknown, or a value is invalid.
        """
        if not isinstance(data, dict):
            raise ValueError("a case must be a JSON object")
        params = dict(data)
        version = params.pop("schema_version", CASE_SCHEMA_VERSION)
        if version != CASE_SCHEMA_VERSION:
            raise ValueError(f"unsupported case schema_version {version}")
        known = {f.name for f in fields(CaseSpec)}
        unknown = set(params) - known
        if unknown:
            raise ValueError(f"unknown case keys {sorted(unknown)}")
        missing = {"name", "domain", "fluid", "inflow", "bodies"} - set(params)
        if missing:
            raise ValueError(f"missing case keys {sorted(missing)}")
        if not isinstance(params["bodies"], list):
            raise ValueError("bodies must be a list")
        return CaseSpec(
            name=params["name"],
            domain=_build(DomainSpec, params["domain"], "domain"),
            fluid=FluidSpec.from_dict(params["fluid"]),
            inflow=_build(InflowSpec, params["inflow"], "inflow"),
            bodies=tuple(BodySpec.from_dict(b) for b in params["bodies"]),
            boundaries=_build(BoundarySpec, params.get("boundaries", {}), "boundaries"),
            numerics=NumericsSpec.from_dict(params.get("numerics", {})),
        )

    def to_json(self) -> str:
        """Serialises the case as indented JSON.

        Returns:
            The JSON text.
        """
        return json.dumps(self.to_dict(), indent=2)

    @staticmethod
    def from_json(text: str) -> CaseSpec:
        """Parses a case from JSON text.

        Args:
            text: The JSON text.

        Returns:
            The case.

        Raises:
            ValueError: If the text is not valid JSON or not a valid case.
        """
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON: {exc}") from exc
        return CaseSpec.from_dict(data)

    def save(self, path: str | Path) -> Path:
        """Writes the case to a JSON file.

        Args:
            path: Target file; parent directories are created.

        Returns:
            The path written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json() + "\n")
        return path

    @staticmethod
    def load(path: str | Path) -> CaseSpec:
        """Reads a case from a JSON file.

        Args:
            path: The file.

        Returns:
            The case.

        Raises:
            ValueError: If the file is not a valid case.
        """
        return CaseSpec.from_json(Path(path).read_text())
