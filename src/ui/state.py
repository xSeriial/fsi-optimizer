"""Editable case draft behind the editor.

``CaseDraft`` keeps a plain, possibly invalid dictionary in the
``CaseSpec.to_dict`` format that the widgets write into. ``validate`` turns it
into a ``CaseSpec`` and its ``LatticeSetup`` or collects the error, so the
page only shows what it gets back.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.physics.case import CaseSpec, LatticeSetup, derive
from src.physics.fem import get_material
from src.ui import forms


@dataclass
class Validation:
    """Outcome of validating a draft.

    Attributes:
        case: The case, or ``None`` if the draft is invalid.
        setup: The lattice set-up, or ``None``.
        errors: Error messages (empty when valid).
        warnings: Non-fatal remarks from ``derive``.
    """

    case: CaseSpec | None = None
    setup: LatticeSetup | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Whether the draft can run."""
        return self.case is not None and self.setup is not None and not self.errors


def _unique_name(base: str, taken: set[str]) -> str:
    """Appends a counter to ``base`` until it is not in ``taken``."""
    if base not in taken:
        return base
    i = 2
    while f"{base}_{i}" in taken:
        i += 1
    return f"{base}_{i}"


class CaseDraft:
    """A mutable case dictionary with editing helpers.

    Attributes:
        data: The dictionary in ``CaseSpec.to_dict`` format (may be invalid).
    """

    def __init__(self, data: dict[str, Any]) -> None:
        """Wraps a case dictionary (deep-copied).

        Args:
            data: ``CaseSpec.to_dict``-style dictionary.
        """
        self.data = copy.deepcopy(data)
        self.data.setdefault("boundaries", {})
        self.data.setdefault("numerics", {})
        self.data["numerics"].setdefault("run", {})

    # --- construction -------------------------------------------------------
    @staticmethod
    def from_case(case: CaseSpec) -> CaseDraft:
        """Builds a draft from a valid case (all defaults spelled out).

        Args:
            case: The case.

        Returns:
            The draft.
        """
        return CaseDraft(case.to_dict())

    @staticmethod
    def load(source: str | Path | bytes) -> CaseDraft:
        """Loads a draft from a case file or JSON text.

        The case is validated first, so a loaded draft is always complete.

        Args:
            source: A path, or JSON text/bytes.

        Returns:
            The draft.

        Raises:
            ValueError: If the JSON is not a valid case.
        """
        if isinstance(source, Path):
            return CaseDraft.from_case(CaseSpec.load(source))
        if isinstance(source, bytes):
            source = source.decode()
        return CaseDraft.from_case(CaseSpec.from_json(source))

    @staticmethod
    def example(name: str | None = None) -> CaseDraft:
        """Loads a bundled example.

        Args:
            name: Example stem; the water cylinder channel if ``None``.

        Returns:
            The draft.
        """
        examples = forms.example_cases()
        return CaseDraft.load(examples[name or "cylinder_channel_water"])

    def to_json(self) -> str:
        """Serialises the draft as it is (valid or not).

        Returns:
            Indented JSON text.
        """
        return json.dumps(self.data, indent=2)

    # --- bodies and supports ------------------------------------------------
    @property
    def bodies(self) -> list[dict[str, Any]]:
        """Returns the body dictionaries (mutable)."""
        return self.data.setdefault("bodies", [])

    def add_body(self, kind: str = "Cylinder") -> dict[str, Any]:
        """Adds a body in the middle of the domain.

        Args:
            kind: Geometry type.

        Returns:
            The new body dictionary.
        """
        domain = self.data.get("domain", {})
        body = {
            "name": _unique_name(kind.lower(), {b.get("name") for b in self.bodies}),
            "geometry": forms.default_geometry(kind),
            "position": [
                0.3 * float(domain.get("length") or 0.1),
                0.5 * float(domain.get("height") or 0.05),
            ],
            "angle_of_attack": 0.0,
            "structure": forms.default_structure(),
        }
        self.bodies.append(body)
        return body

    def duplicate_body(self, index: int) -> dict[str, Any]:
        """Copies a body, shifted downstream by its reference size.

        Args:
            index: Body index.

        Returns:
            The copy.
        """
        body = copy.deepcopy(self.bodies[index])
        body["name"] = _unique_name(body["name"], {b.get("name") for b in self.bodies})
        geometry = body["geometry"]
        size = max(
            (
                float(geometry[f.key] or 0)
                for f in forms.GEOMETRY_FIELDS[geometry["type"]]
            ),
            default=0.0,
        )
        body["position"][0] = float(body["position"][0]) + 2.0 * size
        self.bodies.insert(index + 1, body)
        return body

    def remove_body(self, index: int) -> None:
        """Removes a body.

        Args:
            index: Body index.
        """
        del self.bodies[index]

    def set_geometry_type(self, index: int, kind: str) -> None:
        """Replaces a body's geometry by a default one of another type.

        Args:
            index: Body index.
            kind: Geometry type.
        """
        self.bodies[index]["geometry"] = forms.default_geometry(kind)

    def set_naca_code(self, index: int, code: str) -> None:
        """Sets the camber and thickness of a NACA4 body from its code.

        Args:
            index: Body index.
            code: 4-digit code.

        Raises:
            ValueError: If the code is invalid.
        """
        self.bodies[index]["geometry"].update(forms.naca_parameters(code))

    def set_structure(self, index: int, enabled: bool) -> None:
        """Adds a default structure to a body or removes it.

        Args:
            index: Body index.
            enabled: Whether the body gets a structural model.
        """
        body = self.bodies[index]
        if enabled and body.get("structure") is None:
            body["structure"] = forms.default_structure()
        elif not enabled:
            body["structure"] = None

    def set_material(self, index: int, name: str) -> None:
        """Selects a standard material or switches to custom properties.

        Args:
            index: Body index.
            name: Standard material name or ``forms.CUSTOM_MATERIAL``.
        """
        structure = self.bodies[index]["structure"]
        if name == forms.CUSTOM_MATERIAL:
            current = structure["material"]
            custom = {"name": "custom"}
            for f in forms.MATERIAL_FIELDS:
                custom[f.key] = current.get(f.key, f.default)
            structure["material"] = custom
        else:
            structure["material"] = {"name": name}

    @staticmethod
    def material_choice(material: dict[str, Any]) -> str:
        """Tells which material option a material dictionary corresponds to.

        Args:
            material: The material dictionary.

        Returns:
            The standard material name, or ``forms.CUSTOM_MATERIAL``.
        """
        name = material.get("name")
        if name in forms.material_options() and name != forms.CUSTOM_MATERIAL:
            if set(material) == {"name"} or material == get_material(name).to_dict():
                return name
        return forms.CUSTOM_MATERIAL

    def add_support(self, index: int, kind: str = "ClampCircle") -> None:
        """Adds a default support to a body's structure.

        Args:
            index: Body index.
            kind: Support type.
        """
        self.bodies[index]["structure"]["supports"].append(forms.default_support(kind))

    def remove_support(self, index: int, support: int) -> None:
        """Removes a support.

        Args:
            index: Body index.
            support: Support index.
        """
        del self.bodies[index]["structure"]["supports"][support]

    def set_support_type(self, index: int, support: int, kind: str) -> None:
        """Replaces a support by a default one of another type.

        Args:
            index: Body index.
            support: Support index.
            kind: Support type.
        """
        supports = self.bodies[index]["structure"]["supports"]
        supports[support] = forms.default_support(kind)

    @staticmethod
    def support_value(support: dict[str, Any], key: str) -> Any:
        """Reads a support field (``center_x``/``center_y`` map to ``center``).

        Args:
            support: The support dictionary.
            key: Field key from ``forms.SUPPORT_FIELDS``.

        Returns:
            The value or ``None``.
        """
        if key in ("center_x", "center_y"):
            center = support.get("center") or [0.0, 0.0]
            return center[0 if key == "center_x" else 1]
        return support.get(key)

    @staticmethod
    def set_support_value(support: dict[str, Any], key: str, value: Any) -> None:
        """Writes a support field (``center_x``/``center_y`` map to ``center``).

        Args:
            support: The support dictionary, modified in place.
            key: Field key from ``forms.SUPPORT_FIELDS``.
            value: The value.
        """
        if key in ("center_x", "center_y"):
            center = list(support.get("center") or [0.0, 0.0])
            center[0 if key == "center_x" else 1] = value
            support["center"] = center
        else:
            support[key] = value

    # --- fluid --------------------------------------------------------------
    def fluid_choice(self) -> str:
        """Tells which fluid option the draft uses.

        Returns:
            A preset name or ``"custom"``.
        """
        fluid = self.data.get("fluid")
        if isinstance(fluid, str):
            return fluid
        if isinstance(fluid, dict):
            name = fluid.get("preset") or fluid.get("name")
            preset = forms.FLUID_PRESETS.get(name)
            if preset is not None and (
                fluid.get("density", preset.density) == preset.density
                and fluid.get("kinematic_viscosity", preset.kinematic_viscosity)
                == preset.kinematic_viscosity
            ):
                return name
        return "custom"

    def set_fluid(self, choice: str) -> None:
        """Selects a preset fluid or switches to custom properties.

        Args:
            choice: Preset name or ``"custom"``.
        """
        if choice == "custom":
            current = self.data.get("fluid")
            base = (
                forms.FLUID_PRESETS.get(self.fluid_choice())
                or forms.FLUID_PRESETS["air"]
            )
            density = current.get("density") if isinstance(current, dict) else None
            nu = (
                current.get("kinematic_viscosity")
                if isinstance(current, dict)
                else None
            )
            self.data["fluid"] = {
                "name": "custom",
                "density": density or base.density,
                "kinematic_viscosity": nu or base.kinematic_viscosity,
            }
        else:
            preset = forms.FLUID_PRESETS[choice]
            self.data["fluid"] = {
                "name": preset.name,
                "density": preset.density,
                "kinematic_viscosity": preset.kinematic_viscosity,
            }

    # --- validation ---------------------------------------------------------
    def validate(self) -> Validation:
        """Checks the draft and derives the lattice.

        Returns:
            The validation outcome; ``errors`` holds the first problem found.
        """
        try:
            case = CaseSpec.from_dict(_clean(self.data))
        except (ValueError, TypeError, KeyError) as exc:
            return Validation(errors=[_message(exc)])
        try:
            setup = derive(case)
        except (ValueError, TypeError) as exc:
            return Validation(case=case, errors=[_message(exc)])
        return Validation(case=case, setup=setup, warnings=list(setup.warnings))


def _clean(data: dict[str, Any]) -> dict[str, Any]:
    """Drops empty optional run settings so their defaults apply."""
    data = copy.deepcopy(data)
    numerics = data.get("numerics")
    if isinstance(numerics, dict):
        run = numerics.get("run")
        if isinstance(run, dict):
            numerics["run"] = {k: v for k, v in run.items() if v is not None}
            for key in forms.INTEGER_KEYS & set(numerics["run"]):
                value = numerics["run"][key]
                if isinstance(value, float) and value.is_integer():
                    numerics["run"][key] = int(value)
        if isinstance(numerics.get("ibm_iterations"), float):
            numerics["ibm_iterations"] = int(numerics["ibm_iterations"])
    return data


def _message(exc: BaseException) -> str:
    """Formats an exception for the editor."""
    text = str(exc)
    if isinstance(exc, KeyError):
        return f"missing value {text}"
    return text[:1].upper() + text[1:] if text else type(exc).__name__
