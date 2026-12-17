"""Isotropic linear-elastic materials for the FEM solver.

A ``Material`` holds SI properties. A small library of standard engineering
materials is available by name, and custom materials can be built from user
parameters. Both round-trip through ``to_dict``/``from_dict`` so agents and the
MCP interface can select them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

AnalysisMode = Literal["plane_strain", "plane_stress"]


@dataclass(frozen=True)
class Material:
    """An isotropic linear-elastic material in SI units.

    Attributes:
        name: Identifier; the registry key for standard materials.
        youngs_modulus: Young's modulus ``E`` in Pa.
        poisson_ratio: Poisson's ratio ``nu``, in (-1, 0.5).
        density: Mass density in kg/m^3.
        yield_strength: Yield (or design) strength in Pa used for the safety
            factor; ``None`` if not defined.
    """

    name: str
    youngs_modulus: float
    poisson_ratio: float
    density: float
    yield_strength: float | None = None

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If ``E``, the density or the yield strength is not
                positive, or ``nu`` is outside (-1, 0.5).
        """
        if not self.name:
            raise ValueError("name must not be empty")
        if not np.isfinite(self.youngs_modulus) or self.youngs_modulus <= 0:
            raise ValueError("youngs_modulus must be positive")
        if not np.isfinite(self.poisson_ratio) or not -1.0 < self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must be in (-1, 0.5)")
        if not np.isfinite(self.density) or self.density <= 0:
            raise ValueError("density must be positive")
        if self.yield_strength is not None and not (
            np.isfinite(self.yield_strength) and self.yield_strength > 0
        ):
            raise ValueError("yield_strength must be positive or None")

    @classmethod
    def custom(
        cls,
        youngs_modulus: float,
        poisson_ratio: float,
        density: float,
        yield_strength: float | None = None,
        name: str = "custom",
    ) -> Material:
        """Builds a user-defined material.

        Args:
            youngs_modulus: Young's modulus in Pa.
            poisson_ratio: Poisson's ratio in (-1, 0.5).
            density: Mass density in kg/m^3.
            yield_strength: Yield strength in Pa, optional.
            name: Label for the material.

        Returns:
            The validated material.

        Raises:
            ValueError: If a parameter is invalid.
        """
        return cls(name, youngs_modulus, poisson_ratio, density, yield_strength)

    @property
    def shear_modulus(self) -> float:
        """Returns the shear modulus ``E / (2 (1 + nu))`` in Pa."""
        return self.youngs_modulus / (2 * (1 + self.poisson_ratio))

    def elasticity_matrix(self, mode: AnalysisMode = "plane_strain") -> np.ndarray:
        """Builds the 2D constitutive matrix in Voigt notation.

        Stress ``[sxx, syy, sxy]`` = ``D @ [exx, eyy, gxy]`` with the engineering
        shear strain ``gxy = 2 exy``.

        Args:
            mode: ``"plane_strain"`` (long extruded body, the default for a 2D
                flow section) or ``"plane_stress"`` (thin plate).

        Returns:
            The symmetric matrix ``D``, shape (3, 3), in Pa.

        Raises:
            ValueError: If ``mode`` is unknown.
        """
        e, nu = self.youngs_modulus, self.poisson_ratio
        if mode == "plane_stress":
            c = e / (1 - nu**2)
            return c * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
        if mode == "plane_strain":
            c = e / ((1 + nu) * (1 - 2 * nu))
            return c * np.array(
                [[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, (1 - 2 * nu) / 2]]
            )
        raise ValueError(f"unknown analysis mode {mode!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialises the material for agents and the MCP interface.

        Returns:
            All properties as a plain dictionary.
        """
        return asdict(self)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> Material:
        """Builds a material from a name or from full parameters.

        Args:
            data: Either ``{"name": <standard material>}`` or the full
                ``to_dict`` parameters of a (custom) material.

        Returns:
            The material.

        Raises:
            ValueError: If the name is unknown and no full parameters are given,
                or a parameter is invalid.
        """
        params = dict(data)
        if set(params) == {"name"}:
            return get_material(params["name"])
        try:
            return Material(**params)
        except TypeError as exc:
            raise ValueError(f"invalid material parameters: {exc}") from exc


# Typical room-temperature handbook values (E, nu, rho, yield/tensile strength).
STANDARD_MATERIALS: dict[str, Material] = {
    m.name: m
    for m in (
        Material("structural_steel_s235", 210e9, 0.30, 7850.0, 235e6),
        Material("stainless_steel_304", 193e9, 0.29, 8000.0, 215e6),
        Material("aluminium_6061_t6", 68.9e9, 0.33, 2700.0, 276e6),
        Material("titanium_ti6al4v", 113.8e9, 0.342, 4430.0, 880e6),
        Material("copper_c11000", 117e9, 0.34, 8940.0, 70e6),
        Material("pla", 3.5e9, 0.36, 1240.0, 50e6),
        Material("abs", 2.2e9, 0.35, 1040.0, 40e6),
        # nearly incompressible: expect some volumetric locking in plane strain
        Material("natural_rubber", 2.0e6, 0.49, 920.0, None),
    )
}


def get_material(name: str) -> Material:
    """Looks up a standard material.

    Args:
        name: Registry key, e.g. ``"aluminium_6061_t6"`` (case-insensitive).

    Returns:
        The material.

    Raises:
        ValueError: If the name is unknown.
    """
    if not isinstance(name, str):
        raise ValueError(f"material name must be a string, got {name!r}")
    key = name.strip().lower()
    if key not in STANDARD_MATERIALS:
        known = ", ".join(sorted(STANDARD_MATERIALS))
        raise ValueError(f"unknown material {name!r}; choose one of: {known}")
    return STANDARD_MATERIALS[key]


def list_materials() -> list[dict[str, Any]]:
    """Lists the standard materials.

    Returns:
        ``to_dict`` output of every standard material, sorted by name.
    """
    return [STANDARD_MATERIALS[k].to_dict() for k in sorted(STANDARD_MATERIALS)]
