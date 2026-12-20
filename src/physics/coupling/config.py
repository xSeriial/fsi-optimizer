"""Configuration of the one-way fluid-structure coupling.

``StructureSpec`` describes the structural model of one body (material,
supports, analysis mode, mesh size); ``CouplingConfig`` describes the run
(physical scale, steady-state detection and the averaging window). Both
round-trip through ``to_dict``/``from_dict`` for agents and the MCP interface.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.physics.fem import Material, Support, UnitScale, support_from_dict
from src.physics.fem.materials import AnalysisMode


@dataclass(frozen=True)
class StructureSpec:
    """Structural model of one immersed body.

    Attributes:
        material: The material (standard or custom).
        supports: Supports in the body frame (lattice cells).
        mode: ``"plane_strain"`` (default, per unit span) or
            ``"plane_stress"``.
        thickness: Out-of-plane thickness in m.
        mesh_h: Target FEM element size in lattice cells.
    """

    material: Material
    supports: tuple[Support, ...]
    mode: AnalysisMode = "plane_strain"
    thickness: float = 1.0
    mesh_h: float = 1.0

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If there is no support, the mode is unknown, or the
                thickness or mesh size is not positive.
        """
        object.__setattr__(self, "supports", tuple(self.supports))
        if not self.supports:
            raise ValueError("at least one support is required")
        if self.mode not in ("plane_strain", "plane_stress"):
            raise ValueError(f"unknown analysis mode {self.mode!r}")
        if self.thickness <= 0 or self.mesh_h <= 0:
            raise ValueError("thickness and mesh_h must be positive")

    def to_dict(self) -> dict[str, Any]:
        """Serialises the spec.

        Returns:
            JSON-compatible dictionary.
        """
        return {
            "material": self.material.to_dict(),
            "supports": [s.to_dict() for s in self.supports],
            "mode": self.mode,
            "thickness": self.thickness,
            "mesh_h": self.mesh_h,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> StructureSpec:
        """Builds a spec from ``to_dict`` output.

        The material may be given by name only, e.g.
        ``{"material": {"name": "aluminium_6061_t6"}, ...}``.

        Args:
            data: The dictionary.

        Returns:
            The spec.

        Raises:
            ValueError: If a key is missing or a value is invalid.
        """
        params = dict(data)
        try:
            material = Material.from_dict(params.pop("material"))
            supports = tuple(support_from_dict(s) for s in params.pop("supports"))
            return StructureSpec(material, supports, **params)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid structure spec: {exc}") from exc


@dataclass(frozen=True)
class CouplingConfig:
    """Run settings of the one-way coupling.

    The fluid runs in chunks until the force coefficients of all coupled bodies
    are steady (the criterion of ``benchmarks.airfoil.run_case``) or
    ``max_steps`` is reached. It then continues for ``average_steps`` steps,
    sampling the marker loads every ``sample_every`` steps; every
    ``snapshot_every`` steps a sample is also kept as a snapshot for the peak
    stress.

    Attributes:
        scale: Lattice-to-SI scale.
        max_steps: Cap on the spin-up steps.
        chunk: Steps between force-coefficient samples during spin-up.
        window: Steps per averaging window of the steady-state test.
        rtol: Steady-state tolerance.
        average_steps: Steps of the load-averaging window.
        sample_every: Steps between load samples in the averaging window.
        snapshot_every: Steps between snapshots; a multiple of
            ``sample_every``.
    """

    scale: UnitScale
    max_steps: int = 30000
    chunk: int = 100
    window: int = 1000
    rtol: float = 2e-3
    average_steps: int = 2000
    sample_every: int = 10
    snapshot_every: int = 200

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If a step count is inconsistent or ``rtol`` is not
                positive.
        """
        if self.chunk <= 0 or self.window < self.chunk or self.max_steps < 0:
            raise ValueError("need chunk > 0, window >= chunk and max_steps >= 0")
        if self.rtol <= 0:
            raise ValueError("rtol must be positive")
        if self.sample_every <= 0 or self.average_steps < self.sample_every:
            raise ValueError("need sample_every > 0 and average_steps >= it")
        if self.average_steps % self.sample_every:
            raise ValueError("average_steps must be a multiple of sample_every")
        if self.snapshot_every <= 0 or self.snapshot_every % self.sample_every:
            raise ValueError("snapshot_every must be a multiple of sample_every")

    def to_dict(self) -> dict[str, Any]:
        """Serialises the config.

        Returns:
            JSON-compatible dictionary.
        """
        return asdict(self)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> CouplingConfig:
        """Builds a config from ``to_dict`` output.

        Args:
            data: The dictionary; ``scale`` holds the ``UnitScale`` fields.

        Returns:
            The config.

        Raises:
            ValueError: If a key is missing or a value is invalid.
        """
        params = dict(data)
        try:
            scale = UnitScale(**params.pop("scale"))
            return CouplingConfig(scale, **params)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid coupling config: {exc}") from exc
