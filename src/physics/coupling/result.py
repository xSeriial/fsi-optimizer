"""Serializable results of a coupled run: the data contract for visualization.

A saved result is a directory with

* ``summary.json``: ``schema_version``, the run configuration, LBM
  parameters, convergence history and per-body scalar results (JSON-safe:
  non-finite numbers are stored as ``null``; a ``null`` safety factor means
  "unbounded" if ``spec.material.yield_strength`` is set, else "undefined");
* ``fields.npz``: the lattice fields ``rho`` (nx, ny), ``u`` and ``u_mean``
  (2, nx, ny), ``solid_mask`` (nx, ny) and, per body ``<id>``, arrays named
  ``body<id>.<name>`` (see ``BodyCouplingResult.ARRAYS``).

Lattice fields are in lattice units, indexed ``[x, y]``; body arrays are SI in
the body frame (m, N/m, Pa). ``CouplingResult.load`` restores a saved result.

Schema history: version 2 added the body arrays ``strain`` and
``strain_envelope`` and the ``max_equivalent_strain`` summary keys. Version 1
files still load: their strain is derived from the stored stress, their strain
envelope falls back to the equivalent strain of the mean load (a lower bound),
and the per-snapshot ``max_equivalent_strain`` is ``None``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

SCHEMA_VERSION = 3  # 3: ClampHalfPlane supports (wall-anchored bodies)
SUPPORTED_SCHEMAS = (1, 2, 3)


def _json_safe(value: Any) -> Any:
    """Replaces non-finite floats by ``None`` and numpy scalars by Python ones."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@dataclass
class BodyCouplingResult:
    """Structural result of one coupled body.

    Attributes:
        body_id: Id of the body in the LBM solver.
        geometry: ``Geometry.to_dict`` of the body.
        position: Lattice position of the body reference point.
        angle: Placement angle in radians (counter-clockwise).
        spec: ``StructureSpec.to_dict`` of the structural model.
        cd: Mean drag coefficient over the averaging window.
        cl: Mean lift coefficient over the averaging window.
        force_mean: Mean hydrodynamic force in N (per unit span times the
            model thickness), body frame, shape (2,).
        mean_summary: ``FEMResult.to_dict`` of the mean-load solution.
        peak: Peak values over the snapshots and the mean solution:
            ``max_von_mises_pa``, ``max_displacement_m``,
            ``max_equivalent_strain`` and ``min_safety_factor``.
        snapshots: Per snapshot ``step``, ``max_von_mises_pa``,
            ``max_displacement_m``, ``max_equivalent_strain`` and
            ``safety_factor``.
        marker_points: Marker positions in m, body frame, shape (p, 2).
        marker_loads: Mean marker loads in N (as ``force_mean``), body frame,
            shape (p, 2).
        nodes: FEM node coordinates in m, shape (n, 2).
        elements: T6 connectivity, shape (m, 6).
        boundary_edges: Outline edges ``(a, b, mid)``, shape (k, 3).
        displacement: Mean-load displacement in m, shape (n, 2).
        stress: Mean-load stress ``[sxx, syy, sxy]`` in Pa, shape (n, 3).
        von_mises: Mean-load von Mises stress in Pa, shape (n,).
        von_mises_envelope: Nodal maximum over mean and snapshots, shape (n,).
        displacement_envelope: Nodal maximum displacement magnitude over mean
            and snapshots in m, shape (n,).
        snapshot_steps: Step of every snapshot, shape (s,).
        snapshot_loads: Marker loads of every snapshot, shape (s, p, 2).
        strain: Mean-load strain ``[exx, eyy, gxy]`` (engineering shear),
            shape (n, 3).
        strain_envelope: Nodal maximum equivalent strain over mean and
            snapshots, shape (n,).
    """

    ARRAYS: ClassVar[tuple[str, ...]] = (
        "force_mean",
        "marker_points",
        "marker_loads",
        "nodes",
        "elements",
        "boundary_edges",
        "displacement",
        "stress",
        "von_mises",
        "von_mises_envelope",
        "displacement_envelope",
        "snapshot_steps",
        "snapshot_loads",
        "strain",
        "strain_envelope",
    )

    body_id: int
    geometry: dict[str, Any]
    position: tuple[float, float]
    angle: float
    spec: dict[str, Any]
    cd: float
    cl: float
    force_mean: np.ndarray
    mean_summary: dict[str, Any]
    peak: dict[str, Any]
    snapshots: list[dict[str, Any]]
    marker_points: np.ndarray
    marker_loads: np.ndarray
    nodes: np.ndarray
    elements: np.ndarray
    boundary_edges: np.ndarray
    displacement: np.ndarray
    stress: np.ndarray
    von_mises: np.ndarray
    von_mises_envelope: np.ndarray
    displacement_envelope: np.ndarray
    snapshot_steps: np.ndarray
    snapshot_loads: np.ndarray
    strain: np.ndarray
    strain_envelope: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        """Summarises the scalar results.

        Returns:
            JSON-safe dictionary without the large arrays.
        """
        return _json_safe(
            {
                "body_id": self.body_id,
                "geometry": self.geometry,
                "position": list(self.position),
                "angle": self.angle,
                "spec": self.spec,
                "cd": self.cd,
                "cl": self.cl,
                "force_mean_n": self.force_mean.tolist(),
                "mean": self.mean_summary,
                "peak": self.peak,
                "snapshots": self.snapshots,
            }
        )


@dataclass
class CouplingResult:
    """Result of a one-way coupled run.

    Attributes:
        config: ``CouplingConfig.to_dict`` of the run.
        lbm: LBM parameters (``nx``, ``ny``, ``re``, ``u_inf``, ``tau``,
            ``nu``) and the implied physical viscosity ``nu_phys`` in m^2/s.
        steps: Total LBM steps.
        spin_up_steps: Steps before the averaging window started.
        converged: Whether the steady-state test passed before averaging.
        monitor: ``SteadyStateMonitor.to_dict`` of the spin-up.
        rho: Final density, shape (nx, ny).
        u: Final velocity, shape (2, nx, ny).
        u_mean: Velocity averaged over the window, shape (2, nx, ny).
        solid_mask: Lattice nodes inside any body, shape (nx, ny).
        bodies: Structural results by body id.
        schema_version: Version of this data contract.
    """

    config: dict[str, Any]
    lbm: dict[str, Any]
    steps: int
    spin_up_steps: int
    converged: bool
    monitor: dict[str, Any]
    rho: np.ndarray
    u: np.ndarray
    u_mean: np.ndarray
    solid_mask: np.ndarray
    bodies: dict[int, BodyCouplingResult] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self, history: bool = False) -> dict[str, Any]:
        """Summarises the run for agents and the MCP interface.

        Args:
            history: Whether to include the spin-up Cd/Cl history.

        Returns:
            JSON-safe dictionary without the lattice fields.
        """
        data = {
            "schema_version": self.schema_version,
            "config": self.config,
            "lbm": self.lbm,
            "steps": self.steps,
            "spin_up_steps": self.spin_up_steps,
            "converged": self.converged,
            "bodies": [b.to_dict() for b in self.bodies.values()],
        }
        if history:
            data["monitor"] = self.monitor
        return _json_safe(data)

    def save(self, directory: str | Path) -> Path:
        """Writes ``summary.json`` and ``fields.npz``.

        Args:
            directory: Output directory; created if missing.

        Returns:
            The directory path.
        """
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(
            json.dumps(self.to_dict(history=True), indent=2, allow_nan=False)
        )
        arrays = {
            "rho": self.rho,
            "u": self.u,
            "u_mean": self.u_mean,
            "solid_mask": self.solid_mask,
        }
        for body_id, body in self.bodies.items():
            for name in BodyCouplingResult.ARRAYS:
                arrays[f"body{body_id}.{name}"] = getattr(body, name)
        np.savez_compressed(out / "fields.npz", **arrays)
        return out

    @classmethod
    def load(cls, directory: str | Path) -> CouplingResult:
        """Reads a result written by ``save``.

        Args:
            directory: The result directory.

        Returns:
            The restored result (non-finite scalars come back as ``None``).

        Raises:
            ValueError: If the schema version is not supported.
        """
        src = Path(directory)
        summary = json.loads((src / "summary.json").read_text())
        if summary.get("schema_version") not in SUPPORTED_SCHEMAS:
            raise ValueError(
                f"unsupported schema_version {summary.get('schema_version')!r}"
            )
        with np.load(src / "fields.npz") as npz:
            arrays = {k: npz[k] for k in npz.files}
        bodies = {}
        for b in summary["bodies"]:
            i = int(b["body_id"])
            if summary["schema_version"] == 1:
                _upgrade_v1_body(arrays, i, b["spec"])
                # backfill the v2 summary keys (snapshot values are unknown)
                b["peak"]["max_equivalent_strain"] = float(
                    arrays[f"body{i}.strain_envelope"].max(initial=0.0)
                )
                for row in b["snapshots"]:
                    row.setdefault("max_equivalent_strain", None)
            bodies[i] = BodyCouplingResult(
                body_id=i,
                geometry=b["geometry"],
                position=tuple(b["position"]),
                angle=b["angle"],
                spec=b["spec"],
                cd=b["cd"],
                cl=b["cl"],
                mean_summary=b["mean"],
                peak=b["peak"],
                snapshots=b["snapshots"],
                **{n: arrays[f"body{i}.{n}"] for n in BodyCouplingResult.ARRAYS},
            )
        return cls(
            config=summary["config"],
            lbm=summary["lbm"],
            steps=summary["steps"],
            spin_up_steps=summary["spin_up_steps"],
            converged=summary["converged"],
            monitor=summary.get("monitor", {}),
            rho=arrays["rho"],
            u=arrays["u"],
            u_mean=arrays["u_mean"],
            solid_mask=arrays["solid_mask"],
            bodies=bodies,
            schema_version=SCHEMA_VERSION,
        )


def _upgrade_v1_body(arrays: dict[str, np.ndarray], i: int, spec: dict) -> None:
    """Derives the strain arrays that schema version 1 did not store.

    Args:
        arrays: The loaded NPZ arrays; updated in place.
        i: Body id.
        spec: ``StructureSpec.to_dict`` of the body.
    """
    from src.physics.fem import Material
    from src.physics.fem.elements import equivalent_strain

    material = Material.from_dict(spec["material"])
    mode = spec.get("mode", "plane_strain")
    d_inv = np.linalg.inv(material.elasticity_matrix(mode))
    strain = arrays[f"body{i}.stress"] @ d_inv.T
    arrays[f"body{i}.strain"] = strain
    arrays[f"body{i}.strain_envelope"] = equivalent_strain(
        strain, material.poisson_ratio, mode == "plane_strain"
    )
