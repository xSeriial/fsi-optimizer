"""Linear-elastic static FEM solver on T6 meshes.

``FEMSolver`` assembles the sparse stiffness (and, lazily, the consistent mass)
matrix of a ``TriMesh6`` for a ``Material`` in plane strain or plane stress and
solves ``K u = f`` with the supported DOFs eliminated. The LU factorisation is
cached per support set, so repeated solves with new loads (coupling or
optimisation loops) only cost a back-substitution.

All quantities are SI: m, N (per unit depth for plane strain with unit
thickness), Pa.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from src.physics.fem.elements import (
    element_mass,
    element_stiffness,
    equivalent_strain,
    nodal_strains,
    von_mises,
)
from src.physics.fem.loads import boundary_interpolation, surface_loads
from src.physics.fem.materials import AnalysisMode, Material
from src.physics.fem.mesh import TriMesh6
from src.physics.fem.supports import Support, fixed_dofs


@dataclass
class FEMResult:
    """Static solution with derived quantities.

    Attributes:
        mesh: The mesh that was solved.
        material: The material.
        mode: ``"plane_strain"`` or ``"plane_stress"``.
        displacement: Nodal displacement in m, shape (n, 2).
        stress: Nodal-averaged stress ``[sxx, syy, sxy]`` in Pa, shape (n, 3).
        von_mises: Nodal von Mises stress in Pa, shape (n,).
        load: Global load vector in N, shape (2 n,).
        reaction: Global support reactions in N, shape (2 n,); zero at free
            DOFs.
        strain: Nodal-averaged strain ``[exx, eyy, gxy]`` (engineering shear),
            shape (n, 3).
    """

    mesh: TriMesh6
    material: Material
    mode: AnalysisMode
    displacement: np.ndarray
    stress: np.ndarray
    von_mises: np.ndarray
    load: np.ndarray
    reaction: np.ndarray = field(repr=False)
    strain: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)), repr=False)

    @property
    def equivalent_strain(self) -> np.ndarray:
        """Returns the nodal von Mises equivalent strain, shape (n,)."""
        return equivalent_strain(
            self.strain, self.material.poisson_ratio, self.mode == "plane_strain"
        )

    @property
    def max_equivalent_strain(self) -> float:
        """Returns the largest nodal equivalent strain."""
        eq = self.equivalent_strain
        return float(eq.max()) if eq.size else 0.0

    @property
    def max_displacement(self) -> float:
        """Returns the largest nodal displacement magnitude in m."""
        return float(np.linalg.norm(self.displacement, axis=1).max())

    @property
    def max_von_mises(self) -> float:
        """Returns the largest nodal von Mises stress in Pa."""
        return float(self.von_mises.max())

    @property
    def safety_factor(self) -> float | None:
        """Returns yield strength over peak von Mises stress.

        ``None`` if the material has no yield strength, ``inf`` if unloaded.
        """
        if self.material.yield_strength is None:
            return None
        peak = self.max_von_mises
        return float("inf") if peak == 0 else self.material.yield_strength / peak

    @property
    def compliance(self) -> float:
        """Returns the compliance ``f . u`` in J (per unit depth)."""
        return float(self.load @ self.displacement.ravel())

    def displacement_at(self, points: np.ndarray) -> np.ndarray:
        """Interpolates the displacement at points on the outline.

        Used to move IBM markers with the deforming body (two-way coupling).

        Args:
            points: Positions in m (body frame), shape (p, 2).

        Returns:
            Displacements in m, shape (p, 2).
        """
        nodes, w = boundary_interpolation(self.mesh, points)
        return np.einsum("pk,pkc->pc", w, self.displacement[nodes])

    def to_dict(self) -> dict[str, Any]:
        """Summarises the result for agents and the MCP interface.

        Returns:
            Scalar key figures in SI units.
        """
        return {
            "material": self.material.name,
            "mode": self.mode,
            "max_displacement_m": self.max_displacement,
            "max_von_mises_pa": self.max_von_mises,
            "safety_factor": self.safety_factor,
            "max_equivalent_strain": self.max_equivalent_strain,
            "compliance_j": self.compliance,
            "nodes": self.mesh.n_nodes,
            "elements": len(self.mesh.elements),
        }


class FEMSolver:
    """Static linear-elastic solver for one meshed body.

    Implements the ``StructuralModel`` protocol: surface forces are collected
    with ``apply_surface_forces`` and solved with ``solve``.

    Attributes:
        mesh: The T6 mesh in m.
        material: The material.
        mode: ``"plane_strain"`` or ``"plane_stress"``.
        thickness: Out-of-plane thickness in m (1 m for per-depth results).
        supports: Default supports used by ``solve``.
        last_result: Result of the latest solve, if any.
    """

    def __init__(
        self,
        mesh: TriMesh6,
        material: Material,
        supports: list[Support] | None = None,
        mode: AnalysisMode = "plane_strain",
        thickness: float = 1.0,
    ) -> None:
        """Assembles the stiffness matrix.

        Args:
            mesh: The mesh.
            material: The material.
            supports: Default supports for ``solve``.
            mode: ``"plane_strain"`` or ``"plane_stress"``.
            thickness: Out-of-plane thickness in m.

        Raises:
            ValueError: If ``thickness`` is not positive, ``mode`` is unknown or
                an element is inverted.
        """
        if thickness <= 0:
            raise ValueError("thickness must be positive")
        self.mesh = mesh
        self.material = material
        self.mode: AnalysisMode = mode
        self.thickness = thickness
        self.supports: list[Support] = list(supports or [])
        self.d_matrix = material.elasticity_matrix(mode)
        self._coords = mesh.element_coords()
        dof = np.empty((len(mesh.elements), 12), dtype=np.int64)
        dof[:, 0::2] = 2 * mesh.elements
        dof[:, 1::2] = 2 * mesh.elements + 1
        self._elem_dofs = dof
        self.stiffness = self._assemble(
            element_stiffness(self._coords, self.d_matrix, thickness)
        )
        self._mass: sparse.csr_matrix | None = None
        self._factor_cache: dict[bytes, tuple[np.ndarray, Any]] = {}
        self._pending = np.zeros(mesh.n_dofs)
        self.last_result: FEMResult | None = None

    def _assemble(self, ke: np.ndarray) -> sparse.csr_matrix:
        rows = np.repeat(self._elem_dofs, 12, axis=1).ravel()
        cols = np.tile(self._elem_dofs, (1, 12)).ravel()
        n = self.mesh.n_dofs
        return sparse.coo_matrix((ke.ravel(), (rows, cols)), shape=(n, n)).tocsr()

    @property
    def mass(self) -> sparse.csr_matrix:
        """Returns the consistent mass matrix in kg (assembled on first use)."""
        if self._mass is None:
            self._mass = self._assemble(
                element_mass(self._coords, self.material.density, self.thickness)
            )
        return self._mass

    def _factor(self, supports: list[Support]) -> tuple[np.ndarray, Any]:
        fixed = fixed_dofs(self.mesh, supports)
        key = fixed.tobytes()
        if key not in self._factor_cache:
            free = np.setdiff1d(np.arange(self.mesh.n_dofs), fixed)
            k_ff = self.stiffness[free][:, free].tocsc()
            try:
                lu = splu(k_ff)
            except RuntimeError as exc:
                raise ValueError(f"singular stiffness matrix: {exc}") from exc
            if len(self._factor_cache) >= 8:  # keep memory bounded
                self._factor_cache.pop(next(iter(self._factor_cache)))
            self._factor_cache[key] = (free, lu)
        return self._factor_cache[key]

    def solve_static(
        self, load: np.ndarray, supports: list[Support] | None = None
    ) -> FEMResult:
        """Solves ``K u = f`` with zero displacement at the supports.

        Args:
            load: Global load vector in N, shape (2 n,).
            supports: Supports; the solver defaults if ``None``.

        Returns:
            The result with displacement, stress and reactions.

        Raises:
            ValueError: If the load has the wrong shape or the supports are
                invalid (see ``fixed_dofs``).
        """
        load = np.asarray(load, dtype=float)
        if load.shape != (self.mesh.n_dofs,):
            raise ValueError(f"load must have shape ({self.mesh.n_dofs},)")
        free, lu = self._factor(self.supports if supports is None else supports)
        u = np.zeros(self.mesh.n_dofs)
        u[free] = lu.solve(load[free])
        reaction = self.stiffness @ u - load
        reaction[free] = 0.0
        strain, stress, vm = self._recover(u)
        self.last_result = FEMResult(
            mesh=self.mesh,
            material=self.material,
            mode=self.mode,
            displacement=u.reshape(-1, 2),
            stress=stress,
            von_mises=vm,
            load=load,
            reaction=reaction,
            strain=strain,
        )
        return self.last_result

    def _recover(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Recovers nodal-averaged strain, stress and von Mises stress."""
        eps = nodal_strains(self._coords, u[self._elem_dofs])  # (m, 6, 3)
        n = self.mesh.n_nodes
        idx = self.mesh.elements.ravel()
        count = np.bincount(idx, minlength=n).astype(float)
        strain = np.stack(
            [np.bincount(idx, eps[..., c].ravel(), n) / count for c in range(3)],
            axis=1,
        )
        stress = strain @ self.d_matrix.T  # linear: averaging commutes with D
        vm = von_mises(stress, self.material.poisson_ratio, self.mode == "plane_strain")
        return strain, stress, vm

    def _stresses(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Recovers nodal-averaged stress and von Mises stress."""
        _, stress, vm = self._recover(u)
        return stress, vm

    # --- StructuralModel protocol ----------------------------------------------
    def apply_surface_forces(self, points: np.ndarray, forces: np.ndarray) -> None:
        """Adds point forces on the outline to the pending load.

        Args:
            points: Application points in m (body frame), shape (p, 2).
            forces: Forces in N (body frame), shape (p, 2).
        """
        self._pending += surface_loads(self.mesh, points, forces)

    def clear_loads(self) -> None:
        """Discards the pending load."""
        self._pending = np.zeros(self.mesh.n_dofs)

    def solve(self) -> FEMResult:
        """Solves for the pending load with the default supports.

        Returns:
            The static result; the pending load is kept until ``clear_loads``.
        """
        return self.solve_static(self._pending.copy())

    def surface_displacement(self, points: np.ndarray) -> np.ndarray:
        """Interpolates the latest displacement at outline points.

        Args:
            points: Positions in m (body frame), shape (p, 2).

        Returns:
            Displacements in m, shape (p, 2); zeros before the first solve.
        """
        if self.last_result is None:
            return np.zeros((len(np.atleast_2d(points)), 2))
        return self.last_result.displacement_at(points)

    def step_newmark(self, dt: float, beta: float = 0.25, gamma: float = 0.5) -> None:
        """Advances a transient (Newmark-beta) step; reserved for two-way FSI.

        Args:
            dt: Time step in s.
            beta: Newmark beta parameter.
            gamma: Newmark gamma parameter.

        Raises:
            NotImplementedError: Always; only static analysis is implemented.
        """
        raise NotImplementedError(
            "transient analysis is planned for the two-way coupling"
        )
