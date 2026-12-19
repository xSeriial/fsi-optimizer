"""One-way coupling of the LBM-IBM fluid solver to the FEM structure.

``OneWayCoupler`` attaches a structural model to bodies of an
``LBMIBMSolver``, runs the fluid to a steady state, averages the marker loads
over a window (keeping snapshots for the peak stress) and solves the structure.
The structure never feeds back into the fluid.

For two-way coupling the same building block, ``transfer``, will be called
every coupling step and followed by moving the markers with
``StructuralModel.surface_displacement``; that needs deformable immersed bodies
and a transient structure and is not part of this module yet.
"""

from __future__ import annotations

import warnings

import numpy as np
from tqdm import tqdm

from src.physics.coupling.config import CouplingConfig, StructureSpec
from src.physics.coupling.events import Phase, ProgressCallback, ProgressEvent
from src.physics.coupling.monitor import SteadyStateMonitor
from src.physics.coupling.result import BodyCouplingResult, CouplingResult
from src.physics.coupling.transfer import ForceAccumulator, body_loads
from src.physics.fem import FEMResult, FEMSolver, fixed_dofs, mesh_geometry
from src.physics.lbm.solver import LBMIBMSolver


class OneWayCoupler:
    """Couples an LBM-IBM simulation one-way to FEM models of its bodies.

    Attributes:
        sim: The fluid solver; bodies must already be placed.
        config: Run settings and the physical scale.
        structures: FEM solvers by body id.
        specs: Structural specs by body id.
    """

    def __init__(self, sim: LBMIBMSolver, config: CouplingConfig) -> None:
        """Binds the coupler to a fluid solver.

        Args:
            sim: The fluid solver.
            config: Run settings and the physical scale.
        """
        self.sim = sim
        self.config = config
        self.structures: dict[int, FEMSolver] = {}
        self.specs: dict[int, StructureSpec] = {}
        self._points: dict[int, np.ndarray] = {}

    def attach(self, body_id: int, spec: StructureSpec) -> FEMSolver:
        """Meshes a body and builds its structural model.

        Args:
            body_id: Id returned by ``LBMIBMSolver.add_body``.
            spec: Material, supports and mesh settings.

        Returns:
            The FEM solver of the body.

        Raises:
            KeyError: If ``body_id`` is unknown.
            ValueError: If meshing fails or the supports are invalid for the
                mesh.
        """
        body = self.sim.bodies[body_id]
        mesh = mesh_geometry(body.placed.geometry, spec.mesh_h, dx=self.config.scale.dx)
        fixed_dofs(mesh, list(spec.supports))  # fail fast on bad supports
        solver = FEMSolver(
            mesh, spec.material, list(spec.supports), spec.mode, spec.thickness
        )
        self.structures[body_id] = solver
        self.specs[body_id] = spec
        # rigid bodies: the marker positions in the body frame never change
        self._points[body_id] = body_loads(body, self.config.scale)[0]
        return solver

    def loads(self, body_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns the current structural loads of a body.

        Args:
            body_id: Id of an attached body.

        Returns:
            ``(points, forces)`` in the body frame: m and N for the model
            thickness (N/m times ``spec.thickness``).

        Raises:
            KeyError: If the body is not attached.
            FloatingPointError: If a load is not finite.
        """
        thickness = self.specs[body_id].thickness
        points, forces = body_loads(self.sim.bodies[body_id], self.config.scale)
        if not np.isfinite(forces).all():
            raise FloatingPointError(
                f"non-finite load on body {body_id} at step {self.sim.step_count}"
            )
        return points, forces * thickness

    def _solve(self, body_id: int, forces: np.ndarray) -> FEMResult:
        solver = self.structures[body_id]
        solver.clear_loads()
        solver.apply_surface_forces(self._points[body_id], forces)
        return solver.solve()

    def transfer(self, body_id: int) -> FEMResult:
        """Transfers the instantaneous fluid loads and solves the structure.

        Args:
            body_id: Id of an attached body.

        Returns:
            The static structural result for the current loads.

        Raises:
            KeyError: If the body is not attached.
            FloatingPointError: If a load is not finite.
        """
        _, forces = self.loads(body_id)
        return self._solve(body_id, forces)

    def run(
        self,
        progress: bool = False,
        on_progress: ProgressCallback | None = None,
        field_every: int = 10,
    ) -> CouplingResult:
        """Runs spin-up, load averaging and the structural solves.

        Args:
            progress: Whether to show progress bars.
            on_progress: Optional callback receiving a ``ProgressEvent`` after
                every spin-up chunk and averaging sample, before the structural
                solves and at the end.
            field_every: Attach the velocity field to every ``field_every``-th
                event (0: never). The final event always carries the result.

        Returns:
            The coupled result.

        Raises:
            ValueError: If no body is attached or ``field_every`` is negative.
            FloatingPointError: If a force becomes non-finite.
        """
        if not self.structures:
            raise ValueError("attach at least one body before run()")
        if field_every < 0:
            raise ValueError("field_every must be >= 0")
        cfg, sim, ids = self.config, self.sim, list(self.structures)
        count = 0

        def emit(
            phase: Phase,
            coeffs: dict,
            converged: bool,
            u: np.ndarray | None = None,
            result: CouplingResult | None = None,
        ) -> None:
            nonlocal count
            if on_progress is None:
                return
            with_field = field_every > 0 and count % field_every == 0
            if with_field and u is None:
                u = sim.macroscopic()[1]
            event = ProgressEvent(
                phase=phase,
                step=sim.step_count,
                coefficients=coeffs,
                converged=converged,
                index=count,
                u=u if with_field else None,
                result=result,
            )
            on_progress(event)
            count += 1

        # 1) spin-up until steady
        monitor = SteadyStateMonitor(cfg.window, cfg.chunk, cfg.rtol)
        start, converged = sim.step_count, False
        bar = tqdm(total=cfg.max_steps, desc="spin-up", disable=not progress)
        while sim.step_count - start + cfg.chunk <= cfg.max_steps and not converged:
            sim.run(cfg.chunk)
            bar.update(cfg.chunk)
            coeffs = {i: sim.force_coefficients(i) for i in ids}
            converged = monitor.update(sim.step_count, coeffs)
            emit("spin_up", coeffs, converged)
        bar.close()
        spin_up = sim.step_count
        if not converged:
            warnings.warn(
                f"flow not steady after {spin_up - start} spin-up steps; "
                "averaging anyway (see CouplingResult.converged)",
                RuntimeWarning,
                stacklevel=2,
            )

        # 2) averaging window with snapshots
        acc = {i: ForceAccumulator() for i in ids}
        coeff_sum = {i: np.zeros(2) for i in ids}
        snaps: dict[int, list[tuple[int, np.ndarray]]] = {i: [] for i in ids}
        u_sum = np.zeros((2, sim.nx, sim.ny))
        n_samples = cfg.average_steps // cfg.sample_every
        for _ in tqdm(range(n_samples), desc="averaging", disable=not progress):
            sim.run(cfg.sample_every)
            u_now = sim.macroscopic()[1]
            u_sum += u_now
            snapshot = (sim.step_count - spin_up) % cfg.snapshot_every == 0
            coeffs = {}
            for i in ids:
                _, forces = self.loads(i)
                acc[i].add(forces)
                coeffs[i] = sim.force_coefficients(i)
                coeff_sum[i] += coeffs[i]
                if snapshot:
                    snaps[i].append((sim.step_count, forces))
            emit("averaging", coeffs, converged, u_now)

        # 3) structural solves
        final = {i: sim.force_coefficients(i) for i in ids}
        emit("structure", final, converged)
        rho, u = sim.macroscopic()
        result = CouplingResult(
            config=cfg.to_dict(),
            lbm=self._lbm_params(),
            steps=sim.step_count,
            spin_up_steps=spin_up - start,
            converged=converged,
            monitor=monitor.to_dict(),
            rho=rho,
            u=u,
            u_mean=u_sum / n_samples,
            solid_mask=sim.solid_mask(),
        )
        for i in ids:
            cd, cl = coeff_sum[i] / n_samples
            result.bodies[i] = self._body_result(i, acc[i].mean(), snaps[i], cd, cl)
        emit("done", final, converged, u, result)
        return result

    def _body_result(
        self,
        body_id: int,
        mean_forces: np.ndarray,
        snapshots: list[tuple[int, np.ndarray]],
        cd: float,
        cl: float,
    ) -> BodyCouplingResult:
        """Solves the mean and snapshot loads and collects the body result."""
        mean = self._solve(body_id, mean_forces)
        vm_env = mean.von_mises.copy()
        eps_env = mean.equivalent_strain.copy()
        u_env = np.linalg.norm(mean.displacement, axis=1)
        snap_rows = []
        for step, forces in snapshots:
            r = self._solve(body_id, forces)
            vm_env = np.maximum(vm_env, r.von_mises)
            eps_env = np.maximum(eps_env, r.equivalent_strain)
            u_env = np.maximum(u_env, np.linalg.norm(r.displacement, axis=1))
            snap_rows.append(
                {
                    "step": step,
                    "max_von_mises_pa": r.max_von_mises,
                    "max_displacement_m": r.max_displacement,
                    "max_equivalent_strain": r.max_equivalent_strain,
                    "safety_factor": r.safety_factor,
                }
            )
        yield_strength = self.specs[body_id].material.yield_strength
        peak_vm = float(vm_env.max())
        body = self.sim.bodies[body_id]
        points = self._points[body_id]
        mesh = mean.mesh
        return BodyCouplingResult(
            body_id=body_id,
            geometry=body.placed.geometry.to_dict(),
            position=body.placed.position,
            angle=float(body.placed.angle),
            spec=self.specs[body_id].to_dict(),
            cd=float(cd),
            cl=float(cl),
            force_mean=mean_forces.sum(axis=0),
            mean_summary=mean.to_dict(),
            peak={
                "max_von_mises_pa": peak_vm,
                "max_displacement_m": float(u_env.max()),
                "max_equivalent_strain": float(eps_env.max()),
                "min_safety_factor": (
                    None
                    if yield_strength is None
                    else (float("inf") if peak_vm == 0 else yield_strength / peak_vm)
                ),
            },
            snapshots=snap_rows,
            marker_points=points,
            marker_loads=mean_forces,
            nodes=mesh.nodes,
            elements=mesh.elements,
            boundary_edges=mesh.boundary_edges,
            displacement=mean.displacement,
            stress=mean.stress,
            von_mises=mean.von_mises,
            von_mises_envelope=vm_env,
            displacement_envelope=u_env,
            strain=mean.strain,
            strain_envelope=eps_env,
            snapshot_steps=np.array([s for s, _ in snapshots], dtype=np.int64),
            snapshot_loads=(
                np.stack([f for _, f in snapshots])
                if snapshots
                else np.zeros((0, *mean_forces.shape))
            ),
        )

    def _lbm_params(self) -> dict[str, float | int]:
        """Collects the fluid parameters and their physical equivalents."""
        sim, scale = self.sim, self.config.scale
        return {
            "nx": sim.nx,
            "ny": sim.ny,
            "re": sim.re,
            "u_inf": sim.u_inf,
            "l_ref": sim.l_ref,
            "tau": sim.tau,
            "nu": sim.nu,
            "nu_phys": float(scale.viscosity(sim.nu)),
            "dx": scale.dx,
            "dt": scale.dt,
        }
