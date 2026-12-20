"""2D D2Q9 lattice Boltzmann channel solver with immersed-boundary bodies.

``LBMSolver`` runs a channel flow with any number of parametric bodies
(``src.geometry``) placed in the fluid.

* Fluid: D2Q9 BGK lattice Boltzmann with Guo forcing (lattice units, dx=dt=1).
* Bodies: Lagrangian marker points enforcing no-slip through the
  multi-direct-forcing immersed boundary method (Uhlmann 2005 / Luo et al.),
  using Peskin's 4-point regularised delta function for interpolation and
  force spreading (``ibm``).
* Boundaries: selectable walls, inlet profile and outlet (``boundaries``); the
  defaults are a uniform equilibrium inlet, a zero-gradient outlet and
  free-slip (specular) top and bottom walls.

Arrays are indexed ``[x, y]`` (populations ``[q, x, y]``). The hot loops
(moments, collision, streaming, interpolation, spreading and multi-direct
forcing) are numba kernels in ``kernels``; this module holds the set-up,
time stepping and force diagnostics.
"""

from __future__ import annotations

import numpy as np
from tqdm import tqdm

from src.geometry import Geometry, MarkerSet
from src.physics.lbm import boundaries, kernels
from src.physics.lbm.boundaries import InletProfile, OutletType, WallType
from src.physics.lbm.ibm import ImmersedBody, check_no_overlap
from src.physics.lbm.lattice import CS2, equilibrium


class LBMSolver:
    """Channel flow past one or more immersed bodies, LBM + immersed boundary.

    All quantities are in lattice units. ``re`` fixes the viscosity through
    ``nu = u_inf * l_ref / re``. Bodies are added with ``add_body`` and are
    identified by an integer id.

    Attributes:
        top: Boundary type of the top wall (``y = ny - 1``).
        bottom: Boundary type of the bottom wall (``y = 0``).
        inlet_profile: ``"uniform"`` or ``"parabolic"`` inlet velocity.
        outlet: ``"zero_gradient"`` or ``"pressure"``.
        nx: Lattice nodes in x.
        ny: Lattice nodes in y.
        re: Reynolds number based on ``l_ref`` and ``u_inf``.
        l_ref: Reference length that fixes the viscosity.
        u_inf: Free-stream velocity (keep well below 0.577 for low Mach).
        ibm_iterations: Number of multi-direct-forcing iterations per step.
        marker_spacing: Target arc-length spacing of the markers in lattice
            units.
        regularization: Tikhonov weight of the marker volume calibration.
        nu: Kinematic viscosity (derived).
        tau: BGK relaxation time (derived).
        bodies: Immersed bodies by id.
        f: Particle populations, shape (9, nx, ny).
        post_collision: Post-collision populations of the latest step.
        step_count: Number of steps taken so far.
    """

    def __init__(
        self,
        nx: int = 256,
        ny: int = 128,
        re: float = 40.0,
        u_inf: float = 0.05,
        l_ref: float = 20.0,
        ibm_iterations: int = 3,
        marker_spacing: float = 1.0,
        regularization: float = 0.01,
        *,
        top: WallType = "free_slip",
        bottom: WallType = "free_slip",
        inlet_profile: InletProfile = "uniform",
        outlet: OutletType | None = None,
    ) -> None:
        """Derives viscosity and tau and initialises the flow at the inlet profile.

        Args:
            nx: Lattice nodes in x.
            ny: Lattice nodes in y.
            re: Reynolds number based on ``l_ref`` and ``u_inf``.
            u_inf: Free-stream velocity (the mean for a parabolic inlet).
            l_ref: Reference length that fixes the viscosity.
            ibm_iterations: Multi-direct-forcing iterations per step.
            marker_spacing: Target marker arc-length spacing.
            regularization: Tikhonov weight of the marker volume calibration.
            top: Top wall type.
            bottom: Bottom wall type.
            inlet_profile: Inlet velocity profile.
            outlet: Outlet type; ``None`` uses ``boundaries.default_outlet``.

        Raises:
            ValueError: If ``l_ref``, ``re`` or ``marker_spacing`` is not
                positive, ``u_inf`` is outside (0, 0.3) (low-Mach limit), the
                relaxation time is not above 0.5, or the boundary combination
                is invalid (see ``boundaries.resolve``).
        """
        if l_ref <= 0 or re <= 0 or marker_spacing <= 0:
            raise ValueError("l_ref, re and marker_spacing must be positive")
        if not 0 < u_inf < 0.3:
            raise ValueError("u_inf must be in (0, 0.3) to stay in the low-Mach limit")
        self.outlet = boundaries.resolve(top, bottom, inlet_profile, outlet, u_inf)
        self.top, self.bottom, self.inlet_profile = top, bottom, inlet_profile
        self.nx, self.ny, self.re, self.u_inf = nx, ny, re, u_inf
        self.l_ref = l_ref
        self.ibm_iterations = ibm_iterations
        self.marker_spacing = marker_spacing
        self.regularization = regularization
        self.nu = u_inf * l_ref / re
        self.tau = 0.5 + self.nu / CS2
        if self.tau <= 0.5:
            raise ValueError("tau must exceed 0.5")
        self.bodies: dict[int, ImmersedBody] = {}
        self._geometries: dict[int, Geometry] = {}
        self._next_id = 0
        self._packed: tuple | None = None  # () when there are no bodies
        self._force_grid = np.zeros((2, nx, ny))
        self.step_count = 0
        self.reset()

    # --- bodies -------------------------------------------------------------
    def add_body(
        self,
        geometry: Geometry,
        position: tuple[float, float],
        angle: float = 0.0,
        *,
        marker_set: MarkerSet | None = None,
        regularization: float | None = None,
        anchors: tuple[str, ...] = (),
    ) -> int:
        """Places a body in the fluid domain.

        Args:
            geometry: The body shape in its own frame.
            position: Lattice position of the body reference point.
            angle: Counter-clockwise rotation in radians (see
                ``Geometry.placed``).
            marker_set: Optional precomputed world-frame markers that replace the
                resampling of the geometry.
            regularization: Volume calibration weight for this body; defaults to
                the solver's.
            anchors: Walls (``"bottom"``, ``"top"``) the body is fixed to; it
                must touch or reach into each (see ``ImmersedBody``).

        Returns:
            The id of the new body.

        Raises:
            ValueError: If the body is too close to the lattice edge or to
                another body, or an anchor wall is periodic or not reached.

        Note:
            The stored spread force is cleared, so ``macroscopic()`` lacks the
            half-step force correction until the next ``step()``.
        """
        reg = self.regularization if regularization is None else regularization
        self._check_anchors(anchors)
        body = ImmersedBody(
            geometry.placed(position, angle),
            self.nx,
            self.ny,
            self.marker_spacing,
            reg,
            marker_set,
            anchors,
        )
        body_id = self._next_id
        check_no_overlap([*self.bodies.values(), body], ids=[*self.bodies, body_id])
        self._next_id += 1
        self.bodies[body_id] = body
        self._geometries[body_id] = geometry
        self._packed = None
        self._force_grid = np.zeros((2, self.nx, self.ny))
        return body_id

    def move_body(
        self, body_id: int, position: tuple[float, float], angle: float = 0.0
    ) -> None:
        """Re-places an existing body; the fluid state is kept.

        Args:
            body_id: Id returned by ``add_body``.
            position: New lattice position of the reference point.
            angle: New counter-clockwise rotation in radians.

        Raises:
            KeyError: If ``body_id`` is unknown.
            ValueError: If the new placement leaves the lattice or overlaps
                another body; the body then stays where it was.

        Note:
            The stored spread force is cleared, so ``macroscopic()`` lacks the
            half-step force correction until the next ``step()``.
        """
        old = self.bodies[body_id]
        body = ImmersedBody(
            self._geometries[body_id].placed(position, angle),
            self.nx,
            self.ny,
            self.marker_spacing,
            old.regularization,
            anchors=old.anchors,
        )
        others = {i: b for i, b in self.bodies.items() if i != body_id}
        check_no_overlap([*others.values(), body], ids=[*others, body_id])
        self.bodies[body_id] = body
        self._packed = None
        self._force_grid = np.zeros((2, self.nx, self.ny))

    def _check_anchors(self, anchors: tuple[str, ...]) -> None:
        """Rejects anchors on periodic or unknown walls.

        Args:
            anchors: Wall names.

        Raises:
            ValueError: If a wall is unknown or periodic.
        """
        for wall in anchors:
            kind = {"bottom": self.bottom, "top": self.top}.get(wall)
            if kind is None:
                raise ValueError(f"unknown anchor wall {wall!r}")
            if kind == "periodic":
                raise ValueError(f"cannot anchor a body to the periodic {wall} wall")

    def remove_body(self, body_id: int) -> None:
        """Removes a body.

        Args:
            body_id: Id returned by ``add_body``.

        Raises:
            KeyError: If ``body_id`` is unknown.

        Note:
            The stored spread force is cleared, so ``macroscopic()`` lacks the
            half-step force correction until the next ``step()``.
        """
        del self.bodies[body_id]
        del self._geometries[body_id]
        self._packed = None
        self._force_grid = np.zeros((2, self.nx, self.ny))

    def solid_mask(self) -> np.ndarray:
        """Marks the lattice nodes inside any body.

        Returns:
            Boolean array of shape (nx, ny).
        """
        mask = np.zeros((self.nx, self.ny), dtype=bool)
        for body in self.bodies.values():
            mask |= body.solid_mask()
        return mask

    def inlet_velocity(self) -> np.ndarray:
        """Computes the inlet x velocity at each node row.

        Returns:
            Velocity profile, shape (ny,).
        """
        return boundaries.inlet_velocity(self.ny, self.u_inf, self.inlet_profile)

    def boundary_types(self) -> dict[str, str]:
        """Describes the boundary conditions.

        Returns:
            ``{"top", "bottom", "inlet_profile", "outlet"}`` types.
        """
        return {
            "top": self.top,
            "bottom": self.bottom,
            "inlet_profile": self.inlet_profile,
            "outlet": self.outlet,
        }

    def reset(self) -> None:
        """Resets the fluid to the inlet profile everywhere and clears forces."""
        rho = np.ones((self.nx, self.ny))
        u = np.zeros((2, self.nx, self.ny))
        u[0] = self.inlet_velocity()[None, :]
        self.f = equilibrium(rho, u)
        self.post_collision = self.f
        self._force_grid = np.zeros((2, self.nx, self.ny))
        self.step_count = 0
        for body in self.bodies.values():
            body.marker_force[:] = 0.0

    # --- macroscopic fields -------------------------------------------------
    @staticmethod
    def _moments(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return kernels.moments(np.ascontiguousarray(f, dtype=np.float64))

    def macroscopic(self) -> tuple[np.ndarray, np.ndarray]:
        """Computes the macroscopic fields.

        Returns:
            A tuple ``(rho, u)`` with the density of shape (nx, ny) and the
            force-corrected velocity of shape (2, nx, ny).
        """
        rho, mom = self._moments(self.f)
        # the last spread force gives the half-step velocity correction
        return rho, mom / rho + 0.5 * self._force_grid / rho

    # --- immersed boundary --------------------------------------------------
    def _pack(self) -> tuple:
        """Concatenates the stencils of all bodies for the kernels.

        Returns:
            ``(ix, iy, w, vol, slices)`` where ``slices`` maps each body id to
            its marker range, or an empty tuple if there are no bodies.
        """
        if self._packed is None:
            if not self.bodies:
                self._packed = ()
            else:
                ids = list(self.bodies)
                parts = [self.bodies[i] for i in ids]
                ix = np.concatenate([b.stencil[0] for b in parts])
                iy = np.concatenate([b.stencil[1] for b in parts])
                w = np.concatenate([b.stencil[2] for b in parts])
                vol = np.concatenate([b.marker_volume for b in parts])
                ends = np.cumsum([len(b.markers) for b in parts])
                slices = {
                    i: slice(int(e - len(b.markers)), int(e))
                    for i, b, e in zip(ids, parts, ends, strict=True)
                }
                self._packed = (ix, iy, w, vol, slices)
        return self._packed

    def _ibm_force(self, rho: np.ndarray, u_star: np.ndarray) -> np.ndarray:
        """Applies multi-direct forcing to enforce no-slip at all markers.

        Args:
            rho: Density field, shape (nx, ny).
            u_star: Uncorrected velocity field, shape (2, nx, ny).

        Returns:
            Lattice force density on the fluid, shape (2, nx, ny).
        """
        packed = self._pack()
        if not packed:
            return np.zeros((2, self.nx, self.ny))
        ix, iy, w, vol, slices = packed
        # Target: stationary bodies (no-slip). dt = 1, force density = rho * a.
        force, marker_force = kernels.multi_direct_forcing(
            np.ascontiguousarray(rho, dtype=np.float64),
            np.ascontiguousarray(u_star, dtype=np.float64),
            ix,
            iy,
            w,
            vol,
            self.ibm_iterations,
        )
        for i, sl in slices.items():
            self.bodies[i].marker_force = marker_force[sl]
        return force

    # --- time stepping ------------------------------------------------------
    def collide(self, f: np.ndarray, force: np.ndarray | None = None) -> np.ndarray:
        """Applies BGK collision with Guo forcing.

        Args:
            f: Populations, shape (9, nx, ny).
            force: Force density, shape (2, nx, ny). Zero if ``None``.

        Returns:
            Post-collision populations, shape (9, nx, ny).
        """
        if force is None:
            force = np.zeros((2, *f.shape[1:]))
        return kernels.collide(
            np.ascontiguousarray(f, dtype=np.float64),
            np.ascontiguousarray(force, dtype=np.float64),
            self.tau,
        )

    @staticmethod
    def stream(fc: np.ndarray) -> np.ndarray:
        """Streams populations one lattice link with periodic wrapping.

        Args:
            fc: Post-collision populations, shape (9, nx, ny).

        Returns:
            Streamed populations, shape (9, nx, ny).
        """
        return kernels.stream(np.ascontiguousarray(fc, dtype=np.float64))

    def apply_walls(self, fs: np.ndarray, fc: np.ndarray) -> None:
        """Imposes the top and bottom wall conditions in place.

        Args:
            fs: Streamed populations, modified in place.
            fc: Post-collision populations that were streamed.
        """
        boundaries.apply_walls(fs, fc, self.top, self.bottom)

    def apply_inlet_outlet(self, fs: np.ndarray) -> None:
        """Imposes the inlet profile and the outlet in place.

        Args:
            fs: Streamed populations, modified in place.
        """
        boundaries.apply_inlet_outlet(fs, self.inlet_velocity(), self.outlet)

    def step(self) -> None:
        """Advances one time step: IBM forcing, collision, streaming and BCs."""
        rho, mom = self._moments(self.f)
        force = self._ibm_force(rho, mom / rho)
        self._force_grid = force
        fc = self.collide(self.f, force)
        self.post_collision = fc
        fs = self.stream(fc)
        self.apply_walls(fs, fc)
        self.apply_inlet_outlet(fs)
        self.f = fs
        self.step_count += 1

    def run(self, steps: int, progress: bool = False) -> None:
        """Advances the simulation.

        Args:
            steps: Number of time steps to take.
            progress: Whether to show a tqdm progress bar with the live Cd of
                the first body.
        """
        bar = tqdm(range(steps), desc="LBM-IBM", disable=not progress)
        for _ in bar:
            self.step()
            if progress and self.bodies and self.step_count % 50 == 0:
                cd, _ = self.force_coefficients(next(iter(self.bodies)))
                bar.set_postfix(Cd=f"{cd:.3f}")

    # --- diagnostics --------------------------------------------------------
    def forces(self, body_id: int) -> tuple[float, float, float]:
        """Computes the hydrodynamic force and torque on a body.

        Args:
            body_id: Id returned by ``add_body``.

        Returns:
            ``(Fx, Fy, torque)`` in lattice units; the torque is counter-clockwise
            about the body reference point.

        Raises:
            KeyError: If ``body_id`` is unknown.
        """
        body = self.bodies[body_id]
        fx, fy = body.force_on_body()
        return fx, fy, body.torque_on_body()

    def force_coefficients(self, body_id: int) -> tuple[float, float]:
        """Computes drag and lift coefficients ``2 F / (u_inf^2 L)``.

        Args:
            body_id: Id returned by ``add_body``.

        Returns:
            ``(Cd, Cl)`` normalised with the body's reference length (unit
            density).

        Raises:
            KeyError: If ``body_id`` is unknown.
        """
        fx, fy, _ = self.forces(body_id)
        norm = 0.5 * self.u_inf**2 * self.bodies[body_id].reference_length
        return fx / norm, fy / norm

    def max_mach(self) -> float:
        """Computes the maximum local Mach number.

        Returns:
            The largest ``|u| / c_s`` over the lattice.
        """
        _, u = self.macroscopic()
        return float(np.sqrt((u**2).sum(axis=0)).max() / np.sqrt(CS2))
