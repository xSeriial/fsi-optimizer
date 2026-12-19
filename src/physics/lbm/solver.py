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

from typing import NoReturn

import numpy as np
from tqdm import tqdm

from src.geometry import Cylinder, Geometry, MarkerSet
from src.physics.lbm import boundaries, kernels
from src.physics.lbm.boundaries import InletProfile, OutletType, WallType
from src.physics.lbm.ibm import ImmersedBody, check_no_overlap
from src.physics.lbm.lattice import CS2, equilibrium


def _bilinear(field: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinearly interpolates a lattice field at fractional positions.

    Args:
        field: Scalar field, shape (nx, ny), node ``(i, j)`` at ``(i, j)``.
        x: Sample x positions in lattice units.
        y: Sample y positions in lattice units.

    Returns:
        Interpolated values with the shape of ``x``.
    """
    i = np.floor(x).astype(np.int64)
    j = np.floor(y).astype(np.int64)
    fx, fy = x - i, y - j
    return (
        (1 - fx) * (1 - fy) * field[i, j]
        + fx * (1 - fy) * field[i + 1, j]
        + (1 - fx) * fy * field[i, j + 1]
        + fx * fy * field[i + 1, j + 1]
    )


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

        Returns:
            The id of the new body.

        Raises:
            ValueError: If the body is too close to the lattice edge or to
                another body.

        Note:
            The stored spread force is cleared, so ``macroscopic()`` lacks the
            half-step force correction until the next ``step()``.
        """
        reg = self.regularization if regularization is None else regularization
        body = ImmersedBody(
            geometry.placed(position, angle),
            self.nx,
            self.ny,
            self.marker_spacing,
            reg,
            marker_set,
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
        )
        others = {i: b for i, b in self.bodies.items() if i != body_id}
        check_no_overlap([*others.values(), body], ids=[*others, body_id])
        self.bodies[body_id] = body
        self._packed = None
        self._force_grid = np.zeros((2, self.nx, self.ny))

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


class LBMIBMCylinder(LBMSolver):
    """Flow past a circular cylinder, LBM + immersed boundary.

    A single-body ``LBMIBMSolver`` whose ring of markers and calibration are
    identical to the original cylinder solver, plus the wake diagnostics used by
    the benchmarks.

    Attributes:
        diameter: Cylinder diameter.
        center: Cylinder centre ``(x, y)``.
        ds: Arc length associated with each marker (uniform).
    """

    def __init__(
        self,
        nx: int = 256,
        ny: int = 128,
        re: float = 40.0,
        diameter: float = 20.0,
        u_inf: float = 0.05,
        center: tuple[float, float] = (64.0, 64.0),
        ibm_iterations: int = 3,
        marker_spacing: float = 1.0,
    ) -> None:
        """Builds the solver and places the cylinder.

        Args:
            nx: Lattice nodes in x.
            ny: Lattice nodes in y.
            re: Reynolds number based on ``diameter`` and ``u_inf``.
            diameter: Cylinder diameter.
            u_inf: Free-stream velocity.
            center: Cylinder centre ``(x, y)``.
            ibm_iterations: Multi-direct-forcing iterations per step.
            marker_spacing: Target arc-length spacing of the markers.

        Raises:
            ValueError: If ``diameter``, ``re`` or ``marker_spacing`` is not
                positive, ``u_inf`` is outside (0, 0.3), the ring would have
                fewer than 3 markers, the relaxation time is not above 0.5, or
                the cylinder lies within 2 cells of the lattice edge.
        """
        super().__init__(
            nx, ny, re, u_inf, diameter, ibm_iterations, marker_spacing, 0.0
        )
        self.diameter = diameter
        self.center = center
        self._ring_size()  # validate the marker count before placing anything
        # regularization 0 and the exact ring keep the original calibration
        self._body_id = super().add_body(
            Cylinder(diameter),
            center,
            marker_set=self._ring(center),
            regularization=0.0,
        )

    def _ring_size(self) -> int:
        """Counts the markers of the ring.

        Returns:
            The number of markers.

        Raises:
            ValueError: If the ring would have fewer than 3 markers.
        """
        n = int(round(np.pi * self.diameter / self.marker_spacing))
        if n < 3:
            raise ValueError(f"marker ring needs at least 3 markers, got {n}")
        return n

    def _ring(self, center: tuple[float, float]) -> MarkerSet:
        """Builds the exact ring of markers around ``center``.

        Args:
            center: Cylinder centre ``(x, y)``.

        Returns:
            The marker set with uniform arc length.
        """
        n = self._ring_size()
        theta = 2 * np.pi * np.arange(n) / n
        ring = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        return MarkerSet(
            points=np.asarray(center) + 0.5 * self.diameter * ring,
            normals=ring,
            ds=np.full(n, np.pi * self.diameter / n),
            reference_length=self.diameter,
            centroid=np.asarray(center, dtype=float),
        )

    def add_body(self, *args, **kwargs) -> NoReturn:
        """Rejects extra bodies: the wrapper owns exactly one cylinder.

        Args:
            *args: Ignored.
            **kwargs: Ignored.

        Raises:
            ValueError: Always; use ``LBMIBMSolver`` for several bodies.
        """
        raise ValueError(
            "LBMIBMCylinder owns exactly one cylinder; use LBMIBMSolver to add bodies"
        )

    def move_body(
        self, body_id: int, position: tuple[float, float], angle: float = 0.0
    ) -> None:
        """Moves the cylinder; the exact marker ring and calibration are kept.

        Args:
            body_id: Id of the cylinder body.
            position: New cylinder centre ``(x, y)``.
            angle: Ignored; a circle is rotation invariant.

        Raises:
            KeyError: If ``body_id`` is not the cylinder.
            ValueError: If the new position is too close to the lattice edge;
                the cylinder then stays where it was.

        Note:
            The stored spread force is cleared, so ``macroscopic()`` lacks the
            half-step force correction until the next ``step()``.
        """
        if body_id != self._body_id:
            raise KeyError(body_id)
        self.bodies[body_id] = ImmersedBody(
            Cylinder(self.diameter).placed(position),
            self.nx,
            self.ny,
            self.marker_spacing,
            0.0,
            self._ring(position),
        )
        self._packed = None
        self._force_grid = np.zeros((2, self.nx, self.ny))
        self.center = (float(position[0]), float(position[1]))

    def remove_body(self, body_id: int) -> None:
        """Rejects removal: the wrapper always owns exactly one cylinder.

        Args:
            body_id: Id of a body.

        Raises:
            ValueError: Always; use ``LBMIBMSolver`` for a variable body set.
        """
        raise ValueError(
            "LBMIBMCylinder always keeps its cylinder; use LBMIBMSolver to "
            "add and remove bodies"
        )

    @property
    def _body(self) -> ImmersedBody:
        return self.bodies[self._body_id]

    @property
    def markers(self) -> np.ndarray:
        """Returns the marker positions, shape (n, 2)."""
        return self._body.markers

    @property
    def ds(self) -> float:
        """Returns the marker arc length."""
        return float(self._body.ds[0])

    @property
    def marker_volume(self) -> np.ndarray:
        """Returns the calibrated Lagrangian volume of each marker, shape (n,)."""
        return self._body.marker_volume

    @property
    def marker_force(self) -> np.ndarray:
        """Returns the force density applied to the fluid, shape (n, 2)."""
        return self._body.marker_force

    def _stencil(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns the 4x4 stencil ``(ix, iy, weights)`` of every marker.

        Legacy helper kept for the unit tests of the cylinder solver.
        """
        return self._body.stencil

    @staticmethod
    def _interpolate(field_: np.ndarray, st) -> np.ndarray:
        """Interpolates a vector field onto the markers (legacy test helper).

        Args:
            field_: Field values, shape (d, nx, ny).
            st: Stencil ``(ix, iy, weights)`` from ``_stencil``.

        Returns:
            Marker values, shape (n, d).
        """
        ix, iy, w = st
        field_ = np.ascontiguousarray(field_, dtype=np.float64)
        return kernels.interpolate(field_, ix, iy, w)

    def _spread(self, marker_values: np.ndarray, st) -> np.ndarray:
        """Spreads marker vectors onto the lattice (legacy test helper).

        Uses the volumes of the single cylinder body only.

        Args:
            marker_values: Marker values, shape (n, 2).
            st: Stencil ``(ix, iy, weights)`` from ``_stencil``.

        Returns:
            Lattice field, shape (2, nx, ny).
        """
        ix, iy, w = st
        return kernels.spread(
            np.ascontiguousarray(marker_values, dtype=np.float64),
            ix,
            iy,
            w,
            self.marker_volume,
            self.nx,
            self.ny,
        )

    # --- diagnostics --------------------------------------------------------
    def drag_lift(self) -> tuple[float, float]:
        """Computes the hydrodynamic force on the body.

        Returns:
            A tuple ``(Fx, Fy)`` in lattice units, equal to minus the force
            exerted on the fluid by the markers.
        """
        return self._body.force_on_body()

    def drag_coefficient(self) -> float:
        """Computes the drag coefficient ``Cd = 2 Fx / (u_inf^2 D)``.

        Returns:
            The instantaneous drag coefficient (unit density).
        """
        fx, _ = self.drag_lift()
        return 2 * fx / (self.u_inf**2 * self.diameter)

    def recirculation_length(self) -> float:
        """Measures the recirculation length along the wake centreline.

        The zero crossing of the streamwise velocity is located by linear
        interpolation between lattice nodes, so the result is not quantised to
        whole cells.

        Returns:
            Distance from the cylinder rear surface to the first sign change of
            the streamwise velocity, in cylinder diameters, or NaN if none is
            found.
        """
        _, u = self.macroscopic()
        j = int(round(self.center[1]))
        rear = self.center[0] + self.diameter / 2
        i0 = int(np.ceil(rear))
        ux = u[0, i0:, j]
        # sign changes from reversed (<= 0) to forward (> 0) flow, skipping the
        # first two nodes next to the surface where the IBM smears the field
        cross = np.nonzero((ux[:-1] <= 0) & (ux[1:] > 0))[0]
        cross = cross[cross >= 2]
        if cross.size == 0:
            return float("nan")
        k = cross[0]
        frac = -ux[k] / (ux[k + 1] - ux[k])
        return float(i0 + k + frac - rear) / self.diameter

    def closed_streamline_length(self) -> float:
        """Measures the recirculation bubble length from its closed streamline.

        The stream function relative to the wake axis,
        ``psi_rel(x, y) = integral of u_x dy`` from the axis upward, is negative
        inside the recirculation bubble and zero outside. The bubble ends at the
        last column where ``min_y psi_rel < 0``. Near the tip ``min psi_rel`` falls
        off as the 3/2 power of the distance to it, so the tip is located by
        extrapolating ``|min psi_rel|^(2/3)`` linearly to zero over the last three
        negative columns. For a steady symmetric flow this agrees with
        ``recirculation_length`` (the downstream stagnation point on the axis);
        it is an independent check of the wake-length convention.

        Returns:
            Distance from the cylinder rear surface to the bubble tip, in cylinder
            diameters, or NaN if there is no bubble.
        """
        _, u = self.macroscopic()
        j0 = int(round(self.center[1]))
        rear = self.center[0] + self.diameter / 2
        i0 = int(np.ceil(rear))
        ux = u[0, :, j0 : j0 + int(self.diameter) + 1]  # up to 1 D above the axis
        psi = np.concatenate(
            [np.zeros((self.nx, 1)), np.cumsum(0.5 * (ux[:, :-1] + ux[:, 1:]), axis=1)],
            axis=1,
        )
        depth = psi.min(axis=1)[i0:]  # <= 0; negative inside the bubble
        inside = depth < 0
        if not inside.any():
            return float("nan")
        start = int(np.argmax(inside))
        outside = np.nonzero(~inside[start:])[0]
        end = start + (int(outside[0]) if outside.size else len(inside) - start)
        last = np.arange(max(start, end - 3), end)  # last negative columns
        if last.size < 2:
            x_tip = end - 0.5
        else:
            slope, icpt = np.polyfit(last, np.abs(depth[last]) ** (2.0 / 3.0), 1)
            x_tip = -icpt / slope if slope < 0 else end - 0.5
        # the tip lies between the last negative column and the first non-negative
        x_tip = float(np.clip(x_tip, end - 1, end))
        return float(i0 + x_tip - rear) / self.diameter

    def separation_angle(
        self, offsets: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0)
    ) -> float:
        """Measures the flow separation angle from the rear stagnation point.

        On circles concentric with the cylinder the tangential velocity is
        negative where the flow is attached (it runs from the front to the rear
        over the upper half) and positive inside the wake bubble. At the surface
        the zero of the tangential velocity is the zero of the wall vorticity,
        i.e. the separation point. Within about two cells of the markers the
        field is smeared by the delta function, so the circles sit at
        ``radius + offset`` and the crossing angle is extrapolated linearly back
        to the surface. (Tested on a 256x128 case: 48.8-50.0 degrees across five
        offset choices. Sampling the vorticity itself was not robust.)

        Args:
            offsets: Distances outside the surface, in lattice units, of the
                sampling circles.

        Returns:
            Separation angle in degrees, measured from the rear point over the
            upper half of the cylinder, or NaN if the flow is attached down to
            the rear point (no separation) or not attached at 135 degrees.
        """
        _, u = self.macroscopic()
        theta = np.radians(np.linspace(0.0, 180.0, 721))
        i_ref = int(np.searchsorted(theta, np.radians(135.0)))
        # u_theta vanishes by symmetry at the rear point itself; ignore the
        # first 2 degrees so noise there is not mistaken for a separation point
        i_lo = int(np.searchsorted(theta, np.radians(2.0)))
        crossings = []
        for off in offsets:
            r = self.diameter / 2 + off
            x = self.center[0] + r * np.cos(theta)
            y = self.center[1] + r * np.sin(theta)
            # u_theta with the sign flipped so that attached flow is positive
            seg = np.sin(theta) * _bilinear(u[0], x, y) - np.cos(theta) * _bilinear(
                u[1], x, y
            )
            if seg[i_ref] <= 0:  # not attached at the reference angle
                return float("nan")
            flips = np.nonzero(seg[i_lo : i_ref + 1] <= 0)[0]
            if flips.size == 0:
                return float("nan")
            i = i_lo + int(flips[-1])  # always < i_ref because seg[i_ref] > 0
            t = theta[i] + (0.0 - seg[i]) * (theta[i + 1] - theta[i]) / (
                seg[i + 1] - seg[i]
            )
            crossings.append(np.degrees(t))
        return float(np.polyfit(offsets, crossings, 1)[1])


if __name__ == "__main__":
    # Small demo configuration (default class settings give the 256x128 lattice).
    sim = LBMIBMCylinder(nx=128, ny=64, diameter=10.0, center=(32.0, 32.0))
    print(f"tau={sim.tau:.4f}, markers={len(sim.markers)}")
    sim.run(2000, progress=True)
    print(
        f"Cd={sim.drag_coefficient():.3f} "
        f"Lw/D={sim.recirculation_length():.2f} Ma={sim.max_mach():.3f}"
    )
