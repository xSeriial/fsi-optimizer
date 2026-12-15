"""2D D2Q9 lattice Boltzmann solver with a Lagrangian immersed-boundary cylinder.

Flow past a circular cylinder in a 256x128 channel at Re = 40.

* Fluid: D2Q9 BGK lattice Boltzmann with Guo forcing (lattice units, dx=dt=1).
* Body: a ring of Lagrangian marker points enforcing no-slip through the
  multi-direct-forcing immersed boundary method (Uhlmann 2005 / Luo et al.),
  using Peskin's 4-point regularised delta function for interpolation and
  force spreading.
* Boundaries: constant-velocity (equilibrium) inlet, zero-gradient outlet,
  free-slip (specular) top and bottom walls.

Arrays are indexed ``[x, y]`` (populations ``[q, x, y]``). The hot loops
(moments, collision, streaming, interpolation, spreading and multi-direct
forcing) are numba kernels in ``lbm_kernels``; this module holds the physics
set-up, boundary conditions and diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from tqdm import tqdm

from src.physics import lbm_kernels

# D2Q9 lattice ---------------------------------------------------------------
C = np.array(
    [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]],
    dtype=np.int64,
)
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
CS2 = 1.0 / 3.0
# index of the population with the y-component of c flipped (specular wall)
FLIP_Y = np.array([0, 1, 4, 3, 2, 8, 7, 6, 5])


def equilibrium(rho: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Computes the second-order D2Q9 equilibrium distribution.

    Args:
        rho: Density field, shape (nx, ny).
        u: Velocity field, shape (2, nx, ny).

    Returns:
        Equilibrium populations, shape (9, nx, ny).
    """
    cu = np.einsum("qd,dxy->qxy", C, u) / CS2
    usq = (u[0] ** 2 + u[1] ** 2) / (2 * CS2)
    return W[:, None, None] * rho[None] * (1 + cu + 0.5 * cu**2 - usq[None])


def peskin_delta(r: np.ndarray) -> np.ndarray:
    """Evaluates Peskin's 4-point regularised 1D delta function.

    Args:
        r: Distances in lattice units between a marker and grid nodes.

    Returns:
        Delta weights with the same shape as ``r``; zero for ``|r| >= 2``.
    """
    a = np.abs(r)
    inner = (3 - 2 * a + np.sqrt(np.maximum(1 + 4 * a - 4 * a**2, 0))) / 8
    outer = (5 - 2 * a - np.sqrt(np.maximum(-7 + 12 * a - 4 * a**2, 0))) / 8
    return np.where(a <= 1, inner, np.where(a <= 2, outer, 0.0))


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


@dataclass
class LBMIBMCylinder:
    """Flow past a circular cylinder, LBM + immersed boundary.

    All quantities are in lattice units. ``re`` fixes the viscosity through
    ``nu = u_inf * diameter / re``.

    Attributes:
        nx: Lattice nodes in x.
        ny: Lattice nodes in y.
        re: Reynolds number based on ``diameter`` and ``u_inf``.
        diameter: Cylinder diameter.
        u_inf: Free-stream velocity (keep well below 0.577 for low Mach).
        center: Cylinder centre ``(x, y)``.
        ibm_iterations: Number of multi-direct-forcing iterations per step.
        marker_spacing: Target arc-length spacing of the markers in lattice
            units (1.0 means one marker per lattice cell along the surface).
        nu: Kinematic viscosity (derived).
        tau: BGK relaxation time (derived).
        f: Particle populations, shape (9, nx, ny).
        markers: Lagrangian marker positions, shape (n, 2).
        ds: Arc length associated with each marker.
        marker_volume: Calibrated Lagrangian volume weight of each marker, shape
            (n,), chosen so that interpolating a spread constant returns it.
        marker_force: Force density applied to the fluid at each marker.
        post_collision: Post-collision populations of the latest step.
        step_count: Number of steps taken so far.
    """

    nx: int = 256
    ny: int = 128
    re: float = 40.0
    diameter: float = 20.0
    u_inf: float = 0.05
    center: tuple[float, float] = (64.0, 64.0)
    ibm_iterations: int = 3
    marker_spacing: float = 1.0

    nu: float = field(init=False)
    tau: float = field(init=False)
    f: np.ndarray = field(init=False, repr=False)
    markers: np.ndarray = field(init=False, repr=False)  # (n, 2)
    ds: float = field(init=False)  # marker arc length
    marker_volume: np.ndarray = field(init=False, repr=False)  # (n,)
    post_collision: np.ndarray = field(init=False, repr=False)
    marker_force: np.ndarray = field(init=False, repr=False)  # (n, 2) force on fluid
    step_count: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        """Derives viscosity and tau, then builds markers and initial state.

        Raises:
            ValueError: If ``diameter``, ``re`` or ``marker_spacing`` is not
                positive, ``u_inf`` is outside (0, 0.3) (low-Mach limit), the
                ring would have fewer than 3 markers, the relaxation time is not
                above 0.5, or the cylinder lies within 2 cells of the lattice
                edge (the 4x4 delta stencil would be clipped silently).
        """
        if self.diameter <= 0 or self.re <= 0 or self.marker_spacing <= 0:
            raise ValueError("diameter, re and marker_spacing must be positive")
        if not 0 < self.u_inf < 0.3:
            raise ValueError("u_inf must be in (0, 0.3) to stay in the low-Mach limit")
        self.nu = self.u_inf * self.diameter / self.re
        self.tau = 0.5 + self.nu / CS2
        if self.tau <= 0.5:
            raise ValueError("tau must exceed 0.5")

        # Marker ring with ``marker_spacing`` arc-length separation.
        n = int(round(np.pi * self.diameter / self.marker_spacing))
        if n < 3:
            raise ValueError(f"marker ring needs at least 3 markers, got {n}")
        theta = 2 * np.pi * np.arange(n) / n
        r = self.diameter / 2
        self.markers = np.stack(
            [self.center[0] + r * np.cos(theta), self.center[1] + r * np.sin(theta)],
            axis=1,
        )
        # The stencil spans floor(x)-1 .. floor(x)+2 and must stay on the lattice.
        base = np.floor(self.markers).astype(np.int64)
        if (
            base.min() < 1
            or base[:, 0].max() > self.nx - 3
            or base[:, 1].max() > self.ny - 3
        ):
            raise ValueError(
                "cylinder must lie at least 2 cells inside the lattice edges "
                f"(center={self.center}, diameter={self.diameter}, "
                f"lattice={self.nx}x{self.ny})"
            )
        self.ds = np.pi * self.diameter / n
        self.marker_force = np.zeros((n, 2))
        self.marker_volume = self._marker_volumes()
        self._force_grid = np.zeros((2, self.nx, self.ny))

        rho = np.ones((self.nx, self.ny))
        u = np.zeros((2, self.nx, self.ny))
        u[0] = self.u_inf
        self.f = equilibrium(rho, u)
        self.post_collision = self.f

    # --- macroscopic fields -------------------------------------------------
    @staticmethod
    def _moments(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return lbm_kernels.moments(np.ascontiguousarray(f, dtype=np.float64))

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
    def _stencil(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Builds the 4x4 interpolation stencil around each marker.

        Returns:
            A tuple ``(ix, iy, weights)``, each of shape (n, 4, 4): the node
            indices (clipped to the lattice) and the delta weights.
        """
        base = np.floor(self.markers).astype(np.int64)
        off = np.arange(-1, 3)
        ix = base[:, 0, None] + off[None]  # (n, 4)
        iy = base[:, 1, None] + off[None]
        wx = peskin_delta(self.markers[:, 0, None] - ix)
        wy = peskin_delta(self.markers[:, 1, None] - iy)
        weights = wx[:, :, None] * wy[:, None, :]
        ixx = np.broadcast_to(ix[:, :, None], weights.shape)
        iyy = np.broadcast_to(iy[:, None, :], weights.shape)
        return np.clip(ixx, 0, self.nx - 1), np.clip(iyy, 0, self.ny - 1), weights

    def _marker_volumes(self) -> np.ndarray:
        """Calibrates the Lagrangian volume weight of every marker.

        The weights are proportional to the marker arc length, ``v = c * ds``,
        with one scalar ``c`` chosen by least squares so that interpolating a
        spread constant field returns that constant (unit operator gain) as
        closely as possible. With ``A_lk = sum_x delta(x - X_l) delta(x - X_k)``
        the per-marker gain is ``(A v)_l``; it stays within about 2% of 1.

        The exact solve ``A v = 1`` (Kempe & Froehlich 2012) is deliberately not
        used: ``A`` becomes ill-conditioned once markers are closer than about
        one lattice spacing (cond ~ 4e6 at spacing 0.5), giving huge weights of
        both signs that make the solver diverge.

        Returns:
            Volume weights ``v``, shape (n,), all positive.
        """
        ix, iy, w = self._stencil()
        n = len(self.markers)
        flat = (ix * self.ny + iy).reshape(n, -1)
        nodes, inverse = np.unique(flat, return_inverse=True)
        mat = np.zeros((n, len(nodes)))
        rows = np.repeat(np.arange(n), flat.shape[1])
        np.add.at(mat, (rows, inverse.ravel()), w.reshape(-1))
        arc = np.full(n, self.ds)
        gain = (mat @ mat.T) @ arc
        return gain.sum() / (gain @ gain) * arc

    @staticmethod
    def _interpolate(field_: np.ndarray, st) -> np.ndarray:
        ix, iy, w = st
        field_ = np.ascontiguousarray(field_, dtype=np.float64)
        return lbm_kernels.interpolate(field_, ix, iy, w)

    def _spread(self, marker_values: np.ndarray, st) -> np.ndarray:
        ix, iy, w = st
        return lbm_kernels.spread(
            np.ascontiguousarray(marker_values, dtype=np.float64),
            ix,
            iy,
            w,
            self.marker_volume,
            self.nx,
            self.ny,
        )

    def _ibm_force(self, rho: np.ndarray, u_star: np.ndarray) -> np.ndarray:
        """Applies multi-direct forcing to enforce no-slip at the markers.

        Args:
            rho: Density field, shape (nx, ny).
            u_star: Uncorrected velocity field, shape (2, nx, ny).

        Returns:
            Lattice force density on the fluid, shape (2, nx, ny).
        """
        ix, iy, w = self._stencil()
        # Target: stationary body (no-slip). dt = 1, force density = rho * a.
        force, self.marker_force = lbm_kernels.multi_direct_forcing(
            np.ascontiguousarray(rho, dtype=np.float64),
            np.ascontiguousarray(u_star, dtype=np.float64),
            ix,
            iy,
            w,
            self.marker_volume,
            self.ibm_iterations,
        )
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
        return lbm_kernels.collide(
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
        return lbm_kernels.stream(np.ascontiguousarray(fc, dtype=np.float64))

    @staticmethod
    def apply_walls(fs: np.ndarray, fc: np.ndarray) -> None:
        """Imposes free-slip (specular) top and bottom walls in place.

        Args:
            fs: Streamed populations, modified in place.
            fc: Post-collision populations that were streamed.
        """
        for q in range(9):
            if C[q, 1] == 1:
                fs[q][:, 0] = np.roll(fc[FLIP_Y[q]][:, 0], C[q, 0])
            elif C[q, 1] == -1:
                fs[q][:, -1] = np.roll(fc[FLIP_Y[q]][:, -1], C[q, 0])

    def apply_inlet_outlet(self, fs: np.ndarray) -> None:
        """Imposes the equilibrium inlet and zero-gradient outlet in place.

        Args:
            fs: Streamed populations, modified in place.
        """
        u_in = np.zeros((2, 1, self.ny))
        u_in[0] = self.u_inf
        fs[:, 0:1, :] = equilibrium(np.ones((1, self.ny)), u_in)
        fs[:, -1, :] = fs[:, -2, :]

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
            progress: Whether to show a tqdm progress bar with the live Cd.
        """
        bar = tqdm(range(steps), desc="LBM-IBM", disable=not progress)
        for _ in bar:
            self.step()
            if progress and self.step_count % 50 == 0:
                bar.set_postfix(Cd=f"{self.drag_coefficient():.3f}")

    # --- diagnostics --------------------------------------------------------
    def drag_lift(self) -> tuple[float, float]:
        """Computes the hydrodynamic force on the body.

        Returns:
            A tuple ``(Fx, Fy)`` in lattice units, equal to minus the force
            exerted on the fluid by the markers.
        """
        total = (self.marker_force * self.marker_volume[:, None]).sum(axis=0)
        return float(-total[0]), float(-total[1])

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

    def max_mach(self) -> float:
        """Computes the maximum local Mach number.

        Returns:
            The largest ``|u| / c_s`` over the lattice.
        """
        _, u = self.macroscopic()
        return float(np.sqrt((u**2).sum(axis=0)).max() / np.sqrt(CS2))


if __name__ == "__main__":
    # Small demo configuration (default class settings give the 256x128 lattice).
    sim = LBMIBMCylinder(nx=128, ny=64, diameter=10.0, center=(32.0, 32.0))
    print(f"tau={sim.tau:.4f}, markers={len(sim.markers)}")
    sim.run(2000, progress=True)
    print(
        f"Cd={sim.drag_coefficient():.3f} "
        f"Lw/D={sim.recirculation_length():.2f} Ma={sim.max_mach():.3f}"
    )
