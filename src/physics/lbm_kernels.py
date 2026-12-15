"""Numba-compiled kernels for the D2Q9 LBM-IBM solver.

These replace the temporaries-heavy NumPy expressions in ``lbm_ibm`` with fused
loops. They implement exactly the same maths; the NumPy reference versions live
in the test-suite to guard against drift. Arrays are ``float64`` and indexed
``[q, x, y]`` (populations) or ``[d, x, y]`` (vector fields).
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
WQ = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
CS2 = 1.0 / 3.0


@njit(parallel=True, cache=True)
def moments(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Computes density and momentum from the populations.

    Args:
        f: Populations, shape (9, nx, ny).

    Returns:
        A tuple ``(rho, mom)`` of shapes (nx, ny) and (2, nx, ny).
    """
    nx, ny = f.shape[1], f.shape[2]
    rho = np.empty((nx, ny))
    mom = np.empty((2, nx, ny))
    for x in prange(nx):
        for y in range(ny):
            r = 0.0
            mx = 0.0
            my = 0.0
            for k in range(9):
                v = f[k, x, y]
                r += v
                mx += CX[k] * v
                my += CY[k] * v
            rho[x, y] = r
            mom[0, x, y] = mx
            mom[1, x, y] = my
    return rho, mom


@njit(parallel=True, cache=True)
def collide(f: np.ndarray, force: np.ndarray, tau: float) -> np.ndarray:
    """Applies BGK collision with Guo forcing, fused per lattice node.

    Args:
        f: Populations, shape (9, nx, ny).
        force: Force density, shape (2, nx, ny).
        tau: BGK relaxation time.

    Returns:
        Post-collision populations, shape (9, nx, ny).
    """
    nx, ny = f.shape[1], f.shape[2]
    fc = np.empty_like(f)
    pref = 1.0 - 0.5 / tau
    for x in prange(nx):
        for y in range(ny):
            r = 0.0
            mx = 0.0
            my = 0.0
            for k in range(9):
                v = f[k, x, y]
                r += v
                mx += CX[k] * v
                my += CY[k] * v
            fx = force[0, x, y]
            fy = force[1, x, y]
            ux = (mx + 0.5 * fx) / r
            uy = (my + 0.5 * fy) / r
            usq = (ux * ux + uy * uy) / (2 * CS2)
            uf = ux * fx + uy * fy
            for k in range(9):
                cu = CX[k] * ux + CY[k] * uy
                cf = CX[k] * fx + CY[k] * fy
                cu_n = cu / CS2
                feq = WQ[k] * r * (1 + cu_n + 0.5 * cu_n * cu_n - usq)
                src = pref * WQ[k] * ((cf - uf) / CS2 + cu * cf / (CS2 * CS2))
                fc[k, x, y] = f[k, x, y] - (f[k, x, y] - feq) / tau + src
    return fc


@njit(parallel=True, cache=True)
def stream(fc: np.ndarray) -> np.ndarray:
    """Streams every population one link with periodic wrapping.

    Args:
        fc: Post-collision populations, shape (9, nx, ny).

    Returns:
        Streamed populations, shape (9, nx, ny).
    """
    nx, ny = fc.shape[1], fc.shape[2]
    fs = np.empty_like(fc)
    for x in prange(nx):
        for k in range(9):
            xn = (x + CX[k]) % nx
            for y in range(ny):
                fs[k, xn, (y + CY[k]) % ny] = fc[k, x, y]
    return fs


@njit(cache=True)
def interpolate(field: np.ndarray, ix: np.ndarray, iy: np.ndarray, w: np.ndarray):
    """Interpolates a vector field onto the markers with delta weights.

    Args:
        field: Field values, shape (d, nx, ny).
        ix: Stencil node x-indices, shape (n, 4, 4).
        iy: Stencil node y-indices, shape (n, 4, 4).
        w: Delta weights, shape (n, 4, 4).

    Returns:
        Marker values, shape (n, d).
    """
    n = ix.shape[0]
    out = np.zeros((n, field.shape[0]))
    for d in range(field.shape[0]):
        for m in range(n):
            s = 0.0
            for i in range(4):
                for j in range(4):
                    s += w[m, i, j] * field[d, ix[m, i, j], iy[m, i, j]]
            out[m, d] = s
    return out


@njit(cache=True)
def spread(
    values: np.ndarray,
    ix: np.ndarray,
    iy: np.ndarray,
    w: np.ndarray,
    vol: np.ndarray,
    nx: int,
    ny: int,
) -> np.ndarray:
    """Spreads marker vectors onto the lattice, weighted by marker volume.

    Args:
        values: Marker values, shape (n, 2).
        ix: Stencil node x-indices, shape (n, 4, 4).
        iy: Stencil node y-indices, shape (n, 4, 4).
        w: Delta weights, shape (n, 4, 4).
        vol: Marker volume weights, shape (n,).
        nx: Lattice nodes in x.
        ny: Lattice nodes in y.

    Returns:
        Lattice field, shape (2, nx, ny).
    """
    out = np.zeros((2, nx, ny))
    for m in range(ix.shape[0]):
        for i in range(4):
            for j in range(4):
                c = w[m, i, j] * vol[m]
                out[0, ix[m, i, j], iy[m, i, j]] += c * values[m, 0]
                out[1, ix[m, i, j], iy[m, i, j]] += c * values[m, 1]
    return out


@njit(cache=True)
def multi_direct_forcing(
    rho: np.ndarray,
    u_star: np.ndarray,
    ix: np.ndarray,
    iy: np.ndarray,
    w: np.ndarray,
    vol: np.ndarray,
    iterations: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Runs multi-direct forcing for a stationary no-slip body.

    Each iteration interpolates the Guo-corrected velocity
    ``u* + F / (2 rho)`` at the markers, forms ``dF = -rho_m u_m`` and spreads
    it; the velocity is evaluated on the fly at stencil nodes so no
    lattice-sized temporaries are needed.

    Args:
        rho: Density, shape (nx, ny).
        u_star: Uncorrected velocity, shape (2, nx, ny).
        ix: Stencil node x-indices, shape (n, 4, 4).
        iy: Stencil node y-indices, shape (n, 4, 4).
        w: Delta weights, shape (n, 4, 4).
        vol: Marker volume weights, shape (n,).
        iterations: Number of forcing iterations.

    Returns:
        A tuple ``(force, marker_force)``: the lattice force density of shape
        (2, nx, ny) and the accumulated marker force density of shape (n, 2).
    """
    n = ix.shape[0]
    force = np.zeros((2, rho.shape[0], rho.shape[1]))
    marker_f = np.zeros((n, 2))
    rho_m = np.zeros(n)
    for m in range(n):
        s = 0.0
        for i in range(4):
            for j in range(4):
                s += w[m, i, j] * rho[ix[m, i, j], iy[m, i, j]]
        rho_m[m] = s

    d_f = np.empty((n, 2))
    for _ in range(iterations):
        for m in range(n):
            ux = 0.0
            uy = 0.0
            for i in range(4):
                for j in range(4):
                    x = ix[m, i, j]
                    y = iy[m, i, j]
                    r = rho[x, y]
                    ux += w[m, i, j] * (u_star[0, x, y] + 0.5 * force[0, x, y] / r)
                    uy += w[m, i, j] * (u_star[1, x, y] + 0.5 * force[1, x, y] / r)
            d_f[m, 0] = -rho_m[m] * ux
            d_f[m, 1] = -rho_m[m] * uy
            marker_f[m, 0] += d_f[m, 0]
            marker_f[m, 1] += d_f[m, 1]
        for m in range(n):
            for i in range(4):
                for j in range(4):
                    c = w[m, i, j] * vol[m]
                    force[0, ix[m, i, j], iy[m, i, j]] += c * d_f[m, 0]
                    force[1, ix[m, i, j], iy[m, i, j]] += c * d_f[m, 1]
    return force, marker_f
