"""Plain-NumPy reference versions of the numba kernels in ``src.physics.lbm.kernels``.

These are the original (pre-numba) implementations, kept as the ground truth
that the compiled kernels are tested against. Signatures match the kernels.
"""

import numpy as np

C = np.array(
    [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]]
)
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
CS2 = 1.0 / 3.0


def equilibrium(rho, u):
    cu = np.einsum("qd,dxy->qxy", C, u) / CS2
    usq = (u[0] ** 2 + u[1] ** 2) / (2 * CS2)
    return W[:, None, None] * rho[None] * (1 + cu + 0.5 * cu**2 - usq[None])


def moments(f):
    return f.sum(axis=0), np.einsum("qd,qxy->dxy", C, f)


def collide(f, force, tau):
    rho, mom = moments(f)
    u = (mom + 0.5 * force) / rho
    feq = equilibrium(rho, u)
    cu = np.einsum("qd,dxy->qxy", C, u)
    cf = np.einsum("qd,dxy->qxy", C, force)
    uf = (u * force).sum(axis=0)
    source = (
        (1 - 0.5 / tau) * W[:, None, None] * ((cf - uf[None]) / CS2 + cu * cf / CS2**2)
    )
    return f - (f - feq) / tau + source


def stream(fc):
    fs = np.empty_like(fc)
    for q in range(9):
        fs[q] = np.roll(fc[q], shift=(C[q, 0], C[q, 1]), axis=(0, 1))
    return fs


def interpolate(field, ix, iy, w):
    return np.einsum("nij,dnij->nd", w, field[:, ix, iy])


def spread(values, ix, iy, w, vol, nx, ny):
    out = np.zeros((2, nx, ny))
    for d in range(2):
        np.add.at(out[d], (ix, iy), w * values[:, d, None, None] * vol[:, None, None])
    return out


def multi_direct_forcing(rho, u_star, ix, iy, w, vol, iterations):
    nx, ny = rho.shape
    force = np.zeros((2, nx, ny))
    marker_f = np.zeros((ix.shape[0], 2))
    rho_m = interpolate(rho[None], ix, iy, w)  # (n, 1)
    u = u_star
    for _ in range(iterations):
        d_f = -rho_m * interpolate(u, ix, iy, w)
        marker_f += d_f
        force += spread(d_f, ix, iy, w, vol, nx, ny)
        u = u_star + 0.5 * force / rho
    return force, marker_f
