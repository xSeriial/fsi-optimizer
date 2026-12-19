"""D2Q9 lattice: velocities, weights and the equilibrium distribution.

Populations are indexed ``[q, x, y]``; the velocity set ``C[q]`` is
``(0,0), (1,0), (0,1), (-1,0), (0,-1), (1,1), (-1,1), (-1,-1), (1,-1)``.
"""

from __future__ import annotations

import numpy as np

C = np.array(
    [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]],
    dtype=np.int64,
)
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
CS2 = 1.0 / 3.0
# index of the population with the y-component of c flipped (specular wall)
FLIP_Y = np.array([0, 1, 4, 3, 2, 8, 7, 6, 5])
# index of the population with the opposite velocity (bounce-back)
OPPOSITE = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])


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
