"""D2Q9 lattice-Boltzmann flow solver with immersed-boundary bodies.

* ``solver``: the channel-flow solver and its boundary conditions.
* ``ibm``: immersed bodies (markers, delta-function stencils, volume calibration).
* ``kernels``: numba-compiled hot loops (keep them ``@njit``-compatible).
"""
