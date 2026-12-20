"""D2Q9 lattice-Boltzmann flow solver with immersed-boundary bodies.

* ``solver``: the channel-flow solver.
* ``boundaries``: wall, inlet and outlet conditions.
* ``lattice``: D2Q9 velocities, weights and the equilibrium distribution.
* ``ibm``: immersed bodies (markers, delta-function stencils, volume calibration).
* ``kernels``: numba-compiled hot loops (keep them ``@njit``-compatible).
"""
