"""Validation benchmarks of the LBM solver.

* ``cylinder``: steady flow past a cylinder (default Re 40; Niu et al. 2006 set-up).
* ``airfoil``: NACA0012 at Re 100 over several angles of attack.
* ``wake``: wake diagnostics of a cylinder flow field.
* ``niu2006``: the published reference values.
* ``common``: result directory, source hash and flow image shared by the runners.

Each runner stores JSON and PNG results in ``data/benchmarks/``, tagged with a
hash of the solver sources so stale results can be detected.
"""
