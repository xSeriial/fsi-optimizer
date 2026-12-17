# fsi-optimizer

A 2D part optimization tool to minimize flow resistance using coupled cfd/fem simulations and an agentic optimizer.

## Personal Goal

The main purpose and goal of this project is to familiarize myself with SOTA agentic AI usage.

Some parts of the project are coded with AI others, like the MCP server, are intentionally coded without.

Since the tool is being developed mainly for educational purposes, it is fully written in python.
IF desired the tool might be runtime optimized later on for bigger domains, GPU usage and runtime in general using C++.

## Product Goal / MVP

The MVP should run a 2D CFD simulation with a user defined part inside the domain.
The CFD simulation is implemented using Lattice-Boltzmann-methods (LBM) and the Immersed-Boundary-Method (IBM).
The forces are then applied inside the FEM solver.
(If elasticity is desired later on, a two sided coupling will be implemented.)
The flow resitance parameters like lift and drag coefficients are then optimized under the user-given material and geometry constraints inside a agentic loop.

The loop runs only for a small amount of iterations inside this test environment, due to computational limitations.

## Structural solver (FEM)

`src/physics/fem` is a linear-elastic static solver with quadratic 6-node triangles:

- Meshes every predefined geometry (`Cylinder`, `Ellipse`, `Rectangle`, `NACA4`) from its outline and signed distance (`mesh_geometry`).
- Materials: a library of standard materials (`list_materials()`, e.g. `aluminium_6061_t6`, `structural_steel_s235`, `pla`) or custom parameters (`Material.custom(E, nu, rho, yield)`).
- Supports: `ClampCircle` (mount/pin, default at the body reference point) and `ClampBox` (e.g. a cantilever root or leading edge), with optional roller directions.
- Plane strain (default, per unit span) or plane stress, SI units; `UnitScale` converts LBM lattice forces to N/m.
- Results: displacement, stress, von Mises, safety factor and compliance.

Fluid-structure coupling is not wired up yet: the next step is one-way coupling through the `StructuralModel` interface. The mass matrix, `displacement_at` and a `step_newmark` placeholder are there for two-way coupling of deformable bodies later.

## Benchmarks

Reference results (JSON and PNG) are tracked in `data/benchmarks/`; the large `.npz` field dumps stay local (git-ignored). The benchmark tests read them directly:

```
poetry run pytest tests/benchmarks
```
