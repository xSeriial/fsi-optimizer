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

The mass matrix, `displacement_at` and a `step_newmark` placeholder are there for two-way coupling of deformable bodies later.

## One-way coupling (LBM → FEM)

`src/physics/coupling` passes the fluid loads to the structure, with no feedback:

```python
sim = LBMIBMSolver(nx=240, ny=121, re=100, u_inf=0.05, l_ref=40)
body = sim.add_body(NACA4.from_code("2412", 40), (80, 60), -np.deg2rad(5))
scale = UnitScale(dx=0.1 / 40, u_phys=20.0, u_lattice=0.05, rho_fluid=1.225)
coupler = OneWayCoupler(sim, CouplingConfig(scale))
coupler.attach(
    body, StructureSpec(get_material("aluminium_6061_t6"), (ClampCircle(radius=2),))
)
result = coupler.run()  # spin-up to steady state, load averaging, FEM solves
result.save("data/coupling/my_run")
```

The run takes the fluid to a steady state and averages the marker loads over a window. The FEM then solves the mean load and every snapshot, which gives the mean and the peak stress, the von Mises envelope and the minimum safety factor.

`CouplingResult` is the data contract for visualization (`schema_version` 2):
- `summary.json` holds the configuration, the scalar results and the convergence history.
- `fields.npz` holds the lattice fields (`rho`, `u`, `u_mean`, `solid_mask`) and, per body, the mesh, displacement, stress, strain, envelopes and marker loads.
- Version 2 added `strain` and `strain_envelope`. Version 1 files still load; their strain is derived from the stored stress.

`CouplingResult.load(dir)` reads a saved result back. For a full example, run `poetry run python -m src.physics.coupling.demo`; it writes `data/coupling/naca2412_demo/`, which is git-ignored.

## Visualization

`src/visualization` draws the results with matplotlib:
- the flow: speed, vorticity or pressure, with streamlines
- the structure on the deformed mesh: von Mises stress, equivalent strain, stress and strain components, and displacement, plus their peak values over the snapshots
- the force-coefficient history and the peak value of each snapshot

To render a saved result:

```
poetry run python -m src.visualization data/coupling/naca2412_demo --animate
```

This writes `overview.png`, `flow_*.png`, `structure_*.png` and `snapshots.gif` into the result directory.

To watch a run live, pass a `LiveMonitor` as the progress callback:

```python
from src.visualization import LiveMonitor

result = coupler.run(
    on_progress=LiveMonitor(save_to="data/coupling/live.png"), field_every=10
)
```

With an interactive matplotlib backend a window updates during the run; headless, the PNG is overwritten. When the run ends, the figure switches to the overview. Every plot function takes a matplotlib `Axes` and returns its artists, so a later UI can embed the plots.

## Benchmarks

Reference results (JSON and PNG) are tracked in `data/benchmarks/`; the large `.npz` field dumps stay local (git-ignored). The benchmark tests read them directly:

```
poetry run pytest tests/benchmarks
```
