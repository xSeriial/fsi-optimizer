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

## Case definition

A case is one JSON file in physical SI units that describes a whole run. It is what a UI form fills in and what the MCP server and agents exchange. The example `src/physics/case/examples/naca2412_air.json`:

```json
{
  "schema_version": 1,
  "name": "naca2412_air",
  "domain": {"length": 0.6, "height": 0.3},
  "fluid": {"preset": "air"},
  "inflow": {"velocity": 20.0, "profile": "uniform"},
  "boundaries": {"top": "free_slip", "bottom": "free_slip", "outlet": "zero_gradient"},
  "bodies": [{
    "name": "wing",
    "geometry": {"type": "NACA4", "m": 0.02, "p": 0.4, "t": 0.12, "chord": 0.1},
    "position": [0.2, 0.15],
    "angle_of_attack": 5.0,
    "structure": {
      "material": {"name": "aluminium_6061_t6"},
      "supports": [{"type": "ClampCircle", "radius": 0.005}]
    }
  }],
  "numerics": {"cells_per_length": 40, "u_lattice": 0.05, "re_override": 100}
}
```

| Block | Content |
|---|---|
| `domain` | Channel length and height in m; the inlet is at `x = 0`. |
| `fluid` | A preset (`"air"`, `"water"`, both at 20 °C), a preset with overrides, or `density` and `kinematic_viscosity`. |
| `inflow` | Velocity in m/s; `profile` is `uniform` or `parabolic` (the velocity is then the mean, the peak is 1.5×). |
| `boundaries` | `top` and `bottom`: `free_slip`, `no_slip` or `periodic` (both together). `outlet`: `zero_gradient`, `pressure`, or omitted for automatic (`pressure` when a wall is no-slip, because wall friction needs a pressure drop). |
| `bodies` | Geometry with lengths in m, `position` in m from the lower-left corner, `angle_of_attack` in degrees (positive pitches the leading edge up), and `structure` (material, supports in m in the body frame, `mode`, `thickness`, `mesh_size` in m) or `null` for a rigid flow-only body. |
| `numerics` | `cells_per_length` of the reference length (default: the first body's), the lattice velocity `u_lattice`, an optional `re_override`, and `run` with the `CouplingConfig` settings. |

The lattice is derived from these values: `dx = L_ref / cells_per_length` and `dt = u_lattice dx / U`. The simulated Reynolds number is the physical one unless `re_override` is set. A real airfoil in air (Re ≈ 1.3·10⁵) needs far more cells than a quick run can afford, so the override reduces it; the set-up reports both numbers and their ratio. An unstable case (relaxation time `tau < 0.51`, too high a Mach number, a body closer than 2 cells to the edge, overlapping bodies, or supports that fix no node) is rejected with a message that names the value to change.

```
poetry run python -m src.physics.case src/physics/case/examples/naca2412_air.json --check
poetry run python -m src.physics.case src/physics/case/examples/naca2412_air.json --report
```

`--check` prints the derived lattice and the Reynolds numbers without running. Without it, the case runs, and the result is written to `data/cases/<name>/` together with `case.json` and `lattice.json`, which maps the body names to the solver ids. `--report` adds the plots. In Python, use `CaseSpec.load`, `derive` for the lattice set-up, `build_case` and `run_case`.

The boundary conditions live in `ConfigurableLBMSolver` (`src/physics/boundaries.py`), a subclass of `LBMIBMSolver`. With the defaults it is bitwise identical to the base solver, so the benchmark results stay valid.

## Engine (background runs and live results)

`src/engine` runs cases in the background and streams their live results to the UI, the MCP server and agents. Each job runs in its own worker process, at most `max_workers` at a time; further jobs wait in a queue. The API is asyncio:

```python
import asyncio

from src.engine import Engine
from src.physics.case import CaseSpec


async def main():
    async with Engine("data/jobs", max_workers=2) as engine:
        job = await engine.submit(CaseSpec.load("my_case.json"))
        async for update in engine.subscribe(job.id):
            print(update.status, update.phase, update.step, update.coefficients)
            # update.u: latest velocity field (lattice units, float32), every 10th update
        result = engine.result(job.id)  # CouplingResult


if __name__ == "__main__":  # required: workers are spawned processes
    asyncio.run(main())
```

| Method | Purpose |
|---|---|
| `submit(case)` / `resubmit(id)` | Validate and queue a case; returns the `JobRecord`. |
| `subscribe(id)` | Async stream of `LiveUpdate`s. The first one is the current state with the latest field, so a late subscriber can draw at once; the stream ends with the terminal update. |
| `snapshot(id)` | `LiveState`: coefficient history per body and the latest field. |
| `wait(id)`, `cancel(id)`, `get(id)`, `list()`, `result(id)`, `delete(id)` | Job control and queries. |

Job states are `queued → running → done | failed | cancelled | interrupted`. Persistence:
- `data/jobs/jobs.sqlite` holds the job records.
- Each job directory `data/jobs/<id>/` holds `case.json`, the live files (`live.json`, `live_field.npz`, written atomically so other processes can follow a run) and, once the job is done, the result in `result/`, which `python -m src.visualization` can render.
- A failed job also gets `error.txt` with the traceback.

Only one engine may use a job directory at a time; a second one is refused. When an engine starts, jobs that a previous engine left queued or running are marked `interrupted`; `resubmit` restarts them.

From the command line:

```
poetry run python -m src.engine run my_case.json --live data/jobs/live.png --report
poetry run python -m src.engine list
poetry run python -m src.engine show <job id>
```

`run` follows the job until it ends (Ctrl-C cancels it). `--live` overwrites a PNG of the speed field during the run, and `--report` saves the plots at the end.

## Web UI

A local web app (NiceGUI) to set up a case, run it and look at the results:

```
poetry run python -m src.ui            # http://127.0.0.1:8080
poetry run python -m src.ui --show --workers 2 --root data/jobs --port 8080
```

- **Editor (`/`)**: forms for the domain, fluid and inflow, wall and outlet boundaries, bodies (geometry, position, angle of attack), and each body's material, analysis mode and supports. Numerics are in a collapsed section. Next to the forms, a preview of the set-up and the derived lattice (grid, dx/dt, Mach, tau, physical vs simulated Re) update as you type, with errors and warnings below. Load an example, upload or download the case JSON, and **Run**, which is disabled while the case is invalid.
- **Job (`/jobs/<id>`)**: live Cd/Cl curves per body and the latest speed or vorticity field while the job runs. Once it is done, the tabs show the overview, the flow (mean/final, streamlines), the stress and strain in each structure, the peak-load snapshots, and downloads (case, summary, report PNGs as a zip). A failed job shows its traceback.
- **Jobs (`/jobs`)**: all jobs with status, step, runtime and the latest coefficients; cancel, run again, delete, or load a job's case into the editor.

The app is for one local user: it has no login, and all browser tabs share the editor draft. It runs one engine on the job root, so it cannot share that root with another engine (for example `python -m src.engine run`) at the same time.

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
