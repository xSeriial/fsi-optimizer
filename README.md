# fsi-optimizer

2D fluid–structure tool: a lattice-Boltzmann flow with immersed-boundary bodies (LBM/IBM)
loads a linear-elastic FEM structure. An agentic optimizer will tune geometry for drag/lift
under material and geometry constraints. Educational project for exploring agentic AI
workflows; the MCP server is written by hand on purpose. Pure Python (numba for hot loops).

## Status

| Module | State |
|---|---|
| `physics` (LBM/IBM, boundaries) | ✅ D2Q9 BGK + multi-direct-forcing IBM, configurable walls/outlet |
| `physics/fem` | ✅ Linear-elastic 6-node triangles, plane strain/stress, material library |
| `physics/coupling` | ✅ One-way LBM → FEM (two-way planned) |
| `physics/case` | ✅ JSON case in SI units → derived lattice |
| `engine` | ✅ Async job queue, worker processes, SQLite + live files |
| `ui` | ✅ NiceGUI: case editor, live runs, results |
| `visualization` | ✅ matplotlib plots, reports, live monitor |
| `mcp_server`, `agents` | ⏳ Not started |

## Setup

```
poetry install
poetry run playwright install chromium   # only for tests/ui browser tests
```

## Usage

```
poetry run python -m src.ui [--port 8080 --workers 2 --show]          # web app, http://127.0.0.1:8080
poetry run python -m src.physics.case <case.json> [--check|--report]  # validate / run one case
poetry run python -m src.engine run <case.json> [--live x.png --report]
poetry run python -m src.engine list|show|delete [<job id>]
poetry run python -m src.visualization <result_dir> [--animate]       # render a saved result
```

Example cases: `src/physics/case/examples/*.json`. Python API: see the docstrings of
`src.engine.Engine`, `src.physics.case` and `src.physics.coupling.OneWayCoupler`.

## Case file (schema v2, SI units; v1 files still load)

```json
{
  "schema_version": 2, "name": "naca2412_air",
  "domain": {"length": 0.6, "height": 0.3},
  "fluid": {"preset": "air"},
  "inflow": {"velocity": 20.0, "profile": "uniform"},
  "boundaries": {"top": "free_slip", "bottom": "free_slip", "outlet": "zero_gradient"},
  "bodies": [{"name": "wing",
    "geometry": {"type": "NACA4", "m": 0.02, "p": 0.4, "t": 0.12, "chord": 0.1},
    "position": [0.2, 0.15], "angle_of_attack": 5.0,
    "structure": {"material": {"name": "aluminium_6061_t6"},
                  "supports": [{"type": "ClampCircle", "radius": 0.005}]}}],
  "numerics": {"cells_per_length": 40, "u_lattice": 0.05, "re_override": 100}
}
```

| Block | Options |
|---|---|
| `fluid` | `air` / `water` preset (20 °C), preset + overrides, or `density` + `kinematic_viscosity` |
| `inflow` | `uniform` or `parabolic` (velocity = mean, peak 1.5×) |
| `boundaries` | walls `free_slip` / `no_slip` / `periodic`; outlet `zero_gradient` / `pressure` / omitted = auto |
| `bodies` | geometry `Cylinder` / `Ellipse` / `Rectangle` / `NACA4`; `structure: null` = rigid, flow-only |
| `supports` | `ClampCircle` / `ClampBox` (body frame, m); `ClampWall` (`wall`: `bottom` / `top`, `depth` m, at least one element) fixes a body that touches or reaches into that wall; bodies touching a wall need it |
| `numerics` | `dx = L_ref / cells_per_length`, `dt = u_lattice · dx / U`; `re_override` lowers Re for cheap runs |

Invalid set-ups are rejected with the value to change: `tau < 0.51`, a high Mach number,
overlapping bodies, supports that fix no node, and bodies within 2 cells of an edge, unless a
`ClampWall` support fixes them to that wall. `--check` prints the lattice.

### Re override (non-physical Re)

A lattice runs stably only up to `Re ≈ 300 · u_lattice · cells_per_length` (`max_reynolds`); above it,
raise `cells_per_length` (cost ∝ cells³) or set `numerics.re_override` to simulate a lower Re
(higher viscosity). Loads are scaled to SI with ρU², so results are force coefficients
**at the simulated Re**. They remain useful for ranking design variants, pressure-dominated
loads on bluff bodies and the location of stress peaks; they are not reliable for absolute
drag of streamlined bodies, airfoil lift/drag, stall or shedding frequency. Keep the simulated
Re in the flow regime of the real one (steady / shedding / turbulent) and check that results
hold for 2–3 override values. The editor explains every input in a tooltip and flags an
active override with a badge.

## Data layout (git-ignored except benchmarks)

- `data/jobs/jobs.sqlite`, `data/jobs/<id>/` — `case.json`, `live.json`, `live_field.npz`, `result/`, `error.txt`
- `data/cases/<name>/` — results of `python -m src.physics.case`
- `data/benchmarks/` — reference JSON/PNG (tracked); `.npz` dumps stay local
- Results are `CouplingResult` (schema v3): `summary.json` + `fields.npz`

## Tests

```
poetry run pytest                 # all
poetry run pytest -m unit         # fast; also: physics, benchmark, ui
```

CI (`.github/workflows/ci.yml`) runs ruff and the full suite on every PR into `main`.

Benchmarks only read stored results; regenerate with
`python -m src.physics.benchmarks.cylinder` / `.airfoil` after solver changes.

## Architecture

`CaseSpec` → `derive()` (lattice) → `LBMSolver` + `OneWayCoupler` → FEM solve
→ `CouplingResult` → `Engine` (jobs, live updates) → `ui` / `visualization` / (MCP, agents).
