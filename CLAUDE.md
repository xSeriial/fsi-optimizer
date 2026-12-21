# fsi-optimizer — Claude rules

2D CFD (LBM/IBM) → FEM fluid–structure tool with agentic optimization. Python ≥3.14 (`requires-python`), Poetry. See README.md for usage.

## Layout (imports flow left → right only)

`geometry` (parametric shapes, SDF, markers) → `physics` (`lbm/` flow, `fem/` structure, `coupling/`, `case/`, `benchmarks/`) → `engine` (async jobs, SQLite, live files) → `ui` (NiceGUI) · `mcp_server` · `agents` (empty, planned). `visualization` reads physics results only; nothing imports `ui`. `data/` is git-ignored except `data/benchmarks/`.

## Invariants (easy to break)

- Solver arrays are lattice units, indexed `[x, y]`; populations `[q, x, y]`. `CaseSpec` is SI. Convert only in `physics/case/setup.py` and `physics/fem/units.py`.
- `LBMSolver` defaults (free-slip walls, uniform inlet, zero-gradient outlet) are what the stored benchmarks ran with: changing them changes every benchmark.
- `physics/lbm/kernels.py` functions are numba `@njit`: plain numpy/loops only.
- Benchmark JSONs store `source_sha256` of the solver sources (`source_hash()`): solver edits make `data/benchmarks/*.json` stale. Say so, and regenerate with `/run-benchmarks` when results may change.
- Saved formats are versioned (`CouplingResult` `SCHEMA_VERSION`, `CASE_SCHEMA_VERSION`): bump on change, keep old files loading.
- Engine workers are spawned processes: scripts that start an `Engine` need `if __name__ == "__main__":`.

## Commands

- Scoped tests (what the skills run): `poetry run python -m scripts.select_tests [--fast] --run` picks tests from the diff against the base branch; rules in `scripts/select_tests.py`.
- Fast tests: `poetry run pytest -m "unit or physics"` (includes `tests/unit/test_docs.py`, which fails when README/CLAUDE.md name a missing path, symbol or CLI flag). Full: `poetry run pytest` (`benchmark` reads stored results, `ui` needs Playwright Chromium).
- Lint/format: `poetry run ruff check --fix . && poetry run ruff format .` (a hook formats each edited `.py` file).
- Session start: `.claude/hooks/preflight.sh` (SessionStart hook) checks the Poetry env against `requires-python`, GitHub/origin access, hooks and skills; if it lists problems, tell the user before starting work.
- Deps: `poetry add <pkg>`. Never edit `poetry.lock` or `.env*` by hand (hooks enforce this).

## Style

Google-style docstrings (`Args:`, `Returns:`, `Raises:`, `Attributes:`) on every module, class and public function; ruff `D` rules enforce it (tests exempt).

## Workflow

- `/start-task` (issue → `feat|fix/<issue#>-<slug>` branch; never commit to `main`/`develop`) → `/atomic-commit` per logical unit → `/finish-feature` (review + PR).
- Cloud sessions: ignore the auto-assigned claude/<name> session branch; work and push on the `feat|fix/<issue#>-<slug>` branch from `/start-task`.
- PR titles are Conventional Commits (`feat: …`, `fix: …`, `docs: …`, `refactor: …`): PRs are squash-merged with the title as the commit message.
- Keep sessions small and focused on one task.
