---
name: run-benchmarks
description: Regenerate the stored LBM-IBM benchmark results in data/benchmarks after solver or geometry changes, and check whether they are stale. Use when solver sources changed or benchmark tests warn about a source hash.
---

# Run Benchmarks

The tests in `tests/benchmarks` only **read** stored results in `data/benchmarks/`.
Each result stores a `source_sha256` of the solver sources. When it no longer matches,
the tests emit a warning ("sources changed since this benchmark was generated"); they
do not fail.

Hashed sources (`SOLVER_MODULES` in `src/physics/benchmarks/common.py`):
`physics/lbm/{lattice,boundaries,ibm,kernels,solver}.py` and `geometry/{base,primitives,naca}.py`,
plus the runner itself (`benchmarks/airfoil.py`, or `benchmarks/{cylinder,wake}.py`).

## 1. Check staleness

`poetry run pytest -m benchmark -W error::UserWarning -q`. Stale results then show up as fixture-setup errors; the cylinder hash is checked by both `test_cylinder_re40.py` and `test_niu2006.py`. Running the tests without the flag only prints a warning.

## 2. Regenerate (ask the user first for the long runs)

| Result files | Command | Cost |
|---|---|---|
| `naca0012_re100_a{m4,0,4,8}.{json,png}` | `poetry run python -m src.physics.benchmarks.airfoil` | ~5 s per angle |
| `cylinder_re40.{json,png}` | `poetry run python -m src.physics.benchmarks.cylinder` | minutes |
| `cylinder_re{20,40}_nx800_ny800_x320.{json,png}` | `poetry run python -m src.physics.benchmarks.cylinder --preset niu2006 --re 20` (and `--re 40`) | long: 800×800 lattice |

Run them in the background (`run_in_background`) and wait for the notification.

## 3. Compare before committing

- Run `git diff data/benchmarks/*.json`. If the change was only a refactor, every number (`cd`, `cl`, `steps`, recirculation length, …) must be identical and only `source_sha256` may change. If anything else moved, stop and report it.
- If physics changed on purpose, report the old → new values in the commit body.
- Run `poetry run pytest -m benchmark`.

## 4. Commit

Commit only the `.json` and `.png` files (`.npz` dumps are git-ignored), as a separate commit:
`chore: regenerate benchmark results`, with the `Refs #N` footer.
