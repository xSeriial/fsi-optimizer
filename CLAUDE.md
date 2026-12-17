# Project Rules (Python / Poetry)

## Description

A CFD-FEM Fluid-Solid-Interaction tool with agentic optimization loops.

## Folder Structure

```
fsi-optimizer/
├── CLAUDE.md # Context and architectural rules
├── pyproject.toml # Dependencies
├── README.md # Basic Project information and status
├── data # Local object store & state (git-ignored, except tracked data/benchmarks results)
├── src
│   ├── agents # Orchestration and evals of optimization agents
│   ├── engine # System-design layer (Async and persistance)
│   ├── geometry # Parametric CAD / Signed- Distance-Field generator
│   ├── mcp_server # MCP interface
│   ├── physics # Physics engines (LBM, FEM, coupler)
│   ├── ui # NiceGUI web app (case editor, live runs, results)
│   └── visualization # Plots, reports and live monitoring (matplotlib)
└── tests # Unit and Physics validation tests (pytest)
```

## Commands

- Install/Deps: `poetry add <pkg>` (never edit `poetry.lock` manually)
- Test: `poetry run pytest`
- Lint & Format: `poetry run ruff check --fix . && poetry run ruff format .`

## Code Style

- **Always use Google style docstrings** (`Args:`, `Returns:`, `Raises:`, `Attributes:`) for every module, class and public function/method, in all current and future tasks. Ruff enforces this (`D` rules, `convention = "google"`; tests are exempt).

## Git & Feature Workflow

- **Never commit directly to `main` or `develop`.** Before editing anything, run `/start-task` to create a GitHub issue, then a branch `feat/<issue#>-<slug>` or `fix/<issue#>-<slug>`. Never create a branch without an issue (a hook enforces this).
- Never hand-edit `.env*` or `poetry.lock` (hooks enforce this). Python files are auto-formatted with ruff after each edit.
- Keep sessions small and focused on one task.
- When a logical unit of work passes tests, invoke `/atomic-commit`.
- When a feature is complete, invoke `/finish-feature` to run a subagent review and open a PR.
