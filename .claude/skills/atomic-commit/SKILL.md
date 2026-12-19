---
name: atomic-commit
description: Stage and create small, atomic Conventional Commits after completing a logical unit of work
---

# Atomic Commit Workflow

1. Run `git status` and `git diff` to inspect all modified and untracked files.
2. Verify the branch name matches `^(feat|fix)/[0-9]+-`. If you are on `main`/`develop` or the branch has no issue number, stop and run `/start-task` first. Extract the issue number `N`.
3. Run the fast tests: `poetry run pytest -m "unit or physics"` (the full suite runs in `/finish-feature`). Skip only if the change touches no Python and no test inputs (e.g. docs or `.claude/` only) and say so.
4. Group changes by **single logical purpose** (e.g., separate refactoring, feature code, and tests if they are independent).
5. Stage only the files for one logical change (`git add <file>`). Never use `git add .` blindly if unrelated changes exist.
6. Commit using Conventional Commits format (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`) with a concise, imperative subject line under 72 characters, and a footer line `Refs #N`.
7. Repeat steps 5–6 until the working tree is clean.
