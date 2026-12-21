---
name: finish-feature
description: Run final tests, trigger an isolated subagent code review, and open a Pull Request that closes the task's GitHub issue.
---

# Finish Feature & Open PR

1. Extract the issue number `N` from the branch name (`^(feat|fix)/N-`). Verify it with `gh api repos/{owner}/{repo}/issues/N` (GET only; it must exist and not be a pull request). If there is no issue, stop and tell the user.
2. Ensure all changes are committed atomically via `/atomic-commit` and `git status` is clean.
3. Run the tests the branch needs: `poetry run python -m scripts.select_tests --run`. It picks targets from the diff against the base branch (full suite for `src/geometry`, `src/physics`, config and unknown paths; see `scripts/select_tests.py`) and runs them. Fix any failures before proceeding. Keep its `#` reason lines for the PR body. Run the full `poetry run pytest` instead only if the user asks; CI runs it on every PR anyway.
4. Spawn the `pr-reviewer` subagent to inspect the full diff against the base branch (`develop` if it exists, otherwise `main`).
5. Fix any critical bugs, missing edge cases, or security issues flagged by `pr-reviewer`, creating a clean atomic commit for any fixes.
6. Push the current branch to origin (`git push -u origin HEAD`).
7. **Title:** PRs are squash-merged and the PR title becomes the commit on the base branch, so it must be a Conventional Commit subject: `<type>: <imperative summary>`, under 72 characters, lowercase type from `feat|fix|docs|refactor|test|chore|perf`, no trailing period, no issue number (GitHub appends `(#PR)`). Pick the type of the dominant change, not the branch prefix (e.g. a `feat/` branch that only touches docs is `docs:`).
8. **Body:** write it to a file in the scratchpad, then open the PR via REST (`gh pr create` needs GraphQL, which Claude Code sessions block):
   `gh api repos/{owner}/{repo}/pulls -f title="<type>: ..." -f head=<branch> -f base=<develop|main> -F body=@<file> --jq .html_url`
   Target `develop` (or `main` if `develop` does not exist). The body must contain:
   - A clear summary of what changed and why.
   - `Closes #N` on its own line.
   - A list of the atomic commits included.
   - Verification steps / test results for human review, including which tests ran and why (the `select_tests` reason lines).
9. Output the PR URL so the user can review it. **Never merge the PR.**
