---
name: start-task
description: Start any new piece of work. Creates a GitHub issue first, then a feat/fix branch named after the issue number. Use before editing any file.
---

# Start Task (issue first, then branch)

Arguments: a short description of the task.

1. **Sync with GitHub first (mandatory, before anything else):**
   - `git fetch --prune origin`, then `git branch -vv` and
     `gh api "repos/{owner}/{repo}/pulls?state=all&per_page=10" --jq '.[]|"#\(.number) \(.state) merged=\(.merged_at!=null) \(.head.ref)->\(.base.ref)"'`.
   - Delete local branches whose upstream is `gone` and whose PR is merged (`git branch -d <name>`; never `-D` without asking).
   - Never base new work on a branch that is already merged or deleted on the remote. If the new task depends on an open, unmerged PR, tell the user and ask before stacking on it.
   - Report what changed on the remote since the last session (merged PRs, new commits on the base branch).
2. Run `git status --short`. If there are unrelated uncommitted changes, stop and ask the user how to handle them.
3. Decide the type: `feat` (new behavior) or `fix` (bug).
4. Create the issue **before** any branch exists:
   `gh api repos/{owner}/{repo}/issues -f title="<imperative title>" -f 'labels[]=<enhancement|bug>' -f body="<context + acceptance criteria>" --jq '.number,.html_url'`
   (REST, not `gh issue create`, which needs GraphQL.) Capture the issue number `N` from the output.
5. Determine the base branch (`develop` if it exists on origin, otherwise `main`), then create the branch from it:
   `git switch -c <feat|fix>/N-<kebab-slug> origin/<base>`
   (The branch name must match `^(feat|fix)/[0-9]+-[a-z0-9-]+$`; a hook rejects anything else.)
6. Report the issue URL and branch name, then begin the work.

Never create a branch without an issue, and never work on `main` or `develop`.
