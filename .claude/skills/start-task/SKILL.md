---
name: start-task
description: Start any new piece of work. Creates a GitHub issue first, then a feat/fix branch named after the issue number. Use before editing any file.
---

# Start Task (issue first, then branch)

Arguments: a short description of the task.

1. Run `git status --short`. If there are unrelated uncommitted changes, stop and ask the user how to handle them.
2. Decide the type: `feat` (new behavior) or `fix` (bug).
3. Create the issue **before** any branch exists:
   `gh api repos/{owner}/{repo}/issues -f title="<imperative title>" -f 'labels[]=<enhancement|bug>' -f body="<context + acceptance criteria>" --jq '.number,.html_url'`
   (REST, not `gh issue create`, which needs GraphQL.) Capture the issue number `N` from the output.
4. Determine the base branch (`develop` if it exists on origin, otherwise `main`), then create the branch from it:
   `git fetch origin && git switch -c <feat|fix>/N-<kebab-slug> origin/<base>`
   (The branch name must match `^(feat|fix)/[0-9]+-[a-z0-9-]+$`; a hook rejects anything else.)
5. Report the issue URL and branch name, then begin the work.

Never create a branch without an issue, and never work on `main` or `develop`.
