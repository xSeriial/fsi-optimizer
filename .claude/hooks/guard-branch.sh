#!/usr/bin/env bash
# PreToolUse: keep Claude off main/develop and enforce issue-first branch names.
# Exit 2 + stderr message blocks the tool call.
cd "${CLAUDE_PROJECT_DIR:-.}" 2>/dev/null || exit 0

input=$(cat)
tool=$(jq -r '.tool_name // empty' <<<"$input")
branch=$(git branch --show-current 2>/dev/null)
protected='^(main|develop)$'

block() { echo "BLOCKED: $1" >&2; exit 2; }

case "$tool" in
  Write|Edit|MultiEdit|NotebookEdit)
    [[ $branch =~ $protected ]] || exit 0
    f=$(jq -r '.tool_input.file_path // .tool_input.notebook_path // empty' <<<"$input")
    f=$(realpath -m -- "$f")  # resolve ".." so paths cannot escape the checks below
    # Claude's own user-level files (plans, memory, skills) are not part of the repo.
    # Resolve ~/.claude itself so a symlinked config dir (dotfiles) still matches.
    # realpath -m is GNU coreutils (Linux); stock macOS realpath lacks -m.
    [[ -n $HOME && $f == "$(realpath -m -- "$HOME/.claude")/"* ]] && exit 0
    rel=${f#"$(realpath -m -- "${CLAUDE_PROJECT_DIR:-$PWD}")"/}
    case "$rel" in .claude/*|CLAUDE.md) exit 0 ;; esac  # allow bootstrapping config
    block "'$branch' is protected. Run /start-task to create a GitHub issue and a feat/fix branch first."
    ;;
  Bash)
    cmd=$(jq -r '.tool_input.command // empty' <<<"$input")
    [[ $cmd == *git* ]] || exit 0  # nothing below applies to non-git commands

    # Branch creation must be issue-first: feat|fix/<issue#>-<slug> and the issue must exist.
    re='git[[:space:]]+(switch[[:space:]]+-[cC]|checkout[[:space:]]+-[bB]|branch)[[:space:]]+([^[:space:]-][^[:space:]]*)'
    if [[ $cmd =~ $re ]]; then
      name=${BASH_REMATCH[2]}
      if [[ ! $name =~ ^(feat|fix)/([0-9]+)-[a-z0-9-]+$ ]]; then
        block "branch '$name' must match feat|fix/<issue#>-<slug>. Create a GitHub issue first (/start-task)."
      fi
      n=${BASH_REMATCH[2]}
      [[ $name =~ ^(feat|fix)/([0-9]+)- ]] && n=${BASH_REMATCH[2]}
      # REST (not `gh issue view`, which needs GraphQL); the issues endpoint also
      # returns pull requests, which carry a `pull_request` field and are rejected.
      gh api "repos/{owner}/{repo}/issues/$n" --jq 'select(.pull_request == null) | .number' 2>/dev/null | grep -qx "$n" || block "GitHub issue #$n does not exist. Create it first (/start-task)."
    fi

    # Push checks only look at each `git push` segment (up to ; & | ) a newline
    # or a ` #` comment), so flags of other commands in the same line (e.g.
    # `gh api -f`) don't count. Quotes are dropped so "+x" or "HEAD:main" match.
    rest=$cmd
    seg_re=$'git[[:space:]]+push([^;&|)\n]*)(.*)'
    while [[ $rest =~ $seg_re ]]; do
      push=${BASH_REMATCH[1]}
      rest=${BASH_REMATCH[2]}
      push=${push%%[[:space:]]#*}
      push=" ${push//[\"\']/} "
      # Force pushes are never allowed (flags, short-flag clusters or +refspecs).
      if [[ $push =~ [[:space:]](--force[^[:space:]]*|-[a-zA-Z]*f[a-zA-Z]*|\+[^[:space:]]+)[[:space:]] ]]; then
        block "force push is not allowed."
      fi
      # Pushing to main/develop (explicit target, or bare push while on one).
      if [[ $push =~ [[:space:]:/](main|develop)[[:space:]] ]] || { [[ $branch =~ $protected ]] && ! [[ $push =~ [[:space:]]HEAD:[^[:space:]]+ ]]; }; then
        block "do not push to main/develop. Push a feature branch and open a PR."
      fi
    done
    # History-writing commands while on a protected branch.
    if [[ $branch =~ $protected ]] && [[ $cmd =~ git[[:space:]]+(commit|merge|rebase|cherry-pick|am|reset[[:space:]]+--hard) ]]; then
      block "'$branch' is protected. Run /start-task first."
    fi
    ;;
esac
exit 0
