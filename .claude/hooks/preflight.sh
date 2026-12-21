#!/usr/bin/env bash
# SessionStart: check that the project skills' dependencies work before the first chat.
# stdout is added to Claude's context. Never blocks the session (always exits 0).
cd "${CLAUDE_PROJECT_DIR:-.}" 2>/dev/null || exit 0

fails=()
fail() { fails+=("$1"); }
t() { timeout 20 "$@"; }  # keep a hung network call from stalling start-up

# Python env (finish-feature, run-benchmarks, atomic-commit): one interpreter start.
if ! command -v poetry >/dev/null 2>&1; then
  fail "poetry not on PATH (install Poetry, then run: poetry install)"
else
  py=$(poetry env info -e 2>/dev/null)
  if [[ ! -x $py ]]; then
    fail "no Poetry venv (run: poetry env use python3.15 && poetry install)"
  else
    out=$(t "$py" -c '
import sys, importlib.util as u
ok = sys.version_info >= (3, 15)
miss = [m for m in ("pytest", "ruff", "src") if u.find_spec(m) is None]
print(sys.version.split()[0], ",".join(miss))
sys.exit(0 if ok and not miss else 1)' 2>&1) \
      || fail "Python env: version/missing modules = '$out' (need >=3.15 with pytest, ruff; run: poetry install)"
  fi
fi

# GitHub (start-task, finish-feature): REST must work; GraphQL porcelain is blocked in cloud sessions.
url=$(git remote get-url origin 2>/dev/null)
slug=$(sed -E 's#(\.git)?/*$##; s#.*github\.com[:/]##' <<<"$url")
if [[ -z $url ]]; then
  fail "no git remote 'origin'"
else
  if ! heads=$(t git ls-remote --heads origin develop main 2>/dev/null); then
    fail "cannot reach origin ($url)"
  elif [[ -z $heads ]]; then
    fail "origin has neither develop nor main (start-task bases branches on them)"
  fi
  if ! command -v gh >/dev/null 2>&1; then
    fail "gh CLI not installed"
  elif ! t gh api "repos/$slug" --jq .full_name >/dev/null 2>&1; then
    fail "gh api cannot read repos/$slug (GitHub not connected or no access)"
  fi
fi
command -v jq >/dev/null 2>&1 || fail "jq not installed (the PreToolUse hooks need it)"

# Hook scripts and skill definitions.
for h in .claude/hooks/*.sh; do
  [[ -x $h ]] || fail "$h is not executable (chmod +x $h)"
done
for s in .claude/skills/*/SKILL.md; do
  fm=$(awk 'NR==1 && $0!="---"{exit} NR>1 && $0=="---"{exit} NR>1' "$s")
  grep -q '^name: *[^ ]' <<<"$fm" || fail "$s: frontmatter lacks 'name'"
  grep -q '^description: *[^ ]' <<<"$fm" || fail "$s: frontmatter lacks 'description'"
done

branch=$(git branch --show-current 2>/dev/null)
if ((${#fails[@]} == 0)); then
  echo "Preflight OK: Python env, GitHub ($slug), hooks and skills ready. Branch: ${branch:-detached}."
else
  echo "Preflight found ${#fails[@]} problem(s); project skills may fail until fixed. Tell the user:"
  printf -- '- %s\n' "${fails[@]}"
fi
exit 0
