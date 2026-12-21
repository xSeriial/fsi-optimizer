#!/usr/bin/env bash
# SessionStart: check that the project skills' dependencies work before the first chat.
# stdout is added to Claude's context. Never blocks the session (always exits 0).
cd "${CLAUDE_PROJECT_DIR:-.}" 2>/dev/null || exit 0

fails=()
fail() { fails+=("$1"); }
export GIT_TERMINAL_PROMPT=0  # fail fast instead of waiting on a credential prompt
# Keep a hung call from stalling start-up (`timeout` is GNU coreutils; absent on stock macOS).
if command -v timeout >/dev/null 2>&1; then t() { timeout 20 "$@"; }; else t() { "$@"; }; fi

# Python env (finish-feature, run-benchmarks, atomic-commit): one interpreter start.
if ! command -v poetry >/dev/null 2>&1; then
  fail "poetry not on PATH (install Poetry, then run: poetry install)"
else
  py=$(t poetry env info -e 2>/dev/null)
  if [[ ! -x $py ]]; then
    fail "no Poetry venv (run: poetry install)"
  else
    # Minimum version comes from pyproject.toml's requires-python (">=X.Y...").
    if ! out=$(t "$py" -c '
import re, sys, tomllib, importlib.util as u
spec = tomllib.load(open("pyproject.toml", "rb"))["project"]["requires-python"]
m = re.search(r">=\s*(\d+)\.(\d+)", spec)
need = (int(m[1]), int(m[2])) if m else (0, 0)
probs = []
if sys.version_info[:2] < need:
    probs.append(f"Python {sys.version.split()[0]} < {need[0]}.{need[1]} ({spec})")
miss = [x for x in ("pytest", "ruff", "src") if u.find_spec(x) is None]
if miss:
    probs.append("missing modules: " + ", ".join(miss))
print("; ".join(probs))
sys.exit(1 if probs else 0)' 2>&1); then
      fail "Python env: ${out:-check failed} (fix: poetry env use python3.X && poetry install)"
    fi
  fi
fi

# GitHub (start-task, finish-feature): REST must work; GraphQL porcelain is blocked in cloud sessions.
url=$(git remote get-url origin 2>/dev/null)
# owner/repo = last two path segments; works for https, SSH and proxy (…/git/owner/repo) remotes.
slug=$(sed -E 's#(\.git)?/*$##; s#.*[:/]([^:/]+/[^:/]+)$#\1#' <<<"$url")
if [[ -z $url ]]; then
  fail "no git remote 'origin'"
else
  if ! heads=$(t git ls-remote --heads origin develop main 2>/dev/null); then
    fail "cannot reach origin ($slug)"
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
  fm=$(awk '{sub(/\r$/, "")} NR==1 && $0!="---"{exit} NR>1 && $0=="---"{exit} NR>1' "$s")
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
