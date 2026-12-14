#!/usr/bin/env bash
# PostToolUse: auto-fix, format and lint edited Python files with ruff.
# Unfixable lint errors are reported on stderr with exit 2 so Claude fixes them.
cd "${CLAUDE_PROJECT_DIR:-.}" 2>/dev/null || exit 0

f=$(jq -r '.tool_input.file_path // .tool_input.notebook_path // empty')
[[ $f == *.py && -f $f ]] || exit 0

command -v poetry >/dev/null 2>&1 || exit 0
poetry run ruff --version >/dev/null 2>&1 || exit 0   # ruff not installed yet: skip quietly

lint_out=$(poetry run ruff check --fix "$f" 2>&1); lint_rc=$?
poetry run ruff format "$f" >/dev/null 2>&1

if [[ $lint_rc -ne 0 ]]; then
  echo "ruff found issues in $f that could not be auto-fixed:" >&2
  echo "$lint_out" >&2
  exit 2
fi
exit 0
