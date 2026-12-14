#!/usr/bin/env bash
# PreToolUse: block manual edits of .env* and poetry.lock (.env.example is allowed).
# `poetry add|lock|update` stay allowed - they regenerate the lock file legitimately.
input=$(cat)
tool=$(jq -r '.tool_name // empty' <<<"$input")

block() { echo "BLOCKED: $1" >&2; exit 2; }
protected_name='^(poetry\.lock|\.env(\.[A-Za-z0-9_-]+)?)$'

case "$tool" in
  Write|Edit|MultiEdit|NotebookEdit)
    f=$(jq -r '.tool_input.file_path // .tool_input.notebook_path // empty' <<<"$input")
    base=${f##*/}
    [[ $base == .env.example ]] && exit 0
    [[ $base =~ $protected_name ]] && block "'$base' must not be edited manually. Use 'poetry add/lock' for poetry.lock; edit .env yourself."
    ;;
  Bash)
    cmd=$(jq -r '.tool_input.command // empty' <<<"$input")
    cmd=${cmd//.env.example/EXAMPLE}
    token='(^|[/[:space:]"'"'"'=<>])(poetry\.lock|\.env(\.[A-Za-z0-9_-]+)?)([[:space:]"'"'"';|&]|$)'
    writer='(\btee\b|\bsed[[:space:]]+(-[a-zA-Z]*i|--in-place)|\bperl[[:space:]]+-[a-zA-Z]*i|\brm\b|\bmv\b|\bcp\b|\btruncate\b|\bdd\b)'
    # A redirect only counts when it points straight at a protected file.
    redirect='>>?[[:space:]]*["'"'"']?([^[:space:]"'"'"']*/)?(poetry\.lock|\.env(\.[A-Za-z0-9_-]+)?)([[:space:]"'"'"';|&]|$)'
    if { [[ $cmd =~ $token ]] && [[ $cmd =~ $writer ]]; } || [[ $cmd =~ $redirect ]]; then
      block "command appears to modify .env* or poetry.lock. Use 'poetry add/lock'; edit .env yourself."
    fi
    ;;
esac
exit 0
