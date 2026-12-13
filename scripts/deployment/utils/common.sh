# Sourced by the chaining and watcher scripts in this folder. Sets:
#   REPO_ROOT       the checkout this folder belongs to (three levels above it)
#   MAIN_ROOT       the main checkout: REPO_ROOT itself, or the checkout that REPO_ROOT is a
#                   linked worktree of. The scripts run the ec2 tool's reads (exec) from it.
#   CHAIN_WORKTREE  the git worktree that chained launches check out and launch from:
#                   $FLASH_LIPS_CHAIN_WORKTREE, by default <main checkout>/../flashlips-character-wt
# and defines:
#   venv_python     prints the venv's python (.venv/Scripts/python.exe on Windows,
#                   .venv/bin/python elsewhere) of REPO_ROOT or MAIN_ROOT, or fails
#   usage           prints the calling script's opening comment and exits 2
UTILS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$UTILS_DIR/../../.." && pwd)"
MAIN_ROOT="$REPO_ROOT"
_common_dir=$(git -C "$REPO_ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null) \
  && [ "$(basename "$_common_dir")" = ".git" ] && MAIN_ROOT="$(cd "$(dirname "$_common_dir")" && pwd)"
unset _common_dir
CHAIN_WORKTREE="${FLASH_LIPS_CHAIN_WORKTREE:-$(dirname "$MAIN_ROOT")/flashlips-character-wt}"

venv_python() {
  local root p
  for root in "$REPO_ROOT" "$MAIN_ROOT"; do
    for p in "$root/.venv/Scripts/python.exe" "$root/.venv/bin/python"; do
      [ -f "$p" ] && { echo "$p"; return 0; }
    done
  done
  echo "No venv python in $REPO_ROOT/.venv or $MAIN_ROOT/.venv (Scripts/python.exe or bin/python)" >&2
  return 1
}

usage() {
  sed -n '1{/^#!/d;}; /^#/!q; s/^# \{0,1\}//p' "$0" >&2
  exit 2
}
