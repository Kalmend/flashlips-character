#!/usr/bin/env bash
# Waits for a run or job on a host to end with exit code 0, then launches a job there from git
# revision <rev>, on the first free GPU (none with CHAIN_GPU=none): bash -c "<script file's text>" followed by the given
# arguments. The first of them becomes the script's $0 (any name); ec2 placeholders such as {out}
# work in all of them. The script file is read once the awaited job has ended.
#   bash chain_job.sh <host> <job to wait for> <next job name> <rev> <script file> [<$0> args ...]
# The launch checks <rev> out in the shared worktree (CHAIN_WORKTREE, see common.sh) under the
# lock of wt_lock.sh, and retries every 10 minutes for up to 10 hours while no GPU is free or the
# host is unreachable. Exit codes: 1 the host stayed unreachable while waiting, 2 the awaited job
# did not end with 0 or the worktree has changes, 3 the launch failed, 4 no launch in 10 hours.
. "$(dirname "$0")/common.sh"
. "$UTILS_DIR/wt_lock.sh"
[ $# -ge 5 ] || usage
host="$1"; wait_run="$2"; next="$3"; rev="$4"; script="$5"; shift 5
PY=$(venv_python) || exit 2
[ -f "$script" ] || { echo "no script file $script"; exit 2; }
[ -d "$CHAIN_WORKTREE" ] || { echo "no worktree at $CHAIN_WORKTREE: git worktree add --detach <path>, or set FLASH_LIPS_CHAIN_WORKTREE"; exit 2; }

bash "$UTILS_DIR/wait_job.sh" "$host" "$wait_run" 120 || exit 1
code=""
for attempt in $(seq 1 30); do
  code=$(cd "$MAIN_ROOT" && timeout 120 "$PY" -m scripts.deployment.ec2 exec "$host" -- "cat {root}/runs/$wait_run/exit_code" 2>/dev/null | tail -1 | tr -d '\r ')
  [[ "$code" =~ ^[0-9]+$ ]] && break
  sleep 60
done
[ "$code" = "0" ] || { echo "$wait_run ended with code '$code'; not launching $next"; exit 2; }

body=$(cat "$script")
gpu=(--gpu auto); [ "${CHAIN_GPU:-auto}" = none ] && gpu=()
for attempt in $(seq 1 60); do
  wt_lock
  cd "$CHAIN_WORKTREE" || exit 2
  if [ "$(git rev-parse HEAD)" != "$(git rev-parse "$rev")" ]; then
    [ -z "$(git status --porcelain)" ] || { echo "worktree has changes; not launching $next"; exit 2; }
    git checkout --detach -q "$rev" || exit 2
  fi
  launch=$(timeout 300 "$PY" -m scripts.deployment.ec2 job "$host" --name "$next" "${gpu[@]}" -- bash -c "$body" "$@" 2>&1)
  rc=$?
  launched_from=$(git rev-parse --short HEAD)
  wt_unlock
  if echo "$launch" | grep -q NO_FREE_GPU; then
    [ "$attempt" = 1 ] && echo "no free GPU for $next at $(date -u +%H:%M) UTC; retrying every 10 min"
    sleep 600; continue
  fi
  if [ $rc -ne 0 ] && echo "$launch" | grep -q "Cannot reach"; then
    echo "$host unreachable at launch, $(date -u +%H:%M) UTC; retrying in 10 min"
    sleep 600; continue
  fi
  echo "$launch" | grep -v "flash_lips.scripts.deployment" | tail -2
  [ $rc -eq 0 ] || { echo "launch of $next failed at $(date -u +%H:%M) UTC"; exit 3; }
  echo "$next launched on $host from $launched_from at $(date -u +%H:%M) UTC"
  exit 0
done
echo "could not launch $next in 10 h; giving up at $(date -u +%H:%M) UTC"; exit 4
