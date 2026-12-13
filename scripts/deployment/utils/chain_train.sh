#!/usr/bin/env bash
# Waits for a run or job on a host to end (any exit code), sleeps <head start> seconds so that
# other chains waiting on the same job (a scoring job, say) launch first, then launches a training
# run (ec2 train) from git revision <rev> on the first free GPU.
#   bash chain_train.sh <host> <job to wait for> <head start, s> <run name> <rev> -- <train args ...>
# MODULE=<python module> trains that module instead of Stage 1 (ec2 train --module).
# The launch checks <rev> out in the shared worktree (CHAIN_WORKTREE, see common.sh) under the
# lock of wt_lock.sh, and retries every 10 minutes for up to 10 hours while no GPU is free or the
# host is unreachable. Exit codes: 1 the host stayed unreachable while waiting, 2 the worktree has
# changes, 3 the launch failed, 4 no launch in 10 hours.
. "$(dirname "$0")/common.sh"
. "$UTILS_DIR/wt_lock.sh"
[ $# -ge 5 ] || usage
host="$1"; wait_run="$2"; head_start="$3"; run="$4"; rev="$5"; shift 5
[ "$1" = "--" ] && shift
PY=$(venv_python) || exit 2
[ -d "$CHAIN_WORKTREE" ] || { echo "no worktree at $CHAIN_WORKTREE: git worktree add --detach <path>, or set FLASH_LIPS_CHAIN_WORKTREE"; exit 2; }

bash "$UTILS_DIR/wait_job.sh" "$host" "$wait_run" 300 || exit 1
sleep "$head_start"
for attempt in $(seq 1 60); do
  wt_lock
  cd "$CHAIN_WORKTREE" || exit 2
  if [ "$(git rev-parse HEAD)" != "$(git rev-parse "$rev")" ]; then
    [ -z "$(git status --porcelain)" ] || { echo "worktree has changes; not launching $run"; exit 2; }
    git checkout --detach -q "$rev" || exit 2
  fi
  module_opt=(); [ -n "$MODULE" ] && module_opt=(--module "$MODULE")
  launch=$(timeout 300 "$PY" -m scripts.deployment.ec2 train "$host" --run "$run" "${module_opt[@]}" -- "$@" 2>&1)
  rc=$?
  launched_from=$(git rev-parse --short HEAD)
  wt_unlock
  if echo "$launch" | grep -q NO_FREE_GPU; then
    [ "$attempt" = 1 ] && echo "no free GPU at $(date -u +%H:%M) UTC; retrying every 10 min"
    sleep 600; continue
  fi
  if [ $rc -ne 0 ] && echo "$launch" | grep -q "Cannot reach"; then
    echo "$host unreachable at launch, $(date -u +%H:%M) UTC; retrying in 10 min"
    sleep 600; continue
  fi
  echo "$launch" | grep -v "flash_lips.scripts.deployment" | tail -3
  [ $rc -eq 0 ] || { echo "launch of $run failed at $(date -u +%H:%M) UTC"; exit 3; }
  echo "$run launched on $host from $launched_from at $(date -u +%H:%M) UTC"
  exit 0
done
echo "no free GPU for $run after 10 h; giving up at $(date -u +%H:%M) UTC"; exit 4
