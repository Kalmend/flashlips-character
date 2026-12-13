# Sourced by the chain scripts after common.sh: one launch at a time from the shared worktree,
# since a launch snapshots whatever the worktree holds and another chain may check out another
# revision. The lock is a directory: $FLASH_LIPS_CHAIN_LOCK, by default
# output/chain/wt_launch.lock in the main checkout (gitignored), so that chains started from any
# checkout of the repository share it.
#   wt_lock; ...checkout and launch...; wt_unlock
WT_LOCK="${FLASH_LIPS_CHAIN_LOCK:-$MAIN_ROOT/output/chain/wt_launch.lock}"
wt_lock() {
  mkdir -p "$(dirname "$WT_LOCK")"
  until mkdir "$WT_LOCK" 2>/dev/null; do
    # A lock older than 15 minutes belongs to a killed chain
    [ -n "$(find "$WT_LOCK" -maxdepth 0 -mmin +15 2>/dev/null)" ] && rmdir "$WT_LOCK" 2>/dev/null
    sleep 10
  done
  trap 'rmdir "$WT_LOCK" 2>/dev/null' EXIT
}
wt_unlock() { rmdir "$WT_LOCK" 2>/dev/null; trap - EXIT; }
