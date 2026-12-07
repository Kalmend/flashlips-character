#!/bin/bash
# Idle watchdog for an EC2 training host.
#
# Stops the instance with `shutdown -h now` after IDLE_MINUTES with no training process
# and no SSH (or SSM) session. The hosts' shutdown behaviour is "stop", so the EBS disk
# is kept. It runs on the host itself, so a host stops even when nobody's AWS credentials
# are valid and the machine that started it is asleep.
#
# Run every minute, as root, by flash-lips-idle-watchdog.timer.
# Settings: /etc/flash-lips/idle-watchdog.conf (IDLE_MINUTES, DRY_RUN).
# /run/flash-lips/idle-watchdog.override is read after it when present. /run is a tmpfs,
# so an override (a short IDLE_MINUTES for a test, or DRY_RUN=1) ends at the next stop.
# Arguments override both: --dry-run, --idle-minutes N.
#
# Activity:
#   - an SSH session: an `sshd: <user>@<tty|notty>` process (interactive or not), or an
#     SSH login in the last LOGIN_WINDOW_SECONDS (short commands that end between checks);
#   - an SSM session: an ssm-session-worker process;
#   - a training run: a process whose environment has FLASH_LIPS_RUN (set by the run launcher);
#   - any GPU compute process (nvidia-smi), whoever started it.
# The last active time is kept in /var/lib/flash-lips-watchdog/last_active and is never
# earlier than the boot time, so a host that was stopped idle gets a full period after boot.
# Each check writes a one-line summary to /var/lib/flash-lips-watchdog/status.
set -u

CONF=/etc/flash-lips/idle-watchdog.conf
OVERRIDE=/run/flash-lips/idle-watchdog.override
STATE_DIR=/var/lib/flash-lips-watchdog
# Longer than the timer's period, so every login is seen by at least one check.
LOGIN_WINDOW_SECONDS=90

if [ ! -r "$CONF" ]; then
    echo "flash-lips-idle-watchdog: missing $CONF" >&2
    exit 1
fi
DRY_RUN=0
. "$CONF"
if [ -r "$OVERRIDE" ]; then
    . "$OVERRIDE"
fi
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        --idle-minutes) IDLE_MINUTES="$2"; shift ;;
        *) echo "flash-lips-idle-watchdog: unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done
case "${IDLE_MINUTES:-}" in
    ''|*[!0-9]*) echo "flash-lips-idle-watchdog: IDLE_MINUTES must be a whole number, got '${IDLE_MINUTES:-}'" >&2; exit 1 ;;
esac

reasons=""

ssh_sessions=$(pgrep -c -f '^sshd(-session)?: [^ ]+@' || true)
if [ "${ssh_sessions:-0}" -gt 0 ]; then
    reasons="$reasons ssh=$ssh_sessions"
fi

recent_logins=$(journalctl -q -t sshd -t sshd-session --since "-${LOGIN_WINDOW_SECONDS}s" 2>/dev/null | grep -c 'Accepted ' || true)
if [ "${recent_logins:-0}" -gt 0 ]; then
    reasons="$reasons ssh_logins=$recent_logins"
fi

ssm_sessions=$(pgrep -c -f 'ssm-session-worker' || true)
if [ "${ssm_sessions:-0}" -gt 0 ]; then
    reasons="$reasons ssm=$ssm_sessions"
fi

run_procs=0
for env_file in /proc/[0-9]*/environ; do
    if grep -qz '^FLASH_LIPS_RUN=' "$env_file" 2>/dev/null; then
        run_procs=$((run_procs + 1))
    fi
done
if [ "$run_procs" -gt 0 ]; then
    reasons="$reasons run_processes=$run_procs"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    gpu_procs=$(timeout 30 nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]' || true)
    if [ "${gpu_procs:-0}" -gt 0 ]; then
        reasons="$reasons gpu_processes=$gpu_procs"
    fi
fi

mkdir -p "$STATE_DIR"
chmod 755 "$STATE_DIR"
now=$(date +%s)
boot=$((now - $(cut -d. -f1 /proc/uptime)))
if [ -n "$reasons" ]; then
    echo "$now" > "$STATE_DIR/last_active"
fi
last_active=$(cat "$STATE_DIR/last_active" 2>/dev/null || echo 0)
case "$last_active" in ''|*[!0-9]*) last_active=0 ;; esac
if [ "$last_active" -lt "$boot" ]; then
    last_active=$boot
fi
idle_seconds=$((now - last_active))
limit_seconds=$((IDLE_MINUTES * 60))

summary="checked=$now active=${reasons:- none} idle_seconds=$idle_seconds idle_minutes=$IDLE_MINUTES dry_run=$DRY_RUN"
echo "$summary" > "$STATE_DIR/status.tmp" && mv "$STATE_DIR/status.tmp" "$STATE_DIR/status"
chmod 644 "$STATE_DIR/status"

if [ -n "$reasons" ]; then
    echo "active:$reasons"
    exit 0
fi
echo "idle for $((idle_seconds / 60)) of $IDLE_MINUTES minutes"
if [ "$idle_seconds" -ge "$limit_seconds" ]; then
    if [ "$DRY_RUN" = "1" ]; then
        echo "DRY RUN: idle for $((idle_seconds / 60)) min >= $IDLE_MINUTES min; would run: shutdown -h now"
    else
        echo "idle for $((idle_seconds / 60)) min >= $IDLE_MINUTES min; stopping the instance"
        shutdown -h now "flash-lips idle watchdog: idle for $IDLE_MINUTES minutes"
    fi
fi
