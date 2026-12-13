#!/usr/bin/env bash
# Waits until a run or job on a host has ended (its exit_code file exists), then prints the code
# and the last lines of its log. Exits 0 once the run has ended, whatever its code.
#   bash wait_job.sh <host> <run> [poll seconds, default 300]
# An unreachable host (VPN down) is waited out for up to MAX_UNREACHABLE_H hours (default 24);
# after that it exits 1.
. "$(dirname "$0")/common.sh"
[ $# -ge 2 ] || usage
PY=$(venv_python) || exit 2
cd "$MAIN_ROOT" || exit 2
host="$1"; run="$2"; poll="${3:-300}"; fails=0
max_fails=$(( ${MAX_UNREACHABLE_H:-24} * 3600 / poll ))
while true; do
    out=$(timeout 120 "$PY" -m scripts.deployment.ec2 exec "$host" -- "cat {root}/runs/$run/exit_code 2>/dev/null; true" 2>&1)
    if [ $? -ne 0 ]; then
        [ $fails -eq 0 ] && echo "$host unreachable at $(date -u +%H:%M) UTC; waiting"
        fails=$((fails + 1))
        [ $fails -ge $max_fails ] && { echo "$host unreachable for ${MAX_UNREACHABLE_H:-24} h: $(echo "$out" | tail -1 | sed -E 's/[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+/<ip>/g')"; exit 1; }
        sleep "$poll"; continue
    fi
    [ $fails -gt 0 ] && echo "$host reachable again at $(date -u +%H:%M) UTC"
    fails=0
    code=$(echo "$out" | grep -v INFO | tail -1 | tr -d '\r ')
    [[ "$code" =~ ^[0-9]+$ ]] && break
    sleep "$poll"
done
echo "$host $run ended with exit code $code at $(date -u +%H:%M) UTC"
timeout 120 "$PY" -m scripts.deployment.ec2 exec "$host" -- "tail -4 {root}/runs/$run/train.log" 2>&1 | grep -v "flash_lips.scripts.deployment" || true
exit 0
