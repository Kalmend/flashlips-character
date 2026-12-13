#!/usr/bin/env bash
# Reports when a host's free disk on / falls below a threshold: reads it every 10 minutes, and
# prints one line and exits 0 once it is below. A reading that fails (host unreachable) is skipped.
#   bash disk_watch.sh <host> <threshold, GB>
. "$(dirname "$0")/common.sh"
[ $# -ge 2 ] || usage
PY=$(venv_python) || exit 2
cd "$MAIN_ROOT" || exit 2
host=$1; min=$2
while true; do
  free=$(timeout 120 "$PY" -m scripts.deployment.ec2 exec "$host" -- "df -BG --output=avail / | tail -1" 2>/dev/null | tr -dc '0-9')
  if [ -n "$free" ] && [ "$free" -lt "$min" ]; then echo "$host free disk ${free} GB at $(date -u +%H:%M) UTC (below ${min} GB)"; exit 0; fi
  sleep 600
done
