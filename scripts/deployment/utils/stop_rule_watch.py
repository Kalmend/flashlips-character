"""Watch a Stage 1 run's per-epoch sync check and report when the early-stop rule trips.

The rule: from epoch GATE on, STREAK consecutive epochs with live self-driven Sync-C below
SYNC_C_FLOOR and live cross-driven r with the driver below R_FLOOR. Epochs before the gate count
towards the streak. Calibration: a run that never learned sync never exceeded Sync-C 3.31 or
r 0.15, while the runs that learned read Sync-C >= 4.79 from epoch 1 and >= 5.84 from epoch 2
(docs/tickets/experiments/tickets/EX-18-self-reconstruction-against-cross-reconstruction/README.md,
"an early-stop alert").

Every POLL_S seconds it reads the run's train.log on the host (the trainer's "Sync:" lines, one
per epoch, counted in order) with the ec2 tool's exec. It prints one line and exits when the rule
trips, when the run ends, or after 30 minutes with the host unreachable (exit 1). It only alerts:
it never stops a run.

Usage: python scripts/deployment/utils/stop_rule_watch.py <host> <run> [gate, default 10]
"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from scripts.deployment.env_file import main_checkout_root  # noqa: E402

SYNC_C_FLOOR = 4.0
R_FLOOR = 0.3
STREAK = 3
GATE = 10
POLL_S = 300
UNREACHABLE_POLLS = 6
LINE = re.compile(r"INFO - Sync: Sync-C=([\d.]+).*?cross: Sync-C=([\d.]+).*?, r=([\d.-]+)")


def venv_python(*roots: Path) -> Path:
    """The venv's python of the first root that has one (Windows or POSIX layout)."""
    for root in roots:
        for candidate in (root / ".venv" / "Scripts" / "python.exe", root / ".venv" / "bin" / "python"):
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"No venv python in {', '.join(str(r / '.venv') for r in roots)} "
                            "(Scripts/python.exe or bin/python)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("host")
    parser.add_argument("run")
    parser.add_argument("gate", nargs="?", type=int, default=GATE, help=f"first epoch that can trip the rule (default {GATE})")
    args = parser.parse_args()
    host, run, gate = args.host, args.run, args.gate

    main_root = main_checkout_root(REPO_ROOT) or REPO_ROOT
    python = venv_python(REPO_ROOT, main_root)
    remote = (f"cd {{root}}/runs/{run} && {{ test -f exit_code && echo EXIT=$(cat exit_code); "
              f"grep -a ' - INFO - Sync:' train.log; true; }}")
    fails = 0
    while True:
        try:
            out = subprocess.run([str(python), "-m", "scripts.deployment.ec2", "exec", host, "--", remote],
                                 cwd=main_root, capture_output=True, text=True, timeout=120)
            ok = out.returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
        if not ok:
            fails += 1
            if fails >= UNREACHABLE_POLLS:
                print(f"{run}: {host} unreachable for {UNREACHABLE_POLLS * POLL_S // 60} min", flush=True)
                sys.exit(1)
            time.sleep(POLL_S)
            continue
        fails = 0
        readings = [(float(m[1]), float(m[3])) for m in LINE.finditer(out.stdout)]
        streak = 0
        for epoch, (sync_c, r) in enumerate(readings, start=1):
            streak = streak + 1 if (sync_c < SYNC_C_FLOOR and r < R_FLOOR) else 0
            if epoch >= gate and streak >= STREAK:
                last = ", ".join(f"{s:.2f}/{c:.2f}" for s, c in readings[epoch - STREAK:epoch])
                print(f"{run} at {time.strftime('%H:%M', time.gmtime())} UTC: STOP RULE TRIPPED at epoch "
                      f"{epoch} (self Sync-C / cross r, last {STREAK}: {last})", flush=True)
                sys.exit(0)
        if "EXIT=" in out.stdout:
            print(f"{run}: ended after {len(readings)} epochs without tripping the rule", flush=True)
            sys.exit(0)
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
