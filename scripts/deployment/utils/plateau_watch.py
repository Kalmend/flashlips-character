"""Watch a Stage 1 run's EMA sync check and report when it levels off (alert only; never stops a run).

The run levels off at epoch e (>= 2W) when the means of the last W epochs and of the W before
differ by less than DS in cross-driven Sync-C, and by less than DR both in cross-driven r with the
driver and in r with the edited frame. On finished runs it fired close to where each ended
(docs/tickets/experiments/tickets/EX-18-self-reconstruction-against-cross-reconstruction/README.md,
"the level-off rule").

Every POLL_S seconds it reads the run's train.log on the host (the trainer's "EMA sync:" lines,
one per epoch, counted in order) with the ec2 tool's exec. It prints one line and exits when the
run levels off, when it ends, or after 30 minutes with the host unreachable (exit 1).

Usage: python scripts/deployment/utils/plateau_watch.py <host> <run>
"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from scripts.deployment.env_file import main_checkout_root  # noqa: E402

W, DS, DR = 10, 0.15, 0.02
POLL_S = 300
UNREACHABLE_POLLS = 6
LINE = re.compile(r"INFO - EMA sync: .*?cross: Sync-C=([\d.]+), spread ratio=[\d.]+, r=([\d.-]+), r with edited frame=([\d.-]+)")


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
    args = parser.parse_args()
    host, run = args.host, args.run

    main_root = main_checkout_root(REPO_ROOT) or REPO_ROOT
    python = venv_python(REPO_ROOT, main_root)
    remote = (f"cd {{root}}/runs/{run} && {{ test -f exit_code && echo EXIT=$(cat exit_code); "
              f"grep -a 'INFO - EMA sync:' train.log; true; }}")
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
        a = np.array([tuple(map(float, m.groups())) for m in LINE.finditer(out.stdout)])
        for e in range(2 * W, len(a) + 1):
            d = np.abs(a[e - W:e].mean(0) - a[e - 2 * W:e - W].mean(0))
            if d[0] < DS and d[1] < DR and d[2] < DR:
                m = a[e - W:e].mean(0)
                print(f"{run} at {time.strftime('%H:%M', time.gmtime())} UTC: LEVELLED OFF at epoch {e} "
                      f"(last {W} epochs' mean cross Sync-C {m[0]:.2f}, r {m[1]:.3f}, r with edited frame {m[2]:.3f}; "
                      f"changes {d[0]:.2f} / {d[1]:.3f} / {d[2]:.3f})", flush=True)
                sys.exit(0)
        if "EXIT=" in out.stdout:
            print(f"{run}: ended after {len(a)} epochs without levelling off", flush=True)
            sys.exit(0)
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
