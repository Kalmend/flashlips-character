"""
Terminate the hosting RunPod from inside the pod (after training finishes).

This avoids idle GPU billing when your local machine is unavailable. Intended
flow: ``remote_train train`` lays down ``output/runpod/enable_auto_stop`` and
``pod_id.txt`` on the persistent volume and exports ``RUNPOD_API_KEY`` for this
single follow-up invocation only.

Safety: skips unless the sentinel file exists (so local bare-metal runs never trigger this).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    ap = argparse.ArgumentParser(description="RunPod post-training GPU shutdown")
    ap.add_argument("--exit-code", type=int, default=0, help="Train process exit code (logged only)")
    args = ap.parse_args()

    root = _repo_root()
    meta_dir = root / "output" / "runpod"
    marker = meta_dir / "enable_auto_stop"
    pod_file = meta_dir / "pod_id.txt"

    if not marker.exists():
        logging.info(
            "No %s — auto-stop disabled (local run or invoked with --no-auto-stop-gpu).",
            marker,
        )
        return 0

    if not pod_file.exists():
        logging.error("pod_id.txt missing under %s; cannot terminate pod.", meta_dir)
        return 1

    pod_id = pod_file.read_text(encoding="utf-8").strip()
    if not pod_id:
        logging.error("pod_id.txt empty; refusing to terminate.")
        return 1

    api_key = os.environ.get("RUNPOD_API_KEY")
    if not api_key:
        logging.error(
            "RUNPOD_API_KEY not set in environment — cannot terminate pod from inside the pod.\n"
            "Keep hourly billing off by stopping the pod from the dashboard or shorten training."
        )
        return 1

    try:
        import runpod
    except ImportError:
        logging.error("runpod package not installed in this Python environment.")
        return 1

    runpod.api_key = api_key
    logging.info(
        "Auto-stop GPU: terminating pod %s after training (train exit=%s)...",
        pod_id,
        args.exit_code,
    )
    try:
        runpod.terminate_pod(pod_id)
    except Exception:
        logging.exception(
            "RunPod terminate_pod failed — stop the pod manually in the dashboard to avoid idle GPU billing."
        )
        return 1

    marker.unlink(missing_ok=True)
    logging.info(
        "Pod termination requested successfully. Hourly GPU billing should stop shortly; checkpoints remain on your network volume."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
