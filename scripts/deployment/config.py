"""
RunPod deployment configuration for flash_lips remote training.

Override any value by setting the corresponding environment variable
or by passing CLI flags to remote_train.py.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Load .env early so all os.environ.get() calls below pick up the values.
# This mirrors what pod_manager.init_runpod() does, but here we need it at
# import time because module-level constants (e.g. SSH_KEY_PATH) are
# evaluated before init_runpod() is ever called.
# ---------------------------------------------------------------------------
def _load_dotenv_early() -> None:
    dotenv = Path(__file__).parents[2] / ".env"
    if not dotenv.exists():
        return
    for line in dotenv.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

_load_dotenv_early()

# ---------------------------------------------------------------------------
# Pod hardware
# ---------------------------------------------------------------------------

# GPU type IDs as they appear in the RunPod API.
# Run `python -m scripts.deployment.remote_train gpus` to list available GPUs.
GPU_TYPE_ID = os.environ.get("RUNPOD_GPU_TYPE", "NVIDIA GeForce RTX 4090")

GPU_COUNT = 1

# RunPod cloud type: "SECURE" (datacenter) or "COMMUNITY" (consumer GPUs, cheaper)
CLOUD_TYPE = os.environ.get("RUNPOD_CLOUD_TYPE", "SECURE")

# ---------------------------------------------------------------------------
# Pod software
# ---------------------------------------------------------------------------

# PyTorch 2.4 + CUDA 12.4 image — compatible with cu126 wheel index.
# See https://hub.docker.com/r/runpod/pytorch/tags for alternatives.
DOCKER_IMAGE = os.environ.get(
    "RUNPOD_DOCKER_IMAGE",
    "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
)

# ---------------------------------------------------------------------------
# Pod storage
# ---------------------------------------------------------------------------

# Network volume: persists across pod restarts (billed separately).
VOLUME_IN_GB = int(os.environ.get("RUNPOD_VOLUME_GB", "100"))

# Ephemeral container disk (lost when pod stops).
CONTAINER_DISK_IN_GB = int(os.environ.get("RUNPOD_CONTAINER_DISK_GB", "30"))

# Where RunPod attaches the network volume inside the pod. Must match
# ``volume_mount_path`` passed to ``runpod.create_pod``. Checkpoints live
# under REMOTE_* so they land on persistent storage when volume_in_gb > 0.
VOLUME_MOUNT_PATH = os.environ.get("RUNPOD_VOLUME_MOUNT_PATH", "/workspace")

# ---------------------------------------------------------------------------
# Remote paths (inside the pod)
# ---------------------------------------------------------------------------

REMOTE_ROOT = VOLUME_MOUNT_PATH
REMOTE_WORKSPACE = f"{REMOTE_ROOT}/flash_lips"
REMOTE_VENV = f"{REMOTE_WORKSPACE}/.venv"
REMOTE_PYTHON = f"{REMOTE_WORKSPACE}/.venv/bin/python"
REMOTE_PIP = f"{REMOTE_WORKSPACE}/.venv/bin/pip"
REMOTE_DATA_DIR = f"{REMOTE_WORKSPACE}/data"
REMOTE_CHECKPOINTS_DIR = f"{REMOTE_WORKSPACE}/checkpoints"
REMOTE_LOGS_DIR = f"{REMOTE_WORKSPACE}/logs"

REMOTE_TRAIN_LOG = f"{REMOTE_WORKSPACE}/training.log"
REMOTE_TRAIN_PID = f"{REMOTE_WORKSPACE}/training.pid"

# On-pod metadata for auto GPU shutdown (lives on persistent volume under workspace).
REMOTE_RUNPOD_DIR = f"{REMOTE_WORKSPACE}/output/runpod"

# ---------------------------------------------------------------------------
# Local paths
# ---------------------------------------------------------------------------

LOCAL_ROOT = Path(__file__).parents[2]  # flash_lips/
LOCAL_DATA_DIR = LOCAL_ROOT / "data"
LOCAL_CHECKPOINTS_DIR = LOCAL_ROOT / "output" / "deployment"

# API key and local RunPod session metadata (under output/ with the rest of artifacts).
DOTENV_PATH = LOCAL_ROOT / ".env"
LOCAL_RUNPOD_DIR = LOCAL_ROOT / "output" / "runpod"
PODS_DIR = LOCAL_RUNPOD_DIR / "pods"  # one JSON per named experiment slot
LAST_VOLUME_STATE_FILE = LOCAL_RUNPOD_DIR / "last_volume.json"

# ---------------------------------------------------------------------------
# SSH
# ---------------------------------------------------------------------------

SSH_USER = "root"
SSH_KEY_PATH: str | None = os.environ.get("RUNPOD_SSH_KEY_PATH")  # None = system default

# Seconds to wait for the pod to reach RUNNING status before giving up.
POD_READY_TIMEOUT = int(os.environ.get("RUNPOD_POD_READY_TIMEOUT", "300"))
POD_POLL_INTERVAL = 10

# ---------------------------------------------------------------------------
# Pod naming
# ---------------------------------------------------------------------------

POD_NAME = "flash-lips-training"
