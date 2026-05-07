"""
RunPod pod lifecycle: create, poll, inspect, and terminate pods.
"""

import json
import logging
import os
import time
from pathlib import Path

import runpod

from .config import (
    CLOUD_TYPE,
    CONTAINER_DISK_IN_GB,
    DOCKER_IMAGE,
    GPU_COUNT,
    GPU_TYPE_ID,
    POD_NAME,
    POD_POLL_INTERVAL,
    POD_READY_TIMEOUT,
    POD_STATE_FILE,
    VOLUME_IN_GB,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# API key
# ---------------------------------------------------------------------------


def _load_dotenv(dotenv_path: Path) -> None:
    """Minimal .env loader — avoids a python-dotenv dependency."""
    if not dotenv_path.exists():
        return
    for line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


def _init_runpod() -> None:
    """Load API key from env / .env and configure the runpod SDK."""
    _load_dotenv(POD_STATE_FILE.parent / ".env")
    api_key = os.environ.get("RUNPOD_API_KEY")
    if not api_key:
        raise ValueError(
            "RUNPOD_API_KEY is not set. "
            "Add it to flash_lips/.env or export it in your shell:\n"
            "  export RUNPOD_API_KEY=rpa_..."
        )
    runpod.api_key = api_key


# ---------------------------------------------------------------------------
# Pod state persistence
# ---------------------------------------------------------------------------


def _save_pod_id(pod_id: str) -> None:
    POD_STATE_FILE.write_text(json.dumps({"pod_id": pod_id}, indent=2), encoding="utf-8")
    logger.info("Pod ID saved to %s", POD_STATE_FILE)


def _clear_pod_id() -> None:
    if POD_STATE_FILE.exists():
        POD_STATE_FILE.unlink()


def load_pod_id() -> str:
    """Return the saved pod ID or raise if none exists."""
    if not POD_STATE_FILE.exists():
        raise FileNotFoundError(
            f"No active pod found ({POD_STATE_FILE} missing). "
            "Run:  python -m scripts.deployment.remote_train launch"
        )
    return json.loads(POD_STATE_FILE.read_text(encoding="utf-8"))["pod_id"]


# ---------------------------------------------------------------------------
# Pod operations
# ---------------------------------------------------------------------------


def launch_pod(
    name: str = POD_NAME,
    gpu_type_id: str = GPU_TYPE_ID,
    image_name: str = DOCKER_IMAGE,
    gpu_count: int = GPU_COUNT,
    volume_in_gb: int = VOLUME_IN_GB,
    container_disk_in_gb: int = CONTAINER_DISK_IN_GB,
    cloud_type: str = CLOUD_TYPE,
) -> dict:
    """Create a new RunPod pod and persist its ID. Returns the raw pod dict."""
    _init_runpod()
    logger.info("Launching pod '%s'  gpu=%s  image=%s", name, gpu_type_id, image_name)

    pod = runpod.create_pod(
        name=name,
        image_name=image_name,
        gpu_type_id=gpu_type_id,
        cloud_type=cloud_type,
        gpu_count=gpu_count,
        volume_in_gb=volume_in_gb,
        container_disk_in_gb=container_disk_in_gb,
        ports="22/tcp",
        support_public_ip=True,
    )

    pod_id = pod["id"]
    logger.info("Pod created: %s", pod_id)
    _save_pod_id(pod_id)
    return pod


def wait_for_pod(pod_id: str, timeout: int = POD_READY_TIMEOUT) -> dict:
    """Poll until the pod is RUNNING with a reachable SSH port."""
    _init_runpod()
    logger.info("Waiting for pod %s to be ready (timeout=%ds)...", pod_id, timeout)
    deadline = time.time() + timeout

    while time.time() < deadline:
        pod = runpod.get_pod(pod_id)
        status = pod.get("desiredStatus", "UNKNOWN")
        runtime = pod.get("runtime") or {}
        ports = runtime.get("ports", [])

        if status == "RUNNING" and ports:
            logger.info("Pod is ready.")
            return pod

        logger.info("  status=%s — retrying in %ds...", status, POD_POLL_INTERVAL)
        time.sleep(POD_POLL_INTERVAL)

    raise TimeoutError(
        f"Pod {pod_id} did not reach RUNNING state within {timeout}s. "
        "Check the RunPod dashboard for errors."
    )


def get_pod(pod_id: str) -> dict:
    """Fetch the current pod dict."""
    _init_runpod()
    return runpod.get_pod(pod_id)


def terminate_pod(pod_id: str) -> None:
    """Terminate the pod and remove the local state file."""
    _init_runpod()
    logger.info("Terminating pod %s...", pod_id)
    runpod.terminate_pod(pod_id)
    _clear_pod_id()
    logger.info("Pod terminated.")


def get_ssh_info(pod: dict) -> tuple[str, int]:
    """Extract (host, port) for SSH from a running pod dict."""
    ports = (pod.get("runtime") or {}).get("ports", [])
    for p in ports:
        if p.get("privatePort") == 22:
            return p["ip"], int(p["publicPort"])
    raise ValueError(
        f"No SSH port mapping found in pod {pod.get('id')} runtime. "
        "Is the pod still starting up?"
    )


def list_gpus() -> list[dict]:
    """Return available GPU types from the RunPod API."""
    _init_runpod()
    return runpod.get_gpus()
