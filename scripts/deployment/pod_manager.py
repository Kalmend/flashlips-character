"""
RunPod pod lifecycle: create, poll, inspect, and terminate pods.
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

import runpod

from .config import (
    CLOUD_TYPE,
    CONTAINER_DISK_IN_GB,
    DOCKER_IMAGE,
    DOTENV_PATH,
    GPU_COUNT,
    GPU_TYPE_ID,
    LAST_VOLUME_STATE_FILE,
    LOCAL_RUNPOD_DIR,
    POD_NAME,
    POD_POLL_INTERVAL,
    POD_READY_TIMEOUT,
    PODS_DIR,
    VOLUME_IN_GB,
    VOLUME_MOUNT_PATH,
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


def init_runpod() -> None:
    """Load API key from env / .env and configure the runpod SDK."""
    _load_dotenv(DOTENV_PATH)
    api_key = os.environ.get("RUNPOD_API_KEY")
    if not api_key:
        raise ValueError(
            "RUNPOD_API_KEY is not set. "
            "Add it to flash_lips/.env or export it in your shell:\n"
            "  export RUNPOD_API_KEY=rpa_..."
        )
    runpod.api_key = api_key


# ---------------------------------------------------------------------------
# Network volume identity (persisted for re-download after terminating compute)
# ---------------------------------------------------------------------------


def extract_network_volume_id(pod: dict[str, Any]) -> Optional[str]:
    """
    Extract the RunPod network volume ID from an API pod object, if present.

    The API shape has changed over time — try several plausible locations.
    """
    vid = pod.get("networkVolumeId") or pod.get("network_volume_id")
    if vid:
        return str(vid)
    rt = pod.get("runtime") or {}
    vid = rt.get("networkVolumeId") or rt.get("network_volume_id")
    if vid:
        return str(vid)
    vol = pod.get("volume")
    if isinstance(vol, dict) and vol.get("id"):
        return str(vol["id"])
    return None


def save_network_volume_marker(network_volume_id: str) -> None:
    """Record the disk ID so training outputs can be re-attached later."""
    LOCAL_RUNPOD_DIR.mkdir(parents=True, exist_ok=True)
    LAST_VOLUME_STATE_FILE.write_text(
        json.dumps({"network_volume_id": network_volume_id}, indent=2),
        encoding="utf-8",
    )
    logger.info("Saved network_volume_id to %s", LAST_VOLUME_STATE_FILE)


def load_last_network_volume_id() -> Optional[str]:
    """Return the last persisted network_volume_id or None."""
    if not LAST_VOLUME_STATE_FILE.exists():
        return None
    try:
        data = json.loads(LAST_VOLUME_STATE_FILE.read_text(encoding="utf-8"))
        vid = data.get("network_volume_id")
        return str(vid) if vid else None
    except (json.JSONDecodeError, OSError):
        return None


def persist_pod_metadata(pod: dict[str, Any]) -> None:
    """Persist detected network_volume_id from a pod API response."""
    vid = extract_network_volume_id(pod)
    if vid:
        save_network_volume_marker(vid)


# ---------------------------------------------------------------------------
# Pod state persistence  (slot-aware)
# ---------------------------------------------------------------------------
#
# Each named experiment slot has its own state file under output/runpod/pods/.
# Pass --slot <name> on the CLI to run multiple simultaneous experiments.


def _pod_state_file(slot: str) -> Path:
    return PODS_DIR / f"{slot}.json"


def _save_pod_state(
    pod_id: str,
    network_volume_id: Optional[str] = None,
    slot: str = "default",
) -> None:
    PODS_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, str] = {"pod_id": pod_id}
    if network_volume_id:
        payload["network_volume_id"] = network_volume_id
    path = _pod_state_file(slot)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Pod metadata saved to %s", path)


def _clear_pod_state(slot: str = "default") -> None:
    p = _pod_state_file(slot)
    if p.exists():
        p.unlink()


def clear_local_pod_state(slot: str = "default") -> None:
    """Remove the local pod reference for a slot (after the pod is gone)."""
    _clear_pod_state(slot)


def load_pod_state(slot: str = "default") -> dict:
    """Return persisted pod metadata (pod_id plus optional volume id) for a slot."""
    path = _pod_state_file(slot)
    if not path.exists():
        hint = (
            f"No active pod found for slot '{slot}' ({path} missing). "
            "Run:  python -m scripts.deployment.remote_train launch"
            + (f" --slot {slot}" if slot != "default" else "")
        )
        raise FileNotFoundError(hint)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, str):
        return {"pod_id": raw}
    return raw


def load_pod_id(slot: str = "default") -> str:
    """Return the saved pod ID for a slot or raise if none exists."""
    return str(load_pod_state(slot)["pod_id"])


def save_pod_state_from_api(pod_id: str, slot: str = "default") -> None:
    """Fetch pod from RunPod API and persist pod_id plus network_volume_id."""
    init_runpod()
    pod = get_pod_maybe(pod_id)
    if pod is None:
        logger.warning(
            "save_pod_state_from_api: RunPod returned no pod for %s "
            "(stale pod id; delete %s or run launch again)",
            pod_id,
            _pod_state_file(slot),
        )
        return
    vid = extract_network_volume_id(pod)
    _save_pod_state(pod_id, vid, slot=slot)
    persist_pod_metadata(pod)


def list_pod_slots() -> list[dict]:
    """Return info about all saved experiment slots."""
    if not PODS_DIR.exists():
        return []
    slots = []
    for f in sorted(PODS_DIR.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            slots.append({
                "slot": f.stem,
                "pod_id": data.get("pod_id", "?"),
                "network_volume_id": data.get("network_volume_id"),
            })
        except Exception:
            pass
    return slots


# ---------------------------------------------------------------------------
# Pod operations
# ---------------------------------------------------------------------------


def launch_pod(
    name: str = POD_NAME,
    gpu_type_id: Optional[str] = GPU_TYPE_ID,
    image_name: str = DOCKER_IMAGE,
    gpu_count: int = GPU_COUNT,
    volume_in_gb: int = VOLUME_IN_GB,
    container_disk_in_gb: int = CONTAINER_DISK_IN_GB,
    cloud_type: str = CLOUD_TYPE,
    *,
    volume_mount_path: str = VOLUME_MOUNT_PATH,
    network_volume_id: Optional[str] = None,
    slot: str = "default",
) -> dict:
    """Create a new RunPod pod and persist its ID under the given slot.

    Pass ``gpu_type_id=None`` to launch a CPU-only pod (no GPU billing).
    """
    init_runpod()
    logger.info(
        "Launching pod '%s'  gpu=%s  image=%s  mount=%s  volume_gb=%s  attach_volume=%s  slot=%s",
        name, gpu_type_id or "CPU-only", image_name, volume_mount_path, volume_in_gb,
        network_volume_id or "(new)", slot,
    )

    kwargs: dict[str, Any] = dict(
        name=name,
        image_name=image_name,
        gpu_type_id=gpu_type_id,
        cloud_type=cloud_type,
        gpu_count=gpu_count if gpu_type_id is not None else 0,
        volume_in_gb=volume_in_gb,
        container_disk_in_gb=container_disk_in_gb,
        ports="22/tcp",
        support_public_ip=True,
        volume_mount_path=volume_mount_path,
    )
    if network_volume_id:
        kwargs["network_volume_id"] = network_volume_id

    pod = runpod.create_pod(**kwargs)

    pod_id = pod["id"]
    logger.info("Pod created: %s (slot=%s)", pod_id, slot)
    _save_pod_state(pod_id, slot=slot)
    persist_pod_metadata(pod)
    return pod


def wait_for_pod(pod_id: str, timeout: int = POD_READY_TIMEOUT, slot: str = "default") -> dict:
    """Poll until the pod is RUNNING with a reachable SSH port."""
    init_runpod()
    logger.info("Waiting for pod %s to be ready (timeout=%ds)...", pod_id, timeout)
    deadline = time.time() + timeout

    ready_pod: Optional[dict] = None

    while time.time() < deadline:
        pod = get_pod_maybe(pod_id)
        if pod is None:
            logger.info("  get_pod transient failure -- retrying in %ds...", POD_POLL_INTERVAL)
            time.sleep(POD_POLL_INTERVAL)
            continue
        status = pod.get("desiredStatus", "UNKNOWN")
        runtime = pod.get("runtime") or {}
        ports = runtime.get("ports", [])

        if status == "RUNNING" and ports:
            ready_pod = pod
            break

        logger.info("  status=%s -- retrying in %ds...", status, POD_POLL_INTERVAL)
        time.sleep(POD_POLL_INTERVAL)

    if ready_pod is None:
        raise TimeoutError(
            f"Pod {pod_id} did not reach RUNNING state within {timeout}s. "
            "Check the RunPod dashboard for errors."
        )

    logger.info("Pod is ready.")
    persist_pod_metadata(ready_pod)
    save_pod_state_from_api(pod_id, slot=slot)
    return ready_pod


def get_pod_maybe(pod_id: str) -> Optional[dict]:
    """Return pod dict from API or None if the pod no longer exists or the request failed."""
    init_runpod()
    try:
        pod = runpod.get_pod(pod_id)
    except Exception as exc:
        logger.warning("get_pod failed for %s: %s", pod_id, exc)
        return None
    if pod is None:
        return None
    return pod


def get_pod(pod_id: str) -> dict:
    """Fetch the current pod dict (raises RunPod/network errors — prefer get_pod_maybe for CLI)."""
    init_runpod()
    return runpod.get_pod(pod_id)


def terminate_pod(pod_id: str) -> None:
    """Stop the pod (GPU billing stops; pod volume data survives while stopped).

    Uses stop_pod rather than terminate_pod so the pod volume is preserved.
    The pod can be restarted later via the RunPod dashboard or API.
    """
    init_runpod()
    try:
        pod = get_pod_maybe(pod_id)
        if pod is not None:
            persist_pod_metadata(pod)
    except Exception:
        logger.exception("Could not fetch pod metadata before stop (disk ID may already be saved).")

    logger.info("Stopping pod %s...", pod_id)
    runpod.stop_pod(pod_id)
    # Do NOT clear pod state — the pod can be resumed later and we need the ID.
    logger.info("Pod stopped (GPU compute off; pod volume preserved).")


def resume_pod(pod_id: str, *, cpu_only: bool = False, slot: str = "default") -> dict:
    """Resume a stopped pod and wait until it is SSH-reachable.

    Pass ``cpu_only=True`` to resume without a GPU (e.g. for download-only
    tasks). The pod's storage stays intact; only billing changes.
    """
    init_runpod()
    gpu_count = 0 if cpu_only else GPU_COUNT
    logger.info("Resuming pod %s (gpu_count=%d)...", pod_id, gpu_count)
    try:
        runpod.resume_pod(pod_id, gpu_count=gpu_count)
    except Exception as exc:
        msg = str(exc)
        if "not enough free GPUs" in msg:
            raise RuntimeError(
                f"Pod {pod_id} cannot resume: the host machine no longer has a free GPU.\n"
                "\n"
                "The RunPod API does not support migrating pod volumes — only the web UI does.\n"
                "Go to https://www.console.runpod.io/pods, expand the pod, and use the\n"
                "'Migrate' option to move it to a new host with available GPUs.\n"
                "\n"
                "To avoid this in future runs, use a network volume (host-independent):\n"
                "  1. Create one at https://www.console.runpod.io/storage\n"
                "  2. Launch with: python -m scripts.deployment.remote_train launch "
                "--gpu <GPU> --volume-id <network_volume_id>"
            ) from exc
        raise
    return wait_for_pod(pod_id, slot=slot)


def pod_is_running(pod_id: str) -> bool:
    """Return True if the pod currently has RUNNING status with live ports."""
    pod = get_pod_maybe(pod_id)
    if pod is None:
        return False
    status = pod.get("desiredStatus", "")
    ports = (pod.get("runtime") or {}).get("ports", [])
    return status == "RUNNING" and bool(ports)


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
    init_runpod()
    return runpod.get_gpus()
