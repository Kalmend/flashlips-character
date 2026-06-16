"""
Remote training CLI for flash_lips on RunPod.

Usage
-----
All commands auto-load RUNPOD_API_KEY from flash_lips/.env (or the shell env).

  # 1. List available GPUs
  python -m scripts.deployment.remote_train gpus

  # 2. Launch a pod (saves metadata under flash_lips/output/runpod/)
  python -m scripts.deployment.remote_train launch [--gpu "NVIDIA RTX A6000"]

  # 3. Check pod status / SSH details
  python -m scripts.deployment.remote_train status

  # 4. Upload workspace + character data
  python -m scripts.deployment.remote_train upload --character my_char [--skip-data]

  # 5. Start training (background -> training.log). By default the pod terminates
  #    after training (GPU billing stops); use --no-auto-stop-gpu to leave it running.

  # 6. Stream training logs
  python -m scripts.deployment.remote_train logs [--lines 100]

  # 6b. Watch GPU utilization (nvidia-smi on the pod)
  python -m scripts.deployment.remote_train monitor [--interval 2]

  # 6c. Last network volume id (for re-attaching disk after stop)
  python -m scripts.deployment.remote_train volume-info

  # 7. Download checkpoints to local checkpoints/
  python -m scripts.deployment.remote_train download [--character my_char]

  # 8. Terminate the pod
  python -m scripts.deployment.remote_train stop

  # End-to-end in one command
  python -m scripts.deployment.remote_train all --character my_char [flags]

Run any subcommand with -h for its full argument list.
"""

import argparse
import base64
import logging
import os
import shlex
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Bootstrap: make `flash_lips` importable when run as a script
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve()
_FLASH_LIPS_ROOT = _HERE.parents[2]   # flash_lips/
_REPO_ROOT = _FLASH_LIPS_ROOT.parent  # ai-streamer/
for _p in (_REPO_ROOT, _FLASH_LIPS_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.deployment import config as CFG  # noqa: E402
from scripts.deployment.pod_manager import (  # noqa: E402
    clear_local_pod_state,
    get_pod_maybe,
    get_ssh_info,
    init_runpod,
    launch_pod,
    list_gpus,
    list_pod_slots,
    load_last_network_volume_id,
    load_pod_id,
    pod_is_running,
    resume_pod,
    save_pod_state_from_api,
    terminate_pod,
    wait_for_pod,
)
from scripts.deployment.ssh_client import (  # noqa: E402
    download_dir_scp,
    download_path,
    interactive_ssh,
    run_ssh,
    upload_dir_scp,
    upload_filtered,
    upload_path,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Files / dirs excluded from the workspace upload
# ---------------------------------------------------------------------------

_UPLOAD_EXCLUDE = [
    ".venv/",
    ".git/",
    "__pycache__/",
    "*.pyc",
    "*.egg-info/",
    ".env",
    "checkpoints/",
    "data/",
    "temp/",
    "output/",
    ".coverage",
    ".pytest_cache/",
    "*.mp4",
    "*.avi",
    "*.mov",
]

# ---------------------------------------------------------------------------
# Helper: resolve SSH connection info for the active pod
# ---------------------------------------------------------------------------


def _add_slot_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--slot",
        default="default",
        metavar="NAME",
        help="Experiment slot name (default: 'default'). Use different names to run multiple pods in parallel.",
    )


def _get_connection(slot: str = "default") -> tuple[str, int]:
    """Return (host, ssh_port) for the currently active pod, resuming it if stopped."""
    pod_id = load_pod_id(slot)
    pod = get_pod_maybe(pod_id)
    if pod is None:
        clear_local_pod_state(slot)
        raise RuntimeError(
            f"RunPod pod {pod_id} (slot='{slot}') is not reachable (terminated or stale local metadata). "
            f"Run volume-info for last disk ID, then attach it with launch --volume-id ..."
        )
    status = pod.get("desiredStatus", "UNKNOWN")
    if status == "EXITED":
        print(f"Pod {pod_id} is stopped — resuming...")
        pod = resume_pod(pod_id, slot=slot)
        save_pod_state_from_api(pod_id, slot=slot)
        print("Pod resumed.")
    elif status != "RUNNING":
        raise RuntimeError(
            f"Pod {pod_id} is not running (status={status}). "
            "Check the RunPod dashboard or run 'status'."
        )
    return get_ssh_info(pod)


def _remote_training_via_ssh_command(args: argparse.Namespace, *, auto_stop_gpu: bool) -> str:
    """Return the remote shell snippet: background decoded bash script writing training.log."""
    pod_id = load_pod_id(args.slot)
    train_cmd = _build_train_command(args)

    if auto_stop_gpu:
        init_runpod()
        api_key = os.environ.get("RUNPOD_API_KEY", "")
        if not api_key:
            raise ValueError(
                "RUNPOD_API_KEY must be set (flash_lips/.env or environment) "
                "when GPU auto-stop is enabled."
            )

    script_lines = [
        "set -eo pipefail",
        f"mkdir -p {shlex.quote(CFG.REMOTE_RUNPOD_DIR)}",
        f"echo {shlex.quote(pod_id)} > {shlex.quote(CFG.REMOTE_RUNPOD_DIR)}/pod_id.txt",
    ]
    if auto_stop_gpu:
        script_lines.append(f"touch {shlex.quote(CFG.REMOTE_RUNPOD_DIR)}/enable_auto_stop")
    else:
        script_lines.append(f"rm -f {shlex.quote(CFG.REMOTE_RUNPOD_DIR)}/enable_auto_stop")

    # Write the Python training PID so `kill $(cat training.pid)` targets the
    # right process — not the bash wrapper that nohup runs.
    script_lines.extend([
        f"cd {shlex.quote(CFG.REMOTE_WORKSPACE)}",
        f"{train_cmd} &",
        f"train_pid=$!",
        f"echo $train_pid > {shlex.quote(CFG.REMOTE_TRAIN_PID)}",
        f"wait $train_pid",
        f"ec=$?",
    ])
    if auto_stop_gpu:
        script_lines.extend(
            [
                f"export RUNPOD_API_KEY={shlex.quote(api_key)}",
                f"{CFG.REMOTE_PYTHON} -m flash_lips.scripts.deployment.runpod_pod_shutdown --exit-code $ec || true",
            ]
        )
    script_lines.append("exit $ec")

    payload = "\n".join(script_lines) + "\n"
    b64 = base64.b64encode(payload.encode("utf-8")).decode("ascii")

    # Background subshell so SSH returns immediately; avoids brittle quoting around $?, $ec.
    return (
        f"cd {CFG.REMOTE_WORKSPACE} && "
        f"( printf %s {shlex.quote(b64)} | base64 -d | bash ) "
        f"> {CFG.REMOTE_TRAIN_LOG} 2>&1 & "
        f"echo $! > {CFG.REMOTE_TRAIN_PID}"
    )


# ---------------------------------------------------------------------------
# Subcommand implementations
# ---------------------------------------------------------------------------


def cmd_gpus(_args: argparse.Namespace) -> None:
    """List available GPU types."""
    gpus = list_gpus()
    if not gpus:
        print("No GPUs returned -- check your API key.")
        return
    print(f"{'ID':<45}  {'Memory (GB)':>11}  {'$/hr':>8}")
    print("-" * 70)
    for g in sorted(gpus, key=lambda x: x.get("lowestPrice", {}).get("minimumBidPrice", 999)):
        name = g.get("id", "?")
        mem = g.get("memoryInGb", "?")
        price = g.get("lowestPrice", {}).get("minimumBidPrice", "?")
        print(f"{name:<45}  {mem!s:>11}  {price!s:>8}")


def cmd_launch(args: argparse.Namespace) -> None:
    """Launch a new pod."""
    vol_id = getattr(args, "volume_id", None) or None
    pod = launch_pod(
        gpu_type_id=args.gpu,
        image_name=args.image,
        volume_in_gb=args.volume,
        container_disk_in_gb=args.disk,
        cloud_type=args.cloud,
        volume_mount_path=CFG.VOLUME_MOUNT_PATH,
        network_volume_id=vol_id,
        slot=args.slot,
    )
    pod_id = pod["id"]
    print(f"\nPod launched: {pod_id}  slot='{args.slot}'")
    print("Waiting for it to come online...")
    pod = wait_for_pod(pod_id, slot=args.slot)
    host, port = get_ssh_info(pod)
    print(f"\nReady!  SSH: ssh root@{host} -p {port}")
    print(
        f"Checkpoints and data are under {CFG.REMOTE_WORKSPACE} on the network volume mount "
        f"({CFG.VOLUME_MOUNT_PATH}).\n"
        "Next step:\n"
        f"  python -m scripts.deployment.remote_train upload --character <name> --slot {args.slot}"
    )


def cmd_status(_args: argparse.Namespace) -> None:
    """Show active pod status and SSH connection details."""
    slot = _args.slot
    pod_id = load_pod_id(slot)
    pod = get_pod_maybe(pod_id)
    if pod is None:
        clear_local_pod_state(slot)
        print(
            f"No RunPod pod data for saved id {pod_id} (slot='{slot}', likely terminated or stale).\n"
            "Launch again or use: launch --volume-id ..."
        )
        vid = load_last_network_volume_id()
        if vid:
            print(f"Last network_volume_id from disk metadata: {vid}")
        return
    try:
        save_pod_state_from_api(pod_id, slot=slot)
    except Exception:
        logger.debug("Could not refresh pod state file", exc_info=True)
    status = pod.get("desiredStatus", "UNKNOWN")
    print(f"Slot   : {slot}")
    print(f"Pod ID : {pod_id}")
    print(f"Status : {status}")
    runtime = pod.get("runtime") or {}
    ports = runtime.get("ports", [])
    if ports:
        host, port = get_ssh_info(pod)
        print(f"SSH    : ssh root@{host} -p {port}")
    else:
        print("SSH    : (not yet available -- pod is still starting)")


def cmd_upload(args: argparse.Namespace) -> None:
    """Upload workspace code and optionally character data to the pod."""
    host, port = _get_connection(args.slot)
    key = CFG.SSH_KEY_PATH

    logger.info("Preparing remote workspace...")
    run_ssh(host, port, CFG.SSH_USER, f"mkdir -p {CFG.REMOTE_WORKSPACE}", key_path=key)

    logger.info("Uploading source code (via runpodctl)...")
    upload_filtered(
        source_dir=CFG.LOCAL_ROOT,
        host=host, port=port, user=CFG.SSH_USER,
        remote_dir=CFG.REMOTE_WORKSPACE,
        key_path=key,
        exclude=_UPLOAD_EXCLUDE,
    )

    if not args.skip_data:
        _upload_data(host, port, key, character=args.character)

    _install_deps(host, port, key)

    print(
        "\nUpload complete.\n"
        "Next step:\n"
        f"  python -m scripts.deployment.remote_train train --character {args.character or '<name>'} --slot {args.slot}"
    )


def _upload_data(host: str, port: int, key: str | None, character: str | None) -> None:
    """Upload data/characters/<character> (or all of data/) to the pod."""
    if character:
        local_char_dir = CFG.LOCAL_DATA_DIR / "characters" / character
        if not local_char_dir.exists():
            raise FileNotFoundError(
                f"Character data not found: {local_char_dir}\n"
                "Run the preprocessing pipeline first."
            )
        remote_char_parent = f"{CFG.REMOTE_DATA_DIR}/characters/{character}"
        run_ssh(host, port, CFG.SSH_USER, f"mkdir -p {remote_char_parent}", key_path=key)
        logger.info("Uploading character data: %s", character)
        upload_dir_scp(
            local_path=local_char_dir,
            host=host, port=port, user=CFG.SSH_USER,
            remote_dir=f"{CFG.REMOTE_DATA_DIR}/characters",
            key_path=key,
        )
    else:
        if not CFG.LOCAL_DATA_DIR.exists():
            logger.warning("No local data/ directory found -- skipping data upload.")
            return
        run_ssh(host, port, CFG.SSH_USER, f"mkdir -p {CFG.REMOTE_DATA_DIR}", key_path=key)
        logger.info("Uploading full data directory...")
        upload_dir_scp(
            local_path=CFG.LOCAL_DATA_DIR,
            host=host, port=port, user=CFG.SSH_USER,
            remote_dir=CFG.REMOTE_WORKSPACE,
            key_path=key,
        )


def _install_deps(host: str, port: int, key: str | None) -> None:
    """Install Python dependencies into the persistent workspace .venv.

    The .venv lives inside the network volume mount so it survives pod
    stop/resume cycles.  pip skips already-installed packages, so subsequent
    calls after the first pod boot are fast.
    """
    logger.info("Installing dependencies into workspace .venv (fast on resume)...")
    run_ssh(
        host, port, CFG.SSH_USER,
        f"python -m venv {CFG.REMOTE_VENV} && "
        f"{CFG.REMOTE_PIP} install --quiet --upgrade pip && "
        f"{CFG.REMOTE_PIP} install --quiet -r {CFG.REMOTE_WORKSPACE}/requirements.cuda.txt && "
        f"{CFG.REMOTE_PIP} install --quiet -e {CFG.REMOTE_WORKSPACE}",
        key_path=key,
    )
    logger.info("Dependencies installed.")


def cmd_train(args: argparse.Namespace) -> None:
    """Start training on the remote pod (background job; writes training.log).

    Unless --no-auto-stop-gpu is set, the pod terminates itself after training
    exits so GPU billing stops (checkpoints remain on the network volume).
    """
    host, port = _get_connection(args.slot)
    key = CFG.SSH_KEY_PATH

    if getattr(args, "fresh", False):
        remote_ckpt = f"{CFG.REMOTE_CHECKPOINTS_DIR}/{args.character}"
        logger.info("--fresh: removing remote checkpoints at %s", remote_ckpt)
        run_ssh(host, port, CFG.SSH_USER, f"rm -rf {remote_ckpt}", key_path=key)

    # Always install full requirements — container disk is wiped on pod stop/resume,
    # so packages must be reinstalled. pip skips already-installed packages quickly.
    _install_deps(host, port, key)

    auto_stop = getattr(args, "auto_stop_gpu", True)
    try:
        remote_cmd = _remote_training_via_ssh_command(args, auto_stop_gpu=auto_stop)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from None

    logger.info(
        "Starting training on pod (GPU auto-stop after train: %s)...",
        "on" if auto_stop else "off",
    )
    run_ssh(host, port, CFG.SSH_USER, remote_cmd, key_path=key)

    print(
        "\nTraining is running in the background on the pod.\n"
        f"Log file: {CFG.REMOTE_TRAIN_LOG}\n"
    )
    if auto_stop:
        print(
            "GPU auto-stop is enabled: after training exits, this pod terminates itself.\n"
            "Checkpoints stay on the mounted network volume. Use volume-info after it stops,\n"
            "then launch with --volume-id and run download.\n"
        )
    print(
        "Stream logs with:\n"
        "  python -m scripts.deployment.remote_train logs\n"
        "\nCheck if still running:\n"
        "  python -m scripts.deployment.remote_train status-training"
    )


def _build_train_command(args: argparse.Namespace) -> str:
    """Assemble the python train_stage1 command from CLI args.

    Passes --config (if given) plus fixed remote-path overrides and any
    extra OmegaConf overrides the user supplied via --train-override.
    """
    parts = [
        f"{CFG.REMOTE_PYTHON} -m flash_lips.scripts.training.train_stage1",
    ]
    if args.config:
        parts.append(f"--config {args.config}")

    parts += [
        f"run.character={args.character}",
        f"run.data_root={CFG.REMOTE_DATA_DIR}/characters",
        f"run.output_dir={CFG.REMOTE_CHECKPOINTS_DIR}",
    ]

    for ov in (args.train_overrides or []):
        parts.append(ov)

    return " ".join(parts)


def cmd_status_training(_args: argparse.Namespace) -> None:
    """Check whether the training process is still running on the pod."""
    host, port = _get_connection(_args.slot)
    key = CFG.SSH_KEY_PATH
    result = run_ssh(
        host, port, CFG.SSH_USER,
        f"if [ -f {CFG.REMOTE_TRAIN_PID} ]; then "
        f"  pid=$(cat {CFG.REMOTE_TRAIN_PID}); "
        f"  if kill -0 $pid 2>/dev/null; then "
        f"    echo \"RUNNING (PID $pid)\"; "
        f"  else "
        f"    echo \"FINISHED (PID $pid no longer active)\"; "
        f"  fi; "
        f"else "
        f"  echo \"No training PID file found ({CFG.REMOTE_TRAIN_PID})\"; "
        f"fi",
        key_path=key,
        capture=True,
        check=False,
    )
    print(result.stdout.strip())


def cmd_kill_training(args: argparse.Namespace) -> None:
    """Kill the entire training process tree on the pod (process group)."""
    host, port = _get_connection(args.slot)
    key = CFG.SSH_KEY_PATH

    # Kill by process group so dataloader workers and child processes all die.
    kill_cmd = (
        f"if [ ! -f {CFG.REMOTE_TRAIN_PID} ]; then "
        f"  echo 'No training PID file — nothing to kill.'; exit 0; "
        f"fi; "
        f"pid=$(cat {CFG.REMOTE_TRAIN_PID}); "
        f"if ! kill -0 $pid 2>/dev/null; then "
        f"  echo \"PID $pid is not running — already finished.\"; exit 0; "
        f"fi; "
        f"pgid=$(ps -o pgid= -p $pid 2>/dev/null | tr -d ' '); "
        f"if [ -n \"$pgid\" ] && [ \"$pgid\" != '0' ]; then "
        f"  kill -- -$pgid 2>/dev/null || true; "
        f"  echo \"Sent SIGTERM to process group $pgid (PID $pid).\"; "
        f"else "
        f"  kill $pid 2>/dev/null || true; "
        f"  echo \"Sent SIGTERM to PID $pid (could not determine process group).\"; "
        f"fi; "
        f"rm -f {CFG.REMOTE_TRAIN_PID}"
    )
    result = run_ssh(host, port, CFG.SSH_USER, kill_cmd, key_path=key, capture=True, check=False)
    print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip())


def cmd_logs(args: argparse.Namespace) -> None:
    """Stream the training log from the remote pod (Ctrl-C to stop)."""
    host, port = _get_connection(args.slot)
    key = CFG.SSH_KEY_PATH

    if args.lines:
        tail_cmd = f"tail -n {args.lines} -f {CFG.REMOTE_TRAIN_LOG}"
    else:
        tail_cmd = f"tail -f {CFG.REMOTE_TRAIN_LOG}"

    try:
        run_ssh(host, port, CFG.SSH_USER, tail_cmd, key_path=key, check=False)
    except KeyboardInterrupt:
        print("\nLog streaming stopped.")


def cmd_download(args: argparse.Namespace) -> None:
    """Download checkpoints from the pod to local checkpoints/.

    If the pod is stopped, resumes it automatically, downloads, then stops it again.
    If the pod is already running, downloads and prompts whether to stop it.
    """
    slot = args.slot
    pod_id = load_pod_id(slot)
    key = CFG.SSH_KEY_PATH

    init_runpod()
    running = pod_is_running(pod_id)
    started_by_us = False

    if not running:
        print(f"Pod {pod_id} is stopped. Resuming in CPU-only mode to download...")
        pod = resume_pod(pod_id, cpu_only=True, slot=slot)
        host, port = get_ssh_info(pod)
        started_by_us = True
    else:
        host, port = _get_connection(slot)

    if args.character:
        remote_src = f"{CFG.REMOTE_CHECKPOINTS_DIR}/{args.character}"
        local_dst = CFG.LOCAL_CHECKPOINTS_DIR / f"{args.character}_{slot}"
    else:
        remote_src = CFG.REMOTE_CHECKPOINTS_DIR
        local_dst = CFG.LOCAL_CHECKPOINTS_DIR / f"all_{slot}"

    local_dst.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading checkpoints via SCP (best/final only)...")
    download_dir_scp(
        host=host, port=port, user=CFG.SSH_USER,
        remote_path=remote_src,
        local_dir=local_dst,
        key_path=key,
        tar_exclude=["*epoch*.pt"],
        tmp_prefix=f"fl_dl_{slot}_",
    )
    print(f"\nCheckpoints downloaded to: {local_dst.resolve()}")

    # Never stop the pod while training is running.
    training_check = run_ssh(
        host, port, CFG.SSH_USER,
        f"pid=$(cat {CFG.REMOTE_TRAIN_PID} 2>/dev/null); "
        f"[ -n \"$pid\" ] && kill -0 \"$pid\" 2>/dev/null && echo running || echo done",
        key_path=key, capture=True, check=False,
    )
    if training_check.stdout.strip() == "running":
        print("Training is still running — leaving pod up.")
        return

    if started_by_us:
        print("Stopping pod (resumed automatically for download)...")
        terminate_pod(pod_id)
    else:
        ans = input("\nStop pod now? GPU billing stops; pod volume is preserved. [y/N] ").strip().lower()
        if ans == "y":
            terminate_pod(pod_id)
        else:
            print("Pod left running.")


def cmd_stop(args: argparse.Namespace) -> None:
    """Stop the active pod (GPU off, pod volume preserved)."""
    pod_id = load_pod_id(args.slot)
    if not args.yes:
        ans = input(f"Stop pod {pod_id}? GPU billing stops; pod volume data is kept. [y/N] ").strip().lower()
        if ans != "y":
            print("Aborted.")
            return
    terminate_pod(pod_id)
    vid = load_last_network_volume_id()
    print(
        "Pod stopped: compute is off (no hourly GPU charge).\n"
        "Pod volume data is preserved (billed at storage rate while stopped).\n"
        "Restart the pod from the RunPod dashboard or re-launch to resume.\n"
        + (f"Captured network_volume_id: {vid}\n" if vid else "")
        + f"\nTo download checkpoints: restart the pod, then run 'download --character NAME'.\n"
    )


def cmd_monitor(args: argparse.Namespace) -> None:
    """Stream nvidia-smi from the pod (Ctrl-C to stop)."""
    host, port = _get_connection(args.slot)
    key = CFG.SSH_KEY_PATH
    iv = args.interval
    if iv <= 0:
        run_ssh(host, port, CFG.SSH_USER, "nvidia-smi", key_path=key, check=False)
        return
    sec = max(1, int(round(iv)))
    print(f"nvidia-smi refresh every {sec}s (Ctrl-C to stop).\n")
    run_ssh(host, port, CFG.SSH_USER, f"nvidia-smi -l {sec}", key_path=key, check=False)


def cmd_volume_info(_args: argparse.Namespace) -> None:
    """Show last captured network_volume_id and reminders for re-download."""
    print("Saved experiment slots:")
    slots = list_pod_slots()
    if slots:
        for s in slots:
            vid = s.get("network_volume_id") or "none"
            print(f"  {s['slot']:<20}  pod={s['pod_id']}  volume={vid}")
    else:
        print("  (none)")
    print()
    vid_disk = load_last_network_volume_id()
    print(f"Last volume state   : {CFG.LAST_VOLUME_STATE_FILE}")
    if vid_disk:
        print(f"  network_volume_id : {vid_disk}")
    else:
        print("  network_volume_id : (unknown)")
    print()
    print("When you terminate the pod, GPU hourly billing stops. The network volume keeps files.")
    print("To download later, start a NEW pod mounted to the same disk:")
    print("  python -m scripts.deployment.remote_train launch --volume-id <id>")
    print("Then:")
    print("  python -m scripts.deployment.remote_train download --character <name>")


def cmd_pods(_args: argparse.Namespace) -> None:
    """List all saved experiment slots."""
    slots = list_pod_slots()
    if not slots:
        print("No saved slots. Run: python -m scripts.deployment.remote_train launch --slot <name>")
        return
    print(f"{'SLOT':<20}  {'POD ID':<25}  {'NETWORK VOLUME'}")
    print("-" * 70)
    for s in slots:
        vid = s.get("network_volume_id") or "-"
        print(f"{s['slot']:<20}  {s['pod_id']:<25}  {vid}")


def cmd_shell(_args: argparse.Namespace) -> None:
    """Open an interactive SSH shell on the pod."""
    host, port = _get_connection(_args.slot)
    interactive_ssh(host, port, CFG.SSH_USER, CFG.SSH_KEY_PATH)


def cmd_all(args: argparse.Namespace) -> None:
    """End-to-end: launch -> upload -> train -> monitor -> download -> stop."""
    slot = args.slot
    print("=== Step 1/6: Launch pod ===")
    pod = launch_pod(
        gpu_type_id=args.gpu,
        image_name=args.image,
        volume_in_gb=args.volume,
        container_disk_in_gb=args.disk,
        cloud_type=args.cloud,
        volume_mount_path=CFG.VOLUME_MOUNT_PATH,
        network_volume_id=args.volume_id,
        slot=slot,
    )
    pod_id = pod["id"]
    pod = wait_for_pod(pod_id, slot=slot)
    host, port = get_ssh_info(pod)
    print(f"Pod ready: {pod_id}  slot='{slot}'  SSH: {host}:{port}")

    print("\n=== Step 2/6: Upload workspace ===")
    key = CFG.SSH_KEY_PATH
    run_ssh(host, port, CFG.SSH_USER, f"mkdir -p {CFG.REMOTE_WORKSPACE}", key_path=key)
    upload_filtered(
        source_dir=CFG.LOCAL_ROOT,
        host=host, port=port, user=CFG.SSH_USER,
        remote_dir=CFG.REMOTE_WORKSPACE,
        key_path=key,
        exclude=_UPLOAD_EXCLUDE + (["data/"] if args.skip_data else []),
    )
    if not args.skip_data:
        _upload_data(host, port, key, character=args.character)

    print("\n=== Step 3/6: Install dependencies ===")
    _install_deps(host, port, key)

    print("\n=== Step 4/6: Start training ===")
    auto_kill = getattr(args, "auto_stop_gpu_after_train", False)
    if auto_kill:
        try:
            remote_cmd = _remote_training_via_ssh_command(args, auto_stop_gpu=True)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from None
        print(
            "GPU auto-stop after train is enabled: the pod terminates when training exits.\n"
            "Skipping download/stop-after in this workflow; use volume-info and a new pod to download.",
        )
    else:
        train_cmd = _build_train_command(args)
        remote_cmd = (
            f"cd {CFG.REMOTE_WORKSPACE} && "
            f"nohup bash -c '{train_cmd} & train_pid=$!; echo $train_pid > {CFG.REMOTE_TRAIN_PID}; wait $train_pid' "
            f"< /dev/null > {CFG.REMOTE_TRAIN_LOG} 2>&1 &"
        )
    run_ssh(host, port, CFG.SSH_USER, remote_cmd, key_path=key)
    print("Training started.")

    print("\n=== Step 5/6: Monitoring (Ctrl-C to skip and proceed to download) ===")
    pid_check = run_ssh(
        host, port, CFG.SSH_USER,
        f"pid=$(cat {CFG.REMOTE_TRAIN_PID} 2>/dev/null); "
        f"[ -n \"$pid\" ] && kill -0 \"$pid\" 2>/dev/null && echo running || echo done",
        key_path=key, capture=True, check=False,
    )
    if pid_check.stdout.strip() == "running":
        try:
            run_ssh(
                host, port, CFG.SSH_USER,
                f"tail -f --pid=$(cat {CFG.REMOTE_TRAIN_PID}) {CFG.REMOTE_TRAIN_LOG}",
                key_path=key, check=False,
            )
        except KeyboardInterrupt:
            print("\nMonitoring stopped. Waiting for training to finish...")
            _wait_for_training(host, port, key)
    else:
        print("Training already complete. Proceeding to download.")

    if auto_kill:
        print("\n=== Step 6/6 (skipped): pod self-termination ===")
        print("When training completes, checkpoints remain on the network volume.")
        print("Run volume-info locally, launch with --volume-id, then download.")
        print("\nDone!")
        return

    print("\n=== Step 6/6: Download checkpoints ===")
    local_dst = CFG.LOCAL_CHECKPOINTS_DIR / args.character
    local_dst.mkdir(parents=True, exist_ok=True)
    download_path(
        host=host, port=port, user=CFG.SSH_USER,
        remote_path=f"{CFG.REMOTE_CHECKPOINTS_DIR}/{args.character}",
        local_dir=local_dst,
        key_path=key,
    )
    print(f"Checkpoints saved to: {local_dst.resolve()}")

    if args.stop_after:
        print("\nStopping pod (GPU off, pod volume preserved)...")
        terminate_pod(pod_id)

    print("\nDone!")


def _wait_for_training(host: str, port: int, key: str | None) -> None:
    """Poll the remote PID file until training finishes."""
    print("Checking training status every 60s (Ctrl-C to abort wait)...")
    while True:
        result = run_ssh(
            host, port, CFG.SSH_USER,
            f"kill -0 $(cat {CFG.REMOTE_TRAIN_PID} 2>/dev/null) 2>/dev/null && echo running || echo done",
            key_path=key, capture=True, check=False,
        )
        state = result.stdout.strip()
        print(f"  Training: {state}")
        if state == "done":
            break
        try:
            time.sleep(60)
        except KeyboardInterrupt:
            print("\nWait aborted by user.")
            break


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _add_gpu_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--gpu", default=CFG.GPU_TYPE_ID, help="RunPod GPU type ID (default: %(default)s)")
    p.add_argument("--image", default=CFG.DOCKER_IMAGE, help="Docker image (default: %(default)s)")
    p.add_argument("--volume", type=int, default=CFG.VOLUME_IN_GB, help="Network volume GB (default: %(default)s)")
    p.add_argument("--disk", type=int, default=CFG.CONTAINER_DISK_IN_GB, help="Container disk GB (default: %(default)s)")
    p.add_argument("--cloud", default=CFG.CLOUD_TYPE, choices=["SECURE", "COMMUNITY"], help="Cloud type (default: %(default)s)")
    p.add_argument(
        "--volume-id",
        default=None,
        dest="volume_id",
        metavar="VOL_ID",
        help="Reuse an existing RunPod Network Volume ID (disk survives pod termination). Ignored when empty.",
    )


def _add_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--character", required=True, help="Character name to train")
    p.add_argument(
        "--config", default=None,
        help="Training config profile (e.g. rtx_4090, h100_sxm). "
             "Corresponds to scripts/training/configs/<name>.yaml",
    )
    p.add_argument(
        "--train-override", dest="train_overrides", action="append", default=None,
        help="OmegaConf dot-list override forwarded to train_stage1 "
             "(repeatable, e.g. --train-override training.epochs=200)",
    )
    p.add_argument(
        "--fresh", action="store_true", default=False,
        help="Delete existing remote checkpoints for this character before training "
             "(prevents auto-resume from a previous run).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.deployment.remote_train",
        description="flash_lips remote training on RunPod",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # gpus
    sub.add_parser("gpus", help="List available GPU types and prices")

    # pods
    sub.add_parser("pods", help="List all saved experiment slots")

    # launch
    p_launch = sub.add_parser("launch", help="Launch a new RunPod pod")
    _add_gpu_args(p_launch)
    _add_slot_arg(p_launch)

    # status
    p_status = sub.add_parser("status", help="Show active pod status and SSH details")
    _add_slot_arg(p_status)

    # upload
    p_upload = sub.add_parser("upload", help="Upload workspace and data to pod")
    p_upload.add_argument("--character", default=None, help="Upload only this character's data (default: all of data/)")
    p_upload.add_argument("--skip-data", action="store_true", dest="skip_data", help="Skip uploading data/")
    _add_slot_arg(p_upload)

    # train
    p_train = sub.add_parser("train", help="Start training on the pod")
    _add_train_args(p_train)
    p_train.add_argument(
        "--no-auto-stop-gpu",
        dest="auto_stop_gpu",
        action="store_false",
        default=True,
        help="Do not terminate the pod when training exits (otherwise GPU billing stops automatically).",
    )
    _add_slot_arg(p_train)

    # status-training
    p_st = sub.add_parser("status-training", help="Check whether training is still running")
    _add_slot_arg(p_st)

    # kill-training
    p_kt = sub.add_parser("kill-training", help="Kill the training process tree on the pod")
    _add_slot_arg(p_kt)

    # monitor
    p_mon = sub.add_parser("monitor", help="GPU utilization over SSH (nvidia-smi)")
    p_mon.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Seconds between samples via nvidia-smi -l (default: 2); use 0 for a single snapshot.",
    )
    _add_slot_arg(p_mon)

    # volume-info
    sub.add_parser("volume-info", help="Show saved slots and network volume IDs")

    # logs
    p_logs = sub.add_parser("logs", help="Stream training logs (Ctrl-C to stop)")
    p_logs.add_argument("--lines", type=int, default=50, help="Initial lines to show before following (default: 50)")
    _add_slot_arg(p_logs)

    # download
    p_dl = sub.add_parser("download", help="Download checkpoints from pod")
    p_dl.add_argument("--character", default=None, help="Download only this character (default: all)")
    _add_slot_arg(p_dl)

    # stop
    p_stop = sub.add_parser("stop", help="Terminate the active pod")
    p_stop.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")
    _add_slot_arg(p_stop)

    # shell
    p_shell = sub.add_parser("shell", help="Open interactive SSH shell on pod")
    _add_slot_arg(p_shell)

    # all  (end-to-end)
    p_all = sub.add_parser("all", help="End-to-end: launch -> upload -> train -> download")
    _add_gpu_args(p_all)
    _add_train_args(p_all)
    _add_slot_arg(p_all)
    p_all.add_argument("--skip-data", action="store_true", dest="skip_data")
    p_all.add_argument(
        "--auto-stop-gpu-after-train",
        action="store_true",
        dest="auto_stop_gpu_after_train",
        help="After training exits, terminate the pod from inside (skips Step 6 download on this SSH session). "
        "Checkpoints remain on the network volume; reconnect with launch --volume-id to download.",
    )
    p_all.add_argument("--stop-after", action="store_true", dest="stop_after", help="Terminate pod after downloading checkpoints")

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "gpus": cmd_gpus,
        "pods": cmd_pods,
        "launch": cmd_launch,
        "status": cmd_status,
        "upload": cmd_upload,
        "train": cmd_train,
        "status-training": cmd_status_training,
        "kill-training": cmd_kill_training,
        "monitor": cmd_monitor,
        "volume-info": cmd_volume_info,
        "logs": cmd_logs,
        "download": cmd_download,
        "stop": cmd_stop,
        "shell": cmd_shell,
        "all": cmd_all,
    }

    fn = dispatch.get(args.command)
    if fn is None:
        parser.print_help()
        sys.exit(1)

    try:
        fn(args)
    except (FileNotFoundError, ValueError, RuntimeError, TimeoutError) as exc:
        logger.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
