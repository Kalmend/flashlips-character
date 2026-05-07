"""
SSH and runpodctl-based file transfer for RunPod pods.

SSH uses the system's OpenSSH client (built into Windows 10+).
File transfers use ``runpodctl send/receive`` which is peer-to-peer,
requires no server-side setup, and is preinstalled on every RunPod pod.

Install runpodctl locally:
  Windows  -  https://github.com/runpod/runpodctl/releases (add to PATH)
  macOS    -  brew install runpod/runpodctl/runpodctl
  Linux    -  wget -qO- cli.runpod.net | sudo bash
"""

import fnmatch
import logging
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)

# Options applied to every SSH call.
_SSH_OPTS: list[str] = [
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "ConnectTimeout=30",
    "-o", "ServerAliveInterval=60",
    "-o", "ServerAliveCountMax=10",
]

_RUNPODCTL = "runpodctl"


def _ssh_base(host: str, port: int, user: str, key_path: str | None) -> list[str]:
    cmd = ["ssh", *_SSH_OPTS, "-p", str(port)]
    if key_path:
        cmd += ["-i", key_path]
    cmd.append(f"{user}@{host}")
    return cmd


def _generate_code() -> str:
    """A short unique code for a single runpodctl send/receive pair."""
    return f"fl-{uuid.uuid4().hex[:16]}"


def _ensure_runpodctl() -> None:
    if shutil.which(_RUNPODCTL) is None:
        raise FileNotFoundError(
            "runpodctl not found on PATH.\n"
            "Install it from https://github.com/runpod/runpodctl/releases\n"
            "and make sure the binary is on your PATH."
        )


# ---------------------------------------------------------------------------
# SSH command execution
# ---------------------------------------------------------------------------


def run_ssh(
    host: str,
    port: int,
    user: str,
    command: str,
    key_path: str | None = None,
    check: bool = True,
    capture: bool = False,
) -> subprocess.CompletedProcess:
    """Execute *command* on the remote host via SSH."""
    cmd = _ssh_base(host, port, user, key_path) + [command]
    dbg = " ".join(cmd)
    if "RUNPOD_API_KEY" in dbg:
        dbg = "<ssh command omitted: contains RUNPOD_API_KEY>"
    logger.debug("SSH: %s", dbg)
    return subprocess.run(cmd, capture_output=capture, text=True, check=check)


def interactive_ssh(
    host: str,
    port: int,
    user: str,
    key_path: str | None = None,
) -> None:
    """Open an interactive SSH session (blocks until user exits)."""
    cmd = _ssh_base(host, port, user, key_path)
    logger.info("Opening interactive shell on %s:%d ...", host, port)
    subprocess.run(cmd, check=False)


# ---------------------------------------------------------------------------
# Filtered archive creation (pure-Python, no external tar/gzip needed)
# ---------------------------------------------------------------------------


def _matches_exclude(rel_path: str, exclude: Sequence[str]) -> bool:
    """Return True if *rel_path* matches any exclude pattern."""
    parts = Path(rel_path).parts
    for pattern in exclude:
        if fnmatch.fnmatch(rel_path, pattern):
            return True
        for part in parts:
            if fnmatch.fnmatch(part, pattern):
                return True
            if pattern.endswith("/") and fnmatch.fnmatch(part + "/", pattern):
                return True
    return False


def _create_filtered_archive(
    source_dir: Path,
    exclude: Sequence[str],
) -> Path:
    """Create a gzipped tar of *source_dir* with excluded paths filtered out.

    Returns the path to the temporary ``.tar.gz`` file (caller must delete it).
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="fl_upload_"))
    archive_path = tmp_dir / "workspace.tar.gz"

    logger.info("Creating filtered archive of %s ...", source_dir)
    with tarfile.open(archive_path, "w:gz") as tar:
        for path in sorted(source_dir.rglob("*")):
            rel = path.relative_to(source_dir).as_posix()
            if _matches_exclude(rel, exclude):
                continue
            tar.add(path, arcname=rel)

    size_mb = archive_path.stat().st_size / (1024 * 1024)
    logger.info("Archive ready: %.1f MB", size_mb)
    return archive_path


# ---------------------------------------------------------------------------
# runpodctl file transfer
# ---------------------------------------------------------------------------


def upload_path(
    local_path: Path,
    host: str,
    port: int,
    user: str,
    remote_dir: str,
    key_path: str | None = None,
    extract: bool = False,
) -> None:
    """Upload a local file or directory to *remote_dir* on the pod.

    Workflow:
      1. ``runpodctl send`` starts locally (background).
      2. ``runpodctl receive`` runs on the pod via SSH.
      3. If *extract* is True, the received .tar.gz is unpacked into
         *remote_dir* and the archive is deleted.
    """
    _ensure_runpodctl()
    code = _generate_code()
    filename = local_path.name

    logger.info("Sending  %s  (code=%s) ...", local_path, code)

    # Start sender locally (blocks until receiver connects and finishes).
    send_proc = subprocess.Popen(
        [_RUNPODCTL, "send", str(local_path), "--code", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    # Give the sender a moment to start listening.
    time.sleep(3)

    # Receiver on the pod fetches the file into remote_dir.
    receive_cmd = f"mkdir -p {remote_dir} && cd {remote_dir} && {_RUNPODCTL} receive {code}"
    if extract:
        receive_cmd += (
            f" && tar xzf {filename} -C . && rm -f {filename}"
        )

    run_ssh(host, port, user, receive_cmd, key_path=key_path)

    # Wait for the local sender to finish.
    send_proc.wait()
    if send_proc.returncode != 0:
        out = (send_proc.stdout.read() or b"").decode(errors="replace")
        logger.warning("runpodctl send exited %d: %s", send_proc.returncode, out)


def upload_filtered(
    source_dir: Path,
    host: str,
    port: int,
    user: str,
    remote_dir: str,
    key_path: str | None = None,
    exclude: Sequence[str] = (),
) -> None:
    """Archive *source_dir* (minus excluded patterns) and upload to pod.

    The archive is extracted into *remote_dir* on the pod; the temporary
    local archive is deleted after the transfer.
    """
    archive = _create_filtered_archive(source_dir, exclude)
    try:
        upload_path(
            archive, host, port, user,
            remote_dir=remote_dir,
            key_path=key_path,
            extract=True,
        )
    finally:
        shutil.rmtree(archive.parent, ignore_errors=True)


def download_path(
    host: str,
    port: int,
    user: str,
    remote_path: str,
    local_dir: Path,
    key_path: str | None = None,
) -> None:
    """Download a file or directory from the pod to *local_dir*.

    Workflow:
      1. ``runpodctl send`` starts on the pod (background via nohup).
      2. ``runpodctl receive`` runs locally.
    """
    _ensure_runpodctl()
    code = _generate_code()
    local_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Requesting  %s  from pod (code=%s) ...", remote_path, code)

    # Start sender on the pod in background.
    run_ssh(
        host, port, user,
        f"nohup {_RUNPODCTL} send {remote_path} --code {code} > /dev/null 2>&1 &",
        key_path=key_path,
    )

    # Give the remote sender time to start.
    time.sleep(3)

    # Receive locally.
    logger.info("Receiving into %s ...", local_dir)
    subprocess.run(
        [_RUNPODCTL, "receive", code],
        cwd=str(local_dir),
        check=True,
    )
