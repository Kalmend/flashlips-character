"""
SSH command execution, plus scp and runpodctl file transfer for RunPod pods.

SSH uses the system's OpenSSH client (built into Windows 10+). ``run_ssh`` and
``interactive_ssh`` serve both targets: RunPod pods and the EC2 hosts
(``ec2.py``; its transfers are in ``ec2_transfer.py``).
RunPod file transfers use ``runpodctl send/receive`` which is peer-to-peer,
requires no server-side setup, and is preinstalled on every RunPod pod.

Install runpodctl locally:
  Windows  -  https://github.com/runpod/runpodctl/releases (add to PATH)
  macOS    -  brew install runpod/runpodctl/runpodctl
  Linux    -  wget -qO- cli.runpod.net | sudo bash
"""

import fnmatch
import logging
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)

# Temporary archives land here instead of the OS temp folder so they are
# visible in the workspace and easy to inspect if a transfer fails.
# They are always cleaned up by the finally blocks after each transfer.
_WORKSPACE_TEMP = Path(__file__).parents[2] / "temp"

# Options applied to every SSH call. Host keys are not checked: pods and hosts are
# reached by IP, and a RunPod pod gets a new host key each launch. LogLevel=ERROR hides
# the "Permanently added ... to known hosts" warning this causes on every call.
SSH_OPTIONS: list[str] = [
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "LogLevel=ERROR",
    "-o", "ConnectTimeout=30",
    "-o", "ServerAliveInterval=60",
    "-o", "ServerAliveCountMax=10",
]

_RUNPODCTL = "runpodctl"


def _ssh_base(host: str, port: int, user: str, key_path: str | None) -> list[str]:
    cmd = ["ssh", *SSH_OPTIONS, "-p", str(port)]
    if key_path:
        cmd += ["-i", key_path]
    cmd.append(f"{user}@{host}")
    return cmd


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
    input: str | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess:
    """Execute *command* on the remote host via SSH.

    *input* is sent to the command's stdin (e.g. a script for ``bash -s``). It is sent
    as UTF-8 bytes, so newlines stay LF on Windows. Captured output is returned as str.
    """
    cmd = _ssh_base(host, port, user, key_path) + [command]
    dbg = " ".join(cmd)
    if "RUNPOD_API_KEY" in dbg:
        dbg = "<ssh command omitted: contains RUNPOD_API_KEY>"
    logger.debug("SSH: %s", dbg)
    result = subprocess.run(
        cmd, capture_output=capture, check=False, timeout=timeout,
        input=input.encode("utf-8") if input is not None else None,
    )
    if capture:
        result.stdout = result.stdout.decode("utf-8", errors="replace")
        result.stderr = result.stderr.decode("utf-8", errors="replace")
    if check:
        result.check_returncode()
    return result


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
    _WORKSPACE_TEMP.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="fl_upload_", dir=_WORKSPACE_TEMP))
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
      1. ``runpodctl send`` starts locally; it generates a word code and
         prints "code is: <code>" to stdout.
      2. We read the code from the sender's stdout.
      3. ``runpodctl receive <code>`` runs on the pod via SSH.
      4. If *extract* is True, the received archive is unpacked into
         *remote_dir* and deleted.
    """
    _ensure_runpodctl()
    filename = local_path.name

    logger.info("Sending  %s  via runpodctl ...", local_path)

    # Start sender locally — it blocks until the receiver connects and finishes.
    # We let runpodctl generate its own relay code (don't pass --code).
    send_proc = subprocess.Popen(
        [_RUNPODCTL, "send", str(local_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    # Read lines from the sender until we find the generated code.
    # v1.x prints the bare code as the first line; v2.x prints "code is: <code>".
    code: str | None = None
    assert send_proc.stdout is not None
    for raw in send_proc.stdout:
        line = raw.decode(errors="replace").strip()
        if not line:
            continue
        if "code is:" in line:
            code = line.split("code is:")[-1].strip()
        else:
            code = line
        logger.info("runpodctl code: %s", code)
        break

    if not code:
        send_proc.wait()
        raise RuntimeError(
            f"runpodctl send did not emit a code (exit={send_proc.returncode}). "
            "Is runpodctl installed and the file path valid?"
        )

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
    """Archive *source_dir* (minus excluded patterns) and upload to pod via scp.

    The archive is extracted into *remote_dir* on the pod; the temporary
    local archive is deleted after the transfer.
    """
    archive = _create_filtered_archive(source_dir, exclude)
    archive_name = archive.name
    try:
        size_mb = archive.stat().st_size / (1024 * 1024)
        logger.info("Uploading %.1f MB archive via scp...", size_mb)

        scp_cmd = ["scp", *SSH_OPTIONS, "-P", str(port)]
        if key_path:
            scp_cmd += ["-i", key_path]
        scp_cmd += [str(archive), f"{user}@{host}:{remote_dir}/{archive_name}"]
        subprocess.run(scp_cmd, check=True)

        run_ssh(
            host, port, user,
            f"tar xzf {remote_dir}/{archive_name} -C {remote_dir} && rm {remote_dir}/{archive_name}",
            key_path=key_path,
        )
        logger.info("Source upload complete.")
    finally:
        shutil.rmtree(archive.parent, ignore_errors=True)


def upload_dir_scp(
    local_path: Path,
    host: str,
    port: int,
    user: str,
    remote_dir: str,
    key_path: str | None = None,
) -> None:
    """Upload a local directory to the pod using scp (faster than runpodctl for large dirs).

    Creates an uncompressed tar (skipping gzip saves significant time for
    already-compressed files such as PNGs), transfers via scp over the
    existing SSH connection, then extracts on the pod.
    """
    archive_name = f"{local_path.name}.tar"
    _WORKSPACE_TEMP.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="fl_upload_", dir=_WORKSPACE_TEMP))
    archive_path = tmp_dir / archive_name
    try:
        logger.info("Creating archive of %s ...", local_path)
        with tarfile.open(archive_path, "w:") as tar:
            tar.add(local_path, arcname=local_path.name)
        size_mb = archive_path.stat().st_size / (1024 * 1024)
        logger.info("Archive ready: %.0f MB  —  uploading via scp...", size_mb)

        scp_cmd = ["scp", *SSH_OPTIONS, "-P", str(port)]
        if key_path:
            scp_cmd += ["-i", key_path]
        scp_cmd += [str(archive_path), f"{user}@{host}:{remote_dir}/{archive_name}"]
        subprocess.run(scp_cmd, check=True)

        run_ssh(
            host, port, user,
            f"tar xf {remote_dir}/{archive_name} -C {remote_dir} && rm {remote_dir}/{archive_name}",
            key_path=key_path,
        )
        logger.info("Upload complete.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def download_dir_scp(
    host: str,
    port: int,
    user: str,
    remote_path: str,
    local_dir: Path,
    key_path: str | None = None,
    tar_exclude: Sequence[str] = (),
    tmp_prefix: str = "fl_dl_",
) -> None:
    """Download a remote directory from the pod via scp.

    Tars the remote directory on the pod, scp's the archive locally,
    extracts it into *local_dir*, then removes the remote archive.
    Pass *tar_exclude* patterns (shell globs) to skip matching files from the
    remote archive, e.g. ``['*epoch*.pt']`` to skip per-epoch checkpoints.
    Pass *tmp_prefix* to guarantee unique local temp filenames when multiple
    downloads run concurrently.
    """
    remote_parent = remote_path.rstrip("/").rsplit("/", 1)[0]
    dir_name = remote_path.rstrip("/").rsplit("/", 1)[-1]
    archive_name = f"{dir_name}.tar"
    remote_archive = f"/workspace/{archive_name}"

    local_dir.mkdir(parents=True, exist_ok=True)
    _WORKSPACE_TEMP.mkdir(parents=True, exist_ok=True)
    tmp_archive = Path(tempfile.mktemp(prefix=tmp_prefix, suffix=".tar", dir=_WORKSPACE_TEMP))

    exclude_flags = "".join(f" --exclude='{p}'" for p in tar_exclude)
    logger.info("Creating remote archive of %s ...", remote_path)
    run_ssh(
        host, port, user,
        f"tar cf {remote_archive} -C {remote_parent}{exclude_flags} {dir_name}",
        key_path=key_path,
    )

    logger.info("Downloading archive via scp ...")
    scp_cmd = ["scp", *SSH_OPTIONS, "-P", str(port)]
    if key_path:
        scp_cmd += ["-i", key_path]
    scp_cmd += [f"{user}@{host}:{remote_archive}", str(tmp_archive)]
    subprocess.run(scp_cmd, check=True)

    logger.info("Extracting into %s ...", local_dir)
    with tarfile.open(tmp_archive, "r:") as tar:
        # Strip the leading directory component (dir_name/) so contents land
        # directly in local_dir rather than local_dir/<dir_name>/...
        prefix = dir_name + "/"
        for member in tar.getmembers():
            if member.name == dir_name:
                continue  # skip the root directory entry itself
            if member.name.startswith(prefix):
                member.name = member.name[len(prefix):]
            tar.extract(member, path=local_dir)
    tmp_archive.unlink(missing_ok=True)

    run_ssh(
        host, port, user,
        f"rm {remote_archive}",
        key_path=key_path,
    )
    logger.info("Download complete.")


def download_path(
    host: str,
    port: int,
    user: str,
    remote_path: str,
    local_dir: Path,
    key_path: str | None = None,
) -> None:
    """Download a file or directory from the pod to *local_dir*.

    Mirrors upload_path's approach: the pod runs ``runpodctl send``
    synchronously via an SSH Popen so its stdout streams to us.  We read
    the generated code from that stream, then start ``runpodctl receive``
    locally while the sender is still alive.  Both processes finish
    naturally when the transfer completes.
    """
    _ensure_runpodctl()
    local_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting runpodctl send for  %s  on pod ...", remote_path)

    # Run the pod sender synchronously (not in background).  SSH keeps the
    # channel open and streams runpodctl's stdout back to us.
    ssh_cmd = _ssh_base(host, port, user, key_path) + [
        f"{_RUNPODCTL} send {shlex.quote(remote_path)}"
    ]
    send_proc = subprocess.Popen(
        ssh_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    # Read lines until runpodctl emits its generated word code.
    # v1.x (pod default) prints the bare code as the first line of stdout.
    # v2.x prints "code is: <code>".  Handle both.
    code: str | None = None
    assert send_proc.stdout is not None
    for line in send_proc.stdout:
        line = line.strip()
        if not line:
            continue
        if "code is:" in line:
            code = line.split("code is:")[-1].strip()
        else:
            # v1.x: first non-empty stdout line is the bare code
            code = line
        logger.info("runpodctl code: %s", code)
        break

    if not code:
        send_proc.wait()
        raise RuntimeError(
            "runpodctl send on pod did not emit a code. "
            "Is runpodctl installed on the pod and the path valid?"
        )

    # Receive locally while the pod sender is still running.
    # Give the sender a moment to register the relay room before connecting.
    time.sleep(4)
    logger.info("Receiving (code=%s) into %s ...", code, local_dir)
    subprocess.run(
        [_RUNPODCTL, "receive", code],
        cwd=str(local_dir),
        check=True,
    )

    # Wait for the pod sender to finish cleanly.
    send_proc.wait()
