"""
Operations on an EC2 training host over SSH: idle watchdog, setup (driver, uv, Python,
venv), run launch and kill, and the host report used by status and monitor.

None of these need AWS credentials; only the host's private IP, the SSH key and the VPN.
"""

import base64
import hashlib
import json
import logging
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .ec2_config import (
    HOST_FILES_DIR,
    HOST_REPORT_SCRIPT,
    PREPROCESSING_ENV_SCRIPT,
    LAUNCH_SCRIPT,
    NVIDIA_DRIVER_BRANCH,
    PYTHON_VERSION,
    REQUIREMENTS_FILES,
    SSH_POLL_INTERVAL,
    SSH_READY_TIMEOUT,
    VENV_REQUIREMENTS_STAMP,
    WATCHDOG_SCRIPT,
    WATCHDOG_SERVICE,
    WATCHDOG_TIMER,
    RemoteLayout,
)
from .ssh_client import interactive_ssh, run_ssh

logger = logging.getLogger(__name__)

_UV_INSTALLER = "https://astral.sh/uv/install.sh"
_REBOOT_GRACE_SECONDS = 30


class HostUnreachableError(RuntimeError):
    """SSH to the host failed (stopped instance, VPN down, or wrong IP)."""


@dataclass(frozen=True)
class SshTarget:
    name: str
    ip: str
    user: str
    key_path: str
    port: int = 22

    def run(self, command: str, *, check: bool = True, capture: bool = True,
            input: str | None = None, timeout: float | None = None) -> subprocess.CompletedProcess:
        """Run *command* on the host. SSH's own failure (exit 255) raises HostUnreachableError."""
        try:
            result = run_ssh(self.ip, self.port, self.user, command, key_path=self.key_path,
                             check=False, capture=capture, input=input, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise HostUnreachableError(f"{self.name} ({self.ip}): SSH command timed out after {timeout} s") from exc
        if result.returncode == 255:
            detail = (result.stderr or "").strip() if capture else ""
            raise HostUnreachableError(
                f"Cannot reach {self.name} over SSH at {self.ip}: {detail or 'ssh exited 255'}. "
                "Is the instance running (`ec2 status`) and the VPN connected?"
            )
        if check and result.returncode != 0:
            out = ((result.stdout or "") + (result.stderr or "")).strip() if capture else ""
            raise RuntimeError(
                f"{self.name}: remote command failed (exit {result.returncode}): {command[:200]}"
                + (f"\n{out}" if out else "")
            )
        return result

    def bash(self, script: str, *, sudo: bool = False, check: bool = True, capture: bool = True,
             timeout: float | None = None) -> subprocess.CompletedProcess:
        """Run a bash script on the host, sent on stdin."""
        return self.run("sudo bash -s" if sudo else "bash -s", check=check, capture=capture,
                        input=script, timeout=timeout)

    def reachable(self, timeout: float = 20) -> bool:
        try:
            return self.run("true", check=False, timeout=timeout).returncode == 0
        except HostUnreachableError:
            return False

    def interactive(self) -> None:
        interactive_ssh(self.ip, self.port, self.user, self.key_path)


def wait_for_ssh(target: SshTarget, timeout: int = SSH_READY_TIMEOUT) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if target.reachable(timeout=SSH_POLL_INTERVAL + 10):
            return
        time.sleep(SSH_POLL_INTERVAL)
    raise HostUnreachableError(f"{target.name}: no SSH at {target.ip} after {timeout} s")


def _host_file(name: str) -> str:
    """A file from host_files/ with LF line endings (the checkout may have CRLF)."""
    return (HOST_FILES_DIR / name).read_text(encoding="utf-8").replace("\r\n", "\n")


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


# ---------------------------------------------------------------------------
# Idle watchdog
# ---------------------------------------------------------------------------


def watchdog_install_script(idle_minutes: int) -> str:
    """Root bash script that installs (or updates) the watchdog and enables its timer."""
    files = [
        (WATCHDOG_SCRIPT, "/usr/local/sbin/flash-lips-idle-watchdog", "755"),
        (WATCHDOG_SERVICE, f"/etc/systemd/system/{WATCHDOG_SERVICE}", "644"),
        (WATCHDOG_TIMER, f"/etc/systemd/system/{WATCHDOG_TIMER}", "644"),
    ]
    lines = [
        "set -euo pipefail",
        "install -d -m 755 /etc/flash-lips /var/lib/flash-lips-watchdog",
        'tmp=$(mktemp)',
    ]
    for name, dest, mode in files:
        lines.append(f"printf %s {_b64(_host_file(name))} | base64 -d > \"$tmp\"")
        lines.append(f"install -m {mode} \"$tmp\" {dest}")
    lines += [
        'rm -f "$tmp"',
        f"printf 'IDLE_MINUTES={idle_minutes}\\nDRY_RUN=0\\n' > /etc/flash-lips/idle-watchdog.conf",
        "systemctl daemon-reload",
        f"systemctl enable --now {WATCHDOG_TIMER} >/dev/null 2>&1",
        f"systemctl is-active {WATCHDOG_TIMER}",
    ]
    return "\n".join(lines) + "\n"


def install_watchdog(target: SshTarget, idle_minutes: int) -> None:
    result = target.bash(watchdog_install_script(idle_minutes), sudo=True)
    state = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    if state != "active":
        raise RuntimeError(f"{target.name}: idle watchdog timer is '{state}', expected 'active'")
    logger.info("%s: idle watchdog active (stops the host after %d idle minutes)", target.name, idle_minutes)


# ---------------------------------------------------------------------------
# NVIDIA driver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DriverStatus:
    working: bool
    version: str | None  # e.g. "580.126.20"
    gpu_count: int
    kernel: str
    detail: str

    @property
    def branch(self) -> int | None:
        if not self.version:
            return None
        return int(self.version.split(".")[0])


_DRIVER_PROBE = r"""
echo "kernel=$(uname -r)"
if out=$(timeout 60 nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>&1); then
    echo "working=1"
    echo "version=$(echo "$out" | head -1)"
    echo "gpus=$(echo "$out" | grep -c .)"
else
    echo "working=0"
    echo "detail=$(echo "$out" | head -1)"
    echo "version=$(modinfo -F version nvidia 2>/dev/null || cat /sys/module/nvidia/version 2>/dev/null || true)"
    echo "gpus=0"
fi
"""


def driver_status(target: SshTarget) -> DriverStatus:
    out = target.bash(_DRIVER_PROBE).stdout
    values = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    return DriverStatus(
        working=values.get("working") == "1",
        version=values.get("version") or None,
        gpu_count=int(values.get("gpus", "0") or 0),
        kernel=values.get("kernel", "?"),
        detail=values.get("detail", ""),
    )


# Modules built for another kernel (a kernel update without a rebuild): rebuild the DKMS
# module for the running kernel, then load it.
_DRIVER_REPAIR = r"""
set -uo pipefail
kernel=$(uname -r)
modprobe nvidia && modprobe nvidia_uvm && nvidia-smi -L >/dev/null 2>&1 && { echo "repaired: modules loaded"; exit 0; }
if dkms status 2>/dev/null | grep -q '^nvidia'; then
    export DEBIAN_FRONTEND=noninteractive
    dpkg -s "linux-headers-$kernel" >/dev/null 2>&1 || { apt-get update -q && apt-get install -y -q "linux-headers-$kernel"; }
    dkms autoinstall -k "$kernel"
    modprobe nvidia && modprobe nvidia_uvm && nvidia-smi -L >/dev/null 2>&1 && { echo "repaired: dkms rebuild for $kernel"; exit 0; }
fi
echo "not repaired"
exit 1
"""


def _driver_install_script(branch: str) -> str:
    """Root script installing the NVIDIA server driver branch (headless, DKMS) and its utils."""
    return (
        "set -euo pipefail\n"
        "export DEBIAN_FRONTEND=noninteractive\n"
        "apt-get update -q\n"
        f"apt-get install -y -q nvidia-headless-{branch}-server nvidia-utils-{branch}-server "
        '"linux-headers-$(uname -r)"\n'
    )


def reboot(target: SshTarget) -> None:
    logger.info("%s: rebooting ...", target.name)
    try:
        target.run("sudo systemctl reboot", check=False, timeout=30)
    except HostUnreachableError:
        pass
    time.sleep(_REBOOT_GRACE_SECONDS)
    wait_for_ssh(target)
    logger.info("%s: back after reboot", target.name)


def ensure_driver(target: SshTarget, branch: str = NVIDIA_DRIVER_BRANCH) -> tuple[DriverStatus, DriverStatus]:
    """Check the NVIDIA driver; repair it, or install *branch* when it is older or broken.

    Returns (before, after). Raises RuntimeError when the driver cannot be made to work.
    """
    before = driver_status(target)
    logger.info("%s: kernel %s, driver %s, working=%s, GPUs=%d",
                target.name, before.kernel, before.version, before.working, before.gpu_count)
    status = before
    if not status.working:
        logger.info("%s: driver not working (%s); trying a module load / DKMS rebuild", target.name, status.detail)
        result = target.bash(_DRIVER_REPAIR, sudo=True, check=False, capture=True)
        lines = (result.stdout or "").strip().splitlines()
        logger.info("%s: %s", target.name, lines[-1] if lines else "no output from the repair")
        status = driver_status(target)
    if not status.working or (status.branch is not None and status.branch < int(branch)):
        logger.info("%s: installing NVIDIA driver branch %s-server", target.name, branch)
        target.bash(_driver_install_script(branch), sudo=True, capture=False)
        reboot(target)
        status = driver_status(target)
    if not status.working:
        raise RuntimeError(
            f"{target.name}: the NVIDIA driver does not work after repair ({status.detail}). "
            f"Kernel {status.kernel}, module version {status.version}. "
            "Fix it by hand: `ec2 shell <host>`, then check `dkms status` and `nvidia-smi`."
        )
    return before, status


# ---------------------------------------------------------------------------
# uv, Python and the shared venv
# ---------------------------------------------------------------------------


def requirements_hash(checkout: Path) -> str:
    """SHA-256 over the requirements files the shared venv is built from."""
    digest = hashlib.sha256()
    for name in REQUIREMENTS_FILES:
        digest.update(name.encode())
        digest.update((checkout / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def _uv_env(layout: RemoteLayout) -> str:
    return (
        f"export UV_PYTHON_INSTALL_DIR={layout.tools}/python UV_CACHE_DIR={layout.cache}/uv "
        "UV_PYTHON_PREFERENCE=only-managed UV_NO_PROGRESS=1"
    )


# GUI OpenCV wheels (pulled in by requirements.txt and mediapipe) link libGL.so.1, which a
# headless server need not have. Their -headless twins provide the same cv2 module without it.
# The contrib wheel is installed last: its cv2 is a superset of the plain one's.
_GUI_OPENCV_PACKAGES = ("opencv-python", "opencv-contrib-python")


def _headless_opencv_script(layout: RemoteLayout) -> str:
    """Bash that replaces installed GUI OpenCV wheels in the venv by their -headless twins."""
    py = f"--python {layout.python}"
    return f"""
gui_opencv=""
for pkg in {' '.join(_GUI_OPENCV_PACKAGES)}; do
    ver=$({layout.uv} pip show {py} "$pkg" 2>/dev/null | sed -n 's/^Version: //p' || true)
    if [ -n "$ver" ]; then
        gui_opencv="$gui_opencv $pkg==$ver"
    fi
done
if [ -n "$gui_opencv" ]; then
    {layout.uv} pip uninstall {py} $(for spec in $gui_opencv; do echo "${{spec%%==*}}"; done)
    for spec in $gui_opencv; do
        {layout.uv} pip install {py} --no-deps --reinstall "${{spec%%==*}}-headless==${{spec#*==}}"
    done
    echo "OPENCV_HEADLESS_INSTALLED:$gui_opencv"
fi
{layout.python} -c "import cv2"
"""


def ensure_python_env(target: SshTarget, layout: RemoteLayout, checkout: Path) -> bool:
    """Install uv, Python and the venv; reinstall requirements when they changed.

    Returns True when packages were installed.
    """
    req_hash = requirements_hash(checkout)
    files = "\n".join(
        f"printf %s {_b64((checkout / n).read_text(encoding='utf-8').replace(chr(13) + chr(10), chr(10)))}"
        f" | base64 -d > {layout.setup}/{n}"
        for n in REQUIREMENTS_FILES
    )
    stamp = f"{layout.venv}/{VENV_REQUIREMENTS_STAMP}"
    script = f"""
set -euo pipefail
{_uv_env(layout)}
mkdir -p {layout.setup} {layout.tools}/bin {layout.cache} {layout.data} {layout.runs} {layout.locks}
if [ ! -x {layout.uv} ]; then
    curl -LsSf {_UV_INSTALLER} | env UV_INSTALL_DIR={layout.tools}/bin UV_NO_MODIFY_PATH=1 sh
fi
{layout.uv} --version
{layout.uv} python install {PYTHON_VERSION}
if [ ! -x {layout.python} ]; then
    {layout.uv} venv --python {PYTHON_VERSION} {layout.venv}
fi
{files}
if [ "$(cat {stamp} 2>/dev/null || true)" = "{req_hash}" ]; then
    echo "REQUIREMENTS_UNCHANGED"
else
    rm -f {stamp}
    cd {layout.setup}
    {layout.uv} pip install --python {layout.python} --index-strategy unsafe-best-match -r requirements.cuda.txt
    echo "{req_hash}" > {stamp}
    echo "REQUIREMENTS_INSTALLED"
fi
{_headless_opencv_script(layout)}
"""
    result = target.bash(script, capture=True)
    out = result.stdout or ""
    tail = "\n".join(out.strip().splitlines()[-15:])
    logger.info("%s: python env:\n%s", target.name, tail)
    return "REQUIREMENTS_INSTALLED" in out


def venv_requirements_hash(target: SshTarget, layout: RemoteLayout) -> str | None:
    out = target.run(f"cat {layout.venv}/{VENV_REQUIREMENTS_STAMP} 2>/dev/null || true").stdout.strip()
    return out or None


_ARCH_PATTERN = re.compile(r"(sm|compute)_(\d+)(\d)([a-z]?)")


def torch_covers_capability(arch_list: list[str], capability: tuple[int, int]) -> bool:
    """True when a torch build for *arch_list* has kernels that run on a GPU of *capability*.

    Kernel binaries (sm_XY) run on GPUs of the same major version and an equal or higher
    minor version: sm_86 code runs on an sm_89 L40S, but nothing below sm_120 runs on an
    sm_120 Blackwell. PTX (compute_XY) is compiled at load time for any GPU of capability
    XY or higher. Arch-specific targets (sm_90a) run only on their own capability.
    """
    major, minor = capability
    for arch in arch_list:
        m = _ARCH_PATTERN.fullmatch(arch)
        if m is None:
            continue
        kind, a_major, a_minor, suffix = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        if suffix == "a":
            if (a_major, a_minor) == (major, minor):
                return True
        elif kind == "sm" and a_major == major and a_minor <= minor:
            return True
        elif kind == "compute" and (a_major, a_minor) <= (major, minor):
            return True
    return False


def check_torch(target: SshTarget, layout: RemoteLayout, expected_gpus: int) -> dict:
    """Ask the venv's torch what it sees, its arch list and its TF32 defaults.

    Raises unless it sees *expected_gpus* CUDA GPUs and has kernels for them.
    """
    code = (
        "import json, torch; "
        "print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, "
        "'gpus': torch.cuda.device_count(), "
        "'names': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "
        "'capability': list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None, "
        "'arch_list': torch.cuda.get_arch_list(), "
        "'cudnn_tf32': torch.backends.cudnn.allow_tf32, "
        "'matmul_tf32': torch.backends.cuda.matmul.allow_tf32}))"
    )
    out = target.run(f"{layout.python} -c {shlex.quote(code)}").stdout.strip().splitlines()[-1]
    info = json.loads(out)
    if info["gpus"] != expected_gpus:
        raise RuntimeError(
            f"{target.name}: torch {info['torch']} sees {info['gpus']} GPUs, nvidia-smi sees {expected_gpus}"
        )
    if info["capability"] and not torch_covers_capability(info["arch_list"], tuple(info["capability"])):
        major, minor = info["capability"]
        raise RuntimeError(
            f"{target.name}: torch {info['torch']} has no kernels for the {info['names'][0]} "
            f"(compute capability {major}.{minor}, sm_{major}{minor}); it is built for "
            f"{' '.join(info['arch_list'])}. Training would fail at the first CUDA kernel. "
            "This GPU needs a torch build for a newer CUDA (the index URL in requirements.cuda.txt)."
        )
    return info


def prepare_preprocessing_env(target: SshTarget, layout: RemoteLayout, timeout: float = 1800) -> str:
    """Make the venv ready for preprocessing and check it; return the script's report.

    Runs host_files/preprocessing_env.py, which unpacks MediaPipe's GL library under
    ROOT/tools/gl, swaps the CPU onnxruntime that insightface pulls in for onnxruntime-gpu,
    fetches the FaceLandmarker model, then checks audio decoding, MediaPipe and InsightFace
    on the GPU. It runs after every requirements install, which brings the CPU onnxruntime
    back. Raises (through target.run) when a check fails.
    """
    script = f"{layout.setup}/{PREPROCESSING_ENV_SCRIPT}"
    command = (f"mkdir -p {shlex.quote(layout.setup)} && cat > {shlex.quote(script)} && "
               f"{layout.python} {shlex.quote(script)} {shlex.quote(layout.root)}")
    return target.run(command, input=_host_file(PREPROCESSING_ENV_SCRIPT), timeout=timeout).stdout


# ---------------------------------------------------------------------------
# Host report, runs
# ---------------------------------------------------------------------------


def host_report(target: SshTarget, layout: RemoteLayout, lines: int = 5,
                runs: list[str] | None = None, timeout: float = 120) -> dict:
    args = " ".join(shlex.quote(a) for a in [layout.root, str(lines), *(runs or [])])
    result = target.run(f"python3 - {args}", input=_host_file(HOST_REPORT_SCRIPT), timeout=timeout)
    return json.loads(result.stdout)


def disk_report(target: SshTarget, layout: RemoteLayout) -> str:
    """Human-readable disk use: the root filesystem, our directories and the home directory."""
    script = f"""
df -h / | tail -1 | awk '{{print "filesystem /: " $3 " used of " $2 " (" $5 "), " $4 " free"}}'
echo "{layout.root}:"
du -sh {layout.root}/* 2>/dev/null | sed 's/^/  /'
echo "$HOME (not ours unless under {layout.root}):"
du -sh "$HOME"/* "$HOME"/.cache 2>/dev/null | sed 's/^/  /'
"""
    return target.bash(script, check=False).stdout.rstrip()


def launch_run(target: SshTarget, layout: RemoteLayout, run: str, gpu: str, command: list[str]) -> str:
    """Start the run with the launcher from the run's own code snapshot; return its output."""
    launcher = f"{layout.run_dir(run)}/code/scripts/deployment/host_files/{LAUNCH_SCRIPT}"
    args = " ".join(shlex.quote(a) for a in [layout.root, run, gpu, "--", *command])
    result = target.run(f"bash {shlex.quote(launcher)} {args}", check=False)
    out = ((result.stdout or "") + (result.stderr or "")).strip()
    if result.returncode != 0:
        raise RuntimeError(f"{target.name}: run '{run}' did not start:\n{out}")
    return out


_KILL_SCRIPT = r"""
set -uo pipefail
run_dir="$1"; run="$2"
pid=$(cat "$run_dir/pid" 2>/dev/null || true)
alive() { tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "FLASH_LIPS_RUN=$run"; }
if [ -z "$pid" ] || ! alive; then echo "not running"; exit 0; fi
touch "$run_dir/killed"
kill -TERM -- "-$pid" 2>/dev/null || true
for _ in $(seq 30); do alive || { echo "stopped"; exit 0; }; sleep 1; done
kill -KILL -- "-$pid" 2>/dev/null || true
sleep 2
alive && { echo "still running"; exit 1; }
echo "killed (SIGKILL)"
"""


def kill_run(target: SshTarget, layout: RemoteLayout, run: str) -> str:
    script = _KILL_SCRIPT.replace('run_dir="$1"; run="$2"',
                                  f"run_dir={shlex.quote(layout.run_dir(run))}; run={shlex.quote(run)}")
    return target.bash(script).stdout.strip()
