"""
Settings and path layout for the EC2 training hosts.

Settings come from ``.env`` (see ``.env.example``); ``env_file.load_dotenv`` also reads
the main checkout's ``.env`` when the tools run from a git worktree.

Layout on a host, under ``EC2_REMOTE_ROOT``::

    repo.git/                  bare repo; each run's code snapshot is pushed under refs/flash-lips-runs/<run>
    venv/                      shared Python 3.12 venv built from requirements.cuda.txt
    tools/                     uv and the uv-managed Python
    cache/                     uv, Hugging Face and torch caches (pretrained weights)
    data/                      shared datasets (data/characters/<name>/ ...)
    locks/gpu<N>.lock          per-GPU lock, held (flock) by the run that uses the GPU
    runs/<run>/code/           the run's code snapshot (git archive of the pushed commit)
    runs/<run>/pkg/flash_lips  symlink to ../code: the run's PYTHONPATH entry
    runs/<run>/output/         run.output_dir: checkpoints, TensorBoard logs
    runs/<run>/train.log       stdout and stderr of the run
    runs/<run>/run.json        launch metadata: commit, command, GPU, times
"""

import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from .env_file import CHECKOUT_ROOT, load_dotenv, main_checkout_root

# Keys read from .env / the environment.
REQUIRED_KEYS = (
    "AWS_PROFILE",
    "AWS_REGION",
    "EC2_TRAINERS",
    "EC2_SSH_KEY_PATH",
    "EC2_SSH_USER",
    "EC2_REMOTE_ROOT",
    "EC2_IDLE_STOP_MINUTES",
)
RCLONE_PATH_KEY = "RCLONE_PATH"

# Local paths. Results land in the caller's checkout (worktree); the host IP cache is
# shared by all worktrees through the main checkout.
LOCAL_ROOT = CHECKOUT_ROOT
LOCAL_EC2_OUTPUT = LOCAL_ROOT / "output" / "ec2"
HOST_FILES_DIR = Path(__file__).resolve().parent / "host_files"

# Seconds to wait for SSH after an instance reaches "running".
SSH_READY_TIMEOUT = 300
SSH_POLL_INTERVAL = 10
# Seconds to wait for an instance to reach "running" or "stopped".
INSTANCE_STATE_TIMEOUT = 600

# Service Quotas code of "Running On-Demand G and VT instances" (vCPUs, per region): the
# quota every G and VT instance in the account counts against.
GPU_VCPU_QUOTA_CODE = "L-DB2E81BA"
# Instance families that count against GPU_VCPU_QUOTA_CODE.
GPU_QUOTA_FAMILY_PREFIXES = ("g", "vt")

# The training entry point whose OmegaConf `run.*` paths the CLI fills in.
STAGE1_MODULE = "flash_lips.scripts.training.train_stage1"

# Run names become directory names and git ref names on the host.
RUN_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

# Files the idle watchdog is installed from (scripts/deployment/host_files/).
WATCHDOG_SCRIPT = "flash-lips-idle-watchdog.sh"
WATCHDOG_SERVICE = "flash-lips-idle-watchdog.service"
WATCHDOG_TIMER = "flash-lips-idle-watchdog.timer"
LAUNCH_SCRIPT = "flash-lips-launch.sh"
HOST_REPORT_SCRIPT = "host_report.py"
PREPROCESSING_ENV_SCRIPT = "preprocessing_env.py"

# Requirements the shared venv is built from, hashed to tell whether a run's code
# needs a different venv than the host has.
REQUIREMENTS_FILES = ("requirements.txt", "requirements.cuda.txt")
VENV_REQUIREMENTS_STAMP = ".flash_lips_requirements.sha256"
PYTHON_VERSION = "3.12"

# NVIDIA server driver branch the hosts run; setup installs it when a host's driver is
# older or broken. Branch 580 supports CUDA 13.0, so the torch cu126 wheels run on it.
NVIDIA_DRIVER_BRANCH = "580"


@dataclass(frozen=True)
class RemoteLayout:
    """Paths on a host under EC2_REMOTE_ROOT."""

    root: str

    @property
    def repo_git(self) -> str:
        return f"{self.root}/repo.git"

    @property
    def venv(self) -> str:
        return f"{self.root}/venv"

    @property
    def python(self) -> str:
        return f"{self.root}/venv/bin/python"

    @property
    def tools(self) -> str:
        return f"{self.root}/tools"

    @property
    def uv(self) -> str:
        return f"{self.root}/tools/bin/uv"

    @property
    def cache(self) -> str:
        return f"{self.root}/cache"

    @property
    def data(self) -> str:
        return f"{self.root}/data"

    @property
    def locks(self) -> str:
        return f"{self.root}/locks"

    @property
    def runs(self) -> str:
        return f"{self.root}/runs"

    @property
    def setup(self) -> str:
        return f"{self.root}/setup"

    def run_dir(self, run: str) -> str:
        return f"{self.root}/runs/{run}"

    def run_ref(self, run: str) -> str:
        return f"refs/flash-lips-runs/{run}"


@dataclass(frozen=True)
class EC2Settings:
    profile: str
    region: str
    trainers: dict[str, str]  # host name -> instance id
    ssh_key_path: str
    ssh_user: str
    remote_root: str
    idle_stop_minutes: int

    @property
    def layout(self) -> RemoteLayout:
        return RemoteLayout(self.remote_root)

    def instance_id(self, host: str) -> str:
        if host not in self.trainers:
            raise ValueError(
                f"Unknown host '{host}'. EC2_TRAINERS defines: {', '.join(sorted(self.trainers))}"
            )
        return self.trainers[host]


def parse_trainers(value: str) -> dict[str, str]:
    """Parse ``name=instance-id,name=instance-id`` into a dict."""
    trainers: dict[str, str] = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        name, sep, instance_id = item.partition("=")
        name, instance_id = name.strip(), instance_id.strip()
        if not sep or not name or not instance_id.startswith("i-"):
            raise ValueError(
                f"EC2_TRAINERS entry '{item}' is not name=i-xxxxxxxx "
                "(expected e.g. trainer-1=i-0123456789abcdef0,trainer-2=i-...)"
            )
        trainers[name] = instance_id
    if not trainers:
        raise ValueError("EC2_TRAINERS lists no hosts")
    return trainers


def load_ec2_settings() -> EC2Settings:
    """Read the EC2 settings from the environment and .env; raise if any key is missing."""
    load_dotenv()
    missing = [k for k in REQUIRED_KEYS if not os.environ.get(k)]
    if missing:
        raise ValueError(
            f"Missing settings: {', '.join(missing)}. Add them to .env "
            "(see .env.example; from a worktree the main checkout's .env is read too)."
        )
    key_path = Path(os.path.expanduser(os.environ["EC2_SSH_KEY_PATH"]))
    if not key_path.exists():
        raise FileNotFoundError(f"EC2_SSH_KEY_PATH does not exist: {key_path}")
    idle = os.environ["EC2_IDLE_STOP_MINUTES"]
    if not idle.isdigit() or int(idle) < 1:
        raise ValueError(f"EC2_IDLE_STOP_MINUTES must be a whole number of minutes >= 1, got '{idle}'")
    remote_root = os.environ["EC2_REMOTE_ROOT"].rstrip("/")
    if not remote_root.startswith("/"):
        raise ValueError(f"EC2_REMOTE_ROOT must be an absolute path, got '{remote_root}'")
    return EC2Settings(
        profile=os.environ["AWS_PROFILE"],
        region=os.environ["AWS_REGION"],
        trainers=parse_trainers(os.environ["EC2_TRAINERS"]),
        ssh_key_path=key_path.as_posix(),
        ssh_user=os.environ["EC2_SSH_USER"],
        remote_root=remote_root,
        idle_stop_minutes=int(idle),
    )


def rclone_executable() -> str:
    """Path of the rclone binary: RCLONE_PATH, else rclone on PATH."""
    load_dotenv()
    configured = os.environ.get(RCLONE_PATH_KEY)
    if configured:
        path = Path(os.path.expanduser(configured))
        if not path.exists():
            raise FileNotFoundError(f"{RCLONE_PATH_KEY} does not exist: {path}")
        return str(path)
    found = shutil.which("rclone")
    if found is None:
        raise FileNotFoundError(
            "rclone not found. Install it (winget install Rclone.Rclone) and open a new shell, "
            f"or set {RCLONE_PATH_KEY} in .env to the rclone.exe path."
        )
    return found


def host_cache_file() -> Path:
    """JSON file of host name -> private IP, shared by the main checkout and its worktrees."""
    root = main_checkout_root(LOCAL_ROOT) or LOCAL_ROOT
    return root / "output" / "ec2" / "hosts.json"


def validate_run_name(run: str) -> str:
    if not RUN_NAME_PATTERN.match(run):
        raise ValueError(
            f"Invalid run name '{run}': use letters, digits, '.', '_' or '-' "
            "(up to 64 characters, starting with a letter or digit)"
        )
    return run
