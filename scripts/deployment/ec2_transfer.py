"""
File transfer between this machine and an EC2 training host.

Every transfer goes through ``HostTransfer``'s three methods, so a backend can change
without touching the CLI:

    push_code      a git snapshot of the caller's checkout (worktree) for one run:
                   a commit of the working tree (tracked and untracked, .gitignore applied)
                   is made without touching the checkout, pushed over SSH to the host's
                   bare repo under refs/flash-lips-runs/<run>, and unpacked into
                   runs/<run>/code. The commit SHA is the run's provenance.
    push_data      rclone copy over SFTP of a folder (or one file) into data/<name>:
                   incremental (size and mod time),
                   resumable (partial files are uploaded under a temporary name), and
                   each transferred file is checked by MD5 on both ends.
    fetch_results  rclone copy over SFTP of runs/<run> (logs, metrics, and the checkpoints
                   selected: best by default) into output/ec2/<host>/<run>/; files already
                   there are skipped.

Uses native git, Windows OpenSSH and rclone; nothing is written to the global rclone config.
"""

import logging
import os
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .ec2_config import RemoteLayout, rclone_executable
from .ec2_host import SshTarget
from .ssh_client import SSH_OPTIONS

logger = logging.getLogger(__name__)

# Commits made for snapshots carry a fixed identity and message: provenance is the
# parent commit and the tree, not the author.
_SNAPSHOT_IDENTITY = {
    "GIT_AUTHOR_NAME": "flash_lips snapshot",
    "GIT_AUTHOR_EMAIL": "snapshot@flash-lips.invalid",
    "GIT_COMMITTER_NAME": "flash_lips snapshot",
    "GIT_COMMITTER_EMAIL": "snapshot@flash-lips.invalid",
}

# Run files that never come back: the code snapshot (its commit SHA is in run.json).
_FETCH_EXCLUDE = ("/code/**", "/pkg/**")
# Which checkpoints fetch_results brings back. The Stage 1 trainer writes, per model,
# *_best.pt, *_final.pt and *_latest_epochNNN.pt with the optimizer state (about 3.7 GB
# for both models) and *_ema_best.pt / *_ema_latest_epochNNN.pt without it (about 0.7 GB);
# with training.keep_ema_every_n_epochs also *_ema_epochNNN.pt (about 0.7 GB per kept
# epoch), which only "ema-epochs" and "all" bring back.
# Logs, metrics and run metadata always come back.
CHECKPOINT_SELECTIONS: dict[str, tuple[str, ...]] = {
    "none": (),
    "ema-best": ("*_ema_best.pt", "*_ema_best_sync.pt"),
    "ema-epochs": ("*_ema_best.pt", "*_ema_best_sync.pt", "*_ema_epoch*.pt"),
    "best": ("*_best.pt", "*_best_sync.pt"),
    "best-final": ("*_best.pt", "*_best_sync.pt", "*_final.pt"),
    "all": ("*.pt",),
}
DEFAULT_CHECKPOINTS = "best"

# Parallel file transfers and checks for push_data. Each file costs a few round trips
# over the VPN (open, write, close, set mod time, remote md5sum), so many small files
# need many parallel transfers.
DATA_TRANSFERS = 16
_FETCH_TRANSFERS = 4


@dataclass(frozen=True)
class Snapshot:
    sha: str        # the commit pushed for the run
    base: str       # HEAD of the checkout when the snapshot was taken
    dirty: bool     # True when the working tree differed from HEAD


def _git(checkout: Path, *args: str, env: dict | None = None) -> str:
    result = subprocess.run(
        ["git", "-C", str(checkout), *args],
        capture_output=True, text=True, env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def snapshot_commit(checkout: Path, message: str) -> Snapshot:
    """Commit the working tree of *checkout* without changing its index, files or refs.

    A copy of the index takes ``git add -A`` (so untracked files that .gitignore does
    not exclude are included), and the tree becomes a commit whose parent is HEAD.
    Returns HEAD itself when the working tree matches it.
    """
    head = _git(checkout, "rev-parse", "HEAD")
    index = Path(_git(checkout, "rev-parse", "--path-format=absolute", "--git-path", "index"))
    with tempfile.TemporaryDirectory(prefix="fl_snapshot_") as tmp:
        tmp_index = Path(tmp) / "index"
        if index.exists():
            shutil.copyfile(index, tmp_index)
        env = {**os.environ, "GIT_INDEX_FILE": str(tmp_index)}
        _git(checkout, "add", "-A", env=env)
        tree = _git(checkout, "write-tree", env=env)
    if tree == _git(checkout, "rev-parse", "HEAD^{tree}"):
        return Snapshot(sha=head, base=head, dirty=False)
    # HEAD's date as the snapshot's date: the same tree on the same HEAD gives the same SHA.
    head_date = _git(checkout, "log", "-1", "--format=%cI", "HEAD")
    sha = _git(checkout, "commit-tree", tree, "-p", head, "-m", message,
               env={**os.environ, **_SNAPSHOT_IDENTITY,
                    "GIT_AUTHOR_DATE": head_date, "GIT_COMMITTER_DATE": head_date})
    return Snapshot(sha=sha, base=head, dirty=True)


def git_ssh_command(target: SshTarget) -> str:
    """GIT_SSH_COMMAND using the same OpenSSH client and options as ssh_client."""
    ssh = shutil.which("ssh")
    if ssh is None:
        raise FileNotFoundError("ssh not found on PATH (Windows: enable the OpenSSH Client feature)")
    parts = [ssh.replace("\\", "/"), *SSH_OPTIONS, "-o", "BatchMode=yes", "-i", target.key_path,
             "-p", str(target.port)]
    return " ".join(f'"{p}"' if (" " in p or "\\" in p or ":" in p) else p for p in parts)


def rclone_sftp_args(target: SshTarget) -> list[str]:
    """rclone flags that define the on-the-fly ``:sftp:`` remote for *target*."""
    return [
        "--sftp-host", target.ip,
        "--sftp-port", str(target.port),
        "--sftp-user", target.user,
        "--sftp-key-file", target.key_path,
        # Hosts are reached by private IP over the VPN; host keys are not checked (as for ssh).
        "--sftp-known-hosts-file", "none",
        "--sftp-shell-type", "unix",
        "--sftp-md5sum-command", "md5sum",
        "--sftp-sha1sum-command", "sha1sum",
    ]


def fetch_filters(checkpoints: str = DEFAULT_CHECKPOINTS) -> list[str]:
    """rclone filter rules (first match wins) for a CHECKPOINT_SELECTIONS key."""
    if checkpoints not in CHECKPOINT_SELECTIONS:
        raise ValueError(f"checkpoints must be one of {', '.join(CHECKPOINT_SELECTIONS)}, got '{checkpoints}'")
    filters = []
    for pattern in _FETCH_EXCLUDE:
        filters += ["--filter", f"- {pattern}"]
    for pattern in CHECKPOINT_SELECTIONS[checkpoints]:
        filters += ["--filter", f"+ {pattern}"]
    filters += ["--filter", "- *.pt"]
    return filters


def validate_data_name(name: str) -> str:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"Data name must be a relative path under data/ without '..', got '{name}'")
    return path.as_posix()


class HostTransfer:
    """push_code, push_data and fetch_results for one host."""

    def __init__(self, target: SshTarget, layout: RemoteLayout):
        self.target = target
        self.layout = layout

    # -- code ---------------------------------------------------------------

    def push_code(self, run: str, checkout: Path) -> Snapshot:
        """Push a snapshot of *checkout* and unpack it into runs/<run>/code (replacing it)."""
        snap = snapshot_commit(checkout, "flash_lips run snapshot")
        repo = self.layout.repo_git
        self.target.run(f"[ -d {repo} ] || git init --bare -q {repo}")
        url = f"{self.target.user}@{self.target.ip}:{repo}"
        env = {**os.environ, "GIT_SSH_COMMAND": git_ssh_command(self.target)}
        logger.info("Pushing %s (%s) to %s:%s", snap.sha[:12],
                    "working tree" if snap.dirty else "HEAD", self.target.name, self.layout.run_ref(run))
        result = subprocess.run(
            ["git", "-C", str(checkout), "push", "-q", "--force", url, f"{snap.sha}:{self.layout.run_ref(run)}"],
            capture_output=True, text=True, env=env,
        )
        if result.returncode != 0:
            raise RuntimeError(f"git push to {self.target.name} failed: {result.stderr.strip()}")
        code = f"{self.layout.run_dir(run)}/code"
        self.target.run(
            f"set -e; rm -rf {code}; mkdir -p {code}; "
            f"git --git-dir={repo} archive {snap.sha} | tar -x -C {code}"
        )
        return snap

    # -- data and results ------------------------------------------------------

    def _rclone(self, args: list[str]) -> None:
        cmd = [rclone_executable(), *args, *rclone_sftp_args(self.target)]
        logger.info("rclone %s", " ".join(shlex.quote(a) for a in args))
        result = subprocess.run(cmd)
        if result.returncode != 0:
            raise RuntimeError(f"rclone exited {result.returncode}; rerun the same command to resume")

    def push_data(self, local_dir: Path, name: str, checksum: bool = False,
                  transfers: int = DATA_TRANSFERS) -> str:
        """Copy a folder into data/<name>, or a single file to data/<name>; return the remote path.

        Files already there with the same size and mod time are skipped (with *checksum*,
        the same size and MD5). Never deletes remote files.
        """
        if not local_dir.exists():
            raise FileNotFoundError(f"Not found: {local_dir}")
        dest = f"{self.layout.data}/{validate_data_name(name)}"
        verb = "copy" if local_dir.is_dir() else "copyto"
        args = [verb, str(local_dir), f":sftp:{dest}",
                "--transfers", str(transfers), "--checkers", str(2 * transfers),
                "--stats", "30s", "--stats-one-line", "--stats-log-level", "NOTICE"]
        if checksum:
            args.append("--checksum")
        self._rclone(args)
        return dest

    def fetch_results(self, run: str, local_dir: Path, checkpoints: str = DEFAULT_CHECKPOINTS) -> None:
        """Copy the run's logs, metrics and selected checkpoints to *local_dir*; mark the run fetched."""
        run_dir = self.layout.run_dir(run)
        started = self.target.run(f"test -d {shlex.quote(run_dir)} && date +%s").stdout.strip()
        local_dir.mkdir(parents=True, exist_ok=True)
        self._rclone(["copy", f":sftp:{run_dir}", str(local_dir), *fetch_filters(checkpoints),
                      "--transfers", str(_FETCH_TRANSFERS), "-v", "--stats", "30s", "--stats-one-line"])
        # Results written after the fetch started make the run unfetched again.
        self.target.run(f"echo {started} > {shlex.quote(run_dir)}/fetched_at")
