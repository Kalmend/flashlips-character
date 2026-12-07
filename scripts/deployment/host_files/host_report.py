"""
Reports the state of an EC2 training host as JSON on stdout.

Runs on the host with the system python3 (standard library only); the CLI sends it over
SSH on stdin:  python3 - ROOT LINES [RUN ...]

    ROOT   EC2_REMOTE_ROOT
    LINES  last log lines to include per run
    RUN    only these runs (default: all runs under ROOT/runs)

Run states:
    running      the run's process group leader lives (and carries FLASH_LIPS_RUN=<run>)
    finished     the command exited with code 0
    failed       the command exited with a non-zero code
    killed       stopped by `ec2 kill`
    interrupted  no process and no exit code: the host stopped or rebooted mid-run
    not-started  the launcher did not start it

A run is "unfetched" when it is not running and its train.log or outputs are newer than
its last fetch (runs/<run>/fetched_at, written after `ec2 fetch`).
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time

_EPOCH_RE = re.compile(r"Epoch (\d+)/(\d+)")
_STEP_RE = re.compile(r"(\d+)/(\d+) \[")
_LOG_TAIL_BYTES = 256 * 1024
_RESULT_DIRS = ("output",)
_RESULT_FILES = ("train.log", "exit_code", "finished_at")
_SPACE_DIRS = ("data", "runs", "venv", "cache", "tools", "repo.git")
_WATCHDOG_STATUS = "/var/lib/flash-lips-watchdog/status"
_WATCHDOG_TIMER = "flash-lips-idle-watchdog.timer"


def _sh(cmd, timeout=30):
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, str(exc)
    if result.returncode != 0:
        return None, (result.stderr or result.stdout).strip()
    return result.stdout, None


def _read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def _gpus():
    out, err = _sh(["nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits"])
    if out is None:
        return None, err
    apps, _ = _sh(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"])
    procs = {}
    for line in (apps or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            procs.setdefault(parts[0], []).append(int(parts[1]))
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 6:
            continue
        index, uuid, name, util, used, total = parts
        gpus.append({
            "index": int(index),
            "name": name,
            "util_percent": int(util) if util.isdigit() else None,
            "memory_used_mib": int(used) if used.isdigit() else None,
            "memory_total_mib": int(total) if total.isdigit() else None,
            "process_pids": procs.get(uuid, []),
        })
    return gpus, None


def _alive(pid, run):
    """True when *pid* lives and belongs to *run* (pids are reused after a reboot)."""
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            return f"FLASH_LIPS_RUN={run}".encode() in f.read().split(b"\0")
    except OSError:
        return False


def _progress(log_path, lines):
    try:
        size = os.path.getsize(log_path)
        with open(log_path, "rb") as f:
            f.seek(max(0, size - _LOG_TAIL_BYTES))
            text = f.read().decode("utf-8", errors="replace")
    except OSError:
        return None, None, []
    epoch = None
    for m in _EPOCH_RE.finditer(text):
        epoch = f"{m.group(1)}/{m.group(2)}"
    # tqdm redraws with \r: the last segment of each line is what a terminal shows.
    shown = [seg.rstrip("\r").split("\r")[-1].rstrip() for seg in text.split("\n")]
    shown = [s for s in shown if s.strip()]
    step = None
    for segment in reversed(text.replace("\r", "\n").split("\n")):
        m = _STEP_RE.search(segment)
        if m:
            step = f"{m.group(1)}/{m.group(2)}"
            break
    return epoch, step, shown[-lines:] if lines > 0 else []


def _results_mtime(run_dir):
    latest = 0.0
    for name in _RESULT_FILES:
        try:
            latest = max(latest, os.path.getmtime(os.path.join(run_dir, name)))
        except OSError:
            pass
    for sub in _RESULT_DIRS:
        for dirpath, _dirs, files in os.walk(os.path.join(run_dir, sub)):
            for f in files:
                try:
                    latest = max(latest, os.lstat(os.path.join(dirpath, f)).st_mtime)
                except OSError:
                    pass
    return latest


def _dir_bytes(path, timeout=120):
    out, _ = _sh(["du", "-sb", path], timeout=timeout)
    if out is None:
        return None
    try:
        return int(out.split()[0])
    except (IndexError, ValueError):
        return None


def run_state(run_dir, run):
    """State of one run from the files in its directory."""
    pid = _read(os.path.join(run_dir, "pid"))
    exit_code = _read(os.path.join(run_dir, "exit_code"))
    if pid and pid.isdigit() and _alive(int(pid), run):
        return "running"
    if exit_code is not None:
        if os.path.exists(os.path.join(run_dir, "killed")):
            return "killed"
        return "finished" if exit_code == "0" else "failed"
    if not pid:
        return "not-started"
    return "interrupted"


def _run(root, run, lines):
    run_dir = os.path.join(root, "runs", run)
    meta = {}
    meta_text = _read(os.path.join(run_dir, "run.json"))
    if meta_text:
        try:
            meta = json.loads(meta_text)
        except ValueError:
            meta = {}
    state = run_state(run_dir, run)
    epoch, step, last_lines = _progress(os.path.join(run_dir, "train.log"), lines)
    fetched = _read(os.path.join(run_dir, "fetched_at"))
    fetched_at = float(fetched) if fetched and fetched.replace(".", "", 1).isdigit() else None
    results_mtime = _results_mtime(run_dir)
    unfetched = state != "running" and results_mtime > 0 and (
        fetched_at is None or fetched_at < results_mtime
    )
    exit_code = _read(os.path.join(run_dir, "exit_code"))
    return {
        "name": run,
        "state": state,
        "gpu": _read(os.path.join(run_dir, "gpu")),
        "started_at": _read(os.path.join(run_dir, "started_at")),
        "finished_at": _read(os.path.join(run_dir, "finished_at")),
        "exit_code": int(exit_code) if exit_code and exit_code.lstrip("-").isdigit() else None,
        "epoch": epoch,
        "step": step,
        "last_lines": last_lines,
        "commit": meta.get("commit"),
        "command": meta.get("command"),
        "fetched_at": fetched_at,
        "unfetched": unfetched,
    }


def _watchdog():
    status = _read(_WATCHDOG_STATUS)
    out, _ = _sh(["systemctl", "is-active", _WATCHDOG_TIMER])
    return {"timer": (out or "inactive").strip(), "status": status}


def report(root, lines, only_runs):
    runs_dir = os.path.join(root, "runs")
    names = sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) else []
    if only_runs:
        names = [n for n in names if n in only_runs]
    gpus, gpu_error = _gpus()
    usage = shutil.disk_usage(root if os.path.isdir(root) else "/")
    uptime = _read("/proc/uptime")
    ssh_out, _ = _sh(["pgrep", "-c", "-f", "^sshd(-session)?: [^ ]+@"])
    return {
        "time": time.time(),
        "uptime_seconds": float(uptime.split()[0]) if uptime else None,
        "kernel": os.uname().release,
        "gpus": gpus,
        "gpu_error": gpu_error,
        "runs": [_run(root, n, lines) for n in names if os.path.isdir(os.path.join(runs_dir, n))],
        "disk": {
            "total_bytes": usage.total,
            "used_bytes": usage.used,
            "free_bytes": usage.free,
            "dirs": {d: _dir_bytes(os.path.join(root, d)) for d in _SPACE_DIRS
                     if os.path.isdir(os.path.join(root, d))},
        },
        "watchdog": _watchdog(),
        # The SSH session running this report is one of them.
        "ssh_sessions": int(ssh_out.strip()) if ssh_out else 0,
    }


def main(argv):
    if len(argv) < 2:
        print("usage: host_report.py ROOT LINES [RUN ...]", file=sys.stderr)
        return 2
    root, lines, only_runs = argv[0], int(argv[1]), set(argv[2:])
    print(json.dumps(report(root, lines, only_runs)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
