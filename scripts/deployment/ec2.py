"""
Training on the EC2 hosts (EC2_TRAINERS in .env): start, set up, run, monitor, fetch, stop.

Run from the repo root, or from any git worktree of it (the main checkout's .env is read):

    python -m scripts.deployment.ec2 status                      # both hosts: state, GPUs, runs
    python -m scripts.deployment.ec2 start trainer-1             # start, wait for SSH, check the watchdog
    python -m scripts.deployment.ec2 setup trainer-1             # driver, watchdog, uv, Python, venv (idempotent)
    python -m scripts.deployment.ec2 push-data trainer-1 D:\\data\\characters\\alice --name characters/alice
    python -m scripts.deployment.ec2 train trainer-1 --run ex06-a -- --config t4 run.character=alice
    python -m scripts.deployment.ec2 monitor                     # all runs on all running hosts
    python -m scripts.deployment.ec2 logs trainer-1 ex06-a --follow
    python -m scripts.deployment.ec2 fetch trainer-1 ex06-a      # -> output/ec2/trainer-1/ex06-a/ (best checkpoints)
    python -m scripts.deployment.ec2 stop trainer-1              # refuses while runs are active or unfetched
    python -m scripts.deployment.ec2 set-type trainer-2 g6e.xlarge   # a stopped host's instance type

Start, stop, status and set-type use AWS (credentials from aws-azure-login); everything else
is SSH only. A host stops itself after EC2_IDLE_STOP_MINUTES with no run and no SSH session.
See scripts/deployment/README.md.
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .ec2_config import (
    LOCAL_EC2_OUTPUT,
    LOCAL_ROOT,
    STAGE1_MODULE,
    EC2Settings,
    load_ec2_settings,
    validate_run_name,
)
from .ec2_host import (
    HostUnreachableError,
    SshTarget,
    check_torch,
    disk_report,
    ensure_driver,
    ensure_python_env,
    host_report,
    install_watchdog,
    kill_run,
    launch_run,
    prepare_preprocessing_env,
    requirements_hash,
    venv_requirements_hash,
    wait_for_ssh,
)
from .ec2_manager import AwsCredentialsError, Ec2Hosts, HostState, TypeChange, load_host_ips
from .ec2_transfer import CHECKPOINT_SELECTIONS, DATA_TRANSFERS, DEFAULT_CHECKPOINTS, HostTransfer

logger = logging.getLogger(__name__)

_ACTIVE_STATES = ("running",)
PLACEHOLDERS = (
    "{data}: the host's data dir; {python}: the venv's python; {root}: EC2_REMOTE_ROOT; "
    "for train and job also {run}: the run dir, {code}: its code snapshot, {out}: its output dir"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _target(settings: EC2Settings, host: str, ip: str | None = None) -> SshTarget:
    settings.instance_id(host)
    if ip is None:
        ip = load_host_ips().get(host)
    if ip is None:
        ip = Ec2Hosts(settings).describe_one(host).private_ip
    if ip is None:
        raise RuntimeError(f"{host} has no private IP (is the instance terminated?)")
    return SshTarget(name=host, ip=ip, user=settings.ssh_user, key_path=settings.ssh_key_path)


def _gb(n: int | None) -> str:
    return "?" if n is None else f"{n / 1024 ** 3:.1f} GB"


def _duration(minutes: int | None) -> str:
    if minutes is None:
        return ""
    return f"{minutes // 60}h{minutes % 60:02d}m"


def _watchdog_text(report: dict) -> str:
    wd = report.get("watchdog") or {}
    if wd.get("timer") != "active":
        return "watchdog NOT ACTIVE (run setup)"
    fields = dict(f.split("=", 1) for f in (wd.get("status") or "").split() if "=" in f)
    idle = int(fields.get("idle_seconds", "0")) // 60
    limit = fields.get("idle_minutes", "?")
    active = (wd.get("status") or "").split("active=", 1)[-1].split(" idle_seconds")[0].strip()
    if active and active != "none":
        return f"watchdog: active ({active})"
    return f"watchdog: idle {idle}/{limit} min"


def format_run(run: dict, lines: int) -> list[str]:
    progress = " ".join(p for p in (
        f"epoch {run['epoch']}" if run.get("epoch") else "",
        f"step {run['step']}" if run.get("step") else "",
    ) if p)
    flags = "  NOT FETCHED" if run.get("unfetched") else ""
    exit_text = f" exit {run['exit_code']}" if run.get("exit_code") not in (None, 0) else ""
    gpu = run.get("gpu")
    if gpu == "none":
        gpu_text = "no GPU"
    elif gpu and "," in gpu:
        gpu_text = f"gpus {gpu}"
    else:
        gpu_text = f"gpu{gpu or '-'}"
    out = [
        f"    {run['name']:<24} {run['state']:<11}{exit_text} {gpu_text}  "
        f"{progress}  started {run.get('started_at') or '-'}"
        f"{'  finished ' + run['finished_at'] if run.get('finished_at') else ''}{flags}"
    ]
    if lines > 0:
        out += [f"      | {line[-200:]}" for line in run.get("last_lines", [])[-lines:]]
    return out


def format_host(state: HostState | None, host: str, report: dict | None, lines: int,
                note: str = "") -> list[str]:
    if state is not None:
        head = (f"{host}  {state.instance_id}  {state.instance_type}  {state.state}"
                f"{'  up ' + _duration(state.uptime_minutes) if state.uptime_minutes is not None else ''}"
                f"  {state.private_ip or ''}")
    else:
        head = f"{host}  state unknown"
    out = [head]
    if note:
        out.append(f"  {note}")
    if report is None:
        return out
    out.append(f"  {_watchdog_text(report)}; SSH sessions: {max(0, report.get('ssh_sessions', 1) - 1)} besides this one")
    runs_by_gpu = {
        index: r["name"]
        for r in report.get("runs", []) if r["state"] in _ACTIVE_STATES
        for index in (r.get("gpu") or "").split(",")
    }
    if report.get("gpus") is None:
        out.append(f"  GPUs: nvidia-smi failed: {report.get('gpu_error')} (run setup)")
    else:
        for g in report["gpus"]:
            holder = runs_by_gpu.get(str(g["index"]))
            use = f"run {holder}" if holder else ("other process" if g["process_pids"] else "free")
            out.append(
                f"  gpu{g['index']} {g['name']}: {g['util_percent']}% util, "
                f"{g['memory_used_mib']}/{g['memory_total_mib']} MiB  [{use}]"
            )
    disk = report.get("disk", {})
    dirs = ", ".join(f"{k} {_gb(v)}" for k, v in disk.get("dirs", {}).items())
    out.append(f"  disk: {_gb(disk.get('used_bytes'))} used of {_gb(disk.get('total_bytes'))}, "
               f"{_gb(disk.get('free_bytes'))} free; ours: {dirs or 'nothing yet'}")
    runs = report.get("runs", [])
    out.append(f"  runs: {len(runs)}" + ("" if runs else " (none)"))
    for run in runs:
        out += format_run(run, lines)
    return out


def _describe(settings: EC2Settings, hosts: list[str]) -> tuple[dict[str, HostState], str]:
    try:
        return {s.name: s for s in Ec2Hosts(settings).describe(hosts)}, ""
    except AwsCredentialsError as exc:
        return {}, str(exc)


def _show_hosts(settings: EC2Settings, hosts: list[str], lines: int) -> None:
    states, aws_error = _describe(settings, hosts)
    if aws_error:
        print(f"AWS: {aws_error}\nShowing what SSH can reach.\n")
    ips = load_host_ips()
    for host in hosts:
        state = states.get(host)
        report, note = None, ""
        reachable = state.state == "running" if state else host in ips
        if reachable:
            try:
                report = host_report(_target(settings, host, state.private_ip if state else None),
                                     settings.layout, lines=lines, timeout=90)
            except HostUnreachableError as exc:
                note = str(exc)
        print("\n".join(format_host(state, host, report, lines, note)))
        print()


def unfinished_business(report: dict) -> tuple[list[str], list[str]]:
    """(active runs, unfetched runs) from a host report."""
    runs = report.get("runs", [])
    active = [r["name"] for r in runs if r["state"] in _ACTIVE_STATES]
    unfetched = [r["name"] for r in runs if r.get("unfetched")]
    return active, unfetched


def _expand(arg: str, settings: EC2Settings, run: str | None) -> str:
    """Replace the host-path placeholders in one argument."""
    layout = settings.layout
    values = {"{data}": layout.data, "{python}": layout.python, "{root}": layout.root}
    if run is not None:
        values.update({"{out}": f"{layout.run_dir(run)}/output", "{code}": f"{layout.run_dir(run)}/code",
                       "{run}": layout.run_dir(run)})
    for key, value in values.items():
        arg = arg.replace(key, value)
    return arg


def build_train_command(settings: EC2Settings, run: str, module: str, extra: list[str],
                        gpus: int = 1) -> list[str]:
    """The command a training run executes on the host.

    For the Stage 1 trainer the run's data root and output dir are set first, so overrides
    in *extra* win. Placeholders in *extra* (see PLACEHOLDERS) become host paths, e.g.
    ``--output-dir {out}`` for trainers with other arguments.

    With gpus > 1 the Stage 1 trainer runs under torchrun, one process per GPU
    (DistributedDataParallel); other modules have no multi-GPU support.
    """
    layout = settings.layout
    out_dir = f"{layout.run_dir(run)}/output"
    if gpus < 1:
        raise ValueError(f"--gpus must be at least 1, got {gpus}")
    if gpus == 1:
        cmd = [layout.python, "-m", module]
    elif module == STAGE1_MODULE:
        cmd = [layout.python, "-m", "torch.distributed.run", "--standalone",
               f"--nproc_per_node={gpus}", "-m", module]
    else:
        raise ValueError(f"--gpus {gpus}: only {STAGE1_MODULE} trains on several GPUs")
    if module == STAGE1_MODULE:
        cmd += [f"run.data_root={layout.data}/characters", f"run.output_dir={out_dir}"]
    cmd += [_expand(a, settings, run) for a in extra]
    return cmd


def build_job_command(settings: EC2Settings, run: str, command: list[str]) -> list[str]:
    """A job's command with its placeholders replaced; it runs as given (no shell)."""
    return [_expand(a, settings, run) for a in command]


def _git_branch() -> str:
    result = subprocess.run(["git", "-C", str(LOCAL_ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "?"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_status(args: argparse.Namespace) -> None:
    settings = load_ec2_settings()
    _show_hosts(settings, args.hosts or sorted(settings.trainers), lines=0)


def cmd_monitor(args: argparse.Namespace) -> None:
    settings = load_ec2_settings()
    hosts = args.hosts or sorted(settings.trainers)
    while True:
        print(f"=== {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC ===")
        _show_hosts(settings, hosts, lines=args.lines)
        if not args.watch:
            return
        time.sleep(args.watch)


def cmd_start(args: argparse.Namespace) -> None:
    settings = load_ec2_settings()
    ec2 = Ec2Hosts(settings)
    state = ec2.describe_one(args.host)
    if state.state == "running":
        print(f"{args.host} is already running ({state.private_ip}).")
    else:
        if state.state == "stopping":
            print(f"{args.host} is stopping; waiting for it to stop before starting ...")
            ec2.wait_until_stopped(args.host)
        print(f"Starting {args.host} ({state.instance_id}) ...")
        state = ec2.start(args.host)
        print(f"{args.host} is running at {state.private_ip}; waiting for SSH ...")
    target = _target(settings, args.host, state.private_ip)
    wait_for_ssh(target)
    install_watchdog(target, settings.idle_stop_minutes)
    print(
        f"{args.host} is up. It stops itself after {settings.idle_stop_minutes} minutes with no run "
        "and no SSH session.\n"
        f"Next: python -m scripts.deployment.ec2 setup {args.host}   (once per host, or after requirements change)"
    )


def cmd_stop(args: argparse.Namespace) -> None:
    settings = load_ec2_settings()
    ec2 = Ec2Hosts(settings)
    state = ec2.describe_one(args.host)
    if state.state != "running":
        print(f"{args.host} is {state.state}; nothing to stop.")
        return
    target = _target(settings, args.host, state.private_ip)
    try:
        report = host_report(target, settings.layout, lines=0, timeout=90)
        active, unfetched = unfinished_business(report)
    except HostUnreachableError as exc:
        if not args.force:
            raise RuntimeError(f"{exc}\nCannot check for active runs; use --force to stop anyway.") from exc
        active, unfetched = [], []
    if (active or unfetched) and not args.force:
        msg = [f"Refusing to stop {args.host}:"]
        if active:
            msg.append(f"  active runs: {', '.join(active)} (another agent's work, or kill them first)")
        if unfetched:
            msg.append(f"  results not fetched: {', '.join(unfetched)} "
                       f"(python -m scripts.deployment.ec2 fetch {args.host} <run>, or delete-run)")
        msg.append("Use --force to stop anyway.")
        raise RuntimeError("\n".join(msg))
    print(f"Stopping {args.host} ({state.instance_id}) ...")
    final = ec2.stop(args.host, wait=not args.no_wait)
    print(f"{args.host}: {final.state}")


def format_type_change(change: TypeChange) -> list[str]:
    """What set-type changes, and what the host will use of the G and VT vCPU quota when it runs."""
    old, new = change.old, change.new
    after = change.others_vcpus + new.vcpus
    before = change.others_vcpus + old.vcpus
    quota_text = (f"quota not readable: {change.quota_error}" if change.quota is None
                  else f"quota {change.quota:.0f}")
    out = [
        f"{change.host} ({change.zone}): {old.describe()} -> {new.describe()}",
        f"G and VT on-demand vCPUs ({quota_text}): {new.vcpus - old.vcpus:+d} when {change.host} runs; "
        f"with the other G and VT instances running now, {after} in use (as {old.name}: {before}).",
        f"  other G and VT instances: {change.others_vcpus} vCPU" + ("" if change.others else " (none)"),
    ]
    for u in change.others:
        name = f" {u.name}" if u.name else ""
        out.append(f"    {u.instance_id} {u.instance_type} {u.state}{name}: {u.vcpus} vCPU")
    if change.quota is not None and after > change.quota:
        out.append(f"WARNING: {after} vCPU exceed the quota of {change.quota:.0f}: {change.host} will not start "
                   "while the others run (VcpuLimitExceeded).")
    return out


def cmd_set_type(args: argparse.Namespace) -> None:
    settings = load_ec2_settings()
    ec2 = Ec2Hosts(settings)
    state = ec2.describe_one(args.host)
    if state.instance_type == args.instance_type:
        print(f"{args.host} is already {args.instance_type} ({state.state}); nothing to change.")
        return
    change = ec2.plan_type_change(args.host, args.instance_type)
    print("\n".join(format_type_change(change)))
    final = ec2.set_type(args.host, args.instance_type)
    print(f"{args.host} is now {final.instance_type} ({final.state}). Its disk, private IP, data and venv stay.\n"
          f"Next: python -m scripts.deployment.ec2 start {args.host}, then setup {args.host} "
          "(it checks the driver and that the venv's torch has kernels for the new GPU).")


def cmd_setup(args: argparse.Namespace) -> None:
    settings = load_ec2_settings()
    target = _target(settings, args.host)
    wait_for_ssh(target, timeout=60)
    layout = settings.layout
    install_watchdog(target, settings.idle_stop_minutes)
    before, after = ensure_driver(target)
    installed = ensure_python_env(target, layout, LOCAL_ROOT)
    torch_info = check_torch(target, layout, expected_gpus=after.gpu_count)
    print(prepare_preprocessing_env(target, layout).rstrip())
    print(f"\n{args.host} is set up.")
    print(f"  kernel {after.kernel}; NVIDIA driver {before.version} -> {after.version}; {after.gpu_count} GPUs")
    print(f"  torch {torch_info['torch']} (CUDA {torch_info['cuda']}) sees {torch_info['gpus']} GPUs: "
          f"{', '.join(sorted(set(torch_info['names'])))}, compute capability {torch_info['capability']}; "
          f"built for {' '.join(torch_info['arch_list'])}")
    print(f"  TF32 (this venv's defaults): cuDNN convolutions {'on' if torch_info['cudnn_tf32'] else 'off'}, "
          f"matmul {'on' if torch_info['matmul_tf32'] else 'off'} (used on compute capability 8.0 and newer)")
    print(f"  venv packages {'installed' if installed else 'unchanged'}: {layout.venv}")
    print(f"  idle watchdog: {settings.idle_stop_minutes} min")
    print(disk_report(target, layout))


def _check_venv(target: SshTarget, settings: EC2Settings, host: str) -> None:
    venv_hash = venv_requirements_hash(target, settings.layout)
    if venv_hash is None:
        raise RuntimeError(f"{host} has no venv yet: python -m scripts.deployment.ec2 setup {host}")
    if venv_hash != requirements_hash(LOCAL_ROOT):
        raise RuntimeError(
            f"This checkout's requirements differ from the venv on {host}. "
            f"Run `python -m scripts.deployment.ec2 setup {host}` from this checkout first "
            "(it reinstalls the shared venv; runs already going keep their loaded packages)."
        )


def _start_run(settings: EC2Settings, target: SshTarget, host: str, run: str, gpu: str, resume: bool,
               make_command) -> None:
    """Claim runs/<run>, push this checkout's code, write run.json and launch.

    *make_command* builds the command list once the code snapshot is on the host.
    """
    layout = settings.layout
    run_dir = layout.run_dir(run)
    if resume:
        report = host_report(target, layout, lines=0, runs=[run])
        if not report["runs"]:
            raise RuntimeError(f"No run '{run}' on {host} to resume")
        if report["runs"][0]["state"] in _ACTIVE_STATES:
            raise RuntimeError(f"Run '{run}' is still running on {host}")
    else:
        claim = target.run(f"mkdir -p {layout.runs} && mkdir {run_dir}", check=False)
        if claim.returncode != 0:
            raise RuntimeError(
                f"Run '{run}' already exists on {host}. Pick another name, "
                "or pass --resume to start it again (a trainer resumes from its latest checkpoint)."
            )
    try:
        snap = HostTransfer(target, layout).push_code(run, LOCAL_ROOT)
        command = make_command()
        meta = {
            "run": run,
            "host": host,
            "commit": snap.sha,
            "base_commit": snap.base,
            "working_tree_changes": snap.dirty,
            "branch": _git_branch(),
            "checkout": str(LOCAL_ROOT),
            "command": command,
            "gpu_requested": gpu,
            "launched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        target.run(f"cat > {run_dir}/run.json", input=json.dumps(meta, indent=2))
        out = launch_run(target, layout, run, gpu, command)
    except Exception:
        if not resume:
            target.run(f"rm -rf {run_dir}; git --git-dir={layout.repo_git} update-ref -d {layout.run_ref(run)}",
                       check=False)
        raise
    print(out)
    print(f"Run '{run}' on {host}: commit {snap.sha[:12]}"
          f"{' (snapshot of uncommitted changes on ' + snap.base[:12] + ')' if snap.dirty else ''}")
    print(f"  logs:    python -m scripts.deployment.ec2 logs {host} {run} --follow")
    print("  monitor: python -m scripts.deployment.ec2 monitor")
    print(f"  fetch:   python -m scripts.deployment.ec2 fetch {host} {run}")


def gpu_spec(gpu: str, gpus: int) -> str:
    """The launcher's GPU argument for --gpu and --gpus.

    One GPU: an index or "auto". Several: "auto:N", or N comma-separated indices.
    """
    if gpus < 1:
        raise ValueError(f"--gpus must be at least 1, got {gpus}")
    if gpu == "auto":
        return "auto" if gpus == 1 else f"auto:{gpus}"
    indices = gpu.split(",")
    if len(indices) != gpus or not all(i.isdigit() for i in indices) or len(set(indices)) != gpus:
        raise ValueError(f"--gpu {gpu!r} must be 'auto' or {gpus} distinct GPU index(es), comma-separated")
    return gpu


def cmd_train(args: argparse.Namespace) -> None:
    settings = load_ec2_settings()
    run = validate_run_name(args.run)
    gpu = gpu_spec(args.gpu, args.gpus)
    command = build_train_command(settings, run, args.module, args.train_args, gpus=args.gpus)
    target = _target(settings, args.host)
    _check_venv(target, settings, args.host)
    _start_run(settings, target, args.host, run, gpu, args.resume, lambda: command)


def cmd_job(args: argparse.Namespace) -> None:
    settings = load_ec2_settings()
    run = validate_run_name(args.name)
    if not args.train_args:
        raise ValueError("Give the job's command after --, e.g. -- bash {code}/scripts/my_job.sh")
    target = _target(settings, args.host)
    _start_run(settings, target, args.host, run, args.gpu, args.resume,
               lambda: build_job_command(settings, run, args.train_args))


def cmd_exec(args: argparse.Namespace) -> None:
    settings = load_ec2_settings()
    if not args.train_args:
        raise ValueError("Give the command after --")
    target = _target(settings, args.host)
    command = " ".join(_expand(a, settings, run=None) for a in args.train_args)
    result = target.run(f"cd {settings.layout.root} && {command}", capture=False, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"{args.host}: command exited {result.returncode}")


def cmd_logs(args: argparse.Namespace) -> None:
    settings = load_ec2_settings()
    target = _target(settings, args.host)
    log = f"{settings.layout.run_dir(validate_run_name(args.run))}/train.log"
    follow = " -F" if args.follow else ""
    try:
        target.run(f"tail -n {args.lines}{follow} {log}", capture=False, check=False)
    except KeyboardInterrupt:
        print()


def cmd_kill(args: argparse.Namespace) -> None:
    settings = load_ec2_settings()
    target = _target(settings, args.host)
    print(f"{args.run}: {kill_run(target, settings.layout, validate_run_name(args.run))}")


def cmd_fetch(args: argparse.Namespace) -> None:
    settings = load_ec2_settings()
    run = validate_run_name(args.run)
    target = _target(settings, args.host)
    local = LOCAL_EC2_OUTPUT / args.host / run
    HostTransfer(target, settings.layout).fetch_results(run, local, checkpoints=args.checkpoints)
    print(f"Fetched {args.host}:{run} -> {local}")


def cmd_push_data(args: argparse.Namespace) -> None:
    settings = load_ec2_settings()
    target = _target(settings, args.host)
    local = Path(args.local_dir).resolve()
    name = args.name or local.name
    dest = HostTransfer(target, settings.layout).push_data(local, name, checksum=args.checksum,
                                                           transfers=args.transfers)
    print(f"Data on {args.host}: {dest}")


def cmd_delete_run(args: argparse.Namespace) -> None:
    settings = load_ec2_settings()
    run = validate_run_name(args.run)
    layout = settings.layout
    target = _target(settings, args.host)
    report = host_report(target, layout, lines=0, runs=[run])
    if not report["runs"]:
        raise RuntimeError(f"No run '{run}' on {args.host}")
    info = report["runs"][0]
    if info["state"] in _ACTIVE_STATES:
        raise RuntimeError(f"Run '{run}' is running; kill it first")
    if info["unfetched"] and not args.force:
        raise RuntimeError(f"Run '{run}' has results that were never fetched; fetch them or use --force")
    target.run(f"rm -rf {layout.run_dir(run)}; git --git-dir={layout.repo_git} update-ref -d {layout.run_ref(run)} 2>/dev/null || true")
    print(f"Deleted run '{run}' from {args.host}")


def cmd_shell(args: argparse.Namespace) -> None:
    settings = load_ec2_settings()
    _target(settings, args.host).interactive()


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.deployment.ec2",
        description="flash_lips training on the EC2 hosts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("status", help="State, uptime, watchdog, GPUs and runs of each host")
    p.add_argument("hosts", nargs="*", help="Host names (default: all in EC2_TRAINERS)")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("monitor", help="status plus each run's progress and last log lines")
    p.add_argument("hosts", nargs="*", help="Host names (default: all)")
    p.add_argument("--lines", type=int, default=5, help="Log lines per run (default: %(default)s)")
    p.add_argument("--watch", type=int, default=0, metavar="SECONDS", help="Repeat every SECONDS (Ctrl-C to stop)")
    p.set_defaults(fn=cmd_monitor)

    p = sub.add_parser("start", help="Start a host, wait for SSH, install/update its idle watchdog")
    p.add_argument("host")
    p.set_defaults(fn=cmd_start)

    p = sub.add_parser("stop", help="Stop a host (refuses while runs are active or unfetched)")
    p.add_argument("host")
    p.add_argument("--force", action="store_true", help="Stop even with active or unfetched runs")
    p.add_argument("--no-wait", action="store_true", help="Do not wait for the stopped state")
    p.set_defaults(fn=cmd_stop)

    p = sub.add_parser(
        "set-type", help="Change a stopped host's instance type (checks the zone's offerings, shows the vCPU quota)",
        description="The host must be stopped. Its disk, private IP and data stay; run start and setup afterwards.",
    )
    p.add_argument("host")
    p.add_argument("instance_type", help="e.g. g6e.xlarge")
    p.set_defaults(fn=cmd_set_type)

    p = sub.add_parser("setup", help="Idempotent host setup: watchdog, NVIDIA driver, uv, Python, venv")
    p.add_argument("host")
    p.set_defaults(fn=cmd_setup)

    p = sub.add_parser(
        "train", help="Start a run on one or more GPUs from this checkout's code (worktree)",
        description="Arguments after -- go to the training module, e.g. -- --config t4 run.character=alice. "
                    f"Placeholders: {PLACEHOLDERS}.",
    )
    p.add_argument("host")
    p.add_argument("--run", required=True, help="Run name, unique on the host")
    p.add_argument("--gpu", default="auto",
                   help="GPU index (or, with --gpus N, N comma-separated indices), "
                        "or 'auto' for the first free one(s) (default)")
    p.add_argument("--gpus", type=int, default=1,
                   help="Number of GPUs: the Stage 1 trainer runs under torchrun, one process per GPU "
                        "(DistributedDataParallel); the run holds every GPU's lock (default: %(default)s)")
    p.add_argument("--module", default=STAGE1_MODULE, help="Training module (default: %(default)s)")
    p.add_argument("--resume", action="store_true",
                   help="Restart an existing, stopped run with fresh code; the trainer resumes from its checkpoints")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser(
        "job", help="Run a long command that is not training (download, re-encode, preprocessing) in the background",
        description="Arguments after -- are the command, run without a shell (use -- bash -c '...' for one). "
                    f"Placeholders: {PLACEHOLDERS}. The job is a run: it gets this checkout's code snapshot, "
                    "its log in train.log, shows in monitor, keeps the host from idling, and blocks stop.",
    )
    p.add_argument("host")
    p.add_argument("--name", required=True, help="Job name, unique among the host's runs")
    p.add_argument("--gpu", default="none", help="'none' (default), a GPU index, or 'auto'")
    p.add_argument("--resume", action="store_true", help="Start an existing, stopped job again")
    p.set_defaults(fn=cmd_job)

    p = sub.add_parser(
        "exec", help="Run a short command on a host in the foreground (cwd: EC2_REMOTE_ROOT)",
        description=f"Arguments after -- are joined into a shell command. Placeholders: {PLACEHOLDERS}. "
                    "Use job for anything long: an exec dies with its SSH connection.",
    )
    p.add_argument("host")
    p.set_defaults(fn=cmd_exec)

    p = sub.add_parser("logs", help="Show (or follow) a run's train.log")
    p.add_argument("host")
    p.add_argument("run")
    p.add_argument("--lines", type=int, default=50)
    p.add_argument("--follow", "-f", action="store_true")
    p.set_defaults(fn=cmd_logs)

    p = sub.add_parser("kill", help="Stop a run (its whole process group)")
    p.add_argument("host")
    p.add_argument("run")
    p.set_defaults(fn=cmd_kill)

    p = sub.add_parser("fetch", help="Download a run's logs, metrics and checkpoints to output/ec2/<host>/<run>/")
    p.add_argument("host")
    p.add_argument("run")
    p.add_argument("--checkpoints", choices=sorted(CHECKPOINT_SELECTIONS), default=DEFAULT_CHECKPOINTS,
                   help="Which *.pt files: none, ema-best (~0.7 GB per Stage 1 run), ema-epochs (ema-best "
                        "and the kept *_ema_epochNNN.pt, ~0.7 GB each), best (default, ~4.4 GB: "
                        "with optimizer state), best-final, all (also *_latest_epochNNN.pt). The "
                        "best selections include the best-Sync-C checkpoints (*_best_sync.pt) when "
                        "the run had sync validation on, which doubles their size")
    p.set_defaults(fn=cmd_fetch)

    p = sub.add_parser("push-data", help="Upload a folder or file into the host's data/ (incremental, resumable)")
    p.add_argument("host")
    p.add_argument("local_dir", metavar="local_path")
    p.add_argument("--name", help="Path under data/ (default: the folder's or file's name), e.g. characters/alice")
    p.add_argument("--checksum", action="store_true", help="Compare MD5 instead of size and mod time")
    p.add_argument("--transfers", type=int, default=DATA_TRANSFERS,
                   help="Parallel file transfers (default: %(default)s); more helps with many small files")
    p.set_defaults(fn=cmd_push_data)

    p = sub.add_parser("delete-run", help="Delete a finished run from a host")
    p.add_argument("host")
    p.add_argument("run")
    p.add_argument("--force", action="store_true", help="Delete even if its results were never fetched")
    p.set_defaults(fn=cmd_delete_run)

    p = sub.add_parser("shell", help="Interactive SSH shell on a host")
    p.add_argument("host")
    p.set_defaults(fn=cmd_shell)

    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
    # Remote logs contain tqdm's block characters; a Windows console code page lacks them.
    sys.stdout.reconfigure(errors="replace")
    argv = list(sys.argv[1:] if argv is None else argv)
    train_args: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, train_args = argv[:split], argv[split + 1:]
    parser = build_parser()
    args = parser.parse_args(argv)
    if train_args and args.command not in ("train", "job", "exec"):
        parser.error("arguments after -- are only for train, job and exec")
    args.train_args = train_args
    try:
        args.fn(args)
    except (FileNotFoundError, ValueError, RuntimeError, TimeoutError) as exc:
        logger.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
