# DP-01: Two EC2 trainers: deployment, monitoring and download for the experiments

| | |
|---|---|
| **Type** | Feature (deployment) |
| **Depends on** | |
| **Related** | EC2 deployment helpers from an earlier project on the same hosts (a path to borrow from); [EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) and every experiment that trains |
| **Baseline** | `main` @ `ef8f068` |
| **Estimate** | 3-4 days |
| **Status** | In progress (2026-12-07), agent: built and verified on both hosts; a stop by the watchdog itself is not tested (skipped: Trainer-2 left running for DP-02) |

## Motivation

The experiments ([experiments](../../../experiments/README.md)) need training runs, several at once, started by agents working in their own git worktrees. Oliver has two EC2 GPU hosts for this. The repo's remote training works only on RunPod: every subcommand of `remote_train.py` finds its host from a saved RunPod pod, and `upload_path` transfers with `runpodctl`, which exists only on RunPod pods.

**Example.** An agent testing EX-06 wants to train two Stage 1 variants. Today it has no command that starts Trainer-2, puts its worktree's code on it, runs one variant per GPU, shows progress, brings back the checkpoints and stops the host.

## The hosts (checked 2026-12-07)

| Name | Type | Disk | Notes |
|---|---|---|---|
| Trainer-1 | g4dn.12xlarge: 4× NVIDIA T4 (16 GB, Turing: fp16, no bf16), 48 vCPU, 192 GB | 750 GiB gp3 | Running since 09:29 UTC today (started by Oliver); driver works, GPUs idle; kernel `7.0.0-1009-aws` |
| Trainer-2 | same | 200 GiB gp3 | Stopped since 2026-06-22 |

- Both: Ubuntu 24.04 (`ami-020cba7c55df1f615`, a plain server image, not a Deep Learning AMI: the NVIDIA driver was installed by hand), `us-east-1b`, **private IPs only**, reached over the VPN; SSH as `ubuntu` with the key in `EC2_SSH_KEY_PATH`. Instance IDs are in `.env` (`EC2_TRAINERS`), not in the repository. Shutdown behaviour is `stop`, so `shutdown -h now` on the host stops the instance and keeps its disk.
- They were used for other projects before: anything outside `EC2_REMOTE_ROOT` is not ours.
- **Both trainers fit the quota only while Mini-Trainer-1 is stopped.** The account's on-demand G and VT quota in us-east-1 (`L-DB2E81BA`) is 96 vCPU. Each trainer uses 48. `Mini-Trainer-1/gradio` (g4dn.xlarge, 4 vCPU, not ours) uses 4 when running, and then the second trainer's start fails with `VcpuLimitExceeded`. Oliver stopped it on 2026-12-07.
- AWS credentials come from `aws-azure-login` (the `default` profile); a session lasts one hour. The AWS CLI is not installed; boto3 is in the venv.
- Settings are in `.env` (see `.env.example`): `AWS_PROFILE`, `AWS_REGION`, `EC2_TRAINERS`, `EC2_SSH_KEY_PATH`, `EC2_SSH_USER`, `EC2_REMOTE_ROOT`, `EC2_IDLE_STOP_MINUTES`.

## Transfer (decided by Oliver, 2026-12-07)

No rsync and nothing through WSL: Windows has no native rsync.
- **Code:** a git snapshot. `git stash create` (or HEAD when the tree is clean) gives a commit of the caller's working tree without touching it. It is pushed over SSH to a bare repo on the host and checked out per run. Each run records its commit.
- **Data and results:** **rclone over SFTP**, the native Windows binary with the same SSH key: incremental, resumable, checksummed where SFTP allows. S3 as a hub was considered and not chosen. A download needs the host running, so fetch results before leaving a host to stop.

## Rules

- **A host may stay up between jobs, but must not sit idle for days** (Oliver, 2026-12-07). The first rule, a host started for each job and stopped after it, needed him to log in to AWS every hour, because aws-azure-login sessions last an hour. Agents leave a host running when their task ends, unless told otherwise. An idle watchdog on each host stops it after `EC2_IDLE_STOP_MINUTES` (1440, one day) with no training process, no job and no SSH session. Nothing depends on the local machine being awake or on AWS credentials being valid.
- AWS credentials are needed only to start a host, stop it through AWS, or check its state. When they have expired, an agent asks Oliver to log in. Everything else goes over SSH, including `sudo shutdown -h now`.
- A host is not stopped by one agent while another agent's run is active on it.

## What changes

1. **Start, stop and status by instance**, through boto3: `ec2 status` (both hosts: state, uptime, runs, GPUs in use), `ec2 start <name>` (wait for SSH), `ec2 stop <name>` (refuses while runs are active, unless forced).
2. **Host operations shared with RunPod.** The SSH half of `scripts/deployment/` (upload, train, logs, kill, download, shell) works against a target: a RunPod slot as today, or an EC2 host by name. Transfer over SSH (`ssh_client.py`'s archive upload and scp download), never `runpodctl`, for EC2.
3. **Host setup, idempotent:** check the NVIDIA driver and repair it after a kernel update (as the earlier project's driver manager does), install the idle watchdog (a systemd timer), uv, Python 3.12 and a venv from `requirements.cuda.txt`, check that torch sees 4 GPUs. Run it on both hosts once, since they have not run for months.
4. **Runs, several per host.** A run has a name, one GPU (`CUDA_VISIBLE_DEVICES`), its own code snapshot (`runs/<run>/code`, uploaded from the caller's worktree, so two worktrees never overwrite each other's code), its own log and outputs. Data (`data/`) and the venv are shared per host. A GPU lock per run stops two runs taking the same GPU. A training config for the T4 (16 GB, fp16 rather than bf16).
5. **Monitoring:** per host, GPU use and memory, and per run its state (running, finished, failed), step or epoch, last log lines and disk use; one command for all runs on both hosts.
6. **Download:** a run's checkpoints, logs and metrics to `output/ec2/<host>/<run>/`, skipping what is already there.
7. **Works from a worktree.** `.env` is gitignored, so a worktree has none: the loader also reads the main checkout's `.env`.
8. **Data upload** for the dataset RS-04 picks: tens of GB, resumable, uploaded once per host into `data/` (the EBS disk keeps it across stops).

## Out of scope

- Launching or terminating instances. Inference serving.
- Changing the RunPod path beyond what the shared host operations need.

## Done when

- [ ] From Windows, on each host: start, set up, upload a worktree's code, train a short run on synthetic data on one GPU while a second run uses another, monitor both, download both, and the host stops (by command, and by the watchdog when left idle).
- [ ] The RunPod path still works (its tests pass).
- [ ] `scripts/deployment/README.md` covers both targets and the rules above; `.env.example` lists every key.
- [ ] Both hosts end idle, with the watchdog at one day.

## What was done (2026-12-07, agent)

**Tooling** (`scripts/deployment/`, documented in its README):

- `ec2.py`: a separate CLI for the EC2 target (`python -m scripts.deployment.ec2`): `status`, `monitor [--watch]`, `start`, `stop [--force]`, `setup`, `train`, `logs`, `kill`, `fetch`, `push-data`, `delete-run`, `shell`. It shares `ssh_client.py` (SSH execution) and the `.env` loader with the RunPod CLI; RunPod's own transfers (`runpodctl`, scp) are untouched. A separate CLI rather than `--target` on `remote_train.py`, because EC2 runs are per GPU with locks, per-run code snapshots and shared data, which RunPod's one-pod-one-run commands do not have.
- `ec2_manager.py`: boto3 start / stop / describe (no launch or terminate). Expired credentials and the vCPU quota error become actionable messages. Host private IPs are cached in the main checkout's `output/ec2/hosts.json`, so SSH commands work without AWS credentials.
- `ec2_host.py`: SSH host operations: the idle watchdog install, NVIDIA driver check / repair / upgrade (module load, DKMS rebuild for the running kernel, else install the 580 server branch and reboot), uv + Python 3.12 + the shared venv (`uv pip install -r requirements.cuda.txt`, reinstalled when the requirements hash changes; `train` refuses when the caller's requirements differ from the host venv), the torch GPU check, run launch and kill, the host report. Setup replaces the GUI OpenCV wheels (`opencv-python`, and `opencv-contrib-python` from mediapipe) in the venv with their `-headless` twins at the same version: the GUI wheels need `libGL.so.1`, which Trainer-2 lacks (Trainer-1 has it from other projects), and installing `libgl1` would change the system outside `EC2_REMOTE_ROOT`.
- `ec2_transfer.py`: every transfer behind `HostTransfer.push_code / push_data / fetch_results`.
  - **Code: git snapshot.** A commit of the caller's working tree is made with a temporary index (tracked and untracked files, `.gitignore` applied; the checkout's index, files and refs are untouched), pushed over SSH (Windows OpenSSH as `GIT_SSH_COMMAND`) to `EC2_REMOTE_ROOT/repo.git` under `refs/flash-lips-runs/<run>`, and unpacked with `git archive` into `runs/<run>/code`. The SHA is in `run.json`. `git stash create` was not used because it leaves out untracked files. The snapshot carries HEAD's date, so the same tree on the same HEAD gives the same SHA.
  - **Data and results: rclone over SFTP** (the owner's choice; no S3, no rsync, no WSL). Native Windows rclone (`winget install Rclone.Rclone`; `RCLONE_PATH` in `.env` when it is not on PATH), configured with `--sftp-*` flags only, nothing written to the global rclone config. `push_data` = `rclone copy` into `data/<name>` (incremental by size and mod time, `--checksum` for MD5, partial files under a temporary name, each transferred file MD5-checked on both ends, `--transfers` parallel). `fetch_results` = `rclone copy` of `runs/<run>` minus the code snapshot, with `--checkpoints none|ema-best|best|best-final|all` (default `best`), into `output/ec2/<host>/<run>/`; afterwards `fetched_at` is written on the host.
- `host_files/`: the idle watchdog (bash script, systemd service and timer), the run launcher (`flash-lips-launch.sh`: `flock` GPU lock inherited by the run, `CUDA_VISIBLE_DEVICES`, `PYTHONPATH` to the run's snapshot, `FLASH_LIPS_RUN` marker, own process group, exit code), and `host_report.py` (stdlib JSON report sent over SSH: GPUs, runs with state / epoch / step / last lines / unfetched, disk, watchdog).
- `env_file.py`: the `.env` loader, used by both targets; from a worktree it also reads the main checkout's `.env` (`git rev-parse --git-common-dir`).
- `stop` refuses while a run is active or a stopped run's results are newer than its last fetch; `status` marks those runs `NOT FETCHED`. The watchdog stops an idle host regardless (cost wins); the README tells agents to fetch before walking away.
- `scripts/training/configs/t4.yaml`: batch 4, accumulation 2, AMP, compile off, 6 workers. Both trainers used `torch.amp.autocast('cuda')`, whose default is fp16 with a GradScaler; the dtype is now explicit (`dtype=torch.float16`) in `stage1_trainer.py` and `lipschange_trainer.py`, so the T4 never runs bf16 emulation.
- `scripts/tools/make_synthetic_character.py`: a synthetic character in the Stage 1 data layout for smoke runs without a dataset.
- Tests: `scripts/tests/test_ec2_deployment.py` (boto3, SSH, git push and rclone mocked; the snapshot tested on a throwaway repo; the host report against a fake run tree). `boto3` added to `requirements.txt`; `RCLONE_PATH` added to `.env.example` and `.env`.
- `ec2 job` (a background command that is not training: a run without a GPU, same snapshot, log, monitor, stop refusal, and the watchdog counts it as activity) and `ec2 exec` (a short foreground command) for work like downloading and re-encoding the dataset on the host; `push-data` also takes a single file.

**Backend choice (owner, 2026-12-07):** code by git snapshot over SSH; data and results by rclone over SFTP with the native Windows binary. No S3, no rsync, no WSL. The dataset (about 300 MP4s, 58 GB) will be downloaded on the host with `ec2 job`, not uploaded from Windows.

**Measured on Trainer-1 over the VPN:** SSH download 7-14 MB/s (a 4.1 GiB fetch took about 6 minutes), upload about 2.5 MB/s; rclone uploads of small files are bound by per-file round trips at about 3.5 files/s (246 files, 25 MB in 70 s), whatever `--transfers` is. Stage 1 on a T4 with `--config t4` and no pre-computed latents: about 1.8 s/it, read from tqdm's training-loop rate in `train.log`. One "it" is one micro-batch of 4 (48 per epoch for 192 training samples); an optimizer step is 2 of them (about 3.6 s). Strategy `self_recon` (self-reconstruction with reference-mouth corruption, the default). The rate excludes validation (6 batches, about 8 s per epoch) and checkpoint saving (4 to 48 s per epoch). Measured with two runs at once on two GPUs (`smoke-t1-a` with `smoke-t1-c`, and with the compile run while it compiled); `smoke-t1-a`'s second epoch ran alone at the same rate (1.82 s/it), so a second run on another GPU does not slow the first. A Stage 1 run writes about 3.7 GB of checkpoints with optimizer state per save (`*_best`, `*_final`, `*_latest_epochNNN`) plus 0.7 GB of EMA checkpoints.

**Hosts.**

| | Trainer-1 | Trainer-2 |
|---|---|---|
| Idle watchdog | Installed 09:39 UTC before anything else; reinstalled by `setup` | Installed by `ec2 start` at 10:40 UTC before anything else; reinstalled by `setup`; 30 minutes |
| Driver | 580.126.20 before and after; removed the stale `nvidia-dkms-570-server` (only that package; the 570 userspace packages are still installed), rebooted, `nvidia-smi` and torch see 4× T4 | 580.159.03 before and after (580 server branch, open kernel modules prebuilt for the kernel, no DKMS): working, so nothing was changed and no reboot; `nvidia-smi` and torch see 4× T4. The 570 userspace packages (`nvidia-utils-570-server`, `nvidia-headless-no-dkms-570-server-open`) are still installed |
| Kernel | 7.0.0-1009-aws (unchanged by us) | 6.17.0-1017-aws (unchanged by us) |
| Packages | uv 0.13.13, Python 3.12 (uv-managed), venv from `requirements.cuda.txt` (torch 2.9.1+cu126), all under `/home/ubuntu/flash_lips`; no apt packages installed | The same (setup took 2 minutes); the venv's OpenCV wheels swapped for the headless ones (no `libGL.so.1` on this host); no apt packages installed |
| Disk | `/`: 726 GB, 160 GB used, 567 GB free with the smoke runs (deleted after fetching: 24 GB). Ours: cache 8.8 GB, tools 0.15 GB, venv (hard links into the cache), data 26 MB. Not ours: other projects' folders about 111 GB, ~/.cache 9.9 GB | `/`: 193 GB, 66 GB used, 127 GB free. Ours: cache 9.0 GB, tools 0.15 GB, venv (hard links into the cache), data 30 MB. Not ours: other projects' folders about 47 GB, ~/.cache 6.8 GB |

**Verified on Trainer-1** (from Windows, this checkout): setup; `push-data` of a synthetic character; two Stage 1 runs at once on GPU 0 and GPU 1 (`smoke-t1-a`, 8 epochs, and `smoke-t1-c`, 4 epochs, each a git snapshot of the working tree); `monitor` (GPU use and memory, state, epoch and step, last log lines, disk, watchdog); `fetch` of both (`best`: 4.1 GiB; `ema-best`: 0.7 GiB) into `output/ec2/trainer-1/`; `NOT FETCHED` set while unfetched and cleared by the fetch; `delete-run` refused an unfetched run; a GPU-less `job` and an `exec`; `stop` by command at 10:24:40 UTC; `describe_instances` showed "stopping" for about 8 minutes and "stopped" at 10:32 UTC (Trainer-2 "stopped", never started). The watchdog: it counted SSH sessions, logins, run processes and GPU processes, and in a dry run with no session it logged "would run: shutdown -h now" after the idle time.

**Verified on Trainer-2** (from Windows, this checkout, 10:40 to 11:10 UTC): `start` (running and reachable by SSH in 40 s; the watchdog installed before anything else); `setup` (driver working, nothing changed; uv, Python and the venv in 2 minutes); `push-data` of the synthetic character (246 files, 25 MB in 71 s); two Stage 1 runs at once on GPU 0 and GPU 1; a GPU `job` (`precompute_latents` for the synthetic character on GPU 2, 34 s) while they ran; `monitor`; `fetch` of both (`smoke-t2-a` with `best`: 4.1 GiB in 627 s, 6.7 MB/s; `smoke-t2-b` with `ema-best`: 0.7 GiB in 87 s), `NOT FETCHED` cleared by each fetch; `delete-run` of both after fetching. The first two runs failed at `import cv2` (`libGL.so.1` missing on this host); setup now swaps in the headless OpenCV wheels, and a second setup run left them alone. Commands:

```powershell
python -m flash_lips.scripts.tools.make_synthetic_character --name synth_smoke --frames 240 --out temp\synthetic
python -m scripts.deployment.ec2 push-data trainer-2 temp\synthetic\synth_smoke --name characters/synth_smoke
python -m scripts.deployment.ec2 train trainer-2 --run smoke-t2-a -- --config t4 run.character=synth_smoke training.epochs=4
python -m scripts.deployment.ec2 train trainer-2 --run smoke-t2-b -- --config t4 run.character=synth_smoke training.epochs=3
python -m scripts.deployment.ec2 job trainer-2 --name latents-synth-smoke --gpu auto -- {python} -m flash_lips.scripts.preprocessing.precompute_latents --name synth_smoke --data-root {data}/characters
```

Trainer-2 runs Stage 1 at 1.74 to 1.80 s/it (per-epoch averages) under the same conditions as Trainer-1 (two runs at once, no pre-computed latents: the latents were written after both runs had loaded their datasets). It was left running at 11:10 UTC for DP-02's profiling, with no run active, `synth_smoke` and its latents in `data/characters/`, and the watchdog at 30 minutes (`/etc/flash-lips/idle-watchdog.conf`; no override in `/run/flash-lips/`).

A third run with `performance.compile=true` failed in the Stage 1 trainer ("accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run"), so `t4.yaml` keeps compile off. The `rtx_4090` and `h100_sxm` configs turn compile on and may hit the same error.

**Not verified:** a stop by the idle watchdog itself after the idle time (only its dry run, on Trainer-1; the owner skipped the real test so that Trainer-2 stays up for DP-02). To test it without waiting: `/run/flash-lips/idle-watchdog.override` with `IDLE_MINUTES=2`, see the README. The RunPod path was not run live (no API key); its unit tests and the full suite pass.

### 2026-12-14: Trainer-2's and Trainer-3's disks grown (Oliver)

Both root disks were filling: Trainer-2 at 60 GB free, Trainer-3 at 50 GB (84%), where a Stage 1 run with the EMA of every 5th epoch kept takes about 30 GB, and EX-27's multi-address data would take 120-180 GB on each host that trains on it. Oliver approved growing them (2026-12-14).

| Host | Root disk (gp3, 3000 IOPS, 125 MB/s) | Free after |
|---|---|---|
| Trainer-1 | 750 GiB, unchanged | 439 GB |
| Trainer-2 | 200 → 500 GiB | 350 GB |
| Trainer-3 | 300 → 1,000 GiB | 728 GB |

- **Done online,** with the scoring jobs running: `modify_volume` through boto3, then `sudo growpart /dev/nvme0n1 1` and `sudo resize2fs /dev/nvme0n1p1` on each host. A volume can only grow, and only once every 6 hours.
- **Cost:** gp3 at $0.08 per GB-month, so about $24 a month more for Trainer-2 and $56 for Trainer-3, billed while the hosts are stopped too.
- **Not used:** the g6e hosts also carry local NVMe instance-store disks, unmounted (Trainer-2 one of 419 GB, Trainer-3 two of 1.7 TB). Their contents are lost whenever a host stops, which the idle watchdog does, so they suit only scratch data that can be rebuilt.

