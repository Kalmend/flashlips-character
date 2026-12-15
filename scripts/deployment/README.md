# Deployment — flash_lips

Two remote training targets:

- **EC2 hosts** (the main target for experiments): Trainer-1, an AWS g4dn.12xlarge with 4× NVIDIA
  T4 (16 GB), and Trainer-2, a g6e.2xlarge with 1× NVIDIA L40S (48 GB); `status` shows each
  host's type, and `set-type` changes it. CLI: `python -m scripts.deployment.ec2`.
- **RunPod** pods: `python -m scripts.deployment.remote_train` (see [RunPod](#remote-training-runpod) below).

Both use `ssh_client.py` for SSH. Local training uses `train_stage1.py` directly.

---

## EC2 hosts

### Rules

- **Hosts stay up between jobs, but never sit idle for days.** A g4dn.12xlarge costs about
  $3.9/hour, a g6e.2xlarge about $2.2/hour.
  Agents do not stop a host at the end of a task, nor for a stretch of coding between runs,
  unless they are told to; leave it running with no run of yours active.
- **Every host stops itself when idle**: a systemd timer on the host (the idle watchdog) runs
  `shutdown -h now` after `EC2_IDLE_STOP_MINUTES` (1440 in `.env.example`: one day) with no
  run, no job, no GPU process and no SSH session. The instances' shutdown behaviour is `stop`,
  so the disk (data, venv, runs) is kept. This needs neither your machine nor AWS credentials.
  Cost wins: the watchdog also stops a host whose finished runs were never fetched.
- **Do not stop a host under another agent's run.** `ec2 stop` refuses while a run is active,
  or while a finished run's results were never fetched, unless `--force`.
- **Clean up after yourself.** Results live on the host's disk; fetching needs the host
  running. After a run finishes, `ec2 fetch` it, then `ec2 delete-run` it when you no longer
  need it on the host (runs you never need, such as a smoke test, can be deleted with
  `--force`).
- Anything on a host outside `EC2_REMOTE_ROOT` (`/home/ubuntu/flash_lips`) belongs to other
  projects: never modify or delete it.
- The account's vCPU quota for G instances is 96: both trainers (48 vCPUs each) fit only when no
  other G instance in the account runs. `ec2 start` lists what uses the quota when it hits it.

### One-time setup (Windows)

1. `.env` at the main checkout's root (see `.env.example`): `AWS_PROFILE`, `AWS_REGION`,
   `EC2_TRAINERS`, `EC2_SSH_KEY_PATH`, `EC2_SSH_USER`, `EC2_REMOTE_ROOT`,
   `EC2_IDLE_STOP_MINUTES`, and `RCLONE_PATH` if rclone is not on PATH.
   A git worktree has no `.env`; the tools read the main checkout's `.env` from a worktree.
2. The VPN: the hosts have private IPs only.
3. rclone (data and results go over SFTP with it): `winget install Rclone.Rclone`. Nothing is
   written to the global rclone config.
4. AWS credentials, for start, stop, status and set-type only: `aws-azure-login` (sessions last one hour).
   Everything else (setup, train, monitor, logs, fetch, push-data) is SSH only.

### For agents running experiments

From your worktree, with the repo's venv (`<main checkout>\.venv\Scripts\python.exe`):

```powershell
# 1. Is a host running, and which GPUs are free?
python -m scripts.deployment.ec2 status

# 2. If no host is running: start one (needs AWS credentials). start also installs/updates
#    the idle watchdog. Run setup once per host start if requirements*.txt changed
#    (idempotent; fast when nothing changed; train tells you when it is needed).
python -m scripts.deployment.ec2 start trainer-1
python -m scripts.deployment.ec2 setup trainer-1

# 3. Data: once per host (kept on the host's disk across stops). Incremental and resumable:
#    rerun the same command after an interruption.
python -m scripts.deployment.ec2 push-data trainer-1 D:\datasets\characters\alice --name characters/alice

# 4. Launch a run on the first free GPU. Your worktree's code (including uncommitted and
#    untracked files) is snapshot as a git commit and becomes runs/<run>/code on the host;
#    the commit SHA is in the run's run.json. Arguments after -- go to the trainer.
python -m scripts.deployment.ec2 train trainer-1 --run ex06-a -- --config t4 run.character=alice training.epochs=50
python -m scripts.deployment.ec2 train trainer-1 --run ex06-b -- --config t4 run.character=alice training.lr=2e-4

# 5. Watch: GPU use, each run's state (running/finished/failed/killed/interrupted), epoch,
#    step, last log lines, disk, watchdog. Covers both hosts.
python -m scripts.deployment.ec2 monitor
python -m scripts.deployment.ec2 monitor --watch 60
python -m scripts.deployment.ec2 logs trainer-1 ex06-a --follow

# 6. Fetch results into output\ec2\<host>\<run>\ of your checkout: logs, TensorBoard
#    metrics, run.json, and the best checkpoints; files already there are skipped.
#    --checkpoints: none | ema-best (~0.7 GB per Stage 1 run) | ema-epochs (ema-best and the
#    EMA models kept by training.keep_ema_every_n_epochs, *_ema_epochNNN.pt, ~0.7 GB each) |
#    best (default, ~4.4 GB, with optimizer state) | best-final | all (also
#    *_latest_epochNNN.pt). With sync
#    validation on (training.sync_val_clip), the best selections also take the best-Sync-C
#    checkpoints (*_best_sync.pt), twice the size. Downloads run at about 7 MB/s over the VPN.
python -m scripts.deployment.ec2 fetch trainer-1 ex06-a
python -m scripts.deployment.ec2 fetch trainer-1 ex06-a --checkpoints ema-best

# 7. Free the host's disk of runs you have fetched and no longer need there.
python -m scripts.deployment.ec2 delete-run trainer-1 ex06-a

# 8. Leave the host running: the watchdog stops it after EC2_IDLE_STOP_MINUTES (one day) with
#    no run, job or SSH session. Stop it yourself only when told to; stop refuses while any
#    run, yours or another agent's, is active or unfetched.
python -m scripts.deployment.ec2 stop trainer-1
```

**Long jobs that are not training** (downloading a dataset onto the host, re-encoding videos,
preprocessing): use `job`, never a hand-started `nohup` command. A job is a run without a GPU: it
gets your checkout's code snapshot (`{code}`), logs to `train.log`, shows in `monitor`, blocks
`stop`, and its processes carry `FLASH_LIPS_RUN`, so **the idle watchdog counts it as activity and
does not stop the host mid-download**. A command started by hand in an SSH session keeps the host
up only while that session is open (or while it uses a GPU); after you disconnect, the watchdog
stops the host `EC2_IDLE_STOP_MINUTES` later and kills it. Short commands: `exec` (foreground, dies with the SSH
connection).

```powershell
# A background job (no shell: use bash -c for pipes); placeholders: {code} {data} {out} {run} {python} {root}
python -m scripts.deployment.ec2 job trainer-1 --name get-obama -- bash {code}/scripts/data/download_obama.sh {data}/raw/obama
python -m scripts.deployment.ec2 job trainer-1 --name encode --gpu auto -- {python} -m flash_lips.scripts.preprocessing.some_tool --in {data}/raw
python -m scripts.deployment.ec2 logs trainer-1 get-obama --follow
# A short foreground command (cwd EC2_REMOTE_ROOT)
python -m scripts.deployment.ec2 exec trainer-1 -- "df -h /; du -sh data/*"
# Modest files (a script, a benchmark clip): push-data takes a folder or one file
python -m scripts.deployment.ec2 push-data trainer-1 D:\clips\bench.mp4 --name benchmark/bench.mp4
```

Other commands: `kill <host> <run>` (stops a run's whole process group), `delete-run <host> <run>`
(frees disk; refuses if unfetched unless `--force`), `train --resume` (restarts a stopped run with
fresh code; the trainer resumes from its latest checkpoint), `train --gpu 2` (a given GPU),
`train --module <module>` (another trainer; `{data}` and `{out}` in its arguments become the host's
data dir and the run's output dir), `shell <host>`.

Run names are unique per host (letters, digits, `.`, `_`, `-`). One run per GPU: a run holds a
lock on its GPU (`flock` on `locks/gpu<N>.lock`) for as long as any of its processes lives;
`--gpu auto` also skips GPUs that run a process no run started.

**One run on several GPUs:** `train --gpus N` runs the Stage 1 trainer under `torchrun`, one
process per GPU (DistributedDataParallel). The run takes all N GPU locks or none (`--gpu auto`,
the default, takes the first N free GPUs; `--gpu 0,1,2,3` names them). Each GPU trains on its
own shard of the data at `training.batch_size`, and the gradients are averaged at each optimizer
step, so the effective batch is `batch_size × gradient_accumulation_steps × N`: to keep a 1-GPU
run's effective batch, divide `training.gradient_accumulation_steps` by N. Rank 0 alone
validates, logs to TensorBoard, keeps the EMA weights and writes the checkpoints, which load
like a 1-GPU run's. Other trainers (`--module`) run on one GPU only.

```powershell
python -m scripts.deployment.ec2 train trainer-2 --run ex02-a --gpus 4 -- --config t4 run.character=alice training.epochs=50
```

**T4 config:** `--config t4` (batch 4, accumulation 2, fp16 autocast with a GradScaler: Turing
has no bf16; `torch.compile` off). Measured on the synthetic smoke character, Stage 1 self-recon
on one T4: 3.07 samples/s (1.30 s per batch of 4) with pre-computed latents, 2.32 without them
(`precompute_latents` saves a quarter of the time). Four runs side by side on one host each keep
that speed. Batch 5 fits (12.6 GB); 6 and 8 run out of memory. With `performance.compile=true` the
Stage 1 trainer fails (CUDA graphs output overwritten) — on any GPU, not only the T4.

**Profiling a training step:** `flash_lips.scripts.tools.profile_training` times the Stage 1
trainer's own step (samples/s, warm-up excluded, peak memory) and, with `--profile N`, breaks the
GPU time down by part (VAE, UNet, VGG, ...) into `profile.json` and a Chrome `trace.json`:

```powershell
python -m scripts.deployment.ec2 train trainer-2 --run prof-1 --module flash_lips.scripts.tools.profile_training -- --config t4 run.character=alice run.data_root={data}/characters --out-dir {out} --steps 40 --warmup 8 --profile 8
```

**Synthetic data for smoke tests:**

```powershell
python -m flash_lips.scripts.tools.make_synthetic_character --name synth_smoke --frames 240 --out temp\synthetic
python -m scripts.deployment.ec2 push-data trainer-1 temp\synthetic\synth_smoke --name characters/synth_smoke
python -m scripts.deployment.ec2 train trainer-1 --run smoke-1 -- --config t4 run.character=synth_smoke training.epochs=4
```

### Queuing and scoring jobs

`scripts/deployment/utils/` holds bash scripts that queue a job or a training run behind another,
job bodies that score checkpoints on a host, and watchers that alert on a run. Run them from Git
Bash (in PowerShell, `bash` may start WSL's bash instead), in the background: they block for
hours, then print a line or two and exit. They work from any checkout of the repository and find
the main checkout and its venv (`.venv/Scripts/python.exe` or `.venv/bin/python`) themselves.
Run without arguments, each prints its usage; a job body's arguments are in its opening comment.

- **Chaining.** `chain_job.sh` waits for a run or job on a host to end with exit code 0, then
  launches a job body there (`ec2 job --gpu auto`); `chain_train.sh` waits for any end, then
  launches a training run (`ec2 train`); `wait_job.sh` only waits. A launch checks the given
  revision out in a worktree kept for this, `<main checkout>/../flashlips-character-wt` (or
  `FLASH_LIPS_CHAIN_WORKTREE`), and launches from it, one chain at a time (a lock directory,
  `output/chain/wt_launch.lock` in the main checkout, or `FLASH_LIPS_CHAIN_LOCK`). Create the
  worktree once (`git worktree add --detach ../flashlips-character-wt`) and never edit in it: a
  chain refuses to launch from a worktree with changes. Name a commit, not a branch, as the
  revision, so that the run is traceable. While no GPU is free or the host is unreachable, a
  chain retries every 10 minutes for up to 10 hours; while waiting, it waits out an unreachable
  host for up to 24 hours.
  The job body is read from the main checkout when the job launches, not from the revision:
  a body that passes an option the revision's code lacks fails at once, so launch a body only
  from a revision that has the options it uses.
- **Job bodies.** `score_stage1_run.sh` (every checkpoint that Stage 1 runs kept, on one clip),
  `score_stage1_checkpoints.sh` (named checkpoints on several clips), `score_lipschange_run.sh`,
  `train_stage2.sh` (Stage 2's splits, then its training), `score_stage2.sh` (audio-driven) and
    `compare_videos.sh` (a comparison video and frame browser from renders on the host; CPU only, so
    chain it with `CHAIN_GPU=none`), and `follow_framing.sh` (a Stage 1 run's test-clip follow-up
    on Framing A's or B's clips: its pick and named checkpoints with videos, every kept EMA through
    the sync check, the gain sweep on the pick).
  `chain_job.sh` sends a body's text as `bash -c "<body>" <name> <args>`: the first argument
  after the script file is the body's `$0` (any name), then come its own arguments. The ec2 tool
  replaces the placeholders in every argument, the body's text included, so a body never uses
  `${out}`, `${data}`, `${python}`, `${root}`, `${code}` or `${run}` as shell variables. A body
  can also run on its own from a launch's code snapshot, without the `$0` name:
  `ec2 job <host> --name <job> --gpu auto -- bash {code}/scripts/deployment/utils/<body>.sh <args>`.
  Its reports land in the job's `{out}`: `ec2 fetch` the job.
- **After a scoring job** (on the laptop): `add_scored_run.sh <host> <scoring job> <run>` fetches
  the job and the run's logs and merges the reports with `merge_scores.py` into
  `output/evaluation/da03/scores_<run>.json` (and a `-no4` copy), the file a run's entry in
  `docs/tickets/leaderboard_runs.json` names. `weights_md5.py` (run on the host) finds checkpoint
  files that hold the same weights, for the entry's `same` list.
- **Watchers.** `stop_rule_watch.py` (the early-stop alert), `plateau_watch.py` (a run's EMA
  sync check levels off) and `disk_watch.sh` (a host's free disk) poll a host every 5 or 10
  minutes and print one line when their condition holds, or when the run ends. They only alert;
  whoever watches the run decides whether to stop it.

```bash
# Score every checkpoint ex30-a kept, on the selection clip, once ex30-a ends with exit code 0.
# The job is named ex30-a-score; "score" is the body's $0.
bash scripts/deployment/utils/chain_job.sh trainer-1 ex30-a ex30-a-score <commit> scripts/deployment/utils/score_stage1_run.sh \
    score {out} {python} {data} {root} {data}/evaluation/obama_bench_select \
    {data}/obama/benchmark/25fps/Obama_select.mp4 {data}/characters/obama_bench_train ex30-a

# Train ex30-b from <commit> once ex30-a has ended (any exit code), 10 minutes later, so that
# the scoring job above takes the free GPU first.
bash scripts/deployment/utils/chain_train.sh trainer-1 ex30-a 600 ex30-b <commit> -- --config t4 run.character=alice training.epochs=50

# The early-stop alert: from epoch 10 (the optional third argument), three epochs in a row with
# live self-driven Sync-C below 4.0 and live cross-driven r with the driver below 0.3.
.venv/Scripts/python.exe scripts/deployment/utils/stop_rule_watch.py trainer-1 ex30-b

# Report when trainer-2's free disk falls below 40 GB.
bash scripts/deployment/utils/disk_watch.sh trainer-2 40
```

### Changing a host's instance type

`set-type <host> <instance-type>` changes a stopped host's instance type
(`modify_instance_attribute`). The disk, private IP, data, venv and runs stay. It refuses unless
the host is stopped, checks that the type is offered in the host's availability zone, and shows
the change in vCPUs against the account's G and VT on-demand vCPU quota (read from Service
Quotas) with the other G and VT instances running now. Needs AWS credentials.

```powershell
python -m scripts.deployment.ec2 stop trainer-2            # or `sudo shutdown -h now` over SSH
python -m scripts.deployment.ec2 set-type trainer-2 g6e.xlarge
python -m scripts.deployment.ec2 start trainer-2
python -m scripts.deployment.ec2 setup trainer-2           # driver, and torch kernels for the new GPU
```

`status` shows each host's instance type. A one-GPU host works like a four-GPU one: `--gpu auto`
takes GPU 0, and `--gpus N` above the host's count fails with `NO_FREE_GPU`.

A type can lack capacity in the host's zone: `start` then fails with
`InsufficientInstanceCapacity` and the host stays stopped. Retry a few minutes later, or set
another type. On 2026-12-07 g6e.xlarge, g6e.2xlarge and g7e.2xlarge had no capacity in us-east-1b
for about 16 minutes (DP-03). The idle watchdog stops a host after a day, so the next `start` of
a scarce type can meet the same error.

### What is on a host

Under `EC2_REMOTE_ROOT` (`/home/ubuntu/flash_lips`):

```
repo.git/                  bare repo: each run's snapshot commit under refs/flash-lips-runs/<run>
venv/                      shared Python 3.12 venv from requirements.cuda.txt (uv)
tools/  cache/             uv, uv-managed Python; uv, Hugging Face and torch caches (pretrained weights)
tools/gl/lib/              libGLESv2.so.2 for MediaPipe, unpacked from the Ubuntu package libgles2
                           (not installed system-wide); first on every run's LD_LIBRARY_PATH
cache/{home,xdg,tmp,matplotlib}/  every run's HOME, XDG_CACHE_HOME, TMPDIR and MPLCONFIGDIR, so that
                           nothing a run writes lands outside EC2_REMOTE_ROOT (InsightFace's models
                           are in cache/home/.insightface)
data/                      shared datasets (data/characters/<name>/...)
data/models/               face_landmarker.task, MediaPipe's model (MEDIAPIPE_FACE_LANDMARKER_PATH)
locks/gpu<N>.lock          per-GPU lock
runs/<run>/code/           the run's code snapshot (PYTHONPATH via runs/<run>/pkg/flash_lips -> ../code)
runs/<run>/output/         run.output_dir: checkpoints and TensorBoard logs
runs/<run>/train.log       stdout and stderr
runs/<run>/run.json        commit, branch, checkout, command, GPU, launch time
runs/<run>/{gpu,pid,started_at,exit_code,finished_at,fetched_at}
```

Outside it, setup installs only the idle watchdog (`/usr/local/sbin/flash-lips-idle-watchdog`,
`/etc/systemd/system/flash-lips-idle-watchdog.{service,timer}`, `/etc/flash-lips/idle-watchdog.conf`,
state in `/var/lib/flash-lips-watchdog/`) and, when the driver needs it, NVIDIA driver packages.

### Setup (`ec2 setup <host>`, idempotent)

1. Installs or updates the idle watchdog (also done by `ec2 start`).
2. Checks the NVIDIA driver: `nvidia-smi` must work. After a kernel update it loads the modules
   or rebuilds the DKMS module for the running kernel; if the driver is still broken, or older
   than the 580 server branch, it installs `nvidia-headless-580-server` and reboots.
3. Installs uv and Python 3.12 into `tools/`, creates `venv/`, and installs
   `requirements.cuda.txt` from your checkout when its hash differs from the venv's.
   The GUI OpenCV wheels (`opencv-python`, `opencv-contrib-python`) are replaced by their
   `-headless` twins at the same version: the GUI wheels need `libGL.so.1`, which a server
   need not have (Trainer-2 has none), and the headless ones provide the same `cv2`.
4. Checks that the venv's torch sees as many GPUs as `nvidia-smi`, and that its build has kernels
   for them (`torch.cuda.get_arch_list()` against the GPU's compute capability). The cu128
   wheels in `requirements.cuda.txt` cover sm_70 to sm_120: the T4, the L40S and the RTX PRO 6000
   Blackwell; a cu126 build stops at sm_90 and has no kernels for Blackwell. Prints the venv's
   TF32 defaults (cuDNN convolutions on, matmul off, for torch 2.9.1).
5. Prints disk use: the filesystem, our directories, and the rest of the home directory.

### The idle watchdog

`flash-lips-idle-watchdog.timer` runs the check every minute. Activity is: an SSH session
(interactive or not, including rclone transfers), an SSH login in the last 90 s, an SSM session,
a process carrying `FLASH_LIPS_RUN` (every process of a `train` run or a `job`), or any GPU
compute process. After `IDLE_MINUTES` without
activity it runs `shutdown -h now`. Its last check is in `/var/lib/flash-lips-watchdog/status`
(shown by `ec2 status`) and its log in `journalctl -u flash-lips-idle-watchdog`.

To test it without waiting a day: `echo IDLE_MINUTES=2 | sudo tee /run/flash-lips/idle-watchdog.override`
after `sudo mkdir -p /run/flash-lips` (add `DRY_RUN=1` to only log what it would do). `/run` is
cleared when the host stops, so the override ends there.

### Transfers

All transfers go through `ec2_transfer.HostTransfer`: `push_code` (git snapshot pushed over SSH to
the host's bare repo), `push_data` and `fetch_results` (rclone copy over SFTP: incremental by
size and modification time, `--checksum` for MD5, partial files never left under the final name,
each transferred file checked by MD5). Windows needs only git, OpenSSH (built in) and rclone.

### Troubleshooting

- *AWS credentials are missing or expired*: run `aws-azure-login`. SSH commands keep working.
- *Cannot reach trainer-N over SSH*: is it running (`ec2 status`) and is the VPN up?
- *vCPU quota*: see Rules; stop the other G instance only if it is ours, or ask for a quota raise.
- *requirements differ from the venv*: run `ec2 setup <host>` from your checkout.
- *A host stays "stopping" for minutes*: normal for a g4dn.12xlarge (Trainer-1 took about 8).
  `ec2 stop` waits up to 10 minutes (`--no-wait` returns at once); `ec2 start` waits for
  "stopped" before starting.

---

## RunPod one-time setup

### 1. API key and SSH key

Create `flash_lips/.env`:

```dotenv
RUNPOD_API_KEY=rpa_...
RUNPOD_SSH_KEY_PATH=C:\Users\<you>\.ssh\runpod_paswordless
```

The SSH key must be passphrase-free so subprocesses can use it without a prompt.
To create the passwordless copy from an existing key:

```powershell
Copy-Item C:\Users\<you>\.ssh\runpod C:\Users\<you>\.ssh\runpod_paswordless -Force
ssh-keygen -p -P "<passphrase>" -N "" -f C:\Users\<you>\.ssh\runpod_paswordless
```

### 2. Add your public key to RunPod

Go to **RunPod → Settings → SSH Public Keys** and paste the contents of
`C:\Users\<you>\.ssh\runpod_paswordless.pub`.

---

## Local Training

```powershell
# RTX 4060 Ti (16 GB)
.venv\Scripts\python.exe -m scripts.training.train_stage1 `
    --config rtx_4060_ti `
    run.character=test_character `
    training.epochs=20

# RTX 4090 (24 GB)
.venv\Scripts\python.exe -m scripts.training.train_stage1 `
    --config rtx_4090 `
    run.character=my_char

# Override individual values alongside a config
.venv\Scripts\python.exe -m scripts.training.train_stage1 `
    --config rtx_4060_ti `
    run.character=my_char `
    training.epochs=50 `
    training.strategy=alternating
```

Available `--config` profiles: `rtx_4060_ti`, `rtx_4090`, `rtx_5090`, `h100_sxm`, `a6000`, `t4`, `l40s`.
All settings and their defaults are in `scripts/training/configs/base.yaml`.

---

## Remote Training (RunPod)

All commands below are run from `flash_lips/` in PowerShell.

### Step-by-step workflow

**1. List available GPUs and prices**

```powershell
.venv\Scripts\python.exe -m scripts.deployment.remote_train gpus
```

**2. Launch a pod**

```powershell
# Default GPU (RTX 4090 SECURE cloud)
.venv\Scripts\python.exe -m scripts.deployment.remote_train launch

# Specific GPU
.venv\Scripts\python.exe -m scripts.deployment.remote_train launch --gpu "NVIDIA RTX A6000"

# Re-attach an existing network volume (preserves checkpoints from a previous run)
.venv\Scripts\python.exe -m scripts.deployment.remote_train launch --volume-id <vol-id>
```

**3. Check pod status**

```powershell
.venv\Scripts\python.exe -m scripts.deployment.remote_train status
```

**4. Upload code and data**

```powershell
# Upload source + one character's data
.venv\Scripts\python.exe -m scripts.deployment.remote_train upload --character my_char

# Upload source only (data already on the volume from a previous run)
.venv\Scripts\python.exe -m scripts.deployment.remote_train upload --character my_char --skip-data
```

`data/`, `checkpoints/`, `.venv/`, `.env`, and output files are always excluded from the source upload.

**5. Start training**

```powershell
# a6000 hardware config, 50 epochs, alternating strategy
.venv\Scripts\python.exe -m scripts.deployment.remote_train train `
    --character my_char `
    --config a6000 `
    --train-override training.epochs=50 `
    --train-override training.strategy=alternating

# Keep the pod running after training (default: pod terminates to stop GPU billing)
.venv\Scripts\python.exe -m scripts.deployment.remote_train train `
    --character my_char --config a6000 --no-auto-stop-gpu
```

Training runs in the background on the pod and writes to `training.log`.

**6. Monitor**

```powershell
# Stream training log (Ctrl-C to stop)
.venv\Scripts\python.exe -m scripts.deployment.remote_train logs
.venv\Scripts\python.exe -m scripts.deployment.remote_train logs --lines 100

# Check if training process is still alive
.venv\Scripts\python.exe -m scripts.deployment.remote_train status-training

# GPU utilization (nvidia-smi on the pod)
.venv\Scripts\python.exe -m scripts.deployment.remote_train monitor
```

**7. Download results**

```powershell
# Download best checkpoints + logs only (excludes per-epoch snapshots)
.venv\Scripts\python.exe -m scripts.deployment.remote_train download --character my_char

# Download everything including per-epoch snapshots
.venv\Scripts\python.exe -m scripts.deployment.remote_train download --character my_char --all
```

Checkpoints land in `flash_lips/checkpoints/<character>/`.

**8. Stop the pod**

```powershell
.venv\Scripts\python.exe -m scripts.deployment.remote_train stop
```

GPU billing stops immediately. Checkpoints remain on the network volume (cheap persistent storage).
Run `volume-info` to retrieve the volume ID for future runs.

```powershell
.venv\Scripts\python.exe -m scripts.deployment.remote_train volume-info
```

---

## End-to-end in one command

Launches, uploads, trains, downloads, and optionally terminates:

```powershell
.venv\Scripts\python.exe -m scripts.deployment.remote_train all `
    --gpu "NVIDIA RTX A6000" `
    --character my_char `
    --config a6000 `
    --train-override training.epochs=50 `
    --stop-after
```

---

## Resuming After a Pod Terminates Mid-Training

If the pod stops before training finishes (spot eviction, manual stop, etc.):

1. Get the network volume ID: `remote_train volume-info`
2. Launch a new pod mounted to the same volume:
   ```powershell
   .venv\Scripts\python.exe -m scripts.deployment.remote_train launch --volume-id <vol-id>
   ```
3. Re-upload source (skip data — it's still on the volume):
   ```powershell
   .venv\Scripts\python.exe -m scripts.deployment.remote_train upload --character my_char --skip-data
   ```
4. Start training — it auto-resumes from the latest epoch checkpoint:
   ```powershell
   .venv\Scripts\python.exe -m scripts.deployment.remote_train train --character my_char --config a6000
   ```

---

## Environment Variables

These can be set in `.env` or in the shell (from a git worktree, the main checkout's `.env` is read too):

| Variable | Default | Description |
|---|---|---|
| `RUNPOD_API_KEY` | — | **Required.** RunPod API key. |
| `RUNPOD_SSH_KEY_PATH` | system default | Path to passphrase-free private key. |
| `RUNPOD_GPU_TYPE` | `NVIDIA GeForce RTX 4090` | Default GPU when `--gpu` is not passed. |
| `RUNPOD_CLOUD_TYPE` | `SECURE` | `SECURE` (datacenter) or `COMMUNITY` (cheaper). |
| `RUNPOD_DOCKER_IMAGE` | PyTorch 2.4 / CUDA 12.4 | Container image. |
| `RUNPOD_VOLUME_GB` | `100` | Network volume size in GB. |
| `RUNPOD_CONTAINER_DISK_GB` | `30` | Ephemeral container disk in GB. |

---

## File Layout (local)

```
flash_lips/
  .env                          # API key and SSH key path (not committed)
  checkpoints/<character>/      # Downloaded checkpoints land here
  output/runpod/
    active_pod.json             # Active pod ID and connection details
    last_volume.json            # Last network volume ID (survives pod stop)
  output/ec2/
    hosts.json                  # EC2 host private IPs (main checkout; shared by worktrees)
    <host>/<run>/               # Fetched EC2 run results
  output/chain/wt_launch.lock   # Held by a chain script while it checks out and launches (main checkout)
  scripts/deployment/
    config.py                   # RunPod defaults and path constants
    pod_manager.py              # RunPod API calls (launch, terminate, status)
    remote_train.py             # RunPod CLI
    ssh_client.py               # SSH and SCP helpers (both targets)
    env_file.py                 # .env loader (also reads the main checkout's .env from a worktree)
    ec2.py                      # EC2 CLI
    ec2_config.py               # EC2 settings and host layout
    ec2_manager.py              # boto3: start, stop, describe, set-type
    ec2_host.py                 # SSH host operations: watchdog, setup, launch, kill, report
    ec2_transfer.py             # push_code (git snapshot), push_data / fetch_results (rclone SFTP)
    host_files/                 # Files run on the hosts: idle watchdog, run launcher, host report
    utils/                      # Chaining, scoring job bodies and watchers (Queuing and scoring jobs)
```
