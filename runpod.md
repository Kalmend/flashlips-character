# Remote Training on RunPod

This guide explains how to train flash_lips on a cloud GPU using RunPod.
All orchestration is done through a single CLI script -- no manual SSH or dashboard work required.

File transfers use [runpodctl](https://github.com/runpod/runpodctl) (preinstalled on pods,
single binary for Windows/macOS/Linux). Remote commands use OpenSSH (built into Windows 10+).

---

## Prerequisites

### 1. RunPod account and API key

1. Create an account at [runpod.io](https://www.runpod.io).
2. Go to **Settings > API Keys** and create a key.
3. Add the key to `flash_lips/.env`:

```
RUNPOD_API_KEY=rpa_...
```

The `.env` file is gitignored. Never commit it.

### 2. SSH public key on RunPod

RunPod authenticates pod SSH access using your public key.

1. Go to **Settings > SSH Public Keys** in the RunPod dashboard.
2. Paste the contents of `~/.ssh/id_rsa.pub` (or generate one with `ssh-keygen -t rsa -b 4096`).

### 3. Install `runpodctl` on your local machine

| Platform | Install command |
|---|---|
| Windows | Download the `.exe` from [GitHub Releases](https://github.com/runpod/runpodctl/releases) and add the folder to `PATH` |
| macOS | `brew install runpod/runpodctl/runpodctl` |
| Linux | `wget -qO- cli.runpod.net \| sudo bash` |

Verify with:
```bash
runpodctl version
```

`runpodctl` is already preinstalled on all RunPod pods -- only the local machine needs setup.

### 4. Install the RunPod Python package

```bash
pip install runpod>=1.7.0
# or, to install all project deps:
pip install -r flash_lips/requirements.txt
```

---

## Quick Start -- End-to-End in One Command

```bash
# From the flash_lips/ directory:
python -m scripts.deployment.remote_train all ^
    --character my_character ^
    --config rtx_4090 ^
    --gpu "NVIDIA GeForce RTX 4090" ^
    --stop-after
```

`--config rtx_4090` loads `scripts/training/configs/rtx_4090.yaml` which sets
batch size, gradient accumulation, compile, etc. appropriate for 24 GB VRAM.

This command:
1. Launches a GPU pod on RunPod
2. Waits for it to be ready
3. Uploads source code + character data (via `runpodctl send/receive`)
4. Installs dependencies (PyTorch CUDA build)
5. Starts training in the background
6. Streams training logs to your terminal
7. Downloads the resulting checkpoints
8. Terminates the pod (because `--stop-after` was set)

For **overnight runs** where you might not return before training ends, prefer the
step-by-step flow with default **`train`** (pod self-terminates after training, data on
the volume). The **`all`** subcommand normally keeps the pod up through download; use
**`--auto-stop-gpu-after-train`** if you want the pod to terminate when training finishes on
that SSH session instead (checkpoint download moves to **`launch --volume-id`** +
**`download`** later).

---

## Step-by-Step Workflow

Use this when you want control over each phase individually.

### Step 1 -- List available GPUs

```bash
python -m scripts.deployment.remote_train gpus
```

Example output:
```
ID                                             Memory (GB)    $/hr
----------------------------------------------------------------------
NVIDIA GeForce RTX 4090                                 24    0.74
NVIDIA RTX A6000                                        48    0.79
NVIDIA A100 80GB PCIe                                   80    1.89
```

### Step 2 -- Launch a pod

```bash
python -m scripts.deployment.remote_train launch ^
    --gpu "NVIDIA GeForce RTX 4090" ^
    --volume 100 ^
    --disk 30
```

- `--volume`: Network volume in GB, persists across pod restarts (charged separately).
- `--disk`: Ephemeral container disk in GB (lost when pod stops).
- The pod ID (and optional volume id) is saved under `output/runpod/active_pod.json` so subsequent commands find the pod automatically. `output/` is gitignored.

On success you will see the SSH address:
```
Ready!  SSH: ssh root@50.x.x.x -p 12345
```

### Step 3 -- Check pod status

```bash
python -m scripts.deployment.remote_train status
```

### Step 4 -- Upload workspace and data

```bash
# Upload everything (code + data for one character)
python -m scripts.deployment.remote_train upload --character my_character

# Upload code only, skip data (if data is already on the pod from a previous run)
python -m scripts.deployment.remote_train upload --character my_character --skip-data
```

How the upload works:
- Source code is packed into a `.tar.gz` (excluding `.venv`, `.git`, checkpoints, etc.) and
  transferred via `runpodctl send` (local) / `runpodctl receive` (pod). The archive is extracted
  on the pod automatically.
- Character data (`data/characters/<name>/`) is sent directly as a directory via `runpodctl`.
- After transfer, `pip install -r requirements.cuda.txt` runs on the pod.

### Step 5 -- Start training

Training uses a YAML config system. Pick a GPU profile that matches your pod:

```bash
# RTX 4090 (24 GB) -- batch 8, compile on
python -m scripts.deployment.remote_train train ^
    --character my_character ^
    --config rtx_4090

# H100 SXM (80 GB) -- batch 32, compile on
python -m scripts.deployment.remote_train train ^
    --character my_character ^
    --config h100_sxm

# Override individual values on top of a profile
python -m scripts.deployment.remote_train train ^
    --character my_character ^
    --config rtx_4090 ^
    --train-override training.epochs=200 ^
    --train-override training.lr=2e-4
```

Training starts in the **background** on the pod. Logs go to
`/workspace/flash_lips/training.log` (see `REMOTE_*` in `scripts/deployment/config.py`).

**GPU auto-stop (default):** When `train` returns, the job on the pod continues until
training finishes, then the pod **terminates itself** via the RunPod API so you are
not billed for an idle GPU overnight. Checkpoints and `output/runpod/` markers live
on the **network volume** and survive. You need `RUNPOD_API_KEY` in local `flash_lips/.env`
(or the environment): the launcher injects it only for that shutdown step on the pod.

To **keep** the pod running after training (e.g. debugging), pass `--no-auto-stop-gpu`:

```bash
python -m scripts.deployment.remote_train train ^
    --character my_character ^
    --config rtx_4090 ^
    --no-auto-stop-gpu
```

**Available config profiles** (in `scripts/training/configs/`):

| Profile | GPU | Batch | Accum | Effective batch | Compile |
|---|---|---|---|---|---|
| `rtx_4060_ti` | RTX 4060 Ti (8-16 GB) | 4 | 2 | 8 | off |
| `rtx_4090` | RTX 4090 (24 GB) | 8 | 1 | 8 | on |
| `rtx_5090` | RTX 5090 (32 GB) | 12 | 1 | 12 | on |
| `a6000` | RTX A6000 (48 GB) | 16 | 1 | 16 | on |
| `h100_sxm` | H100 SXM (80 GB) | 32 | 1 | 32 | on |

All other training parameters (learning rate, strategy, epochs, etc.) are inherited
from `configs/base.yaml` and can be overridden per-invocation with `--train-override`.

### Tune beyond YAML: real GPU telemetry

YAML profiles are conservative starting points. On the pod, **observe real utilization**:

```bash
# Live refresh every ~2 seconds (Ctrl-C stops)
python -m scripts.deployment.remote_train monitor --interval 2

# Single snapshot (no loop)
python -m scripts.deployment.remote_train monitor --interval 0

# Equivalent over raw SSH once you know host and port:
#   ssh root@HOST -p PORT nvidia-smi
```

**What ``nvidia-smi`` is telling you**

| Observation | Typical meaning |
|---|---|
| GPU-Util oscillates roughly 80-100 percent while training batches | Healthy: GPU-bound |
| GPU-Util very low (<30 percent), GPU Memory in use modest | Probably data-loader or CPU bottleneck: increase ``dataloader.num_workers`` via ``--train-override`` or raise ``batch_size`` if VRAM permits |
| Memory-Usage pegged near total VRAM | OOM risk: smaller ``batch_size`` or ``performance.gradient_checkpointing=true`` |

The RunPod **web dashboard** often shows coarse GPU/memory charts useful for spotting idle machines.

---

### Step 6 -- Monitor logs

```bash
# Stream live logs (Ctrl-C to stop following)
python -m scripts.deployment.remote_train logs

# Show only the last 200 lines then follow
python -m scripts.deployment.remote_train logs --lines 200
```

Check if training is still running:
```bash
python -m scripts.deployment.remote_train status-training
# RUNNING (PID 12345)
# FINISHED (PID 12345 no longer active)
```

### Step 7 -- Download checkpoints

```bash
# Download checkpoints for one character
python -m scripts.deployment.remote_train download --character my_character

# Download all checkpoints
python -m scripts.deployment.remote_train download
```

Downloads use `runpodctl send` (pod) / `runpodctl receive` (local).
Checkpoints are saved to `flash_lips/checkpoints/<character>/`.

### Step 8 -- Stop **compute** immediately; keep checkpoints on disk

Ending the GPU pod stops **hourly GPU billing**. Your **network volume**
(created when you provision a pod with a non-zero disk size, or when you pass
`--volume-id` to attach an existing disk) keeps its files on RunPod's storage;
you pay a smaller **storage** fee until you delete that volume in the dashboard.

1. Optional: ``python -m scripts.deployment.remote_train status-training`` — confirm training has finished.
2. **Terminate the pod** (stops GPU meter immediately):

```bash
python -m scripts.deployment.remote_train stop
# Skip prompt:
python -m scripts.deployment.remote_train stop --yes
```

3. After stop, the CLI records the disk UUID (when the API exposes it) in
``flash_lips/output/runpod/last_volume.json``. Inspect reminders with:

```bash
python -m scripts.deployment.remote_train volume-info
```

If that file is empty, copy the **Network Volume ID** from RunPod Dashboard >
**Storage** > **Network Volumes**.

#### Download checkpoints later (your monitoring PC was offline)

1. Spawn a **new** pod with the **same** network volume attached:

```bash
python -m scripts.deployment.remote_train launch ^
    --volume-id YOUR_NETWORK_VOLUME_ID ^
    --gpu "NVIDIA GeForce RTX 4090"
```

   The mount path must match what this repo expects: default **`/workspace`**
   (set ``RUNPOD_VOLUME_MOUNT_PATH`` if your template differs).

2. ``python -m scripts.deployment.remote_train download --character NAME``

GPU cost only resumes for that brief session — not while the pod is terminated.
The local ``output/runpod/active_pod.json`` reference is cleared when the pod is terminated;
checkpoints remain on the detached disk.

---

## Tips

### Resuming a disconnected session

If your local terminal closes mid-training, the pod keeps running until training
finishes or you stop it. With the default **`train`** behavior (GPU auto-stop),
the pod also terminates itself after training so you are not billed while away.

Reconnect (while the pod is still running) or use `volume-info` after auto-stop:

```bash
python -m scripts.deployment.remote_train status
python -m scripts.deployment.remote_train status-training
python -m scripts.deployment.remote_train logs
```

### Opening a shell on the pod

```bash
python -m scripts.deployment.remote_train shell
```

### Changing the default GPU or image

Set environment variables instead of repeating flags:
```bash
set RUNPOD_GPU_TYPE=NVIDIA RTX A6000
set RUNPOD_CLOUD_TYPE=COMMUNITY
set RUNPOD_VOLUME_GB=200
```

Or edit `scripts/deployment/config.py`.

### Uploading data without re-uploading code

After the first upload, use `--skip-data` to resend only the source code:
```bash
python -m scripts.deployment.remote_train upload --character my_character --skip-data
```

### Multiple runs / iterating on code

```bash
# Push updated code
python -m scripts.deployment.remote_train upload --character my_character --skip-data
# Restart training (previous checkpoints are auto-resumed by train_stage1.py)
python -m scripts.deployment.remote_train train --character my_character --config rtx_4090 ^
    --train-override training.epochs=200
```

### GPU choice guide

| Use case | Recommended GPU | Notes |
|---|---|---|
| Development / debugging | RTX 4090 (24 GB) | Best perf/price ratio |
| Full training run | RTX A6000 (48 GB) | More VRAM, larger batch |
| Fastest possible | A100 80 GB | ~3x faster than 4090, ~3x pricier |

---

## Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `RUNPOD_API_KEY` | -- | **Required.** Set in `.env` |
| `RUNPOD_GPU_TYPE` | `NVIDIA GeForce RTX 4090` | GPU type ID |
| `RUNPOD_CLOUD_TYPE` | `SECURE` | `SECURE` or `COMMUNITY` |
| `RUNPOD_DOCKER_IMAGE` | `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` | Docker image |
| `RUNPOD_VOLUME_GB` | `100` | Network volume size |
| `RUNPOD_VOLUME_MOUNT_PATH` | `/workspace` | Where the network volume binds on the pod (must match checkpoints path) |
| `RUNPOD_CONTAINER_DISK_GB` | `30` | Container disk size |
| `RUNPOD_SSH_KEY_PATH` | system default | Path to SSH private key |
| `RUNPOD_POD_READY_TIMEOUT` | `300` | Seconds to wait for pod startup |

---

## File Layout

```
scripts/deployment/
  config.py              # RunPod defaults and env-var overrides
  pod_manager.py         # RunPod API: create / poll / terminate pods
  ssh_client.py          # SSH command execution and runpodctl file transfer
  remote_train.py        # CLI entry point (all subcommands)

scripts/training/
  configs/
    base.yaml            # Full config schema with defaults
    rtx_4060_ti.yaml     # Local dev (8-16 GB VRAM)
    rtx_4090.yaml        # RunPod cloud (24 GB)
    rtx_5090.yaml        # RunPod cloud (32 GB)
    a6000.yaml           # RunPod cloud (48 GB)
    h100_sxm.yaml        # RunPod cloud (80 GB)
  train_config.py        # OmegaConf config loader (YAML + CLI merging)
  train_stage1.py        # Training entry point (consumes config)
```

---

## References

- [runpodctl](https://github.com/runpod/runpodctl) -- file transfer CLI (peer-to-peer via `send`/`receive`)
- [RunPod Python SDK](https://github.com/runpod/runpod-python) -- pod management API
- [RunPod dashboard](https://www.runpod.io/console/pods)
