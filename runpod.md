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
    --epochs 100 ^
    --gpu "NVIDIA GeForce RTX 4090" ^
    --stop-after
```

This command:
1. Launches a GPU pod on RunPod
2. Waits for it to be ready
3. Uploads source code + character data (via `runpodctl send/receive`)
4. Installs dependencies (PyTorch CUDA build)
5. Starts training in the background
6. Streams training logs to your terminal
7. Downloads the resulting checkpoints
8. Terminates the pod (because `--stop-after` was set)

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
- The pod ID is saved to `.runpod_pod.json` so all subsequent commands find it automatically.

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

```bash
python -m scripts.deployment.remote_train train ^
    --character my_character ^
    --epochs 100 ^
    --batch-size 4 ^
    --grad-accum 2 ^
    --compile ^
    --strategy alternate
```

Training runs in the background on the pod via `nohup`. Logs are written to
`/workspace/flash_lips/training.log`.

**All `train_stage1.py` flags are supported:**

| Flag | Default | Description |
|---|---|---|
| `--character` | required | Character name |
| `--epochs` | 100 | Number of epochs |
| `--batch-size` | 4 | Per-GPU batch size |
| `--grad-accum` | 2 | Gradient accumulation steps (effective batch = batch x accum) |
| `--lr` | 1e-4 | Learning rate |
| `--compile` / `--no-compile` | on | `torch.compile` -- recommended on Linux pods |
| `--gradient-checkpointing` | off | Trades compute for VRAM |
| `--strategy` | from config | `self_only`, `alternate`, or `cross_only` |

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

### Step 8 -- Terminate the pod

```bash
python -m scripts.deployment.remote_train stop
# Asks for confirmation; use --yes to skip
python -m scripts.deployment.remote_train stop --yes
```

**Important:** RunPod charges by the hour. Always terminate the pod when training is done.
The `.runpod_pod.json` state file is deleted automatically on termination.

---

## Tips

### Resuming a disconnected session

If your local terminal closes mid-training, the pod keeps running.
Reconnect and check status with:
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
python -m scripts.deployment.remote_train train --character my_character --epochs 200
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
| `RUNPOD_CONTAINER_DISK_GB` | `30` | Container disk size |
| `RUNPOD_SSH_KEY_PATH` | system default | Path to SSH private key |
| `RUNPOD_POD_READY_TIMEOUT` | `300` | Seconds to wait for pod startup |

---

## File Layout

```
scripts/deployment/
  config.py          # All default values and env-var overrides
  pod_manager.py     # RunPod API: create / poll / terminate pods
  ssh_client.py      # SSH command execution and runpodctl file transfer
  remote_train.py    # CLI entry point (all subcommands)
```

---

## References

- [runpodctl](https://github.com/runpod/runpodctl) -- file transfer CLI (peer-to-peer via `send`/`receive`)
- [RunPod Python SDK](https://github.com/runpod/runpod-python) -- pod management API
- [RunPod dashboard](https://www.runpod.io/console/pods)
