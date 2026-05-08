# Deployment — flash_lips

All remote operations go through `remote_train.py`. Local training uses `train_stage1.py` directly.

---

## One-time Setup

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
    training.strategy=alternate
```

Available `--config` profiles: `rtx_4060_ti`, `rtx_4090`, `rtx_5090`, `h100_sxm`, `a6000`.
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
# a6000 hardware config, 50 epochs, alternate strategy
.venv\Scripts\python.exe -m scripts.deployment.remote_train train `
    --character my_char `
    --config a6000 `
    --train-override training.epochs=50 `
    --train-override training.strategy=alternate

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

These can be set in `flash_lips/.env` or in the shell:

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
  scripts/deployment/
    config.py                   # All defaults and path constants
    pod_manager.py              # RunPod API calls (launch, terminate, status)
    ssh_client.py               # SSH and SCP helpers
    remote_train.py             # CLI entry point (this document's subject)
```
