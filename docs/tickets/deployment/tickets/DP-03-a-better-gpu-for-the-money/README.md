# DP-03: A better GPU for the money: benchmark the L40S and RTX PRO 6000 on Trainer-2

| | |
|---|---|
| **Type** | Performance (hardware choice) |
| **Depends on** | [DP-02](../DP-02-training-throughput-on-the-t4-hosts/README.md) (its profiling script and T4 numbers, processed first) |
| **Related** | [EX-20](../../../experiments/tickets/EX-20-an-fp16-vae/README.md) (the VAE's precision) |
| **Baseline** | `dev` @ `c15d78d` |
| **Estimate** | Half a day, and a few dollars of instance time |
| **Status** | Done (2026-12-07). Oliver chose the L40S on g6e.2xlarge for **both** trainers (waiting for capacity when needed is acceptable to him) and adopted `l40s.yaml`, with validation every N epochs added before EX-02. g7e.2xlarge not measured: no capacity in us-east-1b |

## Motivation

On a T4, 67% of a Stage 1 step is the SDXL VAE decoder running in fp32 (DP-02). The T4 is a Turing card with no tensor-core path for fp32. Ampere and newer GPUs run fp32 convolutions on tensor cores through TF32, which PyTorch's cuDNN enables by default. They also support bf16, whose range does not overflow where fp16 does in the SDXL VAE. So the step that is slowest on a T4 should gain the most on a newer card. Third-party trackers list these us-east-1 on-demand prices:

| Instance | GPU | Price/h |
|---|---|---|
| g4dn.12xlarge (current) | 4× T4 16 GB | ~$3.91 |
| g6e.xlarge | 1× L40S 48 GB | ~$1.86 |
| g7e.2xlarge | 1× RTX PRO 6000 Blackwell 96 GB | ~$3.36 |

Check them in the console before deciding.

**Example.** If one L40S trains faster than the whole 4× T4 host, a 50-epoch Stage 1 run costs a fraction of its ~$80 on the T4 host. It also needs no multi-GPU code, and 48 GB fit batch 24 as in the original runs.

## What changes

1. With Trainer-2 stopped, change its instance type to g6e.xlarge (`modify_instance_attribute`). The disk, setup and data stay. Its driver, 580 with open kernel modules, supports Ada and Blackwell. Add the command to `ec2` (e.g. `ec2 set-type <host> <type>`, refused unless the host is stopped).
2. Start it and run `ec2 setup`, then DP-02's profiling script with the same character and settings:
   - samples/s, at batch 4 and at the largest batch that fits;
   - the time breakdown;
   - data-loader wait (a 4-vCPU size may starve the loader; if it does, try the 2xlarge).
3. The same on g7e.2xlarge.
4. Pick the type with the lowest cost per 50-epoch run. Keep it on Trainer-2, or switch back to g4dn.12xlarge.
5. **Set the training config for the chosen type** (Oliver, 2026-12-07): a config like `t4.yaml` with the per-GPU batch, accumulation and effective batch, following DP-02's recommendation (accumulation 1 under DDP). The learning rate for that effective batch is checked in [EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) step 2.

## Out of scope

- Launching new instances; spot instances (resume is broken: [BUG-10](../../../bugs/tickets/BUG-10-resume-restarts-the-learning-rate-schedule/README.md)); providers other than AWS.
- Changing numerics. bf16 for the VAE belongs to [EX-20](../../../experiments/tickets/EX-20-an-fp16-vae/README.md).

## What was done (2026-12-07, agent)

Every number below comes from host runs of `dev` @ `c15d78d`: the code snapshot `ec2` pushed for each run is that commit, with no working-tree changes (the runs were launched from a clean worktree). The training code is the same as in DP-02's runs. Settings as in DP-02: the synthetic character `synth_smoke` (192 training frames at 256²), `--config t4` (accumulation 2, fp16 autocast with a GradScaler, 6 DataLoader workers), strategy self with pre-computed latents, `scripts/tools/profile_training.py` with 40 timed micro-batches after 8 untimed ones. Only `training.batch_size` changes, and in one pair of runs `dataloader.num_workers`. Memory is in GiB (2³⁰ bytes, what the profiler prints as "GB").

### Tooling and software

- **`ec2 set-type <host> <type>`** (`scripts/deployment/`): refuses unless the host is stopped, checks that the type is offered in the host's availability zone, prints the vCPU change against the G and VT on-demand quota (read from Service Quotas, with the other G and VT instances running), then changes the type. `status` shows each host's type; `setup` checks that the venv's torch has kernels for the GPU and prints its TF32 defaults; `start` explains `InsufficientInstanceCapacity`.
- **Driver:** 580.159.03 with the open kernel modules, unchanged, works on the L40S. The RTX PRO 6000 could not be started (below), so the driver is untested on it.
- **PyTorch:** the cu126 build of torch 2.9.1 has kernels for sm_50 to sm_90: it runs on the T4 and the L40S (sm_89 runs the sm_86 kernels), not on the RTX PRO 6000 Blackwell (sm_120). A second venv, `EC2_REMOTE_ROOT/venv-cu128`, holds `c15d78d`'s `requirements.txt` with torch 2.9.1+cu128, torchvision 0.24.1+cu128 and torchaudio 2.9.1+cu128 from PyTorch's cu128 index (cuDNN 9.10.2.21, the same as the cu126 venv; the other packages are the same versions, except a newer patch release of `httpcore2` and `httpx2`, and no `py-spy`). Its arch list is sm_70 to sm_120, so it covers all three GPUs. On a T4 it runs at the same speed as cu126: 3.17 against 3.13 samples/s, side by side on two GPUs of the host (DP-02: 3.07 to 3.16), with the same breakdown within 2%. The L40S numbers come from this venv. `requirements.cuda.txt` has since moved to cu128 (SU-02), so the shared venv serves every type.
- **`ec2 setup` on the g6e.2xlarge** (from `dev` @ `03df780`, with SU-02's cu128 requirements): the driver works unchanged; the shared venv was rebuilt as torch 2.9.1+cu128 in seconds from the uv cache; torch sees one NVIDIA L40S (compute capability 8.9), built for sm_70 to sm_120; SU-02's preprocessing checks (audio, MediaPipe, InsightFace on CUDA) pass. `venv-cu128` is no longer needed and can be deleted.
- **TF32:** on for cuDNN convolutions (`cudnn.allow_tf32=True`, `cudnn.conv.fp32_precision=tf32`, torch's default), off for matmul (`cuda.matmul.allow_tf32=False`). Checked on the host after importing the trainer: nothing in the code or the libraries it imports changes them. So the VAE's fp32 convolutions run on tensor cores in TF32 on the L40S; its attention matmuls stay in IEEE fp32.
- **Prices:** the AWS Price List API is denied for the account's role (`pricing:GetProducts` is not allowed), so the prices below are the third-party ones from the motivation, not checked; g6e.2xlarge's (~$2.24/h) is a third-party figure too.

### Capacity

Changing the type worked at once; starting did not. From 16:02 to 16:18 local time, `start` failed with `InsufficientInstanceCapacity` for g6e.xlarge, g7e.2xlarge and g6e.2xlarge in us-east-1b, tried in turn once a minute for ten rounds; g6e.2xlarge started on the tenth. A second attempt, after the L40S runs, tried g7e.2xlarge once a minute from 16:35 to 16:51 (15 tries), with g6e.2xlarge and g6e.xlarge as fallbacks from 16:50: each failed once, and g6e.2xlarge started at 16:52. In about 40 minutes of trying, g7e.2xlarge never started (25 tries), nor did g6e.xlarge (11 tries); g6e.2xlarge started at its 10th and its 12th try. The instance cannot move to another zone without being relaunched (out of scope). This matters for the choice: the idle watchdog stops an idle host after a day, and the next `start` of a scarce type can fail the same way; `set-type` back to another type is then the way out (it needs an AWS login).

### Throughput

| GPU (instance, vCPUs) | venv | Batch | samples/s | s per micro-batch | Peak memory, allocated / reserved | DataLoader wait |
|---|---|---|---|---|---|---|
| T4 (g4dn.12xlarge, 48), DP-02 | cu126 | 4 | 3.07 to 3.16 | 1.27 to 1.30 | 11.0 GiB | under 0.1% |
| T4, today | cu126 | 4 | 3.13 | 1.276 | 10.9 / 11.2 GiB | 0.01% |
| T4, today | cu128 | 4 | 3.17 | 1.261 | 10.9 / 11.2 GiB | 0.01% |
| 4× T4, one DDP run (DP-02) | cu126 | 4 per GPU | 10.95 in total | 1.43 per GPU | | |
| L40S (g6e.2xlarge, 8) | cu128 | 4 | 17.59 | 0.227 | 10.9 / 11.2 GiB | 0.05% |
| L40S (g6e.2xlarge, 8) | cu128 | 8 | 20.13 | 0.397 | 17.6 / 19.0 GiB | 0.03% |
| L40S (g6e.2xlarge, 8) | cu128 | 16 | **21.86** | 0.732 | 30.8 / 35.5 GiB | 0.02% |
| L40S (g6e.2xlarge, 8) | cu128 | 24 | out of memory (44.4 GiB usable) | | | |
| L40S, 4 vCPUs as on g6e.xlarge, 6 workers | cu128 | 16 | 21.90 | 0.731 | 30.8 / 35.5 GiB | 0.02% |
| L40S, 4 vCPUs as on g6e.xlarge, 3 workers | cu128 | 16 | 21.86 | 0.732 | 30.8 / 35.5 GiB | 0.02% |
| RTX PRO 6000 Blackwell (g7e.2xlarge, 8) | | | not measured: no capacity (above) | | | |
One L40S at batch 4 is 5.6× one T4 and 1.6× the whole 4-GPU host; at batch 16 it is 7× one T4 and 2× the 4-GPU host. Batch 24 does not fit in the L40S's 48 GB (the motivation expected it to). g6e.xlarge had no capacity, so its 4 vCPUs were emulated on the g6e.2xlarge with the same CPU (AMD EPYC 7R13): `taskset -c 0,1,4,5`, two cores with both of their threads, as a g6e.xlarge has. The loader keeps up even with 3 workers on 4 vCPUs. On the real dataset the frames may cost more to load than the synthetic ones; DP-02 saw the workers mostly idle at 3 samples/s, and at 22 samples/s they still wait for the GPU here.

### Where the time goes

GPU kernel time per micro-batch, ms (`torch.profiler`, 8 micro-batches, each kernel counted in the innermost labelled range as in DP-02):

| Part | T4, batch 4 (cu128) | L40S, batch 4 | L40S, batch 16 |
|---|---|---|---|
| VAE encode (fp32) | 196 | 25 | 103 |
| VAE decode, forward (fp32) | 473 | 52 | 233 |
| VAE decoder, backward (fp32) | 439 | 60 | 264 |
| UNet forward + backward | 165 | 21 | 61 |
| VGG19 forward + backward | 50 | 8 | 40 |
| FaceNet forward + backward | 17 | 7 | 9 |
| Optimizer, grad unscale and clip, EMA | 39 | 10 | 16 |
| Colour jitter, blur, lips encoder, the rest | 7 | 3 | 9 |
| Total | 1,385 (80% VAE) | 186 (74% VAE) | 734 (82% VAE) |
| Kernel time / wall time | 110% | 82% | 100% |
The VAE decoder runs 8 to 9× faster on the L40S than on a T4 (TF32 convolutions), the whole step 7.5×. At batch 4 the L40S is idle for 18% of the step: the per-micro-batch CPU work (Python, kernel launches, the synchronisations DP-02 found in `losses.py:388` and `_extract_mouth_crop`) no longer hides behind GPU work. A larger batch spreads it: at batch 16 the GPU is busy all the time, and the VAE is 82% of it. The fp16-fix VAE ([EX-20](../../../experiments/tickets/EX-20-an-fp16-vae/README.md)) would still cut most of the step on these cards.

### Cost of a 50-epoch Stage 1 run

DP-02's assumptions: about 17k training frames, so 850k samples; validation 6.5 h on one T4 (2.1k frames per epoch), here scaled by each GPU's training speed against one T4 (3.1 samples/s), except on the 4-GPU host, where rank 0 validates alone; checkpoints about 0.5 h. Prices are the third-party ones (see above).

| Setup | samples/s | $/h | Training | Validation | Total | Cost per run |
|---|---|---|---|---|---|---|
| g4dn.12xlarge, one run on one T4, host to itself | 3.1 | 3.91 | 76 h | 6.5 h | 83 h | $325 |
| g4dn.12xlarge, one T4, four runs sharing the host | 3.1 | 0.98 per run | 76 h | 6.5 h | 83 h | $81 |
| g4dn.12xlarge, one run on 4× T4 (DDP) | 10.95 | 3.91 | 22 h | 6.5 h | 29 h | $112 |
| g6e.xlarge (L40S, 4 vCPUs), batch 16 | 21.9 | 1.86 | 10.8 h | 0.9 h | 12 h | **$23** |
| g6e.2xlarge (L40S, 8 vCPUs), batch 16 | 21.9 | 2.24 | 10.8 h | 0.9 h | 12 h | $27 |
| g6e.xlarge, batch 4 (the T4 config's batch) | 17.6 | 1.86 | 13.4 h | 1.1 h | 15 h | $28 |
| g7e.2xlarge (RTX PRO 6000) | not measured | 3.36 | | | | under g6e.xlarge's only at over 1.8× an L40S's speed (about 40 samples/s) |
The `l40s` config below uses accumulation 1, so the optimizer, gradient clipping and EMA run on every micro-batch instead of every other: about 8 ms more per micro-batch at batch 16 by the breakdown, 1%.

### Choice and quota

The lowest measured cost per run is **g6e.xlarge: about $23 and 12 h** per 50-epoch run, against $112 and 29 h for one DDP run on the 4-GPU T4 host, or $81 and 83 h for one T4 of four runs sharing it. The L40S also needs no multi-GPU code, and its 4 vCPUs are enough (above). g6e.2xlarge runs at the same speed for $0.38/h more ($27 per run). The RTX PRO 6000 is not measured.

But g6e.xlarge never had capacity in us-east-1b today, and g6e.2xlarge started at 2 of 12 tries. Trainer-2 is left running as **g6e.2xlarge**, the type that started, until Oliver picks: g6e.xlarge (cheapest, scarce today), g6e.2xlarge (ran), another try for g7e.2xlarge, or g4dn.12xlarge (back to the T4s). Quota: g6e.2xlarge uses 8 vCPUs of the 96 for G and VT instances (56 with Trainer-1's 48); g6e.xlarge would use 4 (52), g7e.2xlarge 8 (56).

A scarce type has a cost the table does not show: when the idle watchdog stops the host, the next `start` may fail for a while. The way out is `set-type` to a type with capacity, with an AWS login.

### Training config

`scripts/training/configs/l40s.yaml` (drafted, for Oliver to commit): batch 16 per GPU, accumulation 1, effective batch 16, as DP-02 recommends (the same effective batch as a 4-GPU T4 run at batch 4 per GPU); fp16 autocast as on the T4; 3 DataLoader workers (enough on 4 vCPUs, above); the learning rate stays at the base 1e-4, and EX-02 step 2 compares it with 2e-4. Peak memory at batch 16 is 30.8 GiB allocated and 35.5 GiB reserved of 44.4 GiB, so about 9 GiB of headroom; batch 24 runs out of memory. The gain per doubling is small by batch 16: 17.6, 20.1 and 21.9 samples/s at batch 4, 8 and 16. No config for the RTX PRO 6000, which was not measured.

## Done when

- [x] A table of samples/s, $/h and cost per 50-epoch run for the T4 host, g6e and g7e is recorded here. (The T4 host and the L40S are; g7e is not measured: no capacity.)
- [x] Trainer-2's type is chosen and recorded, along with the quota it uses. g6e.2xlarge for both trainers (Oliver, 2026-12-07): 8 vCPUs each, 16 of the 96-vCPU G/VT quota. Trainer-1 changes after its current job.
- [x] A training config for that type is committed: `l40s.yaml` (batch 16, accumulation 1), adopted by Oliver.

If the 8 vCPUs limit CPU-heavy work (decoding and face extraction for the 387 addresses), a host can move to a larger g6e size with the same single L40S and more CPUs (g6e.4xlarge: 16 vCPUs; g6e.8xlarge: 32) for that job, with `ec2 set-type` (Oliver, 2026-12-07).
