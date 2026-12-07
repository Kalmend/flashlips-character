# DP-02: Training throughput on the T4 hosts: profile, speed up, use all four GPUs

| | |
|---|---|
| **Type** | Performance |
| **Depends on** | [DP-01](../DP-01-an-ec2-host-as-a-second-training-target/README.md) |
| **Related** | [BUG-18](../../../bugs/tickets/BUG-18-training-with-torch-compile-fails/README.md) (compile), [EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) and [EX-17](../../../experiments/tickets/EX-17-train-as-long-as-the-paper/README.md) (the long runs this pays for) |
| **Baseline** | `main` @ `ef8f068` plus DP-01 |
| **Estimate** | 1 day to profile and take the quick wins; 1-2 days for multi-GPU |
| **Status** | Done (2026-12-07), agent: profiled; loss read-back buffered, stored latents for cross samples, DDP and `ec2 train --gpus N`; 3.5× on one host's four T4s. Oliver (2026-12-07): follow the batch recommendation (accumulation 1 under DDP, and a learning-rate check of 1e-4 against 2e-4), set for whichever GPU DP-03 picks |

## Motivation

DP-01's smoke run measured about 1.8 s per step on one T4 (batch 4, no pre-computed latents, synthetic data). The earlier character had about 17k training frames. At that rate, 50 epochs at batch 4 is about 210k batches, or 2-4 days on one GPU, depending on whether a "step" was one batch or two. The trainer has no multi-GPU support, so one run uses one of a host's four T4s. The other three help only when other experiments run beside it. Nobody has measured where a step's time goes on this hardware.

**Example.** EX-02 (the baseline) trains Stage 1, Stage 1.5 and Stage 2 before any other experiment can compare against it. If Stage 1 alone takes three days on one GPU, everything else waits three days. If the step is 2× faster and spread over four GPUs, it waits less than half a day.

## What changes

1. **Measure throughput** in samples per second (warm-up and validation excluded) for Stage 1 on one T4:
   - for each strategy (self, cross, alternating);
   - with and without pre-computed latents;
   - for each batch size that fits in 16 GB;
   - with one run alone on a host, and with four at once.
2. **Find where the time goes:**
   - `torch.profiler` by module: VAE encodes, the VAE decode and the backprop through it, UNet, lips encoder, VGG19, the VGGFace identity network, optimizer, EMA;
   - `py-spy` on the main process and the DataLoader workers: time spent waiting on data, the per-step `.item()` synchronisations, logging.
3. **Quick wins that do not change what is trained:**
   - data loading settings;
   - fewer synchronisations;
   - cuDNN autotuning and memory layout;
   - pre-computed latents wherever the frame is fixed. A cross sample encodes B with its mouth blanked on every step (`training_strategy.py:362-364`). That may be the same latent `precompute_latents` already stores for B; check that the masks match.

   A larger batch changes training (and possibly the learning rate). It is recorded as a config choice, not slipped in.
4. **Multi-GPU (DDP) for one run** across a host's four GPUs:
   - `torchrun`, a distributed sampler;
   - logging, checkpoints, EMA and validation on rank 0;
   - `ec2 train --gpus N`, with the GPU locks taken for all N.

## Out of scope

- Changes to the losses, the architecture or the data. Results must stay the same.

## What was done (2026-12-07, agent)

All numbers are from Trainer-2 (4× T4), the synthetic smoke character (`synth_smoke`: 192 training and 24 validation frames at 256²), `--config t4` (batch 4, accumulation 2, fp16 autocast, 6 workers), one run per GPU unless stated. Throughput is samples/s over 40-60 timed micro-batches after 8-10 untimed ones, validation and checkpoints excluded, measured with `scripts/tools/profile_training.py`, which runs the trainer's own `train_epoch` (see the deployment README). Strategy "self" is `self_recon` (reference-mouth blur on 80% of batches), "alternating" alternates self and cross 1:1. Cross alone is not a trainer strategy; its cost shows in alternating.

### Throughput, before and after

| Strategy | Latents | Batch / GPU | Before (samples/s) | After (samples/s) |
|---|---|---|---|---|
| self | yes | 4 | 3.07 (1.30 s per micro-batch; 11.0 GB peak) | 3.16 (1.27 s; 11.0 GB) |
| self | no | 4 | 2.32 | 2.28 |
| alternating | yes | 4 | 2.96 | 3.01 (VAE encode 129 ms per micro-batch instead of 180) |
| alternating | no | 4 | 2.28 | 2.32 |
| self | yes | 2 | | 2.73 (0.73 s; 7.7 GB) |
| self | yes | 5 | 3.15 (12.6 GB peak) | |
| self | yes | 6, 8 | out of memory (14.6 GB usable) | |
| self, four runs at once (one per GPU) | yes | 4 | 3.05, 3.11, 2.95, 3.07 | |
| self, **one run on 4 GPUs (DDP)** | yes | 4 | | **10.95** in total (3.5× the 1-GPU run at the same effective batch; 1.43 s per micro-batch on each GPU) |

On one GPU, before and after differ by about as much as identical runs do (2.95 to 3.11 for four copies of the same run). The one measurable change is in alternating with latents: its cross samples no longer re-encode the masked reference when it is unflipped, so the VAE encodes take 51 ms less GPU time per micro-batch (3.5%); the step itself got only 1.7% faster (1.351 to 1.328 s), within noise. The buffered loss read-back makes no measurable difference: the sync in `losses.py:388` still stops the CPU every micro-batch, and the GPU is full anyway. The large gain is DDP, last row: 3.5-3.6× on four GPUs (about 90% of linear); three GPUs gave 8.35 samples/s (2.7×).

Tried and not kept: `cudnn.benchmark` (3.13 samples/s, within run-to-run noise, 13.4 GB peak instead of 11.0) and `channels_last` (2.30 samples/s, 25% slower). Data loading needs nothing: the main process waits on data for under 1% of a step (0.01-0.02% in the profiles, 0.5% of `py-spy` samples) and the workers are mostly idle.

### Where the time goes

GPU time per micro-batch (self, latents, batch 4), `torch.profiler`, each kernel attributed to the innermost labelled range:

| Part | ms | Share |
|---|---|---|
| VAE decode, forward (fp32) | 474 | 35% |
| VAE decoder, backward (fp32) | 446 | 33% |
| VAE encode (the blurred reference, fp32) | 173 | 13% |
| UNet forward / backward | 77 / 84 | 12% |
| VGG19 forward / backward | 33 / 17 | 4% |
| FaceNet (identity) forward / backward | 12 / 5.5 | 1% |
| Optimizer step / grad unscale and clip / EMA | 23 / 8 / 8 | 3% |
| Colour jitter, blur, lips encoder, the rest | 6 | <1% |
| Total | 1,367 | (wall time 1,297 ms; the ranges overlap slightly) |

Without pre-computed latents the encodes take 598 ms (33%) of 1,827 ms. `nvidia-smi dmon`: 95-100% SM use throughout. The step is GPU-bound, and two thirds of it is the frozen VAE decoder in fp32.

CPU side (`py-spy`, main thread): 41% in backward, 34% waiting at the GPU synchronisation in `losses.py:388` (`if lips_support >= threshold`, a Python branch on a GPU value), 3% in the per-micro-batch `.item()` of the logged losses, 2% in `scaler.step`, 0.5% waiting for data. The waits are the CPU idling while the GPU computes; removing them gains little because the GPU is already full.

**What the latents save:** with `precompute_latents`, self goes from 2.32 to 3.07 samples/s (-25% time per micro-batch) and alternating from 2.28 to 2.96 (-23%).

### Changes (training unchanged)

- **Loss read-back every `logging.interval` micro-batches** (`base.yaml`, default 20; `stage1_trainer.py`). The losses stay on the GPU and are copied back in one transfer per interval instead of a `.item()` per loss per micro-batch. TensorBoard still gets every micro-batch's losses at the same global steps; NaN/inf reporting is unchanged. New scalar `perf/samples_per_s`. The sync in `losses.py:388` remains (losses are out of scope), so the gain is small.
- **Stored latents for cross samples.** A cross sample encodes the reference with its mouth zeroed. The stored `latents_masked.npy` row of that frame is the same latent: on the synthetic frames the dataset's mask equals the one `precompute_latents` used, and the stored rows match a fresh encode to max |Δz| 0.0010 (mean relative 1.7e-4, fp16 storage). That holds only for unflipped samples: for a flipped one the flipped stored latent is off by a mean relative 0.66 (BUG-03), so the dataset marks it inexact (`z_reference_masked_exact`) and `encode_where_inexact` encodes only those rows.
- **DistributedDataParallel** (`train_stage1.py`, `stage1_trainer.py`): `torchrun` (`python -m torch.distributed.run --standalone --nproc_per_node N`), a `DistributedSampler` (reshuffled each epoch), gradients averaged across ranks at each optimizer step (no all-reduce on the accumulation micro-batches), loss values averaged across ranks at each read-back. Rank 0 alone validates, logs, keeps the EMA weights and writes the checkpoints, which are the plain modules' (they load with the existing loaders; checked on the host). Seeds: `run.seed + rank` (DDP starts every rank from rank 0's weights), and the dataset's reference and flip draws are seeded `42 + rank`. `run.seed` is now applied (`seed_everything`); before, the config's seed was not used.
- **`ec2 train --gpus N`**: runs the trainer under `torchrun` with one process per GPU; the launcher takes all N GPU locks or none (`--gpu auto` takes the first N free, `--gpu 0,1,2,3` names them); `status` shows `gpus 0,1,2,3`.
- **`scripts/tools/profile_training.py`** rewritten to time and profile the trainer's own step (above).

**Tests:** `test_stage1_trainer.py` (buffered logging gives the same TensorBoard values as a read-back every step, with one read-back per interval; the dataset's stored masked-reference latent and its flag; two gloo ranks end with the parameters, EMA and logged losses of one process at the same effective batch, and rank 0 alone validates, logs and saves), `test_training_strategy.py` (`encode_where_inexact`, cross and alternating use the stored latents), `test_ec2_deployment.py` (`--gpus`, the torchrun command, the GPU spec, multi-GPU status). The gloo tests skip on Windows, whose torch 2.9.1 wheel has no gloo transport ("makeDeviceForHostname(): unsupported gloo device"); they pass on the host's Linux venv (48 passed, run as an `ec2 job`).

**Same loss curve.** Two runs of the baseline code with the same seed (the baseline plus `seed_everything` alone; `dp02-ref-a`, `dp02-ref-b`, self with latents, 8 epochs, 384 micro-batches) are bit-identical for 14 micro-batches and then drift apart (the GPU kernels are not deterministic): 24-step means of `train/total` differ by up to 10%, `val/total` by up to 12% in an epoch. The new code with the same seed (`dp02-new-a`) is bit-identical to `dp02-ref-a` for 16 micro-batches and then stays closer to it than `dp02-ref-b` does (24-step means up to 7.6%; median per-step difference 1.8% against 4.0%); final `val/total` 152.8 against 150.1 (ref-b: 157.3).

### One run on four GPUs

`ec2 train trainer-2 --run dp02-ddp4 --gpus 4 -- --config t4 run.character=synth_smoke training.epochs=16`: batch 4 per GPU, accumulation 2, effective batch 32, 12 micro-batches per rank and 6 optimizer steps per epoch. Compared with `dp02-single-acc8`, one GPU at the same effective batch (accumulation 8, also 6 optimizer steps per epoch), same seed, 16 epochs.

**Speed:** 10.95 samples/s in training (epoch time without validation and checkpoints; the same in `perf/samples_per_s`) against 3.12 for the 1-GPU run: **3.5×** (3.6× against the accumulation-2 run, 3.05). Each GPU takes 1.43 s per micro-batch instead of 1.27-1.30 s alone; the difference is most likely the all-reduce of 0.73 GB of fp32 gradients per optimizer step over PCIe (no NVLink on a g4dn). The 3-GPU smoke run gave 8.35 samples/s (2.7×). Wall time for the 16 epochs, with validation and checkpoints: 742 s against 1,830 s.

**Loss curve:** the two runs cannot be bit-identical (each rank draws its own augmentations), so they are compared with the noise between identical runs (`dp02-ref-a` and `dp02-ref-b`: 24-step means of `train/total` up to 10% apart, `val/total` up to 12%, and ref-b above ref-a in every epoch). With the 1-GPU values averaged over the 4 micro-batches that hold the same number of samples as one DDP step, 12-point means of `train/total` differ by a median 4.5% (max 12%); `val/total` by a median 5.5% (max 17%, in epoch 0: 285.8 against 245.2). From epoch 4 on, the DDP run is a few percent lower in every epoch (final `val/total` 165.9 against 174.6, train 165.6 against 167.4), which is the size of the persistent offset between the two identical runs. The curves match within run-to-run noise. A longer pair on real data would tighten this.

**Checks on the host:** the DDP run's checkpoints (and the 3-GPU smoke run's) load with `load_visual_editor` and `load_flashlips_encoder` (strict state-dict loads); only rank 0 wrote files and TensorBoard events; the launcher refused another run on a held GPU (`GPU_BUSY`) and on `auto` with all four held (`NO_FREE_GPU`); `status` showed the run on `gpus 0,1,2,3`.

**Alternating, before and after** (the stored masked-reference latents change the cross samples' inputs by fp16 storage error): `dp02-alt-old` (the baseline plus `seed_everything`) and `dp02-alt-new`, 8 epochs, same seed, `training.strategy=alternating`. They first differ at micro-batch 1, the first cross sample, as expected, then stay within the noise of identical runs: 24-step means of `train/total` differ by at most 5.9% (median per-step 1.2%), `val/total` by at most 7.4% (epoch 0), final 123.7 against 123.4.

### The SDXL VAE in fp16 (input for [EX-20](../../../experiments/tickets/EX-20-an-fp16-vae/README.md))

Batch 4 at 256², the synthetic frames, one T4, mean of 10 after 3 warm-up calls (`decode fwd+bwd` backpropagates to the latent with frozen weights, as in training). Weights cached under `EC2_REMOTE_ROOT/cache/huggingface`.

| VAE | Encode (ms) | Decode fwd (ms) | Decode fwd+bwd (ms) | Peak memory | Finite | Round-trip PSNR |
|---|---|---|---|---|---|---|
| `stabilityai/sdxl-vae`, fp32 (current) | 195.8 | 493.7 | 945.4 | 6.40 GB | yes | 34.36 dB |
| `madebyollin/sdxl-vae-fp16-fix`, fp16 | 81.2 (2.4×) | 223.1 (2.2×) | 367.0 (2.6×) | 3.22 GB | yes | 34.39 dB |
| `stabilityai/sdxl-vae`, fp16 | 81.1 | 208.6 | 361.1 | 3.22 GB | **NaN** | - |

The fp16-fix decode differs from the fp32 decode by 46.3 dB PSNR (each from its own encoder's latents). The original SDXL VAE gives NaN in fp16 on these frames, which is why `visual_editor.py` runs it in fp32. With the fp16-fix VAE, the VAE share of a self step (about 1,090 ms) would drop to about 440 ms, so a step would take about 0.65 s instead of 1.30 s: about 2× (an estimate; speed only, the trainer and the default VAE are unchanged).

### Larger batches

Batch 5 is the largest that fits (12.6 GB) and gives 3.15 samples/s, 2.6% more than batch 4: the step is GPU-bound, so a larger batch buys almost nothing on a T4, and 12.6 GB leaves little headroom. Batch 2 gives 2.73 samples/s (11% less than batch 4, 7.7 GB).

Recommendation (`t4.yaml` is unchanged): keep batch 4 per GPU and get speed from more GPUs. A 4-GPU run cannot keep the t4 config's effective batch of 8 at batch 4 per GPU: its smallest is 16 (accumulation 1), and 32 with the config's accumulation 2. Batch 2 per GPU with accumulation 1 would keep 8, but each GPU then runs at 2.73 instead of about 3.1 samples/s, the gradients are all-reduced on every micro-batch instead of every other one, and the mouth-crop CNN's BatchNorm normalises over 2 samples instead of 4. So a 4-GPU run changes training either way. The choice is a config decision for an experiment. Suggested: batch 4, accumulation 1 (effective 16), comparing the current learning rate 1e-4 with a linearly scaled 2e-4.

### 50 epochs of Stage 1 on one host

About 17k training frames (the earlier character's size; scale linearly for RS-04's real count), so 850k samples. Validation is assumed to be 10% of the frames, about 2.1k, at the measured 4.5 frames/s, which is about 8 minutes per epoch. Strategy self with pre-computed latents, batch 4 per GPU.

| Setup | Training steps | Validation (rank 0) | Checkpoints | Total |
|---|---|---|---|---|
| One GPU (3.1 samples/s) | 76 h | 6.5 h | under 1 h | **about 83 h (3.5 days)** |
| One run on 4 GPUs, DDP (10.95 samples/s) | 22 h | 6.5 h (the other ranks wait) | under 1 h | **about 29 h** |
| DDP with validation sharded across ranks, or every 4th epoch (not implemented) | 22 h | about 1.6 h | under 1 h | about 24 h |
| DDP with the fp16-fix VAE ([EX-20](../../../experiments/tickets/EX-20-an-fp16-vae/README.md), not adopted; estimated 2×) | 11 h | about 3.5 h | under 1 h | about 15 h |

Alternating is about 5% slower than self, and without pre-computed latents the training steps take 32-39% longer. Four separate 1-GPU runs side by side each take the one-GPU time.

### Suspected bugs and costs found (not fixed)

- `losses.py:388`: `if lips_support >= VISUAL_EDITOR_CONFIG.LIPS_MASK_THRESHOLD` branches in Python on a GPU value, a device synchronisation on every micro-batch (34% of the main thread's time is spent waiting there). The values would be the same with a `torch.where`. Left alone: losses are out of scope, and the GPU is full anyway.
- `flashlips_encoder.py:218-221` (`_extract_mouth_crop`): a `torch.where` and four `.item()` per sample, about 20 synchronisations per micro-batch at the start of the forward pass. Small for the same reason; architecture is out of scope.
- `stage1_trainer.py` `save_checkpoint`: the full AdamW state (both modules, 1.46 GB) is written into both `lips_encoder_*.pt` and `visual_editor_*.pt`, so a 1 MB lips encoder makes a 1.46 GB file and every save writes 4.4 GB. Saving "best" takes 30-45 s on the host whenever validation improves (up to about 3 minutes while four runs save at once: the disk is the limit), and with fewer than 20 epochs `save_interval = epochs // 10` is 1, so "latest" is rewritten every epoch. In a DDP run the other ranks wait meanwhile.
- Validation runs on rank 0 alone while the other ranks wait. On the synthetic set that is 5 s per epoch; on about 2k validation frames it would be about 7 minutes per epoch, a fifth of a 4-GPU epoch (see the estimate). Sharding validation across ranks, or validating every few epochs, would recover most of it.
- [BUG-19](../../../bugs/tickets/BUG-19-dataloader-workers-draw-the-same-references-and-flips/README.md) and DDP: DDP works without fixing it. Each rank's dataset is seeded `42 + rank`, so the ranks do not repeat each other's reference and flip draws (with one seed, all four ranks would draw the same sequences); within a rank the workers still share a sequence, as on one GPU.
- [BUG-03](../../../bugs/tickets/BUG-03-the-flip-augmentation-is-wrong-for-latents-and-blendshapes/README.md) is large on the synthetic frames: the flipped stored latent of the masked reference differs from the latent of the flipped image by a mean relative 0.66. The cross-sample change above avoids it for that one latent; the target and reference latents of flipped samples are still flipped stored latents.
- `test_visual_editor.py:427` and `:538` (`slow`, skipped by default) import `LipsEncoder`, which `flash_lips.scripts.models` no longer exports; they fail when run with `--slow`.

## Done when

- [x] The throughput table and the time breakdown are recorded here, before and after.
- [x] Each optimisation has a test. A fixed-seed run of a few hundred steps gives the same loss curve as before, within fp16 noise.
- [x] A 4-GPU run's loss curve matches a 1-GPU run at the same effective batch, and its speed-up is recorded.
- [x] The time for a 50-epoch Stage 1 run on the RS-04 data is estimated for one host (for about 17k training frames; scale with the real count).
