# Training speed: where the time goes and how to measure it

As of 2026-12-15, `dev`.

This page is for someone who wants a Stage 1 run to go faster, or wants to know why it is slow.
Quality comes before speed in this project ([DECISIONS.md](../tickets/research/DECISIONS.md),
D6): a change that makes training faster is adopted only if it does not change the results, or
if a run shows they are as good. The models themselves are described in
[ARCHITECTURE.md](ARCHITECTURE.md); the training hosts in
[scripts/deployment/README.md](../../scripts/deployment/README.md).

## Where the time of a Stage 1 step goes

Measured by `scripts/tools/profile_training.py` on the real trainer
([DP-02](../tickets/deployment/tickets/DP-02-training-throughput-on-the-t4-hosts/README.md) on
a T4, [DP-03](../tickets/deployment/tickets/DP-03-a-better-gpu-for-the-money/README.md) on an
L40S):

- **The frozen VAE dominates.** It runs in fp32 (it overflows in fp16), and the decoder runs
  forward and backward on every sample because the pixel and perceptual losses need the decoded
  image. On a T4 at batch 4, GPU time per micro-batch: VAE decoder forward 474 ms (35%) and
  backward 446 ms (33%); VAE encode of the blurred reference 173 ms (13%); U-Net 77 ms forward,
  84 ms backward; VGG-19 33 / 17 ms; FaceNet 12 / 5.5 ms; optimizer step, gradient clipping and
  EMA 23, 8 and 8 ms. On the L40S at batch 16 the VAE is 82% of GPU time.
- **The data loader is not the bottleneck:** the trainer waited for data less than 1% of the
  time with pre-computed latents. On the L40S, 3 workers keep the GPU fed.
- **Pre-computed latents save about a quarter of the step:** on a T4, 3.07-3.16 samples/s with
  them, 2.32 without (1.27-1.30 s per micro-batch of 4, 11.0 GB). Without them every step
  encodes the frame and its masked copy. Where none exist, `training.latent_cache=true` encodes
  each frame once and keeps it ([DATA.md](DATA.md)).
- **Throughput by GPU and batch:** one T4, batch 4: about 3.1 samples/s; four T4s in one DDP run:
  10.95 samples/s (3.5×). One L40S: 17.59 samples/s at batch 4, 20.13 at batch 8, 21.86 at
  batch 16 (0.732 s per micro-batch, peak 30.8 GiB allocated, 35.5 GiB reserved); batch 24 does
  not fit. `l40s.yaml` uses batch 16, accumulation 1.
- **Things that did not help:** `cudnn.benchmark` (no gain), channels-last memory format (25%
  slower). TF32 is on for cuDNN convolutions.

What that means for a real run on one L40S: Framing A (5,688 training frames, batch 16) trains
about 6 minutes an epoch, plus about a minute of validation; the address runs of
[EX-27](../tickets/experiments/tickets/EX-27-stage-1-on-more-footage-of-the-same-character/README.md)
took about 9.5 minutes an epoch ([STATUS_AT_HALT.md](../STATUS_AT_HALT.md)).

## Measuring a training step

`scripts/tools/profile_training.py` builds the trainer exactly as `train_stage1` does (same
`--config` and overrides) and runs its training loop on a limited number of micro-batches. It
covers data loading, the strategy's augmentation, the VAE encodes, forward and backward, the
losses, the optimizer, EMA and logging; not validation or checkpointing. It needs CUDA, and it
refuses a checkpoints directory that is not empty.

```powershell
python -m flash_lips.scripts.tools.profile_training --config t4 run.character=synth_smoke `
    --steps 40 --warmup 8 --profile 8 --out-dir temp\profile
```

- `--warmup` micro-batches run untimed, then `--steps` are timed: samples/s, the share of time
  spent waiting for the DataLoader, peak GPU memory.
- `--profile N` profiles N further micro-batches with `torch.profiler` and breaks GPU kernel time
  down by labelled part (colour jitter, reference blur, lips encoder forward, VAE encode, U-Net
  forward and backward, VAE decode forward, VAE decoder backward, VGG-19 and FaceNet forward and
  backward, gradient unscale and clip, optimizer step, EMA update).
- Results go to `<out-dir>/profile.json`, the trace to `<out-dir>/trace.json`; open the trace in
  https://ui.perfetto.dev.
- Profile with the run's own settings (strategy, editor mask, batch size): the cross batches of
  the `mixed` strategy and the VAE encodes without pre-computed latents change the picture.

On a training host, run it as a job with `ec2 train --module` (the deployment README,
"Profiling a training step"):

```powershell
python -m scripts.deployment.ec2 train trainer-2 --run prof-1 --module flash_lips.scripts.tools.profile_training -- --config t4 run.character=alice run.data_root={data}/characters --out-dir {out} --steps 40 --warmup 8 --profile 8
```

A synthetic character is enough to measure speed:
`python -m flash_lips.scripts.tools.make_synthetic_character --name synth_smoke --frames 240 --out temp\synthetic`.

**During a run:** TensorBoard's `perf/samples_per_s` gives the throughput every
`logging.interval` micro-batches; `nvidia-smi` on the host shows GPU use and memory.

## Levers

| Lever | Where | What it does |
|---|---|---|
| Pre-computed latents or the latent cache | `preprocessing/precompute_latents`, `training.latent_cache` | Removes the VAE encodes of the frame from each step ([DATA.md](DATA.md)) |
| Batch size | the GPU profile (`--config l40s`, `t4`, ...) | Larger batches use the GPU better, up to memory: see the numbers above. Keep the effective batch (`batch_size × gradient_accumulation_steps × GPUs`) when comparing with the recipe |
| Several GPUs | `ec2 train --gpus N` (`torchrun`) | One run on N GPUs; divide `gradient_accumulation_steps` by N to keep the effective batch. Rank 0 alone validates |
| Several runs per host | `ec2 train --gpu auto` | A host with four GPUs pays only with several jobs at once (AGENTS.md) |
| DataLoader workers | `dataloader.num_workers` | 3 on the L40S hosts; more only if `profile_training` shows waiting for data |
| Validation | `training.val_every_n_epochs`, `training.val_samples`, `training.sync_val_frames` | The loss validation takes about 15 s each for the live and EMA models per epoch on the L40S, twice as long with `mixed` (every validation batch runs both kinds); the sync validation scores 250 frames for each model |
| Epoch length | `training.epoch_samples` | On a large split, an epoch of a fixed number of samples |
| Gradient checkpointing | `performance.gradient_checkpointing` | Trades U-Net compute for memory; only when a batch does not fit |
| Checkpoints | `training.keep_ema_every_n_epochs` | About 0.7 GB per EMA epoch kept; check `df -h /` before a run |

**Checkpoint cost.** The live-model checkpoints (`*_latest_epochNNN.pt`, `*_best.pt`,
`*_best_sync.pt`) carry the full AdamW state (about 1.46 GB), written into both the lips encoder
and the editor file. On a host whose disk writes about 131 MB/s, two runs at once spent up to
3 minutes of an 11-minute epoch saving checkpoints ([STATUS_AT_HALT.md](../STATUS_AT_HALT.md)).

**Remaining CPU-GPU syncs in a step:** the mouth crop box of the lips encoder
(`mouth_crop_box` in `models/flashlips_encoder.py`) reads its bounds back with `.item()` for every
sample; the losses are read back once per `logging.interval`.

## Not available or not working

- **`torch.compile`** (`performance.compile=true`, on in `rtx_4090.yaml`, `rtx_5090.yaml`,
  `h100_sxm.yaml`) fails with a CUDA graphs error
  ([BUG-18](../tickets/bugs/tickets/BUG-18-training-with-torch-compile-fails/README.md), open).
  Use the configs that keep it off.
- **An fp16 VAE** (`madebyollin/sdxl-vae-fp16-fix`) would run the VAE 2.2-2.6× faster and the
  step about 2× faster by estimate; it is agreed as an experiment and not built
  ([EX-20](../tickets/experiments/tickets/EX-20-an-fp16-vae/README.md)). The original SDXL VAE
  gives NaN in fp16.
- **`inference/benchmark_audio.py`** imports a constant that no longer exists
  (`LIPS_ENCODER_CONFIG`) and fails on import.

## Inference speed

`python -m flash_lips.scripts.evaluation stage1 ...` times the editor at batch 1 unless
`--no-speed` is given: the InsightFace crop, the mouth mask and the edit (with the reference
latent cached), with fps and per-frame latency from their sum; `--amp` runs fp16 autocast as in
training, the VAE still fp32. The one measurement so far is EX-01's, on a laptop RTX 1000 Ada in
fp32 with a smoke checkpoint: crop 50 ms, mask 0.4 ms, edit 149 ms, so 5.0 frames/s and 199 ms
per frame ([EX-01](../tickets/experiments/tickets/EX-01-an-evaluation-harness/README.md)). The
whole audio-to-video path has not been timed ([PIPELINE.md](../PIPELINE.md), 1.5). Speed work on
inference comes after quality (D6).

## Generic diagnostics

`scripts/utils/diagnose_performance.py` (disk read speed, GPU, a synthetic DataLoader) and
`scripts/utils/performance_monitor.py` (`PerformanceMonitor`, a wrapper around
`torch.profiler` with system statistics and a Chrome trace) are general tools; the trainer does
not use them. For the Stage 1 trainer, `profile_training.py` above measures the real step.
`diagnose_performance.py`'s tips mention `cache_frames_in_memory`, which only Stage 2's dataset
has.
