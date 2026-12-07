# BUG-11: Stage 2 training crashes on its final save

| | |
|---|---|
| **Type** | Bug (a crash) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §5 item 1; re-read by the main session |
| **Affects** | Every Stage 2 run that reaches its last epoch |
| **Depends on** | |
| **Related** | [BUG-13](../BUG-13-there-is-no-working-audio-to-video-path/README.md) |
| **Estimate** | 1 hour |
| **Status** | Done (2026-12-07) |

## Motivation

`train_stage2` takes its epoch count as `epochs` (`scripts/training/train_stage2.py:51`), but the final checkpoint is written with `'epoch': num_epochs - 1` (`:306`). `num_epochs` is not defined, so the run raises `NameError` after the last epoch, before `audio_pipeline_final.pt` is saved.

**Example.** A 50-epoch Stage 2 run trains for its full time, then crashes; only the best checkpoint saved during training survives.

## What changes

1. Use `epochs`.

## Tests

- A Stage 2 run of one epoch on a tiny synthetic dataset completes and writes `audio_pipeline_final.pt`.

## Done when

- [x] The test passes.

## What was done

- `scripts/training/train_stage2.py`: the final checkpoint records `'epoch': epochs - 1`.
- `scripts/tools/make_synthetic_character.py` also writes what Stage 2 reads: `audio/waveform_16khz.npy` (a tone as loud as the mouth is open), `landmarks/source_indices.npy` and `metadata.json` with the frame rates ([BUG-17](../BUG-17-the-frame-rate-is-neither-normalised-nor-tracked-per-video/README.md)).
- Test: `scripts/tests/test_train_stage2.py::test_a_one_epoch_run_writes_its_final_checkpoint`.
  - One epoch on a synthetic character with two 60-frame Stage 2 sequences (train, val) and a freshly initialised lips encoder.
  - The run writes its latest, best and final checkpoints; the final one records epoch 0.
  - The DataLoaders run in the test's process: on Windows, spawning the workers takes longer than the run (17 s).
