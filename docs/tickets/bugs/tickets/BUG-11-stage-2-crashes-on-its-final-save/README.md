# BUG-11: Stage 2 training crashes on its final save

| | |
|---|---|
| **Type** | Bug (a crash) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §5 item 1; re-read by the main session |
| **Affects** | Every Stage 2 run that reaches its last epoch |
| **Depends on** | |
| **Related** | [BUG-13](../BUG-13-there-is-no-working-audio-to-video-path/README.md) |
| **Estimate** | 1 hour |
| **Status** | Open |

## Motivation

`train_stage2` takes its epoch count as `epochs` (`scripts/training/train_stage2.py:51`), but the final checkpoint is written with `'epoch': num_epochs - 1` (`:306`). `num_epochs` is not defined, so the run raises `NameError` after the last epoch, before `audio_pipeline_final.pt` is saved.

**Example.** A 50-epoch Stage 2 run trains for its full time, then crashes; only the best checkpoint saved during training survives.

## What changes

1. Use `epochs`.

## Tests

- A Stage 2 run of one epoch on a tiny synthetic dataset completes and writes `audio_pipeline_final.pt`.

## Done when

- [ ] The test passes.
