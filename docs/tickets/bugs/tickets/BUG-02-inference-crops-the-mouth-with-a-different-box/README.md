# BUG-02: Inference and the Stage 2 targets crop the mouth with a different box from training

| | |
|---|---|
| **Type** | Bug (a train/inference mismatch, through a silent fallback) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §1 and §3 E1 (experiments E01, E03), §2 "Lips encoder at inference" and "Stage 2 targets" |
| **Affects** | Lost expressiveness |
| **Depends on** | |
| **Related** | [BUG-01](../BUG-01-the-ema-models-never-update-their-batchnorm-statistics/README.md), [BUG-14](../BUG-14-silent-fallbacks-against-agents-md/README.md) |
| **Estimate** | 1 day |
| **Status** | Done (2026-12-07) |

## Motivation

The lips encoder's mouth-crop branch crops a 64×64 box around the mouth. In training, the box comes from the mouth mask plus 10% (`flashlips_encoder.py:201-236`). When no mask is passed, the encoder silently falls back to a fixed default box (`flashlips_encoder.py:264-267`). Two callers pass no mask: the Stage 1 runner (`manual_test_runner_stage1.py:355`, `:491`, `:792`) and the Stage 2 target extraction (`train_stage2.py:209`, `:251`). So `z_add` at inference, and the vectors Stage 2 learns to predict, come from a different part of the face than the ones the editor was trained on.

**Example.** On the audit's six test faces, the default box overlapped the training box with IoU 0.49 to 0.61 (E01): about half the crop is a different region. The mouth-crop CNN then sees an off-centre mouth and returns a z_add the editor never saw in training.

## What changes

1. The mask (or the box) is a required argument of the encoder's forward pass. The default-box fallback goes (AGENTS.md's fail-fast rule): a call without it raises.
2. Every caller passes the same mask the dataset uses: the Stage 1 runner, the Stage 2 target extraction, LipsChange, and any inference path.
3. One function computes the crop box from the mask, used by training and every caller.

## Tests

- The encoder raises without a mask.
- For a frame from the dataset, the z_lips computed the way Stage 2 computes its targets equals the z_lips the Stage 1 training step computes for the same frame (same encoder, eval mode).

## Done when

- [x] No call of the lips encoder anywhere crops with a box the training step would not use.
- [x] The two tests pass.

## What was done

- `scripts/models/flashlips_encoder.py`: `mouth_crop_box(mask)` is the one function for the crop box: the mask's bounding box plus `MOUTH_CROP_MARGIN` (10%). An empty mask raises. `forward(blendshapes, face_crops, mouth_mask)` requires the mask: `None` raises `ValueError` and the fixed default box is gone.
- Callers:
  - `scripts/data/audio_predictor_dataset.py` returns `mouth_masks` (T, 1, H, W). They come from the same `MaskGenerator` the Stage 1 dataset uses, and a missing `landmarks.npy` raises.
  - `scripts/training/train_stage2.py` computes its targets with `z_lips_targets(...)`, which passes those masks.
  - `scripts/tests/manual_test_runner_stage1.py` and `scripts/tests/debug_zlips_usage.py` pass the frame's `MaskGenerator` mask.
  - LipsChange and the training strategies already passed it.
- Tests:
  - `test_lips_encoder.py` (4): no mask raises; an empty mask raises; the crop box is the mask box plus the margin; the crop follows the mask.
  - `TestStage2TargetsMatchTraining::test_stage2_target_equals_the_stage1_training_z_lips` builds a synthetic character, computes z_lips the way `train_stage2.py` does and the way the Stage 1 step does, and finds them equal. With the default box the two differ by 0.0084.
