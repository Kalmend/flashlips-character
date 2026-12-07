# BUG-02: Inference and the Stage 2 targets crop the mouth with a different box from training

| | |
|---|---|
| **Type** | Bug (a train/inference mismatch, through a silent fallback) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §1 and §3 E1 (experiments E01, E03), §2 "Lips encoder at inference" and "Stage 2 targets" |
| **Affects** | Lost expressiveness |
| **Depends on** | |
| **Related** | [BUG-01](../BUG-01-the-ema-models-never-update-their-batchnorm-statistics/README.md), [BUG-14](../BUG-14-silent-fallbacks-against-agents-md/README.md) |
| **Estimate** | 1 day |
| **Status** | Open |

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

- [ ] No call of the lips encoder anywhere crops with a box the training step would not use.
- [ ] The two tests pass.
