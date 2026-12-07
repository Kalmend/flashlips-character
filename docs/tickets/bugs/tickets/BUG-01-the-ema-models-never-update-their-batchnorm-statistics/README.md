# BUG-01: The EMA models never update their BatchNorm statistics, and are chosen by the live models' loss

| | |
|---|---|
| **Type** | Bug (a train/inference mismatch) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §1 and §3 E1 (experiment E03), §5 item 7; re-read in the code by the main session |
| **Affects** | Lost expressiveness: the audit's most likely cause |
| **Depends on** | |
| **Related** | [BUG-02](../BUG-02-inference-crops-the-mouth-with-a-different-box/README.md) (the other half of the z_lips mismatch), [BUG-14](../BUG-14-silent-fallbacks-against-agents-md/README.md) |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-07); the old-volume check is open |

## Motivation

`Stage1Trainer._update_ema` (`scripts/training/stage1_trainer.py:242-266`) averages `named_parameters()` only. BatchNorm's `running_mean` and `running_var` are buffers, not parameters, so the EMA lips encoder keeps the statistics it was created with (mean 0, variance 1) for the whole run. Its mouth-crop CNN has BatchNorm. At inference `character_loader._pick_lips_encoder` (`scripts/models/character_loader.py:84-90`) loads `lips_encoder_ema_best.pt` first. So inference feeds the editor a z_lips from an encoder whose normalisation never matched the data. On top of that, `lips_encoder_ema_best.pt` is saved when the **live** models' validation loss improves; the EMA models are never evaluated (`stage1_trainer.py:448-449`, `:625-641`).

**Example.** In the audit's E03, an encoder trained briefly gave an EMA z_lips 106% away from the live encoder's on the same frames, and the mouth-crop part `z_add` shrank from norm 4.2 to 0.89. A z_lips that small asks the editor for a smaller mouth.

## What changes

1. `_update_ema` also copies buffers (`named_buffers()`: BatchNorm running statistics and `num_batches_tracked`) from the live model to the EMA model each update. Copying, not averaging, is the usual practice for BatchNorm statistics.
2. A parameter or buffer name in the live model with no match in the EMA model is an error, not a silent skip (`stage1_trainer.py:259-261`; AGENTS.md's fail-fast rule).
3. Validation evaluates the EMA models too, and `*_ema_best.pt` is saved when **their** loss improves.
4. The checkpoint loader logs which encoder it picked.

## Tests

- After N training steps on random data, the EMA encoder's BatchNorm buffers equal the live encoder's, and `num_batches_tracked > 0`.
- A name present in the live model and absent in the EMA model raises.
- With the EMA decay set to 0, the EMA encoder's z_lips equals the live encoder's on the same input.

## Done when

- [x] The three tests pass.
- [ ] If the old training volume still exists: `lips_encoder_ema_best.pt`'s mouth-CNN buffers are printed, confirming (`num_batches_tracked == 0`, `running_var == 1`) or ruling out that the first attempt ran with this bug.

## What was done

- `scripts/training/stage1_trainer.py`: `_update_ema` averages the trainable parameters and copies every buffer (BatchNorm `running_mean`, `running_var`, `num_batches_tracked`) from the live model. A live parameter or buffer with no EMA counterpart raises `KeyError`; the `_orig_mod.` prefix `torch.compile` adds is stripped before matching. Validation runs on the EMA models too (`validate_ema`, logged as `val_ema/*`). `*_ema_best.pt` is saved when the EMA validation loss improves (`best_ema_val_loss`, kept in the checkpoint for resume), and the EMA checkpoints store the EMA losses.
- `scripts/models/character_loader.py`: the log line names the lips encoder it loaded and whether it holds EMA or live weights.
- Tests, `scripts/tests/test_stage1_trainer.py::TestEma` (6):
  - after training steps the EMA BatchNorm buffers equal the live ones, with `num_batches_tracked > 0`;
  - a missing buffer raises, and so does a missing parameter;
  - decay 0 gives the live z_lips;
  - the EMA models are validated on their own;
  - `ema_best` follows the EMA loss, not the live one.
- The old checkpoints load as before, since the keys are unchanged.
- Not done: the old-volume check. It needs the old training volume, and this work used no host.
- Seen, not changed: a resumed run rebuilds the EMA models from the live weights rather than loading the EMA checkpoint (`from_checkpoints`). This belongs with [BUG-10](../BUG-10-resume-restarts-the-learning-rate-schedule/README.md)'s resume work.
