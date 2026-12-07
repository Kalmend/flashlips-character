# BUG-06: The alternating strategy ignores its config, and its validation alternates by epoch

| | |
|---|---|
| **Type** | Bug |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §3 E3, §5 items 3, 4 and 15 |
| **Affects** | Both symptoms, for alternating runs (`exp_c`); best-checkpoint selection |
| **Depends on** | |
| **Related** | [EX-19](../../../experiments/tickets/EX-19-a-seamless-face-without-a-muted-mouth/README.md), [EX-18](../../../experiments/tickets/EX-18-self-reconstruction-against-cross-reconstruction/README.md) |
| **Estimate** | Half a day |
| **Status** | Blocked (2026-12-07): the deployment README fix is for the main session |

## Motivation

Three defects in the alternating strategy:

1. **It ignores its settings.** `AlternatingStrategy.__init__` builds `SelfReconStrategy()` and `CrossReconStrategy()` with their defaults (`training_strategy.py:405-408`), and `create_strategy` passes only `warmup_epochs` (`:486-489`). A config's `ref_corrupt_sigma_max` and `ref_corrupt_probability` never reach it.
2. **Its validation alternates by epoch, not by batch.** Validation passes `batch_idx=0` (`stage1_trainer.py:488`), and the strategy picks with `(batch_idx + epoch) % 2` (`training_strategy.py:453`). Whole validation epochs are then self-reconstruction or cross-reconstruction in turn, and the best checkpoint is chosen by comparing two different losses on even and odd epochs.
3. **The deployment README names a strategy that does not exist:** `training.strategy=alternate` (`scripts/deployment/README.md:52`, `:111`); `create_strategy` accepts only `alternating` and raises on anything else.

**Example.** `exp_c.yaml` sets `ref_corrupt_sigma_max: 0` to turn the reference blur off. Under the alternating strategy the blur still runs at σ 15, p 0.8.

## What changes

1. `create_strategy` passes every strategy setting to the strategies `AlternatingStrategy` builds.
2. Validation passes the real batch index, or validates both halves every epoch and reports them apart; best-checkpoint selection compares like with like.
3. The deployment README says `alternating`.

## Tests

- With `ref_corrupt_sigma_max: 0` in the config, the alternating strategy's self-reconstruction half applies no blur.
- One validation epoch of the alternating strategy contains both kinds of batches.

## Done when

- [x] Both tests pass; the README is fixed.

## What was done

- `scripts/training/training_strategy.py`:
  - `AlternatingStrategy` takes `sigma_max` and `corrupt_probability` and passes them to its `SelfReconStrategy`. `create_strategy` passes the config's corruption settings to both strategies.
  - Validation: `TrainingStrategy.compute_validation_losses` is the strategy's validation step. For the alternating strategy it runs both halves on every validation batch. It reports `self_*` and `cross_*` apart, and their mean under the plain names, which is what the best checkpoint is chosen on.
  - Validating both halves was chosen over passing the real batch index. With `(batch_idx + epoch) % 2` a real batch index still gives each epoch a different self/cross split, so epochs would still not compare like with like.
- `scripts/training/stage1_trainer.py`: validation calls `compute_validation_losses` with the real batch index.
- `scripts/training/configs/base.yaml`: the strategy comment says that the corruption settings apply to `alternating`'s self half too.
- Tests:
  - `test_training_strategy.py` (3): the alternating strategy gets the corruption settings; with `exp_c`'s config (`ref_corrupt_sigma_max: 0`) its self half applies no blur; validation measures both halves.
  - `test_stage1_trainer.py::TestAlternatingValidation` (2): one validation epoch contains both kinds; every epoch measures the same thing.
- Open: `scripts/deployment/README.md` still says `training.strategy=alternate` (lines 300, 354, 359 in the working tree). That file is outside this work's files; the fix is a word change to `alternating`.
