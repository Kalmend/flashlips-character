# BUG-10: Resuming restarts the learning-rate schedule from a decayed rate

| | |
|---|---|
| **Type** | Bug |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §5 item 6 |
| **Affects** | Any resumed run (RunPod pods are stopped and resumed) |
| **Depends on** | |
| **Related** | [EX-17](../../../experiments/tickets/EX-17-train-as-long-as-the-paper/README.md) (long runs are resumed) |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-07) |

## Motivation

On resume, `Stage1Trainer` creates a new cosine scheduler from step 0 (`stage1_trainer.py:198-200`) and reads `base_lrs` from an optimizer whose state was already restored from the checkpoint, so already decayed (`:206-207`, `:756`). The resumed run then follows a fresh cosine curve that starts at the decayed rate. `best_val_loss` is restored correctly (`:783-784`).

**Example.** A 50-epoch run stopped at epoch 40 is near the bottom of its cosine curve. Resumed, it starts a new 50-epoch cosine from that low rate, so the last 10 epochs do not follow the schedule the config asks for.

## What changes

1. Save the scheduler's state and the original base learning rates in the checkpoint, and restore both on resume.
2. Check the same for the LipsChange and Stage 2 trainers.

## Tests

- A run stopped at epoch k and resumed has, at every later epoch, the learning rate an uninterrupted run would have.

## Done when

- [x] The test passes for each trainer that can resume.

## What was done

- `scripts/training/stage1_trainer.py`:
  - `save_checkpoint` stores the cosine scheduler's `state_dict()` and the base learning rates (`scheduler_state` and `base_lrs` in `extra_state`).
  - `from_checkpoints` calls the new `restore_schedule(extra_state)`, which loads both.
  - A checkpoint without them raises `KeyError`, so checkpoints saved before this change cannot be resumed; such a run has to start again.
  - **Decided (Oliver, 2026-12-07):** accepted.
- The optimizer's state still holds the rate at the save, so a resumed run continues the same curve, in the warmup and in the cosine.
- **LipsChange and Stage 2 cannot resume**, so there is nothing to restore:
  - `train_lipschange.py` always starts at epoch 0 from the reconstruction checkpoint.
  - `train_stage2.py` has no resume path.
- Tests in `test_stage1_trainer.py::TestResumeSchedule`:
  - stopped after epoch 0 (in the warmup), 5 or 10 of 12 and resumed the way `from_checkpoints` resumes, every later epoch has the uninterrupted run's rate;
  - `save_checkpoint` stores the schedule;
  - a checkpoint without it raises.
