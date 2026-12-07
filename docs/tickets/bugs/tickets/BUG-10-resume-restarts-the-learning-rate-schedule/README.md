# BUG-10: Resuming restarts the learning-rate schedule from a decayed rate

| | |
|---|---|
| **Type** | Bug |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §5 item 6 |
| **Affects** | Any resumed run (RunPod pods are stopped and resumed) |
| **Depends on** | |
| **Related** | [EX-17](../../../experiments/tickets/EX-17-train-as-long-as-the-paper/README.md) (long runs are resumed) |
| **Estimate** | Half a day |
| **Status** | Open |

## Motivation

On resume, `Stage1Trainer` creates a new cosine scheduler from step 0 (`stage1_trainer.py:198-200`) and reads `base_lrs` from an optimizer whose state was already restored from the checkpoint, so already decayed (`:206-207`, `:756`). The resumed run then follows a fresh cosine curve that starts at the decayed rate. `best_val_loss` is restored correctly (`:783-784`).

**Example.** A 50-epoch run stopped at epoch 40 is near the bottom of its cosine curve. Resumed, it starts a new 50-epoch cosine from that low rate, so the last 10 epochs do not follow the schedule the config asks for.

## What changes

1. Save the scheduler's state and the original base learning rates in the checkpoint, and restore both on resume.
2. Check the same for the LipsChange and Stage 2 trainers.

## Tests

- A run stopped at epoch k and resumed has, at every later epoch, the learning rate an uninterrupted run would have.

## Done when

- [ ] The test passes for each trainer that can resume.
