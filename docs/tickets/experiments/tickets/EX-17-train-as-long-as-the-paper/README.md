# EX-17: Train as long as the paper

| | |
|---|---|
| **Type** | Experiment (training length and schedule; no code change beyond config) |
| **Category** | Training recipe |
| **Source** | [AUDIT.md](../../../research/AUDIT.md) §2 and §3 E6 (about 35k steps here against the paper's 1M iterations) |
| **Depends on** | [EX-01](../EX-01-an-evaluation-harness/README.md) (the sync-based validation shows when to stop), [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) |
| **Related** | [DP-01](../../../deployment/tickets/DP-01-an-ec2-host-as-a-second-training-target/README.md) (a long run needs a remote GPU) |
| **Estimate** | Half a day of work, plus a long training run |
| **Status** | Proposed (2026-12-07) |

## Motivation

The paper trains the reconstruction editor for 1M iterations at batch 32 with OneCycle from 1e-4 to 1e-8, then LipsChange for 200k. The repo's experiment configs (`exp_a/b/c.yaml`) run 50 epochs at batch 24 with cosine decay from 2e-4: about 35k steps on about 19.8k frames ([AUDIT.md](../../../research/AUDIT.md) §2). A deterministic L1 editor learns the average mouth first and the extremes last, so a run 30 times shorter than the paper's may simply have stopped before the mouth learned to open. One character needs fewer steps than 100,000 identities, but nobody has measured how many.

**Example.** If the validation lips L1 and the mouth-opening ratio are still improving at the end of the baseline run, the run stopped early, and the muted mouth is partly under-training.

## What to try

1. Read the baseline's curves (EX-02): validation `l1_pixel_lips`, EX-01's mouth-opening ratio and Sync-C over training. Are they still improving at the end?
2. If so, continue from the baseline checkpoint to 150k, 300k and 1M steps with the paper's OneCycle schedule, keeping a checkpoint at each, and measure each.
3. Watch for over-fitting to the training frames: compare self-driven metrics on training and held-out frames.

## How to measure

EX-01's mouth-opening ratio, Sync-C and LPIPS on held-out frames, against steps.

## Out of scope

- Changing the model or losses.

## Done when

- [ ] Mouth opening and Sync-C against training steps, up to where they stop improving.
- [ ] The step count for the recipe, recorded here.

## Progress

### Step 1, read from EX-02's Stage 1 runs (2026-12-08)

[EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md)'s two Stage 1 runs (seeds 42 and 43, 100 epochs at batch 16 on 5,688 training frames, about 35.5k steps, cosine decay from 1e-4) are not still improving at the end:

- the total validation loss is lowest at epochs 33 and 34 and rises after; its pixel L1 term (`l1_pix`; the log has no lips-only L1) is lowest at epochs 48 and 44 and ends less than 1% above that;
- the opening ratio reaches about 0.963 by epoch 35 and stays there to epoch 100;
- Sync-C's 25-epoch means stay within [EX-21](../EX-21-do-the-metrics-measure-what-they-claim/README.md)'s floor from epoch 10 on.

So under this schedule the Stage 1 editor is not stopped before the mouth learns to open: driven by the held-out frames' own z_lips it reaches a mouth at most about 2% less open than the truth. This does not test the paper's OneCycle schedule, nor LipsChange's or Stage 2's length. And these are self-driven numbers, the only ones the trainer validates: cross-driven, the Stage 1 mouth is muted (EX-02, step 3: a range of motion about 22% smaller, Sync-C 4.4).

Cross-driven, at the epochs the runs kept (EX-02, "Re-picking the Stage 1 checkpoint"): the spread ratio stays at 0.67-0.75 from epoch 14 to 100, so more training does not widen the cross-driven mouth; Sync-C is about 0.5 lower at epoch 100 than at the validation minimum (3.69-3.93 against 4.28-4.50, both seeds, about 5 floors). Under this schedule, training past the validation minimum costs cross-driven sync. Finer steps need a run that keeps checkpoints along the way (the EMA models every N epochs, being added with EX-22) and validates cross-driven (EX-01's training hook does since `9fc8dd4`).
