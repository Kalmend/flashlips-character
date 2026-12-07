# EX-02: The baseline: the current code trained on the new dataset

| | |
|---|---|
| **Type** | Experiment (a training run; no design change) |
| **Category** | Measurement |
| **Source** | The experiments epic: every experiment needs a reference point, and the earlier models are lost |
| **Depends on** | [RS-04](../../../research/tickets/RS-04-a-training-dataset-with-a-quality-bar/README.md) and [DA-01](../../../data/tickets/DA-01-the-obama-addresses-on-the-trainers/README.md) (the dataset), [EX-01](../EX-01-an-evaluation-harness/README.md) (the metrics), [bugs](../../../bugs/README.md) groups 1 to 3 ([D2](../../../research/DECISIONS.md#d2-fix-the-bugs-before-any-architectural-experiment): the baseline measures the design, not the bugs) |
| **Related** | [DP-01](../../../deployment/tickets/DP-01-an-ec2-host-as-a-second-training-target/README.md) (where it trains), [DP-03](../../../deployment/tickets/DP-03-a-better-gpu-for-the-money/README.md) (the GPU and its config; chosen before this runs), [SU-02](../../../setup/tickets/SU-02-preprocessing-runs-on-the-trainers/README.md) (preprocessing on the hosts) |
| **Estimate** | 2 days of work, plus the training time of Stages 1, 1.5 and 2 |
| **Status** | Proposed (2026-12-07) |

## Motivation

The footage and the checkpoints from the first attempt are gone, so the two symptoms exist only as a memory. Before any experiment can claim to fix them, they have to be reproduced and measured on the new dataset. If the current code does not show them on that footage, the cause was the old data, and the plan changes.

**Example.** If the baseline's mouth-opening ratio (EX-01) is 0.6 and its seam ΔE is 8, then an experiment that reaches 0.9 and 2 has fixed something. Without the baseline, those numbers mean nothing.

## What to do

1. Prepare the RS-04 character with the existing pipeline (`prepare_character`, `extract_blendshapes`, `precompute_latents`), keeping RS-04's held-out split out of training. RS-04 picked the Obama weekly addresses, measured on the last 728 frames of the AD-NeRF `Obama` clip ([DATASET.md §1](../../../research/DATASET.md#1-recommendation)): re-encode every source to constant 25 fps first ([BUG-17](../../../bugs/tickets/BUG-17-the-frame-rate-is-neither-normalised-nor-tracked-per-video/README.md)), cut the test frames into their own file, and leave out the address the clip came from.
2. Train Stage 1, Stage 1.5 (LipsChange) and Stage 2 with the configs as they are, on the GPU and config DP-03 picks. First, two short Stage 1 runs at learning rate 1e-4 and 2e-4 with that config's effective batch; the full run uses the one whose validation loss is lower (DP-02's suggestion, agreed by Oliver on 2026-12-07).
3. Measure every checkpoint stage with EX-01: Stage 1 driven by z_lips from the held-out frames (this isolates the editor), and the full pipeline driven by audio, self and cross.
4. Keep the checkpoints, the configs, the exact package versions and the metrics: every experiment compares against them.

## Out of scope

- Changing the design. Tuning hyperparameters beyond what is needed for a run to converge.

## Done when

- [ ] Each stage's checkpoints are stored with their config and the versions they ran on.
- [ ] EX-01's numbers for the baseline are recorded in this ticket, self-driven and cross-driven, next to RS-04's published bar.
- [ ] We know whether the two symptoms appear on the new data, and at which stage: the editor alone, or only when Stage 2 drives it.
