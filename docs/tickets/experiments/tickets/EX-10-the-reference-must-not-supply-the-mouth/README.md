# EX-10: The reference must not supply the mouth: one random or perturbed reference

| | |
|---|---|
| **Type** | Experiment (a training and inference change behind config) |
| **Category** | Lips representation and expressiveness |
| **Source** | [LANDSCAPE.md](../../../research/LANDSCAPE.md) §1 item 4, §7.2 item 2 (ComplexSync's random reference, DynaForcing's perturbed reference, LatentSync's "shortcut learning"); [AUDIT.md](../../../research/AUDIT.md) §3 E10; [PAPER.md](../../../research/PAPER.md) §4.4 (more references can hurt sync) |
| **Depends on** | [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) |
| **Related** | [EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md) |
| **Estimate** | 1 day, plus a Stage 1 run per variant |
| **Status** | Proposed (2026-12-07). Oliver asked (2026-12-13) whether the reference's mouth blur was ever shown to help: it was not. Oliver (2026-12-14) doubts step 1 on one session's footage; it waits on a model trained on more footage (EX-27) |

## Motivation

The editor sees a reference frame of the same character. If the reference shows a mouth, the editor can copy it instead of following z_lips: a shortcut that keeps the reconstruction loss low and the mouth close to the reference's pose. Several 2026 editors name this and break it. This repo already has its own answers, which are the incumbent ([D1](../../../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)): a curated reference pool that deliberately includes mouth-open frames (`reference_selection.py`), and a blur of the reference's mouth in training (σ ≤ 15, p = 0.8). Whether the shortcut happens at all is not measured. One thing is measured: the Stage 1 runner uses **the frame being edited** as its own reference, with the mouth sharp, which training never does ([AUDIT.md](../../../research/AUDIT.md) §3 E10).

**Example.** ComplexSync trains its sync stream with one random reference frame; without it, the generated teeth copy the reference's teeth. The paper reports that more than 4 reference vectors in Stage 2 can hurt sync, "likely because too much identity information reduces the work done by audio-to-lips".

## Oliver's question (2026-12-13)

"have we ever proven this was a good and correct choice. 80% blur seems extreme on first though."

- **What it does** (`training/training_strategy.py`, `corrupt_reference_mouth`): only the reference's landmark mouth region is blurred, not the whole frame. In each batch, with probability 0.8, σ is drawn uniformly from 0 to 15 px. So about 20% of batches see a sharp reference, about 16% a barely blurred one (σ under 3 px), and about 64% a mouth blurred by 3-15 px; the mouth is about 75 px wide and the lips about 10 px thick, so from about σ 5 the lips are a smear. Inference gives a sharp reference.
- **Why it is there** (its docstring): a sharp reference mouth lets the editor copy its shape instead of following z_lips; blurred, it cannot, and drawing σ per batch keeps the editor from learning "blurred: use z_lips, sharp: copy".
- **Never tested.** It is a repo addition without a recorded reason, an incumbent under D4. Step 1 below never ran.
- **What is known:** DA-04's probe (2026-12-13) scored Union hole #1 and Rectangle hole with another day's references instead of the training session's, and no reading moved by more than 0.03; the lips kept the training session's colour. The editor uses little of the reference, for shape or for colour. A blur keeps a region's mean colour, so it is not why the colour is not copied; it does remove the teeth's and lips' detail, so it may be part of why the mouth's detail comes out soft. **I**
- **Proposal:** step 1 on the combined model's pick: references with open, closed, sharp and blurred mouths, and how much of the output's opening, teeth and lip colour follows them. If the reference barely matters, the blur off (p = 0) on the combined model, two seeds, judged on sharpness and teeth as well as sync and leak.

## What to try

1. **Measure the shortcut on the baseline first:** drive the editor with z_lips from frame A and a reference frame R whose mouth differs from A's; measure how much of the output's mouth opening follows R instead of A. Also re-run the runner with a different reference frame from the edited one. **If the shortcut is small, stop here:** the incumbent works.
2. **Variant A:** one random reference frame from the whole training set rather than the curated pool.
3. **Variant B:** a perturbed reference: the mouth region always masked or heavily blurred (p = 1), at training and inference alike.
4. **Variant C:** a closed-mouth reference only, at training and inference.

## How to measure

The shortcut measure above (share of opening that follows R), EX-01's mouth-opening ratio and Sync-C, and LPIPS of teeth and lips (removing the reference's mouth may cost detail).

## Out of scope

- The number of reference vectors in Stage 2 (EX-13).

## Done when

- [ ] The baseline's shortcut is measured.
- [ ] If it is large: the variants against the incumbent on the metrics above. The incumbent stays unless a variant wins; the outcome is recorded here.

## 2026-12-14: Oliver's doubt about step 1

Oliver (2026-12-14): "I have doubts about this experiment's validity when using only one training set. I suspect the reference will matter more if the days and Obama's look change day to day. Currently the model can just memorise the look on the given day and does not need to rely on the reference image."

- **What supports it:** every model so far trains on one session's 4.7 minutes, where the room, the light, the suit and the skin are the same in every frame. DA-04's probe scored the 2016 address with its own references instead of the training session's, and no reading moved by more than 0.03; the output's lips kept the training session's lightness. A model that ignores its reference fits both.
- **So step 1 on today's models would measure a model that has had no reason to use the reference.** Its result would not carry over to a model trained on many days.
- **Next:** step 1 runs on a model trained on more footage ([EX-27](../EX-27-stage-1-on-more-footage-of-the-same-character/README.md)), and on DA-04's held-out addresses as well as the benchmark clips, with the clip's own references against the training session's. Whether EX-27 comes now is Oliver's question (EX-27).
