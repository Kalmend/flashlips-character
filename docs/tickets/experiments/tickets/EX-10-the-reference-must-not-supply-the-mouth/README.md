# EX-10: The reference must not supply the mouth: one random or perturbed reference

| | |
|---|---|
| **Type** | Experiment (a training and inference change behind config) |
| **Category** | Lips representation and expressiveness |
| **Source** | [LANDSCAPE.md](../../../research/LANDSCAPE.md) §1 item 4, §7.2 item 2 (ComplexSync's random reference, DynaForcing's perturbed reference, LatentSync's "shortcut learning"); [AUDIT.md](../../../research/AUDIT.md) §3 E10; [PAPER.md](../../../research/PAPER.md) §4.4 (more references can hurt sync) |
| **Depends on** | [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) |
| **Related** | [EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md) |
| **Estimate** | 1 day, plus a Stage 1 run per variant |
| **Status** | Proposed (2026-12-07) |

## Motivation

The editor sees a reference frame of the same character. If the reference shows a mouth, the editor can copy it instead of following z_lips: a shortcut that keeps the reconstruction loss low and the mouth close to the reference's pose. Several 2026 editors name this and break it. This repo already has its own answers, which are the incumbent ([D1](../../../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)): a curated reference pool that deliberately includes mouth-open frames (`reference_selection.py`), and a blur of the reference's mouth in training (σ ≤ 15, p = 0.8). Whether the shortcut happens at all is not measured. One thing is measured: the Stage 1 runner uses **the frame being edited** as its own reference, with the mouth sharp, which training never does ([AUDIT.md](../../../research/AUDIT.md) §3 E10).

**Example.** ComplexSync trains its sync stream with one random reference frame; without it, the generated teeth copy the reference's teeth. The paper reports that more than 4 reference vectors in Stage 2 can hurt sync, "likely because too much identity information reduces the work done by audio-to-lips".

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
