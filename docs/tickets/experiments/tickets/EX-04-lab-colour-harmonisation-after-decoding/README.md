# EX-04: LAB colour harmonisation from a skin ring, after decoding

| | |
|---|---|
| **Type** | Experiment (inference only; no retraining) |
| **Category** | Colour seam |
| **Source** | [LANDSCAPE.md](../../../research/LANDSCAPE.md) §1 item 3, §7.1 items 1 and 7 (VidDub's [color_harmonization.py](https://github.com/LAW1223/VidDub/blob/main/viddub/full_context/color_harmonization.py)) |
| **Depends on** | [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) (checkpoints to run on), [EX-01](../EX-01-an-evaluation-harness/README.md) (seam ΔE) |
| **Related** | [EX-05](../EX-05-source-latents-outside-the-mouth/README.md), [EX-06](../EX-06-colour-augmentation-of-the-whole-stage-1-sample/README.md) (the training-side fix for the same symptom), [EX-07](../EX-07-compositing-where-the-seam-sits/README.md) |
| **Estimate** | 1-2 days |
| **Status** | Proposed (2026-12-07) |

## Motivation

The edited mouth region comes out a different colour from the skin around it. The audit ruled out the SDXL VAE as the cause (round-trip ΔE 1.4, [AUDIT.md](../../../research/AUDIT.md) §1), so the colour comes from what the editor predicts. A post-hoc correction fixes the symptom on any checkpoint without retraining, whatever the cause. If it works well enough, it is the cheapest fix; if the training-side fix (EX-06) works, it may be unnecessary.

**Example.** VidDub, a 2026 dubbing editor, takes the median LAB difference between source and output over skin pixels just outside the edit, and spreads that correction smoothly over the edited region. MuseTalk 1.5 users found that one LAB match over the whole region does not work, because open and closed mouths have different colour statistics, so the anchors must be skin, never the mouth's inside.

## What to try

Port VidDub's harmonisation (about 350 lines of numpy and OpenCV) as a step after decoding:

1. Convert the source crop and the generated crop to LAB.
2. Anchor pixels: cheeks and the upper part of the edit mask, away from the mouth; ignore L outside 35–235.
3. Per frame, the median of source minus generated over the anchors, clipped to (18, 20, 20).
4. Smoothing over time: VidDub uses a centred 9-frame median, which adds 4 frames of latency. Use a causal EMA or a trailing median instead, and compare the two on flicker.
5. Spread a low-frequency correction field (24 px Gaussian, normalised over skin outside the edit) and apply it at 0.90 strength on chroma and 0.35 on luminance, feathered over 18 px.

## How to measure

EX-01's seam ΔE in the skin ring, before and after, on held-out clips self-driven and cross-driven; a flicker measure (frame-to-frame change of the mean ring colour); the time per frame the step adds at 256 px.

## Out of scope

- Retraining. Compositing into the full frame (EX-07).

## Done when

- [ ] Seam ΔE, flicker and added time per frame, with and without the step, are in this ticket.
- [ ] A decision: adopt it, adopt it only as a fallback, or drop it.
