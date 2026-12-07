# EX-06: Colour augmentation of the whole Stage 1 sample

| | |
|---|---|
| **Type** | Experiment (a training change behind a config flag; the current scope is the incumbent) |
| **Category** | Colour seam |
| **Source** | [AUDIT.md](../../../research/AUDIT.md) §4 C1 (a hypothesis); [PAPER.md](../../../research/PAPER.md) §3 and §4.2 (§A.1's ColorJitter is "for Stage 1", scope not stated); [LANDSCAPE.md](../../../research/LANDSCAPE.md) §7.1 item 3 (X-Dub's identical relighting) |
| **Depends on** | [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) |
| **Related** | [EX-04](../EX-04-lab-colour-harmonisation-after-decoding/README.md) (the post-hoc fix for the same symptom), [D1](../../../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse) |
| **Estimate** | Half a day for the diagnosis; 1 day plus a Stage 1 run per variant if it is needed |
| **Status** | Proposed (2026-12-07) |

## Motivation

ColorJitter is applied only to the frame that feeds the lips encoder (`training_strategy.py`, `gt_for_lips`). This is deliberate (README: "*only* to the frame feeding the lips encoder … forcing z_lips to encode geometry only"), and it is the incumbent ([D1](../../../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)). The audit raises a hypothesis about a side effect: the editor's own inputs and target never change colour, so with one character it **may** learn a fixed mouth colour instead of reading colour from the skin around the mask ([AUDIT.md](../../../research/AUDIT.md) §4 C1). Nobody has tested it. The paper's §A.1 does not settle it either way: it says the jitter is "for Stage 1" without saying which tensors.

**Example.** Train on footage from one lighting setup, then edit a frame from a warmer scene. If the mouth keeps the training footage's colour while the cheeks are warmer, the hypothesis holds. If the mouth turns warmer with the cheeks, it does not, and the colour mismatch has another cause.

## What to try

1. **Test the hypothesis first, on the EX-02 checkpoints** (the audit's test). Apply global brightness and hue shifts to held-out frames, the same shift to the frame and the reference, and compare the mean LAB colour inside the mask with an 8 px ring outside it. **If the mouth follows the shift, stop here:** the incumbent is fine, and the ticket closes with that result.
2. Only if it does not follow:
   - **Variant A, the paper's other reading:** jitter the masked target, the reference and the target with one shared random jitter per sample, keeping the lips-encoder jitter independent. The editor must then take colour from the frame it edits.
   - **Variant B, X-Dub:** relight the input and the target identically, but not the reference, so the editor learns to take light from the frame it edits rather than from the reference.
3. Both variants need pixel-space jitter, so jittered samples cannot use the pre-computed latents: either re-encode them on the fly (slower) or pre-compute a few jittered copies of each frame.

## How to measure

The shift test above (the mouth's colour should track the shift), EX-01's seam ΔE on held-out clips, and mouth opening and Sync-C, to check that colour robustness does not cost expressiveness.

## Out of scope

- Post-hoc correction (EX-04).

## Done when

- [ ] The shift test on the baseline is recorded: does the mouth colour follow a global shift?
- [ ] If it does not: seam ΔE and the shift test for each variant against the incumbent.
- [ ] The incumbent stays unless a variant lowers seam ΔE without losing mouth opening or Sync-C; the outcome is recorded here.
