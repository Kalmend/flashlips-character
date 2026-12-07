# EX-08: The shape of z_lips: the current 32-D sum against v3's 12-D concatenation

| | |
|---|---|
| **Type** | Experiment (a model change behind config; a Stage 1 run per variant; the current 32-D sum is the incumbent) |
| **Category** | Lips representation and expressiveness (touches colour too) |
| **Source** | [PAPER.md](../../../research/PAPER.md) §3 and §4.4 (Fig. 4, §5, Table 5, Table A.3 `d_p = 12`); [AUDIT.md](../../../research/AUDIT.md) §3 E7 and E8 |
| **Depends on** | [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) |
| **Related** | [EX-12](../EX-12-pretrained-streaming-speech-features/README.md) (Stage 2 predicts this vector), [EX-06](../EX-06-colour-augmentation-of-the-whole-stage-1-sample/README.md) (the colour-shift test), [EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md) (the other colour path: the cross sample's target) |
| **Estimate** | 1-2 days, plus a Stage 1 run per variant |
| **Status** | Proposed (2026-12-07) |

## Motivation

The code builds z_lips as the **sum** of two 32-D vectors: a blendshape MLP (`z_main`) and a mouth-crop CNN (`z_add`) (`scripts/models/config.py`: `Z_ADD_DIM`, `Z_LIPS_DIM`; `flashlips_encoder.py`). That follows the formula in the paper's §3.1.1 (commit `b52bcd4`), and it is the incumbent ([D1](../../../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)). The paper contradicts itself, though: its figure, §5 and Table A.3 describe a **12-D** vector, an 8-D expression part and a 4-D residual, **concatenated**. Its Table 5 gives a reason to test the difference: a larger residual improves lip-sync and reconstruction but leaks appearance, most of all past 8-D. With one character, identity leakage does not matter, but colour leakage might, and at inference Stage 2 has to predict this vector from audio, which carries no appearance. Whether any of this holds for one character is what the experiment finds out.

The audit adds one more: the blendshape MLP's first `LayerNorm` makes `z_main` almost blind to the overall size of the blendshape vector at initialisation (scaling the input changed `z_main` by at most 1e-6). "Slightly open" and "wide open" start as the same code, and training has to learn biases to tell them apart ([AUDIT.md](../../../research/AUDIT.md) §3 E7).

**Example.** Table 5: an 8-D expression part with a 4-D residual gives cross-audio LipScore 0.38 at identity 0.80; with a 16-D residual, LipScore 0.40 but identity 0.63.

**What the mouth crop is** (asked by Oliver, 2026-12-07). The detail branch's input is RGB pixels: the bounding box of the mouth mask plus 10% padding, cut from the aligned face and resized to 64×64 (`flashlips_encoder.py:201-236`). The mouth mask covers the whole lower face (mouth, jaw and chin), so the crop holds much more skin than lips. A four-layer CNN with global average pooling reduces it to 32 numbers, which are added to the blendshape branch's 32 (`:40-116`, `:255-270`). Global average pooling passes mean colour and brightness through easily. ColorJitter on this crop in 90% of training samples is the only thing pushing the branch to ignore colour. I

The file's own docstring argues against this branch: neural backbones on a mouth crop "inevitably encode texture, colour, and lighting alongside geometry" (`:14-15`). The branch exists because blendshapes miss detail (the paper's 4-D residual has the same purpose):
- MediaPipe gives no `tongueOut` and no teeth or inner-mouth shape;
- its coefficients may not reach the extremes of a wide-open mouth (unmeasured on our footage);
- the `LayerNorm` above makes z_main nearly blind to their overall size.

Whether blendshapes alone are enough is untested, so variant D tests it, after step 0 measures what the crop contributes.

## What to try

0. **No training, on the EX-02 checkpoints.**
   - **Crop colour:** hold the blendshapes fixed and shift the crop's colour (brightness, hue). Measure how much the output's mouth colour and the seam ΔE move.
   - **z_add ablation:** zero z_add (blendshapes only). Measure how much mouth opening and Sync-C drop.
   - **Coefficient range:** the distribution of MediaPipe's jawOpen and the other mouth coefficients on the dataset, to see whether they reach the extremes.
   If the crop carries colour and adds little motion, variant D is the first to run.
1. **Variant A, the paper:** z_main 8-D, z_add 4-D, concatenated to 12-D. Keep 52 input channels by giving the reference projection 36 channels (4 + 36 + 12; `REF_PROJ_CHANNELS`).
2. **Variant B:** variant A with a residual of 8-D (Table 5's knee), to see the trade-off on one character.
3. **Variant C:** the current 32-D sum, but without the first `LayerNorm` of the blendshape MLP (or with it after a magnitude-preserving layer). Check with a jawOpen ramp from 0 to 0.8 that ‖z_main(x) − z_main(0)‖ grows with the opening.
4. **Variant D, blendshapes only:** no detail branch; z_lips is the blendshape MLP's output. With and without variant C's change.

## How to measure

EX-01 on Stage 1 driven by held-out frames: mouth opening ratio, Sync-C, seam ΔE, LPIPS. The audit's colour-shift test from EX-06 (does the mouth follow a global colour shift?) shows appearance leakage through z_lips. For variant A and B, how well Stage 2 can predict the vector (EX-12).

## Out of scope

- The distilled inference encoder (ResNet-34 in the paper).

## Done when

- [ ] The three variants and the incumbent in one table, on the metrics above.
- [ ] The incumbent stays unless a variant wins on mouth opening or seam ΔE without losing on the others. The outcome is recorded here before Stage 2 work (EX-12, EX-13) starts, since Stage 2 predicts this vector.
