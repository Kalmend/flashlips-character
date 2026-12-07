# EX-09: Can the editor open the mouth wider? A gain on the mouth blendshapes, and the mask at full jaw-open

| | |
|---|---|
| **Type** | Experiment (diagnostic; inference only, plus counting frames) |
| **Category** | Lips representation and expressiveness |
| **Source** | [LANDSCAPE.md](../../../research/LANDSCAPE.md) §7.2 items 6 and 7 (Audio2Face-3D's mouth-gain controls; MuseTalk's `bbox_shift`); [AUDIT.md](../../../research/AUDIT.md) §3 E7 and E9 |
| **Depends on** | [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) |
| **Related** | [EX-08](../EX-08-z-lips-as-in-v3/README.md) |
| **Estimate** | 1 day |
| **Status** | Proposed (2026-12-07) |

## Motivation

A muted mouth has two very different explanations: the editor **cannot** render a wider mouth (it never learned to, or the crop and mask leave no room), or it **can** but is never asked to (z_lips arrives too small). A cheap test tells them apart: push the mouth channels past their usual range and see whether the output follows. The answer decides whether to fix the editor or the signal that drives it.

The crop may also limit opening. The audit found the mouth mask touching the bottom edge of the 256 crop on all six test faces, so a wide jaw opening pushes the chin out of the crop, and training frames with large openings are clipped ([AUDIT.md](../../../research/AUDIT.md) §3 E9). MuseTalk's `bbox_shift`, which moves the mask's upper edge, directly changes how far its mouth opens.

**Example.** Audio2Face-3D exposes `lowerFaceStrength`, `lipOpenOffset` and per-blendshape multipliers for exactly this. If multiplying `jawOpen` by 1.5 opens our output's mouth 1.5× wider, the editor is fine and the signal is the problem.

## What to try

1. On the EX-02 Stage 1 checkpoint, driven by held-out frames: multiply the jaw and mouth blendshapes (`jawOpen`, `mouthFunnel`, `mouthPucker`, `mouthStretch*`, `mouthLowerDown*`, `mouthUpperUp*`) by 1.0, 1.25, 1.5 and 2.0, and add the same gain in z_lips space for comparison. The blendshape MLP's `LayerNorm` may cancel a uniform gain (EX-08), so also try a gain on `jawOpen` alone.
2. On the character data: count the frames where any jaw contour landmark lies below y = 250 of the 256 crop (the audit's test), and look at the mouth mask on the widest-open frames.
3. If the crop clips the jaw: re-run preprocessing with more margin below the chin (a smaller face scale in the alignment) and compare mouth opening on the widest frames.

## How to measure

EX-01's mouth-opening ratio for each gain, against the gain; visual artefacts at high gain; the share of frames with a clipped jaw.

## Out of scope

- Shipping a gain as a product setting (that would follow if it works).

## Done when

- [ ] The mouth-opening response to the gain is recorded: does the output follow it, and up to what gain?
- [ ] The share of clipped-jaw frames is known, and whether more margin changes the widest openings.
- [ ] A conclusion: is the muting in the editor, in the signal, or in the crop?
