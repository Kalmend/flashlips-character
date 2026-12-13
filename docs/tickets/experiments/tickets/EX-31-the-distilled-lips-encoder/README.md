# EX-31: The distilled lips encoder

| | |
|---|---|
| **Type** | Experiment (a speed-up of the inference path; no quality gain expected) |
| **Category** | Lips representation and expressiveness |
| **Source** | The stages re-read of 2026-12-13 ([PAPER.md](../../../research/PAPER.md), addendum) |
| **Depends on** | A locked-in Stage 1 recipe: [EX-29](../EX-29-a-crop-with-room-below-the-chin/README.md) (the crop), [EX-27](../EX-27-stage-1-on-more-footage-of-the-same-character/README.md) (the footage). It matters only once [EX-13](../EX-13-stage-2-conditioning-from-v3/README.md)'s reference vectors run at inference |
| **Related** | [EX-08](../EX-08-z-lips-as-in-v3/README.md) (the lips vector's shape), [EX-13](../EX-13-stage-2-conditioning-from-v3/README.md) (Stage 2 conditioning) |
| **Baseline** | The lips encoder as it is: blendshapes, an MLP and a mouth-crop CNN, summed into a 32-D z_lips |
| **Estimate** | A day of code; one fine-tune of the locked-in Stage 1 |
| **Status** | Parked (2026-12-13): a speed optimisation. The first end-to-end pass runs without it |

## Motivation

v3 distils its lips encoder so that inference needs no alignment or cropping: "the expression backbone requires several alignment/cropping steps" (§4.2). In v3 the student's job at inference is Stage 2's K reference latents (Fig. 4's caption; [RS-09](../../../research/tickets/RS-09-paper-md-s-addendum-checked/README.md)). Our audio-driven inference runs no lips encoder at all: Stage 2 takes audio alone (`scripts/inference/audio_to_video.py`). Ours needs MediaPipe blendshapes and a mouth crop on every frame it encodes, which today is training, Stage 2's targets and video-driven scoring, all offline. So a student speeds up nothing until reference vectors ([EX-13](../EX-13-stage-2-conditioning-from-v3/README.md)) are computed at inference; nothing in Stage 1, LipsChange or Stage 2 uses it.

**Example.** Today a frame goes through face landmarks, blendshape extraction and a mouth crop before the lips encoder runs. The student would take the frame and return the same 32-D z_lips in one network.

## What changes

A student network (v3 says ResNet-34 in §3.1.1 and ResNet-50 in §4.2, on a face crop or on the full image, input downscaled to 384x384 in §A.1) trained to match the teacher's z_lips. v3 distils it during the last 200k iterations of Stage 1 by "matching the outputs of the full pipeline"; it gives no loss.

Questions v3 leaves open, to settle before building:
1. The loss (L1 or L2 on z_lips, or through the editor's output).
2. Whether the student replaces the mouth crop as well as the blendshapes, or only the blendshapes.
3. Whether Stage 2's training targets come from the teacher or the student.
4. How much the student's error costs: score the editor driven by the student against the editor driven by the teacher on the selection clip.

## Out of scope

A different lips vector (EX-08); a new Stage 1; any quality claim. A student that scores below its teacher is a worse encoder, not a finding.

## Done when

The student's z_lips, run through the locked-in editor, scores within DA-03's noise of the teacher's on the selection clip, and the frames per second of the whole inference path are measured with and without it.
