# EX-07: Compositing: the seam away from the lips, and no switch between generated and original frames

| | |
|---|---|
| **Type** | Experiment (a new inference step; no retraining) |
| **Category** | Colour seam |
| **Source** | [LANDSCAPE.md](../../../research/LANDSCAPE.md) §7.1 items 5 and 6; [AUDIT.md](../../../research/AUDIT.md) §2 and §4 C8 (there is no compositing step) |
| **Depends on** | [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md), [EX-01](../EX-01-an-evaluation-harness/README.md) |
| **Related** | [EX-04](../EX-04-lab-colour-harmonisation-after-decoding/README.md), [EX-05](../EX-05-source-latents-outside-the-mouth/README.md) |
| **Estimate** | 1-2 days |
| **Status** | Proposed (2026-12-07) |

## Motivation

The repo outputs the 256×256 aligned face crop and nothing else: there is no step that puts it back into the full frame. `get_inverse_transform` exists in `face_extraction.py` but is unused, and the alignment transforms are not saved ([AUDIT.md](../../../research/AUDIT.md) §2). A streaming avatar needs that step, and where its seam sits decides whether it shows. Any seam seen in full-frame videos so far came from tooling outside this repo.

**Example.** MuseTalk keeps only the lower half of a face-parsing mask, composites in a crop 1.5× larger than the face, and blurs the mask by about 0.1× the crop width, so the seam falls on cheek and neck, far from the lips. LiveTalking's users saw a colour jump at the end of every utterance, where the stream switches from generated frames back to the original video.

## What to try

1. Save each frame's alignment transform in preprocessing, and paste the decoded crop back with the inverse warp.
2. Blend masks: (a) the hard crop square, (b) a feathered lower-face mask, (c) MuseTalk's recipe: a larger crop, the lower half of a face-parsing mask, a blur of about 0.1× the crop width.
3. Silence: (a) switch to the original frames when speech stops, (b) keep running the editor on silence, (c) crossfade over 8–10 frames at each switch.

## How to measure

EX-01's seam ΔE at the paste boundary and in the skin ring; colour change across a speech-to-silence switch; the time per frame the paste-back adds.

## Out of scope

- Colour correction inside the crop (EX-04, EX-05).

## Done when

- [ ] A paste-back step exists and is measured with each mask.
- [ ] The silence handling is chosen, with its measured colour jump.
