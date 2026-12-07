# EX-14: NVIDIA Audio2Face-3D drives the blendshape branch

| | |
|---|---|
| **Type** | Experiment (an alternative Stage 2; inference first, then possibly training on our data) |
| **Category** | Audio (Stage 2) |
| **Source** | [LANDSCAPE.md](../../../research/LANDSCAPE.md) §1 item 5, §6 (Audio2Face-3D row), §7.2 item 6 |
| **Depends on** | [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md); the vector's shape from [EX-08](../EX-08-z-lips-as-in-v3/README.md) |
| **Related** | [EX-12](../EX-12-pretrained-streaming-speech-features/README.md) (the other Stage 2 route), [EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md) (mouth gain) |
| **Estimate** | 3-4 days |
| **Status** | Proposed (2026-12-07) |

## Motivation

The editor's expression branch already takes 52 ARKit blendshapes (from MediaPipe at training time). NVIDIA's Audio2Face-3D turns streaming audio into ARKit blendshapes, tongue included, and is open: MIT SDK, Apache-2.0 training framework, and models under a licence that allows commercial use. It can be trained on our own data (50–70 sentences per actor, about 30–40 minutes on an A6000), runs at 453 fps on a 4090 (v2.3), and has explicit mouth-gain controls. Instead of predicting z_lips from audio, Stage 2 could predict blendshapes with a mature, speaker-independent model, and the editor would turn them into a mouth.

**Example.** v2.3 uses a 0.52 s audio window with no dependence on past or future poses; its `lowerFaceStrength`, `lipOpenOffset` and per-blendshape multipliers make the mouth's amplitude a setting, not a training outcome.

## What to try

1. Run stock Audio2Face-3D v2.3 on held-out audio of the character and on another speaker; compare its blendshapes with MediaPipe's on the same frames (correlation per channel, range of `jawOpen`). The two come from different solvers, so a mapping (per-channel affine fit on the training data) may be needed.
2. Drive the editor's blendshape branch with them. The open problem: z_lips is `z_main` (from blendshapes) plus `z_add` (from the mouth crop), and audio gives no mouth crop. Options: drop `z_add` (EX-08 variant with a 0-D residual), or predict `z_add` from audio with a small head, or train the editor with `z_add` dropped out.
3. If the stock model fits poorly, train Audio2Face-3D on the character's own audio and MediaPipe blendshapes with NVIDIA's training framework.

## How to measure

EX-01's Sync-C and mouth opening, self- and cross-driven, against the EX-12 result; the audio-to-first-frame latency; the effect of the mouth-gain controls.

## Out of scope

- A 3D renderer: the editor stays the renderer.

## Done when

- [ ] The blendshape comparison between Audio2Face-3D and MediaPipe is recorded.
- [ ] The full pipeline with Audio2Face-3D against EX-12's best, self- and cross-driven.
- [ ] A decision: Audio2Face-3D, our own Stage 2, or neither.
