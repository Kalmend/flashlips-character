# EX-03: Other editors on the same footage: ComplexSync and MuseTalk 1.5

| | |
|---|---|
| **Type** | Experiment (running other projects; no change to this code) |
| **Category** | Measurement |
| **Source** | [LANDSCAPE.md](../../../research/LANDSCAPE.md) §1 items 2 and 6, §3.1, §3.2 |
| **Depends on** | [EX-01](../EX-01-an-evaluation-harness/README.md), [RS-04](../../../research/tickets/RS-04-a-training-dataset-with-a-quality-bar/README.md) |
| **Related** | [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) |
| **Estimate** | 2 days |
| **Status** | Proposed (2026-12-07) |

## Motivation

We don't know whether the two symptoms come from flash-lips' training or from the design every VAE-latent mouth editor shares. Running two other editors on the same footage answers that. If a generic, untrained-on-this-character editor already beats flash-lips on mouth opening and seam colour, the cause is in how flash-lips is trained, not in the design (LANDSCAPE §1 item 2).

**Example.** MuseTalk users report the same colour mismatch between the upper and lower face after training it themselves ([#81](https://github.com/TMElyralab/MuseTalk/issues/81)). If stock MuseTalk shows it on our footage too, the seam is a property of latent mouth editing and needs a compositing fix (EX-04, EX-05, EX-07), not a training fix.

## What to try

- **ComplexSync, the one-step model** ([repo](https://github.com/Playmate111/ComplexSync), Apache-2.0 code, weights licence not stated). The closest open analogue of flash-lips: SD VAE, a UNet, Whisper-tiny audio, distilled to one step, 512 px. Inference only; it processes 16-frame windows.
- **MuseTalk 1.5** ([repo](https://github.com/TMElyralab/MuseTalk), MIT). The proven real-time baseline: 72 fps on a 4090, per frame, with a feathered lower-half face-parsing mask.
- Both stock, on RS-04's held-out clips, with the clip's own audio and with another speaker's. Measure with EX-01: Sync-C/D, mouth opening, seam ΔE, fps on the 4090/5090 or the EC2 GPU.
- **Later:** Lip Forcing 1.3B, when its weights are out (the only open causal streaming video-to-video editor).

## Out of scope

- Fine-tuning either editor on the character. Integrating either into this repo.

## Done when

- [ ] A table in this ticket: flash-lips baseline (EX-02), ComplexSync, MuseTalk 1.5 and the ground truth, on every EX-01 metric, self-driven and cross-driven.
- [ ] A one-paragraph conclusion: training problem, design problem, or both, per symptom.
