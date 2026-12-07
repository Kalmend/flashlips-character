# EX-12: Pretrained streaming speech features instead of mel + TCN

| | |
|---|---|
| **Type** | Experiment (a new Stage 2 audio front end behind config; a Stage 2 run per variant; mel + causal TCN is the incumbent) |
| **Category** | Audio (Stage 2) |
| **Source** | [LANDSCAPE.md](../../../research/LANDSCAPE.md) §1 item 5, §7.3; [AUDIT.md](../../../research/AUDIT.md) §2 and §3 E5; [PAPER.md](../../../research/PAPER.md) §3 (the paper uses wav2vec 2.0) |
| **Depends on** | [BUG-04](../../../bugs/tickets/BUG-04-the-causal-tcn-is-not-causal/README.md) (the incumbent must be causal before it is compared), [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md); the vector's shape from [EX-08](../EX-08-z-lips-as-in-v3/README.md) |
| **Related** | [EX-13](../EX-13-stage-2-conditioning-from-v3/README.md), [EX-14](../EX-14-audio2face-3d-drives-the-blendshape-branch/README.md) |
| **Estimate** | 2-3 days, plus a Stage 2 run per variant |
| **Status** | Proposed (2026-12-07) |

## Motivation

Stage 2 predicts z_lips from an 80-bin mel spectrogram through a 1D CNN and a causal dilated TCN (`audio_encoder.py`, `audio_predictor.py`). That is a deliberate choice (README), cheap and streamable, and it is the incumbent ([D1](../../../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)). Every editor on RS-02's shortlist uses a pretrained speech encoder instead (Whisper-tiny, wav2vec 2.0 or HuBERT), and so does the paper (wav2vec 2.0). RS-02's hypothesis, not yet tested: mel features carry more of the speaker's identity than these encoders, so a Stage 2 trained on one voice may generalise worse when another speaker drives the character, which the use case needs.

The incumbent has a bug that has to be fixed before it is compared: its `GroupNorm` over time makes the "causal" TCN non-causal ([BUG-04](../../../bugs/tickets/BUG-04-the-causal-tcn-is-not-causal/README.md)). With that fixed its look-ahead is 80 ms, which may be short for mouth shapes that start before the sound ([AUDIT.md](../../../research/AUDIT.md) §3 E5).

**Example.** Ditto streams HuBERT with a fixed KV cache (`hubert_streaming_fix_kv.onnx`); FlashHead keeps an 8 s cached context; Fallingwater measured the sync cost of zero look-ahead (0.509 against 0.625 with 5 frames).

## What to try

1. **Diagnose the baseline first** (the audit's test, no decoding): on held-out clips, the per-dimension standard deviation over time of predicted z_lips against the target z_lips. A ratio well below 1 means Stage 2 mutes.
2. **Front ends**, each against the incumbent (mel + TCN, with BUG-04 fixed): streaming HuBERT with a KV cache (Ditto's export), wav2vec 2.0 (the paper's), Whisper-tiny (MuseTalk, ComplexSync). Pre-compute the features once per clip for training.
3. **Look-ahead:** 0, 80, 200 and 400 ms, to measure the latency and sync trade-off, for the incumbent as well.

## How to measure

The z_lips variance ratio, EX-01's Sync-C and mouth opening on the full pipeline, self-driven and **cross-driven by another speaker**, and the audio-to-first-frame latency.

## Out of scope

- The paper's other Stage 2 conditioning (EX-13). Audio2Face-3D (EX-14).

## Done when

- [ ] The baseline's variance ratio is recorded.
- [ ] Each front end and look-ahead against the incumbent, self- and cross-driven, with latency and frames per second.
- [ ] The incumbent stays unless a pretrained front end wins on cross-driven Sync-C or mouth opening within the latency and speed budget; the outcome and the look-ahead budget are recorded here.
