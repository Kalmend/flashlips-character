# BUG-04: The "causal" TCN of Stage 2 is not causal

| | |
|---|---|
| **Type** | Bug (the design's own intent: a causal, streamable Stage 2) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §2 "Stage 2 model", §3 E5 (experiment E05) |
| **Affects** | Audio-driven expressiveness; streaming (the output depends on how the audio is chunked) |
| **Depends on** | |
| **Related** | [EX-12](../../../experiments/tickets/EX-12-pretrained-streaming-speech-features/README.md) (compares this front end, once causal, with pretrained ones) |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-07); Stage 2 needs retraining |

## Motivation

The README describes Stage 2 as a "Causal TCN", which is what a streaming avatar needs: a frame's mouth must depend only on audio up to a fixed look-ahead. Each TCN block uses `nn.GroupNorm(32, channels)` (`scripts/models/audio_predictor.py:53-54`), which normalises over the time axis as well as the channels. Every frame's output then depends on the statistics of the whole chunk, including audio far in the future, and the same audio gives a different mouth depending on chunk length.

**Example.** E05: a perturbation of the audio 2.4 s later still changed frame 0's output, by 2–9% of the largest change. With `GroupNorm` removed, the look-ahead is 80 ms, as the convolutions intend.

## What changes

1. Replace `GroupNorm` over (C, T) with a normalisation that does not mix time steps: LayerNorm over channels per time step, or a causal (cumulative) normalisation.
2. Keep the look-ahead explicit: one config value, checked by a test.

## Tests

- Perturbing the input at time t changes no output before t minus the look-ahead.
- Running a long clip in one chunk and in many chunks of different lengths (with the right context carried over) gives the same output.

## Done when

- [x] Both tests pass.
- [ ] Stage 2 retrained once on the fixed model, since its weights are not compatible with the change.

## What was done

- `scripts/models/audio_encoder.py`: `TimeStepLayerNorm`, a LayerNorm over the channels of each time step. It replaces the four GroupNorms of `AudioCNNEncoder`. Those also normalised over time, so the perturbation test fails with them in place.
- `scripts/models/audio_predictor.py`: `TemporalConvBlock` uses `TimeStepLayerNorm` for both of its norms.
- Why a per-step LayerNorm rather than a causal (cumulative) normalisation: the chunked test rules out the cumulative one. A cumulative norm's statistics run from the chunk's first frame, so a chunk with finite left context cannot reproduce the one-pass output.
- `scripts/models/config.py`: `AUDIO_PREDICTOR_CONFIG.LOOKAHEAD_FRAMES = 3`, the measured look-ahead.
  - The mel window reaches `N_FFT / 2` samples past its centre, and the audio encoder's convolutions are symmetric.
  - Perturbing the audio from the start of frame k first changes frame k − 3.
  - That third frame enters only through the tail of the mel window, a relative change near 1e-5. That is why E05, with a 1e-6 threshold, reported about two frames (80 ms).
- Tests:
  - `test_audio_predictor.py::TestStage2Causality` (2):
    - Perturbing the waveform from frame k changes no output before k − `LOOKAHEAD_FRAMES`, and does change k − `LOOKAHEAD_FRAMES`, so the value is tight.
    - Six chunks of different lengths, each with its past receptive field and the look-ahead as context, give the one-pass output.
  - `test_predictor_causal` and `test_temporal_conv_causal` only checked shapes. They now check that a later change leaves earlier outputs unchanged.
- The model's state-dict keys change (`norm1.norm.weight`), so old Stage 2 checkpoints no longer load. Stage 2 has to be retrained (the second done-when item, not done here).
- **Decided (Oliver, 2026-12-07):** accepted: the per-step LayerNorm, the 120 ms look-ahead, and that old Stage 2 checkpoints no longer load.
