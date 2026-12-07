# BUG-04: The "causal" TCN of Stage 2 is not causal

| | |
|---|---|
| **Type** | Bug (the design's own intent: a causal, streamable Stage 2) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §2 "Stage 2 model", §3 E5 (experiment E05) |
| **Affects** | Audio-driven expressiveness; streaming (the output depends on how the audio is chunked) |
| **Depends on** | |
| **Related** | [EX-12](../../../experiments/tickets/EX-12-pretrained-streaming-speech-features/README.md) (compares this front end, once causal, with pretrained ones) |
| **Estimate** | Half a day |
| **Status** | Open |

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

- [ ] Both tests pass.
- [ ] Stage 2 retrained once on the fixed model, since its weights are not compatible with the change.
