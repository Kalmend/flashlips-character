# BUG-23: Stage 2 sees more history at inference than in training

| | |
|---|---|
| **Type** | Bug (silently wrong results at inference) |
| **Found in** | The Stage 2 audit (2026-12-12) |
| **Affects** | Every audio-driven clip longer than 2 s: audio-to-video and the audio-driven evaluation |
| **Depends on** | |
| **Related** | [BUG-04](../BUG-04-the-causal-tcn-is-not-causal/README.md) (the TCN is causal now), [BUG-13](../BUG-13-there-is-no-working-audio-to-video-path/README.md) (audio-to-video) |
| **Estimate** | Half a day |
| **Status** | Open (2026-12-12): fix (a) proposed below |

## Motivation

Stage 2's predictor is a causal TCN of 6 blocks, each two convolutions of kernel 3, dilated 1, 2, 4, 8, 16 and 32 (`audio_predictor.py`, `AUDIO_PREDICTOR_CONFIG`). Its receptive field is 1 + 4 × 63 = 253 frames, about 10 s.

**It trains on chunks of 50 frames** (`DEFAULT_CHUNK_DURATION_SEC = 2`), each run alone:
- An output frame sees at most 49 real frames before it; the rest is zero padding.
- Each convolution of the d=32 block reaches back 64 frames, which a 50-frame chunk never fills. Its outer tap therefore gets no gradient and keeps its random initial weights (checked with a small backward pass).
- The audio encoder also pads the chunk's end, so the last ~3 frames of a chunk get padding where their 120 ms of look-ahead would be.

**Inference runs the whole clip in one pass** (`audio_to_video.predict_z_lips` → `AudioPipeline.inference`). From the 50th frame on, every frame sees real features through those untrained taps.
- **Example (the audit):** with the same weights, the last frame's z_lips differs by 27% between a 50-frame window and a 300-frame pass over the same audio.
- So every frame after the first 2 s of a clip comes from inputs the model never saw in training.

The flow-matching sampler adds to this. A whole-clip pass integrates one ODE over all frames jointly, whereas training's noisy z_t always spanned one 50-frame chunk.

## Options

**(a) Infer in windows of the training length (proposed).**
- Each frame t is predicted by the window that ends 3 frames after it ([t − 46, t + 3]), so it sees 46 frames of history and its 3 frames of look-ahead, as a frame inside a training chunk does.
- The audio features are computed once for the clip, and the windows are batched: one batched TCN pass per ODE step.
- **Smoothness:** each frame's starting noise is drawn once per frame of the clip, not per window, so neighbouring windows start from the same noise and their outputs move together.
- The paper's Stage 2 streams in fixed windows too (60 frames). Training does not change.

**(b) Train with the full history.**
- Each chunk gets 253 frames of left context, with the loss on its own frames only.
- This changes training and needs sequences of more than 10 s. Today's are cut at every silence over 0.4 s, and most are shorter ([EX-30](../../../experiments/tickets/EX-30-stage-2-s-training-data/README.md)).

**(c) Shrink the receptive field** to the chunk length (fewer or smaller dilations). This is an architecture change, an experiment, not a fix.

## What changes

(a), unless Oliver prefers another:
1. `AudioPipeline.inference` predicts in windows of the training chunk length, keeping each window's frame at the look-ahead's distance from its end. The first frames of a clip take the window from the clip's start.
2. The initial noise is one draw per frame of the clip, from the given generator.
3. The window length comes from the training chunk (`PIPELINE_CONFIG.DEFAULT_CHUNK_DURATION_SEC`), and the look-ahead from `AUDIO_PREDICTOR_CONFIG.LOOKAHEAD_FRAMES`. Neither is repeated.

## Tests

- **Long clips:** a frame's z_lips from a clip of 300 frames equals its z_lips from the same frame's window alone, with the same per-frame noise.
- **Short clips:** a clip shorter than one window gives what a single pass gives.
- **Causality:** no output depends on audio more than the look-ahead after it (BUG-04's test, on the windowed path).

## Done when

- [ ] The tests pass.
- [ ] The first Stage 2 model is scored audio-driven on the test clip with this inference.
