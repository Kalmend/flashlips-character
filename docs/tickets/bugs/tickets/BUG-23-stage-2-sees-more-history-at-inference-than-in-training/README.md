# BUG-23: Stage 2 sees more history at inference than in training

| | |
|---|---|
| **Type** | Bug (silently wrong results at inference) |
| **Found in** | The Stage 2 audit (2026-12-12) |
| **Affects** | Every audio-driven clip longer than 2 s: audio-to-video and the audio-driven evaluation |
| **Depends on** | |
| **Related** | [BUG-04](../BUG-04-the-causal-tcn-is-not-causal/README.md) (the TCN is causal now), [BUG-13](../BUG-13-there-is-no-working-audio-to-video-path/README.md) (audio-to-video) |
| **Estimate** | Half a day |
| **Status** | In progress (2026-12-12): fix (a) in the code; waits for the first Stage 2 model to be scored |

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

## What changed (2026-12-12): option (a)

1. **Windowed sampling** (`AudioToLipsPredictor.sample(..., window=)`, `window_starts`).
   - Frame k is integrated in the window [k + 4 − 50, k + 3], kept inside the clip. The first 47 frames share the window at the clip's start, and the last 3 the one at its end.
   - All windows are integrated as one batch, in groups of `SAMPLE_WINDOW_BATCH` windows to bound memory.
   - **Why the last 3 frames of a window go unused:** the TCN is causal, so frame k depends only on the window's frames up to k. The window ends 3 frames after k so that frame k sits where a training chunk's frames have their audio look-ahead intact.
2. **The starting noise** is one draw per frame of the clip, from the given generator. A window takes its frames' noise.
3. **The audio features** are computed once for the whole clip and cut into windows.
   - So a window's first frames see real audio where a training chunk's saw padding. This is the side of the mismatch that cannot hurt.
4. **The window comes with the model.**
   - `AudioPipeline(window_frames=)` defaults to the training chunk (`TRAINING_CHUNK_FRAMES`, from `PIPELINE_CONFIG.DEFAULT_CHUNK_DURATION_SEC`).
   - `train_stage2` builds it with its dataset's `chunk_frames` and records that in every checkpoint (`CHUNK_FRAMES_KEY`). `load_audio_pipeline` builds the model with the recorded window, and refuses a checkpoint without one.
   - So a Stage 2 model trained on another chunk length (EX-30) predicts in its own.
5. **A clip no longer than one window** is integrated in one pass, as before.

**The cost.** Each frame's window is integrated in full, so a clip of T frames costs about T − 49 windows of 50 frames per step, against one pass of T frames.
- **Measured** on the laptop's CPU (8 threads), 10 steps, a 2-minute clip (3,000 frames): 54 s windowed, 18 ms a frame, against 0.9 s in one pass.
- **On a GPU** it was not measured. The windows are batched (512 at a time), so it should be far below the editor's time per frame; to be checked when the first Stage 2 model is scored.

**Also fixed (2026-12-13): the audio-driven evaluation edited the clip another way than the Stage 1 evaluation.**
- **What it did:** `evaluation audio` rendered through `audio_to_video.render`. Every frame got one reference, the first frame of the held-out clip's own reference pool. The Stage 1 evaluation draws a reference per frame from the trained character's pool (`--references`). So the two scores differed in more than where the z_lips came from, and a clip without a pool could not be scored at all.
- **What it does now:**
  - The editing step of `run_editor` is its own function, `stage1.edit_clip`, and the audio-driven evaluation calls it with Stage 2's z_lips. Models still load through `audio_to_video.load_models`, with its encoder check.
  - `evaluation audio` takes `--references` (required), `--visual-editor`, `--batch-size`, `--amp` and `--save-dir`, as `stage1` does.
  - So an audio-driven score and the same editor's Stage 1 self-driven score differ only in the source of the z_lips: what Stage 2 loses against the encoder.
- **Test** (`test_evaluation.py`): with Stage 2's z_lips equal to the encoder's, the audio-driven render equals the Stage 1 self-driven render, with the same z_lips and references.

## Tests

All in `test_audio_predictor.py`, `TestWindowedInference`:
- **The windows:** each ends 3 frames after its frame, kept inside the clip.
- **Long clips:** a frame's z_lips from a clip of 300 frames equals its z_lips from its window alone, with the same per-frame noise. The whole-clip pass differs.
- **Short clips:** a clip shorter than, or as long as, one window gives what a single pass gives.
- **Batching:** groups of 7 windows give what one group gives.
- **Causality:** on the windowed path, the first output a perturbation of the audio changes is the look-ahead before it (BUG-04's test).
- **The record** (`test_train_stage2.py`, `test_audio_to_video.py`): checkpoints record `chunk_frames`, and audio-to-video loads with it.

## Done when

- [x] The tests pass.
- [ ] The first Stage 2 model is scored audio-driven on the test clip with this inference.
