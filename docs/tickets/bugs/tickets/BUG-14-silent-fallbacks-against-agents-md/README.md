# BUG-14: Silent fallbacks against AGENTS.md's fail-fast rule

| | |
|---|---|
| **Type** | Bug (hygiene: [AGENTS.md](../../../../../AGENTS.md), "Fail Fast — No Silent Degradation Fallbacks") |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §5 item 8 |
| **Affects** | Any run where an input is missing: it trains on a substitute without saying so |
| **Depends on** | |
| **Related** | [BUG-01](../BUG-01-the-ema-models-never-update-their-batchnorm-statistics/README.md) (the EMA name skip), [BUG-02](../BUG-02-inference-crops-the-mouth-with-a-different-box/README.md) (the default mouth box), [BUG-12](../BUG-12-stage-2-never-finds-source-indices/README.md) (the missing source indices) |
| **Estimate** | Half a day |
| **Status** | Open |

## Motivation

AGENTS.md: a required input that is missing is a hard error, never a zero tensor, random weights or a default. The audit found five places that substitute silently; three are fixed by their own tickets (see Related). The other two:

1. **LipsChange falls back to a lips encoder with random weights** when the reconstruction checkpoint's encoder is missing (`lipschange_trainer.py:476-486`).
2. **LipsChange falls back to zero blendshapes** (`lipschange_trainer.py:190-191`).
3. **Preprocessing writes a zero landmark placeholder** for a frame without a face (`character_data_pipeline.py:379`).

DA-01 (2026-12-07) found two more in preprocessing, where a step fails late or names the wrong cause:

4. **A character is written without audio.** When mel or waveform extraction fails, `prepare_character` logs the error and returns from that step (`character_data_pipeline.py:464-466` and `:538-540`). The run carries on, and only `--validate-only` later reports "Mel spectrograms not found" and 0 Stage 2 sequences.
5. **`extract_blendshapes` blames the MediaPipe version for any failure.** It catches every exception from the Task API path and reports "blendshape extraction requires mediapipe >= 0.10 with Task API" (`extract_blendshapes.py:139-147`). On Trainer-1 the real cause was a missing system library (`libGLESv2.so.2`) under MediaPipe 1.3.0.

SU-02 (2026-12-07) fixed items 4 and 5 (commit `f31f6a9`) and found three more of the same kind:

6. **A face-model failure becomes "no face" on every frame.** `FaceExtractor.extract` catches every exception per frame, logs it and returns a failed result (`face_extraction.py:254-259`). A CUDA error in the middle of a run would mark every remaining frame as faceless, and the run would finish.
7. **`prepare_character` carries on after other failed steps.** Reference selection, the Stage 1 and Stage 2 splits and the metadata still log an error and go on (`character_data_pipeline.py:623`, `prepare_character.py:358`).
8. **Validation passes a character with 0 Stage 2 training chunks.** It only warns (`character_data_pipeline.py:837-838`, `:1052`). SU-02's test clip had 0, because the Stage 1 split is random per frame ([BUG-07](../BUG-07-validation-is-neither-fixed-nor-held-out/README.md)).

Found on 2026-12-11, reading the training strategies:

9. **`create_strategy` ignores a keyword it does not know** (`training_strategy.py:760`, `**kwargs` read with `kwargs.get`). A misspelt or unsupported keyword builds the strategy with that setting's default, without a word. Its one caller (`Stage1Trainer`, `stage1_trainer.py:237`) passes only names it knows, so no run has been affected.

The audits of Stage 1.5 and Stage 2 (2026-12-12) found more. Items 1 and 2 are fixed by [BUG-21](../BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md): LipsChange takes R_φ's own encoder or stops, and a batch without blendshapes raises. BUG-21 also made the EMA refuse to start when a trainable parameter has no EMA counterpart. Before, it skipped that parameter silently.

10. **Stage 2's dataset uses Stage 1's splits when its own are missing**, with a warning (`audio_predictor_dataset.py:133-138`). That one is [BUG-24](../BUG-24-stage-2-s-splits-ignore-stage-1-s-and-its-validation-follows-noise/README.md)'s.
11. **Stage 2 interpolates its targets** when the frame counts of audio and targets differ by up to 2 (`audio_predictor.py:313-326`). The check is an `assert`, which `python -O` removes.
12. **Stage 2 cuts z_t to the hidden width** with a warning when z_lips is wider (`audio_predictor.py:179-186`). No config reaches it today (32 against 256).
13. **Stage 2's dataset pads short audio with zeros** (`audio_predictor_dataset.py:278`).
14. **A voice-activity error counts the frame as silence** (`audio_quality.py:115-119`).
15. **`train_stage2` takes `lips_encoder_final.pt`** when `lips_encoder_best.pt` is missing (`train_stage2.py:133`); [BUG-22](../BUG-22-nothing-ties-an-editor-to-its-lips-encoder/README.md) replaces the search.
16. **An editor checkpoint without its model settings loads with defaults** (`visual_editor.load_checkpoint`, `.get(..., 32)` and the like), and so does a lips encoder's (`flashlips_encoder.py:416-421`).

**Example.** LipsChange with a random-weight lips encoder trains to completion with a falling loss: z_lips is noise, so the editor learns to ignore it, and the mouth stops following anything.

## What changes

1. Each of the three raises with a message saying what is missing and what to run.
2. A frame with no face is dropped from the dataset (its index recorded), not given zero landmarks.
3. A failed audio step stops `prepare_character` with the error. `extract_blendshapes` re-raises the original exception instead of naming a version. (Done in SU-02.)
4. A face-model error stops face extraction; a frame without a face is still a normal result. The steps in item 7 raise. Validation fails a character with no Stage 2 training chunk.
5. `create_strategy` raises `TypeError` on a keyword outside the ones its docstring lists.

## Tests

- Each of the three missing inputs raises with that message.
- A video whose audio cannot be read stops `prepare_character`; a MediaPipe import or runtime error reaches the caller unchanged.
- `create_strategy` with an unknown keyword raises.

## Done when

- [ ] The tests pass; a search for `zeros` and `random` fallbacks in `scripts/training` and `scripts/data` finds no other silent substitute.
