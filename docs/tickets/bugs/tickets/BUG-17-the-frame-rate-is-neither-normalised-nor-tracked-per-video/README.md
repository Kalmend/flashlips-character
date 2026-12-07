# BUG-17: The frame rate is neither normalised nor tracked per video

| | |
|---|---|
| **Type** | Bug (silent fallbacks hide it) |
| **Found in** | [DATASET.md](../../../research/DATASET.md) §2 (RS-04), from reading the code; re-read by the main session |
| **Affects** | Every source not at 25 or 50 fps, including the recommended dataset (the Obama addresses are 29.97 fps); characters built from videos at different frame rates; Stage 2's sequence lengths and silence thresholds |
| **Depends on** | |
| **Related** | [BUG-16](../BUG-16-stage-2-audio-comes-from-the-wrong-time-when-frames-are-skipped/README.md), [BUG-14](../BUG-14-silent-fallbacks-against-agents-md/README.md) |
| **Estimate** | 1 day |
| **Status** | Done (2026-12-07) |

## Motivation

The pipeline is configured for 25 fps (`DEFAULT_TARGET_FPS`, `scripts/data/config.py:61`), but it can only drop whole frames: `frame_skip = max(1, round(original_fps / 25))` (`character_data_pipeline.py:305`). A 25 or 50 fps source ends at 25 fps; a 29.97 or 30 fps source stays at about 30, and 60 fps becomes 30. Nothing warns.

Three things then go wrong without an error:
- **Mixed rates break the waveform file.** Each video's waveform is cut into `int(16000 / effective_fps)` samples per frame (`:550`): 640 at 25 fps, 533 at 29.97. Appending the second video's segments to the first (`:580-582`) raises on the shape mismatch. `process_all_videos` catches the exception, logs it and goes on (`:606-611`), after that video's frames and landmarks were already saved (`:249-265`), so the character ends with more frames than waveform segments.
- **Stage 2 uses one frame rate for all videos.** `create_stage2_splits` takes the first processed video's rates (`:781-787`). If this pipeline object processed no videos itself, it assumes 25.0 for both: `_processing_stats` is only filled while processing (`:285`) and never read back from `metadata.json`.
- **Stage 2's fixed frame counts change meaning.** Sequence lengths and the silence cut are counted in frames (50 frames minimum, chunks near 150, silences over 10 frames), so at 30 fps they are 17% shorter in time than at 25.

**Example.** A character built from the Obama addresses as downloaded runs at 29.97 fps. If one video in the set is 25 fps, its audio is silently missing; if the pipeline is run for Stage 2 separately, Stage 2 treats 29.97 fps data as 25 fps.

## What changes

1. Every frame of a character is at the target rate. A source whose rate is not an integer multiple of the target (within a small tolerance) is an error that gives the `ffmpeg` command to re-encode it to constant 25 fps. Resampling inside `prepare_character` is an alternative; the error is the smaller change.
2. Each video's `original_fps`, `effective_fps` and `frame_skip` are stored in `metadata.json`. Stage 2 reads them from there, and raises if they are missing or differ between videos.
3. No default frame rate anywhere in the path: a missing value is an error (AGENTS.md's fail-fast rule).

## Tests

- A 29.97 fps source raises with the re-encode command; the same clip re-encoded to 25 fps passes.
- Two 25 fps videos: `metadata.json` holds both rates, and Stage 2 run from a fresh pipeline object reads 25 from it.
- Frame and waveform counts are equal after processing several videos.

## Done when

- [x] The three tests pass.

## What was done

**Every frame at the target rate** (item 1). `CharacterDataPipeline._open_video` keeps one frame in `round(original_fps / target_fps)`. If the kept rate is off the target by more than `CONFIG.FPS_TOLERANCE` (0.1 %), it raises `ValueError` before anything is written, with the command to re-encode the video. The command (`ffmpeg -i <video> -vf fps=25 -c:v libx264 -crf 18 -c:a copy <video>_25fps.mp4`) is how DA-01 made its 25 fps copies. The other option, resampling inside `prepare_character`, was not taken: the error is the smaller change.

**The rates in `metadata.json`** (item 2):
- `ProcessingStats` has `frame_skip`.
- `process_video` saves `metadata.json` after each video, so the rates are on disk with the frames. Before, it was written only at the end of `prepare_character`, after the Stage 2 step.
- `scripts/data/character_metadata.py::character_frame_rate(character_dir)` returns the character's `target_fps`, after checking that every video's `effective_fps` is that rate. It raises on a missing file, on a video without `effective_fps`, and on a video kept at another rate.
- `create_stage2_splits` reads the rate this way; there is no 25.0 default and no "first video" any more. `AudioSequencePipeline` and `prepare_stage2_data` lose their `original_fps` argument, which was only logged (`scripts/preprocessing/audio_sequence_pipeline.py`).
- The Stage 2 chunk estimates in `create_stage2_splits` and `validate_output` count `CONFIG.DEFAULT_CHUNK_DURATION_SEC` at the frame rate, instead of a fixed 50.

**No default rate in Stage 2** (item 3). `AudioPredictorDataset` reads the rate from `metadata.json`; its `video_fps` argument, and its guess of the rate from the waveform's shape, are gone. It raises if:
- the rate is not `AUDIO_PREDICTOR_CONFIG.VIDEO_FPS`, the rate the Stage 2 model predicts at;
- the waveform's segments are not `sample_rate / fps` long;
- the frames and the segments differ in number. The zero padding for frames past the waveform's end is gone.

**The waveform.** Every segment is `sample_rate / target_fps` samples long (640), so the files of videos at 25 and 50 fps concatenate. Its timing is [BUG-16](../BUG-16-stage-2-audio-comes-from-the-wrong-time-when-frames-are-skipped/README.md).

**Constants:** `CONFIG.FPS_TOLERANCE` and `FILES.WAVEFORM_FILE`.

**Tests:** `scripts/tests/test_stage2_data.py::TestFrameRate` (4), on videos written with PyAV and a stand-in face extractor:
- A 29.97 fps clip raises with the re-encode command and writes no frame; the clip at 25 fps passes.
- Videos at 25 and 50 fps: `metadata.json` holds (25, 25, 1) and (50, 25, 2) as original fps, effective fps and frame skip. The Stage 2 step of a fresh pipeline object reads 25 from it.
- Three videos at 25, 50 and 25 fps, with three frames without a face: the frames, landmarks, confidences, source indices, mel features and waveform segments all number 147.
- `character_frame_rate` raises on a missing file, a video without `effective_fps`, a 29.97 fps video, and no video.

**Existing characters.** DA-01's `obama_bench_*` metadata records `effective_fps` 25, so Stage 2 reads it without preparing them again.

**Not changed:** `process_all_videos` still logs a failed video and goes on. Nothing in the repo calls it: `prepare_character` loops over `process_video` and stops on an error. It belongs with [BUG-14](../BUG-14-silent-fallbacks-against-agents-md/README.md).
