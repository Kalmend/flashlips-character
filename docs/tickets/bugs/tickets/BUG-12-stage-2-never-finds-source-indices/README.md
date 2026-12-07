# BUG-12: Stage 2 never finds `source_indices.npy`, so chunks can span cuts

| | |
|---|---|
| **Type** | Bug (a silent fallback hides it) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §5 item 2; re-read by the main session |
| **Affects** | Stage 2 training data: audio and mouth sequences that jump across cuts in the source video |
| **Depends on** | |
| **Related** | [BUG-14](../BUG-14-silent-fallbacks-against-agents-md/README.md) |
| **Estimate** | 1 hour |
| **Status** | Done (2026-12-07) |

## Motivation

Preprocessing writes `source_indices.npy` to the character's `landmarks/` folder (`character_data_pipeline.py:415`). The Stage 2 dataset reads it from `frames/` (`audio_predictor_dataset.py:136`), never finds it, logs a warning, and sets `source_indices = None` (`:141-144`), which turns off the check that keeps training chunks inside one continuous stretch of video.

**Example.** Where face detection failed for a few frames, or the source has a cut, a 60-frame training chunk can contain the end of one shot and the start of another: the audio jumps, and so does the mouth, and Stage 2 learns from a sequence that never happened.

## What changes

1. Read the file from where preprocessing writes it, through the same `FILES.SOURCE_INDICES_FILE` constant.
2. A missing file is an error naming the preprocessing command to run (AGENTS.md's fail-fast rule).

## Tests

- After preprocessing a synthetic clip with a gap, the Stage 2 dataset finds the file, and no chunk spans the gap.
- Without the file, the dataset raises.

## Done when

- [x] Both tests pass.

## What was done

- `scripts/data/audio_predictor_dataset.py` reads `landmarks/` + `FILES.SOURCE_INDICES_FILE`, where preprocessing writes it. A missing file raises `FileNotFoundError` naming `prepare_character`.
- With [BUG-17](../BUG-17-the-frame-rate-is-neither-normalised-nor-tracked-per-video/README.md), the dataset also raises when the source indices and the waveform segments differ in number.
- Tests in `scripts/tests/test_stage2_data.py::TestStage2DatasetSourceIndices` (2). A 6 s clip at 25 fps is preprocessed with no face in kept frames 60 to 62:
  - the dataset reads the pipeline's file; its chunks are frames 0-49 and 60-109, and the source indices within each chunk are consecutive (before, they were 0-49 and 50-99, the second across the gap);
  - without the file, the dataset raises.
- **Found, not fixed (for Oliver):** between videos, `_save_landmarks` offsets the next video's source indices by the previous maximum + 1. The first frame of a video therefore looks consecutive to the last frame of the one before, and a chunk, or a Stage 2 sequence, can span two videos. An offset of maximum + 2 would leave a gap. This is the same kind of bug, but outside this ticket's "What changes". Fixed in [BUG-20](../BUG-20-the-videos-of-a-character-run-into-each-other/README.md).
