# BUG-12: Stage 2 never finds `source_indices.npy`, so chunks can span cuts

| | |
|---|---|
| **Type** | Bug (a silent fallback hides it) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §5 item 2; re-read by the main session |
| **Affects** | Stage 2 training data: audio and mouth sequences that jump across cuts in the source video |
| **Depends on** | |
| **Related** | [BUG-14](../BUG-14-silent-fallbacks-against-agents-md/README.md) |
| **Estimate** | 1 hour |
| **Status** | Open |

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

- [ ] Both tests pass.
