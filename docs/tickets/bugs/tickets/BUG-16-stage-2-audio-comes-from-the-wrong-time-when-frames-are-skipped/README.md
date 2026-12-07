# BUG-16: Stage 2's audio comes from the wrong time when frames are skipped

| | |
|---|---|
| **Type** | Bug |
| **Found in** | [DATASET.md](../../../research/DATASET.md) §2 (RS-04), from reading the code; re-read by the main session |
| **Affects** | Stage 2 training data (`audio/waveform_16khz.npy`) for any source at 37.5 fps or more (50, 60 fps), where `frame_skip` is 2 or more. Sources at 25, 29.97 or 30 fps have `frame_skip` 1 and are not affected |
| **Depends on** | |
| **Related** | [BUG-17](../BUG-17-the-frame-rate-is-neither-normalised-nor-tracked-per-video/README.md), [BUG-12](../BUG-12-stage-2-never-finds-source-indices/README.md) |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-07) |

## Motivation

Frame extraction keeps every `frame_skip`-th frame and records for each kept frame `logical_frame_idx = frame_idx // frame_skip` (`character_data_pipeline.py:363`, `:382`). That index counts frames at the reduced rate. The mel path uses it correctly: it indexes mel features that were aligned at `effective_fps` (`:459-476`). The raw-waveform path, which Stage 2 trains on, turns the same index into a time by dividing by the **original** fps: `timestamp = source_idx / original_fps` (`:556-559`). Its comments (`:513`, `:544`, `:554`) say the indices are "in original timebase"; they are not.

**Example.** A 50 fps source gives `frame_skip = 2`. The frame kept at 20.0 s is original frame 1000, so its index is 500. Its audio is taken from 500 / 50 = 10.0 s. Every frame gets the audio from half its real time, so the offset grows through the clip: 90 s by the end of a 3-minute clip. Stage 2 learns to map audio to mouths it has nothing to do with, while Stage 1 (which does not use the waveform) looks fine.

## What changes

1. The waveform path uses the index's own timebase: a kept frame with index `i` is at `i / effective_fps` seconds (equal to `i * frame_skip / original_fps`).
2. The comments and docstrings that say the indices are in the original timebase describe what the indices are.

## Tests

- A synthetic 50 fps clip with a click at known times: the waveform segment of the frame at each click contains the click. The same test at 25 fps passes before and after the fix.

## Done when

- [x] The test passes at 25 fps and at 50 fps.

## What was done

- `scripts/preprocessing/character_data_pipeline.py`:
  - `_extract_and_save_raw_audio` starts frame i's segment at sample `round(i × 16000 / effective_fps)`.
  - Neither audio step takes the original frame rate any more. It was used only for that time.
  - The docstrings and comments say what the indices are: the index among the kept frames, `effective_fps` apart.
  - With [BUG-17](../BUG-17-the-frame-rate-is-neither-normalised-nor-tracked-per-video/README.md), every segment is `sample_rate / target_fps` samples long (640), the same for every video.
- Test: `scripts/tests/test_stage2_data.py::test_each_click_is_in_the_waveform_segment_of_its_frame[25]` and `[50]`.
  - A 6 s clip with one-sample clicks at 1.01, 2.53 and 4.07 s.
  - Exactly the segments of the frames at those times (25, 63 and 101) hold a click. At 50 fps the code before the fix put each click in the frames at twice its time.
- DA-01's `obama_bench_*` characters are at 25 fps (`frame_skip` 1) and are not affected.
