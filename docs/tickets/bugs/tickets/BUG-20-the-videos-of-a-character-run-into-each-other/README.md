# BUG-20: The videos of a character run into each other

| | |
|---|---|
| **Type** | Bug |
| **Found in** | [BUG-12](../BUG-12-stage-2-never-finds-source-indices/README.md), "Found, not fixed" |
| **Affects** | Every character made from more than one video (the Obama addresses: 310 training videos, 309 boundaries); Stage 2 chunks and sequences, the Stage 1 segment split, and anything that needs to know which video a frame comes from (per-video audio-video offsets, [DA-02](../../../data/tickets/DA-02-each-videos-audio-video-offset/README.md)) |
| **Depends on** | |
| **Related** | [BUG-12](../BUG-12-stage-2-never-finds-source-indices/README.md), [BUG-16](../BUG-16-stage-2-audio-comes-from-the-wrong-time-when-frames-are-skipped/README.md), [BUG-17](../BUG-17-the-frame-rate-is-neither-normalised-nor-tracked-per-video/README.md), [DA-02](../../../data/tickets/DA-02-each-videos-audio-video-offset/README.md) |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-07) |

**Decision (Oliver, 2026-12-07):** fix it now, before the addresses are prepared as one character.

## Motivation

`source_indices.npy` holds, for each saved frame, its index among its video's kept frames. Stage 2 trusts it for continuity: two saved frames are neighbours in time when their source indices differ by 1 (`create_continuous_chunks`, `find_continuous_sequences`). Between videos, `_save_landmarks` moved the next video's indices by the previous maximum + 1 (`character_data_pipeline.py:514-519` at `98e24b9`). The first frame of a video therefore looked like the next frame after the last frame of the video before it.

What follows, without an error:
- **A Stage 2 chunk can span two videos.** `AudioPredictorDataset` cuts the training frames into chunks of 50 consecutive source indices. A chunk across a boundary feeds the temporal model 2 s of "continuous" audio and mouths that jump from one recording to another.
- **A Stage 2 sequence can too.** `AudioSequencePipeline.create_audio_aware_sequences` splits at gaps in the source indices; there was none between videos. The silence split cuts there only when the boundary happens to be silent.
- **The Stage 1 segment split ignores videos.** Its segments of consecutive frames were counted over the whole character, so a val or test segment could take the end of one video and the start of the next, and the gap around it removed frames of the neighbouring video.
- **Nothing records where each video's frames are.** `metadata.json` held each video's frame count, but not which frames, so a per-video property (DA-02's audio-video offset) cannot be applied to existing frames.

**Example.** A character of two addresses, of 75 and 100 frames: frames 0-74 have source indices 0-74, and frames 75-174 have 75-174. The Stage 2 dataset cuts its training frames into chunks of 50: 0-49, then 50-99, whose last 25 frames are the second address.

## What changes

1. A chunk, a Stage 2 sequence or a Stage 1 segment can never cross from one video into another.
2. Each video's frames are recorded in `metadata.json`.
3. Every consumer of the source indices is checked: chunking, the Stage 2 dataset, `audio_sequence_pipeline`, the Stage 1 split. Each frame's audio must come from its own video at its own time, and no VAD or sequence detection may cross a boundary.
4. Tests on a synthetic character of two videos.

## Tests

- Two videos through `process_video` (25 and 50 fps, a click in each audio, stated audio-video offsets): the source indices leave a gap between them, `metadata.json` records each video's frames, each frame's waveform segment holds its own video's click, and the frames at the boundary without audio borrow nothing from the other video.
- No Stage 2 sequence and no Stage 2 chunk spans the two videos.
- The Stage 1 segment split with several videos: whole segments of one video, and the gap kept within a video.
- A video already part of the character is refused.
- A character of several videos recorded without the layout must be prepared again.

## Done when

- [x] The tests pass.
- [x] The audit's result is recorded below.

## What was done

**The mechanism: a gap in the source indices, and each video's layout in `metadata.json`.**
- `_save_landmarks` moves each new video's source indices to the previous maximum + 1 + `CONFIG.VIDEO_SOURCE_INDEX_GAP` (1), and returns that offset. The first frame of a video is never consecutive with the last frame of the one before.
- `process_video` records, under the video's `processing_stats`, `first_frame` (its first frame file) and `source_index_offset` (what was added to its indices), next to `processed_frames`.
- `scripts/data/character_metadata.py::source_videos(character_dir)` returns the videos in frame order as `SourceVideo(path, first_frame, n_frames, source_index_offset, effective_fps, av_offset_frames, av_offset_method)`, and checks that the videos' frames follow one another.

Why this mechanism. Every consumer that decides continuity compares source indices (`prev + 1`): the Stage 2 dataset's chunks, the Stage 2 sequences, the chunk estimates in `create_stage2_splits` and `validate_output`. With the gap they are all correct without a change to their code, and so is any later code that uses the same test. The alternatives each need every such consumer changed: a separate `video_ids.npy` that each one must also read, or per-video files. The layout in `metadata.json` serves the code that needs to know a frame's video: the Stage 1 split, the audio redo and the evaluation clip (DA-02). A gap of 1 is enough because continuity means a difference of exactly 1. A face-detection failure leaves the same kind of gap inside a video.

**The audit.**

| Consumer | How it stays within a video |
|---|---|
| `utils/chunking.create_continuous_chunks` (Stage 2 dataset) | A chunk needs consecutive source indices; the gap breaks it |
| `AudioPredictorDataset` | As above. It also sorts its frame indices (below) and leaves out frames without audio (DA-02) |
| `AudioSequencePipeline.create_audio_aware_sequences` | `find_continuous_sequences` splits at the gap; the sequences also break around frames without audio |
| WebRTC VAD (`detect_audio_presence_webrtc`) | Runs on each frame's own 640 samples, cut into 30 ms chunks (the last one zero-padded), so no VAD frame mixes two frames, let alone two videos. The silence split works within a sequence |
| `validate_audio_video_sync` | Checks counts and monotonic source indices only; the gap keeps them monotonic |
| Stage 1 `segment_split` | Takes each video's frame count (`source_videos`): each video is cut into its own segments (its last may be shorter), and the gap around val and test is counted within the video only. With one video the result is as before |
| Each frame's audio | `_video_audio` reads one video's track at that video's own kept-frame indices (before the offset is added), so a frame's audio is always its own video's. With DA-02 a frame whose shifted window falls outside its track gets no audio; it never borrows the next video's |
| `evaluation/clip.py::load_clip` | Requires a one-video clip, and subtracts the video's `source_index_offset` before reading its audio |
| Stage 2 chunk estimates (`create_stage2_splits`, `validate_output`) | Pass the source indices to `create_continuous_chunks`; `validate_output` no longer drops the estimate when the indices look "nonsensical" |

**Found on the way and fixed:**
- **The Stage 2 dataset crashed on real splits.** `create_temporal_splits` writes the sequences of a split in shuffled order, one per line; `AudioPredictorDataset` flattened them as written, and `create_continuous_chunks` raises "frame_indices must be sorted". The only Stage 2 training test used a single sequence. The dataset now sorts the frame indices (`test_no_stage2_chunk_spans_two_videos` lists its sequences out of order).
- **A video could be added twice.** `process_video` refuses a video already recorded in the character (this run's or `metadata.json`'s), and says to start again with `--clean`.
- **A second run without `--clean` wrote over the first video's frames.** A new pipeline object started its frame counter at 0, so the next video's crops were saved as `000000.png` onward, over the existing ones, while its landmarks and audio were appended after them. The pipeline now counts the frames already on disk (`landmarks.npy`) when it starts, and `create_train_val_split` reads the videos from `metadata.json` instead of the counter.

**Existing characters.** A character with one video and no layout in `metadata.json` (DA-01's `obama_bench_train` and `obama_bench_test`) is read as before: its frames start at 0 and its source indices are its own. A character of several videos without the layout raises with the command to prepare it again: its source indices run from one video into the next and cannot be repaired from what was saved.

**Found, not fixed:** `extract_blendshapes.py` fills the rows of frames where MediaPipe found no face from the nearest valid row, forward and then backward over the whole character. A failure on the first frames of a video can take the blendshapes of the previous video's last frame. It is one frame's interpolation source, not a sequence, and only where detection fails at a video's start; it belongs with the blendshape step, not here.

**Constants:** `CONFIG.VIDEO_SOURCE_INDEX_GAP`, `FILES.HAS_AUDIO_FILE` (DA-02).

**Tests** (in `scripts/tests/`):
- `test_stage2_data.py::TestVideoBoundaries` (9): the two-video layout and audio above; a duplicate video refused, in the same run and from `metadata.json`; no Stage 2 sequence across the boundary, with and without offsets (VAD stubbed to speech everywhere, so only the boundary and frames without audio can cut); no Stage 2 chunk across it (videos of 75 and 100 frames, whose boundary is not a multiple of the chunk length); `make_synthetic_character --videos 2` lays its videos out the same way; the dataset leaves out frames without audio and refuses audio cut without a recorded offset; several videos without a layout raise.
- `test_data_pipeline.py::TestTrainValSplit::test_with_several_videos_segments_and_gaps_stay_within_a_video`: over 20 seeds, val and test are whole segments of one video, training is every frame at least the gap from a held-out frame of its own video, and at least one seed puts a held-out segment at a video's end next to a training frame of the next video. The single-video split tests read their video from `metadata.json`.

`make_synthetic_character` takes `--videos N` and writes the same layout, so training smoke tests can use a character of several videos.
