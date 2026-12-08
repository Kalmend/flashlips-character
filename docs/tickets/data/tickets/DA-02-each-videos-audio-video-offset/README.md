# DA-02: Each video's audio-video offset

| | |
|---|---|
| **Type** | Data |
| **Depends on** | [EX-01](../../../experiments/tickets/EX-01-an-evaluation-harness/README.md) (the SyncNet port and its sign convention), [BUG-20](../../../bugs/tickets/BUG-20-the-videos-of-a-character-run-into-each-other/README.md) (where each video's frames are) |
| **Related** | [DA-01](../DA-01-the-obama-addresses-on-the-trainers/README.md); [EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md), "Before Stage 2"; [BUG-16](../../../bugs/tickets/BUG-16-stage-2-audio-comes-from-the-wrong-time-when-frames-are-skipped/README.md), [BUG-17](../../../bugs/tickets/BUG-17-the-frame-rate-is-neither-normalised-nor-tracked-per-video/README.md) |
| **Baseline** | `dev` @ `98e24b9` |
| **Estimate** | 1 day |
| **Status** | Done in code (2026-12-07). Open: re-do the audio of `obama_bench_train` and `obama_bench_test` on the host (commands below) |

**Decision (Oliver, 2026-12-07):** measure each video's offset in preprocessing and correct the audio by the measured value, per video.

## Motivation

EX-01 measured the AD-NeRF `Obama` clip's audio **6 frames (240 ms) behind its video**: SyncNet's offset is −6. The lag is in the file AD-NeRF distributes, and it is constant over the clip. On Trainer-1 (EX-01's `sync`, Sync-C after the slash):

| File | Offset / Sync-C |
|---|---|
| Raw `Obama.mp4` | −6 / 8.46 |
| `Obama_test.mp4` | −6 / 8.54 |
| `Obama_train.mp4`, 30 s from 0 s, 120 s and 240 s | −6 / 8.47, −6 / 8.28, −6 / 8.37 |

Preprocessing cut each frame's audio at the frame's own time, so every frame of the benchmark carries the sound of 6 frames earlier. Stage 1 does not use audio. Stage 2 does: it learns z_lips from the audio, and trained on audio 240 ms late it learns to open the mouth 240 ms early. The harness was affected as well. Sync-C searches ±15 frames and does not mind a lag, but the mouth correlation and LMD compare frame by frame. The training's sync validation also scores the ground truth with the lagging audio.

The weekly addresses have offsets of their own (below), from −1 to −4. One global value would be wrong for most of them.

**Example.** Frame 100 of `Obama_test` shows the mouth for the sound at 4.24 s into its track. Its waveform segment was cut at 4.00 s.

## What changes

1. **Measure each video's offset** during `prepare_character`, before the audio steps, with EX-01's SyncNet and its sign convention (−k when the audio is k frames late).
2. **A robust consensus.** Measure in windows of a few seconds, and take the median offset of the confident windows, requiring ±1 agreement. Raise when:
   - too few windows are confident;
   - the windows disagree;
   - the offset drifts;
   - the offset lies at the edge of the search.

   The thresholds go in `scripts/data/config.py`, with their reasons.
3. **A manual override**, per video or for all videos, including an explicit 0. Both are recorded as manual.
4. **Apply the offset** to the waveform segments, the mel features and the Stage 2 sequences. Frames at the ends whose shifted audio falls outside the track: as today for frames past the end of the audio, kept fail-fast.
5. **Record each video's offset** in `metadata.json` under `processing_stats`: the offset with its sign convention, the method, the confidence and the window statistics.
6. **The harness applies the recorded offset** (`evaluation/clip.py`). The ground truth's offset after correction reads 0, or within ±1.
7. **Re-do only the audio of an existing character**: offset, mel, waveform, Stage 2 sequences and splits, metadata. Frames, landmarks, blendshapes, Stage 1 splits and latents are not touched.
8. **Tests**, including the sign: delay the audio by k and check the measurement; correct it and measure 0. On real speech where possible, marked slow.

## Out of scope

- Drift. One offset per video; a video whose offset drifts is refused, not stretched.
- Offsets below a frame. The correction moves the audio by whole frames (40 ms).
- Measuring the raw downloads. The pipeline reads, and measures, the 25 fps copies; see "The weekly addresses" for how well they agree with the raw files.

## Done when

- [x] `prepare_character` measures each video's offset before its faces are extracted, and refuses a measurement it cannot trust, saying how to state the offset.
- [x] The offset is applied to the waveform, the mel features, the Stage 2 data and the harness, and recorded in `metadata.json`.
- [x] `prepare_character --audio-only` re-does a prepared character's audio and nothing else.
- [x] The sign tests pass, including on real speech.
- [x] `Obama_test.mp4` measures 0 after correction (below).
- [ ] The audio of `obama_bench_train` and `obama_bench_test` is re-done on the host, and each records −6.

## What was done

### The measurement

`scripts/preprocessing/av_offset.py::measure_av_offset`, called by `CharacterDataPipeline.measure_av_offset(video)`.

**Spans.** It reads the video's frames at the target rate (one in `frame_skip`, as the pipeline keeps them) in spans of `AV_SYNC_SPAN_SECONDS` (5 s). The first span starts at frame 15 (VSHIFT), and every span ends at least 15 frames before the end of the audio. A long video is measured on `AV_SYNC_MAX_SPANS` (24) spans spread evenly over it. A video with too few spans for `AV_SYNC_MIN_WINDOWS` raises before SyncNet loads.

**Windows: the unbroken face-track pieces.** In each span, S3FD finds the face tracks on the original frames (`SyncNetScorer.face_tracks`: the reference's tracker, with IoU above 0.5 between neighbouring boxes and at most 25 frames without a face). A track ends at a cut, where the face jumps, and where the face is missing for over a second. Every piece of at least `AV_SYNC_MIN_TRACK_SECONDS` (2 s) is a window. A span without a face, such as an address's title card, gives no window; it is neither a disagreement nor a failure of the video. A cut gives a window on either side of it. The windows are not fixed clock windows that a track must span: the coordinator's 30 s measurements of the addresses showed that tracks break on cuts and b-roll even where every frame has a face.

**Scoring.** SyncNet scores each window's 224 px crops against the window's audio with 15 frames of real audio on either side (`SyncNetScorer.score_crops_in_context`, with `scorer.shifted_distances` and `confidence_from_distances`). Every offset of the ±15 search therefore compares real audio. `score_crops` pads the ends of a clip with zeros, which matters for windows of a few seconds cut from a longer video. The crops skip the reference's XVID and JPEG round trip; it only matters when Sync-C is compared with published numbers.

**Consensus** (`consensus`). The confident windows are those with Sync-C of at least `AV_SYNC_MIN_CONFIDENCE`. The offset is their median, rounded. It is trusted only when:
- at least `AV_SYNC_MIN_WINDOWS` (4) windows are confident;
- at least `AV_SYNC_MIN_AGREEMENT` (80%) of them lie within `AV_SYNC_AGREEMENT_FRAMES` (±1) of the median;
- the medians of the first and second half of them, in time order, differ by at most `AV_SYNC_MAX_DRIFT_FRAMES` (1);
- the median lies at least `AV_SYNC_EDGE_MARGIN_FRAMES` (2) inside the ±15 search.

Otherwise it raises `AvOffsetUntrusted` (a `ValueError`) with the window counts, the offsets found and the override command.

**Why S3FD on the original frames, not the pipeline's crops.**
- **More usable windows.** The pipeline's 256 px crops have a gap wherever InsightFace missed a face, and a window must lie between gaps. On `Obama_test` only 2 full 5 s windows fit between the 8 gaps, against 5 on the original frames. On the train part, with 82 gaps, few would fit.
- **The reference pipeline.** The original frames are what syncnet_python scores, and the crop is SyncNet's own (S3FD box, 224 px), without the grey padding of the tighter aligned crop (EX-01: 0.19 Sync-C).
- **It runs before face extraction.** A measurement that cannot be trusted stops the run before an hour of face extraction on a long video.
- **The audio redo needs it.** The redo re-measures without touching the crops.

**Cost.** S3FD on every frame of a span is most of it: about 2.6 s per span on the laptop's RTX 1000 Ada, so about 13 s for `Obama_test` (5 spans) and about 1 min for a 5 min address or the clip's train part (24 spans), plus decoding the video up to its last span.

### Thresholds

Calibrated on the AD-NeRF clip's train part (`Obama_train.mp4`, 290 s, one face track, no cut): S3FD tracks per 5 s span, then windows of several lengths against their own audio, and against audio that is not theirs (the same audio 4 s and 11 s away, silence, noise). The script is not in the repository; it computes the same distances as `score_crops_in_context` from SyncNet embeddings computed once.

| Window | Windows | Own audio: Sync-C min / median | Own: offset −6 ±1 | Own: Sync-C ≥ 5 | Speech 4 s / 11 s away: max Sync-C | Speech away: ≥ 3 | Speech away: ≥ 5 |
|---|---|---|---|---|---|---|---|
| 1 s | 288 | 0.7 / 8.8 | 97% | 87% | 10.3 / 10.9 | 67% | 18% |
| 1.5 s | 189 | 2.3 / 8.7 | 99% | 92% | 7.3 / 6.4 | 37% | 3.7% |
| 2 s | 144 | 2.5 / 8.7 | 100% | 93% | 7.0 / 5.7 | 23% | 1.4% |
| 2.5 s | 114 | 4.3 / 8.8 | 100% | 97% | 5.7 / 4.4 | 12% | 0.9% |
| 3 s | 96 | 3.6 / 8.8 | 100% | 97% | 6.0 / 3.5 | 6.8% | 0.5% |
| 4 s | 72 | 5.6 / 8.7 | 100% | 100% | 3.9 / 3.0 | 2.1% | 0% |
| 5 s | 57 | 5.9 / 8.7 | 100% | 100% | 4.2 / 3.0 | 1.8% | 0% |

Silence scores Sync-C 0 at every length, and noise at most 0.7.

- **`AV_SYNC_MIN_CONFIDENCE` = 5.0.** Speech that is not the window's own stands for a face on screen that is not the speaker's (b-roll with a voice-over, an audience). Below 2 s it scores as high as the speaker's own windows. At 3.0, the first value (set on 56 windows of 5 s, where speech from seconds away had scored at most 2.1), 23% of 2 s windows of foreign speech count. At 5.0, at most 1.4% count at 2 s and none from 4 s, while 93% of 2 s and every 4 s and 5 s window of the speaker's own audio still count.
- **`AV_SYNC_MIN_TRACK_SECONDS` = 2.0.** At 2 s the own-audio windows find the offset (100% within ±1) and foreign speech rarely passes 5.0. A cut inside a 5 s span always leaves one piece of at least 2.5 s.
- **`AV_SYNC_MIN_WINDOWS` = 4.** With 3, one stray window already leaves 67% agreement. The 29 s test part has 5 spans.
- **Agreement 80% within ±1.** Every own-audio window of 2 s or more lies within ±1 of −6. A window that found nothing lies within ±1 of a given offset about 3 times in 31 (measured: 4-11% of the foreign-speech windows). 80% leaves room for one stray window in five.
- **Drift at most 1 frame** between the halves: one offset cannot correct more.
- **Edge margin 2 frames:** an offset at ±14 or ±15 may be a larger one cut off by the search, and the ±1 band must fit inside it.

### Applying the offset

The sign convention is SyncNet's, as EX-01's scorer reports it: the offset is −k when the audio is k frames late. The frame whose index among its video's kept frames is i gets the audio window that starts at (i − offset) frames into the track (`av_offset.audio_windows`). For `Obama_test`, at −6, frame i's audio is read 6 frames (240 ms) later.

- **Waveform segments and mel features.** `CharacterDataPipeline._video_audio` cuts each frame's 640 samples at its shifted start. It takes the mel row at the shifted kept-frame index, from the same mel extraction as before, so the two stay together: `test_the_mel_features_move_with_the_waveform`.
- **Frames without audio.** A frame whose shifted window is not wholly inside the track has no audio: the last |offset| frames when the audio is late, the first ones when it is early, and up to `MAX_AUDIO_SHORTFALL_FRAMES` (2) at the end of a track that ends early (AAC). Its segment and mel row are zeros, and it is flagged False in `audio/has_audio.npy`. More frames than |offset| + 2 without audio raises (`frames_without_audio_error`): the audio is not the video's, or the offset is wrong.

  **Deviation from "as today":** before, a frame past the end of the audio got a zero-padded segment and the last mel row repeated, with nothing to mark it. `clip.py` padded up to 2 frames the same way. The rule "the track may end at most 2 frames early" is kept and now raises above the bound, but the frames are flagged and left out instead of padded:
  - the Stage 2 sequences break around them and leave them out;
  - `AudioPredictorDataset` leaves them out of its chunks;
  - `load_clip` drops them from the clip.

  Silence presented as a frame's audio is exactly what this ticket removes, and with an offset of −6 there would be 6 such frames per video, not 1.
- **Stage 2.** `AudioSequencePipeline` and `AudioPredictorDataset` require `has_audio.npy` and, for the dataset, every video's offset recorded. Without them they raise with the `--audio-only` command.
- **metadata.json**, under each video's `processing_stats` (documented in `scripts/data/character_metadata.py`):
  - `av_offset_frames`: SyncNet's sign;
  - `av_offset_method`: `syncnet` or `manual`;
  - `av_sync`: for a measurement, the span and window counts, `window_frames`, the thresholds, `offsets_of_confident_windows`, `offset`, `agreement`, `confidence` (the median Sync-C of the confident windows), and `first_half_offset` and `second_half_offset`;
  - `frames_without_audio`.

  `validate_output` reports each video's offset and fails a character whose offset or audio flags are missing.
- **The harness.** `evaluation/clip.py::load_clip` reads the video's layout and offset from `metadata.json`, and cuts frame t's audio at the shifted window. It drops the frames without audio before `max_frames`, and raises for a clip whose offset is not recorded. `Stage1SyncValidation` and every `evaluation` subcommand go through it.

### The override

`prepare_character --av-offset FRAMES` states the offset of every video. `--av-offset-video VIDEO=FRAMES` states one video's, by file name or path, and can be repeated; it wins over `--av-offset`. An explicit 0 keeps a video's audio as it is, deliberately. A stated offset is recorded as `manual`, without `av_sync`. Every offset is measured or stated before `--clean` and before any face is extracted.

### Measuring before preparing

`prepare_character` stops at the first video whose offset it cannot trust, and measures every offset again each time it starts. For a long list of videos (EX-02's 310 weekly addresses) the offsets are measured first, on their own:

```
python -m flash_lips.scripts.preprocessing.measure_av_offsets --video-list videos.txt --out-dir offsets --workers 4
```

It measures each video as `prepare_character` does (`CharacterDataPipeline.measure_av_offset`, the same trust rules) and writes one record per video, `<stem>.json`: the file name and either the offset with its method and SyncNet's statistics, or the reason it cannot be trusted. The workers are processes on the same GPU, each taking every n-th video. A video already recorded is skipped, so a stopped pass continues where it stopped, and a record is written whole or not at all. At the end it writes `summary.json` and prints the offsets found and every untrusted video with its reason.

`prepare_character --av-offsets-dir offsets` then reads each video's record as a measured offset (`syncnet`, with its `av_sync`), not a manual one, and measures the videos without a record. An untrusted record stops it, as an untrusted measurement does: such a video is left out of the list or given `--av-offset-video`. A record of another file, a record without a SyncNet measurement, and an offset both stated and recorded are refused.

### Re-doing the audio of a prepared character

`prepare_character --name C --output-dir ROOT --audio-only` (`CharacterDataPipeline.redo_audio`, then `create_stage2_splits` and validation):
1. It reads each video's path, layout and rate from `metadata.json`. A character of one video prepared before the layout was recorded is read as frames 0 onward (BUG-20).
2. It checks every video (the file exists, kept at its recorded rate), then measures each offset not stated with `--av-offset`/`--av-offset-video`. Everything is measured before anything is written.
3. It writes the mel features, waveform segments and audio flags anew, records each video's offset and layout, and removes `stage2/`. The Stage 2 sequences and splits are then made again.

Frames, landmarks, confidences, source indices, blendshapes, Stage 1 splits, the reference pool and latents are not touched (`test_stated_offsets_give_the_audio_preprocessing_gives` compares their bytes). A video that has moved is given with `--video <file>` (or `--videos`, `--video-dir`), matched to the recorded path by file name. It is not compatible with `--clean`, `--validate-only` or `--skip-audio`.

**On the host** (data root `/home/ubuntu/flash_lips/data/characters`), from a committed revision, with a GPU for S3FD and SyncNet:

```bash
# With DP-01's job wrapper, from the laptop:
python -m scripts.deployment.ec2 job trainer-1 --name da02-audio --gpu auto -- bash -c 'set -euo pipefail; for c in obama_bench_train obama_bench_test; do {python} -m flash_lips.scripts.preprocessing.prepare_character --name $c --output-dir {data}/characters --audio-only; done'

# Or on the host itself, with the repo's Python:
python -m flash_lips.scripts.preprocessing.prepare_character --name obama_bench_train --output-dir /home/ubuntu/flash_lips/data/characters --audio-only
python -m flash_lips.scripts.preprocessing.prepare_character --name obama_bench_test --output-dir /home/ubuntu/flash_lips/data/characters --audio-only
```

The source videos are the paths each character's `metadata.json` records, as the key under `processing_stats` and in `video_sources`:
- `/home/ubuntu/flash_lips/data/obama/benchmark/25fps/Obama_train.mp4`
- `/home/ubuntu/flash_lips/data/obama/benchmark/25fps/Obama_test.mp4`

They are read from there. If a measurement were refused, `--av-offset-video Obama_train.mp4=-6` states it. Both characters were prepared before the layout was recorded and have one video each, so no re-preparation is needed. After the redo, `prepare_character --validate-only` reports `av_offsets {'Obama_train.mp4': -6}`. Until then, the Stage 2 dataset, `load_clip` and the sync validation refuse these characters, with the command above in the message.

### Obama_test.mp4, before and after

The local copy of `obama_bench_test` (706 frames, DA-01's preparation), with its audio re-done twice by `--audio-only`, scored with EX-01's harness: `load_clip`, then `SyncNetScorer` with the codec round trip.

| Audio | Measured by preprocessing | Harness, all frames: frames, offset, Sync-C, Sync-D | Harness, first 100 frames: offset, Sync-C |
|---|---|---|---|
| As it is (`--av-offset 0`) | (stated 0) | 704, **−6**, 8.114, 6.939 | −6, 8.449 |
| Corrected (measured) | **−6**: 5 of 5 spans, 5 windows of 5 s, all −6, Sync-C 5.66 to 9.82 (median 8.93) | 698, **0**, 8.378, 6.605 | 0, 8.856 |

After the correction the ground truth reads offset 0. Its Sync-D drops by 0.33 and its Sync-C rises by 0.26, as expected when the true offset sits at the search's centre and not 6 frames to the side. 8 frames have no audio: 6 from the offset and 2 where the AAC track ends 43 ms early. `output/evaluation/characters/obama_bench_test` itself has had its audio re-done this way (it records −6), so the slow validation test runs on corrected audio.

### The weekly addresses

Measured by the coordinator on Trainer-1 (run `av-offsets-2`, commit `98e24b9`, EX-01's `sync`): 30 s segments from 20 s and from 90 s, on our 25 fps files unless marked. Offset / Sync-C:

| Video | At 20 s | At 90 s |
|---|---|---|
| 010111 | −1 / 9.27 | −1 / 8.29 |
| 080611 | −1 / 9.26 | −1 / 9.00 |
| 112109 | −1 / 8.43 | −1 / 8.48 |
| 20090530 | −1 / 8.87 | −1 / 9.28 |
| 060813 | −3 / 8.34 | −3 / 8.45 |
| 092813 | −4 / 8.29 | −4 / 8.61 |
| 022010 | −1 / 9.06 | no single track |
| 041313 | no single track | −1 / 7.12 |
| 20161224_HD | no single track | −1 / 8.54 |
| Raw 29.97 fps download of 010111, re-encoded to 25 fps in the cut | −2 | −2 |
| Raw download of 022010 | −1 | — |
| Original 720p broadcast of the benchmark (061510_OvalOfficeAddress, 29.97 → 25 fps) | −4 at 60 s / 8.80 | −3 at 300 s / 8.17 |

The benchmark as AD-NeRF distributes it is −6.

What it means for the design:
- **The correction is per video.** Offsets run from −1 to −4 (−6 for the benchmark) and agree between the two segments of every video.
- **Face tracks break.** Several 30 s segments with a face in every frame had no single track: the track breaks on cuts and b-roll. Hence windows built on the unbroken track pieces, not clock windows a track must span.
- **The pipeline measures the file it reads.** Our 25 fps copies agree with the raw downloads within 1 frame.

### A ±1-frame bias is not ruled out

−1 is the most common value. It may be real: AAC priming and encoder delay are about 20-45 ms, half to one frame. It may also be a bias of our SyncNet port. It is corrected by the measured value, as decided.

What argues against a port bias:
- The port computes what the reference computes: 4 MFCC frames per video frame, 5-frame windows, the same ±15 offsets and the same sign.
- The sign tests show that a delay of k frames moves the offset by exactly k.
- On the benchmark clip its Sync-C is within 0.1 of RAD-NeRF's published value (EX-01).

None of this rules out a constant shift of 1, in the port or in SyncNet itself. No source known to be in sync is available locally without a download (the only talking-head videos here are the AD-NeRF clips). Ways to check:
1. Run syncnet_python itself (unmodified) on the reference's own example video and on one address, and compare with the port's offsets. This finds a port bias, not a model bias.
2. Measure clips that were selected to be in sync at offset 0 by SyncNet's authors' pipeline (VoxCeleb2 or LRS3 test clips). Offsets of −1 there would show a port bias.
3. Record a clip known to be in sync: a phone video of someone speaking, with a hand clap at the start. The clap's frame and its audio onset give the true offset to within a frame, and the speech after it gives SyncNet's.

### Tests

- `scripts/tests/test_av_offset.py` (34, plus 1 slow):
  - The consensus: the median of the confident windows; too few, disagreeing, drifting and edge offsets raise with the override hint; one stray in six is kept; the halves follow time, not the order given.
  - The measurement, with a stand-in scorer:
    - each window gets its own frames and its audio with 15 frames on either side;
    - a cut gives a window on either side of it;
    - spans without a face (the title card) are skipped and the offset is still trusted;
    - pieces under 2 s are not scored;
    - a video without faces raises;
    - a video too short raises before SyncNet loads;
    - a video off 25 fps raises;
    - spans are capped at 24 and spread evenly.
  - The sign of `audio_windows` at −3, 0 and +2, and at 50 fps; the bound on frames without audio.
  - The command line: `--av-offset-video` by name or path, `--av-offset` for the rest, malformed items and unknown names refused.
  - A measurement pass (8): one record per video, written whole, an untrusted one with its reason, recorded videos skipped; `prepare_character` reads records as measured offsets and measures the others, and refuses an untrusted record, another video's record, a record without a measurement, an offset both stated and recorded, and a missing directory.
  - Slow: on `Obama_test.mp4` the measurement is −6. With the audio delayed by 3 more frames it is −9. Cut per frame by `_video_audio` with the measured offset, it is within ±1 of 0. 45 s on the laptop.
- `scripts/tests/test_stage2_data.py`:
  - `TestAvOffsetApplied` (6): clicks move to frame c + offset at −3, +2 and at 50 fps; the frames without audio are flagged and silent; the mel features move with the waveform; an untrusted measurement stops the run before any face is extracted; audio far shorter than its video raises.
  - `TestAudioRedo` (4):
    - stated offsets give the same audio as preprocessing, and frames, landmarks, source indices, blendshapes and Stage 1 files keep their bytes;
    - offsets not stated are measured before anything is written;
    - a moved video is read where it is given;
    - the command line matches given videos and offsets by name.
  - The other tests state `AvOffset.manual(0)`: their clips have no face for SyncNet.
- `scripts/tests/test_evaluation.py`:
  - `load_clip` moves each frame's audio by the recorded offset (−2), leaves out the first frames when the audio is early (+1), raises without a recorded offset, and raises when the audio is much shorter than the frames.
  - `shifted_distances` finds −late in context.
  - The slow command-line test checks that preprocessing recorded −6 (`syncnet`) and that the ground truth's offset is within ±1.
- `make_synthetic_character` records offset 0 (`manual`) and writes `has_audio.npy`.
