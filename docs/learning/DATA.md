# A prepared character: its files, its splits and its samples

As of 2026-12-15, `dev`.

This page covers what `prepare_character` and the steps after it write for a character, and how those files line up with each other and with the audio, frame by frame. It then covers how the splits are made, how Stage 1 and Stage 2 draw their training samples, and how to check a character before training on it. [PIPELINE.md](../PIPELINE.md) §1.1 lists the preparation steps in order and what each is for; this page does not repeat it. The footage itself is in the data tickets: the addresses and the benchmark clip in [DA-01](../tickets/data/tickets/DA-01-the-obama-addresses-on-the-trainers/README.md), the selection clip in [DA-03](../tickets/data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md), the held-out addresses in [DA-04](../tickets/data/tickets/DA-04-held-out-addresses-as-test-clips/README.md).

Conventions on this page:
- Commands run from the repository root.
- A character lives in `data/characters/<name>/` on the laptop (the scripts' default `--output-dir` or `--data-root`), and in `{data}/characters/<name>/` on a host.
- Constants in capitals are in `scripts/data/config.py` (`CONFIG`, `FILES`) unless another module is named.
- N is a character's frame count.

## 1. The commands

| Step | Command (`python -m flash_lips.scripts.preprocessing.<module>`) | Writes |
|---|---|---|
| Frames, landmarks, audio, splits, reference pool | `prepare_character --video <25 fps video> --name <name>`; `--videos` or `--video-dir` for several | Everything in §2 but the blendshapes and `latents/` |
| Blendshapes | `extract_blendshapes --name <name>` | `landmarks/blendshapes.npy`, `blendshapes_names.json` |
| VAE latents | `precompute_latents --name <name> --editor-mask <hole>`, or `training.latent_cache=true` when training | `latents/` |
| Check | `prepare_character --name <name> --validate-only` | Nothing (§8) |

`extract_blendshapes` needs MediaPipe's `face_landmarker.task` in `data/models/`, or its path in `MEDIAPIPE_FACE_LANDMARKER_PATH`.

The options of `prepare_character` that change the data:
- **The crop:** `--alignment stable_points`, `--face-size`, `--placement-scale`, `--placement-offset X Y`. Framing A's values are in EX-29's `data_job.sh`: 256, 0.8, 0.021882 −0.063805.
  - One character holds one crop. Another crop is another character.
  - The crop is recorded in `metadata.json` and in every checkpoint trained on it (`scripts/data/crop.py`).
- **`--same-frames-as <dir>`:** cuts the frames that another preparation of the same videos kept, with its audio-video offsets and its reference pool. The Stage 1 splits then come out the same; the run ends with an error if they do not. [EX-29](../tickets/experiments/tickets/EX-29-a-crop-with-room-below-the-chin/README.md) made `obama_bench_<clip>_stable_a` from `obama_bench_<clip>` this way.
- **The audio-video offset:** `--av-offset`, `--av-offset-video`, `--av-offsets-dir` (§5).
- **`--skip-splits --skip-references`:** for a part of a large character that is merged later.
- **`--debug`:** also writes `stage2/sequences_debug.json`, for the Stage 2 sequence viewer (§8.3).

**A character of many videos.** EX-27's `obama_addr296_stable_a` (296 addresses) was prepared in parts and merged:
1. `measure_av_offsets --video-list <file> --out-dir <dir> --workers N` measures every video's offset first. A video whose offset cannot be trusted then shows up before hours of preparation. `prepare_character --av-offsets-dir <dir>` reads the records.
2. `prepare_character --skip-splits --skip-references` and `extract_blendshapes` run on each part, in parallel (EX-27's `prep_quarters.sh`).
3. `merge_characters --name <name> --inputs <part> ... [--move]` makes the character that one preparation of all the videos, in that order, would make. The splits, the reference pool, `stage2/` and `latents/` are made again on the merged character.
4. `borrow_editor_mask --name <name> --from <character> --editor-mask <hole>` takes the hole from the character it was drawn on, and lists the frames whose mouth leaves it.
5. `python -m flash_lips.scripts.tools.address_splits rejects`, `split` and `subset` (§6.1).
6. `prepare_character --name <name> --stage2-splits-only`, before Stage 2 trains on it (§6.2).

EX-27's `build_character.sh` runs steps 3 to 5 and the check ([EX-27](../tickets/experiments/tickets/EX-27-stage-1-on-more-footage-of-the-same-character/README.md)).

## 2. What a character holds

```
data/characters/<name>/
├── metadata.json             the character's settings and each source video's record (below)
├── merge.json                a merged character only: its inputs (merge_characters)
├── frames/                   000000.png, 000001.png, ...: S × S face crops, one per kept frame with a face
│                             (S is the crop's face_size: 256, or 320 for Framing B's characters)
├── landmarks/
│   ├── landmarks.npy         (N, 106, 2) InsightFace's 106 points, in crop pixels
│   ├── confidences.npy       (N,) the face detection score
│   ├── source_indices.npy    (N,) each frame's place in time (§3)
│   ├── transforms.npy        (N, 2, 3) source-frame pixels to crop pixels; a paste-back inverts it
│   ├── keypoints.npy         (N, 5, 2) InsightFace's five detector points, in source-frame pixels
│   ├── blendshapes.npy       (N, 52) MediaPipe's coefficients (extract_blendshapes)
│   └── blendshapes_names.json  the 52 column names, in MediaPipe's order
├── audio/
│   ├── waveform_16khz.npy    (N, 640) float32: each frame's 40 ms of audio at 16 kHz, Stage 2's input
│   ├── has_audio.npy         (N,) bool: the frame's audio window lies inside its video's track (§5)
│   └── mel_spectrograms.npy  (N, 80) each frame's log-mel in [0, 1]; for inspection, no training reads it
├── stage1/
│   ├── splits/               train.txt, val.txt, test.txt: frame numbers, one per line; a character
│   │                         split by addresses also has train_<first>_<last>.txt and split_videos.json
│   └── reference_pool/       reference_indices.txt (frame numbers) and ref_000.png, ... (copies of those frames)
├── stage2/
│   ├── audio_quality.npy     (N,) bool: speech, by WebRTC VAD
│   ├── sequences.json        the speech sequences, before they are cut along the Stage 1 splits
│   ├── sequences_debug.json  with --debug only
│   └── splits/               train.txt, val.txt, test.txt: one sequence per line, frame numbers space-separated
└── latents/                  the frozen SDXL VAE's latents, (rows, 4, S/8, S/8) fp16
    ├── latents.npy, latents_flipped.npy                    each frame, and its mirror image
    ├── latents_masked.npy, latents_masked_flipped.npy      with its own landmark mouth mask zeroed
    │                                                       (precompute_latents --editor-mask landmarks)
    ├── editor_mask_<hole>.npy, editor_mask_<hole>.json     a fixed hole's region, and its record
    ├── latents_masked_<hole>.npy, latents_masked_<hole>_flipped.npy
    ├── editor_mask_<hole>_source.json, editor_mask_<hole>_outside.txt
    │                                                       a borrowed hole: where it came from, and the
    │                                                       frames whose mouth leaves it (no split may hold them)
    └── cache/                latents that training encodes on first use (training.latent_cache; data/latent_cache.py)
```

How the rows line up:
- Row f of every array in `landmarks/` and `audio/` belongs to `frames/<f>.png`.
- The rows of `blendshapes.npy` and of the `latents/` files are indexed by the frame file's number. That is the same as above unless frames were deleted by hand (§9).

**`metadata.json`** holds the character's settings and one record per source video:
- The settings: `target_fps`, `face_size`, `face_alignment`, `crop`, `mel_n_mels`.
- The source videos: `processing_stats`, keyed by the path each video was read from. Each record holds:
  - its rates: `original_fps`, `frame_skip`, `effective_fps`;
  - where its frames are: `first_frame`, `processed_frames`, `source_index_offset`;
  - its audio: `av_offset_frames`, `av_offset_method`, `av_sync`, `frames_without_audio`;
  - its kept frames without a face: `failed_frames`, `success_rate`.

`scripts/data/character_metadata.py` reads these records (`source_videos`, `frame_videos`, `character_frame_rate`). It raises on a record it cannot trust, with the command to run.

## 3. Frame numbers, source indices and gaps

Three numbers describe a frame:

| Number | What it is | Where to find it |
|---|---|---|
| Frame number f | The frame file's number. Also its row in every per-frame array, and what split files list | `frames/<f>.png` |
| Kept-frame index i | Its place among its video's frames kept at 25 fps; the frame shows the video at i / 25 s. In a 25 fps source, i is the source's own frame number. A 50 fps source keeps every second frame, so i is source frame 2i | Not stored: the frame's source index minus its video's `source_index_offset` |
| Source index | i plus its video's `source_index_offset` | `landmarks/source_indices.npy` |

Frame numbers run without holes, but time does not. Two things leave a gap:
- **A frame without a face.** InsightFace takes the largest face. If no face scores at least `MIN_FACE_CONFIDENCE` (0.8), the frame is not written, and the next frame with a face takes the next frame number. `obama_bench_train` lost 168 of its 7,272 frames this way, in 82 gaps (DA-01).
- **A new video.** Each video's source indices start `VIDEO_SOURCE_INDEX_GAP` (1) after the index that would follow the previous video's last. So the first frame of a video never looks like the next frame after the last frame of the video before ([BUG-20](../tickets/bugs/tickets/BUG-20-the-videos-of-a-character-run-into-each-other/README.md)).

**The rule:** two frames are neighbours in time exactly when their source indices differ by 1. Every step that needs continuity tests this:
- `scripts/utils/chunking.py`: `find_continuous_sequences(..., source_indices=)` and `create_continuous_chunks`;
- the Stage 2 sequences (§6.2);
- the Stage 2 dataset (§7.2).

**Example:** two 25 fps videos. Video A's kept frames are 0 to 7, with no face in frame 3. Video B's kept frames are 0 to 4.

| Frame number | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Video | A | A | A | A | A | A | A | B | B | B | B | B |
| Kept-frame index | 0 | 1 | 2 | 4 | 5 | 6 | 7 | 0 | 1 | 2 | 3 | 4 |
| Source index | 0 | 1 | 2 | 4 | 5 | 6 | 7 | 9 | 10 | 11 | 12 | 13 |

- B's `source_index_offset` is 7 + 1 + 1 = 9.
- The continuous runs are frames 0-2, 3-6 and 7-11.
- Frames 2 and 3 have consecutive file numbers but are not neighbours in time. Neither are frames 6 and 7.

**Pitfalls:**
- Consecutive frame numbers say nothing about time. Test the source indices.
- Never compare frame numbers with source indices, for example by asking whether a split's frames are `in source_indices`. They count different things.
- A frame with `has_audio` False has zeros for its waveform and mel rows. Leave it out of anything that uses audio; the Stage 2 sequences and dataset do.
- To find a frame's video, `character_metadata.frame_videos(dir)[f]` gives the video's position in `source_videos(dir)`.
- A frame's kept-frame index is `source_indices[f]` minus that video's `source_index_offset`. `character_data_pipeline.recorded_videos` does this for every video.

## 4. The frame rate

Every frame of a character is at `DEFAULT_TARGET_FPS` (25 fps):
- **Whole frames only.** The pipeline drops frames (`frame_skip = round(original_fps / 25)`) but never resamples.
- **The rule.** A source must run at a whole multiple of 25 fps, within `FPS_TOLERANCE` (0.1%). 25 and 50 fps pass; 29.97 and 30 do not.
- **What happens otherwise.** `prepare_character` refuses the video before writing anything, and gives the command to re-encode it:
  ```
  ffmpeg -i <video> -vf fps=25 -c:v libx264 -crf 18 -c:a copy <video>_25fps.mp4
  ```
  Every address was re-encoded to 25 fps before preparation (DA-01, `obama_dataset encode`).
- **What reads the rate.** Each video's rates are recorded in `metadata.json`. `character_frame_rate` returns 25 after checking every video. The Stage 2 dataset refuses a character that is not at `AUDIO_PREDICTOR_CONFIG.VIDEO_FPS` (25) ([BUG-17](../tickets/bugs/tickets/BUG-17-the-frame-rate-is-neither-normalised-nor-tracked-per-video/README.md)).

## 5. Audio alignment

A frame's audio comes from its own video, at its own time, moved by the video's audio-video offset ([BUG-16](../tickets/bugs/tickets/BUG-16-stage-2-audio-comes-from-the-wrong-time-when-frames-are-skipped/README.md), [DA-02](../tickets/data/tickets/DA-02-each-videos-audio-video-offset/README.md)).

**The window.**
- The frame with kept-frame index i gets 640 samples of its video's track at 16 kHz (16000 / 25: 40 ms).
- They start (i − `av_offset_frames`) / 25 s into the track.
- The offset uses SyncNet's sign: −k when the audio is k frames late.
- Example: the AD-NeRF clip is at −6, so frame i takes the sound from (i + 6) / 25 s. The addresses measure from −1 to −4.

**The offset is measured** with SyncNet (EX-01's port) on each video, before any face is extracted. The run stops when the measurement cannot be trusted. It is trusted when all of these hold (the `AV_SYNC_*` constants; DA-02 explains the calibration):
- at least 4 confident windows: face tracks of at least 2 s that reach Sync-C 5.0;
- 80% of those windows within ±1 frame of their median;
- the two halves of the video differ by at most 1 frame (no drift);
- the median lies at least 2 frames inside SyncNet's ±15-frame search.

A video shorter than about 21 s cannot be measured: the measurement needs four 5 s spans, with 15 frames of audio on either side.

**Or the offset is stated:**
- `--av-offset FRAMES` states it for every video; `--av-offset-video VIDEO=FRAMES` for one video.
- A stated offset is recorded as `manual`. A stated 0 keeps the audio as it is, deliberately.
- `measure_av_offsets` measures a list of videos beforehand, and `--av-offsets-dir` reads its records as measured offsets.

**Frames without audio.** Some frames have no full window inside the track:
- the last |offset| frames, when the audio is late;
- the first ones, when it is early;
- up to `MAX_AUDIO_SHORTFALL_FRAMES` (2) frames at the end, where an AAC track ends early.

Such a frame gets zeros, and False in `has_audio.npy`. If more than |offset| + 2 of a video's frames have no audio, the run stops: the audio is not the video's, or the offset is wrong.

**The mel rows** are taken at the same shifted index, so `mel_spectrograms.npy` stays in step with `waveform_16khz.npy`. Stage 2 computes its own log-mel from the waveform during training ([PIPELINE.md](../PIPELINE.md) §1.4).

**Evaluation clips** are read by `scripts/evaluation/clip.py::load_clip`. It applies the same recorded offset and drops the frames without audio. It refuses a clip whose offset is not recorded.

**Redoing the audio** of a prepared character: `prepare_character --name <name> --audio-only`.
- It measures each offset, or takes the stated ones.
- It writes `audio/` and the offsets anew, then deletes `stage2/` and makes it again.
- Frames, landmarks, blendshapes, the Stage 1 splits, the reference pool and the latents keep their bytes.
- The Stage 2 dataset and `load_clip` refuse a character whose offsets are not recorded, and name this command.

## 6. Splits

### 6.1 Stage 1

**A character of one or a few videos** (the benchmark clips). `prepare_character` splits it with `create_train_val_split` ([BUG-07](../tickets/bugs/tickets/BUG-07-validation-is-neither-fixed-nor-held-out/README.md), BUG-20):
1. **Segments.** Each video is cut into segments of `SPLIT_SEGMENT_SECONDS` (5 s, 125 frames). A video's last segment may be shorter, and no segment spans two videos.
2. **Val and test.** A draw seeded with `DEFAULT_RANDOM_SEED` (42) picks whole segments: `round(ratio × segments)` of them, at least one, for val (`--val-ratio`, default 0.1) and for test (`--test-ratio`, default 0.05).
3. **Training.** Every other frame trains, except the frames closer than `SPLIT_GAP_SECONDS` (1 s, 25 frames) to a val or test frame of the same video. Those frames are in no split, so a val frame has no near-copy among the training frames.

`obama_bench_train` splits into 5,688 training frames, 750 val (6 segments) and 354 test, with 312 frames in the gaps.

Stage 1's validation loss reads `val.txt`. Checkpoints are picked on the selection clip and reported on the test clip, which are characters of their own ([DA-03](../tickets/data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md)).

**A character of many videos** (the addresses) is split by whole videos, with `scripts/tools/address_splits.py`:
- **`split --manifest <manifest.json> --val-per-year N --test-per-year M --seed S`** holds out whole addresses, the same number from each year, for val and for test; every other address trains. No gap is needed, because no held-out frame is next to a training frame.
  - `--exclude-frames <file> ...` lists frames that go in no split, for example a borrowed hole's `_outside.txt` and the screen's rejects.
  - It writes `split_videos.json` beside the splits: which addresses went where, how they were drawn, and what was left out.
  - It selects each video's reference pool again.
- **`rejects`** lists the frames the screen did not find clean: every frame outside a clean stretch, and with `--identity-dir`, every clean stretch whose faces are not the speaker's (DA-04, EX-27).
- **`subset --years 2009 2011`** writes `train_2009_2011.txt`: the training frames of the addresses of those years. A run trains on it with `training.train_split=train_2009_2011.txt`, and still validates on `val.txt`.

`obama_addr296_stable_a` was split with `--val-per-year 2 --test-per-year 0 --seed 42`:
- 274 training addresses, 1,267,646 frames;
- 16 val addresses, 67,960 frames;
- no test split (EX-27).

**The reference pool** is selected after the splits (`select_reference_pool`), video by video:
- **How many:** `--n-references` frames of each video, 200 by default.
- **From which frames:** each video's training frames. A video held out whole uses its own held-out frames.
- **How:** `--reference-method`, `kmeans` on the landmarks by default; EX-27 used `random`.

A frame's reference is always a frame of its own video ([D7](../tickets/research/DECISIONS.md#d7-the-reference-comes-from-the-frames-own-video)).

### 6.2 Stage 2

`create_stage2_splits` builds sequences of speech and cuts them along the Stage 1 splits ([BUG-24](../tickets/bugs/tickets/BUG-24-stage-2-s-splits-ignore-stage-1-s-and-its-validation-follows-noise/README.md)). `prepare_character` runs it after the Stage 1 splits; `--stage2-splits-only` runs it alone. The steps, in `scripts/preprocessing/audio_sequence_pipeline.py`:
1. **Speech.** WebRTC VAD (`WEBRTC_AGGRESSIVENESS` 2, 30 ms chunks) runs on each frame's own 640 samples. A frame is speech when more than half of its chunks are; with 640 samples that means both of its two chunks (the second is padded with zeros). The result goes to `stage2/audio_quality.npy`.
2. **Continuous runs.** The frames are split at every gap in the source indices (§3), and around the frames without audio.
3. **Speech sequences** (`find_audio_aware_sequences`):
   - A silence longer than `MAX_SILENCE_GAP_FRAMES` (10 frames, 0.4 s) ends a sequence and is left out. Shorter pauses stay inside it.
   - Sequences shorter than `MIN_SEQUENCE_LENGTH_STAGE2` (50 frames, 2 s) are dropped.
   - A sequence longer than 150 frames is cut again at a pause near its middle (`split_sequence_at_boundaries`).
   - The result goes to `stage2/sequences.json`.
4. **Along Stage 1's splits** (`create_temporal_splits`):
   - Each sequence is cut wherever the Stage 1 split of its frames changes.
   - Frames in no Stage 1 split are dropped, and so are pieces shorter than 50 frames.
   - Each piece goes to its frames' split, so a frame that Stage 1 holds out, Stage 2 holds out too.
   - Without Stage 1 splits, it raises.
5. **The files.** `stage2/splits/<split>.txt` holds one sequence per line, in frame order.

`obama_bench_train` gives 3,171 training frames in 38 sequences, 540 val frames in 6 and 116 test frames in 2 (BUG-24). That makes 47 training chunks ([EX-30](../tickets/experiments/tickets/EX-30-stage-2-s-training-data/README.md)).

**When to run it again:** whenever the Stage 1 splits change, with `--stage2-splits-only`. That includes after `address_splits split` and after `merge_characters`. `--audio-only` makes the Stage 2 splits itself. The Stage 2 dataset refuses a character without Stage 2 splits, and names the command.

## 7. Sampling during training

### 7.1 Stage 1: one frame per sample

`scripts/data/visual_editor_dataset.py`. A sample is one frame, with no context in time.
- **The training split** (`train.txt`, or the file in `training.train_split`):
  - Each sample draws its reference from its own video's part of the pool.
  - Each sample is flipped horizontally with p = 0.5. The flip mirrors every image, swaps the blendshapes' left and right pairs, and reads the latents of the mirrored frame.
- **Val and test:**
  - No flip.
  - Each frame's reference is drawn once from the seed, so every pass sees the same samples.
  - A reference that is a frame of the same split (in a video held out whole) lies at least `SPLIT_GAP_SECONDS` from its frame.
- **An epoch** is one pass over the training split, or `training.epoch_samples` samples (`scripts/training/epoch_sampling.py`):
  - The samples are drawn afresh each epoch, none twice, from `run.seed` and the epoch's number.
  - The address runs draw 5,688 samples an epoch, the size of Framing A's training split, so a run on 1.27 M frames has Framing A's budget.
- **Validation** reads all of `val.txt`, or `training.val_samples` frames of it, spread over its videos and drawn once.

### 7.2 Stage 2: chunks of 2 seconds

`scripts/data/audio_predictor_dataset.py` and `scripts/training/train_stage2.py`. A sample is a chunk of `DEFAULT_CHUNK_DURATION_SEC` (2 s): 50 frames. It holds their crops, blendshapes and mouth masks, and their waveform segments (32,000 samples).

**How the chunks are cut:**
- The dataset reads a split's sequences as one sorted list of frames and leaves out the frames without audio.
- It cuts that list into runs of consecutive source indices (`create_continuous_chunks`), so no chunk spans a gap in time or two videos.
- Two sequences of a split that touch in time form one run. The 150-frame cut of §6.2 step 3 therefore does not limit where chunks fall.
- Each run is cut from its first frame, every 50 × (1 − overlap) frames. The part at its end shorter than a chunk is dropped.
- The overlap is `--chunk-overlap` for training (default `DEFAULT_CHUNK_OVERLAP`: 0). Validation always uses 0.

**How they are used:**
- The chunks are made once, when the dataset is built. Every epoch trains on the same chunks, in a new order: the training loader shuffles, the validation loader does not.
- Inference predicts in windows of the training chunk's length, which the checkpoint records ([BUG-23](../tickets/bugs/tickets/BUG-23-stage-2-sees-more-history-at-inference-than-in-training/README.md)).

**Untested, agreed for later.** EX-30 (2026-12-13) lists four choices that no run has tested:
- keeping pauses: Oliver wants Stage 2 to train with some, so that the mouth learns to rest;
- capping pauses;
- drawing chunks at a random offset each epoch;
- setting a run's length in optimizer steps instead of epochs.

## 8. Checking a character

### 8.1 `--validate-only`

`prepare_character --name <name> --validate-only` prints the counts. It also runs at the end of every preparation.

**It fails (exit code 1) when:**
- there is no frame;
- `mel_spectrograms.npy`, `has_audio.npy` or `landmarks.npy` is missing;
- any of those, `confidences.npy` or `source_indices.npy` has a different number of rows from `frames/`;
- a video has no recorded audio-video offset;
- `transforms.npy` or `keypoints.npy` has the wrong shape.

**It only lists as an issue, without failing** ([BUG-14](../tickets/bugs/tickets/BUG-14-silent-fallbacks-against-agents-md/README.md) items 7 and 8, open):
- a missing `source_indices.npy`, `transforms.npy`, `keypoints.npy`, split file, reference pool or `metadata.json`;
- fewer than 20 estimated Stage 2 chunks.

**It does not read** the blendshapes, the latents or `stage2/`.

**It also prints** the gaps in the source indices (their number and the first ten) and each video's offset.

**Its Stage 2 chunk estimate is an upper bound.** It counts 2 s runs in Stage 1's training split, before silences and frames without audio are taken out. The number of chunks Stage 2 actually trains on is logged by `create_stage2_splits`, and by the dataset when a run starts.

With `--same-frames-as`, `prepare_character` also exits 1 when the frames, the Stage 1 splits or the reference pool differ from the other preparation's (`preparation_differences`).

### 8.2 A check of the Stage 2 splits in Python

```python
import numpy as np
from pathlib import Path
from flash_lips.scripts.utils.chunking import find_continuous_sequences

c = Path("data/characters/obama_bench_train")
source = np.load(c / "landmarks/source_indices.npy")
has_audio = np.load(c / "audio/has_audio.npy")
stage1 = {s: {int(f) for f in (c / f"stage1/splits/{s}.txt").read_text().split()} for s in ("train", "val", "test")}
for s in ("train", "val", "test"):
    for line in (c / f"stage2/splits/{s}.txt").read_text().splitlines():
        seq = [int(f) for f in line.split()]
        assert len(find_continuous_sequences(seq, source_indices=source)) == 1  # no gap in time
        assert has_audio[seq].all()                                             # every frame has its audio
        assert set(seq) <= stage1[s]                                            # inside Stage 1's split
```

Stage 2 splits made before 2026-12-12 (BUG-24) fail the last assertion. Make them again with `--stage2-splits-only`.

### 8.3 By eye

`python -m flash_lips.scripts.<module>`:

| Module | What it shows | Notes |
|---|---|---|
| `tests.manual_test_runner_data_pipeline --name <name> [--no-visual]` | File counts, the source-index gaps, `metadata.json`; then asks for a look at the crops, the reference pool and the audio's energy | Reads `data/characters/` only. Writes `output/tests/manual_test_runner_data_pipeline/<name>/test_report.json`. It does not check `has_audio.npy` or the offsets; `--validate-only` does |
| `tests.manual_test_runner_stage2_data_prep --character <name> [--speed X]` | Steps through the Stage 2 sequences, playing each one's audio | Needs `sounddevice` and `stage2/sequences_debug.json` (`--debug`) |
| `tools.frame_viewer --frames <frames dir> [--indices <file.npy> \| --index-list 1,2,3]` | Scrolls through crops | |
| `tests.test_real_data <video> [--max-frames N] [--keep-output] [--visual]` | Runs face extraction, the audio and the whole pipeline on a real video, with real models | Not collected by pytest. Its pipeline part measures the offset, so the video must be at least about 21 s of the speaker (§5). It writes `data/characters/real_test` and deletes it unless `--keep-output` |

### 8.4 Tests

Run them as [AGENTS.md](../../AGENTS.md) says, one heavy job at a time on the laptop:
```powershell
.venv\Scripts\python.exe -m pytest scripts/tests/test_stage2_data.py -q --tb=short
```
`--slow` adds the slow tests; `--with-models` adds the tests that need downloaded models.

| File | Covers |
|---|---|
| `test_data_pipeline.py` | Face extraction (mocked), the mel features, reference selection, the landmark indices, the Stage 1 segment split (several videos too), the split by videos, `append_rows`, the command line |
| `test_stage2_data.py` | The frame rate (BUG-17); the source indices in the Stage 2 dataset (BUG-12); the offset applied to waveform and mel (DA-02); video boundaries (BUG-20); `--audio-only`; Stage 2 splits that follow Stage 1's (BUG-24); `--stage2-splits-only` |
| `test_chunking.py` | `find_continuous_sequences`, `find_audio_aware_sequences`, `split_sequence_at_boundaries`, `create_continuous_chunks` |
| `test_audio_quality.py`, `test_av_offset.py`, `test_audio_from_video.py` | The VAD; the offset's measurement, consensus, sign and command line; reading audio from MP4 with PyAV |
| `test_face_alignment.py`, `test_crop.py` | The stable-point fit, the saved transforms, `--same-frames-as`, the crop's placement and record |
| `test_merge_characters.py`, `test_address_splits.py` | A merge equals one preparation; splits by address, subsets, rejects |
| `test_precompute_latents.py`, `test_latent_cache.py`, `test_editor_mask.py`, `test_epoch_sampling.py` | The latents and the latent cache, the fixed holes, Stage 1's epoch draws |
| `test_preprocessing_failures.py`, `test_preprocessing_env.py` | onnxruntime's GPU provider, MediaPipe's errors, the hosts' job environment |

`python -m flash_lips.scripts.tools.make_synthetic_character --name <name> --frames 200 [--videos 2] --out <dir>` writes a small synthetic character in this layout. It exists to smoke-test training without real footage.

Preparing on a host has its own failure modes: onnxruntime's CUDA build, and MediaPipe's GL library. Those are covered in [SU-02](../tickets/setup/tickets/SU-02-preprocessing-runs-on-the-trainers/README.md).

## 9. Changing a prepared character

| Command | What it does |
|---|---|
| `prepare_character ... --clean` | Deletes `frames/`, `audio/`, `landmarks/` (the blendshapes with it), the Stage 1 splits, the reference pool and `metadata.json`, then prepares the character again. It leaves `latents/` and `stage2/`: run `precompute_latents --overwrite` afterwards |
| `prepare_character --name <name> --audio-only` | The audio again (§5) |
| `prepare_character --name <name> --stage2-splits-only` | `stage2/` again (§6.2) |
| `prepare_character --same-frames-as <dir>` | The same frames, cut with another crop, as a new character (§1) |
| `python -m flash_lips.scripts.tools.sync_character_data --name <name> [--dry-run]` | After frames were deleted by hand: drops them from the Stage 1 split files and the reference pool, and leaves the arrays as they are. It does not touch `stage2/`: run `--stage2-splits-only` afterwards |

Running `prepare_character` on a character again without `--clean` adds the new videos' frames after the existing ones. It refuses a video the character already holds, and a crop other than the one the character was cut with.
