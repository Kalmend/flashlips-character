# DA-03: A selection clip apart from the reported one

| | |
|---|---|
| **Type** | Data |
| **Depends on** | [DA-01](../DA-01-the-obama-addresses-on-the-trainers/README.md) (the address the benchmark clip comes from, on Trainer-1), [DA-02](../DA-02-each-videos-audio-video-offset/README.md) (the clip's audio-video offset), [EX-01](../../../experiments/tickets/EX-01-an-evaluation-harness/README.md) (the harness) |
| **Related** | [EX-22](../../../experiments/tickets/EX-22-the-mask-must-not-tell-the-mouth/README.md) (no checkpoint is picked and reported on the same clip; its checkpoints wait for a pick), [EX-18](../../../experiments/tickets/EX-18-self-reconstruction-against-cross-reconstruction/README.md) (its arms' checkpoints), [BUG-07](../../../bugs/tickets/BUG-07-validation-is-neither-fixed-nor-held-out/README.md) (validation that is neither fixed nor held out) |
| **Estimate** | Half a day |
| **Status** | In progress (2026-12-10): `obama_bench_select` is cut (365.6-425.6 s of the address), prepared, checked and on all three trainers and the laptop; the rule is EX-23's. EX-22's pick is seed 42's EMA model of epoch 29 (Union hole #1, EMA epoch 29; Progress). Oliver kept the equal family weights after viewing the weightings' choices (2026-12-11). Every finished run of EX-18 and EX-19 is scored, and pooled the pick stays first of 284 checkpoints (2026-12-11). The rule is committed (`scripts/evaluation/pick.py`), with a leaderboard of every scored checkpoint (2026-12-11). With Raised hole (EX-25) and Shape-judged 25% #2 scored, the rule picks Raised hole, EMA epoch 39 among 334 checkpoints; whether it replaces Union hole #1 is EX-25's decision (2026-12-12) |

## Motivation

`obama_bench_test` is the clip every result is reported on, because it has published numbers to compare with. A checkpoint picked on it scores too well on it: the pick takes the best of several noisy readings. Two picks already read it:
- the trainer's sync validation (`training.sync_val_clip`) reads its first 250 frames, and picks `*_best_sync.pt`;
- choosing among the fixed-mask checkpoints by their cross-driven numbers would read all of it.

Oliver watched the cross-driven videos side by side (2026-12-09, EX-22's visual check). The fixed mask's gain is visible, but its four best checkpoints cannot be ranked by eye; the pick has to come from metrics against the driver's mouth. Those metrics need a clip of their own: the same speaker in the same setting, never trained on, and never reported.

**The source.** The AD-NeRF clip is the Oval Office address on the BP oil spill, 2010-06-15 (DA-01). The archive's 720p file, `data/obama/benchmark/source/061510_OvalOfficeAddress_720p.mp4` on Trainer-1, runs 1,019.8 s; the clip covers 25.9-345.9 s of it (the train part to 316.8 s, the test part from there). The other 11 minutes, about 26 s before the clip and 674 s after it, are the same room, light, suit and camera, and nothing has trained or been measured on them.

## What changes

1. **Cut one minute (1,500 frames) from the part after the clip.**
   - It starts at a sentence boundary at least 10 s after 345.9 s.
   - It is one shot, with the face frontal throughout. A contact sheet of every 25th frame confirms that.
   - It is re-encoded to constant 25 fps, like DA-01's copies (ffmpeg's `fps=25` filter). It is losslessly coded (qp 0), like the benchmark clip's parts, with the audio kept.
   - The file is written as `data/obama/benchmark/25fps/Obama_select.mp4` on Trainer-1, and its start and end times in the source go in this ticket.
   - One minute is twice the reported clip's length, so a pick reads less noise. Scoring a checkpoint takes about twice as long.
2. **Prepare it as `obama_bench_select`**, the way `obama_bench_test` was prepared:
   - `prepare_character`, which measures the audio-video offset with SyncNet (DA-02);
   - `extract_blendshapes`;
   - the copy under `{data}/evaluation/` that the score jobs read.

   It goes on both trainers and on the laptop (`data/characters/`, gitignored).
3. **Check it** against `obama_bench_test`, and record the numbers here:
   - The ground truth scored by EX-01's `sync`: its Sync-C, and offset 0 after the correction.
   - The face's scale in the crop: FAN's outer-eye-corner distance.
   - The mouth's sharpness, by EX-01's sharpness measure. AD-NeRF's 450 px clip and the archive's 720p frame may not crop the face at the same scale, or with the same compression.
4. **Use it.**
   - Checkpoints are picked by their cross-driven numbers on `obama_bench_select` and reported on `obama_bench_test`.
   - Runs from here on set `training.sync_val_clip` to the selection clip, so `*_best_sync.pt` is picked on it too.
   - EX-22's kept checkpoints (six per seed, and the EMA of every 5th epoch) are scored on it first, then EX-18's arms as they finish. The score jobs run on the trainers: no EMA epochs come to the laptop.

**The selection rule** (set by Oliver on 2026-12-09, before any pick: "the more metrics the better"; the rule is [EX-23](../../../experiments/tickets/EX-23-the-mouth-against-the-drivers-by-more-than-its-opening/README.md)'s).
- **The metrics.** The cross-driven readings against the driver's mouth: EX-01's (the opening's ratio, spread ratio and correlation, LMD) and EX-23's.
  - Only the metrics that pass EX-21's criteria count, on both `obama_bench_test` and this clip, with EX-21's and EX-23's amendments (Oliver, 2026-12-10).
  - So EX-21's spread ratio counts: it passes here, and on the test clip under EX-21's amendment.
  - FAN's closures do not: on the test clip their floor is larger than the whole movement. MediaPipe's closures pass on both.
  - EX-23's blendshape spread does not count, and neither does EX-21's opening ratio, which fails its calibration on both clips.
- **Four families:**
  - shape;
  - motion;
  - appearance;
  - leakage, the readings against the edited frame.
- **Each metric ranks the checkpoints.**
  - A ratio ranks nearest 1 best, a correlation highest, a distance lowest, a leak reading lowest.
  - Two checkpoints within the metric's tie threshold are tied. The threshold is its floor plus the largest difference that separate scoring processes read on the same model: 1.3 times the floor or less for most metrics, and up to 1.65 times for MediaPipe's closures (EX-23's Between processes, 2026-12-09). Each checkpoint is scored in its own process, so a difference below that can come from the scoring alone.
  - The floors and thresholds are this clip's own, from EX-23's matrix on it (the tie-threshold column of "The matrix on the selection clip"; Oliver, 2026-12-10).
- **The pick.**
  - A family's score is its metrics' mean rank.
  - The pick is the checkpoint with the best mean of the four families' scores.
  - A tie at the end is reported, and Oliver picks.
- **Reported beside it:** Sync-C, Sync-D and the image metrics, read against this clip's own ground truth (Sync-C 7.95, Progress below), not against `obama_bench_test`'s.

## Progress

Steps 1-3, 2026-12-09, from `dev` @ `efd2877`. The cut ran on Trainer-1 as a CPU-only job. The preparation and the checks ran on the laptop's RTX 1000 Ada, with `flash_lips` pointed at a clean worktree of `efd2877`: the shared tree held uncommitted harness changes at the time.

### The minute

**Source times: 365.60-425.60 s**, frames 9,140-10,639 of the address at 25 fps.
- The first sentence that starts at least 10 s after 345.9 s is "Beyond compensating the people of the Gulf in the short term, it's also clear we need a long-term plan...". Its speech starts at 366.50 s, after a pause of 1.65 s (from 364.85 s). The cut starts inside that pause.
- The minute ends inside the pause after "...and other Gulf residents." (425.26-426.19 s), so it ends at a sentence boundary too.
- The boundaries come from the audio. Pauses are stretches of 200 ms or more at least 30 dB below the 95th percentile of the RMS (10 ms hops). Whisper `small.en` transcribed each stretch of speech between two pauses. This ran on a local copy of the archive file, whose MD5 equals Trainer-1's (`02d991c309a5184951267b4eb4dbdcd7`).
- **One shot, frontal.** Over 362-429 s there is no cut: the largest mean frame-to-frame difference of 64×36 grey thumbnails is 1.9 grey levels, against a median of 0.46. InsightFace found the face in every second of the minute (60 of 60): yaw from −1° to 13°, pitch from −13° to 11°, roll from −6° to 8°. The contact sheet of every 25th frame (60 frames) shows the same framing and a frontal face throughout. It is kept on the laptop as `output/evaluation/da03/Obama_select_every25th.jpg` (gitignored).

### The cut

Job `da03-cut` on Trainer-1, no GPU, 51 s:

```bash
E="python -m scripts.deployment.ec2"
$E job trainer-1 --name da03-cut -- bash -c 'set -euo pipefail
F={root}/tools/ffmpeg/bin
SRC={data}/obama/benchmark/source/061510_OvalOfficeAddress_720p.mp4
DST={data}/obama/benchmark/25fps/Obama_select.mp4
VF="fps=25,trim=start_frame=9140:end_frame=10640,setpts=PTS-STARTPTS"
test ! -e $DST
nice -n 10 $F/ffmpeg -nostdin -y -v error -threads 8 -i $SRC -map 0:v:0 -map 0:a:0 -vf "$VF" -fps_mode cfr -af "atrim=start=365.6:end=425.6,asetpts=PTS-STARTPTS" -c:v libx264 -qp 0 -preset medium -pix_fmt yuv420p -threads 8 -c:a aac -b:a 192k -movflags +faststart -f mp4 {out}/Obama_select.mp4
$F/ffprobe -v error -count_frames -show_entries stream=... {out}/Obama_select.mp4
nice -n 10 $F/ffmpeg -nostdin -v error -threads 8 -i $SRC -map 0:v:0 -vf "$VF" -pix_fmt yuv420p -f md5 -
nice -n 10 $F/ffmpeg -nostdin -v error -threads 8 -i {out}/Obama_select.mp4 -map 0:v:0 -pix_fmt yuv420p -f md5 -
cp {out}/Obama_select.mp4 $DST'
$E fetch trainer-1 da03-cut --checkpoints none
```

The `fps=25` filter runs over the whole address before the trim, so the frames are those of a 25 fps copy of the address, as DA-01 made them. The rest is DA-01's `cut_command`.

`data/obama/benchmark/25fps/Obama_select.mp4` on Trainer-1:
- 1,500 frames, 1280×720, H.264 qp 0 (High 4:4:4 Predictive, yuv420p), `r_frame_rate` and `avg_frame_rate` 25/1.
- Video and audio both start at 0 and last 60.000 s. The audio is AAC, 192 kb/s, 48 kHz, stereo.
- The decoded frames are MD5-identical to frames 9,140-10,639 of the source through `fps=25` (`2fa2d6b0dc670ced9850121019b019a7`).
- 170,430,076 bytes, MD5 `8623e50c8ff748d91382f9f3867bb97f`. The laptop's fetched copy and Trainer-2's uploaded copy have the same MD5.

### The preparation

As `obama_bench_test`'s evaluation copy was made: `prepare_character` on the video, then `extract_blendshapes`, into the evaluation folder. No latents: neither the score jobs nor the trainer's sync validation read them.

```bash
python -m flash_lips.scripts.preprocessing.prepare_character --video output/ec2/trainer-1/da03-cut/output/Obama_select.mp4 --name obama_bench_select --output-dir output/evaluation/characters
MEDIAPIPE_FACE_LANDMARKER_PATH=output/evaluation/models/face_landmarker.task python -m flash_lips.scripts.preprocessing.extract_blendshapes --name obama_bench_select --data-root output/evaluation/characters
python -m flash_lips.scripts.preprocessing.prepare_character --name obama_bench_select --output-dir output/evaluation/characters --validate-only
```

- **Faces:** 1,488 of 1,500 frames, in 139 s. 12 frames have no face, in 6 gaps (at kept frames 21, 118, 441, 752, 1,216 and 1,304). Mean detection confidence 0.877.
- **Offset: −3**, measured by SyncNet: 11 spans of 5 s, 11 confident windows, all at −3, median Sync-C 8.71. 3 frames have no audio, so 1,485 frames have audio.
- Blendshapes for 1,488 of 1,488 frames.
- Stage 1 splits 1,166 / 125 / 125, 200 references. Stage 2: 77.6% of frames have speech, 6 sequences, split 8 / 1 / 1 chunks.
- `--validate-only`: PASSED.

A first run stopped after the Stage 2 splits: rich could not print "✓" to a log file in cp1252. It was deleted and run again with `PYTHONUTF8=1`.

### The copies

| Where | Path | metadata.json records the video as |
|---|---|---|
| Laptop | `output/evaluation/characters/obama_bench_select` | `output\ec2\trainer-1\da03-cut\output\Obama_select.mp4` |
| Laptop | `data/characters/obama_bench_select` | `/home/ubuntu/flash_lips/data/obama/benchmark/25fps/Obama_select.mp4` |
| Trainer-1 and Trainer-2 | `{data}/evaluation/obama_bench_select` (from the first) | the laptop's path |
| Trainer-1 and Trainer-2 | `{data}/characters/obama_bench_select` (from the second) | the hosts' path |
| Trainer-1 and Trainer-2 | `{data}/obama/benchmark/25fps/Obama_select.mp4` | |

The two copies hold the same files; only the path in `metadata.json` differs. `load_clip` reads a clip's audio from the video its `metadata.json` records, and the trainer's sync validation (`training.sync_val_clip`) gives no other. So `characters/obama_bench_select` records the hosts' path, as `characters/obama_bench_test` does, and works as `training.sync_val_clip={data}/characters/obama_bench_select`. The score jobs read `evaluation/obama_bench_select` with `--audio {data}/obama/benchmark/25fps/Obama_select.mp4`, as they read `obama_bench_test` with `Obama_test.mp4`. The video is on Trainer-2 for that reason.

```bash
$E push-data trainer-1 output/evaluation/characters/obama_bench_select --name evaluation/obama_bench_select
$E push-data trainer-1 data/characters/obama_bench_select --name characters/obama_bench_select
# Trainer-2: the same two, and the video
$E push-data trainer-2 output/ec2/trainer-1/da03-cut/output/Obama_select.mp4 --name obama/benchmark/25fps/Obama_select.mp4
```

Checked on both hosts:
- Each copy has 1,706 files, 1,488 of them frames, and the same bytes as the laptop's: 164,700,165 for the evaluation copy, 164,700,183 for the characters copy. The MD5 of every file, listed in order, gives the laptop's digest on both hosts.
- The video's MD5 is `8623e50c8ff748d91382f9f3867bb97f` on both.
- On Trainer-1, `load_clip` (CPU, the job's code snapshot) loads `characters/obama_bench_select` from its recorded path, and `evaluation/obama_bench_select` with the video given: 1,485 frames each, with blendshapes, and the same audio.

The laptop keeps no copy of the video. The cut job's own copy, in `runs/da03-cut/output/` on Trainer-1, was deleted on 2026-12-10 (approved by Oliver), so `ec2 fetch trainer-1 da03-cut` no longer brings it. The video stays at `{data}/obama/benchmark/25fps/Obama_select.mp4` on both hosts (MD5 checked the same day). To score on the laptop, copy it from there to the path the laptop's evaluation copy records, `output\ec2\trainer-1\da03-cut\output\Obama_select.mp4`.

### The checks against obama_bench_test

Both clips' evaluation copies, scored the same way at `efd2877`. Sync is EX-01's `export` (the prepared crops with the audio moved by the recorded offset) and then `sync`, with the codec round trip. The face scale and the sharpness come from a scratch script (not committed) that calls the harness's `FanLandmarks`, `masks_of`, `full_blur_region`, `mouth_sharpness` and `blur_calibration`.

| | `obama_bench_test` | `obama_bench_select` |
|---|---|---|
| Source | AD-NeRF's 450 px clip, its last 728 frames | the archive's 720p address, 365.60-425.60 s |
| Frames: cut / with a face / with audio | 728 / 706 / 698 | 1,500 / 1,488 / 1,485 |
| Gaps where no face was found | 8 | 6 |
| Offset measured by preprocessing | −6 | −3 |
| `sync` on the cut file: offset / Sync-C / Sync-D | −6 / 8.539 / 6.793 | −3 / 8.364 / 7.027 |
| **`sync` on the prepared ground truth: offset / Sync-C / Sync-D** | **0** / 8.378 / 6.605 | **0** / 7.948 / 7.298 |
| The same, first 250 frames (`training.sync_val_frames`) | 0 / 8.433 / 6.627 | 0 / 7.683 / 7.239 |
| **FAN outer-eye-corner distance in the 256 px crop**, 40 frames: median (range) | 125.1 (121.0-132.1) | 126.0 (115.0-132.0) |
| The same in the source frame, frame px per crop px: median of 40 | 0.930 | 0.930 |
| FAN opening, mean / std, all frames | 0.103 / 0.053 | 0.100 / 0.053 |
| **Lips sharpness** (EX-01's measure, all frames pooled) | 1,156 | 2,287 |

- **Offset.** The ground truth reads offset 0 after the correction, on both clips. The test clip reproduces DA-02's numbers (698 frames, 8.378, 6.605).
- **Sync-C is lower on the selection clip**: 7.95 against 8.38 on the prepared crops, 7.68 against 8.43 on the first 250 frames. The cut file itself scores 0.18 lower than `Obama_test.mp4`. Preparing costs 0.42 on the selection clip and 0.16 on the test clip; why is not measured here. A model's Sync-C on the selection clip is to be read against 7.95, not against 8.38.
- **Scale.** The face is the same size: 116 px between the outer eye corners in both source frames (median of 40), 125-126 px in both crops. AD-NeRF's 450 px frame is the 720p frame cropped, not resized.
- **Sharpness.** The selection clip's lips are 1.98 times as sharp. On the selection clip's own blur curve, the test clip's lips are as soft as the selection clip's blurred by σ 0.64 px. It is not the scale: the faces are the same size in both frames. The harness measures an output's blur σ against the clip it edits, so σ and the blur-matched readings on the two clips do not compare with each other.

### EX-22's pick (2026-12-10)

**Scoring.**
- Jobs: `da03-score-ex22-s42` (Trainer-2) and `da03-score-ex22-s43` (Trainer-1), commit `315afff`.
- What they run: EX-01's `stage1` on all 1,485 frames of `obama_bench_select`, with `--face-landmarker` and `--amp --batch-size 4 --no-speed`, one process per checkpoint.
- What is scored: each run's 25 checkpoints, the six it keeps and the EMA model of every 5th epoch (4 to 94). In the cross-driven score, the driver is the clip 742 frames later.
- Time and output: 3.5 h per run on one L40S. Videos are saved for the six kept checkpoints only.
- Where the results are:
  - On the hosts: `runs/<job>/output/`.
  - On the laptop (gitignored), in `output/evaluation/da03/`: the reports (`scores_ex22-s42.json`, `scores_ex22-s43.json`), the job scripts, and the rule's script and result (`pick.py`, `pick_ex22.md`, `pick_ex22.json`). The script is a scratch script, not committed.

**How the rule was applied.**
- **51 metrics count.** Their ties use the tie-threshold column of EX-23's matrix on this clip.
  - **Shape (20):**
    - EX-21's spread ratio, opening r and LMD;
    - FAN's and MediaPipe's width r, width spread, w/h r, w/h spread, area ratio, area spread, area r and contour distance;
    - the blendshape r.
  - **Motion (11):**
    - both landmarkers' velocity spread, velocity r, lag and peak ratio;
    - MediaPipe's closures;
    - the flicker ratio;
    - SyncNet's visual distance.
  - **Appearance (5):** teeth r, teeth ratio, cavity r, cavity ratio and lip ΔE.
  - **Leakage (15):** the reading against the edited frame (`_edited`) of each counted metric that has one.
- **Where the rule leaves a choice:**
  - **Ranks.** A checkpoint's rank is 1 + the number of checkpoints better than it by more than the threshold.
  - **Leak-reading thresholds.** A leak reading takes the threshold of the metric it is made of. EX-23 gives it that metric's verdict but no threshold. Two scorings of the same weights differ by at most 0.46 times that threshold.
  - **Directions.** Leak correlations rank lowest best and leak distances highest best. The lag ranks nearest 0. MediaPipe's closures, a recall, rank highest best.
  - **Families.** EX-21's three metrics are in shape; with them in motion, the pick is the same.
  - **Seam ΔE.** It is reported beside, not ranked, because it is not a reading against the driver's mouth. Ranked in appearance, it leaves the first three the same.
  - **Duplicates.** All 50 checkpoints are ranked, though three pairs are the same weights under two names: seed 42's `best` and `best_sync`, seed 42's `ema_best_sync` and `ema_epoch019`, and seed 43's `ema_best_sync` and `ema_epoch014`.

**The result.** The 50 checkpoints of both seeds, pooled:

| # | Checkpoint (epoch) | Final | Shape / motion / appearance / leakage | Cross Sync-C | Spread ratio | Opening r |
|---|---|---|---|---|---|---|
| 1 | **seed 42 `ema_epoch029`** | **6.17** | 4.40 / 3.27 / 7.40 / 9.60 | 6.35 | 0.824 | 0.857 |
| 2 | seed 42 `ema_best` (27) | 6.77 | 5.10 / 3.91 / 8.40 / 9.67 | 6.29 | 0.814 | 0.853 |
| 3 | seed 42 `ema_epoch024` | 7.56 | 4.25 / 3.73 / 11.00 / 11.27 | 6.36 | 0.816 | 0.854 |
| 4 | seed 42 `ema_epoch034` | 7.85 | 6.45 / 4.00 / 8.40 / 12.53 | 6.25 | 0.810 | 0.859 |
| 5 | seed 43 `ema_epoch034` | 8.76 | 8.80 / 4.36 / 16.60 / 5.27 | 6.36 | 0.801 | 0.850 |

- **The pick is seed 42's EMA model of epoch 29.** The files are `visual_editor_ema_epoch029.pt` and `lips_encoder_ema_epoch029.pt` in `runs/ex22-stage1-fixed`, on Trainer-2.
- **It is not a tie.** It is 0.60 ahead. Two scorings of the same weights differ by 0.01-0.20 in the final score.
- **The same first three, in the same order,** come out under every variant tried:
  - ranks shared within a tie (midranks);
  - plain ranks with no threshold;
  - the metrics on which every checkpoint ties left out;
  - EX-21's metrics counted in motion;
  - the duplicates left out;
  - the epoch-4 EMA models left out;
  - the seam ΔE ranked in appearance.

  Seed 42 alone picks the same checkpoint. Seed 43 alone picks its `ema_epoch034`.
- **The first three are neighbouring EMA epochs of one seed.** Only 12-15 of the 51 metrics separate any two of them.
- **Both seeds' epoch-4 EMA models are degenerate** (mouth blur σ 2.0-2.2 px, lip ΔE 14). They rank last, yet they have the best leakage scores: a blurred mouth follows nothing.
- **This clip shows the colour mismatch more.** Lip ΔE is 3.3-4.4 here, cross-driven, against about 1.6 on the test clip, and self-driven it is as high.

**A pairwise reading prefers another checkpoint.** In this reading, a family goes to the checkpoint better beyond the threshold on more of its metrics, and a pair to the one that wins more families.
- Seed 43's `best_sync` (live model, epoch 15) beats all 49 others.
- Against the pick it is better on 22 metrics and worse on 11: shape 10-3, leakage 9-0, motion 3-3, appearance 0-5.
- It has the highest cross Sync-C: 6.43 against 6.35.
- By the rule it is 13th. Its lip ΔE is 4.43 against 3.59 (46th of 50), and its teeth ratio 0.54 against 0.62. Self-driven its lip ΔE is also higher, 4.35 against 3.57.
- Weighting the four families equally gives up a mouth that follows the driver more and leaks less, for better colour. Oliver judged the trade by eye and kept the equal weights (below).

**On `obama_bench_test`, the pick is scored the way EX-22 scored its six checkpoints.**
- Job `da03-score-t2-arms2`, folder `ex22-pick-test`, commit `0eb7d55`.
- EX-22's six were scored at `bed983f`. The readings both revisions take agree within the scoring noise: seed 42's `best`, re-read at `74c3589` (EX-23), gives Sync-C 6.44 against 6.45 and spread ratio 0.790 against 0.790.

| Checkpoint (epoch) | Self Sync-C | Self opening | Self PSNR | Self LPIPS | Cross Sync-C | Cross Sync-D | Cross opening | Cross spread (FAN / MediaPipe) | Cross r | r with the edited frame (FAN / MediaPipe) | Cross ΔE inside / outside |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Pick: seed 42 `ema_epoch029`** | 8.09 | 0.991 | 32.53 | 0.0288 | **6.59** | 8.48 | 0.954 | **0.830** / 0.874 | 0.886 | 0.189 / 0.222 | 1.24 / 0.85 |
| seed 42 `best` (33), EX-22's headline | 8.16 | 0.975 | 32.11 | 0.0303 | 6.45 | 8.49 | 0.941 | 0.790 / 0.837 | 0.887 | 0.181 / 0.222 | 1.33 / 0.96 |
| seed 42 `ema_best` (27) | 8.00 | 1.001 | 32.52 | 0.0289 | 6.50 | 8.50 | 0.960 | 0.819 / 0.857 | 0.886 | 0.184 / 0.222 | 1.25 / 0.86 |
| seed 43 `best_sync` (15) | 8.06 | 0.974 | 31.92 | 0.0325 | 6.79 | 8.29 | 0.929 | 0.888 / 0.906 | 0.882 | 0.166 / 0.226 | 1.44 / 0.94 |

- **Against EX-22's headline `best`,** the pick has:
  - cross Sync-C 0.14 higher, about half EX-22's seed noise of 0.27;
  - a spread ratio 0.04 higher, beyond the seed noise of 0.031;
  - a seam ΔE 0.09 lower;
  - self-driven, PSNR 0.4 dB higher and LPIPS 0.0015 lower;
  - the same r with the driver and with the edited frame.
- **The test clip can't rank the pick against seed 43's `best_sync`.** That checkpoint was picked by the trainer's sync check on this clip's first 250 frames.
- **The video:** `output/ec2/trainer-2/da03-score-t2-arms2/output/ex22-pick-test/ex22_pick_vs_s43_best_sync.mp4` (gitignored). It shows the driver, the edited frame, the pick and seed 43's `best_sync`, with the driver's audio.

**The weighting, by eye (Oliver, 2026-12-11).** Three weightings of the four families were compared:
- all families equal (the rule);
- every metric equal;
- appearance left out.

Under each, the checkpoints placed 1st, 2nd, 4th and 6th were viewed on `obama_bench_test`, cross-driven. Those are the places where the weightings disagree, and the first two at which "families equal" and "metrics equal" do (job `da03-score-t2-arms3` rendered seed 42's `ema_epoch034` and `ema_epoch039` for this). Naming: Union hole #1 is seed 42, Union hole #2 is seed 43.

| Place | Families equal | Metrics equal | Appearance left out | Oliver |
|---|---|---|---|---|
| 1st | Union hole #1, EMA epoch 29 | the same | Union hole #2, epoch 15 (`best_sync`) | Union hole #1, EMA epoch 29 is clearly better |
| 2nd | Union hole #1, EMA epoch 27 (`ema_best`) | the same | Union hole #1, EMA epoch 29 | Indistinguishable |
| 4th | Union hole #1, EMA epoch 34 | Union hole #2, epoch 15 | Union hole #1, EMA epoch 27 | Metrics equal's is the worst, by detail; of the other two, a slight edge to families equal |
| 6th | Union hole #1, EMA epoch 39 | Union hole #1, EMA epoch 34 | the same as metrics equal | Indistinguishable |

- **Neighbouring EMA snapshots differ, but not visibly.** They are distinct files: different checksums, and stored epochs 27, 29, 34 and 39. The mean difference of their videos in the hole is 0.41 (epochs 27 against 29) and 0.54 (34 against 39), on a 0-255 scale. For comparison:
  - the same weights rendered twice: 0.02;
  - Union hole #1, EMA epoch 29 against its live epoch 33: 2.01;
  - EMA epoch 29 against Union hole #2, epoch 15: 2.73.
- **The visible comparisons all lose with Union hole #2, epoch 15.** That checkpoint wins only when appearance is left out, or places high when every metric weighs the same. It also has the softest mouth of those compared: harness blur σ 0.87 px, against 0.70-0.75 for the Union hole #1 EMA models.
- **Decided by Oliver (2026-12-11): the rule keeps the four families at equal weight.** The pick stays Union hole #1, EMA epoch 29.
- **The rule does not read sharpness,** which is what the eye judged here. The harness measures it (`mouth_blur_matched`), but EX-23 did not validate it. Whether it joins the appearance family is open.
- **The videos** are in `output/ec2/trainer-2/da03-score-t2-arms2/output/ex22-pick-test/` (gitignored): `weighting_first_places.mp4`, `weighting_second_places.mp4`, `weighting_fourth_places.mp4` and `weighting_sixth_places.mp4`.

### The Shape-judged runs' pick (2026-12-11)

- **Scoring.** Jobs `da03-score-t3-<arm>` on Trainer-3, from `0eb7d55`, 00:18-02:43 UTC. Each run's 26 checkpoints were scored as above, two processes per GPU at once. About 11 minutes per checkpoint per process.
- **A checkpoint the rule cannot rank.** The four runs' epoch-4 EMA models render no teeth on this clip, so their teeth r is not a number. The rule's script stops on such a reading.
  - They are left out, as EX-22's degenerate epoch-4 models ranked last anyway.
  - The rule does not say what to do with an undefined reading. This is the first time one occurred.
- **The result** is in [EX-19](../../../experiments/tickets/EX-19-a-seamless-face-without-a-muted-mouth/README.md) (2026-12-11).
  - Pooled with Union hole #1 and #2 (148 checkpoints), the pick stays Union hole #1, EMA epoch 29.
  - Shape-judged 25%, EMA epoch 29 is second, 0.94 behind.
  - The reports: `output/evaluation/da03/scores_ex19-v2-<arm>.json`, with `-no4` copies without the epoch-4 EMA models. The results: `pick_ex19-v2.md` (the four runs) and `pick_fixed_vs_v2.md` (pooled with Union hole #1 and #2). All gitignored.

### Every scored run, pooled (2026-12-11)

**Scoring.**
- The runs: EX-18's four Cross-share runs and EX-19's two Blanked reference runs, each run's kept checkpoints scored as above.
- Jobs, all from `0eb7d55`:
  - `da03-score-t1-arms` on Trainer-1, 2026-12-10 17:33 to 12-11 02:41 UTC: Cross-share 50%, Blanked reference 100%, Cross-share 25%;
  - `da03-score-t2-arms2` and `da03-score-t2-arms3` on Trainer-2, to 04:59 UTC: Cross-share 75%, Cross-share 100%, Blanked reference 50%.
- Cross-share 25% stopped at epoch 38 (EX-18), so it has 13 checkpoints: the EMA models to epoch 34, its four named checkpoints, and the epoch-37 weights, live and EMA.
- **Left out, as before:** every run's epoch-4 EMA model. Cross-share 100%'s renders no teeth, as the Shape-judged runs' did. So does Blanked reference 100%'s `ema_best_sync` (epoch 5), which is left out too.
- **Pooled with the Shape-judged runs and Union hole #1 and #2:** 284 checkpoints of 12 runs, 51 metrics. Each run's best place:

| Place | Checkpoint | Final | Shape / motion / appearance / leakage | Cross Sync-C | Spread ratio | Opening r | r with the edited frame |
|---|---|---|---|---|---|---|---|
| 1 | **Union hole #1, EMA epoch 29 (the pick)** | **34.59** | 17.45 / 11.09 / 46.40 / 63.40 | 6.35 | 0.824 | 0.857 | 0.150 |
| 2 | Shape-judged 25%, EMA epoch 29 | 36.85 | 19.35 / 19.64 / 58.20 / 50.20 | 6.52 | 0.811 | 0.853 | 0.134 |
| 15 | Union hole #2, EMA epoch 44 | 47.39 | 33.05 / 14.91 / 86.60 / 55.00 | 6.21 | 0.789 | 0.853 | 0.139 |
| 23 | Shape-judged 50% #2, EMA epoch 39 | 51.03 | 37.25 / 21.55 / 84.00 / 61.33 | 6.46 | 0.789 | 0.852 | 0.122 |
| 28 | Shape-judged 50% #1, EMA epoch 44 | 52.67 | 38.65 / 30.09 / 66.00 / 75.93 | 6.31 | 0.800 | 0.862 | 0.124 |
| 105 | Cross-share 75%, EMA epoch 64 | 89.30 | 119.40 / 81.73 / 39.20 / 116.87 | 5.88 | 0.737 | 0.848 | 0.145 |
| 127 | Blanked reference 50%, EMA epoch 54 | 99.51 | 127.05 / 71.18 / 58.60 / 141.20 | 5.70 | 0.746 | 0.830 | 0.167 |
| 133 | Shape-judged 75%, `best` (epoch 90) | 101.73 | 99.90 / 45.09 / 151.80 / 110.13 | 5.70 | 0.784 | 0.821 | 0.138 |
| 186 | Cross-share 100%, EMA epoch 69 | 127.73 | 148.75 / 161.36 / 197.60 / 3.20 | 1.94 | 0.904 | 0.121 | −0.020 |
| 216 | Cross-share 50%, `ema_best` (epoch 62) | 157.99 | 181.05 / 138.09 / 102.80 / 210.00 | 4.95 | 0.674 | 0.702 | 0.262 |
| 235 | Blanked reference 100%, `best_sync` (epoch 8) | 169.60 | 231.25 / 182.00 / 222.00 / 43.13 | 0.78 | 0.724 | 0.093 | 0.075 |
| 246 | Cross-share 25%, `ema_best` (epoch 37) | 180.09 | 184.75 / 168.09 / 116.80 / 250.73 | 4.30 | 0.666 | 0.486 | 0.488 |

The family scores are mean ranks of 284, 1 best. The last four columns are cross-driven on this clip; the r with the edited frame is FAN's opening.

**What it says.**
- **The pick stays Union hole #1, EMA epoch 29,** 2.26 ahead of Shape-judged 25%, EMA epoch 29. The first three are the same as among 148.
  - Every variant of the rule keeps it first except plain ranks without a threshold. Those put Shape-judged 25%, EMA epoch 29 first, as among 148, and the pick third, 0.10 behind.
  - The pairwise reading again prefers Union hole #2, epoch 15 (`best_sync`), which beats all 283 others head to head.
- **No run with cross samples comes close except the Shape-judged ones.** Every Cross-share and Blanked reference run places 105th or lower.
- **At the same share, the form of the cross sample orders the runs, but not the same way at every share:**

| Share | Cross-share (EX-18) | Blanked reference (variant 1) | Shape-judged (variant 2) |
|---|---|---|---|
| 25% | 246th | | 2nd |
| 50% | 216th | 127th | 23rd and 28th |
| 75% | 105th | | 133rd |
| 100% | 186th | 235th | |

  - Shape-judged helps most at 25% and 50%. At 75% Cross-share places higher.
  - Cross-share 25% places last of the runs' bests. Its mouth follows the edited frame as much as the driver (r 0.49 with each), the strongest leak of any run (EX-18).
- **The leakage family does not see a copy of the reference.** The five best leakage scores of all 284 checkpoints are Cross-share 100%'s (2.2-3.0).
  - It copies the reference's mouth (EX-18: r 0.90 with it). So its mouth follows neither the driver (r 0.12) nor the edited frame (r −0.02).
  - The leakage family reads only against the edited frame. Shape and motion place the run low anyway, at 186th.
- **Cross-share 75% has the best appearance scores of any run.** Its EMA epochs 39, 44, 49 and 64 hold the four best of all 284 (37.8-43.8, against the pick's 46.4).
  - At epoch 64, against the pick: teeth r 0.735 against 0.684, cavity ratio 0.951 against 0.906, lip ΔE 3.48 against 3.59. Its teeth ratio is lower, 0.54 against 0.62.
  - Its shape and motion are far behind (119.4 and 81.7, against 17.5 and 11.1).
  - Not followed up: whether its cross samples, judged against B as a whole image, are what improves the colour.
- **The same weights scored twice differ by 0.02-1.23 in the final score**, in 16 of 17 pairs.
  - The exception is Blanked reference 100%'s EMA epoch 99: 174.57 against 180.75. Its w/h spread differs by 5.8 times the threshold.
  - That run's outputs are degenerate: the mouth is blurred (harness σ 1.6-1.8 px; the only other checkpoint above 1.5 is Shape-judged 75%'s EMA epoch 9), shows no teeth (teeth ratio 0.00 at its best) and does not follow the driver (r 0.09). On such an output a ratio of two spreads swings between scorings.
  - It places 235th or lower under either reading.
- **Where the results are** (gitignored), in `output/evaluation/da03/`:
  - the reports `scores_<run>.json`, with `-no4` copies;
  - the pooled result `pick_pooled.md` and `pick_pooled.json`, with every run ranked alone.

### Sharpness in the appearance family: a first check (2026-12-11)

**Oliver (2026-12-11):** sharpness likely belongs in the rule; it is one of the most noticeable differences, the
more so between undertrained models.

**The reading.** The harness's mouth blur σ (`cross.mouth_blur_matched.blur_sigma`): the Gaussian blur, in pixels,
that brings the clip's own lips to the output's sharpness. Lower is sharper. It is read for all 284 checkpoints.

**Its tie threshold is missing.** EX-23's matrix does not read it, so it has no floor. The same weights scored
twice differ by at most 0.0002 px (12 pairs), so the threshold would be its floor alone. So the pooled pick was
ranked again with blur σ as a sixth appearance metric, at four trial thresholds (scratch script
`output/evaluation/da03/sharp_check.py`, not the rule):

| Threshold (px) | 1st | 2nd | 3rd | Union hole #2, EMA 44 | Union hole #2, `best_sync` | Cross-share 75%, EMA 64 |
|---|---|---|---|---|---|---|
| none (the rule) | Union hole #1, EMA 29 (34.59) | Shape-judged 25%, EMA 29 | Union hole #1, `ema_best` | 15th | 34th | 105th |
| 0.01 | Union hole #1, EMA 29 (35.69) | Union hole #1, `ema_best` | Shape-judged 25%, EMA 29 | 16th | 37th | 117th |
| 0.02 | the same (35.36) | the same | the same | 15th | 36th | 117th |
| 0.05 | the same (33.82) | the same | the same | 15th | 37th | 117th |
| 0.10 | the same (32.94) | the same | the same | 15th | 32nd | 117th |

- **The pick stays first at every threshold.** Its blur σ is 0.986 px on this clip.
- **Shape-judged 25% falls to third,** behind the pick's `ema_best` (0.981): its mouth is softer, 1.017.
- **Cross-share 75% falls from 105th to 117th** (1.021). Union hole #2's `best_sync`, the softest of the
  candidates Oliver viewed (1.058), moves from 34th to 32nd-37th: the other appearance metrics already rank it low.
- **Later epochs are sharper:** Union hole #1's EMA epochs 34, 39 and 44 read 0.968, 0.948 and 0.939. Memorising
  the training frames sharpens the mouth; the rule's other families hold those epochs back.

**What is left before it counts.** A floor, from EX-23's matrix with blur σ added to what `validity` reads, run
again on the selection clip (about 7 GPU-hours if nothing is cached). Until then, the rule stays as set.

### The rule committed, and a leaderboard (2026-12-11)

- **The rule is `scripts/evaluation/pick.py`** (`python -m flash_lips.scripts.evaluation.pick`), the scratch
  script ported.
  - It reads the JSON paths, the families and the leak readings from `mouth_metrics`, and checks the matrix's
    families against the code on every run.
  - EX-23's between-process table and its printed tie thresholds stay in the module, with their source.
  - `--blur-trial` adds the blur σ check above as a variant, marked as not the rule.
- **It reproduces the pooled pick exactly.** On the 12 runs' `-no4` score files it gives `pick_pooled.json`'s
  order of all 284 checkpoints, bit for bit, with the same final and family scores, ranks and values. The
  Markdown report differs only in how the inputs' paths are written.
  - At 0.02 px, `--blur-trial` gives `sharp_check.py`'s result: 35.36 first; Union hole #2, EMA 44 15th;
    `best_sync` 36th; Cross-share 75%, EMA 64 117th.
  - `scripts/tests/test_pick.py` repeats the reproduction wherever the score files are present.
- **The run list:** [`docs/tickets/leaderboard_runs.json`](../../../leaderboard_runs.json).
  - It holds each run's plain name, folder, seed, score file and train.log, the tags that hold the same
    weights, and the tags left out.
  - `python -m flash_lips.scripts.evaluation.pick --runs docs/tickets/leaderboard_runs.json --per-run` ranks every
    run in it. A newly scored run is one entry.
- **The leaderboard:** [`docs/tickets/leaderboard.html`](../../../leaderboard.html), made by
  `python -m flash_lips.scripts.evaluation.leaderboard`. Open it from the disk.
  - One row per checkpoint, named as OVERVIEW names them, with the run's plain name in its own column.
  - Sortable by the rule's place, final and family scores, and by the four competing readings: mid-rank, plain
    ranks, the pairwise Copeland score and the blur σ trial, each with the checkpoint's place under it.
  - 14 raw readings by default; any of the 51 counted metrics can be added as a column.
  - A view of each run's best checkpoint by the rule, and a filter by name.
  - A second tab holds the checkpoints scored on `obama_bench_test`: each scored run's pick, and EX-22's six
    kept checkpoints of each seed (22 since 2026-12-12).
  - On that tab the rule ranks the checkpoints whose reports hold every counted metric among themselves, with the
    test clip's tie thresholds: its own floor (EX-23's matrix on the test clip) plus the same between-process
    difference (`pick.with_floors`). It shows the same breakdown as the selection tab: place, final and family
    scores, and the competing readings (Oliver's request, 2026-12-11). It is a reading, not the pick.
  - EX-22's twelve were scored again with the current harness, so that all 18 are ranked (Oliver's approval,
    2026-12-11): jobs `ex22-rescore-test-s42` on Trainer-2 and `ex22-rescore-test-s43` on Trainer-1, from
    `0edb0e8`, 5 min a checkpoint. On the 66 readings EX-22's reports (`bed983f`) also hold, the new ones agree
    within 1%, apart from correlations near zero.
  - The page records the score files' MD5s and the commit of the code that made it.

**The 18 on the test clip** (2026-12-12). The selection places are among the 284 checkpoints of 12 runs, before
Raised hole and Shape-judged 25% #2 were scored:

| Test place | Checkpoint | Final | Shape | Motion | Appearance | Leakage | Selection place |
|---|---|---|---|---|---|---|---|
| 1 | Union hole #1, EMA epoch 29 (the pick) | 2.57 | 2.90 | 1.73 | 2.60 | 3.07 | 1 |
| 2 | Union hole #1, `ema_best` (EMA epoch 27) | 2.92 | 4.05 | 1.91 | 2.80 | 2.93 | 3 |
| 3 | Union hole #2, `best_sync` (epoch 15) | 3.68 | 2.15 | 1.36 | 8.80 | 2.40 | 34 |
| 4 | Shape-judged 25% #1, EMA epoch 29 | 3.90 | 4.45 | 3.55 | 2.80 | 4.80 | 2 |
| 5 | Union hole #1, `best_sync` (epoch 33) | 4.62 | 4.50 | 3.00 | 7.40 | 3.60 | 25 |
| 7 | Union hole #1, `best` (epoch 33) | 4.73 | 4.70 | 2.82 | 7.80 | 3.60 | 27 |
| 9 | Shape-judged 50% #1, EMA epoch 44 | 5.50 | 5.95 | 3.73 | 5.60 | 6.73 | 28 |
| 15 | Shape-judged 50% #2, EMA epoch 39 | 6.74 | 7.20 | 3.91 | 8.00 | 7.87 | 23 |
| 17 | Cross-share 75%, EMA epoch 64 | 8.67 | 12.60 | 8.36 | 2.40 | 11.33 | 105 |
| 18 | Shape-judged 75%, EMA epoch 69 | 10.22 | 11.45 | 7.91 | 10.00 | 11.53 | 152 |

- **The pick stays first.** Mid-rank, plain ranks and the blur σ trial also put it first; Copeland puts it second.
  Second by the rule is its neighbour, EMA epoch 27, 3rd on the selection clip.
- **Copeland's first is Union hole #2's `best_sync`.** It has the best shape and motion scores of the 18 and the
  third-worst appearance, the trade the selection clip's pairwise reading showed (above). The trainer chose it by
  its sync check on this clip's first 250 frames, so this clip favours it; on the selection clip it is 34th.
- **Shape-judged 25% #1, EMA epoch 29 is 4th,** behind two of Union hole #1's checkpoints and that `best_sync`.
- **Places a few apart are within the scoring noise.** Union hole #1's `best` and `best_sync` hold the same weights,
  scored in two processes: 235 of their 332 readings differ, and the rule places them 5th and 7th.

**DA-04's open question 7 is answered:** the pick script is committed.

### Fourteen runs pooled: Raised hole first (2026-12-12)

Two more runs were scored on the selection clip, each run's 26 kept checkpoints as above, from `0edb0e8`:
- Raised hole (EX-25's arm B), job `da03-score-t1-ex25-b` on Trainer-1;
- Shape-judged 25% #2 (EX-19, seed 43), job `da03-score-t2-p025-s43` on Trainer-2.

Both ran 2026-12-11 23:59 to 12-12 02:19 UTC. Both runs' epoch-4 EMA models are left out, as before. The run list
holds both, so `pick --runs docs/tickets/leaderboard_runs.json --per-run` gives this result (`pick_pooled14.md`,
gitignored).

**334 checkpoints of 14 runs, 51 metrics.** Each run's best place:

| Place | Checkpoint | Final | Shape / motion / appearance / leakage |
|---|---|---|---|
| 1 | **Raised hole, EMA epoch 39** | **35.51** | 33.10 / 13.55 / 68.60 / 26.80 |
| 14 | Union hole #1, EMA epoch 29 | 49.35 | 35.25 / 16.82 / 54.00 / 91.33 |
| 18 | Shape-judged 25% #1, EMA epoch 29 | 53.42 | 38.80 / 30.00 / 69.60 / 75.27 |
| 37 | Shape-judged 25% #2, EMA epoch 44 | 63.38 | 45.50 / 30.36 / 108.00 / 69.67 |
| 44 | Union hole #2, EMA epoch 44 | 66.20 | 56.85 / 26.09 / 101.60 / 80.27 |
| 59 | Shape-judged 50% #2, EMA epoch 39 | 71.47 | 61.95 / 33.55 / 104.00 / 86.40 |
| 61 | Shape-judged 50% #1, EMA epoch 44 | 72.84 | 60.10 / 46.73 / 80.00 / 104.53 |

The other seven runs place 155th or lower, in the same order as among 284.

- **Raised hole takes the first 12 places,** and every reading of the rule puts one of its checkpoints first. Its
  `best_sync` beats all 333 others head to head.
- **It wins on the leak and loses on appearance.** Its mouth follows the edited frame at r 0.077 against Union
  hole #1's 0.150. Its lip ΔE (4.04 against 3.59), mouth area ratio (0.950 against 0.996) and seam are worse.
  The readings and what they mean are in EX-25 (2026-12-12).
- **The rule's pick is now Raised hole, EMA epoch 39.** Whether Raised hole replaces Union hole #1 as the
  default is EX-25's decision: its test-clip readings, then Oliver's judgement of the image cost and the visual
  check. Until then the reference model stays Union hole #1, EMA epoch 29.
- **The seeds are further apart than the recipes:** Union hole places 14th and 44th, Shape-judged 25% 18th and
  37th (EX-19, 2026-12-12).
- **The test clip reads the same.** Each new run's own pick and its best pooled checkpoint were scored there
  (Raised hole EMA epochs 39 and 24; Shape-judged 25% #2 EMA epochs 49 and 44). With them the test tab ranks 22
  checkpoints: Raised hole, EMA epoch 39 first (1.88), EMA epoch 24 second (2.53), Union hole #1, EMA epoch 29 third
  (3.80). Every competing reading puts a Raised hole checkpoint first (EX-25, "arm B on the test clip").

## Out of scope

- Another speaker or another setting. The editor is trained on one character, and the selection clip matches the reported one.
- Audio-driven selection, for Stage 2. The same clip serves once the audio path is measured.

## Done when

- [x] `obama_bench_select` is cut, prepared and validated. It is on both trainers and the laptop, with its times in the source recorded here.
- [x] Its checks are recorded against `obama_bench_test`.
- [x] The selection rule is set by Oliver (EX-23's, 2026-12-09).
- [x] EX-22's checkpoints are scored on it, and the pick is recorded in EX-22.
