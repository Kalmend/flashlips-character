# DA-04: Held-out addresses as test clips

| | |
|---|---|
| **Type** | Data |
| **Depends on** | The addresses, their 25 fps copies and the split ([DA-01](../DA-01-the-obama-addresses-on-the-trainers/README.md)), each video's audio-video offset ([DA-02](../DA-02-each-videos-audio-video-offset/README.md)), the selection clip, its checks and the pick rule ([DA-03](../DA-03-a-selection-clip-apart-from-the-reported-one/README.md)), the harness ([EX-01](../../../experiments/tickets/EX-01-an-evaluation-harness/README.md)) and its matrix of floors ([EX-23](../../../experiments/tickets/EX-23-the-mouth-against-the-drivers-by-more-than-its-opening/README.md)) |
| **Related** | Stage 1 on more footage, which reports on these clips ([EX-27](../../../experiments/tickets/EX-27-stage-1-on-more-footage-of-the-same-character/README.md)); the fixed mask, whose checkpoints are scored ([EX-22](../../../experiments/tickets/EX-22-the-mask-must-not-tell-the-mouth/README.md)); the metrics' criteria ([EX-21](../../../experiments/tickets/EX-21-do-the-metrics-measure-what-they-claim/README.md)); preprocessing on the trainers ([SU-02](../../../setup/tickets/SU-02-preprocessing-runs-on-the-trainers/README.md)); comparison videos ([EX-26](../../../experiments/tickets/EX-26-comparison-videos-that-show-where-models-differ/README.md)) |
| **Estimate** | A day of work. On the trainers: about 2 h of CPU for the screen, about 7 GPU-hours per clip for the matrix, and about half an hour per checkpoint per clip for the scores |
| **Status** | In progress (2026-12-13): the three clips are scored with eight checkpoints (Progress). They do not confirm the benchmark clips' top: Rectangle hole, first on the selection and test clips, is 5th of 8 on the 2010 clip and last on the 2016 clip, where its mouth follows the driver at r 0.50; Raised hole and Union hole #2, epoch 15 win there. On every clip the colour and sync fall (lip ΔE 4-24, cross Sync-C 48-77% of the clip's truth, against 73-84% on the selection clip). On the 2016 clip Rectangle hole repaints the lower face pale, with almost no mouth (comparison video); scoring with the clip's own references changes no reading by more than 0.03, so the look comes from the weights, not the references. Step 8 decided (Oliver, 2026-12-13): every model is reported on three views, the training session's clips, the other days' clips and both together; it lands with EX-29's rescoring. With cuDNN's benchmark mode held off, FAN's face boxes repeat exactly between processes and its landmarks flip a third as often, at no cost in speed; whether the harness turns it off is Oliver's (recommended with EX-29's rescoring) |

## Motivation

Every number so far is read on one speech, the Oval Office address of 2010-06-15. The training part, the test clip (`obama_bench_test`) and the selection clip (`obama_bench_select`) all come from it: the same room, light, suit and camera. So a score cannot tell a model that has learnt the mouth from one that has learnt that session. EX-27 shows the models memorise their 4.7 minutes from about epoch 33.

The split holds out 77 whole addresses (5.2 h, seed 0; DA-01). They are from other days, rooms and lights, and nothing trains on them. Two or three of them become extra test clips. They are scored cross-driven, the way `obama_bench_select` is, and reported beside `obama_bench_test`. Nothing is picked on them until Oliver decides how they enter the pick rule.

## What changes

1. **Screen the 77 held-out addresses** for one shot, one speaker, a frontal face and enough length. `obama_dataset screen` decodes each address's 25 fps copy once, on the CPU:
   - **Shots.** Every frame is shrunk to a 64×36 grey thumbnail, as DA-03 checked its minute. A hard cut is a change of more than 6 grey levels from the frame before. A fade or a dissolve is a change of more than 16 from the frame 10 before.
   - **Faces, once a second.** InsightFace's detector and its 68-point 3D landmarks read the whole frame. They give the number of faces, and the largest face's size (outer eye corners, px), detection score and head pose.
   - **A clean sample** is in a shot, has one large face (no other face half its height or more), eye corners at least 58 px apart (half the selection clip's 116), and yaw and pitch within ±25°.
   - **Per address:** a record (`<id>.json`), every frame's differences (`<id>.npz`), and a contact sheet of the samples (`<id>.jpg`). The sheet frames the longest clean stretch in green, other clean samples in yellow, and the rest in red with the reason.
   - **The table** (`screen.csv`), by date: shots, hard cuts, the share of clean samples, and the longest clean stretch. For the stretch it gives the frames, the seconds, the face's size, the range of pose, the light and the face's colour. It also counts the stretch's samples that score below 0.8: preprocessing drops such frames, which leaves gaps.
   - `Obama_select.mp4` and `Obama_test.mp4` are screened too, as known-good rows.

   The thresholds are first guesses from the two benchmark clips. They are checked against the contact sheets before an address is chosen.
2. **Choose two or three addresses.**
   - Each has a clean stretch of at least 2 minutes, twice the selection clip.
   - They are spread across years and settings: one 720p address from 2009-2011, one from 2012-2013, and one from 2014-2016. The archive serves 1080p from 2012-08 on. Other rooms and lights are the point: the current clips have only one.
   - Left out: addresses with a guest, montages, holiday specials and outdoor footage. The titles and the contact sheets show them.
   - Oliver approves the choice from the contact sheets.
3. **Cut the longest clean stretch, not the whole address.** Most addresses cut away to other shots. A clip of one shot needs no handling of cuts in preprocessing or in the cross-driven score.
   - **Up to 6,000 frames (4 minutes) per clip.** A longer clip reads less noise, but its matrix and every score take longer in proportion. Three clips give 10-12 minutes, against the test clip's 29 s and the selection clip's minute.
   - Whole seconds inside the stretch, from its first clean sample.
   - `obama_dataset cut` takes frames [start, end) of the address's 25 fps copy. It refuses an address the split does not hold out.
   - The video is lossless H.264 (qp 0), like the benchmark clip's parts. Its decoded frames are checked to be MD5-identical to the copy's.
   - The audio is cut with it. It is also written alone as `<name>.m4a`, its packets copied and checked to decode the same, for Trainer-2, which scores without the video.
   - The files are `{data}/obama/test_clips/<name>.mp4` and `<name>.m4a` on Trainer-1. The manifest records each under `test_clips`.
   - **Names: `obama_addr_YYYYMMDD`**, after the address's date (for example `obama_addr_20140104`).
   - The frames are one lossy step further from the archive than the selection clip's: the 25 fps copies are CRF 18. The sharpness check (step 5) shows whether that matters.
4. **Prepare each as its own character**, as DA-03 prepared `obama_bench_select` (its step 2): `prepare_character`, which measures the offset with SyncNet, then `extract_blendshapes`, then `prepare_character --validate-only`. No latents. This runs on Trainer-1 with a GPU. The evaluation copy goes to `{data}/evaluation/<name>` on Trainer-1, and on Trainer-2 with the `.m4a`.
5. **Check each** as DA-03 checked the selection clip (its step 3), and record the numbers beside `obama_bench_test`'s and `obama_bench_select`'s:
   - frames cut, with a face and with audio, and the gaps;
   - the offset measured by preprocessing;
   - `sync` on the cut file and on the prepared ground truth, which should read offset 0; also its first 250 frames;
   - the face's scale: FAN's outer-eye-corner distance in the crop. The harness's ground-truth report now holds it (`ground_truth.face_scale`). The screen's distance in the source frame, divided by it, gives frame px per crop px;
   - FAN's opening, mean and std, and the lips' sharpness (`ground_truth.blur_calibration.sharpness`).

   A clip whose ground truth does not read offset 0, or whose Sync-C is far below the benchmark clips' (7.9-8.4), is replaced by the next candidate.
6. **Floors and tie thresholds** come from EX-23's matrix (`evaluation validity`) on each clip. The other speech is `Obama_train.mp4` (290.9 s, from another day), so a clip of up to 4 minutes fits in it. A metric's tie threshold is the clip's floor plus the largest between-process difference in EX-23's table, as DA-03 computed them for the selection clip.
7. **Score** each clip with EX-01's `stage1`:
   - on all frames, cross-driven by the clip half its length later, one process per checkpoint;
   - with the references from `obama_bench_train`, as every other score;
   - **the checkpoints:** Union hole #1, EMA epoch 29 (the pick), with videos; Union hole #1, epoch 33 (`best`, EX-22's headline) and epoch 99 (`final`, the most memorised); Union hole #2, epoch 33 (`best`), epoch 15 (`best_sync`, which the pairwise reading prefers) and EMA epoch 34 (seed 43's own pick). The Landmark-mask baselines' checkpoints are deleted.

   Each is reported beside its numbers on `obama_bench_test` and `obama_bench_select`. Sync-C is read against each clip's own ground truth.
8. **How the clips enter the pick: decided (Oliver, 2026-12-13).** Every model is reported on three views: the training session's clips (the selection and test clips), the other days' clips, and both together. Which one matters depends on the use: "depending on the user, they may only have a preset amount of clips that are known at train time and used in training. In that case the first score is more relevant. However, if they intend to use the model on clips that the model hasnt seen before, relying on generalization abilities, they will care more about the new score from totally different addresses." The timing is Claude's: with EX-29's rescoring, when the leaderboard restarts anyway and these clips are prepared on the new framing. Until then checkpoints are picked on the selection clip by DA-03's rule, as before, and the other days' clips are reported beside it.

## How to run it

Every job runs from a committed revision, which is recorded here. In the commands, `<A> <B> <C>` stand for the chosen clips' names, and `E="python -m scripts.deployment.ec2"`.

| Step | Host | Job | Rough time |
|---|---|---|---|
| 1. Screen | Trainer-1, CPU | `da04-screen` | 1.5-2.5 h for 5.2 h of video; not yet measured on the host |
| 2. Choose | laptop | | Oliver's viewing of the contact sheets |
| 3. Cut | Trainer-1, CPU | `da04-cut` | 5-10 min per clip |
| 4. Prepare | Trainer-1, GPU | `da04-prepare` | about 10 min per clip |
| Copy to Trainer-2 | laptop | | about 5 min per clip: 0.7 GB of crops per 6,000 frames, uploaded at about 2.5 MB/s |
| 5. Check | Trainer-1, GPU | `da04-check` | about 15 min per clip |
| 6. Matrix | Trainer-1, or Trainer-3 with the clips copied there | `da04-matrix-<name>` | about 6-8 h per clip on one GPU; not yet measured on a host |
| 7. Score | Trainer-2 and Trainer-1 | `da04-score-t2`, `da04-score-t1` | about 34 min per checkpoint per 6,000-frame clip: about 5 h per host for three clips |

Steps 6 and 7 can run at the same time; the tie thresholds are applied to the scores afterwards.

**1. Screen.** A job without `--gpu` hides the GPU, so InsightFace runs on the CPU. A stopped job restarted with `--resume` skips the addresses that have a record.

```bash
$E job trainer-1 --name da04-screen -- bash -c 'set -euo pipefail
B={data}/obama/benchmark/25fps
nice -n 10 {python} -m flash_lips.scripts.tools.obama_dataset screen --root {data}/obama --out-dir {out}/screen --videos $B/Obama_select.mp4 $B/Obama_test.mp4'
$E fetch trainer-1 da04-screen --checkpoints none
```

The table is `output/ec2/trainer-1/da04-screen/output/screen/screen.csv`, with a `.jpg` per address beside it.

**3. Cut**, with each chosen address's id and frame range [start, end) from the table:

```bash
$E job trainer-1 --name da04-cut -- bash -c 'set -euo pipefail
F={root}/tools/ffmpeg/bin
clip() { nice -n 10 {python} -m flash_lips.scripts.tools.obama_dataset cut --root {data}/obama --ffmpeg $F/ffmpeg --ffprobe $F/ffprobe --id "$1" --start-frame "$2" --end-frame "$3"; }
clip <id> <start> <end>
clip <id> <start> <end>
clip <id> <start> <end>
cp {data}/obama/test_clips/*.m4a {out}/'
$E fetch trainer-1 da04-cut --checkpoints none
```

**4. Prepare**, then copy to Trainer-2:

```bash
$E job trainer-1 --name da04-prepare --gpu auto -- bash -c 'set -euo pipefail
export PYTHONUTF8=1
for N in <A> <B> <C>; do
  {python} -m flash_lips.scripts.preprocessing.prepare_character --video {data}/obama/test_clips/$N.mp4 --name $N --output-dir {out}
  {python} -m flash_lips.scripts.preprocessing.extract_blendshapes --name $N --data-root {out}
  {python} -m flash_lips.scripts.preprocessing.prepare_character --name $N --output-dir {out} --validate-only
  test ! -e {data}/evaluation/$N
  cp -r {out}/$N {data}/evaluation/$N
done'
$E fetch trainer-1 da04-prepare --checkpoints none
# For each clip N:
$E push-data trainer-2 output/ec2/trainer-1/da04-prepare/output/N --name evaluation/N
$E push-data trainer-2 output/ec2/trainer-1/da04-cut/output/N.m4a --name obama/test_clips/N.m4a
```

**5. Check.** `sync` on the cut file reads its first 1,500 frames only: it holds whole frames in memory, 6 MB each at 1080p. `video --mode self` on the exported ground truth writes the harness's ground-truth report (Sync-C, face scale, opening, sharpness) with no model.

```bash
$E job trainer-1 --name da04-check --gpu auto -- bash -c 'set -euo pipefail
EV="{python} -m flash_lips.scripts.evaluation"
for N in <A> <B> <C>; do
  C={data}/evaluation/$N; V={data}/obama/test_clips/$N.mp4
  $EV sync --video $V --max-frames 1500 --out {out}/$N.sync_cut.json
  $EV export --clip $C --audio $V --out {out}/$N.truth.mkv
  $EV sync --video {out}/$N.truth.mkv --max-frames 250 --out {out}/$N.sync_truth250.json
  $EV video --clip $C --audio $V --video {out}/$N.truth.mkv --mode self --face-landmarker {data}/models/face_landmarker.task --out {out}/$N.truth.json
  rm {out}/$N.truth.mkv
done'
$E fetch trainer-1 da04-check --checkpoints none
```

**6. Matrix**, one job per clip, each on a free GPU. A stopped job restarted with `--resume` reuses its cached readings.

```bash
for N in <A> <B> <C>; do
$E job trainer-1 --name da04-matrix-$N --gpu auto -- bash -c "set -euo pipefail
{python} -m flash_lips.scripts.evaluation validity --clip {data}/evaluation/$N --audio {data}/obama/test_clips/$N.mp4 --other-speech {data}/obama/benchmark/25fps/Obama_train.mp4 --face-landmarker {data}/models/face_landmarker.task --out-dir {out}/matrix"
done
```

The tie thresholds are then computed on the laptop from each `matrix.json` and EX-23's between-process table, with DA-03's rule (`scripts/evaluation/pick.py`).

**7. Score.** Union hole #1 is on Trainer-2, Union hole #2 on Trainer-1.

```bash
$E job trainer-2 --name da04-score-t2 --gpu auto -- bash -c 'set -euo pipefail
R={root}/runs/ex22-stage1-fixed/output/obama_bench_train
for N in <A> <B> <C>; do
  mkdir -p {out}/$N; cd {out}/$N
  for tag in ema_epoch029 best final; do
    case $tag in ema_epoch029) save=(--save-dir $tag) ;; *) save=() ;; esac
    {python} -m flash_lips.scripts.evaluation stage1 --clip {data}/evaluation/$N --audio {data}/obama/test_clips/$N.m4a --editor $R/visual_editor_$tag.pt --encoder $R/lips_encoder_$tag.pt --references {data}/characters/obama_bench_train --face-landmarker {data}/models/face_landmarker.task --amp --batch-size 4 --no-speed --out $tag.json "${save[@]}" > $tag.log 2>&1
    tail -2 $tag.log
  done
done'
```

`da04-score-t1` is the same on Trainer-1, with `R={root}/runs/ex22-stage1-fixed-seed43/output/obama_bench_train`, the tags `best best_sync ema_epoch034`, and `--audio {data}/obama/test_clips/$N.mp4`. It also scores `ema_epoch034` on `obama_bench_test` (`--clip {data}/evaluation/obama_bench_test --audio {data}/obama/benchmark/25fps/Obama_test.mp4`): EX-22 scored only each run's six kept checkpoints there. Then `$E fetch` both jobs with `--checkpoints none`.

## Open questions for Oliver

1. **How the clips enter the pick rule.** Proposal: reported beside the test clip; the pick stays on `obama_bench_select` alone. Other choices: rank on the selection clip and the new clips together, or use the new clips as a second gate.
2. **Which references.** Every score so far takes its references from the trained character, `obama_bench_train`. On another day that pool shows another light and suit than the frame being edited. That is the deployed case, and the proposal. Each clip's own reference pool is the other choice, as a probe of how much the mismatch costs. Measured on the 2016 clip (2026-12-13): it changes no reading by more than 0.03 (Progress), so the proposal stands.
3. **The matrix's cost**, about 6-8 GPU-hours per clip. The proposal is the full matrix on each clip. Running it on each clip's first frames (`--max-frames`) is cheaper; its floors are larger, so it calls more ties. Borrowing the selection clip's floors is cheaper still, but they belong to another length, light and compression.
4. **The clip length.** The proposal is up to 4 minutes. That fits `Obama_train.mp4` as the matrix's other speech, and keeps a score under 35 minutes.
5. **The checkpoints scored.** Six are proposed (step 7). Others can be added for about 34 minutes per clip each.
6. **The screen's thresholds** are first guesses from the two benchmark clips. A run with other thresholds takes `--fresh` and the same time again.
7. **The pick script** that computes the tie thresholds and ranks: answered (2026-12-11). DA-03's scratch script is committed as `scripts/evaluation/pick.py`.

## Out of scope

- Training on any held-out address. EX-27 trains on the other 310.
- Another speaker.
- Audio-driven scoring (Stage 2) on these clips. The same clips serve once the audio path is measured.

## Done when

- [x] The 77 held-out addresses are screened, and the table and the contact sheets are on the laptop.
- [x] Two or three are chosen and approved by Oliver, with their frame ranges recorded here.
- [x] Each is cut, prepared, validated, and checked against the benchmark clips, with the numbers recorded here.
- [x] Each has its floors and tie thresholds from EX-23's matrix.
- [x] The pick and the reference checkpoints are scored on each, and reported beside `obama_bench_test`.
- [ ] Oliver has decided how the clips enter the pick rule.

## Progress

**The code (2026-12-11, `dev`):**
- `scripts/tools/video_screen.py`, run by `obama_dataset screen`: the screen.
- `obama_dataset cut`: the cut and its checks.
- `FaceExtractor(allowed_modules=...)`: the screen loads only InsightFace's detector and 3D landmarks.
- The harness's ground-truth report holds the face's scale (`face_scale`), which DA-03 measured with a scratch script.
- Tests: `test_video_screen.py`, and new cases in `test_obama_dataset.py`, `test_evaluation.py` and `test_preprocessing_failures.py`.

**A check of the screen on the laptop's CPU.** `Obama_test.mp4` (728 frames, 450×450) screens in 5 s:
- One shot, no cut, and all 30 samples clean.
- The eye corners are 118 px apart (median), against 116 px by DA-03's FAN reading.
- Yaw 0° to 16°, pitch −11° to 6°.
- Two of the 30 samples score 0.79, just under preprocessing's 0.8. The prepared clip has 8 gaps where no face was kept.
- Within the shot, the frame changes by up to 3.5 grey levels from one frame to the next, and by up to 10.1 over 10 frames. The thresholds are 6 and 16.

### 2026-12-11: the screen

**The job.** `da04-screen` on Trainer-1's CPU, from `cfe4c10`: 79 videos (the 77 held-out addresses and the two benchmark clips) in 3,373 s (56 min), against the 1.5-2.5 h estimated. The table and the contact sheets are in `output/ec2/trainer-1/da04-screen/output/screen/` (gitignored): `screen.csv`, and per address `<id>.jpg`, `<id>.json` and `<id>.npz`.

- **The known-good rows pass.** `Obama_select` is one shot, 60 s, all clean. `Obama_test` is one shot, 29 s. Both faces have eye corners 118 px apart.
- **Every address opens and closes on title cards** (13-18 samples with no face), and most cut between several shots: 3-13 per address.
- **Only 9 of the 77 have a clean stretch of 2 minutes or more, and all of them are from 2013-2016.** The best address from 2009-2011 falls one frame short (2,999 frames, 119.96 s); the next ones reach 114 s.

**Candidates**, by the era step 2 asks for. "Stretch" is the longest clean one, as frames [start, end) of the 25 fps copy. "Eye" is the median distance between the outer eye corners in the source frame (the benchmark clips: 118 px). "Weak" is the number of samples in the stretch that score below 0.8.

| Era | Address | Title | Stretch | Seconds | Eye | Weak | Yaw | Brightness |
|---|---|---|---|---|---|---|---|---|
| 2009-2011, 720p | `041010_WeeklyAddress` (2010-04-10) | Recovery Act Benefiting American Families | 4,775-7,774 | 119.96 | 196 | 2 | −16° to 15° | 80 |
| | `050909_WeeklyAddress` (2009-09-05) | President Obama Announces New Initiatives | 1,750-4,591 | 113.6 | 209 | 0 | −15° to 5° | 68 |
| | `031310_WeeklyAddress` (2010-03-13) | Updated Elementary and Secondary Education Act | 3,950-6,797 | 113.9 | 123 | 0 | −16° to 7° | 66 |
| 2012-2013, 1080p | `072713_WeeklyAddress` (2013-07-27) | A Better Bargain for the Middle Class | 3,725-6,817 | 123.7 | 271 | 23 | −11° to 20° | 112 |
| | `030213_WeeklyAddress` (2013-03-02) | Congress Must Compromise | 2,775-5,742 | 118.7 | 250 | 21 | −18° to 24° | 56 |
| 2014-2016, 1080p | `20161124_Weekly_Address_HD` (2016-11-24) | Coming Together On Thanksgiving | 275-5,216 | 197.6 | 214 | 11 | −23° to 20° | 71 |
| | `031216_WeeklyAddress` (2016-03-12) | The Legacy of Nancy Reagan | 275-4,350 | 163.0 | 290 | 15 | −24° to 23° | 82 |
| | `120614_WeeklyAddress` (2014-12-06) | Ensuring Americans Feel the Gains | 275-4,172 | 155.9 | 219 | 6 | −22° to 19° | 87 |
| | `20161015_Weekly_Address_HD` (2016-10-15) | Ensuring America Leads the World | 1,775-5,257 | 139.3 | 307 | 0 | −19° to 20° | 71 |

- **Two contact sheets were looked at** (2026-12-11):
  - `041010_WeeklyAddress`'s stretch is a medium close-up in front of a red curtain. The rest of that address is other shots of the same session, at a wider framing.
  - `20161124_Weekly_Address_HD` is one shot at a desk, in a darker room lit by lamps. It is a regular address given on Thanksgiving, not a holiday special.
- **The 2012-2013 candidates have more weak samples** (21-23 of about 120). Preprocessing drops those frames, which leaves gaps in the clip.

**For Oliver: the choice of addresses** (step 2), from the contact sheets. A proposal, as close to step 2's rules as the screen allows:
- `041010_WeeklyAddress` (2010, 720p), one frame under the 2-minute floor: no 2009-2011 address meets it;
- `072713_WeeklyAddress` (2013), the only 2012-2013 address over 2 minutes;
- `20161124_Weekly_Address_HD` (2016), the longest stretch (3.3 min).

Step 2 also asks for other rooms and lights. If the 2-minute floor is relaxed for 2009-2011, `031310_WeeklyAddress` frames the face at the benchmark clips' size (123 px against 118 px).

### 2026-12-11: the choice and the cut

**Oliver approved the proposal** (2026-12-11): `041010_WeeklyAddress`, `072713_WeeklyAddress` and
`20161124_Weekly_Address_HD`. The ticket's other proposals stand until he says otherwise: the clips are reported
beside `obama_bench_test` and the pick stays on `obama_bench_select` (open question 1); the references come from
`obama_bench_train` (2); the full matrix on each clip (3).

**The cut.** Job `da04-cut` on Trainer-1's CPU, from `3b66045`, 11:58-12:06 UTC (8 min). Whole seconds from each
stretch's first clean sample:

| Clip | Address | Frames [start, end) of the 25 fps copy | Seconds in the address | Length | Video |
|---|---|---|---|---|---|
| `obama_addr_20100410` | `041010_WeeklyAddress` | 4,775-7,750 | 191-310 | 2,975 frames, 119 s | 337 MB |
| `obama_addr_20130727` | `072713_WeeklyAddress` | 3,725-6,800 | 149-272 | 3,075 frames, 123 s | 711 MB |
| `obama_addr_20161124` | `20161124_Weekly_Address_HD` | 275-5,200 | 11-208 | 4,925 frames, 197 s | 1,377 MB |

- 10,975 frames in all, 7.3 minutes, against the selection clip's minute and the test clip's 29 s.
- The files are in `{data}/obama/test_clips/` on Trainer-1, each with its `.m4a`; the `.m4a` files are also in
  `output/ec2/trainer-1/da04-cut/output/` on the laptop, for Trainer-2.
- `obama_dataset cut` checks each clip's decoded frames against the 25 fps copy's and its audio against the
  cut's; it ended without an error on all three.

**Next:** step 4 (prepare) on Trainer-1's GPU, after EX-02's offsets pass (`addr-offsets-3`, about 13:00 UTC).

### 2026-12-11: prepared and checked

**Prepared** (step 4). Job `da04-prepare` on Trainer-1, from `02b7061`, 12:17-12:31 UTC (14 min). The clips are in
`{data}/evaluation/` on Trainer-1; they are not yet on Trainer-2 (step 7 needs them there).
- `prepare_character` measured each clip's audio-video offset with SyncNet and shifted the audio by it: -1 frame
  (`obama_addr_20100410`), -2 (`obama_addr_20130727`) and -2 (`obama_addr_20161124`). The offsets pass of EX-02
  covered only the 310 training addresses, so these are the clips' only readings.
- Face extraction failed on some frames of each clip, which the prepared clip leaves out:

| Clip | Cut | Failed | Kept | Gaps in the kept frames |
|---|---|---|---|---|
| `obama_addr_20100410` | 2,975 | 122 (4.1%) | 2,852 (114 s) | 32 |
| `obama_addr_20130727` | 3,075 | 623 (20.3%) | 2,450 (98 s) | 178 |
| `obama_addr_20161124` | 4,925 | 351 (7.1%) | 4,574 (183 s) | 104 |

- Validation passed on all three.
- **Not explained:** a fifth of the 2013 clip failed extraction, though the screen found its stretch clean once a
  second. The log names the count, not the cause. The clip still holds 98 s, more than the selection clip's 59 s.

**Checked** (step 5). Job `da04-check` on Trainer-1, from `02b7061`, 12:33-13:02 UTC (29 min). Outputs:
`output/ec2/trainer-1/da04-check/output/` (gitignored). The benchmark clips' values come from their ground-truth
reports in the scoring runs (the selection clip's report predates the face scale).

| | Cut file, first 1,500 frames | Ground truth: offset | Sync-C | Sync-C, first 250 frames | Eye corners in the crop (px, median, p5-p95) | Lips' sharpness | Opening, mean (std) | Teeth |
|---|---|---|---|---|---|---|---|---|
| `obama_addr_20100410` | offset -1, Sync-C 9.18 | 0 | 8.75 | 9.15 | 125 (121-130) | 3,639 | 0.112 (0.044) | 0.138 |
| `obama_addr_20130727` | -2, 8.61 | 0 | 7.89 | 7.91 | 123 (118-128) | 4,155 | 0.100 (0.048) | 0.169 |
| `obama_addr_20161124` | -2, 7.97 | 0 | 7.78 | 7.23 | 121 (116-125) | 1,430 | 0.089 (0.044) | 0.053 |
| `obama_bench_select` | | 0 | 7.95 | | | 2,287 | 0.100 (0.053) | 0.130 |
| `obama_bench_test` | | 0 | 8.38 | | 126 (121-128) | 1,156 | 0.103 (0.053) | 0.088 |

- **All three pass step 5's test.** The ground truth reads offset 0 on each, so the prepare step's shift is right.
  Sync-C is 7.78-8.75 against the benchmark clips' 7.95-8.38: the 2016 clip is 0.17 below the lower one, not far below.
- **The face's scale** in the crop is 121-125 px between the outer eye corners, against the test clip's 126. The
  crop normalises the face, so the scales agree within 4%.
- **Sharpness** spans 1,430-4,155, and the benchmark clips' 1,156-2,287 lie inside that span. The 2016 clip is the
  softest of the three, still sharper than the test clip. Its teeth score (0.053) is the lowest of all five clips.
- **The mouth moves less** on the new clips: the opening's std is 0.044-0.048 against the benchmark clips' 0.053.

**Next:** step 6, the matrices, about 7 GPU-hours per clip. Trainer-1's one GPU goes first to the training runs that
wait for Trainer-3 (no capacity since 12:34 UTC); the matrices follow on the first free GPU. Step 7 needs the
prepared clips pushed to Trainer-2.

### 2026-12-12: the matrices started on Trainer-3

Trainer-3 started at 04:42 UTC with two GPUs free beside the training runs, so step 6 runs there.

**The copy.** Job `da04-to-t3` on Trainer-1 copied the three prepared clips and `Obama_train.mp4` (the other speech) into one folder. The clips went as a single tar (1.05 GiB, MD5 `653d873d…`) through the laptop: thousands of small crop files transfer at about 0.5 MB/s, the tar at 11 MB/s down and in 2 min up. On Trainer-3 the tar's MD5, the file count (10,535) and the MD5s of `Obama_train.mp4` and the `.m4a` files match.

**The audio comes from each clip's `.m4a`,** not the cut `.mp4`: step 3 copied its packets and checked that it decodes the same, and the clip loader reads the audio from either (`read_audio`). This leaves the 2.3 GB of cut video on Trainer-1.

**The jobs,** from `598f133`, the command of step 6 with `--audio {data}/obama/test_clips/$N.m4a`:

| Job | Clip frames | GPU | Started (UTC) |
|---|---|---|---|
| `da04-matrix-obama_addr_20161124` | 4,574 | 2 | 05:04; failed at 05:49 (below) |
| `da04-matrix-obama_addr_20100410` | 2,852 | 3 | 05:04 |
| `da04-matrix-obama_addr_20130727` | 2,450 | 2 | 05:53 |
| `da04-matrix-obama_addr_20100410`, from cache (`1efce02`) | 2,852 | 3 | 09:50; failed at 09:54 (below) |
| `da04-matrix-obama_addr_20130727`, from cache (`1efce02`) | 2,450 | 2 | 09:53; failed at 09:56 (below) |
| `da04-matrix-obama_addr_20161124`, again (`1efce02`) | 4,571 | 2 | 09:57 |
| `da04-matrix-obama_addr_20100410`, scored again (`1efce02`) | 2,852 | 3 | 09:57 |
| `da04-matrix-obama_addr_20130727`, scored again (`1efce02`) | 2,450 | the first free, after the 2010 clip's | |

The 2010 clip's clean reference took 195 s; the log reads all 2,852 frames. A reading takes about 410 s on the 2010 clip and 650 s on the 2016 clip; a matrix is 36 readings.

**The 2016 clip's matrix failed** at its first change, the lip warp by 0.5: `ValueError: A warp by 0.5 folds the image (smallest row step -0.038): the mouth mask leaves too little room around the lips for the falloff` (`perturbations._warp_source_rows`). Its log: `output/ec2/trainer-3/da04-matrix-obama_addr_20161124/train.log` (gitignored).

- **A dry run of the warp on the laptop** (every frame, every factor, the clips' landmarks and EX-23's code; `output/evaluation/da04/warp_dry/warp_dry.json`, gitignored): two frames of 4,576 fold, 1633 and 1634 of the 2016 clip, at factor 0.5 only. Every frame of the 2010 and 2013 clips passes at every factor. So the 2013 matrix took the free GPU at once, not after the 2010 one.
- **What those frames are** (`output/evaluation/da04/warp_dry/obama_addr_20161124_frames_1630-1636.png`): the source frames are continuous (1742-1744), with no cut. For three frames, 1632-1634, the crop zooms in: the eye-corner distance is 129.5-133 px against the clip's median of 122.8 (99th percentile 127.5), and the mouth's centre is 16 px lower (211 against 195; 99th percentile 199). The lips are open in an "oh", 56 px tall, the clip's tallest. The mouth mask's top edge is at row 165, against 150-160 around them, so little room is left above the lips. This is the crop moving with the mouth ([EX-24](../../../experiments/tickets/EX-24-an-alignment-that-ignores-the-mouth/README.md)) at its largest in this clip.
- **Decision (Claude, 2026-12-12):** the three frames of the jump, 1632-1634, are left out of the 2016 clip for all of DA-04, the matrix and the scores alike. They were moved, not deleted, from `{data}/evaluation/obama_addr_20161124/frames/` to `{data}/excluded_frames/obama_addr_20161124/frames/` on Trainer-3 and Trainer-1 (MD5s `8c2331e4…`, `d7268ace…`, `86cfb82b…`). The clip loader takes the frames it finds, so they become a gap like the frames that face extraction dropped; 4,571 frames remain. The copy pushed to Trainer-2 for step 7 must leave them out too.
  - **Considered:** leaving the frames the warp cannot change unchanged, or the 2016 clip without the 0.5 level. Either changes EX-23's measurement, as validated on the other clips; leaving the frames out changes only which frames the clip holds, as the preparation already does.

**The 2010 clip's matrix scored all 36 readings (05:04-09:43 UTC), then failed writing its report**: `validity._revision` ran `git rev-parse HEAD`, and a trainer job's code is a snapshot without `.git` (exit 128). The 2013 clip's matrix, from the same commit, fails the same way at its end. No reading was lost: each is cached in the job's `output/matrix/readings/` as it is made, and a run with the same output directory reuses it.

- **Fix (`1efce02`):** the host's launcher exports `FLASH_LIPS_RUN_DIR`, and in a job `_revision` takes the commit from the job's `run.json` (`base_commit`, and whether the snapshot held uncommitted changes). It is read before the scoring starts, so a run that cannot record it fails at once.
- **Reusing the cached readings failed.** Both jobs resumed from `1efce02` with the same command, scored the clip's reference again and stopped at the first cached reading: `Reader.check` found that its per-frame values no longer give its own report. Only the values read from FAN's landmarks differ (opening, width, aspect, area, velocity, lag and peak, by 1e-4 to 2e-3 relative: the clean reading's opening ratio is 0.99995 against the reference, not 1); Sync, MediaPipe's and the image metrics reproduce. The cause: `face_alignment` sets `torch.backends.cudnn.benchmark = True` (its `api.py`, line 74), so cuDNN times its convolution algorithms in each process and may pick different ones, which round differently. Within one process FAN repeats itself exactly (the clean reading's opening ratio is exactly 1). A reading is consistent only with the reference of the process that made it, and the cache stores the readings but not the reference, so a cached reading is reusable only in the process that made it.
- **So the two matrices are scored again, each in one process,** from `1efce02` (the table above). `1efce02` changes no code that makes a reading (between `598f133` and it: the revision record, the launcher, and in `metrics.py` a new `ssim_maps` and LPIPS's batching moved into a helper with the same operations). The first readings are kept in each job's `output/matrix/readings_first_process/` (39 each): read against the new ones, the same cells scored in two processes, they measure how much the GPU's choice of algorithms moves each metric. That is one part of DA-03's between-process difference.
- **Not changed (a proposal):** turning cuDNN's benchmark mode off after FAN loads would make the harness repeat itself between processes and make the cache usable. It would also move every score by about the amounts above, against the runs already scored, and it may shrink DA-03's between-process term. The two sets of readings measure how much first.

### 2026-12-12: the 2010 clip's matrix, and how much the process moves FAN

**The 2010 clip's matrix is done:** `da04-matrix-obama_addr_20100410` from `1efce02`, 09:57 to 14:34 UTC (277 min), every reading made in one process. Fetched to `output/ec2/trainer-3/da04-matrix-obama_addr_20100410/output/matrix/` (gitignored). The 2016 and 2013 clips' run on (OVERVIEW). Step 6's thresholds are computed once all three are in.

**The same 39 cells, scored in two processes** (`readings_first_process/` from `598f133` against `readings/` from `1efce02`; no reading code changed between them). A scratch script compares each counted metric of DA-03's rule cell by cell. The largest difference over the cells, against the parts of DA-03's tie threshold:

| Metric (FAN) | Largest difference | EX-23's between-process term | Tie threshold | Difference / term | Difference / threshold |
|---|---|---|---|---|---|
| Spread ratio (`opening_std_ratio`) | 0.0033 | 0.0016 | 0.0090 | 2.0 | 0.36 |
| Opening r | 0.0026 | 0.0016 | 0.0088 | 1.6 | 0.29 |
| Width spread ratio | 0.0068 | 0.0032 | 0.0227 | 2.1 | 0.30 |
| Area ratio | 0.0014 | 0.0009 | 0.0057 | 1.5 | 0.24 |
| Area spread ratio | 0.0040 | 0.0027 | 0.0097 | 1.5 | 0.41 |
| Area r | 0.0019 | 0.0014 | 0.0090 | 1.4 | 0.21 |
| Velocity spread ratio | 0.0061 | 0.0026 | 0.0148 | 2.3 | 0.41 |
| Velocity r | 0.0035 | 0.0031 | 0.0350 | 1.1 | 0.10 |
| Peak ratio | 0.0060 | 0.0016 | 0.0240 | 3.7 | 0.25 |
| LMD / contour | 0.0058 / 0.0119 | 0.0046 / 0.0102 | 0.65 / 1.04 | 1.3 / 1.2 | 0.01 |

- **Every MediaPipe, blendshape, teeth, cavity and lip-colour metric is identical** in the two processes, and so are Sync, PSNR, SSIM and the seam. Besides FAN's, only LPIPS (self-driven, not ranked) and SyncNet's visual distance (0.19 of its threshold) differ.
- **On this clip the process moves FAN's metrics by up to 3.7 times EX-23's between-process term,** which DA-03's thresholds use and which was measured on `obama_bench_test`. The largest differences are in `head_second_capture`, `warp_0.5` and `jpeg_50`, the cells that change the face most.
- **They stay under half a tie threshold** (at most 0.41). The floor carries the rest. So they cannot make a clear win a tie. They can move a pair that differs by about the threshold across it.

**The proposal stands, now with numbers:** turn cuDNN's benchmark mode off after FAN loads. Scoring would then repeat itself between processes, the cache would work, and the term above would fall to what is left. What it costs in speed is not measured yet: a short job times FAN with the mode on and off on one GPU, and checks that two processes then agree. Turning it off also moves every FAN reading slightly against the runs already scored, so it would come with a rescoring or at the crop rework (EX-29), when the leaderboard resets anyway. It is Oliver's decision.

### 2026-12-12: step 6, the floors and tie thresholds of the three clips

**All three matrices are done,** from `1efce02` on Trainer-3, and fetched to `output/ec2/trainer-3/da04-matrix-<clip>/output/matrix/` (gitignored):

| Clip | Frames | Job (UTC) | Minutes |
|---|---|---|---|
| `obama_addr_20100410` | 2,852 | 09:57-14:34 | 277 |
| `obama_addr_20130727` | 2,450 | 14:35-18:36 | 240 |
| `obama_addr_20161124` | 4,571 (frames 1632-1634 left out) | 09:57-17:07 | 430 |

**The verdicts** (51 metrics judged by EX-23's matrix on each clip; fails / passes with a stated bias / passes):
- `obama_bench_select` 2 / 37 / 12 and `obama_bench_test` 4 / 36 / 11, from EX-23.
- 2010: 4 / 36 / 11. 2013: 4 / 36 / 11. 2016: 3 / 37 / 11.
- **Every clip fails `opening_ratio` and `bs_std_ratio`,** which DA-03's rule already leaves out.
- **Of the 51 metrics the rule counts, four fail on a new clip:**
  - the spread ratio (`opening_std_ratio`) on the 2013 and 2016 clips, as on the test clip;
  - the flicker ratio on the 2010 and 2013 clips;
  - MediaPipe's velocity r (and its leak reading) on the 2010 clip.
  
  How a clip's own failures enter a reading on it is part of step 8's decision. Until then they are reported, not ranked.

**The tie thresholds** (step 6): each clip's floor (its matrix's half-width, at least one frame for the readings in frames) plus EX-23's between-process difference. They are computed with DA-03's code (`pick.with_floors`), as for the test tab. All 51 counted metrics for all five clips: `output/evaluation/da04/tie_thresholds.json` (gitignored). Some of them:

| Metric | Selection | Test | 2010 | 2013 | 2016 |
|---|---|---|---|---|---|
| Spread ratio | 0.0090 | 0.0092 | 0.0064 | 0.0076 | 0.0086 |
| Opening r (and the leak's) | 0.0088 | 0.0114 | 0.0106 | 0.0084 | 0.0114 |
| Area ratio | 0.0057 | 0.0045 | 0.0045 | 0.0035 | 0.0033 |
| Width r | 0.043 | 0.045 | 0.045 | 0.029 | 0.052 |
| Velocity r | 0.035 | 0.043 | 0.034 | 0.028 | 0.043 |
| Peak ratio | 0.024 | 0.032 | 0.013 | 0.012 | 0.010 |
| MediaPipe closure recall | 0.067 | 0.056 | 0.095 | 0.054 | 0.068 |
| Blendshape r | 0.0063 | 0.0056 | 0.0067 | 0.0044 | 0.0054 |
| Lip ΔE | 0.125 | 0.118 | 0.146 | 0.175 | 0.138 |
| Contour distance | 1.04 | 1.21 | 0.98 | 0.84 | 0.99 |

- **The new clips' thresholds are at or below the selection clip's:** the median ratio over the 51 metrics is 0.94 (2010), 0.77 (2013) and 0.91 (2016). They are 1.6 to 3 times as long, so their floors are tighter.
- **Shape and motion tighten most** (2013's median 0.69 and 0.79). Appearance stays about the same: lip ΔE's threshold is higher on every new clip, up to 1.4 times on the 2013 clip, whose light differs most.
- The between-process term is EX-23's, measured on `obama_bench_test`. On the 2010 clip the process moved FAN's metrics by up to 3.7 times that term (above), so for FAN's metrics these thresholds may call too few ties until the term is measured again or the benchmark mode is turned off.

### 2026-12-12: step 7, the scoring jobs

**Trainer-2 has the clips now.** Trainer-1's tar (`da04_clips.tar`, MD5 `653d873d…`) and the three `.m4a` went through the laptop by job `da04-to-t2` (Trainer-1, `598f133`). Job `da04-clips-t2` (Trainer-2) unpacked them into `{data}/evaluation/`:
- 10,535 files, as on Trainer-3;
- frames 1632-1634 of the 2016 clip moved to `{data}/excluded_frames/`, their MD5s matching those on the other hosts;
- the tar deleted after.

**The checkpoints,** each on all three clips, one process each, cross-driven by the clip half its length later, references from `obama_bench_train`. The script is the step's command, looped over named checkpoints (scratch `da04_score.sh`).
- **Step 7's six:** Union hole #1, EMA epoch 29 (with videos), epoch 33 (`best`) and `final`; Union hole #2, epoch 33 (`best`), epoch 15 (`best_sync`) and EMA epoch 34.
- **Two more,** the leaders since step 7 was written: Rectangle hole, EMA epoch 39, first by DA-03's rule, and Raised hole, EMA epoch 39 ([EX-25](../../../experiments/tickets/EX-25-a-larger-hole/README.md)). Aligned on stable points cannot be scored here: these clips are cut on the five points.

**The jobs,** all from `598f133`:
- `da04-score-t3`, Trainer-3, GPU 3, since 18:47 UTC: Union hole #1, EMA 29 (from the copy in `{data}/checkpoints/ex22-stage1-fixed/`) and Rectangle hole, EMA 39.
- `da04-score-t2`, Trainer-2: Union hole #1, `best` and `final`. It starts once Shape-judged 15%'s scoring and follow-ups free the GPU.
- `da04-score-t1`, Trainer-1: Union hole #2's three and Raised hole, EMA 39. It is chained after Aligned on stable points #2 trains and is scored, so it starts at about 05:30 UTC.

### 2026-12-13: step 7, the scores on the three clips

**The jobs:** step 7's command, looped over named checkpoints, one process per checkpoint per clip. Each report is `output/ec2/<host>/<job>/output/<clip>/<label>.json` (gitignored).

| Job | Host | Commit | UTC | Checkpoints (label) |
|---|---|---|---|---|
| `da04-score-t3` | Trainer-3 | `598f133` | 2026-12-12, 18:47-20:33 | Union hole #1, EMA epoch 29 (`fixed1-ema29`, with renders); Rectangle hole, EMA epoch 39 (`rect-ema39`) |
| `da04-score-t2` | Trainer-2 | `805f564` | 2026-12-12, 19:44-21:30 | Union hole #1, epoch 33 (lowest validation loss; `fixed1-best`) and final, epoch 99 (`fixed1-final`) |
| `da04-score-t1` | Trainer-1 | `805f564` | 2026-12-13, 05:15-08:45 | Union hole #2, epoch 15 (best sync; `fixed2-best-sync`), epoch 33 (lowest validation loss; `fixed2-best`) and EMA epoch 34 (`fixed2-ema34`); Raised hole, EMA epoch 39 (`raised-ema39`) |

- **Two of the jobs ran from `805f564`,** not `598f133` as "step 7, the scoring jobs" above says. Between the two commits, one change touches a reading: `mouth_aspect` gives NaN, instead of raising, in a frame whose outer lip has no height. No report holds a NaN counted reading; the rule would stop on one.
- All three jobs exited 0 with every report written. Each log ends in a MediaPipe error at interpreter exit (`FaceLandmarker.__del__`: `'NoneType' object has no attribute 'SHUTTING_DOWN'`), after its report is written.
- A checkpoint took 15-16 min on the 2010 clip, 13-14 min on the 2013 clip and 24 min on the 2016 clip. That is about 0.32 s a frame, or 32 min per 6,000 frames against the estimated 34.
- Every report scores the checkpoint its label names (by the path it recorded). Each covers all the clip's frames (2,852, 2,450 and 4,571, the 2016 clip without frames 1632-1634), cross-driven by the clip shifted by half its length, with the references from `obama_bench_train`.
- The renders of Union hole #1, EMA epoch 29 are `stage1_self.mkv` and `stage1_cross.mkv` in `output/ec2/trainer-3/da04-score-t3/output/<clip>/fixed1-ema29/` (gitignored; 180-323 MB each, 1.5 GB in all).
- The same checkpoints on the other clips: the selection clip's reports come from DA-03's score files, as `docs/tickets/leaderboard_runs.json` lists them (`output/evaluation/da03/scores_*-no4.json`); the test clip's come from that file's `test_clip` list. **Union hole #2, EMA epoch 34 has no test-clip report:** step 7's plan had `da04-score-t1` score it there, and the job's command did not.

**The order by DA-03's rule on each clip.** A scratch script ranks the eight with `pick.py`'s code, the way the leaderboard's test tab ranks the test clip. It uses DA-03's 51 counted metrics, each clip's own tie thresholds (`pick.with_floors` on the clip's matrix; they match `output/evaluation/da04/tie_thresholds.json`) and `pick.score`. No code changed. The places are among these eight only (seven on the test clip), so the final scores are not the leaderboard's.
- **The metrics a clip fails in its own matrix are left out of its ranking:** they are reported, not ranked, until step 8.
  - The 2010 clip: MediaPipe's velocity r, its leak reading and the flicker ratio (48 metrics ranked).
  - The 2013 clip: the spread ratio and the flicker ratio (49).
  - The 2016 clip: the spread ratio (50).
- If they are counted as well, as the test tab counts all 51 on the test clip, only places 2-4 on the 2010 clip change: Union hole #1, EMA epoch 29 is second (2.81), Union hole #2, epoch 15 third (2.87) and Union hole #2, EMA epoch 34 fourth (2.89).
- A gap of a few hundredths is one or two metrics' ranks. One place on one metric moves the final score by 0.0125 to 0.05, depending on the size of the metric's family.

Place (final score; lowest is best):

| Checkpoint | Selection | Test | 2010 | 2013 | 2016 |
|---|---|---|---|---|---|
| Union hole #1, EMA epoch 29 | 3 (2.74) | 3 (2.62) | 3 (2.83) | 4 (3.22) | 2 (2.84) |
| Union hole #1, epoch 33 (lowest validation loss) | 6 (3.93) | 5 (3.48) | 7 (4.29) | 6 (4.33) | 6 (4.34) |
| Union hole #1, final (epoch 99) | 8 (5.23) | 7 (4.17) | 8 (5.18) | 8 (5.52) | 7 (4.76) |
| Union hole #2, epoch 15 (best sync) | 4 (3.23) | 4 (2.64) | 4 (2.92) | 2 (2.82) | 1 (2.19) |
| Union hole #2, EMA epoch 34 | 5 (3.42) | no report | 2 (2.80) | 5 (3.66) | 3 (3.10) |
| Union hole #2, epoch 33 (lowest validation loss) | 7 (4.73) | 6 (3.74) | 6 (3.98) | 7 (4.47) | 5 (3.87) |
| Raised hole, EMA epoch 39 | 2 (1.77) | 2 (1.51) | 1 (2.57) | 3 (2.96) | 4 (3.17) |
| Rectangle hole, EMA epoch 39 | 1 (1.49) | 1 (1.47) | 5 (3.65) | 1 (2.28) | 8 (4.88) |

**What the scores say:**
- **The new clips do not confirm the benchmark clips' order at the top.**
  - The selection and test clips give the same order: Rectangle hole, Raised hole, Union hole #1, EMA epoch 29, Union hole #2, epoch 15, then the rest.
  - Each new clip has a different winner: Raised hole on the 2010 clip (2.57), Rectangle hole on the 2013 clip (2.28) and Union hole #2, epoch 15 on the 2016 clip (2.19).
  - On both benchmark clips, both larger holes place above every Union hole checkpoint. On no new clip do both.
  - The Rectangle hole, first on the selection clip, is fifth on the 2010 clip and last on the 2016 clip.
- **The bottom agrees on every clip.** Epoch 33 (lowest validation loss) of both seeds and Union hole #1's final are the checkpoints trained longest. They are in the bottom four on all five clips, and the final is last or next to last on each.
- **Which Union hole checkpoint leads depends on the clip.**
  - On the benchmark clips it is Union hole #1, EMA epoch 29. On the test clip it is only 0.02 ahead of Union hole #2, epoch 15.
  - Union hole #2, epoch 15 leads on the 2013 clip (2.82 against EMA epoch 29's 3.22) and on the 2016 clip (2.19 against 2.84).
  - On the 2010 clip, three are within 0.12: Union hole #2, EMA epoch 34 (2.80), Union hole #1, EMA epoch 29 (2.83) and Union hole #2, epoch 15 (2.92).
  - Union hole #1, EMA epoch 29, the current model, is in the top four on every clip.
- **Sync falls on other days, most for the checkpoints trained longest.**
  - Cross Sync-C as a share of the clip's own truth, selection clip against the new clips: Union hole #1, EMA epoch 29 80% against 67-68%; Union hole #1's final 73% against 48-52%; Union hole #2, epoch 15 81% against 70-74%.
  - Self-driven, with the frame's own mouth as the driver, EMA epoch 29 reaches 98% of the truth on the selection clip and 82-89% on the new ones.
  - Opening r falls too: 0.59-0.79 (2010), 0.71-0.87 (2013) and 0.50-0.79 (2016), against 0.84-0.90 on the benchmark clips.
  - This fits EX-27's finding that the models memorise their session from about epoch 33.
- **Colour moves most: the output keeps the lightness of the session the model was trained on.**
  - Lip ΔE is 1.5-1.8 on the test clip and 3.3-4.4 on the selection clip. On the new clips it is 4.1-5.2 (2010), 22.8-24.0 (2013) and 9.7-10.7 (2016), with the eight checkpoints within 1.0-1.2 of each other on each clip.
  - The output's lips have an L* of 33-35 on every new clip, whatever the frame's (37.3, 54.7 and 37.5). On the benchmark clips the output reads 31-32 against frames at 31.1-34.3.
  - The seam ΔE inside the hole's edge goes from 0.9-1.4 (test) and 2.8-3.5 (selection) to 9.6-11.9, 18.5-20.5 and 7.1-9.7.
  - Self PSNR goes from 31.9-32.5 and 29.8-30.9 dB to 20.4-22.7, 15.9-17.6 and 21.6-23.6 dB.
  - The 2013 clip moves most; it is the brightest (screen brightness 112, against 80 and 71 for the other two).
  - Open question 2's probe, each clip's own references, would show how much of this comes from the references.
- **The larger holes pay more for the light.**
  - On the benchmark clips, the hole's size costs no self PSNR: the Rectangle hole's 29.91 and 32.45 dB lie inside Union hole's 29.75-30.88 and 31.92-32.53.
  - On the new clips, the Rectangle hole (38.5% of the crop) has the lowest self PSNR (20.37, 15.85 and 21.56 dB, against Union hole's 22.24-22.69, 17.34-17.59 and 23.33-23.63). It also has the largest seam ΔE inside (11.92, 20.45 and 9.70).
  - Raised hole (33.1%) lies between on self PSNR (21.69, 16.60 and 22.68 dB).
- **Surprising: on the 2010 and 2016 clips, the Rectangle hole's mouth fails beyond colour.**
  - It opens to 0.62 and 0.61 of the driver's opening, against 0.97 on the selection clip. This opening ratio is not counted: it fails every clip's matrix.
  - Its opening r is the lowest of the eight (0.590 and 0.501), and its shape family scores the worst of the eight (6.10 and 7.21).
  - On the 2016 clip even its self-driven Sync-C is the lowest of the eight: 4.79, 62% of the truth.
  - On the 2013 clip it is first, with opening r 0.866 and Sync-C 6.06.
  - What sets those two clips apart is not known. Only Union hole #1, EMA epoch 29 saved renders; a render of the Rectangle hole on the 2016 clip would show what its mouth does.
- **The spread ratio rises on the new clips,** to 0.86-1.07 against 0.78-0.89 on the benchmark clips: the outputs move the mouth about as much as the driver does, or more. The new clips' own mouths move less: FAN's opening std is 0.044-0.048 against 0.053 (step 5). The spread ratio fails the 2013 and 2016 clips' matrices, so on those clips it is shown, not ranked.
- **The leak:**
  - Raised hole leaks least by MediaPipe on the 2010 and 2016 clips (0.063 and 0.033), as on the benchmark clips.
  - On the selection clip, the Rectangle hole leaks less than Union hole (0.101 / 0.065 against EMA epoch 29's 0.150 / 0.124, FAN / MediaPipe). That lead is gone on the 2010 clip (0.159 / 0.170 against 0.153 / 0.145).

**The readings.** Cross-driven unless marked. The selection and test columns are the same checkpoints' reports on those clips.

Cross-driven Sync-C, against each clip's own truth (the ground truth's Sync-C, in the header; it varies by up to 0.006 between scoring processes):

| Checkpoint | Selection (truth 7.95) | Test (truth 8.38) | 2010 (truth 8.75) | 2013 (truth 7.89) | 2016 (truth 7.77) |
|---|---|---|---|---|---|
| Union hole #1, EMA epoch 29 | 6.35 | 6.59 | 5.91 | 5.39 | 5.18 |
| Union hole #1, epoch 33 (lowest validation loss) | 6.25 | 6.42 | 5.20 | 4.94 | 4.63 |
| Union hole #1, final (epoch 99) | 5.79 | 6.11 | 4.42 | 4.09 | 3.71 |
| Union hole #2, epoch 15 (best sync) | 6.43 | 6.80 | 6.48 | 5.62 | 5.41 |
| Union hole #2, EMA epoch 34 | 6.36 | no report | 5.73 | 5.08 | 4.68 |
| Union hole #2, epoch 33 (lowest validation loss) | 6.22 | 6.55 | 5.50 | 4.79 | 4.57 |
| Raised hole, EMA epoch 39 | 6.58 | 7.05 | 6.19 | 6.11 | 5.30 |
| Rectangle hole, EMA epoch 39 | 6.68 | 7.08 | 5.58 | 6.06 | 4.13 |

Opening r with the driver (FAN):

| Checkpoint | Selection | Test | 2010 | 2013 | 2016 |
|---|---|---|---|---|---|
| Union hole #1, EMA epoch 29 | 0.857 | 0.886 | 0.793 | 0.854 | 0.788 |
| Union hole #1, epoch 33 (lowest validation loss) | 0.856 | 0.889 | 0.683 | 0.773 | 0.678 |
| Union hole #1, final (epoch 99) | 0.842 | 0.866 | 0.600 | 0.710 | 0.638 |
| Union hole #2, epoch 15 (best sync) | 0.854 | 0.882 | 0.735 | 0.802 | 0.770 |
| Union hole #2, EMA epoch 34 | 0.850 | no report | 0.733 | 0.822 | 0.720 |
| Union hole #2, epoch 33 (lowest validation loss) | 0.843 | 0.870 | 0.704 | 0.801 | 0.674 |
| Raised hole, EMA epoch 39 | 0.880 | 0.901 | 0.736 | 0.868 | 0.761 |
| Rectangle hole, EMA epoch 39 | 0.855 | 0.892 | 0.590 | 0.866 | 0.501 |

Spread ratio (FAN). It fails the 2013 and 2016 clips' matrices, so it is shown there, not ranked:

| Checkpoint | Selection | Test | 2010 | 2013 | 2016 |
|---|---|---|---|---|---|
| Union hole #1, EMA epoch 29 | 0.824 | 0.830 | 0.964 | 0.911 | 1.069 |
| Union hole #1, epoch 33 (lowest validation loss) | 0.788 | 0.794 | 0.934 | 0.877 | 1.003 |
| Union hole #1, final (epoch 99) | 0.776 | 0.795 | 0.885 | 0.911 | 0.989 |
| Union hole #2, epoch 15 (best sync) | 0.843 | 0.890 | 1.026 | 0.914 | 1.011 |
| Union hole #2, EMA epoch 34 | 0.801 | no report | 0.971 | 0.887 | 0.970 |
| Union hole #2, epoch 33 (lowest validation loss) | 0.786 | 0.789 | 0.954 | 0.877 | 1.033 |
| Raised hole, EMA epoch 39 | 0.830 | 0.844 | 0.947 | 0.867 | 0.861 |
| Rectangle hole, EMA epoch 39 | 0.822 | 0.866 | 1.038 | 0.914 | 0.889 |

The leak: opening r with the edited frame, FAN / MediaPipe (lower is less leak). The first row is the driver's own reading against the edited frame, the level with no leak; it varies by up to 0.003 between scoring processes:

| Checkpoint | Selection | Test | 2010 | 2013 | 2016 |
|---|---|---|---|---|---|
| The driver's own (no leak) | −0.103 / −0.065 | 0.006 / 0.058 | −0.001 / 0.030 | −0.013 / 0.004 | 0.054 / 0.013 |
| Union hole #1, EMA epoch 29 | 0.150 / 0.124 | 0.189 / 0.222 | 0.153 / 0.145 | 0.072 / 0.118 | 0.157 / 0.163 |
| Union hole #1, epoch 33 (lowest validation loss) | 0.144 / 0.125 | 0.179 / 0.222 | 0.178 / 0.155 | 0.059 / 0.101 | 0.163 / 0.188 |
| Union hole #1, final (epoch 99) | 0.156 / 0.144 | 0.202 / 0.264 | 0.194 / 0.197 | 0.112 / 0.133 | 0.158 / 0.181 |
| Union hole #2, epoch 15 (best sync) | 0.106 / 0.103 | 0.166 / 0.226 | 0.131 / 0.106 | 0.026 / 0.125 | 0.078 / 0.128 |
| Union hole #2, EMA epoch 34 | 0.148 / 0.104 | no report | 0.152 / 0.124 | 0.040 / 0.100 | 0.097 / 0.130 |
| Union hole #2, epoch 33 (lowest validation loss) | 0.136 / 0.105 | 0.180 / 0.215 | 0.138 / 0.137 | 0.019 / 0.088 | 0.042 / 0.122 |
| Raised hole, EMA epoch 39 | 0.077 / 0.055 | 0.136 / 0.164 | 0.090 / 0.063 | 0.082 / 0.103 | 0.124 / 0.033 |
| Rectangle hole, EMA epoch 39 | 0.101 / 0.065 | 0.168 / 0.168 | 0.159 / 0.170 | 0.084 / 0.127 | 0.132 / 0.098 |

Lip ΔE: the lips' mean colour against the frame being edited (tie thresholds 0.118-0.175, step 6):

| Checkpoint | Selection | Test | 2010 | 2013 | 2016 |
|---|---|---|---|---|---|
| Union hole #1, EMA epoch 29 | 3.59 | 1.56 | 4.88 | 23.64 | 10.57 |
| Union hole #1, epoch 33 (lowest validation loss) | 3.29 | 1.75 | 4.41 | 22.91 | 10.49 |
| Union hole #1, final (epoch 99) | 4.05 | 1.63 | 4.38 | 22.80 | 9.71 |
| Union hole #2, epoch 15 (best sync) | 4.43 | 1.47 | 5.17 | 23.61 | 10.47 |
| Union hole #2, EMA epoch 34 | 3.79 | no report | 4.69 | 23.11 | 10.30 |
| Union hole #2, epoch 33 (lowest validation loss) | 3.67 | 1.70 | 4.61 | 23.04 | 10.63 |
| Raised hole, EMA epoch 39 | 4.04 | 1.66 | 4.15 | 23.82 | 10.27 |
| Rectangle hole, EMA epoch 39 | 3.74 | 1.62 | 4.58 | 24.04 | 10.71 |

Seam ΔE inside / outside the hole's edge, against the frame being edited:

| Checkpoint | Selection | Test | 2010 | 2013 | 2016 |
|---|---|---|---|---|---|
| Union hole #1, EMA epoch 29 | 2.95 / 1.58 | 1.24 / 0.85 | 9.59 / 3.11 | 18.79 / 3.92 | 7.18 / 2.16 |
| Union hole #1, epoch 33 (lowest validation loss) | 2.79 / 1.62 | 1.33 / 0.97 | 9.65 / 3.24 | 18.51 / 4.04 | 7.12 / 2.36 |
| Union hole #1, final (epoch 99) | 3.03 / 1.49 | 1.06 / 0.76 | 10.20 / 3.05 | 19.21 / 3.89 | 7.69 / 2.19 |
| Union hole #2, epoch 15 (best sync) | 3.54 / 1.84 | 1.44 / 0.94 | 10.41 / 3.49 | 19.10 / 4.02 | 7.83 / 2.23 |
| Union hole #2, EMA epoch 34 | 2.96 / 1.58 | no report | 9.92 / 3.21 | 18.84 / 3.85 | 7.33 / 2.11 |
| Union hole #2, epoch 33 (lowest validation loss) | 3.26 / 2.03 | 1.20 / 1.13 | 10.21 / 3.42 | 19.04 / 3.90 | 7.44 / 2.14 |
| Raised hole, EMA epoch 39 | 3.30 / 1.74 | 1.10 / 0.99 | 11.02 / 3.55 | 18.55 / 4.58 | 8.08 / 2.77 |
| Rectangle hole, EMA epoch 39 | 3.01 / 1.46 | 0.88 / 0.94 | 11.92 / 3.07 | 20.45 / 4.25 | 9.70 / 2.82 |

Self-driven PSNR (dB, against the clip's own frames):

| Checkpoint | Selection | Test | 2010 | 2013 | 2016 |
|---|---|---|---|---|---|
| Union hole #1, EMA epoch 29 | 30.64 | 32.53 | 22.44 | 17.45 | 23.48 |
| Union hole #1, epoch 33 (lowest validation loss) | 30.88 | 32.11 | 22.69 | 17.59 | 23.63 |
| Union hole #1, final (epoch 99) | 30.33 | 32.31 | 22.31 | 17.34 | 23.33 |
| Union hole #2, epoch 15 (best sync) | 29.75 | 31.92 | 22.24 | 17.40 | 23.38 |
| Union hole #2, EMA epoch 34 | 30.68 | no report | 22.61 | 17.42 | 23.60 |
| Union hole #2, epoch 33 (lowest validation loss) | 30.39 | 32.31 | 22.46 | 17.39 | 23.48 |
| Raised hole, EMA epoch 39 | 30.16 | 32.42 | 21.69 | 16.60 | 22.68 |
| Rectangle hole, EMA epoch 39 | 29.91 | 32.45 | 20.37 | 15.85 | 21.56 |

**What Rectangle hole's mouth does on the 2016 clip.**
- The jobs, on Trainer-3: `da04-rect-2016`, from `805f564` (the scoring jobs' code), rendered Rectangle hole, EMA 39 on the clip; `da04-rect-2016-compare`, from `bade1db`, made the comparison video and frame browser against Union hole #1, EMA 29's render (EX-26's tools, cross-driven, the windows where the two lips differ most).
- The first job's comparison step stopped at EX-26's check above the hole. The renders of this clip differ from its frames above the hole by 6.0-6.4 RMS, against the limit of 5.0 fitted on `obama_bench_test`. Per frame the difference is even and smallest at a shift of 0, so the renders are aligned; the excess is the clip's light and compression. The limit became a setting (`--top-rms-max`, `bade1db`), and the second job ran with 8.
- The outputs (gitignored), in `output/ec2/trainer-3/da04-rect-2016-compare/output/`: `fixed1-ema29_vs_rect-ema39_2016_cross_lips-3s.mp4` and its frame browser `fixed1-ema29_vs_rect-ema39_2016_cross_lips-3s_frames/index.html`. Panel A is Union hole #1, EMA 29; panel B is Rectangle hole, EMA 39.
- **What it shows:** Rectangle hole repaints the lower face pale and blurred, with almost no mouth. Union hole #1's lower face is blurred too, but it keeps a mouth.
- **The numbers:**
  - The two renders differ on the lips by 7.1 levels of 0-255 (mean |A − B| inside the hole, on the edited frame's and the driver's lips masks grown 4 px).
  - From the driving frame on the same region: A 24.1 levels, B 25.0. A is the closer in 71% of frames.
  - They agree with the scores: on this clip Rectangle hole has the largest seam ΔE inside the hole (9.70) and the lowest self-driven PSNR (21.56 dB) of the eight.
- **A likely cause, not yet tested:** the references. Every score takes them from `obama_bench_train`, recorded in another session with another light and suit. Rectangle hole's hole is the largest, so more of the lower face has to come from a reference that does not match. Open question 2's probe tests this (below).

**The probe of open question 2: each clip's own references.** Job `da04-ownref-2016` on Trainer-3, from `bade1db`, queued at 10:40 UTC for the next free GPU.
- It scores Union hole #1, EMA 29 and Rectangle hole, EMA 39 on the 2016 clip with the clip's own reference pool (`--references` the clip). It runs with `--allow-unrecorded-crop`, since neither checkpoint records its crop; with no placement the scores are the same, bit for bit, as at `805f564`.
- It saves the renders, then makes a comparison video of four panels: each model with the training session's references and with the clip's.
- The clip's pool is cut from the same four minutes, so now and then a frame's reference is a frame near the one being edited. That flatters the appearance scores slightly. The probe measures what the mismatch costs; it is not a deployed setting.

**The probe's result: the references change nothing.** The job ran 11:09 to 12:00 UTC. Both scorings finished. Its comparison video stopped on a line of text too wide for four panels at zoom 2; `da04-ownref-compare` (from `bade1db`, 12:07 to 12:14 UTC) made it at zoom 3. The own-reference renders are kept on Trainer-3 in `{root}/renders/da04-ownref-2016/`, and the reports are in `output/ec2/trainer-3/da04-ownref-2016/output/obama_addr_20161124/` (gitignored). The training-reference reports are step 7's (`da04-score-t3`).

| Reading, on the 2016 clip (cross-driven unless marked self) | Union hole #1, EMA 29, training references | Union hole #1, EMA 29, own references | Rectangle hole, EMA 39, training references | Rectangle hole, EMA 39, own references |
|---|---|---|---|---|
| Sync-C / Sync-D (real frames: 7.77) | 5.18 / 9.26 | 5.21 / 9.24 | 4.13 / 9.64 | 4.14 / 9.62 |
| Opening r with the driver | 0.788 | 0.793 | 0.501 | 0.505 |
| Spread ratio | 1.069 | 1.068 | 0.889 | 0.897 |
| Opening r with the edited frame, FAN / MediaPipe | 0.157 / 0.163 | 0.156 / 0.159 | 0.132 / 0.098 | 0.134 / 0.095 |
| Area ratio / teeth ratio | 1.001 / 0.350 | 1.001 / 0.356 | 0.551 / 0.042 | 0.552 / 0.043 |
| Lip ΔE | 10.57 | 10.57 | 10.71 | 10.70 |
| Seam ΔE inside / outside | 7.18 / 2.16 | 7.18 / 2.17 | 9.70 / 2.82 | 9.71 / 2.82 |
| Self PSNR / PSNR in the mouth box / LPIPS | 23.48 / 19.02 / 0.135 | 23.48 / 19.03 / 0.134 | 21.56 / 18.60 / 0.190 | 21.55 / 18.61 / 0.190 |
| Self Sync-C | 6.39 | 6.41 | 4.80 | 4.85 |

- **Every reading moves by 0.03 or less** (self-driven Sync-C by 0.06), inside the scoring's own noise. The references were the clip's own frames: the report records the pool, and the harness reads the frames from it.
- **So on another day's footage these models take almost nothing from the reference.** The lips keep the training session's colour whichever reference they are shown (lip ΔE 10.57 with either), so the look is in the weights. Training blurs the reference's mouth in 80% of batches (σ up to 15 px, `REF_CORRUPT_*` in `config.py`), which teaches the editor not to rely on it.
- **Open question 2:** the clip's own pool would change no reading, so the proposal (the trained character's pool, the deployed case) stands, now with a measurement behind it.
- **Rectangle hole's pale lower face on this clip is not the references.** Its larger hole makes the editor generate more of the face from what it learned, and it learned one session's light and suit. Its mouth on this clip has about half the real one's area (area ratio 0.55) and shows almost no teeth (teeth ratio 0.04). Footage from other days in training (EX-27) is the change that addresses this; no reference choice does.
- **The video:** `output/ec2/trainer-3/da04-ownref-compare/output/train-refs_vs_own-refs_2016_cross_lips-3s.mp4`, with its frame browser `train-refs_vs_own-refs_2016_cross_lips-3s_frames/index.html` (gitignored). Panels: A, Union hole #1, EMA 29 with the training session's references; B, the same with the clip's own; C and D, Rectangle hole, EMA 39 likewise. A and B look the same, and so do C and D. At frame 844, the frame where the panels differ most, the whole crop changes by 0.23 levels of 0-255 per pixel from A to B and 0.22 from C to D, against 14.1 from A to C (still: `ownref_strip_frame844.png` beside the video). The lips are 24.10 / 24.08 levels from the driving frame in A / B and 24.99 / 24.96 in C / D. Rectangle hole's panels show a blurred mouth under a pale band below the nose.

### 2026-12-13: FAN with cuDNN's benchmark mode on and off

**The job:** `da04-fan-repeat` on Trainer-2 (one L40S; torch 2.9.1+cu128, cuDNN 9.10.2), from `0d9b119`, 21:30:55-21:33:45 UTC on 2026-12-12 (3 min).
- It runs `scripts/evaluation/fan_repeat.py` on every frame of `obama_bench_test` (698), in six fresh processes. They alternate between the mode "on" and "off", three of each.
- Each process loads FAN, sets `torch.backends.cudnn.benchmark`, finds the face boxes (S3FD) and fits the landmarks in them. It saves both, with its timings.
- The report compares each mode's later runs with its first, and the first "off" run with the first "on".
- The output is in `output/ec2/trainer-2/da04-fan-repeat/output/fan_repeat/` (gitignored).

**No run had the mode off.**
- Each run saves the flag as it stands after reading, and all six read `True`.
- face_alignment's S3FD detector sets `torch.backends.cudnn.benchmark = True` at every call on CUDA (`face_alignment/detection/sfd/detect.py`, line 27, in 1.4.1). That is besides the line in its `api.py` found above.
- So setting the mode once after FAN loads is undone at the first face detection. The script does that, and so does the proposal as it reads.
- The job therefore compares six processes with the mode on, and says nothing about the mode off.

**With the mode on, FAN differs between processes,** as the 2010 clip's matrix showed. Any two of the six runs differ:
- the face boxes by up to 0.0095 px;
- the landmarks by up to 4 px, on 39-112 of the 698 frames. The landmarks are whole pixels, so the differences are 1, 3 or 4 px;
- the mouth opening by up to 0.021, 6.9% of the clip's opening range, in the pairs the report compares.

**Speed:** 2.83-2.94 s for the boxes and 16.68-16.83 s for the landmarks per run, all six with the mode on. What the mode costs is not measured.

**What it means for the proposal** in the section on the 2010 clip's matrix:
- As written, turning the mode off after FAN loads would not turn it off.
- A valid test keeps the mode off through every detection, for example by running S3FD's network call inside `torch.backends.cudnn.flags(benchmark=False)`. The script would check the flag where the convolutions run; the job then runs again, 3 minutes on one GPU.
- That run also measures whether the mode explains the differences at all. With the mode off, cuDNN can still pick algorithms that do not repeat themselves; `torch.backends.cudnn.deterministic` rules those out.

**For Oliver:** the decision is whether the harness turns cuDNN's benchmark mode off.
- What it would gain, if the mode is what moves FAN: FAN would repeat itself between processes, so the readings cache would work across processes and the between-process part of the tie thresholds would shrink.
- What it would cost: every FAN reading would move slightly against the runs already scored, so it would come with a rescoring, or at the crop rework (EX-29) when the leaderboard resets anyway.
- **Recommendation:** decide after a corrected run. This one shows neither that the mode off makes FAN repeat itself nor what it costs.

### 2026-12-13: FAN with the mode held off

**The fix** (`d4158d4`): `fan_repeat.py` wraps both of FAN's networks, the S3FD detector and the landmark fitter, so that cuDNN's flags are set just before every call, and records the flags each call ran with. The report refuses a run whose calls ran with other flags than its mode's. A third mode adds `torch.backends.cudnn.deterministic`. A check on the laptop's GPU (four frames, each mode in turn in one process) showed every call running with its mode's flags.

**The job:** `da04-fan-repeat-held` on Trainer-2 (one L40S; torch 2.9.1+cu128, cuDNN 9.10.2), from `d4158d4`, 10:49-10:53 UTC. Every frame of `obama_bench_test` (698) in nine fresh processes: the modes "on", "off" and "deterministic", three runs of each, alternating. Every run's calls ran with its mode's flags. Output: `output/ec2/trainer-2/da04-fan-repeat-held/output/fan_repeat/` (gitignored).

**Each mode's later runs against its first:**

| Mode | Face boxes, largest difference (px) | Frames whose landmarks differ, of 698 | Mouth opening, largest difference (of the clip's range) |
|---|---|---|---|
| on (benchmark on, as face_alignment leaves it) | 0.008 | 117-124 | 0.011-0.021 (3.6-6.9%) |
| off | 0 | 35-44 | 0.011 (3.5%) |
| deterministic (off, and deterministic algorithms) | 0 | 37-46 | 0.005-0.011 (1.7-3.4%) |

- **With the mode off, the face boxes repeat exactly** between processes.
- **The landmarks still differ, about a third as often.** Across the six runs with the mode off, 89 frames ever differ; 83 of them take one of two versions, and no frame differs in every pair. The landmarks are whole pixels and move by 1-4 px, so these are points whose heatmap peak lies between two cells, and something else than cuDNN's choice of algorithm tips it differently in each process. Deterministic algorithms change nothing.
- **Turning the mode off moves the readings already made** within the same noise: against the first run with the mode on, 173-176 frames differ, the opening by up to 0.021 (6.9%), the size of the difference between two runs with the mode on.
- **Speed:** with the mode off the boxes take 2.58-2.67 s per run against 2.88-2.90 s with it on; the landmarks take 16.5-16.9 s in every mode. Turning it off costs nothing.

**For Oliver:** whether the harness turns cuDNN's benchmark mode off for FAN.
- What it gains: the face boxes repeat exactly, and the landmarks flip about a third as often between processes. The largest between-process difference in the opening halves (3.5% of the range against 6.9%), so the between-process part of the tie thresholds (EX-23) could shrink and fewer pairs would tie.
- What it does not gain: FAN still does not repeat itself exactly between processes, so a readings cache across processes still would not match bit for bit.
- What it costs: no speed. Every FAN reading moves within the noise, so the scored checkpoints would need rescoring to stay comparable, and the tie thresholds' between-process part would need measuring again.
- **Recommendation:** turn it off with the crop rework (EX-29), when the leaderboard is rescored anyway. Not now: on today's leaderboard it would force a rescoring of every run for a gain inside the ties.

**Decided (Oliver, 2026-12-13):** turn it off with EX-29's rescoring. He asked only what it costs; it costs no speed.

**Done** (`8a44498`): `evaluation/landmarks.FanLandmarks` holds the flags in `MouthConfig` (benchmark off, deterministic off) on every call of both of FAN's networks, as `fan_repeat.py` did for its modes, and records the flags each call ran with. A check on the laptop's GPU (four frames of `obama_bench_test`) ran both networks with the mode off, and the flag stayed off after them. Every scoring from that commit on reads FAN with the mode off; EX-29's two runs are the first, so their scores do not pool with earlier ones. The tie thresholds' between-process term (EX-23) is still the one measured with the mode on: measure it again on the new framing.

### 2026-12-14: EX-29's framings on the three clips

The three clips prepared again on both of EX-29's framings (`heldout_job.sh` in EX-29's folder, the same frames as the five-point originals, blendshapes extracted), and each framing's pick and second checkpoint scored on them (`heldout_score_job.sh`, from `23381c7`). Results in [EX-29](../../../experiments/tickets/EX-29-a-crop-with-room-below-the-chin/README.md) ("the held-out addresses' scores"):
- Framing A #1, EMA 29, Oliver's chosen framing, reads cross Sync-C at 0.86, 0.80 and 0.68 of each clip's truth, against 0.64-0.74, 0.68-0.78 and 0.53-0.70 for the four checkpoints of step 7 on the five-point clips; Framing B's pick reads 0.76, 0.77 and 0.60.
- The colour stays the training session's on every model.
- MediaPipe reads far fewer closures on the framings' outputs; by eye their mouths are closed but blurred.
