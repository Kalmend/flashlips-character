# EX-24: An alignment that ignores the mouth: the crop's scale follows the edited frame's opening

| | |
|---|---|
| **Type** | Experiment (a measurement and an inference-only diagnostic, then a preprocessing change and a Stage 1 run) |
| **Category** | Lips representation and expressiveness |
| **Source** | The fixed mask ([EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md)): the edited frame's remaining share (Step 3) and the suspect it names under Out of scope; [COHESION.md](../../../research/COHESION.md) §1.4 (the crop aligned on the mouth corners; MuseTalk's model "can easily infer the general lip shape … from the relative position of the nose" without its random crop margin); a check of the saved landmarks (2026-12-11, below); Oliver (2026-12-11): minimise the leak, and weigh what removing it costs |
| **Depends on** | The harness ([EX-01](../EX-01-an-evaluation-harness/README.md)), the fixed mask ([EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md)), the selection clip and its rule ([DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md)) |
| **Related** | A larger hole ([EX-25](../EX-25-a-larger-hole/README.md): the other suspect; its swap diagnostic pairs with Step 2 here), smoothed face alignment ([EX-16](../EX-16-smoothed-face-alignment/README.md): the same code, another question; below), compositing ([EX-07](../EX-07-compositing-where-the-seam-sits/README.md): the paste-back needs the same transforms), the gain test ([EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md): every training fix gets it), the seamless face ([EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md): the visible face holds the edited frame's opening), the richer mouth metrics ([EX-23](../EX-23-the-mouth-against-the-drivers-by-more-than-its-opening/README.md): the readings against the edited frame) |
| **Baseline** | Union hole #1, EMA epoch 29 (`runs/ex22-stage1-fixed`, `visual_editor_ema_epoch029.pt` and `lips_encoder_ema_epoch029.pt`, on Trainer-2); code `dev` @ `5f267ea` |
| **Estimate** | 1 day for steps 1 and 2 (no training); then 2 days and a Stage 1 run (about 10 h) for step 3 |
| **Status** | **Adopted by Oliver (2026-12-12)**, and EX-29's two crops are fitted on these points. In progress: Steps 1 and 2 read (Progress). Aligned without the mouth, this model's leak about halves and its cross Sync-C rises. Step 3 (Oliver approved it on the current footage, 2026-12-11): the run on the stable-point crops trained and is picked on the selection clip. On the test clip its cross Sync-C is 7.41 against Union hole #1's 6.59 (seed noise 0.27), its spread ratio 0.942 against 0.830, its leak (FAN) 0.099 against 0.189, at no cost in colour or seam; the best gain moves toward 1 (Progress). The second seed (Aligned on stable points #2) repeats the first on the selection clip, within 0.01 Sync-C and 0.002 spread ratio, and on the test clip within seed noise: Sync-C 7.29, spread ratio 0.912, FAN leak 0.081 (2026-12-13) |

## Motivation

**What is left of the leak.** Cross-driven, the output's mouth should follow the driver's and not the edited frame's. With the fixed mask it still follows the edited frame: on `obama_bench_test` the output's opening correlates with the edited frame's at r 0.17-0.19 (FAN) and 0.22 (MediaPipe), where the driver's own correlation with the edited frame is 0.004 (EX-22, Step 3 and the pick). The landmark mask gave 0.28-0.34 and 0.55-0.60. The editor gets three inputs (`scripts/evaluation/stage1.py:255-260`): the edited frame with the fixed region zeroed, a frame of the reference pool drawn without regard to the edited frame, and z_lips from the driver. So whatever of the edited frame's mouth reaches the output comes through the pixels outside the hole. Two things there can carry it: where the face sits in the crop (this ticket), and the skin around the hole, which moves with the mouth (the cheeks and the folds beside the nose, [EX-25](../EX-25-a-larger-hole/README.md)).

**The information is there.** Blanked reference 50% (`ex19-v1-p050-s42`), read with the edited frame itself as the reference (the frame with its hole zeroed), follows the edited frame at r 0.59-0.66 from epoch 15 on ([EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md), "the 0.5 arm ended"). Neither its reference nor the fixed hole's outline shows the edited frame's mouth, so a model taught to read the visible face reads the opening from it at r 0.6. Union hole #1's EMA best-sync model, which trains on self-reconstruction alone, follows the edited frame at 0.16 read the same way.

**How the crop is made** (all in preprocessing; the dataset never re-aligns):
- `CharacterDataPipeline._extract_faces_from_video` calls `FaceExtractor.extract` on every kept frame of the source video (`scripts/preprocessing/character_data_pipeline.py:565`) and writes the 256×256 crop as a PNG (`:571`).
- The fit is a 4-parameter similarity (scale, rotation, translation), `cv2.estimateAffinePartial2D` with `cv2.LMEDS`, from InsightFace's five detector points (`face.kps`) to five fixed positions (`scripts/preprocessing/face_extraction.py:204-212`). The positions are the eye centres at (0.31, 0.35) and (0.69, 0.35), the nose tip at (0.50, 0.55) and **the two mouth corners** at (0.35, 0.75) and (0.65, 0.75) of the crop (`:38-44`): rows 90, 141 and 192.
- The crop is warped with it, bilinear, border replicated (`:222-228`), and the 106-point landmarks are moved into the crop with the same transform (`:230-238`).
- Every frame is fitted on its own: nothing smooths the points or the transform over time.
- The transform is returned (`:248`) but not kept: the pipeline saves the crops, the 106-point landmarks in crop pixels, the confidences and the source frame indices (`character_data_pipeline.py:541-595`, `:597-642`). The five points are not saved either. `get_inverse_transform` (`face_extraction.py:285`) is unused.
- The dataset reads the stored crops and their pre-computed latents; its only geometric change is the horizontal flip (`scripts/data/visual_editor_dataset.py:323-336`). The harness runs `FaceExtractor` on a source video only to time it (`stage1.py:312-315`).
- Not checked: with five points, LMEDS scores each candidate by the median error, the third-smallest of five, so the fit can rest on a different set of points from one frame to the next.

**This face does not have the template's proportions.** In the crops of `obama_bench_train` the centres of the eye contours sit 89 px apart where the template puts them 97 px apart, and the mouth corners sit 104 px below the eyes where the template has 102 px. The fit is a compromise between the eyes and the mouth corners, so it moves whenever the corners move. When the mouth opens, the corners drop, and the fit draws the whole face smaller to pull them back toward row 192.

**A first reading** (2026-12-11, from the saved landmarks and blendshapes only, by a scratch script that is not committed). The crop's move away from an alignment on the eyes alone is the similarity that puts each frame's eye contours (106-point landmarks 33-42 and 87-96) on their mean position; it is computed exactly from the saved landmarks, since they were moved into the crop by the same transform as the pixels.

| Reading | `obama_bench_test` (706 frames) | `obama_bench_train`, training split (5,688) |
|---|---|---|
| Distance between the eye centres in the crop: sd; r with `jawOpen` | 1.7 px (1.9%); **−0.51** | 1.8 px (2.1%); **−0.40** |
| Eyes-only re-alignment, scale: sd; r with `jawOpen` | 1.9%; **+0.52** | 2.1%; **+0.42** |
| Its vertical shift of the crop centre: sd; r | 1.6 px; +0.22 | 2.0 px; +0.14 |
| Its horizontal shift: sd; r | 1.3 px; −0.02 | 1.4 px; +0.08 |
| Tilt of the eye line: sd; r | 0.7°; +0.09 | 0.7°; +0.03 |
| `jawOpen` of a held-out frame from the four parameters (fitted on the training split, scored on the test clip) | R² 0.24 (scale alone: 0.24) | |

- **The face in the crop shrinks as the mouth opens.** On the test clip, by the fitted line, the eyes are 2.9 px (3.2%) closer together at the 95th percentile of `jawOpen` than at the 5th. Rotation and horizontal position do not follow the mouth.
- **It is a few pixels:** about 3 px of the eyes' spacing, up to about 4 px at the crop's edges. But it moves the whole visible face (72% of the crop) against a hole that never moves, and it does so the same way in every training frame.
- **Not all of it need be the fit.** Head motion that goes with speech changes the eyes' apparent spacing too. A re-alignment removes both. A nod of the head also changes how the face looks, which no 2-D alignment removes.
- **The nose moves against the eyes as the mouth opens.** After an eyes-only fit, the rows of the 106-point nose points below the top of the bridge (73-74 on the ridge, 76-80 and 82-86 at the tip, base and wings; rows 102-156) correlate −0.13 to −0.18 with `jawOpen` (sd 2.0-4.4 px). The three at the top of the bridge, between the eyes (72, 75, 81; rows 84-92), do not (−0.08 to +0.07, sd 0.6-0.9 px). Whether it is a nod or the landmark model moving the points together is not checked; either way an alignment that ignores the mouth should leave the nose out, apart from the top of the bridge.
- **Under an eyes-only alignment the hole stays where it is.** The fixed region made from the re-aligned training frames would be 28.1% of the crop, rows 143-255, against 28.2%, rows 146-255. The current region still covers the mouth: on the test clip no lip landmark falls outside it, and 2 of 706 frames have a mask pixel outside it (at most 2 px). The mouth's place in the crop moves more (sd of its centre row 1.7 → 3.3 px; lowest lip row at most 240.5).

**Example.** Frames 13 (`jawOpen` 0.002) and 505 (0.49) of `obama_bench_test` (`frames/000013.png`, `frames/000505.png`). In frame 13 the eye centres are 91.0 px apart, in frame 505 84.4 px: the open-mouthed face is drawn 7% smaller in the crop, and its mouth corners still sit 3.5 px lower. An editor that has learnt "a smaller face holds a wider mouth" opens frame 505's mouth a little whatever z_lips says.

**What counts** (Oliver, 2026-12-11). The goal is a lower leak, but not zero leak for its own sake. Some of it may be unavoidable, or even useful: the rest of the head (its pose, the cheeks, the jaw line at the hole's edge) stays the edited frame's, in a position that goes with the edited frame's mouth and not the new one, and a little leak may smooth over that mismatch. Unlike the cheeks, a scale that follows the mouth is not part of the head: it comes from the fit, so removing it should cost little. But an alignment that ignores the mouth also lets the mouth move in the crop, and the editor must then place it. So the ticket measures what the leak costs and what removing it costs: sync, the mouth's range, the seam and how the result sits in the face, with a visual check, and Oliver judges on those.

## What to try

### Step 1: the alignment against the mouth (no model)

1. **The points to align on.** The candidates are the 106-point landmarks that do not move with the mouth: the eye corners and the top of the nose bridge (72, 75, 81). Not the eyelids (they move with blinks), not the rest of the nose (above). The inner eye corners' indices are confirmed on the landmark chart, as `data/config.py`'s outer corners and nose tip were. Each candidate point's row and column after the fit, against `jawOpen`, should read about 0.
2. **The coupling, with those points.** The first reading again, with the chosen points in place of the eye contours: the re-alignment's four parameters against `jawOpen` and the lip gap, on the test clip and the training split, and the held-out R² of `jawOpen` from them. From the saved landmarks: minutes on the laptop.
3. **The transforms and the five points.** Preprocessing does not keep them, so `FaceExtractor` runs again on the test clip's source video (`Obama_test.mp4`, on the trainers and on the laptop), matched to the stored frames by `landmarks/source_indices.npy`. Check that the 106-point landmarks it gives reproduce the stored ones (within 0.5 px). Then the five points' residuals after the fit: which points the LMEDS fit rests on, and whether that changes with the opening. The transforms also feed arm 4 below, and their frame-to-frame jitter goes to [EX-16](../EX-16-smoothed-face-alignment/README.md). About 30 s on a trainer's GPU.

### Step 2: the current model on re-aligned crops (inference only)

Union hole #1, EMA epoch 29, cross-driven by the clip 349 frames later, as EX-22's Step 3 scored it. The driver, and so z_lips, is always the original clip's; only the edited frames change. All 698 frames of `obama_bench_test`, with `obama_bench_train`'s reference pool.

| Arm | The edited frames | What it tests |
|---|---|---|
| 0. As is | the stored crops | the reference reading (r 0.189 with the edited frame in DA-03's scoring) |
| 1. Aligned without the mouth | each stored crop warped by the similarity that puts its stable points (Step 1.1) on their mean; its landmarks moved with it | the scale no longer follows the opening |
| 2. The alignment of another moment | each crop warped to sit as the frame 175 later sits (frame t's re-alignment, then the inverse of frame t+175's) | the face's geometry follows a third moment: does the output follow it? |
| 3. Resampling control | arm 1's warp and its inverse (the original geometry, resampled twice) | what the interpolation alone changes |
| 4. Smoothed ([EX-16](../EX-16-smoothed-face-alignment/README.md)'s idea) | each frame cut again from the source video with the five-point transform of Step 1.3 smoothed over time by a causal filter (an exponential moving average of the parameters; a One Euro filter) | does smoothing remove the coupling? |

- **Arm 2 gives a positive reading, not only a fall.** The frame 175 later has an opening that correlates with neither the edited frame's nor the driver's, which is 174 frames from it (`jawOpen`: −0.02 and −0.08; the driver's with the edited frame's reads +0.08 the same way). If the editor reads the opening from where the face sits, the output follows that third moment. Its scale changes are larger than arm 1's (sd 2.7%, extremes ±9%). On the test clip no lip landmark leaves the hole under it.
- **Arm 4 is expected to remove little.** The mouth corners move at the rate of speech, and a filter that keeps up with head motion lets most of that through. It is the measurement that tells.
- **How it is run.** `run_editor` zeroes the hole in whatever frames the clip holds (`stage1.py:255-258`), so no change to the model, `run_editor` or the training code is needed. A script builds the clip with the arm's frames and landmarks (`dataclasses.replace` of the `HeldOutClip`), drives it with `shifted_driver` of the original clip, and scores the output with `score_output`: against the driver (`mouth_target` of the original shifted frames), and for arm 2 a second time against the frames 175 later, whose `opening_corr` is then the correlation with that moment. About 10 min per arm on an L40S, where the checkpoint is (Trainer-2), or the pair (0.7 GB) is copied.
- **The limit of a step without training.** A model trained on mouth-fitted crops is out of distribution on any other crops; EX-22's Step 1 showed what that does for masks (a fixed mask on a landmark-mask model removed the following but shrank and blurred the mouths). Here each re-warped crop has a scale and position that training saw, but never at that opening. So this step shows whether this model reads the geometry. It cannot show what a model trained on crops aligned without the mouth would do.

**Reading Step 2** (arm 3 first: if resampling alone moves the readings beyond the floors, arms 1 and 2 are read against arm 3, not arm 0):
- Arm 1 lowers the following of the edited frame beyond the floors, and arm 2 makes the output follow the third moment: the geometry carries the leak. Step 3 runs.
- Neither moves it beyond the floors: the alignment does not carry this model's leak. The face around the hole is the next suspect ([EX-25](../EX-25-a-larger-hole/README.md)'s swap diagnostic), and Step 3 is not run for the leak.
- Arm 4 lowers jitter but not the leak: smoothing belongs to EX-16 alone.

### Step 3: train on crops aligned without the mouth (if Step 2 points to it)

- **Code.**
  - `FaceExtractor` gets a choice of points for its fit: the five detector points as now, or the stable points of the 106-point landmarks (Step 1.3), fitted onto fixed positions. Those are their mean positions in today's `obama_bench_train` crops, so the face sits where it sits now on average and the fixed region keeps its place.
  - Preprocessing saves each frame's transform and five points beside the landmarks. [EX-07](../EX-07-compositing-where-the-seam-sits/README.md)'s paste-back and [EX-16](../EX-16-smoothed-face-alignment/README.md)'s smoothing need them too.
  - The product makes the crop live at inference (`measure_speed`'s `crop_ms`), so the choice belongs in `FaceExtractor`, not in a one-off script. The 106-point landmarks are computed on every frame already, so it costs no time.
- **Data.** `obama_bench_train`, `obama_bench_select` and `obama_bench_test` prepared again, under new names so that Union hole #1's data stays:
  - from the same source videos, with the recorded audio-video offsets;
  - the same frames (`source_indices.npy` identical), the same splits and the same reference pool indices;
  - blendshapes extracted again from the new crops;
  - the fixed region of the new training crops (estimated above: 28.1%), and the full and fixed-mask latents.
- **The run.** Union hole #1's recipe (`l40s.yaml`, seed 42, 100 epochs, `training.keep_ema_every_n_epochs=5`, `training.editor_mask=fixed`) on the new crops; the alignment is the only difference. The checkpoint is picked by DA-03's rule on the re-aligned selection clip and reported on the re-aligned test clip, against Union hole #1 and #2 (seed noise). A second seed if it wins.
- **A shortcut,** if preparing the clips again is slow: re-warp the stored crops as in Step 2 instead of cutting them again from the videos. The frames are the same by construction and InsightFace is not needed. The cost is a second interpolation (slightly softer frames) and up to about 3 px of replicated border at the crop's edges.
- **An alternative: blur the cue instead of removing it.** MuseTalk randomises its crop margin in training for the same reason (COHESION §1.4). A random similarity per sample (scale about ±3%, shift about ±2 px) would decouple the scale from the mouth without preparing the data again. But, like EX-22's jitter, it cannot use the pre-computed latents: one more VAE encode per sample, about 8-11% of a T4 step. It keeps the jitter and the mouth-fitted paste-back, so it is the second choice.
- **The comparison is across crops.** Each model is scored on its own crops of the same frames. Sync, the opening's readings and the seam compare. PSNR and LPIPS self-driven are read on slightly different images.

## How it relates to EX-16 (smoothed face alignment)

- **The same code and the same cost.** Both change `FaceExtractor`'s per-frame fit, both need the transforms saved, and both, once trained, mean preparing every clip again and encoding every latent again.
- **Different questions and measures.** EX-16 asks whether the crop shakes from frame to frame and whether smoothing lags head turns; it measures jitter and lag, and can be tried at inference first. This ticket asks what the fit follows, and measures the leak.
- **Neither does the other's job.** Smoothing cannot remove a move that is as fast as speech without lagging real head motion; choosing the points removes it at every speed, but leaves the jitter of the remaining points to smoothing.
- **So they stay separate.** EX-24 takes smoothing as one arm of Step 2, for the leak only. EX-16 keeps its jitter and lag, and can reuse Step 1.1's transforms. If both go to training, the data is prepared once with both settings, after each has shown its effect at inference: one preparation and one Stage 1 run instead of two, and both tickets record that that run cannot separate them.

## How to measure

EX-01 on all 698 frames of `obama_bench_test`, cross-driven by the clip 349 frames later (self-driven too in Step 3), with `--face-landmarker`, read against EX-21's floors and EX-22's seed noise (cross Sync-C 0.27, spread ratio 0.031; r with the edited frame differs by 0.005-0.007 between Union hole #1 and #2):

- **The leak:** the correlation of the output's opening with the edited frame's (FAN and MediaPipe), the least-squares fit on driver and edited frame (EX-02 Step 3), and EX-23's other readings against the edited frame (`_edited`: blendshapes, width, contour).
- **Sync:** cross-driven Sync-C and Sync-D, and the opening's correlation with the driver.
- **The range:** cross-driven spread ratio (FAN and MediaPipe) and peaks. In Step 3, [EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md)'s gain sweep (z_lips ×1.25, ×1.5, ×2): a fix that works moves the best gain toward 1. The gain also lowers the leak (r with the edited frame 0.16 → 0.11-0.13 at ×2), so a fix is read against what the gain gives at inference for free.
- **The seam and the face around it:** EX-01's seam ΔE inside and outside the hole's edge, and both split by how much the driver's and the edited frame's openings differ (quartiles of the difference). Where the two disagree most, the leak matters most, and so would any mismatch it was hiding. `seam_colour` computes the ΔE per frame but returns the means (`scripts/evaluation/metrics.py:333-335`), so the split needs it to return the per-frame values as well.
- **Self-driven image fidelity** (Step 3): PSNR, SSIM, LPIPS over the whole crop and in the mouth box.
- **The visual check.** The cross-driven outputs beside the driver and the edited frame, with the driver's audio, as in EX-09's second comparison: Step 2's arms 0, 1 and 2, and in Step 3 the trained model against Union hole #1, EMA epoch 29. With them, stills of the frames where the driver and the edited frame disagree most. Judged on whether the mouth follows the driver, whether it sits with the rest of the head or slides against it (the mouth's place in the crop moves more under an alignment without the mouth), and whether the hole's edge shows.

**The decision.** Union hole #1's alignment is the incumbent ([D1](../../../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)). An alignment without the mouth is adopted if it lowers the leak beyond seed noise without losing sync, range or seam beyond their floors. A lower leak that comes with a worse seam where the driver and the edited frame disagree, or with a lower face that no longer sits with the head on the visual check, is Oliver's call.

## Out of scope

- The skin around the hole and a larger hole ([EX-25](../EX-25-a-larger-hole/README.md)).
- Smoothing for jitter and lag ([EX-16](../EX-16-smoothed-face-alignment/README.md)), beyond Step 2's arm 4.
- The crop's margin below the chin ([EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md): the chin is below the crop on every frame). It would change every latent too, but one change at a time.
- Pasting the crop back into the full frame ([EX-07](../EX-07-compositing-where-the-seam-sits/README.md)).
- Stage 2, whose z_lips targets would be computed again on the new crops.
- Fixed positions for other characters: here they are this character's mean.

## Done when

- [x] Step 1: the alignment's parameters and the five points' residuals against the opening on `obama_bench_test`, the held-out R², and the stable points chosen, recorded here.
- [ ] Step 2: arms 0 to 4, at a recorded commit, measured as above, with the visual check of arms 0, 1 and 2.
- [ ] Step 3 run or not, with the reason. If run: the re-prepared clips, the run at a recorded commit, its pick by DA-03's rule, measured against Union hole #1 and #2 with the gain sweep and the visual check.
- [ ] The outcome is recorded here: the alignment adopted (Oliver's decision) or the five-point fit kept.

## Progress

### 2026-12-11: Steps 1.1 and 1.2 read; Step 1.3 and Step 2 ready as one job

**The code.**
- `scripts/evaluation/alignment.py`: the re-alignment, Step 1.1-1.2 (`coupling`), Step 1.3 (`transforms`) and the edited frames of arms 1-4.
- `scripts/evaluation/leak_arms.py`: Step 2 here and EX-25's, one run per clip with any of the arms.
- `step2_job.sh` in this folder: the job.
- `FaceExtractor.extract` returns its five points (`keypoints`) beside the transform; preprocessing does not save them yet (Step 3).
- `metrics.seam_band_colours`: the seam ΔE per frame; `seam_colour` is its mean.
- Tests: `scripts/tests/test_leak_diagnostics.py`.

Each re-alignment is the least-squares similarity that puts a frame's points on their mean over `obama_bench_train`'s training split. The lip gap is the 106-point inner-lip gap over the outer eye corners' distance. Steps 1.1 and 1.2 come from the saved landmarks and blendshapes, on the laptop in 15 s:

`python -m flash_lips.scripts.evaluation.alignment coupling --train data/characters/obama_bench_train --clips data/characters/obama_bench_test data/characters/obama_bench_select`

**Step 1.1, the points.** The inner eye corners are 39 and 89: on the landmark chart (`scripts/tests/data/insightface_106_landmarks.json`) they are the innermost of each eye's ten points. They and the top of the bridge (72, 75, 81) are in `data/config.py` beside the outer corners (35, 93). All seven are kept (`LEAK_CONFIG.STABLE_POINTS`).
- After the fit, no point's row or column moves more than 0.34 px between the 5th and 95th percentile of `jawOpen` on the training split, and 0.31 px on the selection clip. On the test clip the largest is 0.75 px (75's column, r −0.34).
- So the correlations are not all about 0: on the test clip the inner corners' rows read −0.37 and −0.36 with `jawOpen`. But they are of moves under a pixel (0.19 and 0.26 px).
- Smaller sets, read the same way:

| Points | Largest move, `jawOpen` p5→p95: training split / selection / test | Scale: sd; r with `jawOpen`, test |
|---|---|---|
| all seven | 0.34 / 0.31 / 0.75 px | 1.8%; +0.51 |
| the four eye corners | 0.42 / 0.37 / 1.09 px | 1.9%; +0.52 |
| the eye corners and 72 | 0.36 / 0.36 / 0.92 px | 1.9%; +0.52 |
| the outer corners and the bridge | 0.42 / 0.32 / 0.66 px | 1.8%; +0.51 |
| the inner corners and the bridge | 0.75 / 0.53 / 1.06 px | 2.0%; +0.36 |

- All seven move least on the training split and the selection clip. The test clip is the reported one and is not used to choose.
- Whatever the set, the scale follows the opening about as much. The inner corners and the bridge alone span too little of the face to fix the scale: its sd rises to 2.5% on the training split and the selection clip, and its r falls (+0.20 and +0.29).

**Step 1.2, the coupling.** The first reading holds with the stable points:

| Reading | `obama_bench_test` (706) | `obama_bench_select` (1,488) | `obama_bench_train`, training split (5,688) |
|---|---|---|---|
| Distance between the eye centres: sd; r with `jawOpen` | 1.7 px (1.9%); −0.51 | 1.7 px (1.9%); −0.49 | 1.8 px (2.1%); −0.40 |
| Re-alignment scale: sd; r with `jawOpen`; r with the lip gap | 1.8%; **+0.51**; +0.52 | 1.8%; **+0.49**; +0.32 | 2.0%; **+0.41**; +0.34 |
| Its change from `jawOpen`'s 5th percentile to its 95th (fitted line) | +3.1% | +2.8% | +2.6% |
| Vertical shift of the crop centre: sd; r | 1.5 px; +0.21 | 1.6 px; +0.29 | 1.8 px; +0.16 |
| Horizontal shift: sd; r | 1.0 px; +0.07 | 1.2 px; +0.17 | 1.2 px; +0.11 |
| Angle: sd; r | 0.7°; −0.06 | 0.8°; −0.15 | 0.7°; −0.04 |
| `jawOpen` from the four parameters, fitted on the training split: R² (scale alone) | 0.24 (0.24) | 0.21 (0.21) | |

- The re-alignment on the eye contours gives the ticket's first reading again (test: scale sd 1.9%, r +0.52; held-out R² 0.25 from the four parameters, 0.25 from the scale). On the test clip the stable points move the scale's r by 0.005.
- Arm 1 warps each crop by exactly this re-alignment, so in its crops the scale no longer follows the opening: on the test clip its warp's scale has sd 1.8% (0.92-1.07) and r +0.52 with `jawOpen`. Arm 2's warp has sd 2.6% (0.91-1.09), r +0.36.
- Under both, no lip landmark leaves the hole on the test clip. The lowest lip row is 239.4 as stored, 239.7 under arm 1 and 242.7 under arm 2.

**How Step 1.3 and Step 2 run, where it differs from the plan above.**
- **One job for both tickets.** `step2_job.sh` runs `leak_arms` once per group of arms, one group per GPU. EX-24's arms run on all 698 frames of `obama_bench_test` and on all 1,485 of `obama_bench_select` (driven by the clip 742 frames later, as DA-03 scores it), so a reading that only the reported clip shows is not taken. The settings are DA-03's and EX-22's (`--face-landmarker`, `--amp --batch-size 4`). EX-25's swaps run on the test clip.
- **Step 1.3 runs inside arm 4,** on every stored frame of each clip. It needs InsightFace twice over the source video's kept frames: once to fit, once to cut the smoothed crops. `alignment.py transforms` runs it alone. Its report, `source_alignment.json`, holds:
  - `landmarks_check`: the 106-point landmarks against the stored ones (largest error, mean, frames over 0.5 px); `crop_check`: the crops' mean pixel difference;
  - `five_points`: each point's residual after the fit (mean, sd, r with `jawOpen`) and how often the fit rests on it, overall and by quartile of `jawOpen`. LMEDS scores a candidate by the median of the five residuals, the third smallest, so the fit rests on the three smallest;
  - `fit_scale_r_jaw_open`: the five-point fit's own scale against `jawOpen`, raw and smoothed; `realignment_scale`: the stable-point re-alignment's scale against `jawOpen` in the stored, the re-cut and the smoothed crops;
  - `jitter`: the sd of the frame-to-frame change of the fit's scale, angle and crop centre over consecutive source frames, raw and smoothed (for [EX-16](../EX-16-smoothed-face-alignment/README.md)).

  The transforms, five points and landmarks are saved beside it (`source_alignment.npz`). A stored frame in which InsightFace finds no face stops the arm; the other arms still run.
- **Arm 4 is one filter:** an exponential moving average, weight 0.3 on the new frame, of the transform's log scale, angle and the crop centre's position in the source frame. 0.3 lags about 2.3 frames, passes 82% of a 1 Hz head motion and 29% of a 5 Hz one. No One Euro filter. The average runs over the stored frames in order and carries on across a gap in the source frames.
- **The third moment** is ceil(0.5 × the driver's shift): 175 frames on the test clip (driver 349 later), 371 on the selection clip (742).
- **Arm 3** keeps the stored landmarks: its warp and the inverse cancel.
- **Every arm is scored twice:** against the driver, as EX-22's Step 3 did, and against the third moment's frames (`other_moment`). So arm 0's reading against the third moment is the floor that arm 2's is read against.
- **The leak block** (`leak`, FAN and MediaPipe) reads the output's opening against the stored crops' openings: at the edited frame, at the driver and at the third moment, with the standardised least-squares fits on driver and edited frame (and the third moment). Arms 1-4 change the edited frames, so this reads every arm against the same edited frame. `cross.mouth.opening_corr_edited` reads the arm's own frames, as DA-03's scoring does.
- **The seam split** (`seam_by_disagreement`): the seam ΔE per frame, inside and outside the hole's edge, averaged by quartile of the difference between the driver's FAN opening and the edited frame's (stored crops).
- **The geometry** (`geometry`): frames with a lip landmark outside the hole, the lowest lip row, and each warp's parameters against `jawOpen`.
- **For the visual check** the job saves each arm's output with the driver's audio (`<arm>/output.mkv`) and its edited frames (`edited.mkv`). The side-by-side comparison is not part of the job.

**The job.** Union hole #1, EMA epoch 29, read from `checkpoints/ex22-stage1-fixed/` under the trainer's data directory; one GPU per group, about 40 min on Trainer-3's four GPUs (the selection clip's groups are the longest, about 10 min per arm by DA-03's scoring time):

```
python -m scripts.deployment.ec2 job trainer-3 --name ex24-ex25-step2 --gpu 0,1,2,3 -- \
  bash '{code}/docs/tickets/experiments/tickets/EX-24-an-alignment-that-ignores-the-mouth/step2_job.sh' \
  '{out}' '{python}' '{data}' test-alignment test-swaps select-a select-b
```

It writes `<out>/test/<arm>.json` and `<out>/select/<arm>.json`, Step 1.3's `source_alignment.json` beside them, and a log per group.

**Reading the job.** Seed noise: r with the edited frame differs by 0.005-0.007 between Union hole #1 and #2.
- Arm 0 (`as_is`) should give r 0.189 (FAN) and 0.222 (MediaPipe) with the edited frame on the test clip (`cross.mouth.opening_corr_edited`, `cross.mouth_mediapipe.opening_corr_edited`). If not, the setting differs from DA-03's scoring.
- Arm 3 (`resampled`) first. If its `leak.*.r_edited` or `cross.sync.lse_c` moves from arm 0's beyond the floors, arms 1 and 2 are read against arm 3.
- Arm 1 (`aligned`): `leak.fan.r_edited`, `leak.mediapipe.r_edited` and `cross.mouth.opening_corr_edited` fall beyond seed noise if the scale carries the leak.
- Arm 2 (`other_alignment`): `other_moment.mouth.opening_corr` and `leak.fan.r_other_moment` rise above arm 0's if the output follows the geometry.
- Arm 4 (`smoothed`): the same readings as arm 1, beside `source_alignment.json`'s `jitter` and `fit_scale_r_jaw_open` (does the smoothed fit still follow `jawOpen`?).
- Step 1.3: `landmarks_check.max_error_px` under 0.5 means the re-cut is the stored one; `five_points.*.rests_on_by_jaw_open_quartile` shows whether the fit changes its points as the mouth opens.

### 2026-12-11: Step 1.3 and Step 2 read

**The job.** `ex24-ex25-step2` on Trainer-3's four GPUs, from `cfe4c10`, 02:44-03:06 UTC (22 min). The reports are in `output/ec2/trainer-3/ex24-ex25-step2/output/` (gitignored). The arms' videos stay on Trainer-3, in the job's `output/<clip>/<arm>/`.

**The check.** Arm 0 gives r 0.187 (FAN) and 0.223 (MediaPipe) with the edited frame on the test clip, against DA-03's 0.189 and 0.222. So the setting is DA-03's.

**Step 1.3.**
- **The re-cut is the stored crop.** Its landmarks are within 0.075 px of the stored ones on the test clip and 0.046 px on the selection clip; no frame is over 0.5 px.
- **The five-point fit rests on the mouth corners.** LMEDS rests on the three points with the smallest residuals:

| Point | Frames the fit rests on it: test (selection) | Its residual's r with `jawOpen`: test (selection) |
|---|---|---|
| left eye | 87% (87%) | +0.37 (+0.20) |
| right eye | 19% (30%) | +0.27 (+0.20) |
| nose tip | 23% (23%) | −0.09 (−0.02) |
| left mouth corner | 86% (89%) | +0.23 (+0.33) |
| right mouth corner | 85% (71%) | +0.23 (+0.35) |

  - In most frames, two of the three points the fit rests on are the mouth corners.
  - The fit's own scale reads r −0.44 with `jawOpen` on the test clip (selection −0.30).
- **Smoothing cuts the jitter but not the coupling** (for [EX-16](../EX-16-smoothed-face-alignment/README.md)). Arm 4's filter, on the test clip:
  - the frame-to-frame sd of the fit's scale falls from 1.21% to 0.42%, of its angle from 0.59° to 0.20°, and of the crop centre from 1.8-2.1 px to 1.0-1.3 px; the selection clip reads the same;
  - the stable-point re-alignment's scale still follows the opening: r +0.42 with `jawOpen` (stored crops +0.51); on the selection clip +0.47 (+0.49).

**Step 2.** Union hole #1, EMA epoch 29, cross-driven:
- "r edited" is the output's opening against the stored edited frame's (`leak.*.r_edited`), FAN / MediaPipe.
- "r 3rd" is the same against the frame 175 later (371 on the selection clip).
- Seed noise: 0.005-0.007 for r with the edited frame, 0.27 for cross Sync-C and 0.031 for the spread ratio.

`obama_bench_test` (698 frames, driver 349 later):

| Arm | r edited | r 3rd | r driver (FAN) | Cross Sync-C / Sync-D | Spread, FAN / MediaPipe | Seam ΔE in / out |
|---|---|---|---|---|---|---|
| 0. As is | 0.187 / 0.223 | −0.018 / −0.012 | 0.886 | 6.59 / 8.43 | 0.831 / 0.874 | 1.24 / 0.85 |
| 3. Resampled | 0.198 / 0.227 | −0.020 / −0.010 | 0.883 | 6.53 / 8.54 | 0.843 / 0.873 | 1.37 / 0.92 |
| 1. Aligned without the mouth | **0.109** / 0.198 | −0.005 / −0.004 | 0.881 | **6.85** / 8.19 | 0.841 / 0.885 | 1.25 / 0.87 |
| 2. Another moment's alignment | 0.090 / 0.192 | **0.062 / 0.037** | 0.865 | 6.38 / 8.69 | 0.850 / 0.881 | 1.26 / 0.90 |
| 4. Smoothed | 0.141 / 0.203 | 0.022 / 0.027 | 0.858 | 6.67 / 8.50 | 0.859 / 0.916 | 1.29 / 0.89 |

`obama_bench_select` (1,485 frames, driver 742 later):

| Arm | r edited | r 3rd | r driver (FAN) | Cross Sync-C / Sync-D | Spread, FAN / MediaPipe | Seam ΔE in / out |
|---|---|---|---|---|---|---|
| 0. As is | 0.147 / 0.125 | −0.061 / −0.044 | 0.857 | 6.33 / 8.80 | 0.825 / 0.878 | 2.95 / 1.58 |
| 3. Resampled | 0.142 / 0.133 | −0.063 / −0.044 | 0.864 | 6.29 / 8.84 | 0.826 / 0.872 | 3.19 / 1.66 |
| 1. Aligned without the mouth | **0.068** / 0.098 | −0.090 / −0.054 | 0.847 | **6.54** / 8.60 | 0.834 / 0.885 | 3.15 / 1.63 |
| 2. Another moment's alignment | 0.051 / 0.085 | −0.039 / −0.041 | 0.850 | 6.18 / 9.06 | 0.890 / 0.916 | 3.20 / 1.64 |
| 4. Smoothed | 0.092 / 0.095 | −0.065 / −0.033 | 0.820 | 6.41 / 8.70 | 0.882 / 0.903 | 3.27 / 1.63 |

- **Resampling alone (arm 3) moves little.**
  - FAN r with the edited frame: +0.011 on the test clip, −0.005 on the selection clip.
  - Cross Sync-C: −0.06 and −0.04.
  - Seam ΔE inside: +0.12 and +0.24 (the frames are resampled twice).
  - Arms 1 and 2 are read against it.
- **Aligned without the mouth (arm 1), the leak about halves and sync rises, on both clips.**
  - FAN r with the edited frame falls from 0.198 to 0.109 (test) and from 0.142 to 0.068 (selection). MediaPipe falls less: 0.227 → 0.198 and 0.133 → 0.098.
  - The other readings against the edited frame fall with it. On the test clip, blendshape r goes from 0.197 to 0.156, and width r from 0.317 to 0.228.
  - Cross Sync-C rises by 0.32 (test) and 0.25 (selection), and Sync-D falls. These are one model's outputs on two inputs, so the noise to read them against is the scoring's (0.02 for Sync-C), not the seeds'.
  - The spread and the seam do not change. The r with the driver falls by 0.017 on the selection clip.
- **With another moment's alignment (arm 2), the output follows that moment on the test clip.**
  - FAN r with the third moment goes from −0.020 to +0.062, MediaPipe from −0.010 to +0.037.
  - On the selection clip it rises only by 0.024 (FAN) and 0.003 (MediaPipe).
  - Its r with the edited frame falls as far as arm 1's, or further, and its Sync-C falls by 0.15 and 0.11.
- **Smoothing (arm 4) removes part of the leak and some of the sync.**
  - FAN r with the edited frame: 0.141 and 0.092.
  - r with the driver: 0.858 and 0.820, against 0.883 and 0.864 for arm 3.
- **The seam is flat against the disagreement.** By quartile of the difference between the driver's opening and the edited frame's, each arm's seam ΔE varies by under 0.1 (test) and 0.2 (selection). No arm's seam is worse where the two disagree most.

**What it means.**
- **By the reading rule above, Step 2 points to Step 3.** Arm 1 lowers the following of the edited frame far beyond the floors on both clips. Arm 2 makes the output follow the third moment on the test clip, though weakly on the selection clip.
- **The geometry is not the whole leak.** Arm 1 leaves FAN r 0.109 and 0.068. [EX-25](../EX-25-a-larger-hole/README.md)'s swaps, in the same job, place most of the rest in the band above the hole.
- **The limit stated under Step 2 holds.** This model never saw re-aligned crops, so a model trained on them (Step 3) may read the band above the hole more, or less.
- **Step 3 waits.** It is a Stage 1 run, and Oliver decides on more footage ([EX-27](../EX-27-stage-1-on-more-footage-of-the-same-character/README.md)) before the next training batch.
- **Still open: the visual check** of arms 0, 1 and 2, Oliver's. The video shows the driver, the edited frame and the three arms side by side, with the driver's audio: `output/ec2/trainer-3/ex24-ex25-visual/output/ex24_step2_arms.mp4` (gitignored; job `ex24-ex25-visual`, from `cfe4c10`).

### 2026-12-11: Step 3: the code and the data job

Oliver approved the Stage 1 run on the current footage (2026-12-11), so Step 3 does not wait for EX-27.

**The code.**
- `FaceExtractor(alignment=...)` (`scripts/preprocessing/face_extraction.py`), one of `FACE_ALIGNMENTS` in `scripts/data/config.py`:
  - `five_points`, the default: the five detector points onto the five-point template with `cv2.LMEDS`, as before;
  - `stable_points`: the 106-point landmarks `STABLE_LANDMARK_IDX` (35, 39, 89, 93, 72, 75, 81, the points Step 1.1 chose) onto `STABLE_LANDMARKS_NORMALIZED`, by least squares (Umeyama, no reflection), so every point counts in every frame.
  - An unknown alignment is refused, and so is `stable_points` with `allowed_modules` that leave out the 106-point landmarks.
- **The fixed positions** are in `data/config.py`: the seven points' mean over the training split of today's `obama_bench_train` (5,688 frames, split SHA-256 `7d724e5a…`, the one Union hole #1 trained on), as fractions of the crop. `python -m flash_lips.scripts.evaluation.alignment target --train data/characters/obama_bench_train` prints them; the recorded values are within 0.0001 px of its output, and a test checks them against the local copy.
- The least-squares fit moved from `evaluation/mouth_metrics.py` to `scripts/utils/geometry.py`, so the evaluation's re-alignment (`alignment.realignment`) and the crop use the same code.
- **Preprocessing** (`character_data_pipeline.py`, `prepare_character.py`):
  - `--alignment five_points|stable_points`; `metadata.json` records it as `face_alignment`. A character takes one alignment: appending a video cut another way, or saving metadata that says otherwise, is an error. A `metadata.json` without the field is read as `five_points`.
  - Each frame's transform (source pixels to crop pixels) and its five detector points (source pixels) are saved beside the landmarks: `landmarks/transforms.npy` (N, 2, 3) and `landmarks/keypoints.npy` (N, 5, 2). Validation checks their shapes when present and notes their absence (the characters prepared before have none). For EX-07's paste-back and EX-16.
  - `--same-frames-as DIR` prepares the frames of another character of the same videos again (below).
- Tests: `scripts/tests/test_face_alignment.py` (24): a known similarity recovered from synthetic landmarks, unchanged by the mouth corners' drop; the fit is the least-squares one of all seven points; the five-point default is still the least-median fit of the detector points, whatever the 106 points say; the refusals; the recorded positions against `obama_bench_train`; the transforms and five points saved per frame and appended per video; one alignment per character; the kept frames, the same-frames preparation end to end on a synthetic clip, and the named differences.

**How the frames, splits and reference pool are chosen, and how they are kept.**
- **Frames:** a kept frame (one in `frame_skip` at 25 fps) is written when InsightFace finds a face with a detection score of at least 0.8. The alignment does not enter. But the scores sit close to the threshold: on the laptop's GPU, the stored test clip's lowest score is 0.80010, and 53 of its 728 frames score within 0.01 of 0.8. A run on another GPU could gain or lose a frame. So `--same-frames-as` cuts only the frames the original kept (its `source_indices.npy`), whatever their score now; a kept frame without a face, or beyond the video's end, is an error.
- **Splits:** `segment_split` draws whole 5 s segments from each video's frame count with seed 42, so the same frames give the same splits. Checked on the laptop: from their frame counts it gives the stored splits of all three originals exactly.
- **Reference pool:** k-means on the training frames' landmarks in the crop, normalised by the eye distance but not by rotation. The landmarks change with the alignment, and so would the pool. So `--same-frames-as` takes the original's `reference_indices.txt` (and copies the new crops of those frames into `reference_pool/`).
- **Offsets:** `--same-frames-as` carries each video's recorded offset over as recorded: SyncNet's, with its statistics (train −6, test −6, select −3), not measured again.
- Then `prepare_character` compares the new character with the original: frame files, `source_indices.npy`, the three Stage 1 splits and `reference_indices.txt`. It exits 1 if any differs, and the job checks them again at the end (`preparation_differences`).

**The names:** `obama_bench_train_stable`, `obama_bench_select_stable`, `obama_bench_test_stable`. The suffix is the alignment's name (`stable_points`). The originals keep their names and are only read, so Union hole #1's data and every score of it stay as they are, and each new character sorts beside its original.

**The data job:** `step3_data_job.sh` in this folder. For test, select, then train:
- `prepare_character --alignment stable_points --same-frames-as {data}/characters/obama_bench_<clip>`, from `{data}/obama/benchmark/25fps/Obama_<clip>.mp4`;
- `extract_blendshapes` on the new crops;
- for the training character, `precompute_latents --editor-mask fixed`: the fixed region of its new training crops (Step 1 estimates 28.1% of the crop, rows 143-255) and the full and fixed-mask latents (no landmark-mask latents: the fixed-mask run does not read them);
- `prepare_character --validate-only`, and the same-frames check;
- then `alignment coupling` on the new characters and on the originals (Step 1.2's readings, for the record).

It checks every input before writing anything, and refuses to overwrite a `_stable` character. In `{out}` it leaves each new character's `metadata.json`, `landmarks/` and validation, the fixed region's record, and `coupling_stable.json` and `coupling_five_points.json`. Trainer-1 has all three videos and originals (DA-01, DA-03); on another host the job names what is missing. The run must train where the data is.

```
python -m scripts.deployment.ec2 job trainer-1 --name ex24-stable-data --gpu auto -- \
  bash '{code}/docs/tickets/experiments/tickets/EX-24-an-alignment-that-ignores-the-mouth/step3_data_job.sh' \
  '{out}' '{python}' '{data}'
```

**The run:** Union hole #1's recipe, with the new characters in place of the originals; the alignment is the only difference:

```
python -m scripts.deployment.ec2 train trainer-1 --run ex24-stable-align-s42 -- --config l40s run.character=obama_bench_train_stable training.editor_mask=fixed "training.sync_val_clip={data}/characters/obama_bench_test_stable" training.keep_ema_every_n_epochs=5
```

- The sync check reads the clip's source video from the path its `metadata.json` records: the host's `{data}/obama/benchmark/25fps/Obama_test.mp4`, where the job reads it.
- The pick (DA-03's rule) scores `--clip {data}/characters/obama_bench_select_stable --audio {data}/obama/benchmark/25fps/Obama_select.mp4`, and the report `obama_bench_test_stable` the same way. No `evaluation/` copy is needed on the host that prepared them.

**Checked on the laptop** (`obama_bench_test`, every one of the 728 frames of `Obama_test.mp4` through InsightFace on the laptop's GPU once, cut both ways; a scratch script, not committed; no preparation run):
- With the score threshold, InsightFace keeps exactly the stored 706 frames here. The five-point re-cut reproduces the stored landmarks within 0.07 px on 705 frames. Frame 198 is 4.3 px off: its 106-point landmarks are reproduced within 0.05 px, so the least-median fit settled on other points. The least-squares fit has no such ambiguity: its crop of frame 198 matches arm 1's, like every other frame (below).
- **The stable points after the fit:** each point's mean over the clip lies 0.11-0.44 px from its fixed position. In single frames they are 0.88 px off (RMS) and 3.3 px at most: least squares cannot place seven points of a moving face exactly.
- **The stable crops have arm 1's geometry:** their landmarks lie within 0.12 px (mean 0.013 px) of Step 2's arm 1, the stored crops re-aligned. So the new crops are arm 1's, cut once from the source instead of resampled.
- **The scale no longer follows the opening:**

| `obama_bench_test`, 706 frames | Five-point crops (stored) | Stable-point crops |
|---|---|---|
| Distance between the eye centres: sd; r with `jawOpen` | 1.71 px; −0.51 | 0.19 px; −0.28 |
| Its change from `jawOpen`'s 5th percentile to its 95th (fitted line) | −2.88 px | −0.17 px |
| Eye-contour re-alignment (the first reading's), scale: sd; r with `jawOpen` | 1.94%; +0.52 | 0.28%; +0.23 |
| Its change from `jawOpen`'s 5th to 95th percentile | +3.3% | +0.21% |
| Frames 13 (`jawOpen` 0.002) and 505 (0.49): eye centres apart | 91.0 and 84.4 px | 89.3 and 88.9 px |
| The lowest lip landmark's row; sd of the lips' centre row | 239.4; 1.7 px | 239.7; 3.2 px |

  - What remains is a fifteenth of the five-point crops' change in the eyes' spacing, in a reading that includes the eyelids.
  - The lips stay inside the fixed region (rows 146-255). The mouth moves more in the crop, as Step 1 expected (3.3 px).
  - The scale of the stable fit against the five-point fit reads r +0.51 with `jawOpen`: the part the five-point fit added.

**What is open.**
- The data job and the run, both from a committed revision recorded here; then the pick by DA-03's rule on `obama_bench_select_stable`, the report on `obama_bench_test_stable` against Union hole #1 and #2, the gain sweep and the visual check, as planned above.
- **The shortcut (re-warping the stored crops) was considered and not taken.**
  - The full preparation costs one GPU for about half an hour.
  - It resamples once. Resampling twice moved the seam ΔE inside the hole by +0.12 and +0.24 in Step 2's arm 3. The re-warp would also replicate up to about 3 px of border at the crop's edges.
  - It is the crop the product's `FaceExtractor` cuts live.
  - It saves the transforms and five points that EX-07 and EX-16 need.
  - The laptop check above shows the two paths differ only in that resampling: their geometry agrees within 0.12 px.
- Whether the training and selection clips reproduce their frames on the trainer's GPU is checked by the job, not here. With `--same-frames-as` a score that moves across 0.8 cannot change them; a kept frame with no face at all would stop the job.
- The new characters' transforms are saved; the originals have none. The paste-back (EX-07) of Union hole #1's outputs would need the five-point transforms cut again (`alignment.py transforms`, Step 1.3's).

### 2026-12-12: the data job ran; the run started

**The data job.** `ex24-stable-data` on Trainer-1, from `297927e`, 03:16 to 03:25 UTC, exit code 0. Records: `output/ec2/trainer-1/ex24-stable-data/output/` (gitignored).
- `obama_bench_test_stable`, `obama_bench_select_stable` and `obama_bench_train_stable` were prepared, validated, and checked against their originals. Each has the same frames, Stage 1 splits and reference pool.
- **The fixed region** of the new training crops: 28.0% of the crop, rows 143-255, columns 32-223, from 5,688 training frames (Step 1 estimated 28.1%, rows 143-255). Region SHA-256 `01e6d074…`; the training split's is `7d724e5a…`, the original's.
- **The coupling** (Step 1.2's readings), five-point crops against stable-point crops:

| Clip | Frames | Eye centres apart: sd | Its r with `jawOpen` | Its change from `jawOpen`'s 5th to 95th percentile | Eye-contour scale: sd; r with `jawOpen` |
|---|---|---|---|---|---|
| Training | 5,688 | 1.84 → 0.21 px | −0.40 → −0.12 | −2.37 → −0.08 px | 2.05% → 0.30%; +0.42 → +0.18 |
| Test | 706 | 1.71 → 0.19 px | −0.51 → −0.26 | −2.88 → −0.16 px | 1.94% → 0.28%; +0.52 → +0.21 |
| Selection | 1,488 | 1.67 → 0.20 px | −0.49 → −0.16 | −2.58 → −0.10 px | 1.86% → 0.31%; +0.50 → +0.14 |

  The test clip's reproduce the laptop check above within 0.02.

**The run.** `ex24-stable-align-s42` on Trainer-1, from `297927e`, since 03:28 UTC, about 10 h, with the command above. Then the pick by DA-03's rule on `obama_bench_select_stable` and the report on `obama_bench_test_stable`, as planned.

### 2026-12-12: the run trained and picked on the selection clip

**The run.** `ex24-stable-align-s42` on Trainer-1, from `297927e`, 03:28 to 13:33 UTC, 100 epochs, exit code 0. Its log reads `Editor mask: fixed (28.0% of the 256x256 crop)`. Log and metrics: `output/ec2/trainer-1/ex24-stable-align-s42/` (gitignored); the checkpoints stay on Trainer-1.

**Scoring.** Job `da03-score-t1-ex24` on Trainer-1, from `598f133`, 13:35 to 15:53 UTC: the 26 kept checkpoints on `obama_bench_select_stable` with `Obama_select.mp4` and the pool of `obama_bench_train_stable`, as DA-03 scores every run. The epoch-4 EMA model is left out, as in every run (lip ΔE 14.3: degenerate). Reports: `output/evaluation/da03/scores_ex24-stable-align-s42{,-no4}.json` (gitignored).

**The pick needs another clip's thresholds.** DA-03's tie thresholds come from the validity matrix of `obama_bench_select`; `obama_bench_select_stable` has none. It holds the same 1485 frames, cut another way, so `pick.py --thresholds-for obama_bench_select_stable` (`6ccef30`) ranks its reports with `obama_bench_select`'s thresholds and says so in the report. Without the option the check still refuses a report of another clip.

**DA-03's rule picks `ema_best`,** the EMA weights of the 26th epoch, the lowest EMA validation loss (final 2.31 of 25). EMA epoch 24 is second (2.45) and EMA epoch 29 third (3.03). Pick: `output/evaluation/da03/pick_ex24.md` (gitignored).

**It stays off the pooled leaderboard.** The leaderboard ranks every run on `obama_bench_select`'s images; this run is scored on other images of the same frames. Ranked together, a difference in the crop would count as a difference between models. The comparison below keeps to readings that do not depend on where the face sits in the crop.

**The readings,** cross-driven on each run's own selection clip unless marked. The two Union hole seeds' picks show the seed noise:

| Reading | Union hole #1, EMA 29 | Union hole #2, EMA 34 | Raised hole, EMA 39 | Aligned on stable points, EMA best | Aligned on stable points, EMA 24 |
|---|---|---|---|---|---|
| The clip's real frames, Sync-C (no model) | 7.95 | 7.95 | 7.95 | 8.04 | 8.04 |
| Sync-C / Sync-D | 6.35 / 8.77 | 6.36 / 8.74 | 6.58 / 8.64 | **7.01 / 8.35** | **6.97 / 8.41** |
| Opening r with the driver | 0.857 | 0.850 | 0.880 | 0.869 | 0.866 |
| Spread ratio | 0.824 | 0.801 | 0.830 | **0.906** | **0.902** |
| Opening r with the edited frame, FAN (the leak) | 0.150 | 0.148 | 0.077 | **0.035** | **0.039** |
| Opening r with the edited frame, MediaPipe | 0.124 | 0.104 | **0.055** | 0.077 | 0.083 |
| Area ratio | 0.996 | 0.971 | 0.950 | 0.997 | 1.006 |
| Teeth ratio | 0.616 | 0.611 | 0.646 | 0.626 | 0.614 |
| Lip ΔE | 3.59 | 3.79 | 4.04 | 3.79 | 3.77 |
| Seam ΔE inside / outside, at each run's own edge | 2.95 / 1.58 | 2.96 / 1.58 | 3.30 / 1.74 | 3.08 / 1.69 | 3.10 / 1.70 |
| Self PSNR / PSNR in the mouth box / LPIPS (other images) | 30.64 / 27.41 / 0.0485 | 30.68 / 27.49 / 0.0478 | 30.16 / 27.09 / 0.0536 | 30.76 / 27.27 / 0.0493 | 30.75 / 27.23 / 0.0493 |

- **Sync and range rise more than with any run so far.** Over Union hole #1, cross Sync-C rises by 0.66 and the spread ratio by 0.08. The two seeds differ by 0.01 and 0.023 on this clip (0.27 and 0.031 on the test clip). On the clip's real frames the new crop reads only 0.09 higher, so the crop's images alone do not explain it.
- **The leak falls on both readers, by different amounts.** FAN's falls from 0.150 to 0.035, lower than Raised hole's. MediaPipe's falls from 0.124 to 0.077, which is not as low as Raised hole's 0.055. Step 2 read the same split on the untrained model: the crop's scale carries part of the leak, and the skin around the hole the rest (EX-25).
- **No cost to see on this clip.** The area and lip colour are within the seeds' difference, and the seam is 0.13 higher inside. PSNR and LPIPS are of other images, so they do not compare exactly; they are within 0.15 dB and 0.001 of Union hole #1.
- **The two changes are independent.** This run keeps Union hole #1's hole on the new crop; Raised hole keeps the old crop. Here the crop moves sync and range most, and the hole moves the MediaPipe leak most. Whether they add up needs a run with both.

**Next.** The test clip, below.

### 2026-12-12: the run on the test clip

**The job.** `ex24-stable-follow` on Trainer-1, from `598f133`, 16:13 to 16:45 UTC. A first launch (`ex24-follow`, 16:12) ended at once: its script's arguments were one place off. Outputs: `output/ec2/trainer-1/ex24-stable-follow/output/ex24-stable-align-s42/` (gitignored). They hold `test_ema_best.json` and `test_ema_epoch024.json` with their renders, `gain_ema_best.json` and `sync_check.json`.

**All 698 frames, cross-driven unless marked self,** each model on its own crops of `Obama_test.mp4`'s frames: `obama_bench_test` for Union hole #1 (from `ex22-pick-test`, DA-03) and Raised hole (EX-25), `obama_bench_test_stable` for this run. EX-22's seed noise: Sync-C 0.27, spread ratio 0.031, r with the edited frame 0.005-0.007.

| Reading | Union hole #1, EMA 29 | Raised hole, EMA 39 | Aligned on stable points, EMA best | Aligned on stable points, EMA 24 |
|---|---|---|---|---|
| The clip's real frames, Sync-C (no model) | 8.39 | 8.38 | 8.28 | 8.28 |
| Sync-C / Sync-D | 6.59 / 8.48 | 7.05 / 8.02 | **7.41 / 7.69** | **7.37 / 7.76** |
| Spread ratio, FAN / MediaPipe | 0.830 / 0.874 | 0.844 / 0.870 | **0.942 / 0.902** | **0.932 / 0.889** |
| Opening r with the driver | 0.886 | 0.901 | 0.910 | 0.909 |
| Opening r with the edited frame, FAN / MediaPipe (the leak) | 0.189 / 0.222 | 0.136 / **0.164** | **0.099** / 0.183 | **0.104** / 0.179 |
| Blendshapes' mean r with the edited frame | 0.190 | **0.063** | 0.104 | 0.104 |
| Area ratio | 0.965 | 0.943 | 0.966 | 0.980 |
| Lip ΔE | 1.56 | 1.66 | 1.57 | 1.59 |
| Teeth ratio | 0.721 | 0.794 | 0.820 | 0.798 |
| Seam ΔE inside / outside, at each run's own edge | 1.24 / 0.85 | 1.10 / 0.99 | 1.14 / 0.82 | 1.15 / 0.83 |
| Self PSNR / PSNR in the mouth box / LPIPS (other images) | 32.53 / 31.02 / 0.0288 | 32.42 / 30.74 / 0.0306 | 32.78 / 30.90 / 0.0294 | 32.70 / 30.84 / 0.0296 |

- **Sync rises by 0.82,** three times the seed noise, although the clip's real frames read 0.11 lower on the new crop. Sync-D falls by 0.79. It is the highest cross Sync-C of any model on this clip.
- **The range opens:** the spread ratio rises by 0.11 (FAN, 3.6 times the seed noise) and 0.03 (MediaPipe). The teeth ratio rises from 0.721 to 0.820.
- **The leak falls by half on FAN** (0.189 to 0.099), as Step 2 predicted for the untrained model. MediaPipe's reading falls less (0.222 to 0.183), and the blendshapes' to 0.104. On both of those Raised hole is lower. As on the selection clip, the crop carries the part of the leak that FAN reads, and the skin around the hole carries the part MediaPipe and the blendshapes read.
- **No cost.** Lip colour and area are as Union hole #1's, and the seam is better on both sides. Self-driven PSNR and LPIPS are within 0.25 dB and 0.001, on other images.

**The gain sweep** (EX-09's, z_lips, the sync check on all 698 frames with the pool's reference). Sync-C / spread ratio / r with the edited frame:

| z_lips gain | ×1 | ×1.25 | ×1.5 | ×2 |
|---|---|---|---|---|
| Union hole #1, EMA 29 | 6.66 / 0.825 / 0.191 | 6.86 / 0.892 / 0.180 | 7.01 / 0.938 / 0.162 | 7.23 / 0.989 / 0.148 |
| Raised hole, EMA 39 | 7.07 / 0.840 / 0.144 | 7.28 / 0.913 / 0.123 | 7.40 / 0.974 / 0.111 | 7.50 / 1.052 / 0.104 |
| Aligned on stable points, EMA best | **7.31 / 0.928 / 0.097** | 7.41 / 1.000 / 0.083 | 7.48 / 1.051 / 0.073 | 7.52 / 1.122 / 0.065 |

- **The best gain moves toward 1,** the gain test's sign of a fix that works (EX-09). Without a gain, this model has more sync than Union hole #1 at ×1.5 and a leak half of Union hole #1's at ×2. Its spread reaches the driver's (1.000) at ×1.25.
- The gain adds less than before: ×2 adds 0.21 Sync-C, against 0.57 for Union hole #1 and 0.43 for Raised hole.

**Against the decision rule** (How to measure): the leak falls beyond seed noise, and sync, range and the seam improve. The visual check is what is left.

**For the eye:** `output/evaluation/ex24/ex24_stable_vs_fixed1_cross.mp4` (gitignored, 84 s). It shows the driver, Union hole #1, EMA 29 and this run's EMA best side by side, each 2×. The whole clip plays at normal speed with the driver's audio, then again at half speed without sound. Each model is shown on its own crop. EX-26's compare tool takes one clip for all panels and checks every render against it, so it cannot show two crops; a scratch script made this one. A still: `ex24_stable_vs_fixed1_frame194.png`.

**The second seed,** as the plan has it for a run that wins: `ex24-stable-align-s43` (Aligned on stable points #2) on Trainer-1, from `598f133`, since 16:53 UTC, about 10 h. It uses the command above with `run.seed=43`. No training code changed between `297927e` and `598f133`.

**What it means beyond this ticket:**
- **The crop rework (EX-29) can take the alignment.** EX-29 prepares every clip again anyway; whether its two framings are fitted on the stable points or the five points is a choice made at that time, at no extra cost. Oliver's call, after the visual check.
- **The alignment and the hole are separate changes,** and each lowers a different part of the leak. A run with both, the stable-point crops and EX-25's adopted hole, would show whether they add up.

### 2026-12-12: adopted

**Decided by Oliver:** the stable-point alignment is adopted ("it seems to outperform"), and the crop rework ([EX-29](../EX-29-a-crop-with-room-below-the-chin/README.md)) fits its two new crops on these points. The second seed's result is reported when it lands.

**What it does not fix: the head's turn.** The alignment is a similarity transform (shift, in-plane rotation, one scale), fitted on the eye corners and the nose bridge's top. It holds the face's scale far steadier than the five-point fit, but a turn of the head (yaw) is a rotation out of the image plane, which no similarity transform undoes. Over the 5,688 training frames (Trainer-1, the same frames in both preparations):

| Over the training frames | Five-point crops | Stable-point crops |
|---|---|---|
| Eye-corner distance, sd | 2.57 px | 0.47 px |
| Face outline's width, sd | 4.4 px | 2.6 px |
| Outline's horizontal centre: median, sd, 1st-99th percentile | 119.9, 5.3, 109.1-134.9 | 120.2, 4.8, 110.2-132.9 |
| The turn (the nose's base right of the outline's centre): median, sd | 9.6, 7.2 px | 9.6, 7.3 px |
| Oliver's lower-head hole from row 130, mirrored, covering every frame | 42.4% of the crop | 40.2% |

The turn stays, and the outline's centre follows it (r −0.99). Its constant part, a median 9.6 px, is the placement EX-29 fixes. What varies with the turn (sd about 5 px) is left to the hole's shape ([EX-28](../EX-28-the-hole-s-shape/README.md)). V (computed)

### 2026-12-13: the second seed, picked on the selection clip

**The run.** `ex24-stable-align-s43` (Aligned on stable points #2) on Trainer-1, from `598f133`, 2026-12-12 16:53 to 2026-12-13 02:54 UTC, 100 epochs, exit code 0. It is the first seed's command with `run.seed=43`. Log and metrics: `output/ec2/trainer-1/ex24-stable-align-s43/` (gitignored).

**Scoring.** Job `da03-score-t1-ex24-s43` on Trainer-1, from `805f564`, 02:55 to 05:13 UTC, as for the first seed: the 26 kept checkpoints on `obama_bench_select_stable`. The epoch-4 EMA model is left out (lip ΔE 14.2). Reports: `output/evaluation/da03/scores_ex24-stable-align-s43{,-no4}.json` (gitignored).

**DA-03's rule picks EMA epoch 29** (final 3.17 of 25), ranked with `--thresholds-for obama_bench_select_stable` as the first seed was. EMA epoch 24 is second (3.62) and EMA epoch 44 third (3.67); `ema_best` is fifth (3.89). Pick: `output/evaluation/da03/pick_ex24_s43.md` (gitignored).

**The readings,** cross-driven on each run's own selection clip unless marked:

| Reading | Union hole #1, EMA 29 | Union hole #2, EMA 34 | Aligned on stable points, EMA best | Aligned on stable points #2, EMA 29 | Aligned on stable points #2, EMA 24 |
|---|---|---|---|---|---|
| The clip's real frames, Sync-C (no model) | 7.95 | 7.95 | 8.04 | 8.04 | 8.04 |
| Sync-C / Sync-D | 6.35 / 8.77 | 6.36 / 8.74 | **7.01 / 8.35** | **7.02 / 8.39** | **6.99 / 8.43** |
| Opening r with the driver | 0.857 | 0.850 | 0.869 | 0.869 | 0.867 |
| Spread ratio | 0.824 | 0.801 | **0.906** | **0.904** | **0.901** |
| Opening r with the edited frame, FAN (the leak) | 0.150 | 0.148 | **0.035** | **0.034** | **0.041** |
| Opening r with the edited frame, MediaPipe | 0.124 | 0.104 | 0.077 | 0.065 | 0.065 |
| Area ratio | 0.996 | 0.971 | 0.997 | 0.997 | 0.993 |
| Teeth ratio | 0.616 | 0.611 | 0.626 | 0.640 | 0.580 |
| Lip ΔE | 3.59 | 3.79 | 3.79 | 3.64 | 3.63 |
| Seam ΔE inside / outside, at each run's own edge | 2.95 / 1.58 | 2.96 / 1.58 | 3.08 / 1.69 | 2.98 / 1.61 | 3.03 / 1.63 |
| Self PSNR / PSNR in the mouth box / LPIPS (other images) | 30.64 / 27.41 / 0.0485 | 30.68 / 27.49 / 0.0478 | 30.76 / 27.27 / 0.0493 | 30.82 / 27.44 / 0.0491 | 30.70 / 27.19 / 0.0497 |

- **The second seed repeats the first.** Its picks' Sync-C differ by 0.01, the spread ratio by 0.002 and the FAN leak by 0.001. The two Union hole seeds differ by 0.01, 0.023 and 0.002 on this clip. So the gain over Union hole #1 (Sync-C +0.67, spread ratio +0.08, FAN leak 0.150 to 0.034) holds on both seeds.
- **MediaPipe's leak** reads 0.065 on this seed against 0.077 on the first, still above Raised hole's 0.055.
- **No cost:** lip colour and the seam are a little better than the first seed's (lip ΔE 3.64 against 3.79; the seam 0.10 lower inside).

**Next.** Its test-clip report, as the first seed's: `follow_stable.sh` with EMA epochs 29 and 24 on `obama_bench_test_stable` with videos, the sync check on every kept EMA checkpoint and EX-09's gain sweep on EMA epoch 29. Job `ex24-stable-follow-s43` on Trainer-1, from `805f564`, chained after DA-04's scoring there (`da04-score-t1`, since 05:15 UTC).

### 2026-12-13: the second seed on the test clip

**The job.** `ex24-stable-follow-s43` on Trainer-1, from `805f564`, 10:24 to 10:57 UTC. A first launch failed at once: the chain gave the script no placeholder for `$0`, so its arguments were one place off. Outputs: `output/ec2/trainer-1/ex24-stable-follow-s43/output/ex24-stable-align-s43/` (gitignored): `test_ema_epoch029.json` and `test_ema_epoch024.json` with their renders, `gain_ema_epoch029.json` and `sync_check.json`.

**All 698 frames, cross-driven unless marked self,** each model on its own crops of `Obama_test.mp4`'s frames, as for the first seed. EX-22's seed noise: Sync-C 0.27, spread ratio 0.031, r with the edited frame 0.005-0.007.

| Reading | Union hole #1, EMA 29 | Aligned on stable points, EMA best | Aligned on stable points, EMA 24 | Aligned on stable points #2, EMA 29 (pick) | Aligned on stable points #2, EMA 24 |
|---|---|---|---|---|---|
| The clip's real frames, Sync-C (no model) | 8.39 | 8.28 | 8.28 | 8.28 | 8.28 |
| Sync-C / Sync-D | 6.59 / 8.48 | **7.41 / 7.69** | **7.37 / 7.76** | **7.29 / 7.84** | **7.32 / 7.85** |
| Spread ratio, FAN / MediaPipe | 0.830 / 0.874 | **0.942 / 0.902** | **0.932 / 0.889** | **0.912 / 0.882** | **0.915 / 0.890** |
| Opening r with the driver | 0.886 | 0.910 | 0.909 | 0.915 | 0.908 |
| Opening r with the edited frame, FAN / MediaPipe (the leak) | 0.189 / 0.222 | 0.099 / 0.183 | 0.104 / 0.179 | **0.081** / 0.178 | **0.074** / 0.171 |
| Blendshapes' mean r with the edited frame | 0.190 | 0.104 | 0.104 | 0.104 | 0.100 |
| Area ratio | 0.965 | 0.966 | 0.980 | 0.957 | 0.959 |
| Lip ΔE | 1.56 | 1.57 | 1.59 | 1.63 | 1.63 |
| Teeth ratio | 0.721 | 0.820 | 0.798 | 0.806 | 0.746 |
| Seam ΔE inside / outside, at each run's own edge | 1.24 / 0.85 | 1.14 / 0.82 | 1.15 / 0.83 | **1.06 / 0.74** | 1.08 / 0.74 |
| Self PSNR / PSNR in the mouth box / LPIPS (other images) | 32.53 / 31.02 / 0.0288 | 32.78 / 30.90 / 0.0294 | 32.70 / 30.84 / 0.0296 | 32.68 / 30.98 / 0.0294 | 32.61 / 30.81 / 0.0298 |

- **The second seed repeats the first within seed noise.** Its pick reads Sync-C 7.29 against 7.41 (0.12 apart, noise 0.27), and the spread ratio 0.912 against 0.942 (0.030 apart, noise 0.031). Its FAN leak is lower (0.081 against 0.099), and its seam lower on both sides.
- **The gain over Union hole #1 holds on both seeds:** Sync-C +0.70 to +0.82, spread ratio +0.08 to +0.11, the FAN leak 0.189 down to 0.081-0.099, at the same lip colour (1.57-1.63 against 1.56).
- MediaPipe's leak and the blendshapes' are as the first seed's (0.178 and 0.104).

**The gain sweep** (EX-09's, z_lips, the sync check on all 698 frames with the pool's reference). Sync-C / spread ratio / r with the edited frame:

| z_lips gain | ×1 | ×1.25 | ×1.5 | ×2 |
|---|---|---|---|---|
| Aligned on stable points, EMA best | 7.31 / 0.928 / 0.097 | 7.41 / 1.000 / 0.083 | 7.48 / 1.051 / 0.073 | 7.52 / 1.122 / 0.065 |
| Aligned on stable points #2, EMA 29 | 7.31 / 0.910 / 0.079 | 7.43 / 0.988 / 0.070 | 7.53 / 1.041 / 0.063 | 7.54 / 1.122 / 0.060 |

- Both seeds give the same curve: ×2 adds 0.21-0.23 Sync-C (0.57 for Union hole #1), and the spread reaches the driver's between ×1.25 and ×1.5.
