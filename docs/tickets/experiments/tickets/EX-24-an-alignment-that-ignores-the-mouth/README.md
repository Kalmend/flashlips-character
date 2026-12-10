# EX-24: An alignment that ignores the mouth: the crop's scale follows the edited frame's opening

| | |
|---|---|
| **Type** | Experiment (a measurement and an inference-only diagnostic, then a preprocessing change and a Stage 1 run) |
| **Category** | Lips representation and expressiveness |
| **Source** | The fixed mask ([EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md)): the edited frame's remaining share (Step 3) and the suspect it names under Out of scope; [COHESION.md](../../../research/COHESION.md) §1.4 (the crop aligned on the mouth corners; MuseTalk's model "can easily infer the general lip shape … from the relative position of the nose" without its random crop margin); a check of the saved landmarks (2026-12-11, below); Oliver (2026-12-11): minimise the leak, and weigh what removing it costs |
| **Depends on** | The harness ([EX-01](../EX-01-an-evaluation-harness/README.md)), the fixed mask ([EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md)), the selection clip and its rule ([DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md)) |
| **Related** | A larger hole ([EX-25](../EX-25-a-larger-hole/README.md): the other suspect; its swap diagnostic pairs with Step 2 here), smoothed face alignment ([EX-16](../EX-16-smoothed-face-alignment/README.md): the same code, another question; below), compositing ([EX-07](../EX-07-compositing-where-the-seam-sits/README.md): the paste-back needs the same transforms), the gain test ([EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md): every training fix gets it), the seamless face ([EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md): the visible face holds the edited frame's opening), the richer mouth metrics ([EX-23](../EX-23-the-mouth-against-the-drivers-by-more-than-its-opening/README.md): the readings against the edited frame) |
| **Baseline** | Fixed mask #1, EMA epoch 29 (`runs/ex22-stage1-fixed`, `visual_editor_ema_epoch029.pt` and `lips_encoder_ema_epoch029.pt`, on Trainer-2); code `dev` @ `5f267ea` |
| **Estimate** | 1 day for steps 1 and 2 (no training); then 2 days and a Stage 1 run (about 10 h) for step 3 |
| **Status** | Proposed (2026-12-11) |

## Motivation

**What is left of the leak.** Cross-driven, the output's mouth should follow the driver's and not the edited frame's. With the fixed mask it still follows the edited frame: on `obama_bench_test` the output's opening correlates with the edited frame's at r 0.17-0.19 (FAN) and 0.22 (MediaPipe), where the driver's own correlation with the edited frame is 0.004 (EX-22, Step 3 and the pick). The landmark mask gave 0.28-0.34 and 0.55-0.60. The editor gets three inputs (`scripts/evaluation/stage1.py:255-260`): the edited frame with the fixed region zeroed, a frame of the reference pool drawn without regard to the edited frame, and z_lips from the driver. So whatever of the edited frame's mouth reaches the output comes through the pixels outside the hole. Two things there can carry it: where the face sits in the crop (this ticket), and the skin around the hole, which moves with the mouth (the cheeks and the folds beside the nose, [EX-25](../EX-25-a-larger-hole/README.md)).

**The information is there.** Blanked reference 50% (`ex19-v1-p050-s42`), read with the edited frame itself as the reference (the frame with its hole zeroed), follows the edited frame at r 0.59-0.66 from epoch 15 on ([EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md), "the 0.5 arm ended"). Neither its reference nor the fixed hole's outline shows the edited frame's mouth, so a model taught to read the visible face reads the opening from it at r 0.6. Fixed mask #1's EMA best-sync model, which trains on self-reconstruction alone, follows the edited frame at 0.16 read the same way.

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

Fixed mask #1, EMA epoch 29, cross-driven by the clip 349 frames later, as EX-22's Step 3 scored it. The driver, and so z_lips, is always the original clip's; only the edited frames change. All 698 frames of `obama_bench_test`, with `obama_bench_train`'s reference pool.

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
- **Data.** `obama_bench_train`, `obama_bench_select` and `obama_bench_test` prepared again, under new names so that Fixed mask #1's data stays:
  - from the same source videos, with the recorded audio-video offsets;
  - the same frames (`source_indices.npy` identical), the same splits and the same reference pool indices;
  - blendshapes extracted again from the new crops;
  - the fixed region of the new training crops (estimated above: 28.1%), and the full and fixed-mask latents.
- **The run.** Fixed mask #1's recipe (`l40s.yaml`, seed 42, 100 epochs, `training.keep_ema_every_n_epochs=5`, `training.editor_mask=fixed`) on the new crops; the alignment is the only difference. The checkpoint is picked by DA-03's rule on the re-aligned selection clip and reported on the re-aligned test clip, against Fixed mask #1 and #2 (seed noise). A second seed if it wins.
- **A shortcut,** if preparing the clips again is slow: re-warp the stored crops as in Step 2 instead of cutting them again from the videos. The frames are the same by construction and InsightFace is not needed. The cost is a second interpolation (slightly softer frames) and up to about 3 px of replicated border at the crop's edges.
- **An alternative: blur the cue instead of removing it.** MuseTalk randomises its crop margin in training for the same reason (COHESION §1.4). A random similarity per sample (scale about ±3%, shift about ±2 px) would decouple the scale from the mouth without preparing the data again. But, like EX-22's jitter, it cannot use the pre-computed latents: one more VAE encode per sample, about 8-11% of a T4 step. It keeps the jitter and the mouth-fitted paste-back, so it is the second choice.
- **The comparison is across crops.** Each model is scored on its own crops of the same frames. Sync, the opening's readings and the seam compare. PSNR and LPIPS self-driven are read on slightly different images.

## How it relates to EX-16 (smoothed face alignment)

- **The same code and the same cost.** Both change `FaceExtractor`'s per-frame fit, both need the transforms saved, and both, once trained, mean preparing every clip again and encoding every latent again.
- **Different questions and measures.** EX-16 asks whether the crop shakes from frame to frame and whether smoothing lags head turns; it measures jitter and lag, and can be tried at inference first. This ticket asks what the fit follows, and measures the leak.
- **Neither does the other's job.** Smoothing cannot remove a move that is as fast as speech without lagging real head motion; choosing the points removes it at every speed, but leaves the jitter of the remaining points to smoothing.
- **So they stay separate.** EX-24 takes smoothing as one arm of Step 2, for the leak only. EX-16 keeps its jitter and lag, and can reuse Step 1.1's transforms. If both go to training, the data is prepared once with both settings, after each has shown its effect at inference: one preparation and one Stage 1 run instead of two, and both tickets record that that run cannot separate them.

## How to measure

EX-01 on all 698 frames of `obama_bench_test`, cross-driven by the clip 349 frames later (self-driven too in Step 3), with `--face-landmarker`, read against EX-21's floors and EX-22's seed noise (cross Sync-C 0.27, spread ratio 0.031; r with the edited frame differs by 0.005-0.007 between Fixed mask #1 and #2):

- **The leak:** the correlation of the output's opening with the edited frame's (FAN and MediaPipe), the least-squares fit on driver and edited frame (EX-02 Step 3), and EX-23's other readings against the edited frame (`_edited`: blendshapes, width, contour).
- **Sync:** cross-driven Sync-C and Sync-D, and the opening's correlation with the driver.
- **The range:** cross-driven spread ratio (FAN and MediaPipe) and peaks. In Step 3, [EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md)'s gain sweep (z_lips ×1.25, ×1.5, ×2): a fix that works moves the best gain toward 1. The gain also lowers the leak (r with the edited frame 0.16 → 0.11-0.13 at ×2), so a fix is read against what the gain gives at inference for free.
- **The seam and the face around it:** EX-01's seam ΔE inside and outside the hole's edge, and both split by how much the driver's and the edited frame's openings differ (quartiles of the difference). Where the two disagree most, the leak matters most, and so would any mismatch it was hiding. `seam_colour` computes the ΔE per frame but returns the means (`scripts/evaluation/metrics.py:333-335`), so the split needs it to return the per-frame values as well.
- **Self-driven image fidelity** (Step 3): PSNR, SSIM, LPIPS over the whole crop and in the mouth box.
- **The visual check.** The cross-driven outputs beside the driver and the edited frame, with the driver's audio, as in EX-09's second comparison: Step 2's arms 0, 1 and 2, and in Step 3 the trained model against Fixed mask #1, EMA epoch 29. With them, stills of the frames where the driver and the edited frame disagree most. Judged on whether the mouth follows the driver, whether it sits with the rest of the head or slides against it (the mouth's place in the crop moves more under an alignment without the mouth), and whether the hole's edge shows.

**The decision.** Fixed mask #1's alignment is the incumbent ([D1](../../../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)). An alignment without the mouth is adopted if it lowers the leak beyond seed noise without losing sync, range or seam beyond their floors. A lower leak that comes with a worse seam where the driver and the edited frame disagree, or with a lower face that no longer sits with the head on the visual check, is Oliver's call.

## Out of scope

- The skin around the hole and a larger hole ([EX-25](../EX-25-a-larger-hole/README.md)).
- Smoothing for jitter and lag ([EX-16](../EX-16-smoothed-face-alignment/README.md)), beyond Step 2's arm 4.
- The crop's margin below the chin ([EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md): the chin is below the crop on every frame). It would change every latent too, but one change at a time.
- Pasting the crop back into the full frame ([EX-07](../EX-07-compositing-where-the-seam-sits/README.md)).
- Stage 2, whose z_lips targets would be computed again on the new crops.
- Fixed positions for other characters: here they are this character's mean.

## Done when

- [ ] Step 1: the alignment's parameters and the five points' residuals against the opening on `obama_bench_test`, the held-out R², and the stable points chosen, recorded here.
- [ ] Step 2: arms 0 to 4, at a recorded commit, measured as above, with the visual check of arms 0, 1 and 2.
- [ ] Step 3 run or not, with the reason. If run: the re-prepared clips, the run at a recorded commit, its pick by DA-03's rule, measured against Fixed mask #1 and #2 with the gain sweep and the visual check.
- [ ] The outcome is recorded here: the alignment adopted (Oliver's decision) or the five-point fit kept.
