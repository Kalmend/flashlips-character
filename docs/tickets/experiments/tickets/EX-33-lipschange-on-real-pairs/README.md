# EX-33: LipsChange on real pairs from the character's own footage

| | |
|---|---|
| **Type** | Experiment (a training change behind a flag, and a Stage 1.5 run) |
| **Category** | Stage 1.5 (LipsChange) |
| **Source** | [RS-08](../../../research/tickets/RS-08-why-our-lipschange-moves-the-mouth-less/README.md) §3 variant 1 and §4; Oliver (2026-12-13): "i like the idea, lets try it" |
| **Depends on** | The combined model's picks ([EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md)) |
| **Related** | [BUG-21](../../../bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md) (the 10-epoch rehearsal), [EX-32](../EX-32-lipschange-trained-longer/README.md) (set aside for this one), [RS-07](../../../research/tickets/RS-07-what-lipschange-is-for/README.md), [DECISIONS.md](../../../research/DECISIONS.md) (which model runs at inference: undecided) |
| **Baseline** | Its base, without Stage 1.5: Stable rectangle, Shape-judged 15% #1, EMA epoch 49 (DA-03's pick of `combined-rect-stable-sj15-s42`) |
| **Estimate** | Code: about a day. Then about 1.5 GPU hours a seed, and about 1.3 of scoring |
| **Status** | Done (2026-12-15): decided by Oliver. LipsChange on real pairs stays as a fine-tune of each new best Stage 1 base, and the model that runs is whichever ranks first by DA-03's rule, base or LipsChange ([D8](../../../research/DECISIONS.md#d8-the-model-that-runs-is-whichever-ranks-first-base-or-lipschange)). Today that is LipsChange on real pairs on Framing A #1, EMA 29, last epoch (1st of 66). Its own adoption rule was not met (seed 43 12th, below Framing A #1's pick) |

## Motivation

Today's LipsChange trains on pairs its frozen base makes. On two thirds of them the target is the base's own output, so it learns to imitate the base, muted mouth and leak included; and it sees the real mouth in its input, which it first learns to copy. The rehearsal came close to its base's motion from below and never reached it (RS-08 §1-2).

**Real pairs remove both causes.** For a training frame A, the input is A with the base's hole region taken from another real frame B of the same person, in almost the same head pose, with an unrelated mouth. The mouth code is A's and the target is A itself:
- every target is a real mouth, so nothing caps the motion at the base's;
- the visible mouth is never the answer, so copying it is penalised from the first step;
- the donor is the same person in the same light, so taking colour and texture from the visible lower face is still rewarded.

**Only one character makes this possible.** With many identities, as in the paper, no real frame shows one person making another frame's mouth in that pose, so the base has to synthesise it. One person in one setting gives thousands of real candidates (RS-08 §3).

**What it decides:** whether an editor without a hole can move the mouth as well as the masked one. If it can, it is the candidate to run at inference (DECISIONS.md: undecided), with LipsChange's image benefits: no hole edge, the collar and background untouched. If it cannot, Stage 1.5 is parked: the version with the best mechanism will have failed.

## The design (RS-08 §3, notes on variant 1)

- **Donors:** for each training frame A, B's opening fifth is drawn at random, then B is the nearest pose within it by the upper-face landmarks that do not move with the mouth, at least 1 s from A, from the training split only. Stratifying by opening keeps the mouths independent (r 0.06 against 0.61 for the nearest pose alone, on five-point crops); the poses stay within about a pixel.
- **Input:** A with the base's hole region (its fixed editor mask, the Rectangle hole on stable-point crops) taken from B, with a feathered edge. The pasted region is at least the hole, so that nothing outside it shows A's mouth.
- **Mouth code:** A's. **Target:** A. The base only initialises LipsChange; it is not run to make targets.
- **Losses, reference, schedule:** as the rehearsal (BUG-21): the same objective, a frame of the curated pool as the reference, 10 epochs, `--keep-ema-every 2`.
- **Validation:** the same pairs with seeded donors, so every pass sees the same inputs.
- **Risks:** the paste edge exists only in training and may become a cue; a donor's head turn may leave a step at the region's edge.

## Adoption rule (set before the runs)

- **The first test, seed 42,** from Stable rectangle, Shape-judged 15% #1, EMA epoch 49. Scored on `obama_bench_select_stable` with its base. **If none of its checkpoints places above its base by DA-03's rule, pooled with the combined runs' checkpoints, Stage 1.5 is parked.**
- **If one does,** seed 43 runs from Stable rectangle, Shape-judged 15% #2 at its DA-03 pick. **Adopted only if both its seeds place above both incumbent seeds (the two bases) by DA-03's rule on the selection clip, and the test clip does not reverse it.** Adopted means it is the model that runs at inference, which is Oliver's to confirm.
- Read alongside: cross Sync-C, the spread ratio, MediaPipe closures, the leak against the edited frame, lip ΔE (which LipsChange can flatter by copying the lips it sees, RS-08 §1.2) and the seam; and a comparison video.

## Runs

| Name | Run | Base | Seed | Commit | Host | Status |
|---|---|---|---|---|---|---|
| LipsChange on real pairs #1 | `ex33-real-sj15-s42` | Stable rectangle, Shape-judged 15% #1, EMA epoch 49 | 42 | `9ce082d` | Trainer-3 | Finished (2026-12-13 16:56 UTC): 10 epochs of 1,422 steps at batch 4, about 8 min each. Scoring since 16:56 UTC. Scoring chained (`da03-score-t3-ex33-s42`: the base and every kept editor on `obama_bench_select_stable`) |
| LipsChange on real pairs on Framing A #1, EMA 29 | `ex33-real-a1-ema29-s42` | Framing A #1, EMA epoch 29 (the lower-head hole) | 42 | `8c9ac1d` | Trainer-3 | Finished (2026-12-14 21:48 UTC): 10 epochs of 1,422 steps at batch 4. Scored 21:49-22:36 UTC (`da03-score-t3-ex33-a1`, from `8c9ac1d`): its best checkpoints place 1st-4th of 34, the base 5th. Test clip (`ex33-test-t3-a1`, from `b3e84b8`, 22:40-23:30 UTC): not reversed |
| LipsChange on real pairs on Framing A #2, EMA 44 | `ex33-real-a2-ema44-s43` | Framing A #2, EMA epoch 44 (its DA-03 pick) | 43 | `8c9ac1d` | Trainer-2 | Finished (2026-12-15 08:53-10:11 UTC, exit code 0, 10 epochs). Scored 10:14-11:04 UTC: 12th of 66, its base 26th-29th, Framing A #1's pick 5th. Run with seed 42's command with the base and the seed changed. A first launch at 08:51 UTC stopped at once without `--output-dir` (the folder held only the error; deleted, its log kept on the laptop). Scoring: `da03-score-t2-ex33-a2` (the base and every kept editor on `obama_bench_select_stable_a`). Test clip: `ex33-test-t2-a2`, from `b3e84b8`, since 11:25 UTC |

- `train_lipschange --pairs real --config l40s --character obama_bench_train_stable --keep-ema-every 2 --seed 42 --allow-unrecorded-crop`. The base predates crop records; it was trained on these stable-point crops at the default placement.
- A first launch under `ex33-lc-real-sj15-s42` stopped at that crop check before training; its folder holds only the log.
- **The donors on stable-point crops:** pose distance median 0.16 px, p90 0.26 px (validation split). The crop pins the stable points, so the distance reads only what the fit leaves: the head's turn and tilt.

## Seed 42's result (2026-12-13)

**Scoring:** job `da03-score-t3-ex33-s42` on Trainer-3, from `9ce082d`, 16:56-17:46 UTC: the base and the run's eight kept editors on `obama_bench_select_stable`, references from `obama_bench_train_stable`. Reports: `output/evaluation/da03/scores_ex33-real-sj15-s42.json`; the pick: `pick_ex33-s42.{md,json}` beside it (gitignored).

**The pick,** pooled with Stable rectangle #1 and Stable rectangle, Shape-judged 15% #1 (59 checkpoints; the stable clip ranked with `obama_bench_select`'s thresholds, as for EX-19's picks):

| Place | Checkpoint | Final | Shape | Motion | Appearance | Leakage |
|---|---|---|---|---|---|---|
| 1 | the base, scored in this job | 6.93 | 6.20 | 5.00 | 9.00 | 7.53 |
| 2 | the base's weights in their own scoring (`sj1:ema_epoch049`) | 7.20 | 6.05 | 5.27 | 8.80 | 8.67 |
| 28 | LipsChange, live weights, last epoch | 15.26 | 11.70 | 17.09 | 7.20 | 25.07 |
| 29 | LipsChange, EMA epoch 9 | 15.60 | 13.50 | 17.18 | 6.40 | 25.33 |
| 30 | LipsChange, live weights, lowest validation loss | 15.68 | 12.05 | 17.27 | 7.00 | 26.40 |
| 32 | LipsChange, EMA, lowest validation loss | 16.26 | 14.80 | 16.91 | 6.00 | 27.33 |

The EMA epochs 1-7 place 40th to 59th. **By the rule set before the run, Stage 1.5 is parked: no LipsChange checkpoint places above its base.** **V**

**What the numbers say,** cross-driven unless marked (the base against LipsChange, live weights, lowest validation loss):

| Reading | Base | LipsChange | Better |
|---|---|---|---|
| Sync-C | 7.27 | 7.23 | base, by little |
| Opening ratio / spread ratio (FAN) | 0.976 / 0.903 | 0.983 / 0.888 | base on spread |
| Spread ratio (MediaPipe) | 0.930 | 0.874 | base |
| Opening r with the driver | 0.889 | 0.884 | tie |
| Leak: opening r with the edited frame (FAN / MediaPipe) | 0.020 / 0.026 | 0.036 / 0.057 | base |
| Leak: blendshapes' r with the edited frame | 0.007 | 0.034 | base |
| Seam colour, ΔE inside / outside the hole's edge | 3.04 / 1.51 | 1.30 / 1.01 | **LipsChange, by half** |
| Mouth sharpness against the truth (blur-matched) | 0.26 | 0.38 | LipsChange |
| Teeth ratio | 0.64 | 0.77 | LipsChange |

- **Motion and leak:** LipsChange moves the mouth nearly as much as its base, and every leak reading is higher, though all stay small (opening r with the edited frame 0.036). DA-03 ranks each metric with tie thresholds, so many small losses add up to 17 places in motion and 18 in leakage.
- **The gap is much smaller than the synthetic pairs' ([BUG-21](../../../bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md)), so the real pairs fixed most of RS-08's mechanism:** there, against Union hole #1, Sync-C fell 0.30 (6.34 to 6.04), the spread ratio 0.042 and leak r rose 0.037, and it placed 181st against its base's 43rd. Here Sync-C falls 0.04, the spread ratio 0.015 and leak r rises 0.016. **V**
- **The colour:** cross-driven, the seam's colour error falls by more than half, as in BUG-21 (lip ΔE 3.59 to 1.44). That is one of the two symptoms that stopped the project. DA-03 reports the seam beside the pick and does not rank it. **V**
- **Not comparable:** the self-driven image readings (PSNR 31.8 against 30.3, mouth LPIPS 0.076 against 0.133). Self-driven, LipsChange's input already shows the true mouth.
- **The comparison video:** job `compare-t3-ex33-s42` on Trainer-3's CPU, from `651eef2`: `output/ec2/trainer-3/compare-t3-ex33-s42/output/ex33-s42_vs_base_cross_lips-3s.mp4`, its frame browser `..._frames/index.html` and the disagreement plot beside it. Panels: the driver; A, the base; B, LipsChange (live weights, lowest validation loss); C, LipsChange (EMA, lowest validation loss); each against the driver and against A. The two models differ on the lips by a median 5.9 levels (of 255) all through the clip, with no window that stands out: a steady difference in colour, not in motion. In five frames looked at across the clip, LipsChange's lips are browner and nearer the real ones, the base's lavender, and its teeth sharper. One frame early in the clip (frame 31) shows an orange patch on LipsChange's lower lip. **V** (looked at)

**For Oliver: the rule parks it; does his own criterion?** He said (2026-12-13) that LipsChange may give up some of its base's motion for quality, but should come as close to it as it can. Here it comes within Sync-C 0.04 and spread ratio 0.015 of its base, leaks a little more, and halves the seam's colour error. The rule asked for a place above the base by DA-03, which ranks motion and leak and not the image. So it could pass only by beating its base in motion, which RS-08 says it cannot do. The choices:
- **Park it, as the rule says.** Inference keeps the masked editor.
- **Run seed 43 on today's crop** (about 2 hours with scoring), as if it had passed.
- **Repeat it on EX-29's chosen framing** (recommended). The framing changes the base, so any LipsChange to run at inference is trained again on it anyway. It costs about 1.5 GPU hours a seed once the framing's pick exists, and the decision is made there, with the video.

**Decided (Oliver, 2026-12-14):** repeat it on EX-29's chosen framing. "It's worth repeating this later since right now it offers no advantage, but that may change based on what we do with the framing." It runs once that framing's pick exists, from the pick as its base. The rule it meets then includes the mouth's sharpness and the seam's colour, which Oliver added to DA-03's rule the same day.

## The code (`9ce082d`)

- `data/real_pairs.py`: the donor table (training split, at least 25 frames away, five opening groups by the inner-lip gap, the nearest pose by the stable landmarks within the drawn group), the paste (the hole all B, blended into A over 4 px outside its edge), `RealPairDataset` (training draws the group on every load; validation once, from the dataset's seed).
- `training/lipschange_trainer.py`: `pair_mode` (`synthetic` default, `real`); R_φ is not run or kept in real mode; every checkpoint records the mode, and real runs record the donors' and the paste's settings.
- The masked losses cover the hole, as in the synthetic mode. Checked on the five-point `obama_bench_train`: donor pose median 0.65 px, p90 1.09 px, A-B opening r 0.044 (RS-08: 0.66 / 1.17 and 0.03-0.06).

## Done when

- [x] The pair mode is coded and tested, and committed (`9ce082d`).
- [x] Seed 42 is trained, scored and compared with its base; the rule above applied: parked (2026-12-13).
- [x] Oliver's decision on seed 42 (2026-12-14): repeat it on EX-29's chosen framing.
- [ ] On the chosen framing: seed 42 against its base, with the rule as it then stands; seed 43 and both clips if it passes.

## On Framing A (2026-12-14)

**Oliver (2026-12-14):** go, on the new base: Framing A #1, EMA epoch 29.

**What changes against the first run:**
- **The base:** Framing A #1, EMA epoch 29. Its editor mask is the lower head (`fixed_lower_head10_raised16`, 35.6% of the 256 crop), so the donor's region pasted into each input is the lower head, against the rectangle before.
- **The crop:** the base records Framing A's crop, so the run needs no `--allow-unrecorded-crop`.
- **The rest is the same:** the objective, 10 epochs, `--keep-ema-every 2`, seed 42.
- **The checkpoint's copy:** the base's editor and lips encoder were copied from Trainer-1 to Trainer-3 (`data/checkpoints/ex29-a1-ema29`, a temporary copy deleted once the run is scored).

**The command:** `train_lipschange --pairs real --config l40s --character obama_bench_train_stable_a --reconstruction-checkpoint {data}/checkpoints/ex29-a1-ema29/visual_editor_ema_epoch029.pt --keep-ema-every 2 --seed 42`, from `8c9ac1d`. The log confirms real pairs and the lower head as R_phi's mask.

**The rule, as before, on the new base (set before the scoring):**
- The run is scored on `obama_bench_select_stable_a` with its base, by DA-03's rule version 2026-12-14 on Framing A's thresholds, pooled with Framing A #1's checkpoints.
- **If none of its checkpoints places above its base, Stage 1.5 stays parked.**
- If one does, seed 43 runs from Framing A #2 at its DA-03 pick, under the first run's adoption rule.
- The 2026-12-14 rule ranks the seam's ΔE inside the hole's edge, where the first run won by a wide margin, and the lips' sharpness ratio.

### Seed 42's result on Framing A (2026-12-14)

**Scoring:** job `da03-score-t3-ex33-a1` on Trainer-3, from `8c9ac1d`, 21:49-22:36 UTC. It scored the base and the run's eight kept editors on `obama_bench_select_stable_a`, with references from `obama_bench_train_stable_a`. Files (gitignored, in `output/evaluation/da03/`): the scores `scores_ex33-real-a1-ema29-s42.json`; the pick `pick_ex33-a1.{md,json}`, by the rule of 2026-12-14 on Framing A's thresholds, pooled with Framing A #1's 25 checkpoints. **V**

| Place | Checkpoint | Final | Shape | Motion | Appearance | Leakage |
|---|---|---|---|---|---|---|
| 1 | LipsChange, live weights, last epoch | 4.62 | 2.85 | 4.82 | 4.00 | 6.80 |
| 2 | LipsChange, live weights, lowest validation loss | 4.67 | 2.85 | 4.82 | 4.00 | 7.00 |
| 3 | LipsChange, EMA epoch 9 | 5.13 | 3.05 | 3.45 | 6.29 | 7.73 |
| 4 | LipsChange, EMA, lowest validation loss | 5.51 | 3.45 | 4.64 | 5.29 | 8.67 |
| 5-6 | the base, Framing A #1, EMA epoch 29, in its own scoring and in this one | 5.62 | 4.95 | 1.45 | 12.29 | 3.80 |
| 7 | Framing A #1, EMA epoch 39 | 6.12 | 4.85 | 2.91 | 13.57 | 3.13 |

**By the rule set before the run, the first test passes:** LipsChange checkpoints place above their base. The base's two scorings read the same to the second decimal. **V**

**The readings,** cross-driven on the selection clip (the base against LipsChange, live weights, last epoch):

| Reading | Base | LipsChange | Better |
|---|---|---|---|
| Sync-C (the real footage: 8.14) | 7.44 | 7.44 | tie |
| Spread ratio (FAN / MediaPipe) | 0.891 / 0.919 | 0.880 / 0.891 | base |
| Opening r with the driver (FAN) | 0.899 | 0.887 | base, by little |
| Closures made, of the driver's (MediaPipe) | 0.755 | 0.665 | base |
| Leak: opening r with the edited frame (FAN / MediaPipe) | 0.007 / 0.058 | 0.017 / 0.046 | mixed, all small |
| Leak: blendshapes' r with the edited frame | 0.026 | 0.039 | base |
| Seam ΔE inside / outside the hole's edge | 4.04 / 2.40 | 2.33 / 2.02 | **LipsChange** |
| Lip ΔE | 4.27 | 1.77 | **LipsChange** (may be flattered, below) |
| Sharpness ratio, blur-matched (1 = as sharp as the truth) | 0.23 | 0.37 | **LipsChange** |

- **The trade-off is the first run's:** sync tied; a little less range, fewer full closures and a little more leak; a much better image where the hole's edge was. **V**
- **The rule now ranks the image,** the seam and the sharpness (Oliver, 2026-12-14). This is what turns the outcome against the stable rectangle's, where the image was reported beside the rank but did not count. **V**
- **Lip ΔE may flatter LipsChange:** it sees the edited frame's real lips and can copy their colour (RS-08 §1.2). **I**

**Next, by the rule:**
- **The test clip: not reversed.**
  - **The job:** `ex33-test-t3-a1`, Trainer-3, from `b3e84b8`, 22:40-23:30 UTC. It scored the base and every kept editor on `obama_bench_test_stable_a`.
  - **The ranking:** a reading, not a pick. The rule of 2026-12-14 ran with the test clip's thresholds (its matrix as the floor; the same counted metrics and between-process term). LipsChange's checkpoints place 1st-5th of 9, the base 6th.
  - **The files:** `scores_ex33-real-a1-ema29-s42_test.json` and `pick_ex33-a1_test-reading.md` (gitignored). **V**

  | Test clip, cross-driven | Base | LipsChange, last epoch |
  |---|---|---|
  | Sync-C (the real footage: 8.47) | 7.58 | 7.56 |
  | Spread ratio (FAN / MediaPipe) | 0.922 / 0.971 | 0.918 / 0.938 |
  | Opening r with the driver (FAN) | 0.921 | 0.929 |
  | Closures (MediaPipe) | 0.787 | 0.809 |
  | Leak: opening r with the edited frame (FAN / MediaPipe) | 0.034 / 0.131 | 0.056 / 0.126 |
  | Seam ΔE inside / outside | 1.73 / 1.48 | 1.34 / 1.23 |
  | Lip ΔE | 1.75 | 1.71 |
  | Sharpness ratio (blur-matched) | 0.42 | 0.48 |

  - On this clip the closures go LipsChange's way.
  - Lip ΔE is level, so the selection clip's large lip-colour gain does not repeat here.
  - The seam and the sharpness repeat. **V**
- **Seed 43 from Framing A #2 at its DA-03 pick** (EMA epoch 44): `ex33-real-a2-ema44-s43` on Trainer-2 since 2026-12-15 08:53 UTC, from `8c9ac1d` (seed 42's commit). The base's editor and lips encoder were copied from Trainer-3 to Trainer-2 (`data/checkpoints/ex29-a2-ema44`, MD5 checked at both ends; a temporary copy, deleted once the run is scored). Its scoring on the selection clip is chained; the test-clip reading follows if it passes there.
- **Adopted only if** both seeds place above both bases (Framing A #1 and #2) on the selection clip, and the test clip does not reverse it. Adopted means LipsChange runs at inference, and that is Oliver's to confirm. A comparison video comes with the decision.

### Seed 43's result on Framing A (2026-12-15)

**The run:** `ex33-real-a2-ema44-s43` on Trainer-2, from `8c9ac1d`, 08:53-10:11 UTC, exit code 0, 10 epochs. **Scoring:** `da03-score-t2-ex33-a2` on Trainer-2, from `8c9ac1d`, 10:14-11:04 UTC: the base and the eight kept editors on `obama_bench_select_stable_a`, references from `obama_bench_train_stable_a`. The base read the same as in its own scoring (cross Sync-C 7.36, self 7.73). Same weights, by the tensors' MD5: live best = live last epoch; EMA epoch 7 = EMA best. Files (gitignored, `output/evaluation/da03/`): `scores_ex33-real-a2-ema44-s43{,-no-base}.json`; the four runs ranked together, `pick_framing_a_pooled_lc2.{md,json}` (rule of 2026-12-14, Framing A's thresholds; 66 checkpoints). **V**

| Run | Its best place of 66 | Its pick's place | Final (best) |
|---|---|---|---|
| LipsChange on real pairs on Framing A #1, EMA 29 (seed 42) | 1 (live, last epoch) | 1 | 7.71 |
| Framing A #1 (base of seed 42) | 5 (EMA epoch 29, its pick) | 5 | 9.81 |
| LipsChange on real pairs on Framing A #2, EMA 44 (seed 43) | 12 (live, lowest validation loss = last epoch) | 12 | 12.44 |
| Framing A #2 (base of seed 43) | 26 (EMA best-sync) | 29 (EMA epoch 44) | 15.56 |

**By the adoption rule, LipsChange on real pairs is not adopted:** seed 43 places above its own base (12th against 26th-29th) but below Framing A #1's pick (5th), and the rule asks both seeds to place above both bases. **V**

**What it shows:** each fine-tune beats its own base by a wide margin (seed 42: 1st against 5th; seed 43: 12th against 26th), and the two seeds' gap is the bases' gap (Framing A #2 places well below #1, [EX-29](../EX-29-a-crop-with-room-below-the-chin/README.md)). So the rule fails on the seed-to-seed spread of the Stage 1 bases, not on LipsChange against its base. **I**

**The readings,** cross-driven on the selection clip (each base against its LipsChange, live weights, last epoch):

| Reading | Seed 43: base | Seed 43: LipsChange | Seed 42: base | Seed 42: LipsChange |
|---|---|---|---|---|
| Sync-C (the real footage: 8.15) | 7.36 | **7.43** | 7.44 | 7.44 |
| Spread ratio (FAN / MediaPipe) | 0.879 / 0.876 | **0.883 / 0.891** | **0.891 / 0.919** | 0.880 / 0.891 |
| Opening r with the driver (FAN) | **0.895** | 0.881 | **0.899** | 0.887 |
| Closures made, of the driver's (MediaPipe) | 0.545 | **0.648** | **0.755** | 0.665 |
| Leak: opening r with the edited frame (FAN / MediaPipe) | **0.008 / 0.067** | 0.029 / 0.070 | 0.007 / 0.058 | 0.017 / 0.046 |
| Leak: blendshapes' r with the edited frame | **0.029** | 0.058 | **0.026** | 0.039 |
| Seam ΔE inside / outside the hole's edge | 3.89 / 2.35 | **2.59 / 2.16** | 4.04 / 2.40 | **2.33 / 2.02** |
| Lip ΔE | 4.30 | **1.79** | 4.27 | **1.77** |
| Sharpness ratio, blur-matched | 0.26 | **0.40** | 0.23 | **0.37** |

- **The image gains repeat on seed 43:** the seam, the lip colour and the sharpness, by about seed 42's margins. **V**
- **The mouth's motion goes the other way on this seed:** sync +0.07, more of the range, and 10 points more closures, where seed 42 lost a little of each. The leak rises on both seeds (blendshapes' r 0.029 → 0.058 here). **V**
- **The test clip,** read although the selection clip failed the rule, so that the decision has both seeds on both clips: `ex33-test-t2-a2`, Trainer-2, from `b3e84b8` (seed 42's test commit; no scoring code changed since), 11:25-11:50 UTC, the base and every kept editor on `obama_bench_test_stable_a`. Files (gitignored): `scores_ex33-real-a2-ema44-s43_test.json`, `pick_ex33-a2_test-reading.md`. **V**
  - **Seed 43 alone, as seed 42 was read:** LipsChange's checkpoints place 1st-5th of 9, the base 6th, as on seed 42.
  - **All four runs together** (the leaderboard's test-clip tab, a reading, not a pick; 20 checkpoints): seed 43's LipsChange places 1st-3rd, seed 42's 4th, Framing A #1's checkpoints 11th-12th, Framing A #2's 14th and 16th. **On the test clip both seeds place above both bases;** on the selection clip seed 43 does not place above Framing A #1. **V**

  | Test clip, cross-driven (real footage: Sync-C 8.47) | Seed 43: base | Seed 43: LipsChange | Seed 42: base | Seed 42: LipsChange |
  |---|---|---|---|---|
  | Sync-C | 7.36 | 7.53 | **7.58** | 7.56 |
  | Spread ratio (FAN / MediaPipe) | 0.915 / 0.931 | 0.918 / 0.930 | **0.922 / 0.971** | 0.918 / 0.938 |
  | Opening r with the driver (FAN) | 0.911 | 0.919 | 0.921 | **0.929** |
  | Closures (MediaPipe) | 0.617 | 0.777 | 0.787 | **0.809** |
  | Leak: opening r with the edited frame (FAN / MediaPipe) | 0.048 / 0.126 | 0.076 / 0.146 | **0.034** / 0.131 | 0.056 / **0.126** |
  | Leak: blendshapes' r with the edited frame | 0.061 | 0.100 | **0.054** | 0.080 |
  | Seam ΔE inside / outside | 1.56 / 1.43 | **1.29 / 1.15** | 1.73 / 1.48 | 1.34 / 1.23 |
  | Lip ΔE | 1.73 | **1.69** | 1.75 | 1.71 |
  | Sharpness ratio (blur-matched) | 0.47 | **0.52** | 0.42 | 0.48 |

  - **LipsChange closes most of the gap between the two Stage 1 seeds:** from Framing A #2 it gains 0.17 Sync-C and 16 points of closures, to within 0.05 and 1 point of Framing A #1. **V**
  - **The cost is the leak,** on both seeds and both clips: the blendshapes' r with the edited frame rises by 0.03-0.04 (0.061 to 0.100 here). Their r with the driver rises too (0.702 to 0.722), so the mouth follows the driver about ten times as closely as the edited frame. **V**
- **The comparison video** (`ex33-compare-test`, Trainer-2, CPU, from `ea9fd02`, the harness's `compare` at its defaults): `output/evaluation/ex33/ex33_lipschange_test_cross.mp4` (gitignored, 27 s, 3444 × 1554). The test clip, cross-driven, cut to the five 3-second windows where the four models differ most on the lips. Panels: the driver's mouth (the clip 349 frames later, whose audio plays); A Framing A #1, EMA 29; B its LipsChange (seed 42, last epoch); C Framing A #2, EMA 44; D its LipsChange (seed 43, last epoch). The middle row is each model's difference from the driver on the lips (×4), the bottom row each one's difference from A (×8). The four models differ little: the largest window is 1.12 times the clip's median disagreement (3.85 levels), and every model is 7.9-9.0 levels from the driver in every window. Where LipsChange differs from its base, besides the lips, is along the jaw's edge, where the base's hole ends (the seam). The plot beside it: `ex33_lipschange_test_cross_disagreement.png`. **V**
- **For Oliver:** by the rule set before the runs, LipsChange on real pairs is not adopted (seed 43 is 12th on the selection clip, Framing A #1's pick 5th). Against that, each seed beats its own base on both clips, and on the test clip both seeds beat both bases. Whether it runs at inference was his call in any case (DECISIONS.md: undecided).

## Decided (Oliver, 2026-12-15)

"I agree, we are not getting rid of lipschange. Its a finetune we will keep trying in parallel as we improve the base its finetuned from. Can't we just use the #1 model regardless if its coming from LipChange or the original model? [...] We can use whatever performs better. We don't always have to train LipsChange, only when we make improvements on a base vs base comparison."

- **The model that runs is whichever checkpoint ranks first by DA-03's rule on the selection clip,** a Stage 1 editor or its LipsChange fine-tune ([D8](../../../research/DECISIONS.md#d8-the-model-that-runs-is-whichever-ranks-first-base-or-lipschange)). There is no separate choice between the two.
- **Today:** LipsChange on real pairs on Framing A #1, EMA 29, last epoch (`ex33-real-a1-ema29-s42`, `lipschange_latest_epoch009.pt`, the same weights as `lipschange_best.pt`, with `lips_encoder_ema_epoch029.pt`; on Trainer-3): 1st of 66.
- **LipsChange is trained again only from a new best base:** when a Stage 1 change is adopted base against base (two seeds, its own rule), LipsChange on real pairs is fine-tuned from the new pick, with this run's settings (10 epochs, `--pairs real`, `--keep-ema-every 2`), and scored beside it. The next candidate is EX-27's runs.
- **The two-seed rule above** was written to decide whether LipsChange runs at inference; that question is gone, so it decides nothing further.
