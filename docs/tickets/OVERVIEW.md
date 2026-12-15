# flash-lips: where the project stands

As of 2026-12-11. What runs on the hosts is as of 2026-12-10, 22:00 UTC.

This page lists what ran, what each trained model scored, and what comes next. Each item leads with a plain name; its ticket follows in brackets and links to the detail.

- **The editor (Stage 1)** paints a mouth into a frame of the character from a mouth code, z_lips.
- **Stage 2** predicts z_lips from audio. One model is trained on this dataset: Stage 2 on Union hole #1, EMA 29 ([BUG-23](bugs/tickets/BUG-23-stage-2-sees-more-history-at-inference-than-in-training/README.md)).
- **Self-driven:** each frame gets its own mouth code. **Cross-driven:** each frame gets the code of another frame, 349 frames later on the test clip. Cross-driven is how the editor is used: in the product the code comes from audio, never from the frame being edited.

**The recipe:** [every design choice](RECIPE.md), with what lost to it, what is running and what nobody has tried.

**The pipeline, step by step:** [ours, then the paper's against it](../PIPELINE.md).

**The leaderboard:** [every scored Stage 1 checkpoint](leaderboard.html) (284 on the selection clip, 18 on the test clip), sortable by DA-03's rule, by the readings that compete with it (mid-rank, plain ranks, pairwise, a blur σ trial) and by any metric. Open it from the disk; GitHub shows only its source. `python -m flash_lips.scripts.evaluation.leaderboard` makes it from [the run list](leaderboard_runs.json) ([DA-03][da03]).

## How models are named

Since the fixed mask ([EX-22][ex22]), a Stage 1 model differs from Union hole #1 in one thing at a time: the hole, the training mix, or the crop. Its name says which one. The other two are the default: the union hole, self-reconstruction alone, and today's five-point crop.

| Name | Run folder | Hole | Training mix | Crop | Ticket |
|---|---|---|---|---|---|
| Learning-rate check 1e-4 / 2e-4 | `ex02-lr1e-4` / `ex02-lr2e-4` | landmark mask (each frame's own) | self only | five-point | 10-epoch runs that chose the learning rate ([EX-02][ex02]) |
| Landmark-mask baseline #1 / #2 | `ex02-stage1` / `ex02-stage1-seed43` | landmark mask | self only | five-point | the code as it was, bugs fixed ([EX-02][ex02]) |
| LipsChange #1 | `ex02-lipschange` | none (whole frame) | | five-point | Stage 1.5: the LipsChange fine-tune of Landmark-mask baseline #1 ([EX-02][ex02]) |
| **Union hole #1 / #2** | `ex22-stage1-fixed` / `ex22-stage1-fixed-seed43` | **the union hole:** one region for every frame, the union of the training frames' landmark masks and their mirror images (rows 146-255, columns 28-227) | self only | five-point | the current default ([EX-22][ex22]); also EX-18's self-only arm. Named Fixed mask #1 / #2 until 2026-12-12 |
| Cross-share 25% / 50% / 75% / 100% | `ex18-p025-s42` / `ex18-p050-s42` / `ex18-p075-s42` / `ex18-p100-s42` | union | that share of cross-reconstruction batches, judged against both frames ([EX-19][ex19]'s variant 0) | five-point | [EX-18][ex18] |
| Blanked reference 50% / 100% | `ex19-v1-p050-s42` / `ex19-v1-p100-s42` | union | that share of cross batches, B's mouth blanked in their reference (variant 1) | five-point | [EX-19][ex19] |
| Shape-judged 15% / 20% / 25% #1 / 25% #2 / 50% #1 / 50% #2 / 75% | `ex19-v2-p015-s42` / `ex19-v2-p020-s42` / `ex19-v2-p025-s42` / `ex19-v2-p025-s43` / `ex19-v2-p050-s42` / `ex19-v2-p050-s43` / `ex19-v2-p075-s42` | union | that share of cross batches, the mouth judged by its shape alone (variant 2) | five-point | [EX-19][ex19] |
| Raised hole / #2 | `ex25-b-raised16-s42` / `ex25-b-raised16-s43` | the union hole with each column's top edge raised 16 rows, over the band under the nose | self only | five-point | [EX-25][ex25]'s arm B |
| Rectangle hole / #2 | `ex25-d-rect130-s42` / `ex25-d-rect130-s43` | a rectangle, rows 130-255, columns 28-227, its flat top at the base of the nose | self only | five-point | [EX-25][ex25]'s arm D |
| Aligned on stable points / #2 | `ex24-stable-align-s42` / `ex24-stable-align-s43` | union, made again from its own crops' landmarks | self only | **fitted on seven points that do not move with the mouth** | [EX-24][ex24] |
| Stable rectangle #1 / #2 | `combined-rect-stable-s42` / `combined-rect-stable-s43` | the rectangle, refitted on the stable-point crops: rows 127-255, columns 32-223 | self only | stable points | the combined model ([EX-19][ex19], [EX-24][ex24], [EX-25][ex25]); differs from Union hole #1 in hole and crop, both adopted |
| Stable rectangle, Shape-judged 15% #1 / #2 | `combined-rect-stable-sj15-s42` / `combined-rect-stable-sj15-s43` | as Stable rectangle | 15% cross batches, the mouth judged by its shape alone | stable points | the training mix on the combined model ([EX-19][ex19]) |
| Framing A #1, #2 / Framing B #1 | `ex29-a-lowerhead-sj15-s42`, `-s43` / `ex29-b-lowerhead-sj15-s42` | the lower head: every training frame's face outline, united, 10 px margin, below the Rectangle hole's top (`fixed_lower_head10_raised16`) | Shape-judged 15% | **stable points, with room below the chin:** A a 256 crop with the face at 0.8 of its size; B a 320 crop with the face at today's size | the crop that holds the chin ([EX-29][ex29]); the leaderboard restarts on Framing A, Oliver's pick (2026-12-14) |
| LipsChange on real pairs #1 | `ex33-real-sj15-s42` | none: Stage 1.5 edits the whole frame | real pairs: a donor frame's hole region pasted in, the real frame as target | stable points | Stage 1.5 on real pairs ([EX-33](experiments/tickets/EX-33-lipschange-on-real-pairs/README.md)) |
| LipsChange on real pairs on Framing A #1, EMA 29 | `ex33-real-a1-ema29-s42` | none: Stage 1.5 edits the whole frame | real pairs, the donor's region the lower head | Framing A | EX-33 repeated on the chosen framing (Oliver, 2026-12-14) |
| Nose cut #1 / #2 | `ex28-a-nose-sj15-s42` / `ex28-a-nose-sj15-s43` | the lower head with every training frame's nose cut out above the mouths (`fixed_lower_head10_raised16_nose`, 32.8% of the crop) | Shape-judged 15% | Framing A | [EX-28][ex28]'s nose cut: differs from Framing A #1 and #2 in the hole alone |
| Stage 2 on Framing A #1, EMA 29 | `stage2-ex29a-ema29-s42` | | | Framing A | Stage 2 with Framing A #1, EMA epoch 29's lips encoder: the audio-driven baseline on the new base ([EX-30](experiments/tickets/EX-30-stage-2-s-training-data/README.md)) |

- **Numbering:** #1 is always seed 42, #2 seed 43. A name without a number ran at seed 42 only.
- **Checkpoints:** "<name>, EMA epoch N" for an EMA model; "<name>, epoch N (lowest validation loss / best sync / final)" for the live weights. Example: today's pick is **Union hole #1, EMA epoch 29**.
- **Epoch numbers** are as the tickets give them. EMA files are numbered from 0, so `*_ema_epoch029.pt` holds the 30th epoch. EX-22 and DA-03 name EMA models by that number; EX-02 and EX-19 count from 1 in places.

## Where we are

- **The two symptoms** that stopped the project in June 2026:
  - a **muted mouth**: it moves less than the speech asks for;
  - a **colour mismatch** at the seam, where the generated region meets the face.
- **The muted mouth is in the editor alone,** before any audio model. Self-driven the mouth is nearly right. Cross-driven it is muted. The causes found so far:
  - **The mask leaked the mouth** ([the fixed mask, EX-22][ex22]). The hole the editor fills followed the edited frame's jaw, so the editor partly copied that frame's mouth. One fixed region for every frame removes most of the leak. Cross-driven Sync-C (SyncNet's lip-sync confidence; the real footage scores 8.38) rises from 4.25 and 4.51 for Landmark-mask baseline #1 and #2 (`ex02-stage1`, `ex02-stage1-seed43`) to 6.45 and 6.59 for Union hole #1 and #2 (`ex22-stage1-fixed`, `ex22-stage1-fixed-seed43`), each at its lowest-validation-loss epoch.
  - **The mouth code is too weak, not the editor** ([the gain test, EX-09][ex09]). With z_lips pushed twice as far from its mean, Union hole #1 and #2 reach the driver's full range of motion, and lip sync improves. The crop leaves room too: the lips never leave it.
  - **The range is still short.** With the fixed mask the spread ratio (the output's range of mouth opening over the driver's; 1 is the full range) is 0.79, a range about 18% smaller than the driver's.
  - **Cross-reconstruction does not help in its present form** ([the cross-reconstruction sweep, EX-18][ex18]; [the seamless face, EX-19][ex19]). None of Cross-share 25% to 100% (`ex18-p025-s42` to `ex18-p100-s42`) beats Union hole #1, which trains on self-reconstruction alone. Cross-share 100% copies the reference's mouth. With the reference's mouth blanked, Blanked reference 50% and 100% (`ex19-v1-p050-s42`, `ex19-v1-p100-s42`) lean to the edited frame's mouth. The Shape-judged runs (variant 2: `ex19-v2-p025-s42`, `-p050-s42`, `-p050-s43`, `-p075-s42`) no longer lean to it with the reference blanked, but none beats Union hole #1 by DA-03's rule or on the test clip. Shape-judged 25% comes closest: its two seeds place 18th and 37th of 334 checkpoints, with every finished run ranked together, between Union hole #1 and #2 (14th and 44th). Every Cross-share and Blanked reference run places 155th or lower ([DA-03][da03]).
  - **A larger hole lowers the leak** ([EX-25][ex25]). Raised hole also regenerates the band under the nose, and Rectangle hole the cheeks beside it too. On the test clip their mouths follow the edited frame at r 0.136-0.168 against Union hole #1's 0.189, and cross Sync-C rises from 6.59 to 7.05-7.33. Rectangle hole's seam is the better (inside 0.88 against 1.10). Both second seeds repeat their first: by DA-03's rule on the selection clip Rectangle hole's seeds place 1st and 7th of 467 checkpoints, Raised hole's 10th and 11th. Rectangle hole is the default on today's crop (Oliver, 2026-12-12).
  - **The crop's scale followed the mouth** ([EX-24][ex24]). The crop was fitted on five points, two of them the mouth corners, so the face shrank in the crop as the mouth opened. Fitted on seven points that do not move with the mouth, the leak (FAN) halves on the test clip (0.189 → 0.099), cross Sync-C rises from 6.59 to 7.41, the highest of any model, and the spread ratio from 0.830 to 0.942. The second seed repeats the first on the selection clip (Sync-C 7.02 against 7.01). Adopted (Oliver, 2026-12-12).
  - **Stage 2 syncs, but the mouth rarely closes** ([BUG-23](bugs/tickets/BUG-23-stage-2-sees-more-history-at-inference-than-in-training/README.md), 2026-12-13). Driven from audio by the first Stage 2 model, Union hole #1, EMA 29 reads Sync-C 6.43 on the selection clip, as with another moment's real codes (6.34), but makes a quarter of the real mouth's closures (0.25, against 0.83). Stage 2 trained on 2.8 minutes of speech with almost no pauses, and overfits after 360 steps ([EX-30][ex30]).
  - **LipsChange fixes the lips' colour, not the motion** ([BUG-21][bug21], 2026-12-13). On Union hole #1, EMA 29, its lip ΔE falls from 3.59 to 1.44, the best of 417 checkpoints, but the mouth closes less often (63% of the driver's closures against 83%) and follows the edited frame more. DA-03's rule places it 181st, its base 43rd.
  - **Neither the LipsChange fine-tune nor longer training widens the mouth.** LipsChange #1 (`ex02-lipschange`) scores no better cross-driven than Landmark-mask baseline #1, which it starts from ([EX-02][ex02]; [training length, EX-17][ex17]).
- **On footage from other days the models hold up less, and the larger holes least** ([DA-04][da04], 2026-12-13). Eight checkpoints were scored on three held-out addresses from 2010, 2013 and 2016, other rooms and light:
  - **The order at the top changes.** Rectangle hole, first on the selection and test clips, is 5th of 8 on the 2010 clip and last on the 2016 clip, where its mouth follows the driver at r 0.50 (0.79 for Union hole #1, EMA 29). Raised hole wins on the 2010 clip, Rectangle hole on the 2013 clip, Union hole #2, epoch 15 on the 2016 clip. Union hole #1, EMA 29 is in the top four on every clip, and the longest-trained checkpoints are at the bottom on all five.
  - **Colour and sync fall on every clip.** The output's lips keep the training session's lightness, so lip ΔE reaches 4-24 (1.5-4.4 on the benchmark clips), and cross Sync-C falls to 48-77% of each clip's real footage (73-84% on the selection clip). The larger holes lose the most image fidelity there.
  - **The references do not explain it.** Scored with the 2016 clip's own references instead of the training session's, Union hole #1 and Rectangle hole change by 0.03 or less on every reading: the look comes from the weights. Rectangle hole repaints the lower face there pale, with half the real mouth's area.
  - All of today's models train on one session's 4.7 minutes ([EX-27][ex27]); the combined model's crops have not been scored on these clips.
- **The colour mismatch is small where it has been measured:**
  - On the test clip the seam ΔE (a colour difference; about 1 to 2 is just noticeable) is about 1 to 1.8 for every editor scored with the mask it was trained with. It is not lower with the fixed mask, and colour does not separate the models ([EX-02][ex02], [EX-22][ex22], [EX-23][ex23]).
  - On the selection clip the lips are further off: lip ΔE 3.3-4.4 cross-driven for Union hole #1 and #2, and as high self-driven ([the selection clip, DA-03][da03]).
  - The z_lips gain moves the lips' colour by about 0.3 ΔE ([EX-09][ex09]).
  - Nothing pastes the edited crop back into the full frame yet, so the seam in a full frame is not measured ([compositing, EX-07][ex07]). No colour experiment has run.
- **Adopted as the default:**
  - one fixed hole for every frame ([EX-22][ex22], Oliver, 2026-12-09): the Rectangle hole, `training.editor_mask=fixed_rectangle_raised16`, on today's crop ([EX-25][ex25], Oliver, 2026-12-12);
  - crops fitted on points that do not move with the mouth, `--alignment stable_points` ([EX-24][ex24], Oliver, 2026-12-12);
  - self-reconstruction with 15% shape-judged cross samples on the combined model (Oliver, 2026-12-13, [EX-19][ex19]); on the union hole [EX-18][ex18] and EX-19 found no share better than self-reconstruction alone;
  - the recipe `l40s.yaml`: 100 epochs, batch 16, learning rate 1e-4 ([EX-02][ex02]);
  - checkpoints picked on the selection clip by a fixed rule, and reported on the test clip ([DA-03][da03]);
  - the current model: Union hole #1, EMA epoch 29 (section 5), the base of the first Stage 1.5 and Stage 2 models. DA-03's rule now picks Rectangle hole, EMA epoch 39. The combined model, Stable rectangle, beats both its parts on its own crops; its Shape-judged 15% mix leads on seed 42 on both clips. Oliver made that model, the stable-point crops with the Rectangle hole and the 15% mix, the default and the baseline from here (2026-12-13). Seed 43 confirms the mix: its two seeds place 1st and 3rd of 100 on the selection clip, the self-only seeds 9th and 30th, and the test clip does not reverse it, so the rule set before the runs is met ([EX-19][ex19], 2026-12-14).
  - Not a default: a gain on z_lips. It is the test every training fix gets, and a per-model inference setting if one is still needed ([EX-09][ex09]).

## Roadmap

### Done

- **The research** on the paper, the field, the code, the dataset and a seamless face (RS-01 to RS-05, [research](research/README.md)). Oliver's decisions D1 to D4 ([DECISIONS.md](research/DECISIONS.md)).
- **The bugs of groups 1 to 3:** 16 of the 19 bug tickets. Group 4 (hygiene) is open ([bugs](bugs/README.md)).
- **The trainers** ([deployment](deployment/README.md)): Trainer-1 and Trainer-2 on one L40S each; Trainer-3 with four GPUs since 2026-12-10.
- **The data:** the Obama addresses and the benchmark clip ([DA-01][da01]); each video's audio offset ([DA-02][da02]); the selection clip ([DA-03][da03]).
- **The harness** for Stage 1, and the trainer's per-epoch sync check ([EX-01][ex01]).
- **The metrics checked:** against known changes of real footage ([metric validation, EX-21][ex21]); the richer mouth metrics ([EX-23][ex23]).
- **The baseline:** Learning-rate check 1e-4 and 2e-4 (`ex02-lr1e-4`, `ex02-lr2e-4`), Landmark-mask baseline #1 and #2, and LipsChange #1 ([EX-02][ex02]).
- **The fixed mask:** Union hole #1 and #2, adopted ([EX-22][ex22]).
- **The cross-reconstruction sweep:** Cross-share 25%, 50%, 75% and 100% ([EX-18][ex18]).
- **The seamless face, variant 1:** Blanked reference 50% and 100% ([EX-19][ex19]).
- **The seamless face, variant 2:** Shape-judged 15%, 20%, 25% #1 and #2, 50% #1, 50% #2 and 75%, picked and measured. They train with the same hole and crop as Union hole #1 and add cross samples to its self-reconstruction. Ranked among those runs alone, 15% and 20% place first on both clips, a near-tie with self-reconstruction alone: less leak on the selection clip, a little less motion ([EX-19][ex19]).
- **A larger hole, arms B and D:** Raised hole and Rectangle hole trained, picked on the selection clip and measured on the test clip. DA-03's rule ranks Rectangle hole, EMA 39 first of 409 checkpoints and Raised hole's best 11th ([EX-25][ex25]).
- **Crops aligned on stable points:** Aligned on stable points trained, picked on its own crops of the selection clip and measured on the test clip ([EX-24][ex24]).
- **The leak diagnostics without training** (2026-12-11): which part of the visible face carries the edited frame's mouth, and the crop's alignment ([EX-24](experiments/tickets/EX-24-an-alignment-that-ignores-the-mouth/README.md), [EX-25](experiments/tickets/EX-25-a-larger-hole/README.md); Step 2 of each).
- **The held-out addresses screened, cut, prepared and checked** as extra test clips: 2010-04-10, 2013-07-27 and 2016-11-24, approved by Oliver; 6.6 minutes after preparation, all three pass the checks ([DA-04][da04]).
- **The audio offsets of the 310 training addresses** (2026-12-11): 306 trusted, 4 untrusted and left out ([EX-02][ex02]).
- **Comparison videos** with a row of each model against the driver, and a **frame browser** of the frames where models differ most on the lips ([EX-26][ex26]): Union hole #1, Shape-judged 25% #1 and Cross-share 75% compared.
- **The gain test** on Union hole #1 and #2 ([EX-09][ex09]).
- **The pick** among Union hole #1's and #2's checkpoints, and every finished run ranked together by the same rule: 409 checkpoints of 17 runs. The rule is committed code, with [the leaderboard](leaderboard.html) ([DA-03][da03]).
- **The code of the next runs** (2026-12-11): larger fixed holes ([EX-25][ex25]) and crops aligned on points that do not move with the mouth ([EX-24][ex24]).

### Running (2026-12-15, 07:20 UTC)

- **The laptop's crash cut the VPN** from about 02:37 to 03:42 UTC (2026-12-15). The runs on the hosts carried on and none ended unseen; the local chains were started again: Framing A #2's DA-03 scoring (`da03-score-t3-ex29-a2`, from `e88bc1d`, the same scoring code as `b3e84b8`) starts when it ends.
- **Trainer-3:** Framing A #2 finished at 05:21 UTC (exit code 0); its non-EMA latest weights were deleted (3.7 GB) and its DA-03 scoring on the selection clip (`da03-score-t3-ex29-a2`, from `e88bc1d`) runs since 05:23 UTC, about 2.5 h. **Nose cut #1 and #2** (`ex28-a-nose-sj15-s42`, `-s43`, [EX-28](experiments/tickets/EX-28-the-hole-s-shape/README.md)) train since 03:50 UTC from `e88bc1d`, about 10 h, their DA-03 scoring chained after each; the hole's latents were made first (job `ex28-nose-latents`, 03:44-03:46 UTC: 32.8% of the crop, rows 110-253, as on the laptop). **Stage 2 on Stable rectangle #1, EMA 29** finished at 23:52 UTC: from audio it reads like the combined model (Sync-C 5.35 and 5.26), not like Union hole #1 (6.43 and 6.23), so the 15% mix is not the cause of the drop. Stage 2 on Rectangle hole #1, EMA 29 (`stage2-rect-ema29-s42`, five-point crop, rectangle) ran 03:52-04:41 UTC: Sync-C 6.04 and 5.87 [EX-30](experiments/tickets/EX-30-stage-2-s-training-data/README.md).
- **Trainer-1:** Stage 2 on Aligned on stable points #1, EMA 29 (`stage2-stalign-ema29-s42`, stable points, union hole) ran 03:52-04:49 UTC, from `e88bc1d`: Sync-C 5.78 and 5.72 [EX-30](experiments/tickets/EX-30-stage-2-s-training-data/README.md).
- **Stage 2's drop from audio comes from both adopted Stage 1 changes, about added up:** against Union hole #1 (6.43 and 6.23), the rectangle hole costs about 0.4, the stable-point crop about 0.5-0.65, both about 1.0 (Stable rectangle #1: 5.35 and 5.26). Each alone is one seed near Stage 2's seed noise (0.3-0.4); together well beyond it. The editor is better with real codes; its codes are harder to predict from audio. Ways to test or fix it are in [EX-30](experiments/tickets/EX-30-stage-2-s-training-data/README.md), for Oliver. EX-27's screen of the 306 addresses (`ex27-screen`, CPU, from `e88bc1d`) runs since 03:56 UTC, about 4 h; four of the addresses are the Vice President's by their names, and are checked by eye ([EX-27][ex27]). EX-27's code is in (`232f7f7`; the latent cache and the merge tool in `98b92bd`). Copying the 306 videos to Trainer-3 through the laptop was too slow (about 200 KiB/s), so Trainer-3 downloads and re-encodes them itself with Trainer-1's ffmpeg build and settings (`ex27-addr-get`, CPU, from `98b92bd`, since 07:14 UTC); the four quarters' preparation follows on its GPUs.

- **Trainer-1:** Framing A #1 (`ex29-a-lowerhead-sj15-s42`, [EX-29][ex29]) trained 2026-12-13 16:31 to 2026-12-14 03:49 UTC, from `9ca1ba0`. Scored 14:05-16:14 UTC from `8a44498`: DA-03's pick is EMA epoch 29. The held-out addresses were prepared on both framings after it (`ex29-heldout-data` to `-data3`, last from `93af32e`). Its test-clip follow-up (`ex29-a-follow-s42`, from `8a44498`) ran 16:37-17:13 UTC. Its picks on DA-04's held-out addresses (`ex29-heldout-score-a2`, from `23381c7`) ran 17:25-19:08 UTC; DA-03's between-process measurement on Framing A (`da03-between-a`, from `a6b5656`) ran 19:42-20:13 UTC. **Stage 2 on Framing A #1, EMA 29** (`stage2-ex29a-ema29-s42`, from `8c9ac1d`) trained 20:22-21:02 UTC and was scored by 21:10 UTC. From audio it syncs worse than the first Stage 2 model: Sync-C 5.53 against 6.43 on the selection clip, 5.62 against 6.23 on the test clip, though the editor beats Union hole #1 with real codes. No mismatch was found. Its seed 43 (`stage2-ex29a-ema29-s43`, from `212ee29`, 21:20-22:05 UTC) repeats the drop (5.09 and 5.36). Stage 2 on Stable rectangle, Shape-judged 15% #1, EMA 49 drops alike (5.37 and 5.14), so the crop and the lower head are not the cause; Stage 2 on the self-only Stable rectangle #1, EMA 29 runs since 23:04 UTC to separate the mix from the alignment and hole ([EX-30](experiments/tickets/EX-30-stage-2-s-training-data/README.md)).
- **Trainer-2:** Framing B #1 (`ex29-b-lowerhead-sj15-s42`, [EX-29][ex29]) trained 2026-12-13 16:25 to 2026-12-14 09:08 UTC, from `9ca1ba0`; scored 14:05-17:00 UTC from `8a44498`: DA-03's pick is EMA epoch 44. Its test-clip follow-up (`ex29-b-follow-s42`, from `8a44498`) ran 17:08-17:54 UTC. Its picks on DA-04's held-out addresses (`ex29-heldout-score-b`, from `23381c7`) ran 17:53-20:00 UTC. Trainer-2 is idle.
- **The scorings started late:** the laptop lost its connection to the hosts from 00:51 to 14:05 UTC, so the chains could not see the runs end. Trainer-1 sat idle about 10 h, Trainer-2 about 5 h. Trainer-3 had nothing queued from 20:11 UTC: seed 43's test-clip reports waited on the pick, made at 14:15 UTC.
- **Trainer-3:** Framing A #2 (`ex29-a-lowerhead-sj15-s43`, [EX-29][ex29]) trains since 18:14 UTC, from `a6b5656`, about 10 h. DA-03's matrix on Framing A's selection and test clips (`da03-matrix-select-a`, `da03-matrix-test-a`, from `a6b5656`) ran 18:15-20:32 and 18:15-19:22 UTC ([DA-03][da03]). **LipsChange on real pairs on Framing A #1, EMA 29** (`ex33-real-a1-ema29-s42`, from `8c9ac1d`) trains since 20:29 UTC on another GPU, about 75 min; trained to 21:48 UTC and was scored 21:49-22:36 UTC. **Its first test passes:** four LipsChange checkpoints place 1st-4th of 34 by the 2026-12-14 rule, its base 5th. Sync is tied; it wins the seam (ΔE 2.33 against 4.04), lip colour and sharpness, and loses a little range, closures (0.67 against 0.76) and leak. On the test clip (`ex33-test-t3-a1`, 22:40-23:30 UTC) it is not reversed: LipsChange's checkpoints place 1st-5th of 9, the base 6th. Seed 43 runs from Framing A #2's pick, whose DA-03 scoring is chained after it (`da03-score-t3-ex29-a2`) ([EX-33](experiments/tickets/EX-33-lipschange-on-real-pairs/README.md)).
- **DA-03's rule of 2026-12-14 now has Framing A's thresholds** (the two matrices and the between-process measurement above). On them, Framing A #1's pick is still EMA epoch 29 (final 3.41 against EMA epoch 39's 3.77; `output/evaluation/da03/pick_ex29-a-s42-rule1214.md`). The leaderboard takes the rule's version (`5898233`); it restarts on Framing A once Framing A #2 is scored ([DA-03][da03]).
- **EX-28's next hole is approved** (Oliver, 2026-12-15): the lower head with the nose cut out (`fixed_lower_head10_raised16_nose`, 32.8% of Framing A's crop against 35.6%). Its two seeds train on Trainer-3 (above; [EX-28](experiments/tickets/EX-28-the-hole-s-shape/README.md)).
- **Disks grown** (Oliver, 2026-12-14): Trainer-2 to 500 GiB, Trainer-3 to 1,000 GiB, online ([DP-01][dp01]).
- **Finished since the last update:** both seed-43 combined runs scored and reported on the test clip. With the four runs ranked together, the 15% seeds place 1st and 3rd of 100 and the self-only seeds 9th and 30th, and the test clip does not reverse it: the rule is met ([EX-19][ex19]). LipsChange on real pairs #1 scored: parked, to be repeated on the chosen framing (Oliver, 2026-12-14).

**Decided by Oliver (2026-12-15):**
- **EX-28's nose cut is approved as drawn;** two seeds next ([EX-28][ex28]). He asked whether the lower head could be built from the face outline as the nose cut is: it already is. One frame's own lower face is 26.6% of the crop, the union over the frames' head turns and jaw 34.0%, mirrored 35.6%. A hole that follows the head's pose but not the jaw (about 30%) is proposed for after the nose cut's result.
- **More footage: 2009-2011 against all years** ([EX-27][ex27]): the 110 addresses of 2009-2011 against all 306, one seed each, at today's budget of about 570,000 samples drawn from the larger set; all 306 prepared once on Framing A. Code first: the reference from the frame's own video, fixed-length epochs, Framing A's hole kept, the split by address, the loader at 1.81 M frames.
- **The reference comes from the frame's own video** ([D7](research/DECISIONS.md#d7-the-reference-comes-from-the-frames-own-video)): at inference the reference is a frame of the clip being edited and the driver is audio.
- **EX-27's preparation on four GPUs, with a merge tool, and a latent cache filled on first use** instead of precomputed latents ([EX-27][ex27]).
- **Stage 2's drop from audio:** the diagnostic of the lips codes (do they carry head pose?) waits for models trained on the addresses; results on one video's models may not hold there ([EX-30](experiments/tickets/EX-30-stage-2-s-training-data/README.md)).
- **Proceed autonomously** on the agreed work (2026-12-15 morning; he checks in in the evening).

**Decided by Oliver (2026-12-14):**
- **Next on Framing A #1, EMA 29** ("yes go to all"): Stage 2 again, EX-33's LipsChange on real pairs again, EX-28's nose cut out of the lower-head hole (drawn for his approval before its runs), and more footage ([EX-27][ex27], "important for diversity").
- **Framing A is the framing** ([EX-29][ex29]): a 256 crop with the face at 0.8 of today's size, the chin and collar inside it. "For now Framing A seems to win out because its faster and our goal is still approaching real-time." The two framings are level within seed noise on the test clip; B keeps a little more of the lips' detail and leads on the selection clip, at 56% more compute per training epoch and about 1.56 times the pixels at inference. B is looked at again once Stage 1 trains on more footage ([EX-27][ex27]); a higher-resolution framing could later serve stronger GPUs, with its own trained models. On the held-out addresses (other days), Framing A's pick reads the higher sync of the two picks on all three clips (0.86, 0.80 and 0.68 of the truth against 0.76, 0.77 and 0.60), so they do not reverse the choice. The leaderboard restarts on Framing A.

**Decided by Oliver (2026-12-13):**
- **The combined model is the default and the baseline:** the stable-point crops, the Rectangle hole and the Shape-judged 15% mix ("we keep seeing it as a trend, it's always ahead; I think it's just better"). The 15% mix is adopted ahead of the rule's second seed; seed 43 confirms it on both clips, so the rule set before the runs is met (2026-12-14, [EX-19][ex19]).
- **EX-29's framings train with the lower-head hole, not the rectangle.** With the chin inside the crop, the rectangle would also cover the neck, collar and shoulders and leave the jaw line visible. Below the Rectangle hole's top line, the hole is every training frame's face outline, united, with a 10 px margin (`fixed_lower_head10_raised16`; 35.6% of crop A, 4.6% outside the face against the rectangle's 7.2%). The nose cut out of it is the next shape; bringing it in on turned heads is a later trade-off ([EX-29][ex29], [EX-28][ex28]).
- **Speed ideas are written down, not pursued** ([EX-34](experiments/tickets/EX-34-a-cheaper-crop-at-inference/README.md), parked under D6): a crop from the detector's own points, or a cheap detector with a hole that moves, which LipsChange would remove at inference.
- **Which model runs at inference is undecided:** the masked editor runs today because LipsChange has not yet matched its base's motion, not by a decision. Both cost the same per frame ([DECISIONS.md](research/DECISIONS.md)).
- **Quality before speed** ([D6](research/DECISIONS.md#d6-quality-before-speed)): the pipeline end to end with a measured baseline, then the audio-driven mouth at good quality; speed work after.
- **Stage 1.5: RS-08's single-character form is tried** ([EX-33](experiments/tickets/EX-33-lipschange-on-real-pairs/README.md)): real pairs from the character's own footage. EX-32 is set aside.
- **The held-out addresses** are reported as a view of their own beside the training session's clips, and both together ([DA-04][da04], step 8), from EX-29's rescoring.
- **Hyperparameters are ours to find** ([D5](research/DECISIONS.md#d5-hyperparameters-are-ours-to-find-not-the-papers-to-copy)): batch sizes, learning rates and windows by our own search once the recipe's structure is settled, not copied from v3.

**Decided by Oliver (2026-12-12):**
- **The stable-point alignment is adopted** ([EX-24][ex24]), and EX-29's two crops are fitted on it. It does not undo head turns (a rotation out of the image plane); those are left to the hole's shape ([EX-28][ex28]).
- **Rectangle hole is the default on today's crop** ([EX-25][ex25]), until the crop holds the chin; then EX-28 tries the half-moon in LatentSync's style, with the nose cut out, fitted to this character.

- **The training mix is settled by runs** ([EX-19][ex19]). Ranked among the union-hole runs alone, Shape-judged 15% and 20% tie with self-reconstruction alone and place first on both clips. So the combined model trains in both mixes, two seeds each. The rule, set before the runs: 15% is adopted only if both its seeds place above both self-only seeds by DA-03's rule on the selection clip, and the test clip does not reverse it. Otherwise self-reconstruction alone stays.

**The combined run, Stable rectangle:** the stable-point crops and the Rectangle hole together, on today's 256 crop (the chin still below it). It tests whether the two gains add up. If it outperforms, it is the model locked in on today's crop and EX-29's baseline.
- **Its data** is prepared on Trainer-3 (`combined-stable-data4`, from `47f71d4`, done 21:09 UTC). The rectangle refitted on the stable-point crops covers rows 127-255, columns 32-223 ([EX-25][ex25]).
- **Seed 42** of both mixes trained on Trainer-3 from `188b03b`. Stable rectangle #1 is scored: on its own crops of the selection clip its checkpoints take the first 14 places pooled with Aligned on stable points #1 and #2, with cross Sync-C 7.13-7.17 against 7.01-7.02, and the leak lower on every reader (FAN 0.022 against 0.034). Its range is a little smaller (spread ratio 0.88 against 0.91), and the larger hole costs as much image fidelity as on the five-point crops. Shape-judged 15% #1 gives the range back and adds to the sync: its checkpoints take the first 12 places against Stable rectangle #1's, with cross Sync-C 7.27-7.31, spread ratio 0.90-0.91, the leak as low or lower (FAN 0.004-0.021) and no measured cost. The test clip agrees: Stable rectangle #1 reads cross Sync-C 7.39-7.46 and its 15% mix 7.54-7.58, the highest of any model there, with the lowest MediaPipe and blendshape leaks; the z_lips gain adds at most 0.12-0.15. The rule needs seed 43 as well.
- **Seed 43** of both trains on Trainer-3: the Shape-judged 15% mix since 06:54 UTC, self-reconstruction alone since 07:36 UTC.
- **All four are scored** by about 21:00 UTC on 2026-12-13.

### Next

**Oliver's order (2026-12-12):**
1. Finish the runs in flight: Shape-judged 15% and 20% ([EX-19][ex19]; done 2026-12-12), Aligned on stable points ([EX-24][ex24]), and arm D ([EX-25][ex25]). Adopt EX-25's arm, with its second seed.
2. Then the critical path: the full pipeline, Stage 1, Stage 1.5 and Stage 2, run end to end and optimised. **The crop is reworked soon** (Oliver, 2026-12-12; [EX-29][ex29]): today's template leaves the chin below the crop in every frame. Once today's best choices are locked in, only the crop changes, two ways (a 256 crop with a smaller face, a 320 crop with today's face), and the better one is chosen. The leaderboard resets then. **Framing A is chosen** (Oliver, 2026-12-14): its second seed and the rule's thresholds on its crops run. It comes before Stage 2's data, so that Stage 2 is trained once (agreed, 2026-12-12). **The pipeline runs end to end** (2026-12-13): Stage 2's codes from audio drive the editor ([BUG-23](bugs/tickets/BUG-23-stage-2-sees-more-history-at-inference-than-in-training/README.md)'s video). Next is the audio-driven mouth's quality, from a measured baseline; optimising for speed comes after it ([D6](research/DECISIONS.md#d6-quality-before-speed)).
3. Then the hole's shape again ([EX-28][ex28]): on Framing A the lower head; the nose cut out of it is approved and runs next (Oliver, 2026-12-15).
4. More footage ([EX-27][ex27]), agreed 2026-12-14 ("important for diversity"): 2009-2011 against all years, once its code, screening and preparation are done.

The order before it is also Oliver's (December 2026). No ticket records it.

1. **The gain test** ([EX-09][ex09]). Oliver made the gain sweep the test every training fix gets (2026-12-10): a fix that works moves the best gain toward 1. If a gain is still needed, a tool sets it per model on the selection clip. The ticket does not say which model gets the sweep next.
2. **The seamless face, step 1** ([EX-19][ex19]): no training. For the cross pairs the dataset draws, measure how far frames A and B differ in skin colour and in head pose. The other half of step 1, the mask's leak, is answered by [EX-22][ex22].
3. **The colour experiments**, all at inference, no retraining:
   - LAB colour harmonisation after decoding ([EX-04][ex04]);
   - source latents outside the mouth ([EX-05][ex05]);
   - compositing, with the seam away from the lips ([EX-07][ex07]).

**Added by Oliver (2026-12-11):**
- **Now, beside the order above** (neither trains anything):
  - held-out addresses as extra test clips, from other days than the speech every model trains on ([DA-04][da04]);
  - comparison videos that cut to where two models differ most, zoomed on the mouth ([EX-26][ex26]).
- **The next batch of training runs** (the Stage 1 runs of EX-24 and EX-25) trains on the 4.7 minutes of `obama_bench_train`, so that they compare with every model trained so far (Oliver, 2026-12-11). More footage of the same character stays parked ([EX-27][ex27]).

**Against the tickets:**
- The experiments index ([Order](experiments/README.md#order)) also puts the steps without retraining first. It lists the gain test with EX-04, EX-05 and the first steps of EX-06, EX-10 and EX-22, and the seamless face's step 1 beside them. Oliver's order puts that step before the colour work.
- Compositing (EX-07) runs at inference too, but the index's list of cheap steps leaves it out.
- EX-04 runs on the Landmark-mask baselines' checkpoints, EX-05 and EX-07 depend on EX-02, and the index says the cheap experiments run on the baseline's checkpoints. Those are deleted. Which model they use instead is not recorded.

**After these** (from the tickets; no order set):
- Stage 2's data, then Stage 1.5 and Stage 2 on a fixed-mask Stage 1 ([EX-02][ex02]).
- A second run of each cross share at seed 43 (Cross-share 25% #2 to 100% #2), on hold until EX-19 shows whether the cross sample can be fixed ([EX-18][ex18]).
- The fp16 VAE ([EX-20][ex20]), agreed by Oliver. The rest of the experiments are proposed.

## The trained models

### Reading the numbers

- **Test clip:** `obama_bench_test`, 698 frames, never trained on. Every result is reported on it.
- **Selection clip:** `obama_bench_select`, 1,485 frames from the same address, never trained on or reported. Checkpoints are picked on it ([DA-03][da03]).
- **Two ways of scoring on the test clip:**
  - **Full clip:** the harness on all 698 frames ([EX-01][ex01]).
  - **Sync check:** the trainer's per-epoch check on the first 250 frames, also run offline on saved checkpoints. It has no seam ΔE, and its noise is larger. Its numbers do not compare directly with full-clip ones.
- **Sync-C:** SyncNet's lip-sync confidence against the driver's audio. Higher is better. The real footage scores 8.38 on the full test clip, 8.43 on its first 250 frames and 7.95 on the selection clip. Noise: 0.10 on the full clip, 0.18 on the first 250 frames ([EX-21][ex21]). Landmark-mask baseline #1 and #2 differ by 0.27 cross-driven, the seed noise ([EX-02][ex02]).
- **Spread ratio:** the output's range of mouth opening over the driver's, read by the FAN landmarker. 1 is the driver's full range; below 1 is a muted mouth. Seed noise: 0.031.
- **r with the driver:** the frame-by-frame correlation of the output's mouth opening with the driver's. 1 follows it exactly.
- **r with the edited frame:** the same against the frame being edited, the leak. Lower is better: the driver's own opening correlates 0.004 with the edited frames.
- **Seam ΔE inside:** the colour difference between output and source in a skin band just inside the mask's edge. 0 is no change.
- **Checkpoints a run keeps:** the live weights of the lowest validation loss and of the best self-driven sync, their EMA copies, the final weights, and the latest epoch's. From the fixed-mask runs on, also the EMA model of every 5th epoch.

### The runs

| Name (run folder) | What it tested | Mask | Cross share | EX-19 variant | Seed | Epochs | Commit | Host | Status | Checkpoints kept |
|---|---|---|---|---|---|---|---|---|---|---|
| Learning-rate check 1e-4 (`ex02-lr1e-4`) | The baseline's learning rate, 1e-4 (chosen) ([EX-02][ex02]) | landmark | 0 | | 42 | 10 | `fd67b80` | Trainer-1 | Deleted | None. No ticket records the deletion; the run is not on the hosts |
| Learning-rate check 2e-4 (`ex02-lr2e-4`) | The baseline's learning rate, 2e-4 ([EX-02][ex02]) | landmark | 0 | | 42 | 10 | `98e24b9` | Trainer-2 | Deleted | None, as above |
| Landmark-mask baseline #1 (`ex02-stage1`) | The baseline: the code as it was, bugs fixed ([EX-02][ex02]) | landmark | 0 | | 42 | 100 | `7a2b2e8` | Trainer-1 | Deleted (2026-12-09) | None. Scores, logs and videos kept |
| Landmark-mask baseline #2 (`ex02-stage1-seed43`) | The same, second seed ([EX-02][ex02]) | landmark | 0 | | 43 | 100 | `7a2b2e8` | Trainer-2 | Deleted (2026-12-09) | None, as above |
| LipsChange #1 (`ex02-lipschange`) | Stage 1.5: the LipsChange fine-tune of Landmark-mask baseline #1, epoch 33 (lowest validation loss) ([EX-02][ex02]) | none (whole frame) | | | none (the trainer takes no seed) | 10 | `11d63e9` | Trainer-2 | Deleted (2026-12-09) | None, as above |
| Union hole #1 (`ex22-stage1-fixed`) | One fixed mask region for every frame ([EX-22][ex22]); also EX-18's self-only arm | fixed | 0 | | 42 | 100 | `46e3c31` | Trainer-2 | Finished | 25: the six above and the EMA of every 5th epoch (EMA epochs 4 to 94). The pick, EMA epoch 29, is here only. Laptop: epoch 33 (lowest validation loss) and the EMA best-sync model |
| Union hole #2 (`ex22-stage1-fixed-seed43`) | The same, second seed ([EX-22][ex22]) | fixed | 0 | | 43 | 100 | `46e3c31` | Trainer-1 | Finished | 25, as above. Laptop: epoch 33 (lowest validation loss) and epoch 15 (best sync) |
| Cross-share 25% (`ex18-p025-s42`) | A quarter of the batches cross-reconstruction ([EX-18][ex18]) | fixed | 0.25 | | 42 | 38 of 100 | `bed983f` | Trainer-1 | Checkpoints deleted (2026-12-13) | None: excluded from selection, as no share of cross-reconstruction beat self-only (Oliver, 2026-12-13). Scores, logs and code kept |
| Cross-share 50% (`ex18-p050-s42`) | Half the batches cross, the alternating strategy ([EX-18][ex18]) | fixed | 0.5 | | 42 | 100 | `bed983f` | Trainer-1 | Checkpoints deleted (2026-12-13) | None: excluded from selection, as no share of cross-reconstruction beat self-only (Oliver, 2026-12-13). Scores, logs and code kept |
| Cross-share 75% (`ex18-p075-s42`) | Three quarters cross ([EX-18][ex18]) | fixed | 0.75 | | 42 | 100 | `bed983f` | Trainer-2 | Checkpoints deleted (2026-12-13) | None: excluded from selection, as no share of cross-reconstruction beat self-only (Oliver, 2026-12-13). Scores, logs and code kept |
| Cross-share 100% (`ex18-p100-s42`) | Cross-reconstruction only ([EX-18][ex18]) | fixed | 1 | | 42 | 100 | `bed983f` | Trainer-2 | Checkpoints deleted (2026-12-13) | None: excluded from selection, as no share of cross-reconstruction beat self-only (Oliver, 2026-12-13). Scores, logs and code kept |
| Blanked reference 100% (`ex19-v1-p100-s42`) | Variant 1, cross only: B's mouth blanked in the reference ([EX-19][ex19]) | fixed | 1 | 1 (reference blanked) | 42 | 100 | `a5a8cde` | Trainer-1 | Checkpoints deleted (2026-12-13) | None: excluded from selection, as variant 1 did not beat the whole-image perceptual term (Oliver, 2026-12-13). Scores, logs and code kept |
| Blanked reference 50% (`ex19-v1-p050-s42`) | Variant 1 with half the batches cross ([EX-19][ex19]) | fixed | 0.5 | 1 (reference blanked) | 42 | 100 | `b428133` | Trainer-2 | Checkpoints deleted (2026-12-13) | None: excluded from selection, as variant 1 did not beat the whole-image perceptual term (Oliver, 2026-12-13). Scores, logs and code kept |
| Shape-judged 50% #1 (`ex19-v2-p050-s42`) | Variant 2: on cross samples the mouth is judged by its shape alone ([EX-19][ex19]) | fixed | 0.5 | 2 (reference blanked, shape targets) | 42 | 100 | `0eb7d55` | Trainer-3 | Checkpoints deleted (2026-12-13) | None: excluded from selection, as a lower share placed higher (Oliver, 2026-12-13). Scores, logs and code kept |
| Shape-judged 50% #2 (`ex19-v2-p050-s43`) | The same, second seed ([EX-19][ex19]) | fixed | 0.5 | 2 | 43 | 100 | `0eb7d55` | Trainer-3 | Checkpoints deleted (2026-12-13) | None: excluded from selection, as a lower share placed higher (Oliver, 2026-12-13). Scores, logs and code kept |
| Shape-judged 25% #1 (`ex19-v2-p025-s42`) | Variant 2, a quarter cross ([EX-19][ex19]) | fixed | 0.25 | 2 | 42 | 100 | `0eb7d55` | Trainer-3 | Checkpoints deleted (2026-12-13) | None: excluded from selection, as a lower share placed higher (Oliver, 2026-12-13). Scores, logs and code kept |
| Shape-judged 25% #2 (`ex19-v2-p025-s43`) | The same, second seed ([EX-19][ex19]) | fixed | 0.25 | 2 | 43 | 100 | `1a9fb6f` | Trainer-2 | Checkpoints deleted (2026-12-13) | None: excluded from selection, as a lower share placed higher (Oliver, 2026-12-13). Scores, logs and code kept |
| Raised hole (`ex25-b-raised16-s42`) | A larger fixed hole: each column's top edge raised 16 rows, hiding the band under the nose ([EX-25][ex25]'s arm B) | `fixed_raised16` | 0 | | 42 | 100 | `2c60a37` | Trainer-1 | Finished (2026-12-11) | The six and the EMA of every 5th epoch |
| Aligned on stable points (`ex24-stable-align-s42`) | The crop fitted on seven points that do not move with the mouth, so its scale no longer follows the opening; data `obama_bench_*_stable` ([EX-24][ex24]) | fixed | 0 | | 42 | 100 | `297927e` | Trainer-1 | Finished (2026-12-12) | The six and the EMA of every 5th epoch; the non-EMA latest weights deleted |
| Aligned on stable points #2 (`ex24-stable-align-s43`) | The same, second seed ([EX-24][ex24]) | fixed | 0 | | 43 | 100 | `598f133` | Trainer-1 | Finished (2026-12-13 02:54 UTC); picked on its own crops of the selection clip (EMA epoch 29), repeating the first seed there and on the test clip | The six and the EMA of every 5th epoch; the non-EMA latest weights deleted |
| Rectangle hole (`ex25-d-rect130-s42`) | A larger fixed hole: the rectangle rows 130-255, columns 28-227, a flat top at the base of the nose ([EX-25][ex25]'s arm D) | `fixed_rectangle_raised16` | 0 | | 42 | 100 | `598f133` | Trainer-3 | Finished (2026-12-12) | The six and the EMA of every 5th epoch; the non-EMA latest weights deleted |
| Raised hole #2 (`ex25-b-raised16-s43`) | Raised hole, second seed ([EX-25][ex25]) | `fixed_raised16` | 0 | | 43 | 100 | `805f564` | Trainer-3 | Finished (2026-12-13 05:13 UTC); picked on the selection clip (EMA epoch 29), 11th of 467; on the test clip it repeats the first seed, 4th and 6th of 30 by the rule's reading. The first launch, from `598f133`, stopped at epoch 3 | The six and the EMA of every 5th epoch; the non-EMA latest weights deleted |
| Rectangle hole #2 (`ex25-d-rect130-s43`) | Rectangle hole, second seed ([EX-25][ex25]) | `fixed_rectangle_raised16` | 0 | | 43 | 100 | `598f133` | Trainer-3 | Finished (2026-12-13 04:35 UTC); picked on the selection clip (EMA epoch 29), 7th of 467; on the test clip it repeats the first seed, 7th-8th of 30 by the rule's reading | The six and the EMA of every 5th epoch; the non-EMA latest weights deleted |
| Shape-judged 20% (`ex19-v2-p020-s42`) | Variant 2, a fifth cross (Oliver's request, [EX-19][ex19]) | fixed | 0.2 | 2 | 42 | 100 | `598f133` | Trainer-3 | Checkpoints deleted (2026-12-13) | None: excluded from selection, as a lower share placed higher (Oliver, 2026-12-13). Scores, logs and code kept |
| Shape-judged 15% (`ex19-v2-p015-s42`) | Variant 2, 15% cross (Oliver's request, [EX-19][ex19]) | fixed | 0.15 | 2 | 42 | 100 | `297927e` | Trainer-2 | Finished (2026-12-12) | The six and the EMA of every 5th epoch; the non-EMA latest weights deleted |
| Shape-judged 75% (`ex19-v2-p075-s42`) | Variant 2, three quarters cross ([EX-19][ex19]) | fixed | 0.75 | 2 | 42 | 100 | `0eb7d55` | Trainer-3 | Checkpoints deleted (2026-12-13) | None: excluded from selection, as a lower share placed higher (Oliver, 2026-12-13). Scores, logs and code kept |
| LipsChange on Union hole #1, EMA 29 (`lipschange-uh1-ema29`) | Stage 1.5: the LipsChange fine-tune of Union hole #1, EMA epoch 29, with its lips encoder ([BUG-21][bug21]) | none (whole frame) | | | 42 | 10 | `1eba2e2` | Trainer-2 | Finished (2026-12-12); scored, 181st of 417 | Live best (the last epoch's weights), EMA best (EMA epoch 9), EMA epochs 1, 3, 5, 7 and 9, the last epoch's, and a copy of its lips encoder |
| Stage 2 on Union hole #1, EMA 29 (`stage2-uh1-ema29-s42`) | Stage 2: the first audio-to-z_lips model on this dataset, with Union hole #1, EMA epoch 29's lips encoder ([BUG-23](bugs/tickets/BUG-23-stage-2-sees-more-history-at-inference-than-in-training/README.md)) | | | | 42 | 1000 (3,000 steps) | `d9fcbb2` | Trainer-2 | Finished (2026-12-13); scored audio-driven on both clips | Lowest validation loss (epoch 120) and the last epoch's |
| Stable rectangle #1 (`combined-rect-stable-s42`) | The combined model: stable-point crops and the Rectangle hole, self-reconstruction alone ([EX-19][ex19]) | `fixed_rectangle_raised16` (refitted) | 0 | | 42 | 100 | `188b03b` | Trainer-3 | Finished (2026-12-13 07:22 UTC); picked on its own crops of the selection clip (EMA epoch 29). Pooled with Aligned on stable points #1 and #2 it takes the first 14 of 75 places | The six and the EMA of every 5th epoch; the non-EMA latest weights deleted |
| Stable rectangle, Shape-judged 15% #1 (`combined-rect-stable-sj15-s42`) | The combined model at Shape-judged 15% ([EX-19][ex19]) | `fixed_rectangle_raised16` (refitted) | 0.15 | 2 | 42 | 100 | `188b03b` | Trainer-3 | Finished (2026-12-13 08:25 UTC); picked on its own crops of the selection clip (EMA epoch 49). Its checkpoints take the first 12 places against Stable rectangle #1's, and the first 10 of 100 pooled with Aligned on stable points #1 and #2 | The six and the EMA of every 5th epoch; the non-EMA latest weights deleted |
| Stable rectangle #2 (`combined-rect-stable-s43`) | Stable rectangle, second seed ([EX-19][ex19]) | `fixed_rectangle_raised16` (refitted) | 0 | | 43 | 100 | `188b03b` | Trainer-3 | Finished (2026-12-13 17:41 UTC); scored: best place 9th of 100 with the four combined runs ranked together (EMA epoch 44); reported on the test clip (EMA 44 and 29) | The six and the EMA of every 5th epoch; the non-EMA latest weights deleted |
| Stable rectangle, Shape-judged 15% #2 (`combined-rect-stable-sj15-s43`) | The same mix, second seed ([EX-19][ex19]) | `fixed_rectangle_raised16` (refitted) | 0.15 | 2 | 43 | 100 | `188b03b` | Trainer-3 | Finished (2026-12-13 17:55 UTC); scored: best place 3rd of 100 with the four combined runs ranked together (EMA epoch 49), above both self-only seeds; reported on the test clip (EMA 49 and 29), where it does not reverse that | The six and the EMA of every 5th epoch; the non-EMA latest weights deleted |
| LipsChange on real pairs #1 (`ex33-real-sj15-s42`) | Stage 1.5 on real pairs: a donor frame's hole region pasted into the input, the real frame as the target, fine-tuned from Stable rectangle, Shape-judged 15% #1, EMA epoch 49 ([EX-33](experiments/tickets/EX-33-lipschange-on-real-pairs/README.md)) | none (whole frame) | | | 42 | 10 | `9ce082d` | Trainer-3 | Finished (2026-12-13 16:56 UTC); scored: best checkpoint 28th of 59 against its base's 1st. Parked; to be repeated on EX-29's chosen framing (Oliver, 2026-12-14) | All kept |
| Framing A #1 (`ex29-a-lowerhead-sj15-s42`) | EX-29's framing A: a 256 crop with the face at 0.8 of its size, the chin inside it, with the combined recipe ([EX-29][ex29]) | `fixed_lower_head10_raised16` | 0.15 | 2 | 42 | 100 | `9ca1ba0` | Trainer-1 | Finished (2026-12-14 03:49 UTC); scored, pick EMA epoch 29; followed up on the test clip; scored on the held-out addresses | The six and the EMA of every 5th epoch; the non-EMA latest weights deleted |
| Framing B #1 (`ex29-b-lowerhead-sj15-s42`) | EX-29's framing B: a 320 crop with the face at today's size ([EX-29][ex29]); gradient checkpointing, so batch 16 fits | `fixed_lower_head10_raised16` | 0.15 | 2 | 42 | 100 | `9ca1ba0` | Trainer-2 | Finished (2026-12-14 09:08 UTC); scored, pick EMA epoch 44; followed up on the test clip; scored on the held-out addresses | The six and the EMA of every 5th epoch; the non-EMA latest weights deleted |
| Framing A #2 (`ex29-a-lowerhead-sj15-s43`) | Framing A, second seed: with #1 the reference the leaderboard restarts on ([EX-29][ex29]) | `fixed_lower_head10_raised16` | 0.15 | 2 | 43 | 100 | `a6b5656` | Trainer-3 | Finished (2026-12-15 05:21 UTC); DA-03 scoring since 05:23 UTC | The six and the EMA of every 5th epoch; the non-EMA latest weights deleted |
| Nose cut #1 (`ex28-a-nose-sj15-s42`) | Framing A's recipe with the nose cut out of the lower-head hole ([EX-28](experiments/tickets/EX-28-the-hole-s-shape/README.md)) | `fixed_lower_head10_raised16_nose` | 0.15 | 2 | 42 | 100 | `e88bc1d` | Trainer-3 | Training (since 2026-12-15 03:50 UTC) | |
| Nose cut #2 (`ex28-a-nose-sj15-s43`) | The same, seed 43 ([EX-28](experiments/tickets/EX-28-the-hole-s-shape/README.md)) | `fixed_lower_head10_raised16_nose` | 0.15 | 2 | 43 | 100 | `e88bc1d` | Trainer-3 | Training (since 2026-12-15 03:50 UTC) | |
| Stage 2 on Framing A #1, EMA 29 (`stage2-ex29a-ema29-s42`) | Stage 2 on the new base: Framing A #1, EMA epoch 29's lips encoder, then scored audio-driven through that editor on Framing A's selection and test clips ([EX-30](experiments/tickets/EX-30-stage-2-s-training-data/README.md)) | | | | 42 | 1000 | `8c9ac1d` | Trainer-1 | Finished (2026-12-14 21:10 UTC); scored: from audio, Sync-C 5.53 on the selection clip and 5.62 on the test clip, against the first Stage 2 model's 6.43 and 6.23 | Lowest validation loss (epoch 140) and the last epoch's |
| Stage 2 on Framing A #1, EMA 29 #2 (`stage2-ex29a-ema29-s43`) | The same, seed 43: whether the drop from audio is beyond Stage 2's seed noise ([EX-30](experiments/tickets/EX-30-stage-2-s-training-data/README.md)) | | | | 43 | 1000 | `212ee29` | Trainer-1 | Finished (2026-12-14 22:05 UTC); scored: from audio, Sync-C 5.09 on the selection clip and 5.36 on the test clip: the drop repeats | Lowest validation loss (epoch 120) and the last epoch's |
| Stage 2 on Stable rectangle, Shape-judged 15% #1, EMA 49 (`stage2-sj15st-ema49-s42-r2`) | Stage 2 on the combined model, same training mix and stable points as Framing A, the face at today's size and the rectangle hole: separates the mix from the framing in Framing A's drop from audio ([EX-30](experiments/tickets/EX-30-stage-2-s-training-data/README.md)) | | | | 42 | 1000 | `c44d7ad` | Trainer-3 | Finished (2026-12-14 22:59 UTC); scored: from audio, Sync-C 5.37 and 5.14, like Framing A: the crop and the lower head are not the cause | Lowest validation loss and the last epoch's |
| Stage 2 on Stable rectangle #1, EMA 29 (`stage2-strect-ema29-s42`) | Stage 2 on the self-only combined model: separates the 15% mix from the alignment and hole in the drop from audio ([EX-30](experiments/tickets/EX-30-stage-2-s-training-data/README.md)) | | | | 42 | 1000 | `909f61f` | Trainer-3 | Finished (2026-12-14 23:52 UTC); scored: from audio, Sync-C 5.35 and 5.26, like the combined model: the mix is not the cause | Lowest validation loss and the last epoch's |
| Stage 2 on Rectangle hole #1, EMA 29 (`stage2-rect-ema29-s42`) | Stage 2 on the five-point crop with the rectangle hole, self only: whether the larger hole causes the drop from audio ([EX-30](experiments/tickets/EX-30-stage-2-s-training-data/README.md)) | | | | 42 | 1000 | `e88bc1d` | Trainer-3 | Finished (2026-12-15 04:41 UTC); scored: from audio, Sync-C 6.04 and 5.87 | Lowest validation loss and the last epoch's |
| Stage 2 on Aligned on stable points #1, EMA 29 (`stage2-stalign-ema29-s42`) | Stage 2 on the stable-point crop with the union hole, self only: whether the alignment causes the drop from audio ([EX-30](experiments/tickets/EX-30-stage-2-s-training-data/README.md)) | | | | 42 | 1000 | `e88bc1d` | Trainer-1 | Finished (2026-12-15 04:49 UTC); scored: from audio, Sync-C 5.78 and 5.72 | Lowest validation loss and the last epoch's |
| LipsChange on real pairs on Framing A #1, EMA 29 (`ex33-real-a1-ema29-s42`) | EX-33 repeated on the chosen framing: real pairs, fine-tuned from Framing A #1, EMA epoch 29 ([EX-33](experiments/tickets/EX-33-lipschange-on-real-pairs/README.md)) | none (whole frame) | | | 42 | 10 | `8c9ac1d` | Trainer-3 | Finished (2026-12-14 21:48 UTC); scored: its best checkpoints place 1st-4th of 34 by DA-03's 2026-12-14 rule, the base 5th, and the test clip does not reverse it; seed 43 next | All kept |

Left out: the hosts' smoke and throughput runs ([DP-01][dp01]'s `smoke-*`, [DP-02][dp02]'s `dp02-*`, [DP-03][dp03]'s `dp03-*`), short trainings that tested or timed the hosts.

### Their scores, cross-driven, on the test clip

| Model and checkpoint | Scored by | Sync-C | Spread ratio | r with the driver | r with the edited frame | Seam ΔE inside | Selection clip ([DA-03][da03]) |
|---|---|---|---|---|---|---|---|
| The real footage | full clip | 8.38 | 1 | 1 | 0.004 (the driver's own) | 0 | Sync-C 7.95 |
| Learning-rate check 1e-4 | | not scored | not scored | not scored | not scored | not scored | not scored |
| Learning-rate check 2e-4 | | not scored | not scored | not scored | not scored | not scored | not scored |
| Landmark-mask baseline #1, epoch 33 (lowest validation loss) | full clip, rescored at `bed983f` ([EX-22][ex22]) | 4.25 | 0.739 | 0.690 | 0.284 | 1.42 | not scored |
| Landmark-mask baseline #2, epoch 34 (lowest validation loss) | full clip, as above | 4.51 | 0.712 | 0.671 | 0.343 | 1.14 | not scored |
| LipsChange #1, epoch 9 (lowest validation loss, the last) / its EMA copy | full clip ([EX-02][ex02]) | 4.16 / 4.23 | 0.705 / 0.704 | 0.67 / 0.67 | 0.28 / 0.29 | 1.54 / 1.52 | not scored |
| **Union hole #1, EMA epoch 29: the pick** | full clip ([DA-03][da03]) | **6.59** | **0.830** | 0.886 | 0.189 | 1.24 | **1st of 50**, 0.60 ahead |
| Union hole #1, epoch 33 (lowest validation loss) | full clip ([EX-22][ex22]) | 6.45 | 0.790 | 0.887 | 0.181 | 1.33 | rank not given |
| Union hole #1, EMA, mean of epochs 91-100 | sync check ([EX-18][ex18]) | 6.33 | 0.738 | 0.880 | 0.142 | not scored | |
| Union hole #2, epoch 33 (lowest validation loss) | full clip ([EX-22][ex22]) | 6.59 | 0.791 | 0.871 | 0.176 | 1.20 | rank not given |
| Union hole #2, epoch 15 (best sync) | full clip ([EX-22][ex22]) | 6.79 | 0.888 | 0.882 | 0.166 | 1.44 | 13th of 50 by the rule; first head to head |
| Union hole #2, EMA, mean of the last 10 epochs | sync check ([EX-18][ex18]) | 6.20 | 0.715 | 0.872 | 0.148 | not scored | Union hole #2's best by the rule: EMA epoch 34, 5th of 50 |
| Cross-share 25%, EMA, mean of epochs 29-38 | sync check ([EX-18][ex18]) | 5.05 | not given | 0.47 | 0.58 | not scored | not scored |
| Cross-share 50%, EMA, mean of the last 10 epochs | sync check ([EX-18][ex18]) | 5.35 | 0.627 | 0.773 | 0.224 | not scored | Preliminary: its best is 73rd of 102 |
| Cross-share 75%, EMA, mean of the last 10 epochs | sync check ([EX-18][ex18]) | 6.03 | 0.710 | 0.881 | 0.166 | not scored | Preliminary: EMA epoch 64, 38th of 102 |
| Cross-share 100%, EMA, mean of the last 10 epochs | sync check ([EX-18][ex18]) | 2.40 | 0.957 | 0.100 | 0.121 | not scored | being scored; no result recorded |
| Blanked reference 100%, EMA epoch 100, the pool's reference | sync check, offline ([EX-19][ex19]) | 0.46 | 0.769 | 0.030 | 0.152 | not scored | being scored; no result recorded |
| Blanked reference 100%, EMA epoch 100, reference blanked | sync check, offline ([EX-19][ex19]) | 4.07 | 0.414 | 0.254 | 0.325 | not scored | |
| Blanked reference 50%, EMA, mean of epochs 91-100, the pool's reference | sync check ([EX-19][ex19]) | 5.82 | 0.705 | 0.827 | 0.184 | not scored | being scored; no result recorded |
| Blanked reference 50%, EMA epoch 100, reference blanked | sync check, offline ([EX-19][ex19]) | 3.83 | 0.495 | 0.163 | 0.593 | not scored | |
| Shape-judged 25% #1, 50% #1, 50% #2, 75% | | | | | | | test-clip readings in [EX-19][ex19] (2026-12-11) and on [the leaderboard](leaderboard.html)'s test tab |
| Shape-judged 25% #2, EMA epoch 49 (its own pick) | full clip ([EX-19][ex19]) | 6.62 | 0.812 | 0.873 | 0.188 | 1.21 | 38th of 334 (its best, EMA epoch 44, 37th) |
| Shape-judged 20%, EMA epoch 39 (its own pick) | full clip ([EX-19][ex19]) | 6.63 | 0.820 | 0.888 | 0.185 | 1.21 | 35th of 409 |
| Shape-judged 15%, EMA epoch 34 (its own pick) | full clip ([EX-19][ex19]) | 6.70 | 0.837 | 0.891 | 0.185 | 1.19 | 33rd of 409 |
| **Raised hole, EMA epoch 39** | full clip ([EX-25][ex25]) | **7.05** | 0.844 | 0.901 | **0.136** | 1.10 | 1st of 334; 11th of 409 |
| Raised hole, EMA epoch 24 (its own pick) | full clip ([EX-25][ex25]) | 7.12 | 0.859 | 0.900 | 0.152 | 1.10 | 8th of 334 |
| Rectangle hole, EMA epoch 39 | full clip ([EX-25][ex25]) | 7.08 | 0.866 | 0.892 | 0.168 | **0.88** | **1st of 409** |
| Rectangle hole, EMA epoch 24 (its own pick) | full clip ([EX-25][ex25]) | 7.33 | 0.880 | 0.899 | 0.149 | 0.92 | 2nd of 409 |
| **Aligned on stable points, EMA best** (the 26th epoch) | full clip, on its own crops (`obama_bench_test_stable`, whose real frames read Sync-C 8.28) ([EX-24][ex24]) | **7.41** | **0.942** | 0.910 | **0.099** | 1.14 | Not pooled (other images); 1st of its own 25 |

- **The pool's reference** is a frame of the character with its mouth, as in use. **Reference blanked** gives the editor the edited frame with its hole as the reference, as the Blanked reference runs' cross samples train.
- **The Learning-rate checks** have only the trainer's self-driven check, on the first 250 frames: Sync-C 7.46 at 1e-4 and 7.33 at 2e-4 after 10 epochs. The cross-driven check came later.
- **Union hole #1 and #2 beat Landmark-mask baseline #1 and #2** by about 2 Sync-C, eight times the seed noise. The leak falls but does not reach the driver's own level.
- **No Cross-share run beats Union hole #1** (6.33 on the sync check). Cross-share 75% comes closest.
- **The pick's spread ratio is 0.04 above Union hole #1, epoch 33 (lowest validation loss),** beyond seed noise. Union hole #2, epoch 15 (best sync) is higher still (0.888), but the rule ranks it 13th (section 5).

## Experiments without training

Each reuses a trained model, or none.

- **The mask diagnostic** ([EX-22][ex22] step 1, with [EX-02][ex02] step 4)
  - Model: Landmark-mask baseline #1, epoch 33 (lowest validation loss). Every frame of the test clip edited cross-driven under four masks.
  - Found: with the driver's mask in place of the edited frame's, r with the edited frame falls from 0.27 to 0.02, r with the driver rises from 0.69 to 0.92, and the spread ratio from 0.74 to 0.90. The mask's outline carries most of the leak.
  - Found: the mask alone predicts the edited frame's jaw opening (`jawOpen`, R² 0.70).
  - Found: a fixed mask on this model, trained with landmark masks, gives small, off-colour mouths (seam ΔE inside 4.45). That led to training Union hole #1 and #2.
- **The gain test** ([EX-09][ex09])
  - Models: Union hole #2, epoch 33 (lowest validation loss), then Union hole #1, epoch 33 (lowest validation loss). The sync check on all 698 frames, with gains on z_lips and on the mouth blendshapes.
  - Found: z_lips twice as far from its mean takes the cross-driven spread ratio from 0.79 to 1.00 (Union hole #2) and from 0.78 to 0.96 (Union hole #1). Sync-C rises from 6.60 to 7.18 and from 6.48 to 7.22. The mouth follows the edited frame less.
  - Found: gains on the blendshapes reach z_lips weakly. They raise the average opening past the driver's (1.07-1.09) and do not improve lip sync.
  - Found: the chin is below the crop on every frame; the lips stay inside it.
  - Found: z_lips ×2 moves the lips' colour by about 0.3 ΔE (Union hole #2's videos).
  - Oliver's viewing of Union hole #2's videos: z_lips ×2 and the blendshape gain ×2 look about equal; neither is discarded.
- **Metric validation** ([EX-21][ex21])
  - Model: none. Known changes applied to the real test clip: a narrowed mouth, colour, blur, JPEG, a held mouth, other audio.
  - Found: FAN's opening ratio (mean opening over the driver's) fails. It reads a narrowed mouth as about twice as narrowed, and blur as a closing mouth.
  - Found: the spread ratio passes under an amended criterion. Sync-C, Sync-D, the opening's r, LMD (lip landmark distance) and the seam ΔE pass with stated biases.
  - It set the noise floors every result is read against. The harness reports a blur-matched and a MediaPipe opening beside FAN's.
- **Richer mouth metrics** ([EX-23][ex23])
  - Model: none for the validation, run on both clips. Then the saved cross-driven videos of eight checkpoints: Landmark-mask baseline #1 and #2 at their lowest validation loss, and six of Union hole #1 and #2 (lowest validation loss, best sync, and the EMA best-sync model of each).
  - Found: the metrics separate the two masks in the direction the eye sees. Every Union hole video follows the driver more, and the edited frame less, than either Landmark-mask baseline video.
  - Found: colour separates nothing. The lips' ΔE against the edited frame is 1.47-1.82 for all eight, about what two frames of the clip differ by (1.66).
  - The blendshape spread and FAN's closures fail. The 51 metrics that pass are the ones the pick ranks on.
- **The baselines' checkpoints scored** (jobs `ex02-stage1-candidates-seed42` and `-seed43`, [EX-02][ex02])
  - Models: the six checkpoints each of Landmark-mask baseline #1 and #2 kept.
  - Found: no checkpoint escapes the muting: cross-driven spread ratio 0.67-0.75 in all twelve. The final epoch is about 0.5 Sync-C below the lowest-validation-loss epoch.
- **The fixed mask's checkpoints scored** (jobs `ex22-score-s42`, `ex22-score-s43`, `ex02-rescore-s42`, `ex02-rescore-s43`, [EX-22][ex22])
  - Models: the six kept of Union hole #1 and #2, and Landmark-mask baseline #1 and #2 at their lowest validation loss, again at the same commit.
  - Found: each of the twelve Union hole checkpoints beats each of the twelve Landmark-mask baseline checkpoints cross-driven: Sync-C 6.12-6.79 against 3.69-4.67.
- **The copy check** (job `ex18-copy-check`, [EX-18][ex18])
  - Models: Union hole #1, EMA epoch 20; Cross-share 75%, EMA epoch 32; Cross-share 100%, EMA epoch 48 (each run's EMA best-sync model). Each with the pool's reference and with it blanked.
  - Found: Cross-share 100% copies the reference's mouth (r 0.90 with the reference's opening). With the reference blanked, its mouth is almost shut.
  - Found: Union hole #1 does not depend on the reference's mouth. Cross-share 75% does not copy, but leans on a reference with a mouth: with it blanked, its range halves (spread ratio 0.36).
- **The Blanked reference runs' checkpoints, both references** (jobs `ex19-p100-sweep` and `ex19-v1-p050-s42-sync`, [EX-19][ex19])
  - Models: every kept EMA model of Blanked reference 100% and 50%.
  - Found: without B's mouth in the reference, Blanked reference 100% learns some lip sync (cross Sync-C 4.1, reference blanked), but its mouth follows the edited frame more than the driver.
  - Found: Blanked reference 50% follows the driver with the pool's reference (r 0.83-0.85). With the reference blanked, it takes the edited frame's mouth (r 0.59-0.66). The editor tells the two kinds of sample apart by the reference.
- **The pick** (jobs `da03-score-ex22-s42` and `-s43`, then `da03-score-t2-arms2`, [DA-03][da03])
  - Models: the 25 kept checkpoints each of Union hole #1 and #2, on the selection clip. Then the winner on the test clip.
  - Found: Union hole #1, EMA epoch 29 is first, 0.60 ahead, under every variant of the rule tried. Union hole #1 and #2, EMA epoch 4 are degenerate and rank last.
- **The selection-clip scoring of the finished Cross-share and Blanked reference runs** ([DA-03][da03]), running on Trainer-1 and Trainer-2. **Preliminary** (2026-12-10, 22:00 UTC):
  - pooled with Union hole #1's and #2's checkpoints, the best Cross-share checkpoint is Cross-share 75%, EMA epoch 64, 38th of 102;
  - Cross-share 50%'s best is 73rd;
  - Union hole #1, EMA epoch 29 stays first.

## Which model is current

**The rule** ([DA-03][da03]; the metrics are [EX-23][ex23]'s; set by Oliver on 2026-12-09, before any pick):
1. Score every kept checkpoint cross-driven on the selection clip.
2. Compare the output's mouth with the driver's on 51 metrics that passed validation, in four families:
   - shape (20): how open, how wide, how round, the lip contour;
   - motion (11): speed, lag, peaks, closures, flicker;
   - appearance (5): teeth, the dark inside of the mouth, lip colour;
   - leakage (15): the same readings against the edited frame, where lower is better.
3. Each metric ranks all the checkpoints. Two checkpoints closer than the metric's noise count as tied.
4. A family's score is the mean rank of its metrics. The final score is the mean of the four family scores. The lowest wins.
5. Sync-C, Sync-D and the image metrics are reported beside it, not ranked. The winner is then reported on the test clip.

**Today's pick: Union hole #1, EMA epoch 29** (`ex22-stage1-fixed`):
- The files are `visual_editor_ema_epoch029.pt` and `lips_encoder_ema_epoch029.pt`, on Trainer-2 only.
- On the test clip, cross-driven: Sync-C 6.59, spread ratio 0.830, r with the driver 0.886, r with the edited frame 0.189, seam ΔE inside 1.24.
- Against Union hole #1, epoch 33 (lowest validation loss), the pick has a wider range (0.830 against 0.790) and a smaller seam ΔE (1.24 against 1.33). Self-driven, its image is closer to the truth (PSNR 32.53 against 32.11 dB).

**The rule now ranks Rectangle hole, EMA epoch 39 first** (2026-12-13, 467 checkpoints of 20 runs; [DA-03][da03]). Rectangle hole #2's best is 7th, Raised hole's two seeds 10th and 11th, and Union hole #1, EMA epoch 29 88th. Both holes lower the leak and raise cross Sync-C on the test clip, and Oliver made Rectangle hole the default on today's crop (2026-12-12; [EX-25][ex25]). The combined model, Stable rectangle (stable-point crops with the Rectangle hole), is the candidate to lock in once its two seeds are scored ([EX-19][ex19]). Until then the current model stays Union hole #1, EMA epoch 29.

**The rule keeps the four families at equal weight** (Oliver, 2026-12-11).
- Taken head to head, Union hole #2, epoch 15 (best sync) beats every other checkpoint. It follows the driver more and leaks less, but its lip colour and teeth are worse (lip ΔE 4.43 against 3.59 on the selection clip), and the rule ranks it 13th.
- Oliver viewed what three weightings place 1st, 2nd, 4th and 6th. Union hole #1, EMA epoch 29 was clearly better than Union hole #2, epoch 15, and Union hole #2, epoch 15 looked worst at 4th by detail.
- Neighbouring EMA epochs of one run (27 against 29, 34 against 39) look the same ([DA-03][da03]).

## Open questions and decisions waiting on Oliver

- **The held-out addresses' place in the pick** ([DA-04][da04], step 8): decided by Oliver (2026-12-13). Every model is reported on three views: the training session's clips, the other days' clips and both together; a user with a fixed set of clips known at training time cares about the first, one who runs the model on unseen footage about the second. It lands with EX-29's rescoring; until then the pick stays on the selection clip. Related: whether more footage (EX-27, parked) comes before the recipe is locked in. Also: whether the harness turns cuDNN's benchmark mode off for FAN. Held off, the face boxes repeat exactly between processes and the landmarks flip a third as often, at no cost in speed, but FAN still does not repeat itself exactly; every reading would move within the noise, so the proposal is to do it with EX-29's rescoring ([DA-04][da04]). Oliver asked its cost (2026-12-13): none in speed (the boxes 2.6 s against 2.9 s, the landmarks the same); the scores before and after stop being comparable, and the tie thresholds' between-process term is measured again. It goes in with EX-29's rescoring.
- **Videos to look at** (Oliver asked to be reminded, 2026-12-13):
  - **Stage 1.5:** Union hole #1, EMA epoch 29 against its LipsChange fine-tune, cross-driven on the selection clip: `output/ec2/trainer-2/compare-t2-lipschange-uh1/output/lipschange-uh1-ema29_vs_base_cross_lips-3s.mp4`, and its frame browser beside it (`..._frames/index.html`). The numbers to compare are in [BUG-21][bug21]. Oliver looked (2026-12-13): the colour difference shows, but LipsChange's lips do not look clearly better than Union hole #1's, and the real lips look redder; blur may wash out the generated lips' colour while the measured colour matches. **Checked (2026-12-13):** blur does not explain it. Blurred to the generated mouth's sharpness (σ 1 px), the real lips' mean colour moves by ΔE 0.2 (a* −0.03; 300 frames of the selection clip) and looks the same. Measured against the edited frame's own lips, LipsChange's lips are the real colour (shift L* −0.4, a* +0.1, b* +0.6), and the base's are darker and more purple (L* −2.7, a* +1.7, b* −1.0). The driver is another moment: its open mouth shows the wet inner lip and the tongue, pinker than the outer lips, and the generated mouths show the shape without that pink interior, which no metric reads. Picture: `output/evaluation/lip_colour/lips_blur_check.png` (four frames: the edited frame, it blurred, the driver, Union hole #1, EMA 29 and LipsChange, EMA best).
  - **Stage 2:** its first model on this dataset: Union hole #1, EMA 29 given its own mouth codes, then codes from audio, then LipsChange given codes from audio, self-driven on the selection clip: `output/ec2/trainer-2/compare-t2-stage2-uh1/output/stage2-uh1-ema29_audio_vs_own-codes_self_lips-3s.mp4`. The numbers are in [BUG-23](bugs/tickets/BUG-23-stage-2-sees-more-history-at-inference-than-in-training/README.md).
- **Is LipsChange for us?** Oliver (2026-12-13): it should at least improve cross-driven sync and motion, and the colour win counts for little. In v3 LipsChange is the model that runs at inference; ours runs the masked editor, which nobody has decided (Oliver, 2026-12-13; a row of DECISIONS.md's deviations). Both cost the same per frame, so the choice is the image against the motion. Oliver (2026-12-13): LipsChange may give up some of its base's motion for quality, but should come as close to it as it can. The research (2026-12-13): v3's LipsChange is for running without a mask, and its own table shows cross-audio sync equal or a little lower with it (RS-07). Ours takes its base's output as the target and copies the mouth it sees, so it can approach its base's motion but not pass it (RS-08). **Decided by Oliver (2026-12-13):** try RS-08's single-character form ([EX-33](experiments/tickets/EX-33-lipschange-on-real-pairs/README.md)); EX-32 is set aside. **Seed 42's result (2026-12-13):** by DA-03's rule its best checkpoint is 28th of 59, its base 1st, so the rule parks it. But it comes within Sync-C 0.04 and spread ratio 0.015 of its base, leaks a little more (r 0.036 against 0.020), and halves the seam's colour error (ΔE 1.30 against 3.04), which the rule does not rank. **Decided by Oliver (2026-12-14):** repeat it on EX-29's chosen framing, where the base changes anyway: "right now it offers no advantage, but that may change based on what we do with the framing." Video: `output/ec2/trainer-3/compare-t3-ex33-s42/output/ex33-s42_vs_base_cross_lips-3s.mp4`. Three research tickets report on it: what it is for in the paper ([RS-07](research/tickets/RS-07-what-lipschange-is-for/README.md)), why ours moves the mouth less ([RS-08](research/tickets/RS-08-why-our-lipschange-moves-the-mouth-less/README.md)), and PAPER.md's addendum checked against v3 ([RS-09](research/tickets/RS-09-paper-md-s-addendum-checked/README.md)).
- **Which hole replaces Union hole #1:** decided by Oliver (2026-12-12): Rectangle hole, on today's crop ([EX-25][ex25]). Both second seeds repeat their first (2026-12-13): by DA-03's rule Rectangle hole's seeds place 1st and 7th of 467, Raised hole's 10th and 11th.
- **The reference's mouth blur** ([EX-10](experiments/tickets/EX-10-the-reference-must-not-supply-the-mouth/README.md)): Oliver asked (2026-12-13) whether blurring the reference's mouth in training (σ up to 15 px, in 80% of batches) was ever shown to help. It was not: it is an incumbent without a recorded reason (D4), and EX-10's first step, measuring whether the editor copies the reference's mouth at all, never ran. DA-04's probe found the reference barely matters (another day's references moved no reading by more than 0.03). Proposal: EX-10 step 1 (no training, about a GPU hour); then, if the reference barely matters, the blur off on the combined model, two seeds. **Oliver (2026-12-14) doubts the step on one session's footage:** the look is the same in every training frame, so the model can memorise it and has no need of the reference; on footage whose look changes from day to day the reference may matter more. So EX-10 waits on a model trained on more footage ([EX-27][ex27]); his question whether that comes now is below.
- **Sharpness and the seam's colour join the pick rule** ([DA-03][da03]): decided by Oliver (2026-12-14). He judged the weightings' choices by the mouth's detail, and EX-33 showed the rule blind to the image gains of LipsChange. Coded and tested (`4ad0165`, `pick.py --rule 2026-12-14`): the lips' sharpness ratio (nearest 1) and the seam ΔE inside the hole's edge (lowest) join appearance, 1/28 of the final score each. Their tie thresholds come from EX-23's matrix, run again on the chosen framing, where the between-process term is measured again with FAN's benchmark mode off; until then `--image-trial` shows them beside the 2026-12-09 rule. Oliver (2026-12-14): the seam ties within measurement noise; 1/28 each for now; sharpness counts now, read cross-driven: his doubt was about footage from other days, which the rule does not read (DA-04's held-out clips). The version stands as coded; it is used once its thresholds are measured on the chosen framing.
- **After the Shape-judged runs** ([EX-19][ex19]). With the same hole and crop, Shape-judged 15% and 20% tie with self-reconstruction alone (Union hole #1) and place first among those runs: less leak on the selection clip, a little less motion. Cross samples with the larger holes or the stable-point crop are not tested. With the reference blanked, their mouth no longer leans to the edited frame, so variant 1's lean came from the perceptual terms. In use every arm leaks as much as Union hole #1, so that leak comes from the face around the hole (EX-24, EX-25). Open:
  - why the 50% and 75% arms keep the mouth almost shut and still when the reference is blanked. The ticket's guess is that the editor paints, for the shape judge alone, what reads as A's mouth; that is not checked;
  - whether variants 3-7 run at all;
  - a second run of each cross share at seed 43, on hold ([EX-18][ex18]);
  - the form of the cross samples' reference for production: blanked, blurred, or another frame of the pool, left as "a later choice" ([EX-19][ex19]).
- **The edited frame's remaining leak** (r 0.17-0.23 with the edited frame for Union hole #1 and #2). Two experiments ran their steps without training on 2026-12-11, with Union hole #1, EMA epoch 29:
  - **The visible face carries all of it.** With the whole visible face swapped for another moment's, the leak moves to that moment ([EX-25](experiments/tickets/EX-25-a-larger-hole/README.md)).
  - **Most of it comes from the band just above the hole** (the nose's base, 4.9% of the crop): about half on the test clip, almost all on the selection clip. The cheeks beside the hole carry none (EX-25).
  - **The crop's alignment carries part of it.** The crop's fit rests on the mouth corners in most frames, and re-aligned on the eyes and the nose bridge, the leak about halves and cross Sync-C rises by 0.25-0.32 on both clips ([EX-24](experiments/tickets/EX-24-an-alignment-that-ignores-the-mouth/README.md)).
  - **Training:** Oliver approved both on the current footage (2026-12-11), and adopted both (2026-12-12). The larger holes lower the leak beyond seed noise on both clips (EX-25, above). The model trained on crops aligned without the mouth, Aligned on stable points, lowers the leak to 0.099 on the test clip and raises cross Sync-C to 7.41; its second seed repeats it on the selection clip (EX-24).
  - Neither aims at zero leak: each change is judged on sync, the mouth's range, the seam and a visual check, because the new mouth must still fit the head around it (Oliver, 2026-12-11).
- **More footage for Stage 1** ([EX-27][ex27]): every model memorises its 4.7 minutes from about epoch 33 on (Union hole #1: training loss −18% from there to epoch 99, validation loss +3.5%), and every clip it is measured on comes from the same speech. Parked by Oliver (2026-12-11) until the experiments on the current footage are done. **Oliver asks (2026-12-14) whether it comes now, with the crop rework**, also because the reference may matter only on footage whose look changes (EX-10). **Agreed by Oliver (2026-12-14): "4 is important for diversity".** Scoped on Framing A: today's budget is 11 h a run whatever the footage (each frame seen 0.3 times on all years), one pass over all years about 36 h on one GPU; preparation about 15 GPU hours (about 4 h on Trainer-3's four GPUs), 117 GB; about a day of code first, the reference drawn from the frame's own address above all. He asked whether all 310 are needed, as they span 2009-2016. **Decided (2026-12-15):** the years near the benchmark's (2009-2011, 110 addresses) against all years (306) at the same budget, one seed each, the reference from the frame's own video (D7). The code is being written.
- **The fixed mask's cost in self-driven image fidelity:** whole-crop PSNR 1.6-1.7 dB lower, LPIPS 0.005-0.006 higher. Left to later tickets ([EX-22][ex22]).
- **The colour on the selection clip:** lip ΔE 3.3-4.4 cross-driven and as high self-driven, against about 1.6 on the test clip ([DA-03][da03]). No ticket looks into it.
- **A per-model gain tool**, set on the selection clip, "likely to be built". No ticket yet ([EX-09][ex09]).
- **Two metric changes,** batched with the next change to the metrics: a pooled blendshape spread, and teeth and cavity read only where both mouths are open. Each needs the validation rerun on both clips ([EX-23][ex23]).
- **Which clip the trainer's sync check reads.** DA-03 says runs from there on validate on the selection clip. The Shape-judged runs validate on the test clip, as the Cross-share and Blanked reference runs did.
- **Which model the colour experiments run on:** EX-04 names the Landmark-mask baselines' checkpoints, which are deleted; EX-05 and EX-07 depend on EX-02 too.
- **Stage 2** ([EX-02][ex02]): every training address's offset is measured; 306 are trusted, and the 4 untrusted are left out (decided). Preparing all 310 takes about 15 h on one L40S and about 117 GB on Trainer-1. Which fixed-mask Stage 1 it builds on is not recorded.
- **The research question** (fix, change or replace this design) has no recorded answer in [DECISIONS.md](research/DECISIONS.md). The work so far fixes and changes this design, as RS-02 recommends.

[ex01]: experiments/tickets/EX-01-an-evaluation-harness/README.md
[ex02]: experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md
[ex04]: experiments/tickets/EX-04-lab-colour-harmonisation-after-decoding/README.md
[ex05]: experiments/tickets/EX-05-source-latents-outside-the-mouth/README.md
[ex07]: experiments/tickets/EX-07-compositing-where-the-seam-sits/README.md
[ex09]: experiments/tickets/EX-09-can-the-editor-open-the-mouth-wider/README.md
[ex17]: experiments/tickets/EX-17-train-as-long-as-the-paper/README.md
[ex18]: experiments/tickets/EX-18-self-reconstruction-against-cross-reconstruction/README.md
[ex19]: experiments/tickets/EX-19-a-seamless-face-without-a-muted-mouth/README.md
[ex20]: experiments/tickets/EX-20-an-fp16-vae/README.md
[ex21]: experiments/tickets/EX-21-do-the-metrics-measure-what-they-claim/README.md
[ex22]: experiments/tickets/EX-22-the-mask-must-not-tell-the-mouth/README.md
[ex23]: experiments/tickets/EX-23-the-mouth-against-the-drivers-by-more-than-its-opening/README.md
[ex24]: experiments/tickets/EX-24-an-alignment-that-ignores-the-mouth/README.md
[ex25]: experiments/tickets/EX-25-a-larger-hole/README.md
[ex26]: experiments/tickets/EX-26-comparison-videos-that-show-where-models-differ/README.md
[ex27]: experiments/tickets/EX-27-stage-1-on-more-footage-of-the-same-character/README.md
[ex28]: experiments/tickets/EX-28-the-hole-s-shape/README.md
[ex29]: experiments/tickets/EX-29-a-crop-with-room-below-the-chin/README.md
[ex30]: experiments/tickets/EX-30-stage-2-s-training-data/README.md
[ex32]: experiments/tickets/EX-32-lipschange-trained-longer/README.md
[da01]: data/tickets/DA-01-the-obama-addresses-on-the-trainers/README.md
[da02]: data/tickets/DA-02-each-videos-audio-video-offset/README.md
[da03]: data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md
[da04]: data/tickets/DA-04-held-out-addresses-as-test-clips/README.md
[bug21]: bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md
[dp01]: deployment/tickets/DP-01-an-ec2-host-as-a-second-training-target/README.md
[dp02]: deployment/tickets/DP-02-training-throughput-on-the-t4-hosts/README.md
[dp03]: deployment/tickets/DP-03-a-better-gpu-for-the-money/README.md
