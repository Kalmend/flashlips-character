# EX-28: The hole's shape

| | |
|---|---|
| **Type** | Experiment (Stage 1 runs with fixed holes of other shapes) |
| **Category** | Lips representation and expressiveness |
| **Source** | Oliver (2026-12-12): many published editors use a "half-moon" hole, flat on top and round below (LatentSync's, for one), where ours is curved on top; the round bottom may keep background out. Further mask experiments come after the full pipeline, in this ticket. The research: [RS-06](../../../research/tickets/RS-06-the-hole-s-shape/README.md); [COHESION.md](../../../research/COHESION.md) §2-3 (the masks of about 20 editors) |
| **Depends on** | The larger hole ([EX-25](../EX-25-a-larger-hole/README.md): arm D's result and the arm adopted), RS-06, and the full pipeline (Stage 1, 1.5 and 2) running end to end |
| **Related** | The fixed mask ([EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md)), the alignment ([EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md)), compositing ([EX-07](../EX-07-compositing-where-the-seam-sits/README.md): where the seam sits in the full frame) |
| **Baseline** | The arm EX-25 adopts, at its picked checkpoint |
| **Estimate** | Code: a shape is one more entry in `models/editor_mask.FIXED_REGIONS` and its latents (EX-25's code). Then a Stage 1 run per shape, about 10 h |
| **Status** | Done for now (2026-12-15): **the nose cut is not adopted.** By the rule set before the runs, both its seeds had to place above both Framing A seeds on the selection clip; they place 33rd and 45th of the four runs' 100 checkpoints, Framing A #1 and #2 1st and 14th. It leaks more of the edited frame's mouth (FAN r 0.031-0.038 against 0.007-0.009), as EX-25's probe of the band at the nose's base predicted; sync and the seam are level. The lower head stays Framing A's hole. A hole that follows the head's pose is unlikely to pay after this result (2026-12-15 below); no next shape is set. The work halted the same day |

## Motivation

**Two things set a hole's shape, and the half-moon differs from ours in both.**
- **The top edge.** The half-moon's is flat across the face. Union hole #1's sits under the nose in the middle (row 146 of the 256-row crop) and slopes down over the cheeks to row 209 at its sides ([EX-25](../EX-25-a-larger-hole/README.md), Motivation).
- **The bottom.** The half-moon rounds off above the crop's bottom and leaves out its corners (background, neck, collar). Ours runs to the crop's bottom between columns 28 and 227.

**What EX-25 has measured about the top edge.**
- In Step 2 the band just above the hole carried most of the edited frame's mouth (the leak): the nose's base and tip, which move with the opening. The cheeks beside the hole carried none of it, on either clip.
- Raised hole (arm B) lifts the top edge by 16 rows, to row 130 in the middle, and hides the nose's base. It halved the leak and raised cross-driven Sync-C (test clip 6.59 → 7.05). Lip colour, seam and self-driven image got worse, most on the selection clip.
- Arm D, the rectangle from row 130 down, is a flat top: it also hides the cheeks beside the sloping sides. Its result, against B's, says whether a flat top adds anything once the nose's base is hidden.

**What the bottom may change.** A round bottom leaves the corners to the real frame, so there is less to generate and to learn. Oliver expects better fidelity from it. The risk is the chin: the hole must contain it at the widest opening, or the chin's outline outside the hole tells the editor how open the edited frame's mouth is.

**The mask Oliver sent** (said to be LatentSync's, 256 × 256): a half disc, 19.3% of the crop, rows 128-217 (50-85% of the height), columns 39-217. COHESION.md records LatentSync 1.6's mask as 40.7% of its crop, rows at 37-95% of the height. [RS-06](../../../research/tickets/RS-06-the-hole-s-shape/README.md) found it is `mask3.png`, the smallest of LatentSync's four masks, which no config loads; LatentSync trains and runs with `mask.png` (40.7%), which covers the cheeks up to the nose's middle and leaves the nose visible.

## For now (Oliver, 2026-12-12)

Arm D's result stands in for a half-moon's: on this footage the two share the flat top, and they differ in the bottom corners. The caveat: a half-moon has less to generate than the rectangle, so it will probably have better fidelity.

## Oliver's proposal: a half-oval fitted to the character (2026-12-12)

One character means the hole can be fitted to its landmarks once: a flat top line, and a half-oval below it just large enough to contain the jaw and chin in every frame. It stays static, and it knows the character.

**The fixed region is already half of this.** It is the union of every training frame's mouth-and-jaw hull (InsightFace points 52-71, 0, 4-8 and 20-24), grown by 20 px and mirrored (`mask_generator.fixed_region`). Its curved top is the mouth's hull; the proposal replaces it with a fitted simple shape.

**Fitted on today's crop** (2026-12-12, laptop, CPU; the 5,688 training frames of `obama_bench_train`; a half-ellipse centred on the crop with its flat top at row 130, the smallest that contains each set; picture: `output/evaluation/ex28/half_oval_fits.png`, gitignored):

| What the half-oval must contain | Its share of the crop | Its bottom row |
|---|---|---|
| The fixed region (the hulls grown by 20 px) | 39.0% | columns 28-227 |
| The hulls grown by 10 px | 34.9% | columns 38-217 |
| The hulls, not grown | 31.0% | columns 49-206 |

Arm D's rectangle is 38.5%, Raised hole 33.1%.

- **In this crop the half-oval turns into the rectangle.** The chin point lies below the crop's bottom edge in every training frame (rows 256-314 of 256; [EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md) found the same on every clip), and the face is still wide at that edge. A half-ellipse that contains the jaw there needs nearly vertical sides: the best fits are 500-600 rows tall, so their curve lies far below the crop. V
- **What shrinks it is the margin, not the shape:** 39.0% with today's 20 px, 31.0% with none. V
- **So the half-moon's advantage needs the chin inside the crop.** A crop with room below the chin (a smaller face scale in the alignment, EX-09's step 3, set aside there because it changes every latent) would let the half-oval round off under the chin and leave the corners real. I
- **The same edge matters for the full pipeline.** The hole runs to the crop's bottom edge, which crosses the chin. Pasted back into the full frame, the jaw below the crop stays the edited frame's; where the new mouth opens wider or less than the old one, the chin may not meet at that edge ([EX-07](../EX-07-compositing-where-the-seam-sits/README.md), compositing; not measured). I

**Oliver's correction (2026-12-12): the lower head, not a fitted curve.** The hole should cover the whole lower head below a flat line, bounded by the head's outline (InsightFace points 0-32: the chin, the jaw, and the face's sides up to about eye level), not by the mouth-and-jaw hull above; the bottom need not be a simple shape. Only the top line is a choice: how much of the nose and the cheeks it takes.

On today's crop (the same frames; picture: `output/evaluation/ex28/lower_head.png`, gitignored; Union hole #1's hole always included):

| Top line | Margin | Share of the crop | Beyond arm D's rectangle |
|---|---|---|---|
| Row 130 (arms B and D) | 0 px | 42.8% | 4.4% |
| Row 130 | 10 px | 46.7% | 8.3% |
| Row 146 (Union hole #1's top) | 0 px | 36.8% | 3.3% |

- At row 130 the outline spans columns 5-250: the face's sides, the ears' lower parts and some background beside them. At the crop's bottom it spans columns 30-225, against the rectangle's 28-227: the chin is below the crop, so the outline's narrowing under the chin is cut off. V
- **Where the nose sits** (per frame over the training frames): the nose's wings (points 77 and 83) at rows 137-153, median 144; its base (78-80, 84-85) at rows 145-168, median 155. A line at row 130 takes the nose's tip and wings in every frame; Union hole #1's row 146 is at the wings. V
- In EX-25's Step 2 the band at rows 130-145 (the nose's base and tip) carried most of the leak and the cheeks beside the hole none, so a line above the nose's wings may add image cost without leak. I

**Oliver's review of the picture (2026-12-12):**
- **The region is wider than any frame needs.** The crop's alignment centres the eyes, the nose and the mouth; when the head is turned, the face's outline sits off-centre. Over the training frames the outline's centre is at column 120 (median; the crop's centre is 127.5), and the nose's base sits a median 9.6 px right of it: the head is turned a little in most frames. Frame 4199 is one of the furthest, at column 108. The mirror image the flip augmentation needs then covers both sides. V (computed)
  - Covering the outline in fewer than all frames shrinks it: 42.4% of the crop for every frame, 41.4% for 99.9%, 39.7% for 99%, 39.0% for 98% (row 130 down, mirrored; at the bottom row columns 40-215, 46-209, 55-200, 62-193). The frames it leaves out show their jaw line. V (computed)
  - Another way: mask flipped samples with the mirrored region instead of making the region symmetric. The hole then need not cover both sides; each orientation's hole is still fixed. I
- **The chin needs a margin.** The outline's landmarks lie on the chin line only roughly, so the hole cuts into the chin without one. The 10 px margin above is a first value.
- **The nose (Oliver):** if covering the nose's base turns out to give no sync, make this character's hole with the nose cut out, as LatentSync's notch does, from its nose landmarks.

**The direction (Oliver, 2026-12-12):** Rectangle hole is the default until the crop holds the chin. Then the half-moon in LatentSync's style, with the nose cut out, fitted to this character: one character lets the hole be computed from its own landmarks once (the lower head below a flat line, as above, with the nose's notch from the nose's landmarks).

**Head turns.** EX-24's stable-point alignment holds the face's scale (eye-corner distance sd 0.47 px against 2.57) but not its turn: a turn of the head is a rotation out of the image plane, which the crop's similarity transform cannot undo. With it, the outline's centre still varies with the turn (sd 4.8 px against 5.3; r −0.99 with the nose's offset from it), and the lower-head hole that covers every frame shrinks only from 42.4% of the crop to 40.2% ([EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md), 2026-12-12). V (computed). The ways to stop paying for the turn, none tried:
- **Centre the template on the outline** (EX-29): removes the constant part, a median 9.6 px. I
- **The mirrored hole for flipped samples** instead of a symmetric one (above). I
- **A smaller hole on turned heads** (Oliver, 2026-12-13): not all of a turned jaw may need covering, so the hole could be brought in a bit and leave the jaw line of the widest turns visible. A trade-off of leak against quality, for later. I
- **A hole that moves with the turn** (Oliver, 2026-12-13: where a dynamic hole comes in later, once the fixed shapes are settled): shift a fixed shape sideways in each frame by the head's turn, read from the eyes and the nose bridge, which do not move with the mouth. A full 3D head fit is not needed for a sideways shift, since the outline's centre follows the 2D turn reading (r −0.99). The hole would then carry the head's pose, which the visible face shows anyway, and nothing of the mouth, as long as the reading uses no point that moves with the mouth. I

## Why the chin is not in the crop

The five-point alignment (`face_extraction.CANONICAL_LANDMARKS_5_NORMALIZED`, in the code since its first commit) puts the eyes at 35% of the crop's height, the nose's tip at 55% and the mouth's corners at 75%. That leaves 64 px below the corners. In the training frames the chin is a median 79 px below them, and up to 120 px when the mouth is wide open, since the fit also rests on the mouth's corners and zooms in on an open mouth ([EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md)). So the chin is below the crop in every frame. V. EX-24's stable-points alignment keeps the same placement on average, on purpose, so that the fixed region keeps its place. V

**The fix:** a template with room below the chin ([EX-29](../EX-29-a-crop-with-room-below-the-chin/README.md)). With the chin at its lowest about 10 px above the edge, the face is about 0.8 of today's size in a 256 crop, so the mouth gets about 20% fewer pixels across; or the crop grows (320 px keeps the face's size and changes the latent grid from 32 to 40). I. Either one re-prepares every crop and latent and retrains every model.

## What to try (when it is picked up)

1. **The crop with the chin inside it,** if the full pipeline's re-preparation has not already made that change.
2. **Oliver's lower-head hole on that crop:** every training frame's head outline below a flat line, united and mirrored, at two margins. The line read from the nose's landmarks: at the nose's wings, and higher. Read against the adopted arm and arm D.
3. **From [RS-06](../../../research/tickets/RS-06-the-hole-s-shape/README.md) §7:**
   - before any run, the image cost of the hole's part outside the face below the mouth (collar and background, about 5% of the crop), read from existing renders with `hole_cost`: it bounds what any round bottom can save;
   - if EX-24's alignment is adopted, LatentSync's notch (the cheeks covered up to the nose's middle, the nose visible down to its base) against a hole that covers the nose's base;
   - not LatentSync's half-moon itself (`mask3.png`): the worst sync of its own ablation, never trained on, and in this crop it leaves the jaw line visible in every frame.

Each shape is measured as EX-25's arms are: the leak and Sync-C cross-driven, the spread ratio, DA-03's rule on the selection clip, the image cost by region (`evaluation/hole_cost.py`: the band each shape adds, the hole they share, the face outside both), and the seam.

## Done when

- Each shape's leak, sync and image cost are read on both clips, beside the adopted arm's.
- Oliver has chosen the shape, or kept the adopted arm's.

## 2026-12-14: the nose cut out of the lower head

**Oliver (2026-12-14):** go. The nose is cut out of the lower-head hole, and the shape is drawn on Framing A's frames for his approval before any run; then two seeds.

**The shape** (`fixed_lower_head10_raised16_nose`; `models/editor_mask.py`, `training/mask_generator.nose_notch`):
- It is the lower head, Framing A's hole, less a notch.
- The notch is every training frame's nose as a polygon: InsightFace points 72 and 75-85, from the bridge's top down past the wings to the centre of the base, and back up (`NOSE_POLYGON`).
- These polygons are united and mirrored, except where they meet a frame's mouth-and-jaw hull or its mirror image.
- The hole stays fixed and symmetric, and every frame's mouth stays inside it.

**On Framing A's 5,688 training frames** (picture: `output/evaluation/ex28/nose_cut.png`; numbers: `nose_cut.json` beside it; both gitignored):

| | Lower head | With the nose cut out |
|---|---|---|
| Share of the crop | 35.6% | 32.8% |
| Top row | 110 | 110; the notch takes 58 px of it |

- **The notch:** 2.8% of the crop, rows 110-140, columns 93-162. V
- **Where the nose sits:**

  | Part | Rows | Median |
  |---|---|---|
  | Tip | 107-129 | 118 |
  | Wings | 118-132 | 125 |
  | Base | 125-143 | 133 |
  | The upper lip's top | 140-163 | 152 |

  So the hole's top line (row 110) crosses the nose near its tip, and the whole nose below it was generated until now. V
- **Where the cut stops:**
  - In each frame the nose's base sits at least 12 px above the upper lip (median 18).
  - Across frames, though, the lowest nose base lies below the highest upper lip, so the union of the noses and the union of the mouths overlap.
  - The notch stops at the mouths. In 10% of the frames a point of the nose's wings or base therefore lies inside the hole, by a few pixels: frame 4799 in the picture. V
- **The mirror:** the nose's base sits a median 5 px right of the face outline's centre (the head is turned a little in most frames). The mirrored notch is therefore wider than any one nose, and leaves some cheek beside the nose's left side to the frame. V

**What it risks.**
- In the five-point crops, EX-25's Step 2 found that the band at the nose's base and tip carried most of the leak.
- Raised hole, which hid that band, halved the leak and raised cross-driven Sync-C (test clip 6.59 → 7.05).
- The cut gives those pixels back to the input.

**What it can buy.**
- The nose stays the frame's own: no generated nose, and no seam across it.
- 2.8% of the crop less to generate. I

**The runs, after Oliver's approval.**
- Framing A's recipe with this hole, seeds 42 and 43.
- First the latents: `precompute_latents --editor-mask fixed_lower_head10_raised16_nose` on `obama_bench_train_stable_a`.

**Adoption rule (set before the runs).**
- The lower head is the incumbent.
- The cut is adopted only if both its seeds place above both Framing A seeds (#1, #2) by DA-03's rule (version 2026-12-14, Framing A's thresholds) on the selection clip, and the test clip does not reverse it.
- Read beside it:
  - the leak (cross-driven opening r with the edited frame);
  - cross-driven Sync-C;
  - the seam's ΔE;
  - the image cost by region (`hole_cost`: the notch, the hole both share, and the face outside both).

**Oliver (2026-12-15):** approved as drawn ("yes"). A gap kept between the notch and the mouths would have put a point of the nose inside the hole in 27% of the frames (3 px gap) or more.

**The runs** (Framing A #1's command with `training.editor_mask=fixed_lower_head10_raised16_nose`, and `run.seed=43` for #2), both from `e88bc1d` on Trainer-3:

| Name | Run | Seed | Started | Status |
|---|---|---|---|---|
| (latents) | `ex28-nose-latents` | | 03:44 UTC | Finished 03:46 UTC: the hole 32.8% of the crop, rows 110-253, columns 22-233, as on the laptop; the masked latents only (111 MB) |
| Nose cut #1 | `ex28-a-nose-sj15-s42` | 42 | 03:50 UTC | Finished 15:32 UTC, exit code 0, 100 epochs; its non-EMA latest weights deleted once `*_final.pt` existed (3.7 GB). Scored on the selection clip 15:32-17:40 UTC (`da03-score-t3-ex28-s42`, from `e88bc1d`): not adopted (below) |
| Nose cut #2 | `ex28-a-nose-sj15-s43` | 43 | 03:50 UTC | Finished 15:16 UTC, exit code 0; non-EMA latest weights deleted (3.7 GB). Scored 15:18-17:24 UTC (`da03-score-t3-ex28-s43`, from `e88bc1d`): not adopted |

## 2026-12-15: why the lower head is so wide

**Oliver (2026-12-15):** could the lower head be built from the face outline the way the nose cut is, as an experiment of its own? Or is it built that way already, and wide only because the head moves?

**It is built that way already.** The lower head is not a half circle (that was `fixed_oval_outline10_raised16`, EX-29's other candidate). It is each training frame's face outline as a polygon (InsightFace points 0-32, closed across the face at about eye level), united over the frames, grown by a disc (10 px on today's crop, 8 px on Framing A's 0.8 scale) and mirrored, below the top row.

**Where its size comes from** (Framing A's 5,688 training frames; the union below reproduces today's hole exactly):

| | Share of the crop | Width at the top row (110) | At the mouth (row 166) | Near the chin (row 220) |
|---|---|---|---|---|
| One frame's own outline, grown (median frame) | 26.6% (10th-90th percentile 24.8-28.4%) | 175 px | 157 px | 86 px |
| United over the frames | 34.0% | 206 px | 187 px | 116 px |
| And mirrored: today's hole | 35.6% | 212 px | 194 px | 124 px |

- **Most of it is the face itself:** one frame's lower face, cheek to cheek, is 26.6 of the 35.6 points.
- **The head's movement and the jaw add 7.4 points,** about 15 px on each side. The stable-point crop removes the head's shifts and tilts within the image, but not its turns and nods. The union over the most frontal half of the frames (by the nose's place between the eyes and the temples) is 32.2%; over the quarter with the mouth most closed, 30.0%.
- **The mirror adds 1.6 points.** The head is turned a little in most frames (the nose tip sits a median 0.05 face widths right of the outline's centre).

**Each frame's own outline is not a usable hole.** Its bottom edge is the frame's jaw, which drops as the mouth opens. That is how the landmark mask told the editor the frame's mouth (EX-22), and it would bind the output's jaw to the edited frame's, whatever the audio says.

**A hole that follows the head but not the jaw is possible** (not run; proposed as a later shape):
- For each frame: the union of the outlines of the training frames whose head pose is nearest its own. The pose is read from points that do not move with the jaw: the eyes, the nose tip and the temples. The hole's edge then says how the head is turned, which the editor sees anyway, and nothing of the mouth.
- Estimated size: a median 29.4% of the crop over the nearest 2% of frames, 30.1% over 5%, 30.6% over 10%, 31.1% over 20%. That is about 5 points less than today's 35.6%, the cheeks beside the hole kept.
- A 5% neighbourhood of poses holds only about 55% of the jaw's full range of openings (median; 47% at the 10th percentile). So the hole must be grown to hold the widest opening at that pose, or the jaw could not open as far as the audio asks. That costs back part of the 5 points.
- Code: the editor's mask becomes per frame again, from the pose, in training and at inference (inference would need the training frames' outlines, or a table of holes by pose).
- **When:** after the nose cut's result. Both make the hole smaller. If the nose cut raises the leak (EX-25 found the band at the nose's base carried most of it), a smaller hole at the sides is unlikely to pay. If it does not, this is the next step along the same line.

## 2026-12-15: the nose cut's result: not adopted

**Scored** on Framing A's selection clip by DA-03's rule (version 2026-12-14, Framing A's thresholds), every kept checkpoint but the degenerate EMA epoch 4 (lip ΔE 14, no teeth, as in every run). Same weights by tensor MD5: Nose cut #1's `ema_epoch029` = `ema_best_sync`; Nose cut #2's `final` = `best`; each `ema_epoch099` = its `ema_latest_epoch099`. Reports: `output/evaluation/da03/scores_ex28-a-nose-sj15-s4{2,3}-no4.json`; pick: `output/evaluation/da03/pick_ex28_bases.md` (the four base runs alone). **V**

**The rule fails at its first step.** Ranked with the two Framing A seeds (100 checkpoints):

| Run | Its best checkpoint | Place | Final score | Shape | Motion | Appearance | Leakage |
|---|---|---|---|---|---|---|---|
| Framing A #1 | EMA epoch 29 | 1st | 11.2 | 9.1 | 2.1 | 29.9 | 3.9 |
| Framing A #2 | EMA epoch 44 | 14th | 17.7 | 17.4 | 7.3 | 29.9 | 16.1 |
| Nose cut #1 | EMA epoch 29 | 33rd | 22.0 | 22.6 | 8.6 | 20.7 | 36.3 |
| Nose cut #2 | EMA epoch 44 | 45th | 26.7 | 23.2 | 10.8 | 39.9 | 32.9 |

The median place of each run's EMA epochs 24-99: 8.5 and 31 for Framing A #1 and #2, 64.5 for both nose-cut seeds. The test clip was not read: the rule had already failed. **V**

**The readings beside the rule,** cross-driven on the selection clip, each run's best checkpoint:

| Run | Sync-C | Spread ratio (FAN / MediaPipe) | r with the driver | Leak: r with the edited frame (FAN / MediaPipe) | Closures (MediaPipe) | Seam ΔE inside | Lip ΔE | Sharpness ratio |
|---|---|---|---|---|---|---|---|---|
| Framing A #1, EMA 29 | 7.44 | 0.890 / 0.919 | 0.899 | 0.007 / 0.058 | 0.76 | 4.04 | 4.27 | 0.23 |
| Framing A #2, EMA 44 | 7.36 | 0.878 / 0.876 | 0.895 | 0.009 / 0.067 | 0.55 | 3.89 | 4.30 | 0.26 |
| Nose cut #1, EMA 29 | 7.39 | 0.905 / 0.854 | 0.885 | 0.038 / 0.093 | 0.51 | 3.97 | 3.87 | 0.27 |
| Nose cut #2, EMA 44 | 7.29 | 0.892 / 0.846 | 0.883 | 0.031 / 0.089 | 0.52 | 4.11 | 3.87 | 0.27 |

- **It leaks more.** The edited frame's mouth shows through: FAN r 0.031-0.038 against 0.007-0.009 at the picks, and over EMA epochs 24-99 a median 0.030-0.045 against 0.017-0.018. The leakage family's score is 33-36 against 4-16. This is the risk named before the runs: EX-25 found that the band at the nose's base carried most of the leak, and the cut gives it back to the input. **V**
- **It closes the mouth less often** (MediaPipe 0.51-0.52 against 0.55-0.76) and follows the driver a little less (r 0.883-0.885 against 0.895-0.899). **V**
- **Sync and the seam are level:** cross Sync-C 7.29-7.39 against 7.36-7.44 (median over EMA epochs 24-99: 7.18-7.19 against 7.21-7.29), seam ΔE 3.97-4.11 against 3.89-4.04. **V**
- **Lip colour is better:** lip ΔE 3.87 against 4.27-4.30, with the appearance family split between the seeds. **V**
- The image cost by region (`hole_cost`) was not read: the work halted the same day (Oliver, 2026-12-15), and the rule had failed.

**What follows.**
- The lower head (`fixed_lower_head10_raised16`) stays Framing A's hole. **V**
- The hole that follows the head's pose (above) makes the hole smaller at the sides. Its condition was set before this result: if the nose cut raised the leak, a smaller hole at the sides is unlikely to pay. It did, so the pose-following hole is not the next step. **I**
- No next shape is set. The checkpoints of both runs may be deleted under Oliver's rule for an arm ruled out (logs, code and scores stay); they were left on Trainer-3 at the halt.
