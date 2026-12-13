# EX-25: A larger hole: the face around the mouth, and what hiding it costs

| | |
|---|---|
| **Type** | Experiment (a probe without a model and an inference-only diagnostic, then Stage 1 runs with larger fixed regions) |
| **Category** | Lips representation and expressiveness |
| **Source** | The fixed mask ([EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md)): the edited frame's remaining share, the larger hole's cost in self-driven image fidelity, and the rectangle it set aside ("Why the union, and not a rectangle"); [COHESION.md](../../../research/COHESION.md) §1.4 (KeySync extends its box above the nose and to the image bottom against jaw leakage; a larger hole has more to regenerate); Oliver (2026-12-11): minimise the leak, and weigh what removing it costs |
| **Depends on** | The harness ([EX-01](../EX-01-an-evaluation-harness/README.md)), the fixed mask ([EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md)), the selection clip and its rule ([DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md)) |
| **Related** | An alignment that ignores the mouth ([EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md): the other suspect; its Step 2 pairs with Step 2 here), the seamless face ([EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md): the visible face holds the edited frame's opening), the gain test ([EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md): every training fix gets it), compositing ([EX-07](../EX-07-compositing-where-the-seam-sits/README.md): where the seam sits in the full frame), the richer mouth metrics ([EX-23](../EX-23-the-mouth-against-the-drivers-by-more-than-its-opening/README.md): the readings against the edited frame) |
| **Baseline** | Union hole #1, EMA epoch 29 (`runs/ex22-stage1-fixed`, `visual_editor_ema_epoch029.pt` and `lips_encoder_ema_epoch029.pt`, on Trainer-2); code `dev` @ `5f267ea` |
| **Estimate** | Half a day for step 1, 1 day for step 2 (no training); then 1 day of code and a Stage 1 run (about 10 h) per arm, up to four at once on Trainer-3 |
| **Status** | **Rectangle hole (arm D) is the default on today's crop, decided by Oliver (2026-12-12)**, until the crop with the chin ([EX-29](../EX-29-a-crop-with-room-below-the-chin/README.md)); then [EX-28](../EX-28-the-hole-s-shape/README.md) tries the half-moon fitted to the character. In progress: Steps 1 and 2 read on both clips (Progress). The band just above the hole carries most of the leak (about half on the test clip, almost all on the selection clip); the cheeks beside it carry none. Step 3: arm B (Raised hole, raised by 16 px) trained and measured. DA-03's rule picks it over every run; on both clips the leak falls beyond seed noise (test clip r 0.189 → 0.136) and sync rises (test Sync-C 6.59 → 7.05). Lip colour, seam and self-driven image cost a little, more on the selection clip. In the band it adds, the regenerated face costs 2.8 dB against the face passed through; the seam does not grow where the driver and the edited frame disagree most (test clip). Oliver's visual check passed. Arm D (Rectangle hole) trained and measured: DA-03's rule puts it first on both clips (narrowly on the test clip); its seam is better and its leak like Raised hole's, at the cost of regenerating the cheeks (LPIPS +0.002). Both arms' second seeds repeat their first (2026-12-13): by DA-03's rule on the selection clip Rectangle hole's seeds place 1st and 7th of 467 checkpoints, Raised hole's 10th and 11th. Their test-clip reports are queued (Progress) |

## Motivation

**What is left of the leak.** Cross-driven, the output's mouth should follow the driver's and not the edited frame's. With the fixed mask, on `obama_bench_test`, the output's opening still correlates with the edited frame's at r 0.17-0.19 (FAN) and 0.22 (MediaPipe), where the driver's own correlation with the edited frame is 0.004 (EX-22, Step 3 and the pick; the landmark mask gave 0.28-0.34 and 0.55-0.60). The editor's only view of the edited frame is the frame with the fixed region zeroed (`scripts/evaluation/stage1.py:255-260`; the reference is a pool frame drawn without regard to it). So the leak comes through the pixels outside the hole: where the face sits in the crop ([EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md)), or the skin around the hole, which moves with the mouth (this ticket).

**The information is there.** Blanked reference 50% (`ex19-v1-p050-s42`), read with the edited frame itself as the reference, follows the edited frame at r 0.59-0.66 ([EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md), "the 0.5 arm ended"). Nothing it sees shows the edited frame's mouth, so a model taught to read the face around the hole reads the opening from it at r 0.6. Union hole #1's EMA best-sync model, read the same way, follows it at 0.16.

**What the hole leaves visible.** The fixed region (`mask_generator.fixed_region`, `scripts/training/mask_generator.py:172-202`) is the union of the training frames' landmark masks and their mirror images: 28.2% of the crop, rows 146-255, columns 28-227. Its top edge is at row 146 only in the middle (columns about 100-156), at the base of the nose. Beside the mouth it slopes down: row 154 at column 80, 167 at column 60, 192 at column 40, 209 at columns 28 and 227. So these stay visible in every frame:
- the cheeks beside the mouth, and the folds that run from the nose's wings past the mouth corners, above the sloping sides;
- the nose's tip and most of its base, just above row 146. After an eyes-only fit, the nose's landmarks below the top of its bridge move with the opening (r −0.13 to −0.18 with `jawOpen`; EX-24's first reading).

The folds deepen and the cheeks stretch as the mouth opens. On frame 505 of `obama_bench_test` (`jawOpen` 0.49) the folds are deep lines beside the open mouth, on frame 13 (0.002) they are faint (looked at by eye, 2026-12-11).

**The rectangle covers the cheeks and folds.** EX-22 set the rectangle around the region aside because "the rectangle zeroes a further 5.4% of the crop, all of it in the corners (background, neck, collar)". Computed on the same region, all but 0.03 of those 5.4 points lie above the region's sloping sides, over the cheeks, the folds and the face's edge; 0.03 are in the bottom corners. So the rectangle hides the part of the face this ticket suspects. EX-22's reason against it stands: it is more to generate.

**What a larger hole costs.** More to generate: the fixed mask already cost 1.6-1.7 dB of self-driven PSNR over the whole crop and 0.005-0.006 LPIPS against the landmark mask, most of it in the band it added around the landmark mask (EX-22, Step 3). And less face is left to match the colour and the head's pose against.

**What counts** (Oliver, 2026-12-11). The goal is a lower leak, but not zero leak for its own sake. Some of it may be unavoidable, or even useful: the rest of the head stays the edited frame's, in a pose and with cheeks that go with the edited frame's mouth and not the new one, and a little leak may smooth over that mismatch. A larger hole moves that boundary: it regenerates more of the face to match the new mouth, and it has less of the real face to fit into. So the ticket measures what the leak costs and what hiding more of the face costs: sync, the mouth's range, the seam, image fidelity and how the result sits in the face, with a visual check, and Oliver judges on those.

**Example.** Column 60, the left cheek about 30 px outside the mouth corner: the hole begins at row 167 there, and the cheek and fold above that row are visible in every frame. When the edited frame's mouth is wide open and the driver's closed, the editor sees a stretched cheek and a deep fold beside a hole it must fill with a closed mouth.

## The parts and the arms

Every share below is computed with `fixed_region` on `obama_bench_train`'s training split at `5f267ea` (EX-22's region, 28.2%) and simple operations on it. The parts of the visible face (step 1 and step 2) are the increments of the arms (step 3), so each part's reading points to an arm.

| Part of the visible face | What it holds | Share of the crop |
|---|---|---|
| **Beside the hole:** the rectangle around the region, less the region | the cheeks and folds beside the mouth, the face's edge | 5.4% |
| **Above the hole:** rows 130-145, columns 28-227 | the nose's base and tip, the cheeks beside them | 4.9% |
| **The rest** | eyes, brows, forehead, ears, background; the strips outside columns 28-227 | 61.5% |
| **All visible** | the editor's whole view of the edited frame | 71.8% |

| Arm | Region | Share | Rows, columns |
|---|---|---|---|
| 0. Union hole #1 (incumbent) | the union of the training frames' masks and their mirror images | 28.2% | 146-255, 28-227 |
| A. Grown by 8 px | the region dilated with a disc of radius 8: a margin all round, up into the nose's base | 32.6% | 138-255, 20-235 |
| B. Raised by 16 px | each column's top edge raised by 16 px: a band along the whole upper edge, over the nose's base and tip in the middle and the lower folds at the sides | 33.1% | 130-255, 28-227 |
| C. The rectangle | arm 0 and the part beside the hole: the cheeks and folds, the nose as now | 33.6% | 146-255, 28-227 |
| D. The rectangle up to row 130 | arm C and the part above the hole: also the nose's base and tip | 38.5% | 130-255, 28-227 |

Smaller and larger versions of A and B for scale: grown by 4 px 30.4%, by 16 px 37.4%; raised by 8 px 30.7%, by 24 px 35.5%.

## What to try

### Step 1: which part holds the opening (no model)

A linear probe, as EX-22's side check read the mask: a ridge regression from the pixels of one part of the edited frame (grey, the crop at 64×64, everything outside the part zeroed) to the frame's `jawOpen`. It is fitted on `obama_bench_train`'s training split and scored on `obama_bench_test` (R²; the 106-point lip gap beside it).
- Each part above, and what stays visible under each arm, so the arms are ranked by the opening they leave readable per point of crop they cost.
- EX-24's alignment parameters as one more input (held-out R² 0.24 from the scale alone), so the two suspects are read on one scale.
- A linear reader is weaker than the editor: the probe ranks the parts and the arms; it does not bound what the editor reads.
- About an hour on the laptop (6,400 crops read once, CPU).

### Step 2: swap one part for another moment's (inference only)

Union hole #1, EMA epoch 29, cross-driven by the clip 349 frames later, as EX-22's Step 3 scored it; z_lips is always the driver's. Before the hole is zeroed, one part of each edited frame is replaced by the same part of the frame 175 later (the "third moment"), blended over 4 px at the part's edge. The third moment's opening correlates with neither the edited frame's nor the driver's (`jawOpen`: −0.02 and −0.08; the driver's with the edited frame's reads +0.08 the same way).

| Arm | Part taken from the third moment | Expected if the part carries the leak |
|---|---|---|
| 0 | none | the reference reading (r 0.189 with the edited frame in DA-03's scoring) |
| 1 | beside the hole | r with the edited frame falls, r with the third moment rises |
| 2 | above the hole | the same |
| 3 | the rest | the same; it also brings the third moment's alignment (below) |
| 4 | all visible (control) | the editor sees nothing of the edited frame: r with it falls to the driver's level, and r with the third moment rises to today's leak (about 0.19). If it does not, something other than the visible face carries the leak, or the scoring misreads it |
| 5 | beside and above, from the frame 1 later (edge control) | that frame's mouth is almost the edited frame's (`jawOpen` r 0.71): any change is the swap's edge |

- **No larger hole is tried at inference.** EX-22's Step 1 put a hole larger than any seen in training on a model, and its mouths came out smaller, blurrier and off colour. The swap keeps the hole the model trained with and changes what is around it.
- **How the swap separates the two suspects.** The third moment's parts come in its own alignment, so arm 3 brings its face's scale and position as well as its upper face's appearance. EX-24's Step 2, arm 2, moves the geometry alone: the whole crop warped to sit as the third moment's sits, with none of its pixels.
  - If EX-24's arm 2 and arm 3 here both pull the output, the alignment carries the leak.
  - If arm 1 or 2 here pulls it and EX-24's arm 2 does not, the face around the hole does: a larger hole is the lever.
- **How it is run.** `run_editor` zeroes the hole in whatever frames the clip holds (`stage1.py:255-258`). A script builds the clip with the swapped frames (`dataclasses.replace` of the `HeldOutClip`; the landmarks stay the edited frame's), drives it with `shifted_driver` of the original clip, and scores the output with `score_output`: against the driver, and a second time against the third moment's frames (`mouth_target`), whose `opening_corr` is then the correlation with that moment. No change to the model, `run_editor` or the training code. About 10 min per arm on an L40S, where the checkpoint is (Trainer-2). The same script, driver, third moment and checkpoint serve EX-24's Step 2: one job for both.
- **The limits.** The swap's edge is new to the editor. The head moves little in this clip and the crops are aligned, but two moments' skin still meet at the part's edge, and arms 1 and 2 touch the hole's edge, where the editor continues the visible skin. Arm 5 measures that. And as with any step without training, it shows where this model reads the leak from, not what a model trained with a larger hole does.

### Step 3: Stage 1 with a larger fixed hole

- **Which arms.** The ones steps 1 and 2 point to:
  - the part beside the hole alone: arm C, the rectangle;
  - the part above it, with or without the part beside: arm D, and B as its smaller form;
  - both a little: B, or A;
  - neither, or the alignment ([EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md)): no arm runs, and the reason is recorded here.

  Arm A, a uniform margin, runs for comparison if a GPU is free.
- **Code.** A character has one fixed region today: `editor_mask_fixed.npy`, its latents and its record have fixed names (`scripts/data/editor_mask_files.py:7-17`, `:45-51`). An arm needs:
  - its region, made by `fixed_region` and then the arm's operation, recorded with it;
  - file names per region, so the arms' latents sit side by side;
  - `training.editor_mask` able to name the arm.

  A trained editor carries its region in its checkpoints (`scripts/models/editor_mask.py:142-162`). So the harness, its seam bands (which follow the editor's mask) and inference read each arm's hole without change. The masked latents take about 2 minutes per arm on a trainer (EX-22, Step 2).
- **The runs.** Union hole #1's recipe (`l40s.yaml`, seed 42, 100 epochs, `training.keep_ema_every_n_epochs=5`); the region is the only difference. Each run's checkpoint is picked by DA-03's rule on `obama_bench_select` and reported on `obama_bench_test`, against Union hole #1 and #2 (seed noise). A second seed for an arm that wins.

## How to measure

EX-01 on all 698 frames of `obama_bench_test`, self- and cross-driven (the clip 349 frames later), with `--face-landmarker`, read against EX-21's floors and EX-22's seed noise (cross Sync-C 0.27, spread ratio 0.031; r with the edited frame differs by 0.005-0.007 between Union hole #1 and #2):

- **The leak:** the correlation of the output's opening with the edited frame's (FAN and MediaPipe), the least-squares fit on driver and edited frame, and EX-23's other readings against the edited frame (`_edited`).
- **Sync:** cross-driven Sync-C and Sync-D, and the opening's correlation with the driver.
- **The range:** cross-driven spread ratio (FAN and MediaPipe) and peaks; [EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md)'s gain sweep (z_lips ×1.25, ×1.5, ×2). A fix that works moves the best gain toward 1. The gain itself lowers the leak (r with the edited frame 0.16 → 0.11-0.13 at ×2), so an arm is read against what the gain gives at inference for free.
- **What the larger hole costs:**
  - self-driven PSNR, SSIM and LPIPS over the whole crop and in the mouth box. The whole-crop numbers fall with the hole's size by construction, so they are also read in the band each arm adds to the region, where the editor now regenerates real cheek or nose (`scripts/evaluation/hole_cost.py`, from the harness's saved renders);
  - the seam: EX-01's seam ΔE at each arm's own edge (the harness's seam bands follow the editor's mask).
- **How the result sits in the face:** the seam ΔE split by how much the driver's and the edited frame's openings differ (quartiles of the difference). Where the two disagree most, the leak matters most, and so would any mismatch it was hiding. `hole_cost` reads it from the saved cross-driven render (`leak_arms.seam_by_disagreement`, over `metrics.seam_band_colours`' per-frame values).
- **Identity, if the visual check suggests the face changes:** InsightFace's face-recognition embedding (`buffalo_l`, which `FaceExtractor` loads already) of the output against the edited frame's, a small addition to the harness.
- **The visual check.**
  - Cross-driven: each arm beside the driver and the edited frame, with the driver's audio, as in EX-09's second comparison.
  - Self-driven: each arm beside the real frame, to see the regenerated cheeks and, for D, the nose.
  - Stills of the frames where the driver and the edited frame disagree most.
  - Judged on: does the mouth follow the driver; do the cheeks and folds go with the new mouth or with the edited frame's; does the lower face sit with the head; does the edge show; is it still the same face.

**The decision.** The fixed region is the incumbent ([D1](../../../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)). An arm is adopted if it lowers the leak beyond seed noise without losing sync or range beyond their floors, and Oliver judges its image cost and the visual check against that gain, as he did for the fixed mask (EX-22's Decision).

## Out of scope

- The crop's alignment ([EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md)), beyond reading Step 2 beside its own.
- A hole that changes from frame to frame: a jittered landmark mask (EX-22's "Jitter, not implemented"), or one drawn from a predicted mouth.
- Hole shapes from a face-parsing model (cheek and skin classes): a ticket of its own if a hand-drawn arm wins but costs too much face.
- The crop's margin below the chin ([EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md)).
- Pasting the crop back into the full frame ([EX-07](../EX-07-compositing-where-the-seam-sits/README.md)).

## Done when

- [x] Step 1: the probe's R² for each part, for what each arm leaves visible, and for EX-24's alignment parameters, recorded here.
- [x] Step 2: arms 0 to 5 at a recorded commit, with r against the edited frame and against the third moment, read beside EX-24's Step 2.
- [x] The arms for step 3 chosen from steps 1 and 2, or none, with the reason: B, raised by 16 px (`fixed_raised16`, the primary arm), and D, the rectangle up to row 130 (`fixed_rectangle_raised16`). Both hide the band above the hole (rows 130-145), which carried most of the leak on both clips in Step 2 (half on the test clip, almost all on the selection clip). B hides its middle, over the nose's base and tip, and adds 4.9% of the crop to the hole; D hides all of it and the cheeks beside the hole, 10.2%. C is not run: beside the hole carried none of the leak. A, a uniform margin, runs only if a GPU is free (2026-12-11).
- [ ] Each arm trained at a recorded commit, picked by DA-03's rule, and measured against Union hole #1 and #2 as above, with the gain sweep and the visual check.
- [ ] The outcome is recorded here: a larger region adopted (Oliver's decision), or the fixed region kept.

## Progress

### 2026-12-11: Step 1 read; Step 2 ready, in EX-24's job

**The code.**
- `scripts/evaluation/face_parts.py`: the parts, the larger holes, the swap and the probe.
- `scripts/evaluation/leak_arms.py`: Step 2 here and EX-24's, one run per clip with any of the arms.
- [EX-24's `step2_job.sh`](../EX-24-an-alignment-that-ignores-the-mouth/step2_job.sh): the job; EX-24's Progress has its command and how its outputs are laid out.
- Tests: `scripts/tests/test_leak_diagnostics.py`.

**Step 1, the probe.** On the laptop, CPU, 1 min:

`python -m flash_lips.scripts.evaluation.face_parts probe --train data/characters/obama_bench_train --clip data/characters/obama_bench_test`

- The region (`fixed_region` of the training split), the parts and the holes come out as in the tables above: 28.2%, rows 146-255, columns 28-227; beside 5.36%, above 4.88%, the rest 61.55%, all visible 71.79%.
- Each crop is read grey at 64×64 (area interpolation). A 64-px pixel belongs to a part if at least half of the 4×4 crop pixels under it do. The pixels are standardised over the training split.
- The ridge penalty is chosen from 0.1 to 10⁶ on the training character's validation split (750 frames). The probe is fitted on the training split (5,688) and scored on the 706 frames of `obama_bench_test`.
- The second target is EX-24's lip gap: the 106-point inner-lip gap over the outer eye corners' distance.
- EX-24's alignment parameters are the stable-point re-alignment's four (EX-24, Step 1.2), read by the same ridge.

| Input | Share of the crop | R², `jawOpen` | R², lip gap |
|---|---|---|---|
| beside the hole | 5.4% | 0.42 | 0.40 |
| above the hole | 4.9% | 0.46 | 0.62 |
| the rest | 61.5% | 0.48 | 0.58 |
| all visible | 71.8% | 0.53 | 0.68 |
| EX-24's alignment, four parameters | | 0.24 | 0.25 |
| its scale alone | | 0.24 | 0.23 |

What each hole leaves visible. "Taken" is all visible's R² for `jawOpen` less what the hole leaves; per point, over the share the hole adds to the region:

| Hole | Adds | R² left, `jawOpen` (lip gap) | Taken | Taken per point of crop |
|---|---|---|---|---|
| grown by 4 px | 2.2% | 0.53 (0.67) | 0.00 | 0.000 |
| **A.** grown by 8 px | 4.4% | 0.50 (0.63) | 0.03 | 0.007 |
| grown by 16 px | 9.2% | 0.46 (0.57) | 0.08 | 0.008 |
| raised by 8 px | 2.4% | 0.49 (0.63) | 0.04 | 0.018 |
| **B.** raised by 16 px | 4.9% | 0.46 (0.58) | 0.07 | 0.015 |
| raised by 24 px | 7.3% | 0.41 (0.51) | 0.13 | 0.017 |
| **C.** the rectangle | 5.4% | 0.51 (0.66) | 0.03 | 0.005 |
| **D.** the rectangle up to row 130 | 10.2% | 0.48 (0.58) | 0.05 | 0.005 |

- **Every part shows the opening, each about as well.** `jawOpen`'s R² is 0.42-0.48 from any one part, 0.53 from all of them. The rest of the face, which holds no cheek beside the mouth, reads almost as much as all of it.
- **So no hole tried hides it.** The largest leaves R² 0.41 (raised by 24 px). What is left is the rest of the face, and D leaves exactly the rest.
- **Raising the top edge takes the most per point of crop** (0.015-0.018), growing the region all round half that, the rectangle a third. So, for a linear reader, the band above the hole holds more of the opening per pixel than the cheeks beside it. The lip gap says the same: 0.62 from above the hole, 0.40 from beside it.
- **The pixels read about twice what the alignment's parameters read** (0.48-0.53 against 0.24). Pixels also show where the face sits in the crop, so a part's R² is not the skin's alone. Step 2 separates the two suspects: EX-24's arm 2 moves the geometry alone, arm 3 here moves the rest of the face with its own geometry.
- **The limits.** The probe works on a 64-px grid, where 4 px is one probe pixel: growing by 4 px is below its resolution. And a linear reader ranks the parts; it does not bound what the editor reads.

**How Step 2 runs, where it differs from the plan above.**
- **The region** is the one the checkpoint carries (`editor_mask_of(editor).region`), and the parts are cut from it as in Step 1.
- **The swap.** The part is blended into the edited frame with a weight that fades over 4 px inside the edge of the part and the hole together, times the part. So the blend runs only where the part meets the visible face; where it meets the hole the cut is sharp, and the hole is zeroed anyway.
- **What stays the edited frame's:** the hole's own pixels, which `run_editor` zeroes, and the landmarks. So the masks, the seam bands and the scoring's edited-frame readings stay where they were.
- **The moments.** The third moment is the frame ceil(0.5 × 349) = 175 later. Arm 5 (`swap_edge`) takes beside and above from the frame 1 later.
- **Every arm is scored twice:** against the driver, and against its moment (`other_moment`; arm 5's is the next frame).
- **Arm 0 is EX-24's,** run once in the job.
- **The leak block** (`leak`) reads the output's opening against the stored crops' openings at the edited frame, the driver, the third moment and the next frame, with the standardised least-squares fits. Since the swap never changes the hole, these are the openings the editor's hole hides.
- **The swaps run on the test clip.** The job's `select-swaps` group runs them on `obama_bench_select` too, on a fifth GPU or as a second job.

**Reading the job** (`<out>/test/<arm>.json`; seed noise: r with the edited frame differs by 0.005-0.007 between Union hole #1 and #2):
- **Arm 4 first** (`swap_visible`, the control). `leak.fan.r_edited` should fall to the driver's own level (`leak.fan.r_driver_edited`), and `leak.fan.r_other_moment` and `other_moment.mouth.opening_corr` should rise to about today's leak (0.19). If they do not, something other than the visible face carries the leak, or the scoring misreads it.
- **Arm 5** (`swap_edge`): any change from arm 0 is the swap's edge. Arms 1 and 2 are read against it.
- **Arms 1-3** (`swap_beside`, `swap_above`, `swap_rest`): `leak.*.r_edited` falls and `leak.*.r_other_moment` rises, beyond seed noise and beyond arm 5, for the part that carries the leak.
- **Beside EX-24's arm 2** (`other_alignment.json`): if it and arm 3 here both pull the output, the alignment carries the leak; if arm 1 or 2 here pulls it and EX-24's arm 2 does not, the face around the hole does.
- With them, `seam_by_disagreement` and `cross.sync`, as in EX-24.

### 2026-12-11: Step 2 read, on the test clip

**The job:** EX-24's `ex24-ex25-step2`, from `cfe4c10` (EX-24, Progress, has the check that arm 0 reproduces DA-03's reading). Union hole #1, EMA epoch 29, on `obama_bench_test`. "r edited" and "r 3rd" are the output's opening against the edited frame's and against the frame 175 later, FAN / MediaPipe. The driver's own r with the edited frame is 0.006 / 0.058.

| Arm | Part taken from another moment | r edited | r 3rd | Cross Sync-C | Seam ΔE in / out |
|---|---|---|---|---|---|
| 0 | none | 0.187 / 0.223 | −0.018 / −0.012 | 6.59 | 1.24 / 0.85 |
| 5 | beside and above, from the next frame (edge control) | 0.168 / 0.201 | −0.019 / −0.020 | 6.65 | 1.31 / 0.85 |
| 1 | beside the hole (5.4% of the crop) | 0.187 / 0.207 | −0.026 / 0.005 | 6.76 | 1.58 / 0.85 |
| 2 | above the hole (4.9%) | **0.068 / 0.114** | **0.095 / 0.092** | 6.71 | 1.50 / 0.90 |
| 3 | the rest (61.5%) | 0.110 / 0.164 | 0.011 / 0.038 | 6.79 | 1.53 / 0.97 |
| 4 | all visible (control) | −0.004 / 0.047 | 0.191 / 0.203 | 6.41 | 2.17 / 0.84 |

- **The control passes (arm 4).**
  - With nothing of the edited frame visible, the output's r with it falls to the driver's own level: −0.004 against 0.006 (MediaPipe 0.047 against 0.058).
  - The whole leak moves to the third moment: r 0.191 and 0.203.
  - So the visible face carries all of the leak, and the scoring reads it.
- **The swap's edge alone lowers r by about 0.02** (arm 5: 0.019 FAN, 0.022 MediaPipe). Arms 1-3 are read against it.
- **The band above the hole carries the most (arm 2).** It is rows 130-145: the nose's base and tip and the cheeks beside them.
  - r with the edited frame falls from 0.168 to 0.068, and r with the third moment rises from −0.019 to 0.095.
  - That is half the leak, from 4.9% of the crop. MediaPipe agrees: 0.201 → 0.114, and 0.092.
- **The rest of the face carries some (arm 3).** r falls from 0.168 to 0.110, but the output barely follows the third moment (0.011; MediaPipe 0.038).
- **Beside the hole carries nothing (arm 1).** r stays at 0.187, above arm 5's, and its r with the third moment is −0.026. Step 1's linear probe read R² 0.42 from this part, so the cheeks and folds show the opening, but this editor does not read it from them.
- **The parts about add up.** Above (0.10), the rest (0.06) and beside (0) together lower r about as much as all visible does (0.17).
- **Sync:** arms 1, 2, 3 and 5 have cross Sync-C 6.65-6.79, at or above arm 0's 6.59.
- **The swap's edge shows in the seam ΔE inside** (1.50-1.58; 2.17 for arm 4). That is the swap's seam, not a trained hole's.

**Beside EX-24's Step 2.**
- **The alignment carries part of the leak.** EX-24's arm 2 pulls the output toward the third moment (FAN +0.08 on this clip), and arm 3 here pulls it a little (+0.03; MediaPipe +0.05).
- **Arm 2 here pulls the most, and it mixes the two causes.** Its band comes in the third moment's alignment, so it shows where the nose and upper lip sit, which the alignment moves with the opening, as well as how the skin stretches. This step cannot separate the two in that band.
- **For Step 3, this points to the arms that cover rows 130-145:** D, or B, which raises the whole upper edge. It does not point to C, the rectangle beside the hole.
- **An alignment without the mouth ([EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md), Step 3) acts on the same band.** Both are Stage 1 runs, and they wait for Oliver's decision on more footage ([EX-27](../EX-27-stage-1-on-more-footage-of-the-same-character/README.md)).
- **The video:** the driver, the edited frame, arm 0, the swap above the hole and the swap of all visible, side by side with the driver's audio: `output/ec2/trainer-3/ex24-ex25-visual/output/ex25_step2_swaps.mp4` (gitignored). The swap's edge shows on the cheek.

### 2026-12-11: Step 2 on the selection clip

**The job:** `ex25-step2-select` on Trainer-1, from `cfe4c10`, 04:00-04:31 UTC, the job's `select-swaps` group. Union hole #1, EMA epoch 29 was copied to Trainer-1 for it (`checkpoints/ex22-stage1-fixed/`, checksums checked). On `obama_bench_select` (1,485 frames, driver 742 later), the third moment is the frame 371 later. Arm 0 is EX-24's, from Trainer-3's job. The driver's own r with the edited frame is −0.102 (FAN) and −0.065 (MediaPipe).

| Arm | Part taken from another moment | r edited, FAN / MediaPipe | r 3rd, FAN / MediaPipe | r driver (FAN) | Cross Sync-C | Seam ΔE in / out |
|---|---|---|---|---|---|---|
| 0 | none | 0.147 / 0.125 | −0.061 / −0.044 | 0.857 | 6.33 | 2.95 / 1.58 |
| 5 | beside and above, from the next frame (edge control) | 0.128 / 0.094 | −0.059 / −0.042 | 0.853 | 6.47 | 2.99 / 1.58 |
| 1 | beside the hole | 0.138 / 0.105 | −0.054 / −0.040 | 0.867 | 6.57 | 3.03 / 1.65 |
| 2 | above the hole | **−0.043 / −0.008** | **0.112 / 0.075** | 0.863 | 6.53 | 3.63 / 1.68 |
| 3 | the rest | 0.094 / 0.086 | −0.044 / −0.033 | 0.870 | 6.41 | 3.11 / 1.60 |
| 4 | all visible (control) | −0.081 / −0.049 | 0.180 / 0.122 | 0.873 | 6.10 | 3.67 / 1.56 |

- **The control passes again.** With all of the visible face from another moment, the output's r with the edited frame falls to about the driver's own level (−0.081 against −0.102), and its r with the third moment rises to 0.180.
- **On this clip the band above the hole carries almost all of the leak.** Against the edge control, r with the edited frame falls by 0.17 (all visible: 0.21), and the output follows the third moment at 0.112.
- **The rest of the face carries a little** (0.128 → 0.094), and the output hardly follows its moment. **Beside the hole carries nothing** (0.138).
- **The two clips agree on the order:** above the hole, then the rest, then nothing beside.
- **The geometry alone does less on this clip.** EX-24's arm 2, which moves only the alignment, pulled the output toward the third moment by 0.024 here (0.08 on the test clip). The band above the hole pulls it by 0.17. So on this clip, more of that band's pull comes from how the skin and nose look than from where they sit.
- **Arm 2's seam ΔE inside is 3.63, against 2.99 for the edge control.** That is the swap's own edge, where two moments' skin meet along the top of the hole.

**For Step 3**, the two clips point the same way: a hole that covers rows 130-145, arm D or arm B, not arm C. An alignment without the mouth (EX-24, Step 3) halves the leak by a different route. Both are Stage 1 runs and wait for Oliver's decision on more footage (EX-27).

### 2026-12-11: Step 3: the arms chosen (B and D, from Steps 1-2) and their code

**The arms.** Oliver approved the Stage 1 runs (2026-12-11).
- **B, raised by 16 px** (`fixed_raised16`), the primary arm: each column's top edge of the region raised by 16 rows, 4.9% of the crop added.
  - It hides the middle of the band above the hole (rows 130-145), which carried most of the leak in Step 2: the nose's base and tip. That is all of the band in columns 96-159, part of it in columns 71-184, and 45% of the band in all.
  - At the sides it hides a 16-row strip of cheek and fold along the sloping edge, half of the part beside the hole.
- **D, the rectangle up to row 130** (`fixed_rectangle_raised16`): all of the band above the hole and all of the part beside it, 10.2% of the crop added. It is the largest hole Steps 1 and 2 point to. Read beside B, it shows whether the band's ends over the cheeks, and the cheeks beside the hole, matter once the nose is hidden.
- **Not C**, the rectangle alone: beside the hole carried none of the leak on either clip.
- **A**, grown by 8 px (`fixed_grown8`), runs for comparison only if a GPU is free; its code is the same as the others'.

**The code** (each run records the commit it ran from):
- **The names.** `training.editor_mask` and `precompute_latents --editor-mask` take `landmarks`, `fixed` (Union hole #1's region, unchanged) or one of the larger fixed masks: `fixed_grown8` (A), `fixed_raised16` (B), `fixed_rectangle` (C), `fixed_rectangle_raised16` (D). Each name maps to a shape in `models/editor_mask.FIXED_REGIONS` (grown by a disc, then each column's top raised, then the bounding rectangle). An unknown name is refused (`ValueError`) before any data is read.
- **The region**: `fixed_region` of the training split, then the name's shape (`mask_generator.shaped_region`, `editor_region`). The operations moved from `evaluation/face_parts.py` to `training/mask_generator.py`, so the probe's holes and the trained regions are made by the same code; `LEAK_CONFIG`'s arm sizes are read from `FIXED_REGIONS`.
- **The files**, side by side in `latents/`: `editor_mask_<name>.npy`, `latents_masked_<name>.npy`, `latents_masked_<name>_flipped.npy` and the record `editor_mask_<name>.json`. For `fixed` these are the names Union hole #1 already uses, so existing characters load unchanged. The record also holds the shape the region was made with; a record without one (written before the larger masks) is the plain union's.
- **The trainer** fails fast without an arm's files, with the command: `python -m flash_lips.scripts.preprocessing.precompute_latents --name obama_bench_train --editor-mask fixed_raised16`. It refuses a record of another shape, region or training split, as it did for `fixed`.
- **The checkpoints** record the kind `fixed`, the region, and the name (`editor_mask_name`); a fixed-mask checkpoint without the name (Union hole #1, #2 and every earlier run) loads as `fixed`. A run resumes only with the mask it was trained with, name and region.
- **What reads the region.** Every user of a trained editor reads it from the checkpoint, so each arm's own hole is used unchanged:
  - the trainer's sync check on `obama_bench_test` (`stage1.run_editor`, with the editor's mask);
  - the harness, its seam bands (`metrics.masks_of` with the editor's mask), `leak_arms` and inference;
  - the compare tool's `load_hole` when it is given the checkpoint. Given a character's directory, it reads the plain union.

  The validation loss reads the arm's region from the validation dataset, which takes the same setting.
- **Tests** (`scripts/tests/test_editor_mask.py`, the classes `TestLargerFixed*`): each shape on a synthetic region; the probe's arm holes against the trained regions; the shares of `obama_bench_train` (below, run only where its data is present); the file names, the plain union's included; an arm's latents and region beside the union's, the union's files untouched; the dataset's masking with an arm; the refusals (unknown name, missing files with the command, another shape); the checkpoint round trip with the name; the harness and the compare tool reading an arm's hole.

**The shares**, checked on the laptop (CPU, `editor_region` on `obama_bench_train`'s training split, 5,688 frames, split SHA-256 `7d724e5a…`). The plain union's digest is `fc25e226…`, which both trainers recorded in EX-22, so the trainers' data gives the same regions:

| Arm | Name | Share | Rows | Columns | Region SHA-256 |
|---|---|---|---|---|---|
| 0 | `fixed` | 28.21% | 146-255 | 28-227 | `fc25e226…` |
| A | `fixed_grown8` | 32.64% | 138-255 | 20-235 | `94c51a5d…` |
| **B** | `fixed_raised16` | **33.09%** | 130-255 | 28-227 | `2734ba66…` |
| C | `fixed_rectangle` | 33.57% | 146-255 | 28-227 | `b90d2b58…` |
| **D** | `fixed_rectangle_raised16` | **38.45%** | 130-255 | 28-227 | `f1d132ce…` |

They are the table's (The parts and the arms), and each equals the probe's hole of the same arm pixel for pixel.

**The job: the arms' latents** ([`step3_latents_job.sh`](step3_latents_job.sh)), on the host that trains them, about 2 min per arm. It skips an arm whose files already match their record:

```
python -m scripts.deployment.ec2 job trainer-3 --name ex25-step3-latents --gpu auto -- bash '{code}/docs/tickets/experiments/tickets/EX-25-a-larger-hole/step3_latents_job.sh' '{out}' '{python}' '{data}' fixed_raised16 fixed_rectangle_raised16
```

Add `fixed_grown8` to the list for arm A. Its records (`<out>/editor_mask_<name>.json`, printed in the log) should show the digests and shares above.

**The runs**: Union hole #1's recipe (`l40s.yaml`, seed 42, 100 epochs, sync validation on `obama_bench_test`, `keep_ema_every_n_epochs=5`), with the arm's `training.editor_mask` the only difference:

```
python -m scripts.deployment.ec2 train trainer-3 --run ex25-b-raised16-s42 -- --config l40s run.character=obama_bench_train training.editor_mask=fixed_raised16 "training.sync_val_clip={data}/characters/obama_bench_test" training.keep_ema_every_n_epochs=5
python -m scripts.deployment.ec2 train trainer-3 --run ex25-d-rect130-s42 -- --config l40s run.character=obama_bench_train training.editor_mask=fixed_rectangle_raised16 "training.sync_val_clip={data}/characters/obama_bench_test" training.keep_ema_every_n_epochs=5
```

Arm A, if a GPU is free: `--run ex25-a-grown8-s42`, `training.editor_mask=fixed_grown8`. Compared with Union hole #1's resolved config (its `train.log`), each run's config differs only in `editor_mask`, its `output_dir` and three settings added since (`cross_fraction` null, `cross_reference` visible, `cross_targets` appearance), which `self_recon` does not read.

**Open.**
- The runs' commit, start times and host are recorded when they start.
- Each run's checkpoint is picked by DA-03's rule on `obama_bench_select` and reported on `obama_bench_test`, as planned.
- The compare tool takes a checkpoint to show an arm's hole: given `obama_bench_train`'s directory, it shows the plain union.
- EX-24's Step 3 runs may want Trainer-3's GPUs as well.

### 2026-12-12: arm B trained and picked on the selection clip

**The run.** `ex25-b-raised16-s42` (Raised hole) on Trainer-1, from `2c60a37`, 2026-12-11 13:24 to 23:26 UTC, 100 epochs, exit code 0. Its log and metrics are in `output/ec2/trainer-1/ex25-b-raised16-s42/` (gitignored); the checkpoints stay on Trainer-1.

**Scoring.** Job `da03-score-t1-ex25-b` on Trainer-1, from `0edb0e8`, 23:59 to 02:17 UTC: the 26 kept checkpoints on `obama_bench_select`, as DA-03 scores every run. The epoch-4 EMA model is left out, as in every run (lip ΔE 14.4: degenerate). `ema_best_sync` is the EMA of epoch 24, the same weights as `ema_epoch024`. Reports: `output/evaluation/da03/scores_ex25-b-raised16-s42{,-no4}.json`; the pooled result: `pick_pooled14.md` (all gitignored).

**DA-03's rule picks it.**
- **Alone,** its pick is EMA epoch 24 (final 3.28). The same weights under the name `ema_best_sync` score 3.29, and EMA epoch 29 scores 3.31, so the three are within the scoring noise.
- **Pooled with the other 13 scored runs** (334 checkpoints, 51 metrics), Raised hole takes the first 12 places. First is EMA epoch 39 (35.51). Union hole #1, EMA epoch 29, the pick until now, is 14th (49.35).
- **Every reading of the rule puts a Raised hole checkpoint first:** mid-rank and plain ranks its `ema_best`, the others EMA epoch 39. Pairwise, its `best_sync` beats all 333 others head to head.
- **Family scores** (mean ranks of 334), Raised hole EMA 39 against Union hole #1 EMA 29: shape 33.1 against 35.3, motion 13.6 against 16.8, appearance 68.6 against 54.0, leakage 26.8 against 91.3. The gain is the leak; appearance is the cost.

**The readings,** cross-driven on the selection clip unless marked self. The two Union hole seeds' picks show the seed noise:

| Reading | Union hole #1, EMA 29 | Union hole #2, EMA 34 | Raised hole, EMA 39 | Raised hole, EMA 24 |
|---|---|---|---|---|
| Opening r with the edited frame (the leak) | 0.150 | 0.148 | **0.077** | **0.076** |
| Opening r with the driver | 0.857 | 0.850 | 0.880 | 0.884 |
| Sync-C | 6.35 | 6.36 | 6.58 | 6.82 |
| Spread ratio | 0.824 | 0.801 | 0.830 | 0.845 |
| Area ratio | 0.996 | 0.971 | 0.950 | 0.954 |
| Lip ΔE | 3.59 | 3.79 | 4.04 | 3.95 |
| Seam ΔE inside, at each run's own edge | 2.95 | 2.96 | 3.30 | 3.29 |
| Self PSNR / PSNR in the mouth box | 30.64 / 27.41 | 30.68 / 27.49 | 30.16 / 27.09 | 30.11 / 27.01 |
| Self LPIPS | 0.0485 | 0.0478 | 0.0536 | 0.0550 |

- **The leak halves,** 0.150 to 0.077, about 50 times the seeds' difference. The mouth follows the driver more (r 0.857 to 0.880), Sync-C rises by 0.24-0.47 and the spread ratio holds: no loss of sync or range.
- **What it costs:**
  - The mouth's area is 5% under the driver's (area ratio 0.950), beyond the seeds' difference (0.026).
  - The lips are further from the real colour: lip ΔE 4.04 against 3.59, about twice the seeds' difference.
  - The edge shows more: seam ΔE 3.30 against 2.95. The edge now runs through the nose's base and the cheeks.
  - Self-driven PSNR falls 0.5 dB and LPIPS rises 0.005. The whole-crop numbers fall partly by construction (the editor regenerates 4.9% more of the crop), but the mouth box loses 0.3-0.4 dB as well.
- **Against the decision rule** (How to measure, "The decision"): on this clip it lowers the leak far beyond seed noise without losing sync or range. Its image cost and the visual check are Oliver's to judge.

**Next.**
- Job `ex25-b-follow` on Trainer-1, from `0edb0e8` (started 02:40 UTC, about 40 min):
  - EMA 39 (the pooled pick) and EMA 24 (the run's own pick) on `obama_bench_test` with videos;
  - the sync check with both references on every kept EMA checkpoint;
  - EX-09's gain sweep on EMA 39.
- Then the visual check with Oliver.
- Not yet built: the image cost read in the band the arm adds, and the seam split by how far the driver's and the edited frame's openings differ (How to measure).
- Arm D waits for a GPU (OVERVIEW).

### 2026-12-12: arm B on the test clip

**The job.** `ex25-b-follow` on Trainer-1, from `0edb0e8`, 02:39 to 03:12 UTC. Outputs: `output/ec2/trainer-1/ex25-b-follow/output/ex25-b-raised16-s42/` (gitignored): `test_ema_epoch039.json`, `test_ema_epoch024.json` with their renders, `gain_ema_epoch039.json` and `sync_check.json`.

**All 698 frames of `obama_bench_test`, cross-driven unless marked self.** Union hole #1, EMA epoch 29 is from `ex22-pick-test` (DA-03). EX-22's seed noise: Sync-C 0.27, spread ratio 0.031, r with the edited frame 0.005-0.007.

| Reading | Union hole #1, EMA 29 | Raised hole, EMA 39 | Raised hole, EMA 24 |
|---|---|---|---|
| Sync-C / Sync-D | 6.59 / 8.48 | **7.05** / 8.02 | **7.12** / 7.93 |
| Spread ratio, FAN / MediaPipe | 0.830 / 0.874 | 0.844 / 0.870 | 0.859 / 0.884 |
| Opening r with the driver | 0.886 | 0.901 | 0.900 |
| Opening r with the edited frame, FAN / MediaPipe (the leak) | 0.189 / 0.222 | **0.136 / 0.164** | **0.152 / 0.156** |
| Area ratio | 0.965 | 0.943 | 0.943 |
| Lip ΔE | 1.56 | 1.66 | 1.71 |
| Teeth ratio | 0.721 | 0.794 | 0.786 |
| Seam ΔE inside / outside, at each run's own edge | 1.24 / 0.85 | 1.10 / 0.99 | 1.10 / 0.98 |
| Self PSNR / PSNR in the mouth box / LPIPS | 32.53 / 31.02 / 0.0288 | 32.42 / 30.74 / 0.0306 | 32.38 / 30.63 / 0.0315 |

- **The leak falls by 0.053 (FAN) and 0.058 (MediaPipe),** about eight times the seeds' difference. That is 28%, not the selection clip's half: Step 2 found the band above the hole carries about half of the leak on this clip and almost all of it on the selection clip.
- **Sync rises:** Sync-C by 0.46 (EMA 39) and 0.53 (EMA 24), about twice the seed noise. The range holds (spread ratio within the noise).
- **The costs are smaller than on the selection clip.**
  - Lip ΔE is 0.10 higher.
  - The seam inside is better (1.10 against 1.24), the seam outside worse (0.99 against 0.85).
  - Self-driven PSNR is 0.1 dB lower, 0.3 dB in the mouth box, and LPIPS is 0.002 higher.
- **DA-03's rule, read on this clip** (22 reports, the leaderboard's test tab; a reading, not the pick): Raised hole, EMA epoch 39 is first (1.88), EMA epoch 24 second (2.53), Union hole #1, EMA epoch 29 third (3.80). Every competing reading puts a Raised hole checkpoint first. On this clip its appearance family is the best of the 22 (1.60 against 3.60).

**The gain sweep** (EX-09's, the sync check on all 698 frames with the pool's reference; Union hole #1's from `ex19-v2-follow-p075-s42`, the same code). Sync-C / spread ratio / r with the edited frame:

| z_lips gain | ×1 | ×1.25 | ×1.5 | ×2 |
|---|---|---|---|---|
| Union hole #1, EMA 29 | 6.66 / 0.825 / 0.191 | 6.86 / 0.892 / 0.180 | 7.01 / 0.938 / 0.162 | 7.23 / 0.989 / 0.148 |
| Raised hole, EMA 39 | 7.07 / 0.840 / 0.144 | 7.28 / 0.913 / 0.123 | 7.40 / 0.974 / 0.111 | 7.50 / 1.052 / 0.104 |

- Without a gain, Raised hole reaches Union hole #1's Sync-C at ×1.5 and its leak at ×2.
- The gain still helps it as much as it helps Union hole #1, so the best gain does not move toward 1. The larger hole and the gain add up.
- The gain on the blendshapes (mouth, jaw) does what it did for Union hole #1: more range, no more sync.

**For the eye** (EX-26's tools; A is Union hole #1, EMA 29, B is Raised hole, EMA 39; the hole drawn is Raised hole's, rows 130-255, 33.09%):
- The video: `output/evaluation/compare/fixed1-ema29_vs_raised-ema39_cross_lips-3s.mp4`, five 3-second windows where the two differ most on the lips, with its plot `..._disagreement.png`.
- The frame browser: `output/evaluation/compare/fixed1-ema29_vs_raised-ema39_cross_frames/index.html`, the 40 frames where they differ most.
- The holes drawn on test-clip frame 194: `output/evaluation/ex25/masks/ex25_holes_frame194.png` (gitignored), from the three regions' `editor_mask_*.npy`. Union hole #1's top edge is at row 146 under the nose and slopes down along the cheeks to the crop's bottom, columns 28-227. Raised hole moves each column's top edge up 16 rows: row 130 at the centre, at the base of the nose, and a band of the same height along the sloping sides. Arm D is the rectangle rows 130-255, columns 28-227, which also takes the cheeks beside the sides.
- The spec: `output/evaluation/compare/fixed1-ema29_vs_raised-ema39_cross.json`. Raised hole's hole is read from its EMA epoch 39 checkpoint, copied to the laptop for this (`output/ec2/trainer-1/ex25-b-ema39-copy/`, MD5-checked).
- **Against the driver** on the lips, over the clip: A 8.43, B 7.87 levels; B is the nearer in 76% of frames. The two differ by a median of 3.00 on the lips, more than Union hole #1 and Shape-judged 25% #1 did (2.23).
- **First look** (frames 194, 643 and 17, where they differ most): B shows more of the dark opening and both rows of teeth where the driver does; A's opening is narrower. In these frames there is no visible edge in the band under the nose. Both are softer than the real frame.

**Against the decision rule:** on both clips the leak falls beyond seed noise, and sync and range hold. What is left is Oliver's: the image cost against that gain, and the visual check.

**Next.**
- Oliver's visual check, and his decision.
- The plan's second seed for an arm that wins: Raised hole #2 (seed 43), about 10 GPU-hours.
- Arm D waits for a GPU.

### 2026-12-12: arm D started

Trainer-3 started at 04:42 UTC, after about 16 h without AWS capacity.

- **The latents** (job `ex25-step3-latents-t3`, Trainer-3, from `598f133`, 04:44 to 04:49 UTC): arms B and D, so that a second seed of arm B can also run there. The records match the shares table: `fixed_raised16` 33.09%, `2734ba66…`; `fixed_rectangle_raised16` 38.45%, `f1d132ce…`.
- **The run** `ex25-d-rect130-s42` on Trainer-3, from `598f133`, since 04:57 UTC, about 10 h, with the command in "The runs" above. Its log reads `Editor mask: fixed_rectangle_raised16 (38.5% of the 256x256 crop)`.
- **When it ends:** DA-03's rule on `obama_bench_select`, pooled with every scored run, then the test clip, as for arm B.

### 2026-12-12: the image cost in the band, and the seam by quartile (test clip)

**The tool.** `scripts/evaluation/hole_cost.py`, from `56337d5`, run on the laptop (07:50 UTC, about 2 min). It reads the stage1 command's saved renders, so it needs no trainer GPU:
- Union hole #1, EMA 29: `ex22-pick-test/ema_epoch029`.
- Raised hole, EMA 39: `ex25-b-follow/.../test_ema_epoch039`.

Each render is read with its own hole:
- **Union hole #1:** the plain union, from `obama_bench_train`'s region file. It was copied from Trainer-3; its record matches (`fc25e226…`).
- **Raised hole:** read from its EMA 39 checkpoint.

The clip is the trainers' `data/evaluation/obama_bench_test`, copied to the laptop.
- The laptop's older `data/characters/obama_bench_test` is a different preparation of the same video. Its pixels differ by rounding (at most 1 level) and its landmarks by 0.009 px on average.
- Read against that older copy, the whole-crop PSNR came out 0.007 dB below the harness's. Against the trainers' copy, the whole-crop PSNR, SSIM and LPIPS equal the harness's to four decimals, and the seam means equal the table above.

Report: `output/evaluation/ex25/hole_cost/test_fixed1-ema29_raised-ema39.json` (gitignored).

**Self-driven, by region.** Each cell is PSNR (dB) / SSIM / LPIPS.
- PSNR is of the region's mean squared error.
- SSIM and LPIPS are their per-pixel maps' means. Their windows reach past a region's edge, a few pixels for SSIM and tens for LPIPS, so the band's numbers also see the face on either side.

| Region (share of the crop) | Union hole #1, EMA 29 | Raised hole, EMA 39 |
|---|---|---|
| Whole crop | 32.53 / 0.949 / 0.0288 | 32.42 / 0.946 / 0.0306 |
| The plain union's hole (28.2%): both generate it | 28.18 / 0.903 / 0.0511 | 28.18 / 0.900 / 0.0533 |
| The band Raised hole adds (4.9%, 3,200 px: the 16 rows above the union in each column) | 37.96 / 0.964 / 0.0265 | **35.12 / 0.946 / 0.0355** |
| Outside both holes (66.9%) | 37.98 / 0.966 / 0.0196 | 37.81 / 0.965 / 0.0207 |

- **Generating the band costs 2.8 dB,** 0.017 SSIM and 0.009 LPIPS there. In Union hole #1 the band is outside the hole, so it only passes through the VAE.
- **The generated band is still close to the real face.** At 35.1 dB it is 7 dB nearer the truth than the mouth's region (28.2): the nose's base and the cheeks move little.
- **The mouth's region costs nothing.** In the plain union's hole, where both editors generate, PSNR is the same (28.18). Its SSIM and LPIPS are a little worse (0.003, 0.002), at least partly because their windows reach into the band.
- **The face outside both holes is 0.17 dB lower.** It is never generated, so this is the editor's reconstruction of the visible face, not spill: PSNR reads each pixel alone.
- **Where the whole crop's 0.11 dB comes from:** by mean squared error, about three fifths is the band and two fifths the face outside both holes.

**The seam by quartile** of how far the driver's FAN opening is from the edited frame's. Cross-driven, at each run's own edge, ΔE inside / outside, 174-176 frames per quartile:

| Disagreement | < 0.025 | 0.025-0.045 | 0.045-0.081 | > 0.081 | All |
|---|---|---|---|---|---|
| Union hole #1, EMA 29 | 1.27 / 0.88 | 1.23 / 0.86 | 1.25 / 0.82 | 1.21 / 0.84 | 1.24 / 0.85 |
| Raised hole, EMA 39 | 1.07 / 1.01 | 1.11 / 0.96 | 1.11 / 0.99 | 1.10 / 0.99 | 1.10 / 0.99 |

- **Neither seam grows with the disagreement.** Raised hole's seam reads the same where the driver's opening is farthest from the edited frame's as where they agree: 1.10 against 1.07 inside, 0.99 against 1.01 outside.
- So on this clip the seam's colour shows no mismatch that the leak was hiding (Oliver's question in "What counts").
- **The difference between the runs is the same in every quartile:** Raised hole is better inside (by 0.11-0.20) and worse outside (by 0.10-0.17).
- **What this does not show:** the seam ΔE reads colour in bands along the edge. A mismatch of shape, such as cheeks or folds that go with the edited frame's mouth, is for the visual check.

**Not read yet.**
- **The selection clip:** DA-03's scoring saves renders only for the named checkpoints (best, ema_best and so on), not for EMA 39 or Union hole #1's EMA 29, so it needs a render job on a GPU.
- **Arm D,** once its test-clip renders exist. Its hole contains Raised hole's, so one run of the tool reads both bands.

### 2026-12-12: Oliver's visual check, and the hole's shape set aside

- **The visual check** (the comparison video and the frame browser): Raised hole is "clearly better and follows the driver better" (Oliver).
- **Which arm is adopted** waits for arm D's scores (2026-12-12 evening), then the plan's second seed of that arm.
- **The hole's shape** (Oliver): the half-moon holes of the published editors (flat top, round bottom) differ from ours in the top edge and in the crop's bottom corners. On this footage arm D's rectangle shares the flat top, so its result stands in for a half-moon's, with the caveat that a half-moon has less to generate and probably better fidelity. Further shapes wait in [EX-28](../EX-28-the-hole-s-shape/README.md), after the full pipeline (Stage 1, 1.5 and 2).

### 2026-12-12: arm D trained and picked on the selection clip

**The run.** `ex25-d-rect130-s42` (Rectangle hole) on Trainer-3, from `598f133`, 04:57 to 15:04 UTC, 100 epochs, exit code 0. Its log reads `Editor mask: fixed_rectangle_raised16 (38.5% of the 256x256 crop)`. Log: `output/ec2/trainer-3/ex25-d-rect130-s42/` (gitignored); the checkpoints stay on Trainer-3.

**Scoring.** Job `da03-score-t3-ex25-d` on Trainer-3, from `598f133`, 15:06 to 17:22 UTC: the 26 kept checkpoints on `obama_bench_select`. The epoch-4 EMA model is left out, as in every run (lip ΔE 13.7). Its EMA best-sync model is the EMA of epoch 20, which is not a kept epoch, so only EMA epoch 99 and the latest EMA hold the same weights. Reports: `output/evaluation/da03/scores_ex25-d-rect130-s42{,-no4}.json`; pooled result: `pick_pooled15.md`; the leaderboard is regenerated (`859b037`).

**DA-03's rule picks it.**
- **Pooled with the other 14 scored runs** (359 checkpoints), Rectangle hole takes the first 10 places. First is EMA epoch 39 (31.02), 2.13 ahead of its EMA epoch 24. Raised hole's best is 11th (EMA epoch 39, 40.73); Union hole #1, EMA epoch 29 is 33rd (60.98). With Shape-judged 20% added (384 checkpoints, `pick_pooled16.md`) the order at the top holds: Rectangle hole, EMA 39 first (31.62), Raised hole, EMA 39 11th.
- **Alone,** its pick is EMA epoch 24 (3.16), then `ema_best` (3.46, the EMA of the 29th epoch).
- **Mid-rank and plain ranks** put its `ema_best` and EMA epoch 24 first, EMA 39 third. The pairwise reading puts Raised hole's `best_sync` first, as before; Rectangle hole's EMA 24 is second.
- **Family scores** (mean ranks of 359), EMA 39 against Raised hole's EMA 39: shape 27.6 against 38.7, motion 16.7 against 16.8, appearance 45.6 against 76.0, leakage 34.2 against 31.4. It gains on shape and appearance and gives back a little leakage.

**The readings,** cross-driven on the selection clip unless marked self:

| Reading | Union hole #1, EMA 29 | Union hole #2, EMA 34 | Raised hole, EMA 39 | Rectangle hole, EMA 39 | Rectangle hole, EMA 24 |
|---|---|---|---|---|---|
| Opening r with the edited frame, FAN / MediaPipe (the leak) | 0.150 / 0.124 | 0.148 / 0.104 | **0.077 / 0.055** | 0.101 / 0.065 | 0.088 / 0.056 |
| Blendshapes' mean r with the edited frame | 0.165 | 0.144 | **0.038** | **0.038** | **0.038** |
| Opening r with the driver | 0.857 | 0.850 | 0.880 | 0.855 | 0.871 |
| Sync-C / Sync-D | 6.35 / 8.77 | 6.36 / 8.74 | 6.58 / 8.64 | 6.68 / 8.56 | **6.84 / 8.42** |
| Spread ratio | 0.824 | 0.801 | 0.830 | 0.822 | 0.853 |
| Area ratio | 0.996 | 0.970 | 0.950 | 0.979 | 0.979 |
| Lip ΔE | 3.59 | 3.79 | 4.04 | 3.74 | 3.63 |
| Seam ΔE inside / outside, at each run's own edge | 2.95 / 1.58 | 2.96 / 1.58 | 3.30 / 1.74 | 3.01 / **1.46** | 3.00 / **1.46** |
| Self PSNR / PSNR in the mouth box / LPIPS | 30.64 / 27.41 / 0.0485 | 30.68 / 27.49 / 0.0478 | 30.16 / 27.09 / 0.0536 | 29.91 / 27.06 / 0.0582 | 29.88 / 27.00 / 0.0601 |

- **Against Union hole #1,** the leak falls on every reader (blendshapes 0.165 to 0.038), and sync rises by 0.33-0.49.
- **Against Raised hole,** it is a trade:
  - The leak is the same on the blendshapes and a little higher on FAN (0.088-0.101 against 0.077).
  - Sync is a little higher (6.68-6.84 against 6.58).
  - The mouth's colour, area and seam are better: lip ΔE 3.63-3.74 against 4.04, area ratio 0.979 against 0.950, seam 3.00 / 1.46 against 3.30 / 1.74. Its edge runs down the cheeks rather than across them.
  - The whole crop costs more, as it must: 5.4% more of it is generated. Self PSNR is 0.25-0.3 dB lower and LPIPS 0.005-0.007 higher. The mouth box is within 0.1 dB.
- So the rule's appearance family, which reads the mouth, favours it, and whole-crop fidelity does not.

**Next.** The test clip, below.

### 2026-12-12: arm D on the test clip, and both arms' second seeds

**The job.** `ex25-d-follow` on Trainer-3, from `598f133`, 17:36 to 18:08 UTC. Outputs: `output/ec2/trainer-3/ex25-d-follow/output/ex25-d-rect130-s42/` (gitignored). They hold `test_ema_epoch039.json` and `test_ema_epoch024.json` with their renders, `gain_ema_epoch039.json` and `sync_check.json`.

**All 698 frames of `obama_bench_test`, cross-driven unless marked self.** EX-22's seed noise: Sync-C 0.27, spread ratio 0.031, r with the edited frame 0.005-0.007.

| Reading | Union hole #1, EMA 29 | Raised hole, EMA 39 | Raised hole, EMA 24 | Rectangle hole, EMA 39 | Rectangle hole, EMA 24 |
|---|---|---|---|---|---|
| Sync-C / Sync-D | 6.59 / 8.48 | 7.05 / 8.02 | 7.12 / 7.93 | 7.08 / 8.06 | **7.33 / 7.85** |
| Spread ratio, FAN / MediaPipe | 0.830 / 0.874 | 0.844 / 0.870 | 0.859 / 0.884 | 0.866 / 0.868 | **0.880 / 0.905** |
| Opening r with the driver | 0.886 | 0.901 | 0.900 | 0.892 | 0.899 |
| Opening r with the edited frame, FAN / MediaPipe (the leak) | 0.189 / 0.222 | **0.136** / 0.164 | 0.152 / **0.156** | 0.168 / 0.168 | 0.149 / 0.164 |
| Blendshapes' mean r with the edited frame | 0.190 | 0.063 | 0.055 | 0.073 | **0.053** |
| Area ratio | 0.965 | 0.943 | 0.943 | 0.962 | 0.956 |
| Lip ΔE | 1.56 | 1.66 | 1.71 | 1.62 | 1.64 |
| Teeth ratio | 0.721 | 0.794 | 0.786 | 0.748 | 0.735 |
| Seam ΔE inside / outside, at each run's own edge | 1.24 / 0.85 | 1.10 / 0.99 | 1.10 / 0.98 | **0.88** / 0.94 | 0.92 / 0.96 |
| Self PSNR / PSNR in the mouth box / LPIPS | 32.53 / 31.02 / 0.0288 | 32.42 / 30.74 / 0.0306 | 32.38 / 30.63 / 0.0315 | 32.45 / 30.75 / 0.0327 | 32.37 / 30.61 / 0.0336 |

- **Against Union hole #1,** Rectangle hole meets the decision rule as Raised hole did. The leak falls beyond seed noise on every reader (blendshapes 0.190 to 0.053-0.073), and Sync-C rises by 0.49-0.74.
- **Against Raised hole, the two are within the seeds' difference on sync and range.** At EMA 39, Raised hole's FAN leak is lower (0.136 against 0.168), while EMA 24 reads the same for both (0.149-0.152).
- **The seam is Rectangle hole's clearest gain,** inside 0.88-0.92 against 1.10. Its edge runs down the cheeks, not across them, and it does not grow where the driver and the edited frame disagree most (by quartile: 0.86-0.90 inside, 0.91-0.97 outside).
- **The cost is the cheeks it regenerates:** LPIPS 0.0327 against 0.0306. Whole-crop and mouth-box PSNR are the same as Raised hole's.

**DA-03's rule, read on this clip** (24 reports, the leaderboard's test tab; a reading, not the pick):
- **By the rule:** Rectangle hole, EMA 39 first (2.33), Raised hole, EMA 39 second (2.42), Rectangle hole, EMA 24 third (2.50). Union hole #1, EMA 29 is fifth (4.86).
- **Mid-rank, plain ranks and the pairwise reading** put Rectangle hole, EMA 24 first. The blur σ trial puts Rectangle hole, EMA 39 first.

**The gain sweep** (z_lips; Sync-C / spread ratio / r with the edited frame):

| z_lips gain | ×1 | ×1.25 | ×1.5 | ×2 |
|---|---|---|---|---|
| Union hole #1, EMA 29 | 6.66 / 0.825 / 0.191 | 6.86 / 0.892 / 0.180 | 7.01 / 0.938 / 0.162 | 7.23 / 0.989 / 0.148 |
| Raised hole, EMA 39 | 7.07 / 0.840 / 0.144 | 7.28 / 0.913 / 0.123 | 7.40 / 0.974 / 0.111 | 7.50 / 1.052 / 0.104 |
| Rectangle hole, EMA 39 | 7.05 / 0.847 / 0.152 | 7.32 / 0.908 / 0.136 | 7.44 / 0.959 / 0.129 | 7.55 / 1.031 / 0.105 |

The two arms respond to the gain the same way.

**The image cost in the bands** (`hole_cost`, from `8509986`, on the laptop; self-driven PSNR / SSIM / LPIPS by region). The rectangle's band is its hole less the plain union: Raised hole's band plus the cheek wedges beside it, 10.2% of the crop.

| Region | Union hole #1, EMA 29 | Raised hole, EMA 39 | Rectangle hole, EMA 39 |
|---|---|---|---|
| The plain union (28.2%; every editor generates it) | 28.18 / 0.903 / 0.0511 | 28.18 / 0.900 / 0.0533 | 28.30 / 0.902 / 0.0541 |
| Raised hole's band (4.9%) | 37.96 / 0.964 / 0.0265 (passed through) | 35.12 / 0.946 / 0.0355 | 35.07 / 0.946 / 0.0389 |
| Rectangle hole's band (10.2%) | 39.41 / 0.970 / 0.0230 (passed through) | 37.00 / 0.959 / 0.0301 (in part) | 35.68 / 0.949 / 0.0387 |
| Outside every hole (61.5%) | 37.78 / 0.965 / 0.0196 | 37.66 / 0.965 / 0.0203 | 37.60 / 0.964 / 0.0219 |

- **Generating the cheeks costs 3.7 dB there** (39.41 passed through, 35.68 generated). As with Raised hole's band, the generated face stays 7 dB nearer the truth than the mouth's region.
- **In Raised hole's band the two generate the same face** (35.12 against 35.07 dB), and in the mouth's region Rectangle hole is 0.12 dB better.
- Report: `output/evaluation/ex25/hole_cost/test_fixed1_raised_rect.json` (gitignored). Rectangle hole's hole is read from its region file (`output/evaluation/ex25/regions/`, record `f1d132ce…`), which `8509986` lets `load_hole` take.

**For the eye** (EX-26's tools; A is Raised hole, EMA 39, B is Rectangle hole, EMA 39; the hole drawn is the rectangle):
- The videos, each with five 3-second windows:
  - `output/evaluation/compare/raised-ema39_vs_rect-ema39_cross_lips-3s.mp4`: the windows where the two differ most on the lips;
  - `..._hole-3s.mp4`: the windows where they differ most over the whole hole, so the cheeks count.
- The frame browser: `..._frames/index.html`.
- **They are close.** On the lips they differ by a median of 2.55 levels, less than Union hole #1 and Raised hole did (3.00). Against the driver on the lips: A 7.87, B 7.91 levels; A is the nearer in 53% of frames. In the frame where they differ most, the mouths look alike; the difference map lights the lips' edges and the jaw line.

**The second seeds.** The two arms are within the seeds' difference of each other, so both second seeds run, on Trainer-3 from `598f133` since 18:28 UTC, about 10 h. They use the command in "The runs" with `run.seed=43`:
- `ex25-b-raised16-s43` (Raised hole #2), GPU 1;
- `ex25-d-rect130-s43` (Rectangle hole #2), GPU 2.

Between `2c60a37` (Raised hole) and `598f133`, only preprocessing changed.

**Against the decision rule:** both arms lower the leak beyond seed noise without losing sync or range. Which is adopted is Oliver's call, after the visual check. DA-03's rule prefers Rectangle hole on both clips, narrowly on the test clip. It has the better seam and the flat top of the published holes; its cost is more face to generate (38.5% against 33.1%).

### 2026-12-12: Rectangle hole is the default on today's crop

**Decided by Oliver:** Rectangle hole (arm D) is the default hole until the crop is reworked to hold the chin ([EX-29](../EX-29-a-crop-with-room-below-the-chin/README.md)). On that crop, [EX-28](../EX-28-the-hole-s-shape/README.md) tries a half-moon in LatentSync's style, with the nose cut out, fitted to this character from its landmarks. The second seeds of both arms (Raised hole #2 and Rectangle hole #2) are reported when they land, on 2026-12-13.

**The combined run** uses it with [EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md)'s stable-point crops (adopted the same day). Its data is prepared on Trainer-3 (`combined-stable-data`, from `47f71d4`): the three stable-point characters, as EX-24's Step 3 makes them, and the rectangle's latents of the training character.

The data job ran four times on Trainer-3. Each stop was a check, before anything was written:
- The training character's audio had no recorded offset there, so it was redone (`prepare_character --audio-only`). Waveform and voiced-frame flags are byte-equal to Trainer-1's. The mel differs only in float rounding: sums 140316.087355 against 140316.087360.
- An empty folder left by the first attempt was removed.

`combined-stable-data4` (from `47f71d4`) exited 0 at 21:09 UTC. Each stable-point character passed validation and has the same frames, Stage 1 splits and reference pool as its five-point twin.

**Refitted on the stable-point frames, the rectangle covers rows 127-255, columns 32-223: 37.79% of the crop.** On the five-point crops it covers rows 130-255, columns 28-227: 38.45%. Its latents for the training character are written. The two arms that train on it are in [EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md).

### 2026-12-13: both arms' second seeds

**The runs,** on Trainer-3, 100 epochs each, exit code 0, with the command in "The runs" and `run.seed=43`:
- `ex25-d-rect130-s43` (Rectangle hole #2), from `598f133`, 2026-12-12 18:28 to 2026-12-13 04:35 UTC;
- `ex25-b-raised16-s43` (Raised hole #2), from `805f564`, 2026-12-12 18:59 to 2026-12-13 05:13 UTC. Its first launch, from `598f133`, stopped at epoch 3: the trainer's per-epoch sync check raised an error on a frame where an early EMA model's mouth had closed to a line. `805f564` makes that reading give no value in such a frame, and changes nothing else in training.

Logs: `output/ec2/trainer-3/ex25-{d-rect130,b-raised16}-s43/` (gitignored); the checkpoints stay on Trainer-3.

**Scoring.** Jobs `da03-score-t3-ex25-d-s43` (04:36 to 06:50 UTC) and `da03-score-t3-ex25-b-s43` (05:15 to 07:29 UTC) on Trainer-3, from `805f564`: each run's 26 kept checkpoints on `obama_bench_select`. The epoch-4 EMA models are left out, as in every run (lip ΔE 14.1 and 14.6). In both runs EMA epoch 99 and the latest EMA hold the same weights, and Raised hole #2's EMA best-sync model is its EMA epoch 34; each pair was compared tensor by tensor on the host. Reports: `output/evaluation/da03/scores_ex25-{d-rect130,b-raised16}-s43{,-no4}.json` (gitignored). Both runs are on the leaderboard.

**DA-03's rule:**
- **Alone,** each run's pick is EMA epoch 29. Rectangle hole #2's leads its EMA 39 by 0.16 (3.66 against 3.83); Raised hole #2's leads its EMA 19 by 0.84 (3.11 against 3.94). Picks: `output/evaluation/da03/pick_ex25-{d,b}-s43.md` (gitignored).
- **Pooled on the leaderboard** (467 checkpoints of 20 runs), each run's best checkpoint places:
  - Rectangle hole 1st (EMA 39), Rectangle hole #2 7th (EMA 29);
  - Raised hole 10th (`ema_best`, the EMA of epoch 23), Raised hole #2 11th (EMA 29).
  - Union hole #1's best is 88th.
- So both Rectangle hole seeds place above both Raised hole seeds.

**The readings,** cross-driven on the selection clip unless marked self. The two Union hole seeds' picks differ by 0.01 in Sync-C, 0.023 in spread ratio and 0.002 in the FAN leak on this clip:

| Reading | Raised hole, EMA 39 | Raised hole #2, EMA 29 | Rectangle hole, EMA 39 | Rectangle hole, EMA 24 | Rectangle hole #2, EMA 29 | Rectangle hole #2, EMA 39 |
|---|---|---|---|---|---|---|
| Opening r with the edited frame, FAN / MediaPipe (the leak) | 0.077 / 0.055 | **0.069 / 0.036** | 0.101 / 0.065 | 0.088 / 0.056 | 0.089 / 0.049 | 0.083 / 0.040 |
| Blendshapes' mean r with the edited frame | 0.038 | 0.036 | 0.038 | 0.038 | 0.036 | 0.043 |
| Opening r with the driver | 0.880 | 0.890 | 0.855 | 0.871 | 0.873 | 0.874 |
| Sync-C / Sync-D | 6.58 / 8.64 | 6.75 / 8.47 | 6.68 / 8.56 | 6.84 / 8.42 | 6.70 / 8.51 | 6.61 / 8.57 |
| Spread ratio | 0.830 | 0.824 | 0.822 | 0.853 | 0.834 | 0.819 |
| Area ratio | 0.950 | 0.950 | 0.979 | 0.979 | 0.972 | 0.976 |
| Lip ΔE | 4.04 | 4.03 | 3.74 | 3.63 | 3.82 | 3.94 |
| Seam ΔE inside / outside, at each run's own edge | 3.30 / 1.74 | 3.24 / 1.71 | 3.01 / **1.46** | 3.00 / **1.46** | 3.08 / 1.59 | 3.10 / 1.57 |
| Self PSNR / PSNR in the mouth box / LPIPS | 30.16 / 27.09 / 0.0536 | 30.16 / 27.10 / 0.0540 | 29.91 / 27.06 / 0.0582 | 29.88 / 27.00 / 0.0601 | 29.87 / 26.98 / 0.0590 | 29.90 / 27.08 / 0.0582 |

- **Rectangle hole #2 reads like Rectangle hole:** Sync-C 6.70 against 6.68-6.84, the FAN leak 0.089 against 0.088-0.101.
- **Raised hole #2 reads a little better than Raised hole:** Sync-C 6.75 against 6.58, the leak 0.069 / 0.036 against 0.077 / 0.055. Its MediaPipe leak is the lowest of the four.
- **The difference between the arms holds on the second seeds.** Rectangle hole's mouth colour, area and seam are better (lip ΔE 3.82 against 4.03, area ratio 0.972 against 0.950, seam 3.08 / 1.59 against 3.24 / 1.71), at the same cost in the whole crop as on the first seeds (LPIPS 0.059 against 0.054). Outside the edge its lead is smaller on the second seeds: 0.12, against 0.28 on the first.
- **So the decision stands:** Rectangle hole is the default on today's crop (Oliver, 2026-12-12).

**Next.** The test clip on both second seeds, as on the first: `follow_multi.sh` scores the pick and the runner-up on `obama_bench_test` with videos, runs the sync check on every kept EMA checkpoint, and EX-09's gain sweep on the pick. Jobs `ex25-d-follow-s43` (EMA 29 and 39) and `ex25-b-follow-s43` (EMA 29 and 19) on Trainer-3, from `805f564`: done (below).

### 2026-12-13: both second seeds on the test clip

**The jobs,** on Trainer-3, from `805f564`: `ex25-d-follow-s43` (Rectangle hole #2, EMA 29 and 39), 10:35 to 11:08 UTC, and `ex25-b-follow-s43` (Raised hole #2, EMA 29 and 19), 10:46 to 11:19 UTC. First launches failed at once: the chain gave the script no placeholder for `$0`, so its arguments were one place off. Outputs: `output/ec2/trainer-3/ex25-{d,b}-follow-s43/output/` (gitignored), each with the two test-clip reports and their renders, `gain_ema_epoch029.json` and `sync_check.json`. The four reports are in the leaderboard's test tab.

**All 698 frames of `obama_bench_test`, cross-driven unless marked self.** EX-22's seed noise: Sync-C 0.27, spread ratio 0.031, r with the edited frame 0.005-0.007.

| Reading | Raised hole, EMA 39 | Raised hole #2, EMA 29 (pick) | Raised hole #2, EMA 19 | Rectangle hole, EMA 39 | Rectangle hole #2, EMA 29 (pick) | Rectangle hole #2, EMA 39 |
|---|---|---|---|---|---|---|
| Sync-C / Sync-D | 7.05 / 8.02 | 7.12 / 8.01 | 7.02 / 8.04 | 7.08 / 8.06 | 7.15 / 8.04 | 7.06 / 8.10 |
| Spread ratio, FAN / MediaPipe | 0.844 / 0.870 | 0.851 / 0.879 | 0.850 / 0.873 | 0.866 / 0.868 | 0.863 / 0.896 | 0.848 / 0.882 |
| Opening r with the driver | 0.901 | 0.895 | 0.903 | 0.892 | 0.890 | 0.887 |
| Opening r with the edited frame, FAN / MediaPipe (the leak) | 0.136 / 0.164 | 0.146 / 0.170 | **0.139 / 0.160** | 0.168 / 0.168 | 0.161 / 0.166 | 0.160 / **0.159** |
| Blendshapes' mean r with the edited frame | 0.063 | 0.068 | **0.052** | 0.073 | 0.063 | 0.065 |
| Area ratio | 0.943 | 0.931 | 0.944 | 0.962 | 0.954 | 0.961 |
| Lip ΔE | 1.66 | **1.59** | 1.65 | 1.62 | 1.64 | 1.63 |
| Teeth ratio | 0.794 | 0.713 | 0.716 | 0.748 | 0.657 | 0.714 |
| Seam ΔE inside / outside, at each run's own edge | 1.10 / 0.99 | 1.07 / 0.94 | 1.13 / 0.97 | **0.88** / 0.94 | 0.98 / 1.03 | 0.94 / 0.99 |
| Self PSNR / PSNR in the mouth box / LPIPS | 32.42 / 30.74 / 0.0306 | 32.36 / 30.72 / 0.0310 | 32.19 / 30.43 / 0.0320 | 32.45 / 30.75 / 0.0327 | 32.35 / 30.67 / 0.0328 | 32.33 / 30.72 / 0.0325 |

- **Each second seed repeats its first within seed noise:** Sync-C within 0.07, the spread ratio within 0.01, the FAN leak within 0.01.
- **Between the arms, the second seeds are closer than the first.** Raised hole #2's FAN leak is a little lower (0.139-0.146 against 0.160-0.161), and Rectangle hole #2's seam inside the edge stays lower (0.94-0.98 against 1.07-1.13). Sync and range are level.
- Both arms' second seeds stay better than Union hole #1 beyond seed noise: the leak (FAN 0.139-0.161 against 0.189, blendshapes 0.052-0.068 against 0.190) and Sync-C (7.02-7.15 against 6.59).

**DA-03's rule, read on this clip** (30 reports, the leaderboard's test tab; a reading, not the pick):
- Rectangle hole, EMA 24 and 39 first and second (2.98, 3.00).
- Then Raised hole, EMA 39 (3.09), Raised hole #2, EMA 29 (3.12), Raised hole, EMA 24 (3.61), Raised hole #2, EMA 19 (3.83).
- Rectangle hole #2, EMA 39 and 29 seventh and eighth (4.29, 4.46).
- Union hole #1, EMA 29 ninth (7.05). Every larger-hole checkpoint is above it.

So on this clip the second seeds do not repeat the selection clip's order between the arms. There, both Rectangle hole seeds placed above both Raised hole seeds (1st and 7th against 10th and 11th of 467). Here Rectangle hole #2 places below both Raised hole seeds. The decision (Rectangle hole the default on today's crop, Oliver, 2026-12-12) rests on the seam and lip colour and his visual check, and its seam lead holds on both seeds. The arms are closer than the selection clip alone suggests, and on DA-04's 2016 clip Rectangle hole places last of eight.

**The gain sweep** (z_lips on each second seed's pick; Sync-C / spread ratio / r with the edited frame):

| z_lips gain | ×1 | ×1.25 | ×1.5 | ×2 |
|---|---|---|---|---|
| Raised hole, EMA 39 | 7.07 / 0.840 / 0.144 | 7.28 / 0.913 / 0.123 | 7.40 / 0.974 / 0.111 | 7.50 / 1.052 / 0.104 |
| Raised hole #2, EMA 29 | 7.14 / 0.843 / 0.148 | 7.31 / 0.944 / 0.132 | 7.36 / 1.009 / 0.120 | 7.38 / 1.095 / 0.098 |
| Rectangle hole, EMA 39 | 7.05 / 0.847 / 0.152 | 7.32 / 0.908 / 0.136 | 7.44 / 0.959 / 0.129 | 7.55 / 1.031 / 0.105 |
| Rectangle hole #2, EMA 29 | 7.14 / 0.853 / 0.160 | 7.36 / 0.931 / 0.132 | 7.46 / 0.989 / 0.121 | 7.54 / 1.077 / 0.095 |

The second seeds respond to the gain as the first did.
