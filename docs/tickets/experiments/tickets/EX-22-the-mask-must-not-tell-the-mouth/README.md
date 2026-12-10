# EX-22: The mask must not tell the mouth: one fixed region for every frame

| | |
|---|---|
| **Type** | Experiment (an inference-only diagnostic, then a training change behind config) |
| **Category** | Lips representation and expressiveness |
| **Source** | [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md)'s cross-driven Stage 1 numbers (part of the mouth follows the edited frame); a side check of the mask on single frames (2026-12-08, not committed); [COHESION.md](../../../research/COHESION.md) §1.4 (RS-05: a mask that does not follow the edited frame's jaw, and what LatentSync, KeySync, X-Dub, MuseTalk and VidDub do); [PAPER.md](../../../research/PAPER.md) §4.1 (the paper's figures show a rectangular mask) and §7 (the mask's shape and size are not stated) |
| **Depends on** | [EX-01](../EX-01-an-evaluation-harness/README.md) (the harness), [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) (the Stage 1 it is compared with) |
| **Related** | [EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md) (the mask at full jaw-open, the jaw clipped by the crop), [EX-10](../EX-10-the-reference-must-not-supply-the-mouth/README.md) (the same kind of shortcut, through the reference), [EX-18](../EX-18-self-reconstruction-against-cross-reconstruction/README.md) (cross-reconstruction, where the hole and z_lips disagree in training), [EX-21](../EX-21-do-the-metrics-measure-what-they-claim/README.md) (the floors the numbers are read against) |
| **Estimate** | 1 day, plus a Stage 1 run (about 12 h) |
| **Status** | Done (2026-12-09): the fixed mask is the default (Oliver's decision, after Step 3 and a visual check). Cross-driven it beats EX-02 well beyond seed noise in both seeds; the landmark mask's outline leaks too much of the edited frame's mouth, and the landmark-mask runs are closed. The edited frame's remaining share and the larger hole's cost in self-driven image fidelity are left to later tickets |

## Motivation

The Stage 1 editor gets the frame being edited with a region zeroed, and generates the mouth inside it. That region is the frame's own landmark mask (`MaskGenerator.create_mouth_mask`): the convex hull of the mouth contour (points 52-71), the bottom of the chin (0), the left chin (4-8) and the right face (20-24), dilated ten times with a 5×5 kernel. Its bottom edge is the crop's bottom row in every frame, so its top edge moves with the jaw: over the 5,688 training frames of `obama_bench_train` the mask's top row runs from 146 to 171 and its height from 85 to 110 px (correlation with `jawOpen` 0.40). **The outline of the hole tells the editor how open the edited frame's own mouth is.**

In self-reconstruction, the only training this Stage 1 gets, z_lips and the hole always agree, so the editor can read either. In use they disagree: the mouth comes from another frame (cross-driven) or from audio (Stage 2), and the hole still has the edited frame's shape. EX-02 measured the result. Cross-driven, the output's FAN opening correlates 0.69 and 0.67 (seeds 42, 43) with the driver's and 0.28 and 0.35 with the edited frame's own, about 0.68 × driver + 0.3 × edited frame; the range of motion is about 22% smaller (spread ratio 0.71-0.74) and Sync-C is 4.2-4.5 against the truth's 8.38. Self-driven the two agree, so the trainer's validation cannot see it.

The paper does not say what its mask is. Its figures show a rectangle over the lower face in training ([PAPER.md](../../../research/PAPER.md) §4.1), and its shape and size are among the details it never states (§7). A rectangle of one size for every frame would carry nothing about the frame's mouth. Other editors name the leak and remove it ([COHESION.md](../../../research/COHESION.md) §1.4): LatentSync fixes the mask's position and shape because "moving landmarks also provide cues about lip movements"; KeySync extends its box to the image bottom, "preventing any leakage from jaw movements"; X-Dub caps its masks' jaw opening; VidDub takes the union of the masks over 81 frames. The cost is a larger hole, with more to regenerate.

**Example.** Three training frames of `obama_bench_train`: closed (#1489, `jawOpen` 0.01), open (#2634, 0.20) and wide open (#4915, 0.56). Their masks start at rows 167, 157 and 153 and are 89, 99 and 103 px high. An editor that has learnt "a taller hole holds a wider mouth" opens #4915's mouth even when z_lips says closed.

**Evidence that the editor reads the outline** (the side check, on seed 42's `visual_editor_best.pt`, the held-out clip; single frames, judged by eye):

- Read by a linear model, the mask alone predicts held-out `jawOpen`: R² 0.70 from the whole mask at 32×32 (ridge, fit on `obama_bench_train`, scored on `obama_bench_test`), 0.44 from its height, area, top and bottom rows. The masked grey frame gives 0.67.
- Swapping only the mask moves the output's mouth toward what the outline implies, both ways: a closed frame under an open frame's mask opens; an open frame under a closed frame's mask closes. Frame, reference and z_lips are the same in each pair.
- A fixed mask at inference, on this checkpoint, gives blurrier and smaller mouths and a blotch at the right jaw edge: the hole is larger than any the editor saw in training.

## What to try

1. **Diagnostic, inference only** (done, below): on EX-02's seed 42 Stage 1, cross-driven over the whole held-out clip, edit every frame under four masks: the edited frame's own (as trained), the driver's, the union of the two, and one fixed region. If the outline matters, the following of the edited frame should go with it.
2. **Train Stage 1 with a fixed mask** (`training.editor_mask=fixed`): one region for every frame of the character, the union of the landmark masks of its training frames and of their mirror images. Everything else as EX-02's Stage 1 (seed 42, same config, same epochs), so the mask is the only difference. The lips encoder still crops the mouth from each frame's landmark mask: that crop is z_lips' input, not the editor's.
3. If the fixed mask removes the following but costs quality (it zeroes 1.3 times the area of the average landmark mask), consider a jittered landmark mask (below) as a cheaper hole.

### Why the union, and not a rectangle

| Region (`obama_bench_train`, training split) | Share of the 256×256 crop |
|---|---|
| Landmark masks, mean (min-max) | 0.217 (0.181-0.244) |
| Union of the training frames' masks | 0.276 |
| **The fixed region: that union and its mirror image** (rows 146-255, columns 28-227) | **0.282** |
| The rectangle around it | 0.336 |

- The union is the smallest constant region that covers every training frame's mouth, so it destroys the least context: the rectangle zeroes a further 5.4% of the crop, almost all of it cheek and the folds beside the nose above the region's sloping sides, where no training frame's mouth reaches ([a larger hole, EX-25](../EX-25-a-larger-hole/README.md), which tests hiding them).
- The mirror image is added because the flip augmentation trains on mirrored frames. With a symmetric region, a flipped sample has the same hole as any other.
- The region covers the held-out frames too: 0 of the 354 test frames and 2 of the 750 validation frames have a mask pixel outside it (at most 139 px).
- Rare frames widen it: pixels covered by fewer than 1% of the training masks are 2.6% of the crop. A region of only the pixels covered by at least 1% would be 25.0%, but would let the rare open mouths poke out of the hole, which is the cue this experiment removes. The full union is kept.

### Jitter, not implemented

A landmark mask grown by a random dilation and offset per sample would blur the cue rather than remove it: the outline would still follow the jaw on average, and its width and shape still follow the lips. It also cannot use pre-computed masked latents (each sample's hole differs), so the masked target would be VAE-encoded on the fly: one more SDXL encode per sample, about 8-11% of a T4 step by `precompute_latents`' own figure (three encodes are 32% of a step), and one more for the masked reference of a cross batch. K pre-computed variants instead would cost K times the masked latents' disk (58 MB per file per variant for this character). Worth it only if the fixed mask works but its larger hole hurts.

## How to measure

EX-01 on the held-out clip, self- and cross-driven (the clip 349 frames later), against EX-02's seed 42 and 43 Stage 1, read against EX-21's floors and EX-02's seed noise (cross-driven Sync-C 0.27, opening ratio 0.014, spread ratio 0.031):

- **The cue:** the correlation of the cross-driven output's opening with the edited frame's own, and the least-squares fit on driver and edited frame (as in EX-02 Step 3). Near 0 means the hole no longer tells the mouth.
- **The muted mouth:** cross-driven spread ratio, opening ratio (FAN, blur-matched and MediaPipe's beside it, per EX-21), opening r with the driver, Sync-C and Sync-D, LMD.
- **What the larger hole costs:** self-driven PSNR, SSIM, LPIPS and mouth PSNR; the seam ΔE inside and outside, now at the edge of the fixed region (the harness's seam bands follow the editor's mask).

**Which checkpoints are compared** (set before the runs' results, 2026-12-08): the headline is each run's `*_best.pt` against EX-02's `*_best.pt`, the same rule on both sides (lowest validation loss on the validation split), so that the comparison tests the mask, not a change in how a checkpoint is picked. Beside it, the six checkpoints each run keeps (as in EX-02's "Re-picking the Stage 1 checkpoint") and the EMA models of every 5th epoch, scored self- and cross-driven, as curves over training. No checkpoint is picked by its cross-driven numbers on `obama_bench_test` and then reported on that clip: the trainer's sync validation reads its first 250 frames, which the harness's 698 include. In use, z_lips comes from Stage 2's audio, never from the edited frame, so the cross-driven numbers are the ones that stand for it until the audio-driven pipeline is measured; selecting on them needs a selection clip apart from the reported one.

The fixed mask wins if the edited frame's share falls to the floor and the cross-driven spread ratio and Sync-C rise beyond seed noise, without a self-driven loss beyond the floors. The landmark mask is the incumbent ([D1](../../../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)) and stays otherwise.

## Out of scope

- A mask drawn from a predicted mouth at inference (from Stage 2's output): it needs a landmark predictor in the loop, and is a ticket of its own if the fixed mask fails.
- The crop's margin below the chin (EX-09).
- The crop's alignment: it is fitted on five points, two of them the mouth corners, so the position of the upper face in the crop also moves with the mouth ([COHESION.md](../../../research/COHESION.md) §1.4). A fixed mask does not remove that cue; if the fixed mask leaves part of the following, it is the next suspect.
- The lips encoder's mouth crop: it stays the frame's landmark mask.

## Done when

- [x] The diagnostic: the cross-driven outputs of EX-02's Stage 1 under the four masks.
- [x] The setting: `training.editor_mask=fixed` with its latents, its record in the checkpoints, and every user of an editor reading the mask from the checkpoint.
- [x] A Stage 1 run with the fixed mask, at a recorded commit, measured as above against EX-02's Stage 1 (two seeds, Step 3).
- [x] The outcome is recorded here: the fixed mask adopted as the default, or the landmark mask kept (adopted, Step 3's Decision).

## Progress

### Step 1: the diagnostic (inference only)

EX-02's seed 42 `visual_editor_best.pt` and `lips_encoder_best.pt`, the held-out clip `obama_bench_test` (698 frames), cross-driven by the clip 349 frames later (the edited frames' and the driver's FAN openings correlate 0.003, so the two influences separate). Every frame is edited under four masks, with the same reference and z_lips; each output is scored with EX-01's `score_output` against the driver's audio, and FAN's opening of the output is correlated with the driver's and the edited frame's and fitted on both. The script is a scratch script (not committed), run with the harness at `1b9f154` (its scoring is that of `9fc8dd4`); its output is `output/evaluation/ex02/mask_diag_seed42/mask_diag.json` (gitignored).

| Mask | Area | r driver | r edited frame | Fit: driver, edited | Opening ratio | Spread ratio | Sync-C | Sync-D | LMD (px) | ΔE inside | ΔE outside |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Ground truth | | 1 | | | 1 | 1 | 8.38 | 6.61 | 0 | 0 | 0 |
| The edited frame's own (as trained) | 0.218 | 0.691 | 0.273 | 0.69, 0.27 | 0.896 | 0.738 | 4.27 | 10.76 | 3.23 | 1.42 | 1.14 |
| The driver's | 0.218 | 0.916 | 0.020 | 0.92, 0.02 | 0.926 | 0.899 | 5.63 | 9.42 | 2.52 | 1.48 | 1.20 |
| The union of both | 0.225 | 0.842 | 0.223 | 0.84, 0.22 | 0.949 | 0.741 | 4.85 | 10.11 | 2.82 | 1.62 | 1.20 |
| Fixed: the union of all 698 frames' masks | 0.257 | 0.522 | −0.057 | 0.52, −0.06 | 0.730 | 0.651 | 4.82 | 9.08 | 3.72 | 4.45 | 2.34 |

- **The outline accounts for nearly all the following of the edited frame.** Under the driver's mask, which leaves none of the edited frame's lips visible (as do the union and the fixed mask), the edited frame's share falls from 0.27 to 0.02 and the opening follows the driver at r 0.92. Under the union, which hides both mouths but has the larger of the two outlines, the share is back at 0.22.
- **Something else mutes too.** With the driver's mask, the one this checkpoint reads best, the range is still about 10% short (spread ratio 0.90) and Sync-C is 2.7 below the truth's.
- **A fixed mask on a model trained with landmark masks is out of distribution.** It removes the following entirely (−0.06), but the mouths are smaller (opening ratio 0.73), follow the driver less (0.52) and are off colour (ΔE inside 4.45, against 1.4): the hole is larger than any the model saw. This says nothing about a model trained with a fixed mask, which is step 2.

### Step 2: the fixed mask in training

The region for `obama_bench_train`, from its training split: 0.282 of the crop (table above). The host needs, once, the fixed-mask latents beside the landmark ones (the full latents are reused, so only the two masked files are encoded):

```
python -m flash_lips.scripts.preprocessing.precompute_latents --name obama_bench_train --editor-mask fixed
```

and the run takes `training.editor_mask=fixed`, optionally with `training.keep_ema_every_n_epochs=N` to keep the EMA models of every Nth epoch for choosing the epoch afterwards with EX-01 (fetched with `--checkpoints ema-epochs`).

**The runs.** Both from commit `46e3c31`, EX-02's Stage 1 recipe (`l40s.yaml` as it is: 100 epochs at batch 16, learning rate 1e-4 cosine, validation every epoch, sync validation on `obama_bench_test`, which since `9fc8dd4` also drives the clip cross-driven), with `training.editor_mask=fixed` and `training.keep_ema_every_n_epochs=5`. Each is one job: the fixed-mask latents, then the training.

| Run | Host | Seed | Started (UTC) |
|---|---|---|---|
| `ex22-stage1-fixed` | Trainer-2 | 42 (base) | 2026-12-08 15:45 |
| `ex22-stage1-fixed-seed43` | Trainer-1 | 43 | 2026-12-08 15:46 |

Both hosts made the same region from the same split (`editor_mask_fixed.json`: region SHA-256 `fc25e226…`, split `7d724e5a…`, 28.2% of the crop) and encoded its latents in about 2 minutes. Trainer-1's offset pass (EX-02, Stage 2's data) was stopped for this run, at 70 of 310 records; it resumes after, skipping them. Both ended with exit code 0, seed 42 at 01:44 and seed 43 at 01:54 UTC on 2026-12-09: about 10 h, 5.75 min an epoch.

At the last epoch the trainer's own sync validation (the first 250 frames of `obama_bench_test`) puts the two seeds in the same place, cross-driven:

| Last epoch, live / EMA | Self Sync-C | Cross Sync-C | Cross spread ratio | Cross r with the driver | Cross r with the edited frame |
|---|---|---|---|---|---|
| Seed 42 | 7.74 / 7.77 | 6.32 / 6.34 | 0.733 / 0.737 | 0.879 / 0.880 | 0.144 / 0.142 |
| Seed 43 | 7.92 / 7.86 | 6.18 / 6.25 | 0.714 / 0.716 | 0.871 / 0.870 | 0.147 / 0.149 |

### Step 3: EX-01 on the held-out clip

Each run's six kept checkpoints, scored with EX-01's `stage1` on its host (jobs `ex22-score-s42` on Trainer-2 and `ex22-score-s43` on Trainer-1, commit `bed983f`, all 698 frames of `obama_bench_test`, `--face-landmarker` for MediaPipe's readings, `--amp --batch-size 4 --no-speed`; outputs fetched to `output/ec2/<host>/<job>/`, gitignored). EX-02's scoring predates MediaPipe's, the blur-matched and the edited frame's readings in the harness, so EX-02's two `best` checkpoints were rescored at the same commit (jobs `ex02-rescore-s42` and `ex02-rescore-s43`); their other numbers reproduce EX-02's within the floors (cross Sync-C 4.25 and 4.51 against 4.28 and 4.47, spread ratio 0.739 and 0.712 as before).

**The headline, `best` against `best`** (the lowest validation loss on both sides; both runs' `best` is epoch 33):

| Metric | EX-02 seed 42 | EX-02 seed 43 | **EX-22 seed 42** | **EX-22 seed 43** | Floor or seed noise |
|---|---|---|---|---|---|
| Self Sync-C | 7.85 | 7.88 | 8.16 | 7.94 | 0.10 |
| Self opening ratio (FAN / MediaPipe) | 0.983 / 1.037 | 0.990 / 1.016 | 0.975 / 1.038 | 0.938 / 1.019 | 0.0034 (FAN) |
| Self spread ratio (FAN) | 0.969 | 0.956 | 0.971 | 0.958 | 0.0094 |
| Self LMD (px) | 1.86 | 1.87 | 1.96 | 1.99 | 0.74 |
| Self PSNR, whole crop / mouth (dB) | 33.85 / 31.09 | 33.92 / 31.10 | 32.11 / 30.59 | 32.31 / 30.89 | |
| Self SSIM | 0.954 | 0.954 | 0.947 | 0.948 | 0.007 |
| Self LPIPS, whole crop / mouth | 0.0248 / 0.0553 | 0.0253 / 0.0573 | 0.0303 / 0.0645 | 0.0300 / 0.0633 | 0.0016 (whole) |
| Cross Sync-C | 4.25 | 4.51 | **6.45** | **6.59** | 0.27 between seeds |
| Cross Sync-D | 10.74 | 10.46 | 8.49 | 8.40 | 0.07 |
| Cross opening ratio (FAN / MediaPipe) | 0.897 / 1.018 | 0.912 / 1.017 | 0.941 / 1.027 | 0.901 / 1.001 | 0.014 between seeds |
| Cross spread ratio (FAN / MediaPipe) | 0.739 / 0.748 | 0.712 / 0.751 | **0.790 / 0.837** | **0.791 / 0.814** | 0.031 between seeds |
| Cross r with the driver | 0.690 | 0.671 | **0.887** | **0.871** | 0.010 |
| Cross r with the edited frame (FAN / MediaPipe) | 0.284 / 0.554 | 0.343 / 0.597 | **0.181 / 0.222** | **0.176 / 0.215** | the two drivers correlate 0.004 |
| Cross LMD (px) | 3.23 | 3.22 | 2.62 | 2.68 | 0.74 |
| Cross seam ΔE inside / outside | 1.42 / 1.14 | 1.14 / 0.95 | 1.33 / 0.96 | 1.20 / 1.13 | 0.020 |

**The six checkpoints of each run** (seed 42 / seed 43; seed 42's `best_sync` is the same epoch as its `best`):

| Checkpoint (epoch) | Self Sync-C | Self opening | Self PSNR | Self LPIPS | Cross Sync-C | Cross opening | Cross spread | Cross r | r with the edited frame | Cross ΔE inside |
|---|---|---|---|---|---|---|---|---|---|---|
| `best` (33 / 33) | 8.16 / 7.94 | 0.975 / 0.938 | 32.11 / 32.31 | 0.0303 / 0.0300 | 6.45 / 6.59 | 0.941 / 0.901 | 0.790 / 0.791 | 0.887 / 0.871 | 0.181 / 0.176 | 1.33 / 1.20 |
| `best_sync` (33 / 15) | 8.09 / 8.06 | 0.975 / 0.974 | 32.11 / 31.92 | 0.0303 / 0.0325 | 6.44 / 6.79 | 0.941 / 0.929 | 0.788 / 0.888 | 0.888 / 0.882 | 0.183 / 0.166 | 1.33 / 1.44 |
| `final` (100 / 100) | 7.87 / 7.79 | 0.985 / 0.971 | 32.31 / 32.35 | 0.0291 / 0.0291 | 6.16 / 6.35 | 0.945 / 0.926 | 0.795 / 0.760 | 0.864 / 0.866 | 0.196 / 0.188 | 1.06 / 1.05 |
| `ema_best` (27 / 26) | 8.00 / 7.99 | 1.001 / 0.971 | 32.52 / 32.58 | 0.0289 / 0.0290 | 6.50 / 6.55 | 0.960 / 0.932 | 0.819 / 0.794 | 0.886 / 0.868 | 0.184 / 0.216 | 1.25 / 1.28 |
| `ema_best_sync` (19 / 14) | 7.98 / 7.87 | 0.982 / 0.947 | 32.31 / 32.08 | 0.0302 / 0.0313 | 6.68 / 6.64 | 0.948 / 0.914 | 0.822 / 0.808 | 0.880 / 0.867 | 0.225 / 0.224 | 1.33 / 1.45 |
| `ema_latest_epoch099` (99 / 99) | 7.86 / 7.78 | 0.986 / 0.971 | 32.31 / 32.35 | 0.0291 / 0.0291 | 6.12 / 6.31 | 0.946 / 0.927 | 0.793 / 0.758 | 0.863 / 0.863 | 0.202 / 0.192 | 1.06 / 1.05 |

- **Cross-driven, the mouth follows the driver far better, in both seeds.** Every one of the twelve is above every one of EX-02's twelve checkpoints on Sync-C (6.12-6.79 against 3.69-4.67), on the opening's correlation with the driver (0.86-0.89 against 0.64-0.71) and on the spread ratio (0.76-0.89 against 0.67-0.75); LMD is 2.62-2.71 against 3.22-3.27 for EX-02's seed 43 checkpoints and 3.23 for seed 42's `best`. Best against best, the gains are 2.1-2.2 Sync-C (8 times EX-02's seed difference) and 0.05-0.08 spread ratio (1.7-2.5 times). The two seeds differ by 0.14 Sync-C.
- **The edited frame's share falls, by a third to two thirds, but not to the floor.** FAN's correlation with the edited frame is 0.17-0.23 against 0.28-0.34, MediaPipe's 0.21-0.26 against 0.55-0.60; the trainer's reading on the first 250 frames is 0.14-0.15 for both seeds. With no outline of the edited frame's mouth left, something else still carries it: the crop's alignment, fitted on five points of which two are the mouth corners, is the suspect named under Out of scope.
- **The range is still short of the truth's.** A spread ratio of 0.79 (MediaPipe 0.81-0.84) is a range about 18% smaller by EX-21's warp, against about 22% for EX-02's; Sync-C is 1.8-1.9 below the truth's 8.38.
- **Self-driven, the mouth is as before; the larger hole costs image fidelity.** Sync-C (seed 42's 0.3 higher), the spread ratio and LMD are within their floors of EX-02's or better, and SSIM is at its floor (0.006-0.007 lower). Over the whole crop PSNR is 1.6-1.7 dB lower and LPIPS 0.005-0.006 higher (about 3 floors); in the mouth box the differences are 0.2-0.5 dB and 0.006-0.009, so most of the whole-crop loss is in the band the fixed region adds around the landmark mask (28.2% of the crop against 21.7% on average), which the editor now regenerates. FAN reads seed 43's `best` as less open (0.938), but the other eleven read 0.947-1.001, about EX-02's spread over its checkpoints (0.931-0.990), and MediaPipe reads 1.01-1.04 for both masks: no consistent closing.
- **Training past the validation minimum costs less cross-driven sync than with the landmark mask**: the last epoch is 0.24-0.33 Sync-C below `best` (EX-02: about 0.5).

**Outcome.** By this ticket's rule the fixed mask does not win outright: the cross-driven Sync-C and spread ratio rise beyond seed noise in both seeds, but the edited frame's share is not at the floor, and the self-driven image metrics are worse beyond their floors. Weighing the image cost against the cross-driven gain was left to Oliver.

**Decision (Oliver, 2026-12-09): the fixed mask is better, and the landmark mask is closed.** The landmark mask's outline leaks too much of the edited frame's mouth; in use, z_lips comes from Stage 2's audio, never from the edited frame, so the cross-driven gain is the one that counts. `training.editor_mask` defaults to `fixed` in `base.yaml`; the landmark mask stays in the code (the lips encoder still crops the mouth from it). EX-02's landmark-mask Stage 1 checkpoints (both seeds), its Stage 1.5 run built on them and the copy of seed 42's editor under the data folder were deleted from the trainers and the laptop; their scores, logs and the score jobs' videos are kept. The edited frame's remaining share (the crop's alignment) still needs a ticket of its own.

**For EX-18's sweep, the fixed mask (2026-12-09; confirmed by Oliver the same day).** The rule set for the sweep (its cross-driven Sync-C above EX-02's by more than seed noise, without a self-driven loss beyond the floors) is met on the mouth (Sync-C, spread ratio, LMD, SSIM) but not on whole-crop PSNR and LPIPS, a cost of the hole's size that the sweep does not change. With the fixed mask EX-22's runs are the sweep's arm 0; with the landmark mask arm 0 would need two new runs (EX-02's kept no EMA epochs), and every cross-reconstruction arm would be read through the outline's leak.

**Visual check (Oliver, 2026-12-09).** The cross-driven videos the score jobs saved (`stage1_cross.mkv`, all 698 frames of `obama_bench_test`) were put side by side: the driver, the edited frame, EX-02's two `best`, and EX-22's seed 42 `best` and `ema_best_sync` and seed 43 `best` and `best_sync` (the four with the highest cross-driven Sync-C, 6.45-6.79). The fixed mask's improvement over EX-02's is visible. The four fixed-mask checkpoints are too close to rank by eye: the higher Sync-C looks slightly better, but not surely. The mouth is still somewhat stiff, as the spread ratio of 0.79 says. A winner among checkpoints is therefore picked on metrics against the driver's mouth, which by this ticket's rule needs a selection clip apart from `obama_bench_test` (How to measure).

### The pick (DA-03, 2026-12-10)

Picked on the selection clip `obama_bench_select` by DA-03's rule, from both runs' 25 checkpoints each. Scoring, method and the variants checked are in [DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md) ("EX-22's pick").

- **The pick is seed 42's EMA model of epoch 29:** `visual_editor_ema_epoch029.pt` and `lips_encoder_ema_epoch029.pt` in `runs/ex22-stage1-fixed`, on Trainer-2.
  - It is not a tie, and it is first under every variant tried.
  - Next come seed 42's `ema_best` (epoch 27) and `ema_epoch024`.
- **On `obama_bench_test`,** scored as Step 3 scored the six:

  | Measure | The pick | Seed 42's `best` |
  |---|---|---|
  | Cross Sync-C | 6.59 | 6.45 |
  | Cross spread ratio | 0.830 | 0.790 |
  | Cross r with the driver | 0.886 | 0.887 |
  | Cross r with the edited frame | 0.189 | 0.181 |
  | Seam ΔE inside | 1.24 | 1.33 |
  | Self PSNR | 32.53 | 32.11 |
  | Self LPIPS | 0.0288 | 0.0303 |

- **The rule's trade is kept (Oliver, 2026-12-11).** Taken head to head, seed 43's `best_sync` (epoch 15) beats every other checkpoint. Its mouth follows the driver more and leaks less, but its colour and teeth are worse. The rule weights the four families equally, so it ranks 13th. Oliver viewed it against the pick and the other weightings' choices, and kept the equal weights ([DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md)).

## What was done

- **The setting** (`scripts/models/editor_mask.py`): `EditorMask`, the editor's input mask, of kind `landmarks` (each frame's own mask; the default) or `fixed` (one region). `VisualEditor.editor_mask` carries it; `save_checkpoint` records the kind in `model_config` and the region beside it; `load_checkpoint` and `read_editor_mask` read it back. A checkpoint without the record is a landmark-mask editor, so every existing checkpoint loads as before.
- **The region** (`mask_generator.fixed_region`): the union of the given frames' landmark masks and of their mirror images.
- **The latents** (`precompute_latents --editor-mask fixed`, `scripts/data/editor_mask_files.py`): beside the landmark set, which is left as it is, `editor_mask_fixed.npy` (the region), `latents_masked_fixed.npy` and `latents_masked_fixed_flipped.npy`, and last a record (`editor_mask_fixed.json`) with the region's and the training split's SHA-256. The region is made from the training split only.
- **The dataset** (`VisualEditorDataset(editor_mask=...)`) returns `editor_mask` and `reference_editor_mask` beside the landmark `mouth_mask` and `reference_mask`, zeroes the editor mask in `target_masked`, and reads the masked latents of its mask. It refuses, with the command to run: a missing region or record (`FileNotFoundError`); a record of another mask, a region that is not the recorded one, or a training split changed since the region was made (`ValueError`); an incomplete set of latents.
- **Training** (`training_strategy.py`, `stage1_trainer.py`, `train_stage1.py`, `base.yaml`): every strategy takes `gt_editor_mask` and `ref_editor_mask` (required). The masked losses of self-reconstruction cover the editor mask, the region the editor generates; cross-reconstruction zeroes the reference's editor mask and judges the mouth inside it. The lips encoder's crop and the reference-mouth blur stay on the landmark masks. `training.editor_mask` (default `landmarks`) picks the datasets' mask; a fresh editor takes it, and resuming an editor trained with another mask is an error. The EMA editor keeps the mask.
- **Every user of a trained editor reads its mask from it** (`editor_mask_of`, which raises `TypeError` for a module without one): the harness's `run_editor` and `measure_speed`, its seam bands (`metrics.masks_of`, `score.clip_reference`, both CLI commands), `audio_to_video`, the manual Stage 1 runner, and LipsChange, whose frozen R_φ synthesises S̃ with its own mask and whose L_θ records it.
- **Periodic EMA checkpoints** (`training.keep_ema_every_n_epochs`, default 0 = off): `lips_encoder_ema_epochNNN.pt` and `visual_editor_ema_epochNNN.pt` every Nth epoch, about 0.7 GB each pair. `ec2 fetch --checkpoints ema-epochs` brings them back with the EMA bests; the other selections, the resume glob and the character loader do not match them.
- **Tests:** `scripts/tests/test_editor_mask.py` (42): the region is the symmetric union over the training split only; the fixed latents are those of the frames masked with it and leave the landmark set unchanged; every fixed-mask sample, flipped or not, has the region as its editor mask and the fixed latents; the landmark default is unchanged; each refusal above; the checkpoint record and its loaders; the strategies' masks; LipsChange's R_φ mask; `run_editor` and `masks_of` with the editor's mask; the EMA epochs and their fetch selection; the base config's defaults. The existing strategy tests pass the editor masks.
- **Checked on the real data:** the region of `obama_bench_train` (numbers above); a CPU smoke run of `train_stage1` with `training.editor_mask=fixed` on six of its training frames (two epochs, `keep_ema_every_n_epochs=1`), whose every checkpoint records the region, whose resume with the landmark mask is refused, and whose `visual_editor_ema_epoch001.pt` the harness scores with its fixed mask (`python -m scripts.evaluation stage1`, 40 frames).
