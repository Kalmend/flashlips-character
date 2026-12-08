# EX-21: Do the metrics measure what they claim? Known changes to real footage

| | |
|---|---|
| **Type** | Experiment (measurement: perturbations of the held-out clip, scored by the harness; no model) |
| **Category** | Measurement and baselines |
| **Source** | Oliver's decision (2026-12-08): validate the metrics before trusting any baseline numbers |
| **Depends on** | [EX-01](../EX-01-an-evaluation-harness/README.md) (the harness and its metrics) |
| **Related** | [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) (its numbers are read against this ticket's noise floors and biases), [DA-02](../../../data/tickets/DA-02-each-videos-audio-video-offset/README.md) (the clip's recorded audio-video offset) |
| **Estimate** | 1 day, and a few hours of scoring on the laptop |
| **Status** | Done (2026-12-08): the opening ratio and the spread ratio fail as the criteria were written; Sync-C, Sync-D, the opening correlation, LMD and the inside seam ΔE pass with stated biases; the offset, the outside seam ΔE and the image metrics pass. Oliver accepted the proposed corrections on 2026-12-08: the harness adds a blur-matched opening and MediaPipe's opening beside FAN's (EX-01), and the spread ratio's criterion is amended, under which it passes with a stated bias |

## Motivation

The project's two symptoms are a muted mouth and a colour mismatch at the generated region. The metrics aimed at them, the mouth-opening ratio and the seam ΔE, are this project's own definitions, and EX-01 tested them only on synthetic landmarks and images. On real footage a metric can move for a reason other than the one it names, and every experiment after EX-02 would inherit the error.

**Example.** FAN may read a blurred mouth as a closed one. If it does, an output that opens the mouth as wide as the truth but is slightly soft reads as muted, say an opening ratio of 0.90, and the project chases expressiveness when the defect is sharpness. SyncNet is also known to be sensitive to blur and framing. And EX-02's Stage 1 runs move the opening ratio between 0.81 and 0.96 from one epoch to the next: without the metric's own noise floor, nobody can say whether a change of 0.05 is the model or the measurement.

**Decided (Oliver, 2026-12-08):** validate the metrics before trusting any baseline numbers. Where a metric fails, its definition is not changed here: the failure and its size are recorded, with a proposed correction or reading rule. Changing a metric is Oliver's decision.

## What to do

Apply known changes to the real held-out clip, `obama_bench_test` (the last 728 frames of the AD-NeRF Obama clip, 706 kept by preprocessing, 698 with audio after DA-02's offset of −6 frames), at five levels each. Score every version with the harness's own `score_output`, every metric each time, in one process with the models loaded once. Ask of each metric:

1. **Calibration.** Does it move steadily with the property it measures, and by the right amount where the amount is known?
2. **Isolation.** Does it stay flat when other properties change? The main suspected confound: FAN reads a blurry mouth as closed. SyncNet's sensitivity to blur and framing is the second.
3. **Noise floor.** How much does it move with no change at all: between frame subsets, and between two scorings of the same input?

### The matrix

| Change | Levels | Should move | Should stay flat |
|---|---|---|---|
| Lip-opening warp: landmark-guided, the lips' vertical extent scaled about the mouth centre, confined to the mouth mask with a smooth falloff | factor 0.5, 0.7, 0.85, 1.0, 1.15 | opening ratio ≈ the factor (as MediaPipe measures it), spread ratio, LMD; image metrics | seam ΔE (both bands), offset |
| Colour shift inside the mouth mask, of a known ΔE76 in L\*a\*b\*, hard-edged at the mask | ΔE 0, 1, 2, 4, 8 | seam ΔE inside ≈ the shift; image metrics | opening ratio, spread ratio, opening r, LMD, Sync-C, Sync-D, offset, seam ΔE outside |
| Audio delayed by k frames | 0, 1, 2, 4, 8, and 20 (beyond ±15) | offset = −k (DA-02's sign: −k means the audio is k frames late); Sync-C and Sync-D change only beyond ±15 | every image metric; Sync-C and Sync-D within ±15 |
| Audio replaced by other speech of the same speaker, random 1-s blocks covering fraction p of the frames | p 0, 0.25, 0.5, 0.75, 1 | Sync-C falls, Sync-D rises, steadily | every image metric |
| Gaussian blur inside the mouth mask (feathered) | σ 0, 0.5, 1, 2, 4 px | PSNR, SSIM, LPIPS (whole crop and mouth box) | opening ratio, spread ratio, opening r, LMD, Sync-C, Sync-D, offset, seam ΔE. The drift measured here is the blur bias. |
| JPEG of the whole crop | quality 95, 75, 50, 30, 15 | PSNR, SSIM, LPIPS | opening ratio, spread ratio, opening r, LMD, Sync-C, Sync-D, offset |
| Mouth frozen: the mouth region of every n-th frame held for n frames | n 1, 2, 3, 5, 10 | opening r, spread ratio, Sync-C | seam ΔE (both bands) |
| No change: block bootstrap over frames (2-s blocks), the same input scored twice, and a second capture of it (below) | — | gives each metric's 95% interval, on the full clip and on the first 250 frames that the trainer's sync validation scores | — |

Any other (change, metric) pair has no expectation: it is reported, not judged. JPEG is allowed to move the seam ΔE (it changes colours everywhere), the warp to move Sync-C and the opening correlation, the freeze to move the opening ratio, LMD and the image metrics.

### How each change is made

The code is `scripts/evaluation/perturbations.py`; the constants are `VALIDITY_CONFIG` in `scripts/evaluation/config.py`.

- **The region.** The editor's mouth mask (`MaskGenerator`, the region the editor generates): the warp, the colour shift, the blur and the freeze change nothing outside it. Blur and freeze blend in over 8 px inside the mask's edge (smoothstep of the distance to the edge); the colour shift is hard-edged.
- **The warp.** The mouth centre is the midpoint of InsightFace's upper and lower inner-lip centres. An ellipse through the lips' extremes as they will be after scaling (plus 3 px) is scaled exactly: output row y shows source row c + (y − c)/factor. Outside it each pixel takes the displacement of the nearest pixel of the ellipse, falling smoothly to nothing at the mask's edge; the code refuses a warp that would fold the image. Bicubic resampling. **A warp moves pixels and nothing else: it cannot create the teeth or tongue a wider mouth shows, nor hide them in a narrower one. It tests geometry, not appearance.** Because the warp is this ticket's own code, FAN is not its only judge: MediaPipe FaceLandmarker (the landmarker preprocessing runs for the blendshapes) reads the realised opening of every version with the same measure (inner-lip gap of three point pairs, 82-87, 13-14, 312-317, over the outer eye corners, 33-263), and both readings are reported side by side. A third reading, added once the first runs showed that both landmarkers read more than the factor: the clean frames' own FAN and MediaPipe points moved with the pixels (`warp_points`), the opening a landmarker that followed the pixels exactly would read. It is reported, not judged; criterion 2 stays as written.
- **The colour shift.** Each pixel inside the mask is moved by ΔE along the unit L\*a\*b\* direction (−2/3, 1/3, 2/3) (darker, redder, yellower: the direction of the generated skin's error in EX-01's smoke run), back to sRGB, clipped to the gamut and rounded to 8 bits. The realised shift on the pixels is recorded.
- **The audio.** A delay of k frames moves every sample by k × 640, with silence in front. The replacement takes whole 1-s blocks (25 frames) in one random order (seed 0), so a larger fraction replaces the blocks of every smaller one. The other speech is the same speaker in the same recording: the middle of the AD-NeRF clip's training part, `Obama_train.mp4`, which shares no frames with the test part.
- **JPEG.** OpenCV's encoder, 4:2:0 chroma.
- **The freeze.** Frame t shows, inside its own mask, frame n × ⌊t/n⌋, moved by whole pixels (no resampling) so that the two mouth centres coincide.
- **The second capture.** Every channel of every pixel moved by −1, 0 or +1 grey level at random: the same frames as a second recording would give them, at the smallest change 8-bit video admits. Every metric that compares an output with the clip reads exactly its identity value on the clip itself (ratio 1, ΔE 0, PSNR infinite) and the harness scores the same input the same way within a process, so without a second capture those metrics would have no floor at all.

Each change has unit tests (`scripts/tests/test_validity.py`): the colour shift gives the intended ΔE on the pixels, the delay moves samples by k × 640, the warp leaves every pixel outside its region unchanged and scales rows inside it by the factor, and the others keep their own invariants.

### Per-frame values and the bootstrap

`score_output` reports means. For the intervals the runner also keeps the values behind each report, from the same harness functions: SyncNet's per-window distances (`SyncNetScorer.window_distances`, the values `score_crops` summarises), FAN's landmarks, and `seam_colour` and `image_quality` of each frame. It checks that they reproduce the report exactly and stops if they do not. A moving-block bootstrap (2-s blocks of 50 frames, 1000 resamples, seed 0; SyncNet windows resampled with the same blocks) recomputes every metric with the harness's own summaries (`confidence_from_distances`, `opening_summary`, the means). The same resamples serve every version, so the difference between two versions has a paired interval.

## Pass criteria

Written on 2026-12-08, before the matrix ran. A tolerance is changed only with a stated reason, and the original stays next to it.

**The noise floor of a metric** is the half-width of its paired no-change interval on the full clip: the largest of (a) the difference between two scorings of the unchanged clip, (b) the difference between the second capture and the unchanged clip, and (c) the 2.5th and 97.5th percentiles of the second capture's paired bootstrap differences. The offset is an integer, so its floor is at least one frame. Separately, every reading's own 95% bootstrap interval is reported on the full clip and on the first 250 frames: those are the intervals for comparing numbers measured on different frames (the trainer's validation against the full clip, or a model against a published table).

1. **Monotone.** Each metric moves monotonically with its own change: over the levels in order, every step goes the expected way or back by no more than the metric's noise floor, and the whole movement exceeds the floor. The expected ways: the opening ratio and the spread ratio rise with the warp factor; LMD and the image metrics move away from the unwarped value on both sides of 1.0; the inside seam ΔE and the image metrics move away with the colour shift; the offset falls with the delay over 0-8 frames, and at 20 frames Sync-C falls and Sync-D rises by more than their floors; Sync-C falls and Sync-D rises with the replaced fraction; the image metrics worsen with blur and with lower JPEG quality; the opening correlation, the spread ratio and Sync-C fall with the freeze period.
2. **Calibrated.** At every level:
   - the opening ratio within ±0.05 of the realised factor, MediaPipe's opening ratio of the same version;
   - the inside seam ΔE within ±15% of the injected shift, or ±0.3 where that is larger (shifts of 2 and below);
   - the offset within ±1 frame of −k, for k within the ±15-frame search.

   **Amended on 2026-12-08, after the run (Oliver's decision):** the freeze is no longer among the spread ratio's expectations in criterion 1; the opening correlation's and Sync-C's stay. Holding every n-th mouth for n frames shows the clip's own openings again, so their spread does not change, only their timing; the spread ratio's own change is the warp. The criterion above is left as it was written, and the verdicts give both readings. A criterion changed after its result was seen is weaker evidence than one written right beforehand: this one rests on the argument, not on the result.
3. **Isolated.** A metric's largest movement from the unchanged clip, over the levels of a change it should ignore, stays within its noise floor.

**Verdicts.** A metric that fails criterion 1 or 2 **fails**. One that passes them but moves beyond its noise floor under a change it should ignore **passes with a stated bias**: the bias's size at each level is stated, with a reading rule. Otherwise it **passes**. A metric no change in the matrix calibrates (the outside seam ΔE) is judged on criterion 3 alone, and says so.

## Out of scope

- Changing a metric's definition: Oliver's decision. This ticket records failures and proposes corrections or reading rules.
- Model outputs: nothing here is generated. The warp and the freeze imitate geometry and timing; a real output's texture (teeth, VAE softness) is not imitated except by the blur.
- The trainer's validation path, which fits SyncNet and FAN to the ground truth's face boxes instead of detecting faces in the output: the matrix scores through `score_output` as the command line does. On the unchanged clip the detected boxes are the ground truth's, so the two agree there; on a changed clip they need not.
- FID and LipScore (not in the harness).

## Done when

- [x] Every perturbation has unit tests, and they pass.
- [x] The matrix and the noise floor ran on the full clip in one process; the noise floor also on the first 250 frames.
- [x] Each metric has a verdict (passes, passes with a stated bias, fails) with its key numbers, and every bias or failure a proposed reading rule.
- [x] The figures: calibration curves, the cross-sensitivity heatmap, contact sheets and the noise floors.
- [x] EX-02 reads its numbers against these floors and biases.

## What was done

### The run

```
python -m flash_lips.scripts.evaluation validity --clip output/evaluation/characters/obama_bench_test \
    --other-speech <AD-NeRF>/Obama_train.mp4 --out-dir output/evaluation/ex21
python -m flash_lips.scripts.evaluation validity-figures --out-dir output/evaluation/ex21 \
    --figures-dir docs/tickets/experiments/tickets/EX-21-do-the-metrics-measure-what-they-claim
```

On this laptop's RTX 1000 Ada, 2026-12-08, from commit `fc86d3b` with this ticket's code uncommitted: `matrix.json` holds the SHA-256 of every file in `scripts/evaluation/`, which the commit adding the code must match. 698 frames; the reference, the 6 no-change readings and the 30 changed versions in one process with the models loaded once: 81 min, about 137 s per full-clip reading (52 s for the first 250 frames). The other speech is `Obama_train.mp4` from 131.5 s to 159.4 s, the middle of the training part. Outputs (gitignored) in `output/evaluation/ex21/`: `matrix.json` (every reading with its interval, every check, the verdicts), `summary.md` (the same as tables), `arrays.npz` (the bootstrap values and the contact-sheet crops) and `readings/` (the per-frame values; a rerun without `--fresh` reuses them).

Two earlier runs are not used. The first stopped at its first changed version on the runner's own check: it computed LPIPS one frame at a time, and on this GPU a frame's LPIPS depends on its batch (below). The second scored everything, but the geometric opening was added afterwards, and rebuilding its report in a new process stopped on the cache check: FAN's landmarks of the same frames differ between processes (below). This run scored everything again with the final code. Between the second run and this one every reading agrees within 0.015 (Sync-C), 0.002 (the opening metrics) and 0.012 px (LMD), and every verdict is the same; the floors of the FAN metrics moved by up to a third (opening ratio 0.0049 there, 0.0034 here; spread ratio 0.0076 and 0.0094).

### Verdicts

| Metric | Verdict | Calibration: its own change | Bias beyond its floor (largest) | Reading rule |
|---|---|---|---|---|
| Sync-C | passes with a stated bias | other speech in 25/50/75/100% of the frames: 8.38 → 6.30 → 4.36 → 1.99 → 0.69, about the clean value times the fraction still in sync; mouth held for 2/3/5/10 frames: 7.44, 6.14, 3.92, 3.26; audio 20 frames late (beyond the search): 1.54 | colour ΔE 8: −0.43 (4.1 × floor); audio 8 frames late: +0.32 (3.1 ×); blur σ 4 px: −0.31 (σ 2: +0.16); JPEG 15: −0.23 | below |
| Sync-D | passes with a stated bias | other speech: 6.60 → 8.99 → 11.15 → 13.58 → 15.05; 14.16 at 20 frames late | colour ΔE 8: +0.36 (5.2 ×); blur σ 2: −0.25 (3.6 ×); JPEG 15: +0.25 (3.6 ×) | as Sync-C |
| offset | passes | −1, −2, −4, −8 at 1, 2, 4, 8 frames late, exactly | none | trust it only where Sync-C is above about 2: at 20 frames late it reads −11 (Sync-C 1.54), with all the audio replaced −15 (0.69) |
| opening ratio | **fails** (criterion 2) | the warp, against MediaPipe: 0.154 for 0.250, 0.395 for 0.520, 0.699 for 0.757 at factors 0.5, 0.7, 0.85 (tolerance ±0.05); 1.267 for 1.267 at 1.15 | blur σ 4 px: 0.809 (56 ×), σ 2: 0.961, σ 1: 0.987; JPEG 30: 0.981 (5.6 ×); colour ΔE 8: 1.014 (4.2 ×) | below |
| spread ratio | **fails** (criterion 1, under the freeze), as the criteria were written; **passes with a stated bias** under the amended criterion 1 | the warp: 0.273, 0.605, 0.829, 1.089 (MediaPipe 0.341, 0.648, 0.850, 1.109); the freeze: 0.987, 0.997, 0.982, 0.971: back up by 0.0099 against a floor of 0.0094, and 0.029 in all | JPEG 15: +0.051 (5.5 ×); blur σ 4: +0.029 (3.1 ×) | below |
| opening r | passes with a stated bias | the freeze: 0.900, 0.809, 0.618, 0.432 (MediaPipe 0.893, 0.796, 0.601, 0.398) | blur σ 4: −0.168 (16 ×), σ 2: −0.035; JPEG 15: −0.105 (10 ×), JPEG 30: −0.042; colour ΔE 8: −0.022 (2.1 ×) | a difference under about 0.04 between outputs of different sharpness is not a difference of timing |
| LMD | passes with a stated bias | the warp: 6.14, 3.89, 2.24 px at 0.5, 0.7, 0.85, and 2.08 at 1.15 | blur σ 4: 3.25 px (4.4 ×), σ 2: 1.62; JPEG 15: 2.35 (3.2 ×), JPEG 75: 1.40; colour ΔE 8: 1.77 (2.4 ×) | under 0.75 px is no difference at all; 1.4-1.8 px can be compression, colour or softness alone, about as much as a mouth 15% less open (2.24) |
| seam ΔE inside | passes with a stated bias | 1.16, 2.03, 4.00, 7.97 for shifts of 1, 2, 4, 8 (the pixels' own shift: 1.11, 2.05, 3.92, 7.81) | mouth held 10 frames: 0.58 (29 ×); blur σ 4: 0.29 (15 ×); warp 0.5: 0.12 (6.3 ×) | under about 0.6 it can be mouth motion or softness, not colour; read a colour mismatch from values above 1 with a consistent signed L\*a\*b\* shift |
| seam ΔE outside | passes (criterion 3 only: no change calibrates it) | — | none: exactly 0 under every change inside the mask | JPEG moves it (1.31 at quality 15), as it moves every colour |
| PSNR, SSIM, LPIPS (whole crop and mouth box) | pass | monotone under the warp, the colour shift, blur and JPEG | none | PSNR is infinite whenever one frame equals its target (the freeze, every audio change), so it compares only versions that change every frame |

Floors are the full clip's (below). A bias is the largest movement over the levels of a change the metric should ignore; every bias in this table is beyond the floor, which is what criterion 3 asks.

### Noise floors

| Metric | Full clip (698): reading [95% over frames] | Floor | First 250: reading [95%] | Floor |
|---|---|---|---|---|
| Sync-C | 8.38 [7.17, 9.22] | 0.10 | 8.43 [6.67, 9.39] | 0.18 |
| Sync-D | 6.60 [6.23, 7.03] | 0.07 | 6.63 [6.23, 7.37] | 0.12 |
| offset | 0 [0, 0] | 1 | 0 [0, 0] | 1 |
| opening ratio | 1.000 [1.000, 1.000] | 0.0034 | 1.000 [1.000, 1.000] | 0.0064 |
| spread ratio | 1.000 [1.000, 1.000] | 0.0094 | 1.000 [1.000, 1.000] | 0.0113 |
| opening r | 1.000 [1.000, 1.000] | 0.0104 | 1.000 [1.000, 1.000] | 0.0127 |
| LMD | 0.00 [0.00, 0.00] | 0.74 | 0.00 [0.00, 0.00] | 0.70 |
| seam dE in | 0.000 [0.000, 0.000] | 0.0199 | 0.000 [0.000, 0.000] | 0.0204 |
| seam dE out | 0.000 [0.000, 0.000] | 0.0190 | 0.000 [0.000, 0.000] | 0.0195 |
| PSNR | inf [inf, inf] | inf | inf [inf, inf] | inf |
| SSIM | 1.000 [1.000, 1.000] | 0.0072 | 1.000 [1.000, 1.000] | 0.0072 |
| LPIPS | 0.000 [0.000, 0.000] | 0.0016 | 0.000 [0.000, 0.000] | 0.0017 |
| PSNR mouth | inf [inf, inf] | inf | inf [inf, inf] | inf |
| SSIM mouth | 1.000 [1.000, 1.000] | 0.0059 | 1.000 [1.000, 1.000] | 0.0059 |
| LPIPS mouth | 0.000 [0.000, 0.000] | 0.0002 | 0.000 [0.000, 0.000] | 0.0002 |
| mean opening, FAN (gap over eye distance) | 0.103 [0.094, 0.111] | 0.0003 | 0.103 [0.087, 0.114] | 0.0006 |
| MediaPipe opening ratio | 1.000 [1.000, 1.000] | 0.0040 | 1.000 [1.000, 1.000] | 0.0020 |
| mean opening, MediaPipe | 0.097 [0.087, 0.106] | 0.0004 | 0.095 [0.078, 0.105] | 0.0002 |

The intervals in brackets are for comparing numbers measured on **different frames**: the clean clip's own Sync-C ranges from 7.17 to 9.22 over frame resamples of the full clip, and from 6.67 to 9.39 over those of the first 250. A model's 250-frame validation Sync-C, the full clip's and a published table's can differ by a whole point with no difference in lip sync: compare a model only with the ground truth on the same frames. The floors are for comparing two versions of the **same frames**; on the first 250 they are 1.2 to 1.9 times the full clip's for Sync-C, Sync-D and the three opening metrics, and about the same for LMD, the seam and the image metrics.

### The opening ratio fails: it doubles a geometric change

The warp moves the clean frames' own landmarks by exactly its factor: their opening ratio is 0.508, 0.704, 0.852 and 1.148 at factors 0.5, 0.7, 0.85 and 1.15 (MediaPipe's points: 0.501, 0.701, 0.850, 1.150). Both landmarkers read the warped frames as more changed than that:

| Factor | Geometric (clean FAN points moved with the pixels) | FAN reads | MediaPipe reads | FAN − MediaPipe (criterion 2: ±0.05) |
|---|---|---|---|---|
| 0.5 | 0.508 | 0.154 | 0.250 | −0.096 |
| 0.7 | 0.704 | 0.395 | 0.520 | −0.125 |
| 0.85 | 0.852 | 0.699 | 0.757 | −0.057 |
| 1.15 | 1.148 | 1.267 | 1.267 | −0.000 |

From 0.7 to 1.15 FAN reads about **2f − 1** and MediaPipe about 1 + 1.65 (f − 1). A look at the per-frame readings (`readings/`, not part of the runner's report): they follow the geometry with a slope near 1 (0.93 for FAN at 0.85) plus an offset in the direction of the change: the gap FAN reads is about 2 px (0.016) narrower than the moved points' at 0.85 and 1.5 px wider at 1.15, and at 0.5 it reads 27% of the frames fully closed (MediaPipe 1%). The contact sheet shows it: on the wide-open frame FAN's points close faster than the lips. Criterion 2 compares FAN with MediaPipe and fails by 0.10, 0.12 and 0.06 at 0.5, 0.7 and 0.85; against the geometry FAN is off by 0.35, 0.31, 0.15 and 0.12, MediaPipe by 0.25, 0.18, 0.09 and 0.12.

A caveat: the warp scales the lips' thickness with the gap, so a narrowed mouth has thin lips. A model's muted mouth keeps its lips and closes the jaw, and how far the landmarkers exaggerate that is not measured here.

Blur reads as a closing mouth: σ 1, 2 and 4 px give 0.987, 0.961 and 0.809. MediaPipe is flat to σ 2 (1.003, 1.017) and gives 0.820 at σ 4. Per frame, FAN at σ 4 reads the least open quarter of the frames at 0.52 of their opening and the most open at 0.85.

**Reading rule.** For an output as sharp as the truth, a FAN opening ratio r means a geometric opening of about (1 + r)/2: 0.90 is a mouth about 5% less open, not 10%. A softer output reads lower for softness alone, by up to 0.04 at σ 2 px and 0.19 at σ 4 px; read the ratio beside the mouth box's sharpness, and beside MediaPipe's ratio, which the matrix also records.

**Proposed corrections**: (a) score the opening against the ground truth blurred to the output's mouth sharpness, which takes out the blur part of a deficit; (b) report MediaPipe's opening ratio as well: sub-pixel points, flat under blur to σ 2 px, less exaggeration (1.65 × instead of 2 ×), a similar floor (0.004 against FAN's 0.003), and the same reading in every process. Its blendshapes drive the editor's expression branch, so a MediaPipe-judged opening is not independent of the model's own input in the same way FAN's is.

**Decided (Oliver, 2026-12-08): both, as second readings.** FAN's plain ratio stays the number decisions are made on, so that earlier results stay comparable. The blur-matched numbers and MediaPipe's are reported beside it, by the evaluation commands only; the trainer's validation is unchanged. Where FAN and MediaPipe disagree beyond their floors, the reading counts as uncertain: EX-02's cross-driven Stage 1 mouth is such a case (mean opening 0.90 by FAN, 1.02 by MediaPipe). MediaPipe has a second reason to be the secondary reading besides its input dependence: it fits a whole-face mesh, and on EX-02's cross-driven outputs its opening follows the edited frame more than FAN's does (correlation 0.56-0.60 against 0.28-0.35), so it may read the edited frame's jaw into the mouth. Both are in the harness: `mouth_blur_matched` and `mouth_mediapipe` in each report of `stage1`, `audio` and `video` ([EX-01](../EX-01-an-evaluation-harness/README.md), "Two more readings of the mouth"). On EX-02's Stage 1 outputs, blur matching raises FAN's opening and spread ratios by 0.005-0.007 at the outputs' equivalent blur of 0.66-0.77 px, so softness accounts for little of the cross-driven deficit.

### The spread ratio fails, under a test that was wrong

Criterion 1 expected the spread ratio to fall as the mouth is frozen for longer. It barely moves (0.987, 0.997, 0.982, 0.971; the reversal of 0.0099 fails the floor of 0.0094 by a hair, and run 2 failed it too), and it should not: holding every n-th mouth for n frames keeps the distribution of openings and changes only their timing, which the opening correlation and Sync-C measure, and both fall steadily. Under the warp, where the amplitude does change, the spread ratio is monotone and exaggerates like the opening ratio (0.829 at 0.85). Proposed: drop the freeze from the spread ratio's expectations and read it as the opening ratio's companion, by the same (1 + r)/2 rule.

**Decided (Oliver, 2026-12-08): amended as proposed** (Pass criteria, criterion 1). As the criteria were written the verdict stays "fails". Under the amended criterion the spread ratio passes criterion 1 (monotone under the warp, 0.273 to 1.089 over a floor of 0.0094) and moves beyond its floor under JPEG 15 (+0.051, 5.5 ×) and blur σ 4 px (+0.029, 3.1 ×): it **passes with a stated bias**. Reading rule: not the proposal's (1 + r)/2, because the spread ratio exaggerates much less than the mean opening (FAN reads 0.829 at 0.85, where (1 + r)/2 would give 0.915). Read it off the warp's curve: FAN reads 0.273, 0.605, 0.829 and 1.089, MediaPipe 0.341, 0.648, 0.850 and 1.109, for a mouth opened to 0.5, 0.7, 0.85 and 1.15 of itself; near 1 it reads about the true value, further below increasingly low. A softer or compressed output reads a little wider.

### Sync-C and Sync-D

Calibrated well: other speech in a fraction of the frames lowers Sync-C close to linearly (6.30 with 25% replaced, against 8.38 × 0.75 = 6.28; 4.36 against 4.19; 1.99 against 2.09), and a freeze lowers it steadily. Their biases are small but beyond the floor:

- colour inside the mouth mask lowers Sync-C by 0.08, 0.18, 0.22 and 0.43 at ΔE 1, 2, 4 and 8;
- blur raises it slightly up to σ 2 px (+0.16), then lowers it at σ 4 (−0.31); JPEG 15 lowers it by 0.23;
- the offset itself: audio 1-4 frames late leaves Sync-C within 0.01, 8 frames late raises it by 0.32. LSE-C is the median distance over the 31 offsets minus the minimum; the minimum barely moves (6.60 → 6.64), but with the trough 8 frames off centre the median over the window rises (14.98 → 15.34).

**Reading rule.** Two Sync-Cs of the same frames are equal within 0.10 (full clip) or 0.18 (first 250). Between outputs that differ in colour, sharpness or offset, a difference under about 0.45 is not evidence of better or worse lip sync. Compare runs at the same audio offset: EX-02's learning-rate table was scored with the audio 6 frames late, between the 4 frames that change nothing and the 8 that add 0.32; its rows share the offset, so the comparison of the rates stands, but its absolute Sync-C is not comparable with offset-corrected runs to better than about 0.3.

### Found in the harness (reported, not changed)

- **FAN's landmarks are whole pixels.** face_alignment 1.4.1 returns integer points, so one frame's opening moves in steps of 1/125 (the outer-eye distance is 116-140 crop pixels) and ±1 grey level of noise moves LMD by 0.70 px. That is LMD's floor (0.74): an LMD under 0.75 px says nothing.
- **FAN differs between processes.** The same 698 frames in two processes: 134 frames have some point moved (433 coordinates, up to 4 px), and the clip against itself reads opening ratio 1.0007 and correlation 0.9997. SyncNet's per-window distances differ by up to 1.7 in single windows, Sync-C by 0.003 (8.379 against 8.375). MediaPipe (CPU) is identical. All of it is inside the floors, which the second capture sets; within one process the same input always scores the same. But it moves the FAN metrics' floors themselves by up to a third between runs (above), so read a FAN floor as ±30%.
- **LPIPS depends on its batch.** cuDNN's TF32 convolutions (PyTorch's default on this GPU) make a frame's LPIPS differ by about 1e-4 relative between a batch of one and of 32, and by about 1e-7 between processes. Negligible against the floors; the runner takes its per-frame values from one batched call, `image_quality_per_frame`, of which `image_quality` is now the mean (bit for bit the same numbers as before).
- **PSNR is infinite** for any frame equal to its target, so the mean is infinite whenever one frame is unchanged: for the freeze and every audio change here, never for a model's output.
- **The trainer's validation and the command line measure differently** (Out of scope): the trainer fits SyncNet and FAN to the ground truth's boxes, `score_output` detects faces in the output.

### Figures

![Calibration curves](calibration.png)

Each metric against the level of its own change and of the main confounds; grey band: the noise floor around the unchanged clip; tinted band: criterion 2's tolerance. Look at the warp's first panel: FAN (blue) runs under MediaPipe (orange) and both under the dashed geometric line below factor 1; and the blur row: the opening ratio falls to 0.81 at σ 4 px.

![Cross-sensitivity](cross_sensitivity.png)

The largest movement of each metric under each change, over the metric's noise floor. Look at the blue cells: a metric moving beyond its floor under a change it should ignore. The blur row is the worst (opening ratio 56 ×, opening r 16 ×, seam ΔE inside 15 ×).

![Noise floor](noise_floor.png)

Top: the unchanged clip's own Sync-C, Sync-D and opening over frame resamples. Below: the paired interval of the second capture against the clip, the floor. Look at orange (first 250 frames) against blue (full clip): the trainer's validation numbers carry up to twice the full clip's noise, and their Sync-C spans 6.7 to 9.4 on the same unchanged footage.

![Contact sheet: warp](contact_warp.png)

The warp on a closed, a half-open and a wide-open frame. Look at the wide-open column: at 0.5 and 0.7 FAN's inner-lip points (blue) meet before the lips do; MediaPipe's (orange) stay apart.

![Contact sheet: colour](contact_colour.png)

The colour shift: ΔE 1-2 is hard to see, from ΔE 4 the mask's hard edge shows across the cheeks; this is the seam the seam ΔE measures.

![Contact sheet: blur](contact_blur.png)

The blur: at σ 2 px the inner edge of the lips softens, at 4 px it is gone, which FAN reads as a mouth about 20% less open.

![Contact sheet: JPEG](contact_jpeg.png)

JPEG of the whole crop: blocks at quality 30 and 15, and the opening unchanged, as the opening ratio (0.98-1.00) says.

![Contact sheet: freeze](contact_freeze.png)

The mouth held for n frames: each still looks natural, because the freeze changes timing, not appearance; only Sync-C and the opening correlation see it.

### Seeing the changes

The figures show three frames per change. To watch and hear every version against the clip:

```
python -m flash_lips.scripts.evaluation validity-preview --out-dir output/evaluation/ex21
```

It writes `output/evaluation/ex21/preview/index.html` (gitignored), a page a browser opens from the disk; [docs/dev/tools/validity-preview.md](../../../../dev/tools/validity-preview.md) explains it. The versions are made again with the run's own `apply_change`, and the page is written only if they are the versions the run scored: the contact frames of every change to the frames must equal the crops in `arrays.npz` bit for bit, and the realised amounts (the colour shift on the pixels, the delay in samples, the replaced fraction) must equal `matrix.json`'s. The page also lists whether each source the versions are made with still hashes as the run recorded it. The audio changes have no stored copy, so for them the page rests on the realised amounts and the unchanged sources.

For each version the page has:

- a video of the clip, the version and their difference (×4, with the edge of the mouth mask, outside which only JPEG may change anything), the whole crop above and the lower face enlarged below, with the version's audio. Switching level keeps the time, so a delay or a replacement can be heard against the clip at the same moment;
- a strip that scrolls with the video: the clip's and the version's spectrograms, the audio level per frame and the lip gap per frame (for the warp, moved as the warp moves the pixels; for the freeze, held), with a tick per frame;
- the run's numbers for the version beside the clip's, the change, the noise floor and what the ticket expects of that metric under that change;
- the three contact frames as lossless PNG, with wipe and flicker against the clip, and FAN's and MediaPipe's landmarks as the run read them; for the warp, also the clean frame's landmarks moved with the pixels, where a landmarker that followed the pixels exactly would put them.

Against the run above (2026-12-08): all 36 versions passed. The 25 changes to the frames have contact frames identical to the scored ones, the 16 recorded realised amounts came out equal, and every source hashed as the run recorded it. 31 videos (the clip and the 30 changed versions), 250 MB in all, took 13 minutes on this laptop's CPU (no model is loaded). A version can be opened directly as `index.html#<name>`, e.g. `#delay_8`.

### Tests

`scripts/tests/test_validity.py`: 36 tests, synthetic inputs, no download. Each change: the colour shift gives the intended ΔE on the pixels and nothing outside the mask (and the seam metric reads it inside only); the delay moves samples by k × 640; the replacement takes whole 1-s blocks, nested; the warp leaves every pixel outside its region unchanged at every factor, scales rows about the mouth centre, keeps their order and refuses a fold; `warp_points` moves points with the pixels and the geometric opening ratio of a warp is its factor; blur and freeze stay in the mask and feather in; JPEG loses more at lower quality; the dither moves each value by at most one level. The matrix logic: the bootstrap blocks, infinite values, the Reader's summaries reproduce the harness and its check catches a mismatch, the cache, the offset's floor of one frame, and the criteria and verdicts on ideal and on deliberately broken readings.

The whole suite: 640 passed, 28 skipped (2026-12-08, after the final run).

`scripts/tests/test_validity_preview.py`: 14 tests of the preview. A version made as the run made it passes the checks, and one pixel off in a contact frame, a realised amount unlike the run's, or an identity level that changes the clip each raise; a changed source is named; the warp scales the lip gap by its factor and the freeze holds it; the audio level and spectrogram of known signals; the difference panel, the layout, the MP4 (every frame and the audio) and the page's JSON (non-finite numbers as null).

### Files

- `scripts/evaluation/perturbations.py` (new): the changes, and `warp_points`.
- `scripts/evaluation/validity.py` (new): the runner, the bootstrap, the noise floor, the criteria, the verdicts and the summary.
- `scripts/evaluation/validity_figures.py` (new): the figures.
- `scripts/evaluation/tools/validity_preview/` (new): `build.py` and the template `page.html`, the page that shows every version, checked against the run ([docs/dev/tools/validity-preview.md](../../../../dev/tools/validity-preview.md)).
- `scripts/evaluation/cli.py`: the `validity`, `validity-figures` and `validity-preview` commands.
- `scripts/evaluation/config.py`: `VALIDITY_CONFIG` (levels, tolerances, bootstrap) and `MEDIAPIPE_MOUTH_CONFIG`.
- `scripts/evaluation/landmarks.py`: `MediaPipeLandmarks`, with preprocessing's options.
- `scripts/evaluation/metrics.py`: `mediapipe_mouth_opening`; `image_quality_per_frame` (`image_quality` is its mean).
- `scripts/evaluation/syncnet/scorer.py`: `window_distances`, the per-window values `score_crops` summarises (same numbers).
- `scripts/preprocessing/extract_blendshapes.py`: `face_landmarker_model_path` and `face_landmarker_options` taken out of the extraction so the harness uses the same model and options (same behaviour).
- `scripts/tests/test_validity.py` and `test_validity_preview.py` (new); `requirements.txt`: matplotlib, for the figures.
