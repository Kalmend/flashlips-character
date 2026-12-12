# EX-23: The mouth against the driver's, by more than its opening

| | |
|---|---|
| **Type** | Experiment (measurement: new harness metrics, validated on known changes; no model) |
| **Category** | Measurement and baselines |
| **Source** | Oliver (2026-12-09): the fixed-mask checkpoints cannot be ranked by eye, so the pick relies on metrics against the driver's mouth; "the more metrics the better" |
| **Depends on** | [EX-01](../EX-01-an-evaluation-harness/README.md) (the harness), [EX-21](../EX-21-do-the-metrics-measure-what-they-claim/README.md) (the validity runner, its changes and its criteria) |
| **Related** | [DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md) (the selection clip and the rule that picks on it), [EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md) and [EX-18](../EX-18-self-reconstruction-against-cross-reconstruction/README.md) (the checkpoints to pick among) |
| **Estimate** | 2 days, and a few hours of scoring |
| **Status** | In progress (2026-12-10): the first batch is validated on `obama_bench_test` and on the selection clip (Results); every Done-when item is met, and the proposed amendments wait for Oliver's decision |

## Motivation

The harness compares a cross-driven mouth with the driver's through its opening:
- the ratio, spread ratio and correlation, read by FAN and MediaPipe;
- LMD;
- Sync-C, against the driver's audio.

EX-22's fixed-mask checkpoints sit within seed noise of each other on most of these. By eye they look alike, and the mouth is still somewhat stiff (spread ratio 0.79). The opening's height misses most of what makes a mouth look right: rounding and stretching, how fast it moves, whether it reaches the driver's peaks and closures, whether the teeth show when the driver's do.

Cross-driven, the output has no exact target: the driver's mouth is wanted on another frame's face. A metric either compares shape and motion, which do not depend on head pose, or compares pixels after the driver's mouth is aligned onto the output's.

## What to add

Each metric is computed for the output against the driver, cross-driven. Where it makes sense, it is also computed against the ground truth, self-driven, and against the edited frame, as a leak reading like the opening's `r` with the edited frame. Per-frame values are kept for EX-21's bootstrap.

**First batch** (from what the harness already computes: MediaPipe's landmarker, FAN, SyncNet):

1. **Shape.**
   - MediaPipe's mouth blendshapes: `jawOpen`, `mouthClose`, `mouthFunnel`, `mouthPucker`, `mouthSmile*`, `mouthStretch*`, `mouthRoll*`, `mouthShrug*`, `mouthPress*`, `mouthLowerDown*`, `mouthUpperUp*`, `mouthLeft`/`Right`. For each: its correlation with the driver's, and its spread ratio. Reported as the mean over the set, with the per-coefficient values in the JSON.
   - Mouth width, and width over height: correlation and spread ratio.
   - The lip contour's distance from the driver's after Procrustes alignment on the face's stable points (eye corners, nose), so that head pose drops out. LMD mixes the two.
   - The area inside the inner lip: ratio, spread ratio, correlation.
2. **Motion.**
   - The opening's frame-to-frame velocity: spread ratio and correlation against the driver's. A stiff mouth damps its velocity.
   - Lag: the shift, in frames, at which the output's opening correlates best with the driver's.
   - Peaks: the output's 95th-percentile opening over the driver's.
   - Closures: of the driver's frames with the lips sealed (inner-lip gap under a threshold set on the clip), the share where the output's lips are sealed too.
   - Flicker in the mask: the mean frame-to-frame change inside it, against the driver's.
3. **Appearance inside the mouth.**
   - Teeth: the share of the inner-mouth area that is bright and unsaturated. Per-frame correlation with the driver's, and the ratio.
   - The cavity: the share of the inner-mouth area that is dark.
   - Lip colour: ΔE of the lips' mean colour against the edited frame's (cross-driven) and the ground truth's (self-driven). This also measures the colour-mismatch symptom.
   - Self-driven: SSIM and DISTS inside the mask, beside the existing `psnr_mouth` and `lpips_mouth`.
4. **SyncNet's visual distance.** The distance between the output's and the driver's mouth windows in SyncNet's visual embedding: what SyncNet sees, without the audio.

**Second batch** (if the first leaves the checkpoints tied; heavier):
- LPIPS and DISTS of the mouth box against the driver's, the driver aligned onto the output by a similarity transform on the stable points.
- Lip reading: the word error rate of a visual speech recognition model (for example Auto-AVSR, if its licence allows) on the output against its reading of the driver.
- KID of mouth crops against the clip's.

## How to validate

Through EX-21's runner (`evaluation validity`), on `obama_bench_test`, with EX-21's changes and criteria unchanged:
- each metric's noise floor;
- which changes it must follow, monotonically and beyond its floor;
- which it must ignore.

The expectations for the new metrics are written here before the matrix runs; for example, the warp moves the shape and the area, the blur and the freeze move the teeth and the flicker, the colour shift moves the lip ΔE. A metric that fails is reported but does not pick.

One change is added: **lag**, the mouth region taken from frame t − k (k = 1, 2, 4), which the lag metric must find and the correlations must follow.

## Definitions

Each metric compares an output with its target: the ground truth self-driven, the driver cross-driven. Keys without a prefix are FAN's reading; `mp_` keys are MediaPipe's reading of the same measure. The code is `scripts/evaluation/mouth_metrics.py`; the constants are `MOUTH_DETAIL_CONFIG` in `scripts/evaluation/config.py`.

Cross-driven, the readings that compare frame with frame are also given against the edited frame, with the suffix `_edited`. With driving frames, the driver's own reading against the edited frame has the suffix `_driver_edited`. These are the leak readings, like the opening's `opening_corr_edited`.

| Key | Where in the JSON | Definition |
|---|---|---|
| `width_corr`, `width_std_ratio` | `mouth_shape` (`mouth_shape_mediapipe` for `mp_`) | Width: the outer mouth corners' distance over the outer eye corners'. Correlation with the target's, and spread ratio (standard deviation over the target's). |
| `aspect_corr`, `aspect_std_ratio` | `mouth_shape` | Width over height: the corners' distance over the outer lip's height. Low for a round mouth, high for a stretched one. Correlation and spread ratio. |
| `area_ratio`, `area_std_ratio`, `area_corr` | `mouth_shape` | The area inside the inner-lip contour, over the eye distance squared. Ratio of the means, spread ratio, correlation. |
| `contour` | `mouth_shape` | The mean distance of the lip contour's points (outer and inner) from the target's, in the target's pixels. A similarity transform fitted on the eye corners and the nose bridge first carries the output's face onto the target's, so head pose drops out. |
| `bs_corr` | `mouth_blendshapes.corr_mean` | MediaPipe's 20 mouth blendshapes: each one's correlation with the target's, averaged over those the target moves (standard deviation at least 0.01 over its frames). Per coefficient in `coefficients`; the ones left out in `left_out`. |
| `bs_std_ratio` | `mouth_blendshapes.std_ratio_mean` | The same average of the spread ratios. |
| `velocity_std_ratio`, `velocity_corr` | `mouth_motion` (`mouth_motion_mediapipe` for `mp_`) | The opening's change from the frame before. Spread ratio and correlation. |
| `lag` | `mouth_motion` | The shift, in frames within ±10, at which the output's opening correlates best with the target's. Positive when the output is late. Of equal correlations the smaller shift wins. |
| `lag_corr` | `mouth_motion` | The correlation at that shift. Not judged: it qualifies the lag. |
| `peak_ratio` | `mouth_motion` | The output's 95th-percentile opening over the target's. |
| `closure_recall` | `mouth_motion` | Of the target's frames with the lips sealed, the share where the output's lips are sealed too. Sealed: the opening is under 0.1 × the clip's own 95th-percentile opening, by the same landmarker (`closure_threshold`). |
| `flicker_ratio` | `mouth_motion` | The mean absolute change from the frame before of the pixels inside each frame's mouth mask, output over target. |
| `teeth_corr`, `teeth_ratio` | `mouth_appearance` | Teeth: the share of the pixels inside MediaPipe's inner-lip contour that are bright and unsaturated (L* at least 50, chroma at most 20). Per-frame correlation, and ratio of the means. A frame with the lips sealed shows none: sealed is MediaPipe's opening under the clip's closure threshold, the rule `closure_recall` uses. The inner contour of a sealed mouth still encloses the lip seam, whose dark pixels would otherwise count as cavity. |
| `cavity_corr`, `cavity_ratio` | `mouth_appearance` | The cavity: the same share for dark pixels (L* at most 15). A frame with the lips sealed shows none. |
| `lip_de` | `mouth_appearance` | ΔE76 between the mean L*a*b* of the output's lips (between MediaPipe's outer and inner contours) and that of the clip frame it edits, per frame, averaged. Self-driven, that frame is the ground truth. `lip_shift_lab` is the mean signed shift. |
| `ssim_mask` | `mouth_appearance` | SSIM, with the harness's settings, averaged over the pixels inside the landmark mouth mask. Self-driven only. |
| `sync_visual` | `sync_visual.distance` | The mean Euclidean distance between the output's and the target's SyncNet visual embeddings of each 5-frame window. What SyncNet sees, without the audio. |

The `stage1` ground-truth entry adds `mouth_detail`: the clip's closure thresholds and sealed frames, the blendshapes it leaves out, and its mean teeth, cavity, lip colour and flicker.

DISTS inside the mask is not computed: no installed package provides it, and the requirements files are pinned for the hosts. SSIM inside the mask stands alone.

## Expectations (written before the matrix ran)

Written on 2026-12-09, before the matrix ran. The noise floor, the three criteria and the verdicts are EX-21's. Where FAN and MediaPipe both read a metric, each reading is judged on its own. The lag is an integer, so its floor is at least one frame. The second capture (one grey level of dither) is part of every floor, as in EX-21, and is not a change of its own.

**The lag change.** Levels k = 0, 1, 2, 4 frames. Frame t shows the mouth of frame t − k inside its own feathered mouth mask, moved by whole pixels so that the mouth centres coincide, as the freeze places its held mouth. The first k frames show frame 0's mouth.

1. **Monotone.** Each metric moves monotonically with these changes, beyond its floor:
   - **Warp**, factor 0.5 to 1.15:
     - the area ratio, the area spread, the velocity spread, the peak ratio and the blendshape spread rise;
     - the width-over-height spread falls: the height grows, the width stays;
     - the contour distance and SyncNet's visual distance are lowest at 1.0 and grow on both sides;
     - SSIM in the mask is highest at 1.0 and falls on both sides.
   - **Colour shift:** the lip ΔE rises; SSIM in the mask falls.
   - **Blur:** the flicker ratio, the teeth ratio and SSIM in the mask fall.
   - **JPEG**, quality falling: SSIM in the mask falls.
   - **Freeze**, period 1 to 10:
     - the width, width-over-height, area and velocity correlations, the closures, the blendshape correlation, the flicker ratio, and the teeth and cavity correlations fall;
     - the contour distance and SyncNet's visual distance rise.
   - **Lag**, 0 to 4 frames:
     - the width, width-over-height and area correlations, the closures, and the blendshape, teeth and cavity correlations fall;
     - the contour distance, the lag and SyncNet's visual distance rise.
2. **Calibrated.** At every level:
   - the lag within ±1 frame of k;
   - the lip ΔE within ±15% of the injected colour shift, or ±0.3 where that is larger, as the seam ΔE.
3. **Isolated.** These stay within their floor:
   - **Warp:** the width correlation and spread, and the lag; the teeth and cavity correlations and ratios; the lip ΔE. The warp moves rows only, so the width stays. It stretches the inside of the mouth with its content, so the shares stay.
   - **Colour shift:** every landmark and blendshape metric; the flicker ratio; SyncNet's visual distance.
   - **Audio delay and audio replacement:** every new metric. The frames are the clip's own.
   - **Blur:** every landmark and blendshape metric; the lip ΔE; SyncNet's visual distance.
   - **JPEG:** every landmark and blendshape metric; SyncNet's visual distance.
   - **Freeze:** the lip ΔE.
   - **Lag:** the width, width-over-height and area spreads, the area ratio, the velocity spread and the peak ratio; the blendshape spread; the teeth and cavity ratios; the lip ΔE. The lag shows the clip's own mouths, so their distribution stays and only their timing moves.

**No expectation.** A change and a metric not named above. Among them:
- The velocity correlation under the lag. The velocity's own correlation with itself changes sign within a syllable, so it need not fall steadily with k.
- The spreads, the peak ratio and the velocity spread under the freeze. The held mouths are the clip's own, as EX-21's amendment says of the spread ratio.
- The teeth and cavity shares under the colour shift and JPEG. A small shift can carry pixels across the thresholds.
- EX-21's own metrics under the lag.

**Judged on criterion 3 alone.** No change calibrates the width spread (none widens the mouth) or the cavity ratio (none darkens the inside alone).

**Not tested by the matrix.** The leak readings (`_edited`, `_driver_edited`). Self-driven, the edited frame is the ground truth, so a leak cannot be told from a match. They take the verdict of the metric they are made of.

## Results

Written on 2026-12-09, after the matrix ran. The expectations above stay as they were written. Where one turned out wrong, the section "Expectations that were wrong" below says so, with its reason.

### The run

```
python -m flash_lips.scripts.evaluation validity --clip output/evaluation/characters/obama_bench_test \
    --other-speech <AD-NeRF>/Obama_train.mp4 --out-dir output/evaluation/ex23
python -m flash_lips.scripts.evaluation validity-figures --out-dir output/evaluation/ex23 \
    --figures-dir output/evaluation/ex23/figures
```

**Revision and outputs.**
- The run used commit `74c3589`, from a separate `git worktree` of that commit. `matrix.json` records the commit, with `evaluation_code_changed: false`.
- 698 frames. The reference, the 6 no-change readings and 33 changed versions, including the lag, ran in one process: 297 min, from 12:43 to 17:41 UTC.
- The other speech is `Obama_train.mp4` from 131.5 s to 159.4 s, as in EX-21.
- Outputs (gitignored) in `output/evaluation/ex23/`:
  - `matrix.json`, `summary.md`, `arrays.npz` and `readings/`;
  - `figures/` (below);
  - `videos/` (the saved videos' scores, below).

**Timing is not a clean measure on this run.**
- The eight video scorings ran beside the matrix from 13:01 to 14:24 UTC.
- The laptop logged GPU (FECS) exceptions from 15:00 to 16:52 UTC, and hibernated twice from heat, at 16:47 and 16:52 UTC.
- Affected readings:
  - blur σ 0.5 and σ 1 took 2116 s and 2459 s;
  - the times of blur σ 2, blur σ 4 and JPEG 95, read between 16:28 and 17:00 UTC, are unreliable.
- On the otherwise idle machine afterwards, full-clip readings took 160-270 s: JPEG 75 to 15, the freeze and the lag. That is about 1.5 times EX-21's 137 s.
- blur σ 4, read again alone, took 253 s.

**The readings across those events are sound.**
- Every reading was compared with EX-21's reading of the same version. EX-21's ran in another process, with the same code for the values both keep. Readings inside the event window agree with EX-21's as closely as those outside it:
  - MediaPipe's points and the image metrics are identical, except LPIPS in the mouth box, which differs by about 5e-4 of its value in every changed reading;
  - FAN moved 310-460 points in both groups;
  - per-frame LMD differs by up to 2.4 px in the window and 1.4 px outside it;
  - SyncNet's per-window distances differ by up to 3.0 in the window and 4.9 outside it.
- blur σ 4, which ran across both hibernations, was read again in a new process. Each process scored it against its own reference. Every judged metric agrees within 0.25 × its floor (below).
- The matrix stands as run.

### Verdicts and floors of the new metrics

EX-21's criteria and verdicts, with the expectations above. A metric's floor is the half-width of its paired no-change interval: the larger of a repeat, the second capture, and the second capture's 95% paired bootstrap. Floors are given for the full clip and for the first 250 frames. "Its own changes" lists its values over the levels of each change it must follow (criterion 1). A bias is the largest movement under a change it should ignore, beyond its floor (criterion 3).

| Metric | Verdict | Floor: full / first 250 | Its own changes (values over the levels) | Biases beyond the floor (largest movement, × floor) |
|---|---|---|---|---|
| width r | passes with a stated bias | 0.042 / 0.078 | freeze 1 → 0.91 → 0.84 → 0.71 → 0.51; lag 1 → 0.85 → 0.70 → 0.43 | blur 0.136 at σ 4 (3.2 ×); JPEG 0.129 at 15 (3.1 ×); warp 0.127 at 0.5 (3.0 ×); colour 0.094 at 8 (2.2 ×) |
| width spread | passes with a stated bias (criterion 3 only) | 0.014 / 0.041 | - | JPEG 0.097 at 15 (6.8 ×); blur 0.072 at σ 4 (5.0 ×); lag 0.036 at 1 (2.5 ×); warp 0.027 at 1.15 (1.9 ×) |
| w/h r | passes with a stated bias | 0.024 / 0.033 | freeze 1 → 0.92 → 0.83 → 0.67 → 0.48; lag 1 → 0.83 → 0.64 → 0.45 | blur 0.268 at σ 4 (11 ×); JPEG 0.200 at 15 (8.2 ×); colour 0.053 at 8 (2.2 ×) |
| w/h spread | passes with a stated bias | 0.029 / 0.044 | warp 1.77 → 1.32 → 1.22 → 1 → 0.87 | blur 0.732 at σ 4 (25 ×); JPEG 0.243 at 15 (8.4 ×); lag 0.031 at 1 (1.1 ×) |
| area ratio | passes with a stated bias | 0.0036 / 0.0078 | warp 0.12 → 0.37 → 0.69 → 1 → 1.28 | blur 0.250 at σ 4 (69 ×); JPEG 0.027 at 15 (7.3 ×); colour 0.025 at 8 (7.0 ×); lag 0.010 at 4 (2.8 ×) |
| area spread | passes with a stated bias | 0.0096 / 0.022 | warp 0.25 → 0.59 → 0.82 → 1 → 1.10 | lag 0.083 at 4 (8.6 ×); blur 0.033 at σ 4 (3.4 ×); JPEG 0.032 at 15 (3.4 ×); colour 0.014 at 8 (1.5 ×) |
| area r | passes with a stated bias | 0.0097 / 0.011 | freeze 1 → 0.90 → 0.80 → 0.60 → 0.43; lag 1 → 0.81 → 0.53 → 0.27 | blur 0.138 at σ 4 (14 ×); JPEG 0.090 at 15 (9.3 ×); colour 0.025 at 8 (2.6 ×) |
| contour dist (px) | passes with a stated bias | 1.20 / 1.19 | warp 6.51 → 4.30 → 2.69 → 0 → 2.58; freeze 0 → 1.30 → 1.95 → 2.78 → 3.49; lag 0 → 2.52 → 3.31 → 4.05 | blur 4.60 at σ 4 (3.8 ×); JPEG 3.47 at 15 (2.9 ×); colour 2.61 at 8 (2.2 ×) |
| velocity spread | passes with a stated bias | 0.027 / 0.074 | warp 0.43 → 0.65 → 0.82 → 1 → 1.14 | blur 0.203 at σ 4 (7.5 ×); JPEG 0.143 at 15 (5.3 ×); lag 0.074 at 4 (2.7 ×) |
| velocity r | passes with a stated bias | 0.040 / 0.048 | freeze 1 → 0.59 → 0.41 → 0.21 → 0.19 | blur 0.307 at σ 4 (7.6 ×); JPEG 0.239 at 15 (5.9 ×); colour 0.088 at 8 (2.2 ×) |
| lag | **passes** | 1 / 1 | lag 0, 1, 2, 4 at 0, 1, 2, 4 frames, exactly | none |
| peak ratio | passes with a stated bias | 0.031 / 0.059 | warp 0.19 → 0.53 → 0.79 → 1 → 1.17 | blur 0.082 at σ 4 (2.7 ×); lag 0.043 at 4 (1.4 ×) |
| closures | **fails** (criterion 1, the freeze) | 0.50 / 0.67 | freeze 1 → 0.75 → 0.88 → 0.69 → 0.56: a total of 0.44 against a floor of 0.50; lag 1 → 0.63 → 0.56 → 0.31 | blur 0.56 at σ 4 (1.1 ×); JPEG 0.56 at 15 (1.1 ×) |
| MP width r | passes with a stated bias | 0.0012 / 0.0022 | freeze 1 → 0.93 → 0.87 → 0.71 → 0.49; lag 1 → 0.89 → 0.71 → 0.39 | blur 0.047 at σ 4 (39 ×); JPEG 0.043 at 15 (35 ×); warp 0.026 at 0.5 (21 ×); colour 0.007 at 8 (5.4 ×) |
| MP width spread | passes with a stated bias (criterion 3 only) | 0.0029 / 0.0077 | - | warp 0.115 at 0.5 (40 ×); JPEG 0.085 at 15 (30 ×); colour 0.039 at 8 (14 ×); blur 0.023 at σ 4 (8.2 ×); lag 0.011 at 4 (3.8 ×) |
| MP w/h r | passes with a stated bias | 0.0008 / 0.0008 | freeze 1 → 0.93 → 0.86 → 0.69 → 0.49; lag 1 → 0.86 → 0.67 → 0.45 | blur 0.093 at σ 4 (115 ×); JPEG 0.088 at 15 (108 ×); colour 0.004 at 8 (4.9 ×) |
| MP w/h spread | passes with a stated bias | 0.0056 / 0.0091 | warp 1.94 → 1.34 → 1.14 → 1 → 0.88 | blur 0.365 at σ 4 (66 ×); JPEG 0.047 at 50 (8.5 ×); lag 0.017 at 4 (3.1 ×); colour 0.009 at 8 (1.6 ×) |
| MP area ratio | passes with a stated bias | 0.0038 / 0.0029 | warp 0.27 → 0.53 → 0.76 → 1 → 1.26 | blur 0.220 at σ 4 (58 ×); JPEG 0.027 at 15 (7.2 ×); lag 0.021 at 4 (5.6 ×); colour 0.011 at 4 (2.8 ×) |
| MP area spread | passes with a stated bias | 0.0040 / 0.0077 | warp 0.32 → 0.63 → 0.84 → 1 → 1.12 | blur 0.077 at σ 4 (19 ×); lag 0.063 at 4 (16 ×); colour 0.013 at 8 (3.3 ×); JPEG 0.010 at 30 (2.4 ×) |
| MP area r | passes with a stated bias | 0.0010 / 0.0017 | freeze 1 → 0.91 → 0.81 → 0.62 → 0.41; lag 1 → 0.83 → 0.55 → 0.23 | blur 0.107 at σ 4 (104 ×); JPEG 0.082 at 15 (80 ×); colour 0.005 at 8 (4.4 ×) |
| MP contour dist (px) | passes with a stated bias | 0.35 / 0.36 | warp 5.27 → 3.23 → 1.67 → 0 → 1.65; freeze 0 → 0.80 → 1.31 → 2.06 → 2.84; lag 0 → 1.54 → 2.42 → 3.33 | blur 3.23 at σ 4 (9.3 ×); JPEG 2.31 at 15 (6.7 ×); colour 0.98 at 8 (2.8 ×) |
| MP velocity spread | passes with a stated bias | 0.011 / 0.010 | warp 0.37 → 0.64 → 0.84 → 1 → 1.08 | lag 0.066 at 2 (6.2 ×); blur 0.047 at σ 2 (4.4 ×); JPEG 0.027 at 15 (2.5 ×) |
| MP velocity r | passes with a stated bias | 0.0052 / 0.0071 | freeze 1 → 0.56 → 0.39 → 0.24 → 0.18 | JPEG 0.239 at 15 (46 ×); blur 0.210 at σ 4 (41 ×); colour 0.018 at 8 (3.5 ×) |
| MP lag | **passes** | 1 / 1 | lag 0, 1, 2, 4, exactly | none |
| MP peak ratio | passes with a stated bias | 0.021 / 0.013 | warp 0.34 → 0.60 → 0.81 → 1 → 1.18 | blur 0.078 at σ 2 (3.8 ×); lag 0.022 at 4 (1.05 ×) |
| MP closures | passes with a stated bias | 0.034 / 0.000 | freeze 1 → 0.85 → 0.71 → 0.66 → 0.43; lag 1 → 0.65 → 0.43 → 0.33 | JPEG 0.53 at 15 (16 ×); blur 0.12 at σ 2 (3.6 ×) |
| blendshape r | passes with a stated bias | 0.0047 / 0.0066 | freeze 1 → 0.88 → 0.77 → 0.58 → 0.36; lag 1 → 0.79 → 0.56 → 0.29 | blur 0.253 at σ 4 (54 ×); JPEG 0.186 at 15 (40 ×); colour 0.026 at 8 (5.6 ×) |
| blendshape spread | **fails** (criterion 1, the warp) | 0.0075 / 0.015 | warp 1.61 → 1.21 → 0.99 → 1 → 1.15 | blur 0.113 at σ 4 (15 ×); lag 0.109 at 4 (15 ×); JPEG 0.053 at 15 (7.1 ×); colour 0.014 at 8 (1.8 ×) |
| flicker ratio | **passes** | 0.057 / 0.074 | blur 1 → 0.97 → 0.89 → 0.76 → 0.61; freeze 1 → 1.02 → 0.96 → 0.87 → 0.81 | none |
| teeth r | passes with a stated bias | 0.0007 / 0.0008 | freeze 1 → 0.87 → 0.75 → 0.56 → 0.40; lag 1 → 0.77 → 0.47 → 0.22 | warp 0.221 at 0.5 (312 ×) |
| teeth ratio | passes with a stated bias | 0.0050 / 0.0062 | blur 1 → 0.97 → 0.87 → 0.65 → 0.36 | warp 0.221 at 0.5 (44 ×) |
| cavity r | passes with a stated bias | 0.034 / 0.111 | freeze 1 → 0.79 → 0.64 → 0.48 → 0.33; lag 1 → 0.62 → 0.40 → 0.16 | warp 0.656 at 0.5 (19 ×) |
| cavity ratio | passes with a stated bias (criterion 3 only) | 0.020 / 0.044 | - | warp 0.389 at 0.5 (20 ×); lag 0.027 at 2 (1.4 ×) |
| lip ΔE | passes with a stated bias | 0.117 / 0.119 | colour 0 → 1.06 → 2.10 → 3.94 → 7.85 (criterion 2: within ±15% at every shift) | blur 1.42 at σ 4 (12 ×); warp 1.38 at 0.5 (12 ×); lag 1.13 at 4 (9.6 ×); freeze 1.03 at 10 (8.8 ×) |
| SSIM in the mask | **passes** | 0.0072 / 0.0073 | warp 0.86 → 0.89 → 0.94 → 1 → 0.95; colour 1 → 0.999 → 0.995 → 0.979 → 0.927; blur 1 → 0.999 → 0.985 → 0.939 → 0.863; JPEG 95 → 15: 0.989 → 0.978 → 0.964 → 0.945 → 0.896 | none |
| SyncNet visual dist | passes with a stated bias | 1.12 / 1.32 | warp 6.13 → 3.42 → 2.04 → 0 → 1.70; freeze 0 → 3.84 → 6.34 → 8.65 → 9.53; lag 0 → 5.95 → 9.75 → 12.19 | blur 4.74 at σ 4 (4.3 ×); JPEG 1.88 at 15 (1.7 ×); colour 1.85 at 8 (1.7 ×) |

The levels:
- warp: factors 0.5, 0.7, 0.85, 1, 1.15;
- colour: ΔE 0, 1, 2, 4, 8;
- blur: σ 0, 0.5, 1, 2, 4 px;
- JPEG: quality 95, 75, 50, 30, 15;
- freeze: periods 1, 2, 3, 5, 10;
- lag: 0, 1, 2, 4 frames.

The audio delay and the audio replacement move none of the new metrics: the frames are the clip's own, as expected. EX-21's own metrics keep their verdicts. The spread ratio reads "fails" under the freeze as EX-21's criterion was written, and passes under its amendment. Their floors are within the range of EX-21's two runs: opening ratio 0.0048 (EX-21: 0.0034 and 0.0049), spread ratio 0.0076 (0.0094 and 0.0076), LMD 0.74 (0.74).

**In short.**
- Four new metrics pass outright: the lag (FAN and MediaPipe, exact at every level), the flicker ratio and SSIM in the mask.
- Two fail and are reported but do not pick: FAN's closures and the blendshape spread (below).
- Every other metric passes with a stated bias. The biases fall into two groups:
  - blur and JPEG, as EX-21 found for the opening, and the colour shift at ΔE 4-8;
  - geometry and timing, for the lip ΔE and for the teeth and cavity under the warp. These were expected to stay flat (below).

**Floors.**
- MediaPipe's floors are small, because it reads the same frames identically and the dither barely moves it: 0.0008-0.0012 for its width, w/h and area correlations. FAN's whole-pixel points give larger floors: the width r's is 0.042, and its contour distance's is 1.2 px against MediaPipe's 0.35.
- On the first 250 frames the floors are 0.6 to 3.2 times the full clip's, most of them 1-2 times. The largest ratios are the spreads (2-3 times) and the cavity r (3.2 times, 0.111).
- MediaPipe's closures read a floor of 0 there: no sealed frame among the first 250 changes under the dither.

**Reading rules.**
- **Lip ΔE.** The unsigned lip ΔE is not a colour measure on its own.
  - It moves by 0.3-1.4 with the mouth's shape and timing alone: the warp, the freeze and the lag change which pixels lie between the lip contours, and how they are lit.
  - The lips of two frames of the clip 349 frames apart differ by ΔE 1.66 on average, with a mean signed shift of zero. A cross-driven lip ΔE near 1.7 is therefore mostly shape.
  - Read a colour mismatch from the signed shift, `lip_shift_lab`: a consistent offset in a\* or b\* over the frames.
- **Blur and compression.** Every landmark and blendshape metric moves under blur σ 2-4 px and JPEG 15-30, by up to 115 times MediaPipe's floors. Compare outputs of similar sharpness, and read a difference between a sharp and a soft output beside the mouth box's sharpness, as EX-21's opening rules say.
- **Contour distance.** FAN's contour distance has a floor of 1.2 px, MediaPipe's 0.35 px. On the saved videos below, only MediaPipe's separates the two masks beyond its floor: rank on MediaPipe's.

### Expectations that were wrong

Each is quoted from the expectations above, with what the matrix showed and why.

1. **"Warp ... the blendshape spread rise[s]."** It reads 1.61, 1.21, 0.99, 1.00 and 1.15 at factors 0.5 to 1.15.
   - The blendshape spread is the mean of 14 coefficients' spread ratios. A narrowed mouth makes the closed-mouth coefficients swing several times more: at factor 0.5, `mouthPressRight` 10 ×, `mouthRollUpper` 4.8 ×, `mouthPressLeft` 4.4 ×. The open-mouth coefficients (`mouthUpperUp*`, `mouthFunnel`) fall to almost nothing.
   - Coefficients with a small spread on the clip dominate a mean of ratios, so the mean is not an amplitude.
   - Verdict: **fails**. Not for picking. The per-coefficient table in the JSON (`mouth_blendshapes.coefficients`) stays readable.
2. **"Freeze: ... the closures ... fall."** FAN's closures read 1, 0.75, 0.88, 0.69 and 0.56.
   - FAN's closure threshold leaves 16 sealed frames on this clip, so one frame is 0.06 of the recall. FAN's points are whole pixels and the threshold is about 2.5 px, so a sealed mouth is a gap of 0, 1 or 2 px, and a one-pixel change from the dither flips it. That gives a floor of 0.50, larger than the whole movement.
   - MediaPipe's closures (91 sealed frames, floor 0.034) fall steadily and pass.
   - Verdict: **fails**. Not for picking; read MediaPipe's.
3. **"Warp: the width correlation and spread ... The warp moves rows only, so the width stays."**
   - Both landmarkers read a squeezed mouth as narrower: MediaPipe's width spread 0.885, 0.953, 0.978 and FAN's width r 0.873, 0.917, 0.945 at factors 0.5, 0.7, 0.85.
   - FAN moves by 1.3-3 times its floor. MediaPipe, against its tighter floors, moves by 7.6-40 times. Both landmarkers fit the corners from the whole lip shape, not from the corner pixels alone.
4. **"Warp: ... the teeth and cavity correlations and ratios ... It stretches the inside of the mouth with its content, so the shares stay."**
   - The warp closes frames under the closure threshold: 91 frames read no teeth and no cavity on the clip, 143, 198 and 397 at factors 0.85, 0.7 and 0.5. A closed frame reads 0.
   - On the frames that stay open, the narrowed gap holds relatively more teeth and less dark: teeth ratio 1.06 and 1.10, cavity ratio 0.97 and 0.92 at 0.85 and 0.7.
   - At 0.5: teeth ratio 0.78, cavity ratio 0.61, cavity r 0.34.
   - The teeth and cavity measure how much shows, and that depends on the opening as well as on the content. A muted mouth shows fewer teeth for being muted.
5. **"Warp: ... the lip ΔE"**, **"Freeze: the lip ΔE"** and **"Lag: ... the lip ΔE"** stay flat.
   - Measured: 1.38, 0.69, 0.36 and 0.31 under the warp; 0.31-1.03 under the freeze; 0.62, 0.84 and 1.13 under the lag; 1.42 at blur σ 4.
   - The lips' mean colour changes with their shape (reading rule above).
6. **"Lag: the width, width-over-height and area spreads, the area ratio, the velocity spread and the peak ratio; the blendshape spread ... The lag shows the clip's own mouths, so their distribution stays."** Partly wrong.
   - At 4 frames:
     - the area spread reads 0.92 (MediaPipe 0.94);
     - the velocity spread 0.93;
     - the peak ratio 0.96;
     - the blendshape spread 1.11.
   - At 1 frame, the width spread reads 1.035.
   - The lag pastes frame t − k's mouth into frame t's feathered mask, moved by whole pixels. The feathered edge and the jaw below the mask stay frame t's, so the landmarkers read a blend of two mouths. The amplitude falls by a few per cent, and the minor blendshapes vary more.
   - EX-21 found the same for the freeze's spread ratio and amended it. The teeth ratio stays flat (1.00-1.003), as expected.

**Confirmed "no expectation".** The velocity correlation under the lag reads 0.32, −0.15 and −0.01 at 1, 2 and 4 frames, not a steady fall.

**Proposed amendments, for Oliver's decision.** As EX-21 did, these would be written next to the original expectations and would leave the verdicts above as they were run.
- Take the blendshape spread out of the judged metrics. The per-coefficient table stays readable.
- Read FAN's closures as uncomputable on this clip.
- Under the warp, move the teeth and cavity metrics and the lip ΔE from "stay flat" to "no expectation".
- Under the lag, move the spreads to "no expectation", as EX-21 did for the freeze.

**Accepted by Oliver (2026-12-10).** The verdicts above stand as run.

Two of the effects could be removed by changing the metric. Either change would need the matrix again on both clips, so they wait to be batched with the next change to the metrics:
- **A pooled blendshape spread.** Take the coefficients' summed variance over the driver's, instead of the mean of their ratios. That weights each coefficient by how much it moves on the driver, so the ones that barely move stop dominating, and the reading becomes an amplitude.
- **Teeth and cavity read only on the frames where both mouths are open.** As written, a muted mouth shows less teeth and cavity for being muted, so the appearance family counts the opening that the shape family already counts. The lip colour already has a reading that does not depend on shape: the signed shift, `lip_shift_lab`.

FAN's closures need no change: on the test clip there are too few sealed frames, and MediaPipe's closures pass on both clips. The lag's movements come from the perturbation's blend at the mask's edge, which the editor's own output has too.

### The saved videos

`evaluation video --mode cross --shifted-driver` on `obama_bench_test` (698 frames), from `74c3589`. Each video is scored against the clip 349 frames later, the driver the score jobs used, and with the audio track the score jobs saved. One process per video. Scores (gitignored) are in `output/evaluation/ex23/videos/<name>.json`.

The eight videos:
- EX-02's two `best`, landmark mask;
- EX-22's fixed mask, seed 42: `best`, `best_sync` and `ema_best_sync`. Seed 42's `best_sync` is the same epoch as its `best`.
- EX-22's fixed mask, seed 43: `best`, `best_sync` and `ema_best_sync`.

The floor is the matrix's full-clip floor.

**Not in the table:**
- The lag and the SyncNet offset are 0 for all eight, by both landmarkers.
- The lag's correlation equals the opening r.

The driver has 16 sealed frames by FAN and 91 by MediaPipe. It leaves out the six blendshapes it barely moves: `mouthClose`, `mouthRollLower`, `mouthShrugLower`, `mouthShrugUpper`, `mouthLeft`, `mouthRight`.

**Against the driver**, and the existing cross-driven metrics:

| Metric | Floor | EX-02 s42 | EX-02 s43 | s42 `best` | s42 `best_sync` | s42 `ema_best_sync` | s43 `best` | s43 `best_sync` | s43 `ema_best_sync` |
|---|---|---|---|---|---|---|---|---|---|
| width r | 0.042 | 0.153 | 0.108 | 0.647 | 0.645 | 0.650 | 0.669 | 0.689 | 0.709 |
| width spread | 0.014 | 0.755 | 0.725 | 0.641 | 0.639 | 0.660 | 0.653 | 0.697 | 0.686 |
| w/h r | 0.024 | 0.506 | 0.501 | 0.825 | 0.827 | 0.841 | 0.800 | 0.818 | 0.828 |
| w/h spread | 0.029 | 0.893 | 0.836 | 0.780 | 0.776 | 0.816 | 0.827 | 0.889 | 0.814 |
| area ratio | 0.0036 | 0.904 | 0.922 | 0.950 | 0.949 | 0.958 | 0.909 | 0.929 | 0.919 |
| area spread | 0.0096 | 0.734 | 0.708 | 0.783 | 0.780 | 0.826 | 0.782 | 0.880 | 0.807 |
| area r | 0.0097 | 0.691 | 0.666 | 0.879 | 0.878 | 0.870 | 0.865 | 0.875 | 0.858 |
| contour dist | 1.20 | 4.80 | 4.84 | 4.22 | 4.23 | 4.24 | 4.30 | 4.19 | 4.30 |
| velocity spread | 0.027 | 0.896 | 0.823 | 0.879 | 0.877 | 0.896 | 0.894 | 0.973 | 0.869 |
| velocity r | 0.040 | 0.607 | 0.614 | 0.801 | 0.798 | 0.817 | 0.799 | 0.799 | 0.798 |
| peak ratio | 0.031 | 0.797 | 0.768 | 0.868 | 0.866 | 0.895 | 0.857 | 0.888 | 0.850 |
| closures | 0.500 | 0.125 | 0.125 | 0.062 | 0.067 | 0.375 | 0.333 | 0.200 | 0.133 |
| MP width r | 0.0012 | 0.303 | 0.308 | 0.823 | 0.823 | 0.834 | 0.839 | 0.858 | 0.864 |
| MP width spread | 0.0029 | 0.664 | 0.653 | 0.634 | 0.634 | 0.660 | 0.627 | 0.710 | 0.692 |
| MP w/h r | 0.0008 | 0.597 | 0.601 | 0.924 | 0.924 | 0.918 | 0.899 | 0.911 | 0.917 |
| MP w/h spread | 0.0056 | 0.736 | 0.733 | 0.804 | 0.804 | 0.801 | 0.782 | 0.893 | 0.809 |
| MP area ratio | 0.0038 | 1.022 | 1.023 | 1.027 | 1.027 | 1.034 | 1.011 | 0.996 | 1.003 |
| MP area spread | 0.0040 | 0.715 | 0.729 | 0.796 | 0.796 | 0.826 | 0.786 | 0.863 | 0.820 |
| MP area r | 0.0010 | 0.635 | 0.616 | 0.897 | 0.896 | 0.887 | 0.886 | 0.899 | 0.887 |
| MP contour dist | 0.35 | 4.24 | 4.29 | 3.48 | 3.48 | 3.51 | 3.55 | 3.48 | 3.50 |
| MP velocity spread | 0.011 | 0.823 | 0.790 | 0.913 | 0.915 | 0.938 | 0.892 | 0.980 | 0.909 |
| MP velocity r | 0.0052 | 0.612 | 0.613 | 0.852 | 0.852 | 0.850 | 0.846 | 0.860 | 0.854 |
| MP peak ratio | 0.021 | 0.817 | 0.822 | 0.900 | 0.898 | 0.913 | 0.863 | 0.924 | 0.863 |
| MP closures | 0.034 | 0.374 | 0.407 | 0.670 | 0.648 | 0.736 | 0.670 | 0.857 | 0.824 |
| blendshape r | 0.0047 | 0.311 | 0.282 | 0.588 | 0.587 | 0.597 | 0.605 | 0.635 | 0.635 |
| blendshape spread | 0.0075 | 0.693 | 0.707 | 0.713 | 0.713 | 0.735 | 0.728 | 0.768 | 0.720 |
| flicker ratio | 0.057 | 0.833 | 0.826 | 0.779 | 0.780 | 0.744 | 0.784 | 0.749 | 0.700 |
| teeth r | 0.0007 | 0.553 | 0.549 | 0.738 | 0.738 | 0.722 | 0.721 | 0.700 | 0.703 |
| teeth ratio | 0.0050 | 0.753 | 0.746 | 0.694 | 0.693 | 0.684 | 0.665 | 0.630 | 0.586 |
| cavity r | 0.034 | 0.371 | 0.433 | 0.674 | 0.670 | 0.684 | 0.676 | 0.697 | 0.652 |
| cavity ratio | 0.020 | 0.817 | 0.772 | 0.770 | 0.769 | 0.781 | 0.784 | 0.761 | 0.776 |
| lip dE | 0.12 | 1.79 | 1.76 | 1.75 | 1.75 | 1.64 | 1.70 | 1.47 | 1.82 |
| SyncNet visual dist | 1.12 | 8.91 | 8.59 | 5.93 | 5.98 | 5.89 | 5.77 | 5.65 | 5.83 |
| Sync-C | 0.10 | 4.24 | 4.53 | 6.45 | 6.43 | 6.67 | 6.60 | 6.79 | 6.64 |
| Sync-D | 0.07 | 10.75 | 10.44 | 8.49 | 8.49 | 8.45 | 8.39 | 8.28 | 8.45 |
| opening ratio | 0.0048 | 0.898 | 0.912 | 0.941 | 0.940 | 0.947 | 0.901 | 0.929 | 0.914 |
| spread ratio | 0.0076 | 0.739 | 0.711 | 0.789 | 0.788 | 0.823 | 0.791 | 0.890 | 0.809 |
| opening r | 0.0098 | 0.691 | 0.672 | 0.889 | 0.889 | 0.881 | 0.872 | 0.882 | 0.868 |
| LMD | 0.74 | 3.23 | 3.22 | 2.62 | 2.62 | 2.64 | 2.68 | 2.63 | 2.66 |
| MP opening ratio | 0.0040 | 1.018 | 1.017 | 1.027 | 1.027 | 1.031 | 1.001 | 1.003 | 1.002 |
| MP spread ratio | 0.0034 | 0.748 | 0.751 | 0.837 | 0.837 | 0.860 | 0.814 | 0.906 | 0.856 |
| MP opening r | 0.0010 | 0.653 | 0.641 | 0.915 | 0.915 | 0.901 | 0.899 | 0.906 | 0.898 |
| seam dE in | 0.02 | 1.42 | 1.14 | 1.32 | 1.32 | 1.57 | 1.23 | 1.75 | 1.79 |

**Against the edited frame (the leak readings).** The output's reading against the clip frame it edits, and the driver's own reading against the same frames: the level an output reaches with no leak.

| Against the edited frame | EX-02 s42 | EX-02 s43 | s42 `best` | s42 `best_sync` | s42 `ema_best_sync` | s43 `best` | s43 `best_sync` | s43 `ema_best_sync` | the driver's own |
|---|---|---|---|---|---|---|---|---|---|
| width r | 0.774 | 0.780 | 0.351 | 0.357 | 0.331 | 0.301 | 0.324 | 0.250 | -0.092 |
| w/h r | 0.432 | 0.449 | 0.237 | 0.240 | 0.260 | 0.253 | 0.248 | 0.272 | 0.067 |
| area r | 0.265 | 0.329 | 0.193 | 0.196 | 0.232 | 0.171 | 0.173 | 0.227 | -0.001 |
| contour dist | 3.92 | 3.90 | 4.44 | 4.43 | 4.46 | 4.53 | 4.58 | 4.38 | 5.99 |
| velocity r | 0.167 | 0.155 | 0.116 | 0.125 | 0.122 | 0.063 | 0.113 | 0.120 | 0.009 |
| MP width r | 0.833 | 0.828 | 0.284 | 0.285 | 0.278 | 0.246 | 0.200 | 0.213 | -0.095 |
| MP w/h r | 0.649 | 0.664 | 0.227 | 0.227 | 0.262 | 0.258 | 0.235 | 0.256 | 0.094 |
| MP area r | 0.563 | 0.616 | 0.245 | 0.244 | 0.267 | 0.227 | 0.233 | 0.268 | 0.032 |
| MP contour dist | 2.62 | 2.59 | 3.65 | 3.65 | 3.61 | 3.61 | 3.79 | 3.64 | 5.48 |
| MP velocity r | 0.369 | 0.384 | 0.072 | 0.070 | 0.103 | 0.046 | 0.124 | 0.142 | -0.012 |
| blendshape r | 0.470 | 0.513 | 0.183 | 0.183 | 0.187 | 0.175 | 0.140 | 0.170 | -0.005 |
| teeth r | 0.374 | 0.358 | 0.158 | 0.158 | 0.137 | 0.136 | 0.099 | 0.083 | -0.053 |
| cavity r | 0.396 | 0.288 | 0.121 | 0.118 | 0.130 | 0.112 | 0.104 | 0.151 | -0.009 |
| SyncNet visual dist | 9.50 | 9.90 | 12.54 | 12.55 | 12.58 | 12.62 | 12.86 | 12.58 | 14.95 |
| opening r | 0.286 | 0.345 | 0.184 | 0.184 | 0.226 | 0.177 | 0.167 | 0.226 | 0.009 |
| MP opening r | 0.554 | 0.597 | 0.222 | 0.221 | 0.249 | 0.215 | 0.226 | 0.256 | 0.058 |

**EX-02's landmark mask against the fixed mask: yes, in the direction the eye sees.**
- **Follows the driver more.** Every one of the six fixed-mask videos follows the driver more than either EX-02 video, beyond the floor, on every correlation with the driver. The gap is the lowest fixed-mask value minus the highest EX-02 value, over the floor:

  | Reading | Union hole | EX-02 | Gap, × floor |
  |---|---|---|---|
  | width r | 0.65-0.71 | 0.11-0.15 | 12 |
  | w/h r | 0.80-0.84 | 0.50-0.51 | 12 |
  | area r | 0.86-0.88 | 0.67-0.69 | 17 |
  | velocity r | 0.80-0.82 | 0.61 | 4.6 |
  | MediaPipe width r | 0.82-0.86 | 0.30-0.31 | 426 |
  | MediaPipe area r | 0.89-0.90 | 0.62-0.64 | 244 |
  | blendshape r | 0.59-0.64 | 0.28-0.31 | 59 |
  | teeth r | 0.70-0.74 | 0.55 | 207 |
  | cavity r | 0.65-0.70 | 0.37-0.43 | 6.3 |
  | MediaPipe closures | 0.65-0.86 | 0.37-0.41 | 7.1 |

- **Lower distances, beyond the floor:**
  - SyncNet's visual distance: 5.65-5.98 against 8.59-8.91, 2.3 × its floor;
  - MediaPipe's contour distance: 3.48-3.55 px against 4.24-4.29, 2.0 ×.
  - FAN's contour distance and LMD move the same way, but within their floors (1.2 and 0.74 px).
- **Follows the edited frame less.** Every leak reading is lower for every fixed-mask video:

  | Against the edited frame | Union hole | EX-02 |
  |---|---|---|
  | MediaPipe width r | 0.20-0.29 | 0.83 |
  | MediaPipe w/h r | 0.23-0.26 | 0.65-0.66 |
  | blendshape r | 0.14-0.19 | 0.47-0.51 |
  | teeth r | 0.08-0.16 | 0.36-0.37 |
  | SyncNet visual distance (higher: further from the edited frame) | 12.5-12.9 | 9.5-9.9 |

- **The fixed mask still sits above the driver's own level.** For example: MediaPipe width r 0.20-0.29 against −0.10; blendshape r 0.14-0.19 against −0.01; SyncNet distance 12.5-12.9 against 15.0. Part of the width's may be head pose: the edited frame sets the face's angle, and the width is measured in the image.
- **Amplitude.** The fixed mask moves more:
  - area spread 0.78-0.88 against 0.71-0.73;
  - MediaPipe velocity spread 0.89-0.98 against 0.79-0.82;
  - peak ratio 0.85-0.90 against 0.77-0.80.

  The exceptions read lower for the fixed mask: its width spread (0.64-0.70 against 0.73-0.76), its teeth ratio (0.59-0.69 against 0.75), and its flicker ratio (0.70-0.78 against 0.83).
- **Colour separates nothing.** The lip ΔE is 1.47-1.82 for all eight, the level of two clip frames 349 apart (1.66). The seam ΔE inside the mask is not lower for the fixed mask (1.23-1.79 against 1.14-1.42).

**The four fixed-mask checkpoints EX-22 compared by eye:** seed 42 `best` and `ema_best_sync`, and seed 43 `best` and `best_sync`.
- **Separated beyond their floors**, as the range of the four over the floor:

  | Metric | Range of the four | × floor |
  |---|---|---|
  | MediaPipe width r | 0.82-0.86 | 29 |
  | MediaPipe w/h r | 0.90-0.92 | 31 |
  | MediaPipe area r | 0.89-0.90 | 13 |
  | blendshape r | 0.59-0.64 | 10 |
  | teeth r | 0.70-0.74 | 54 |
  | teeth ratio | 0.63-0.69 | 13 |
  | area spread | 0.78-0.88 | 10 |
  | MediaPipe velocity spread | 0.89-0.98 | 8 |
  | MediaPipe closures | 0.67-0.86 | 5.5 |
  | lip ΔE | 1.47-1.75 | 2.4 |
  | Sync-C | 6.45-6.79 | 3.3 |
  | seam ΔE | 1.23-1.75 | 26 |

  Most other spreads and ratios also separate the four, by 3-30 ×. Barely beyond: FAN's w/h r (1.7 ×), its area r (1.5 ×), the peak ratio and the cavity ratio (1.2 ×).
- **Within their floors:**
  - FAN's width r (at it, 1.0 ×), velocity r, contour distance and closures;
  - the cavity r (0.7 ×);
  - the flicker ratio;
  - SyncNet's visual distance (5.65-5.93 against a floor of 1.12);
  - LMD.
- **Different metrics order them differently.** For example, seed 43 `best_sync` has the highest MediaPipe width r, blendshape r, spreads and Sync-C of the four, and the lowest teeth r and teeth ratio and the highest seam ΔE. No checkpoint is picked here: the pick is made on the selection clip, by DA-03's rule.
- **Seed 42 `best` and `best_sync`** are the same epoch, generated and scored in separate processes. They differ by at most 0.65 × the floor on every metric (below).

### Between processes

Candidate checkpoints are scored in separate processes, and FAN and SyncNet do not give identical results in two processes (EX-21). The matrix's floors come from one process: a repeat, the second capture, and its bootstrap. The between-process variation was measured three ways, against those floors:
- **blur σ 4 read again** in a new process, each process against its own reference;
- **the same video scored again** in a new process: seed 42 `best`, `again_ex22_s42_best.json`;
- **seed 42 `best` against `best_sync`:** the same epoch, generated and scored in separate processes. This includes the generation's own GPU differences.

| Metric | Floor | blur σ 4 read again | the same video scored again | seed 42 `best` and `best_sync` | Tie threshold: floor + largest |
|---|---|---|---|---|---|
| Sync-C | 0.102 | 0.0043 (0.04 ×) | 0.0116 (0.11 ×) | 0.0211 (0.21 ×) | 0.123 (1.21 ×) |
| Sync-D | 0.0683 | 0.0002 (0.00 ×) | 0.0103 (0.15 ×) | 0.0052 (0.08 ×) | 0.0786 (1.15 ×) |
| offset | 1.000 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 1.000 (1.00 ×) |
| opening ratio | 0.0048 | 0.0008 (0.16 ×) | 0.0005 (0.11 ×) | 0.0011 (0.24 ×) | 0.0059 (1.23 ×) |
| spread ratio | 0.0076 | 0.0011 (0.15 ×) | 0.0006 (0.08 ×) | 0.0016 (0.21 ×) | 0.0092 (1.21 ×) |
| opening r | 0.0098 | 0.0016 (0.16 ×) | 0.0008 (0.09 ×) | 0.0006 (0.06 ×) | 0.0114 (1.16 ×) |
| LMD | 0.739 | 0.0046 (0.01 ×) | 0.0030 (0.00 ×) | 0.0022 (0.00 ×) | 0.743 (1.01 ×) |
| seam dE in | 0.0199 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0003 (0.01 ×) | 0.0202 (1.02 ×) |
| seam dE out | 0.0190 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0190 (1.00 ×) |
| width r | 0.0421 | 0.0034 (0.08 ×) | 0.0015 (0.04 ×) | 0.0020 (0.05 ×) | 0.0455 (1.08 ×) |
| width spread | 0.0143 | 0.0032 (0.22 ×) | 0.0003 (0.02 ×) | 0.0023 (0.16 ×) | 0.0175 (1.22 ×) |
| w/h r | 0.0242 | 0.0041 (0.17 ×) | 0.0006 (0.03 ×) | 0.0028 (0.11 ×) | 0.0283 (1.17 ×) |
| w/h spread | 0.0290 | 0.0057 (0.20 ×) | 0.0007 (0.02 ×) | 0.0032 (0.11 ×) | 0.0347 (1.20 ×) |
| area ratio | 0.0036 | 0.0009 (0.25 ×) | 0.0007 (0.20 ×) | 0.0005 (0.12 ×) | 0.0045 (1.25 ×) |
| area spread | 0.0096 | 0.0018 (0.18 ×) | 0.0015 (0.15 ×) | 0.0027 (0.28 ×) | 0.0123 (1.28 ×) |
| area r | 0.0097 | 0.0014 (0.14 ×) | 0.0010 (0.10 ×) | 0.0011 (0.12 ×) | 0.0111 (1.14 ×) |
| contour dist | 1.203 | 0.0026 (0.00 ×) | 0.0102 (0.01 ×) | 0.0064 (0.01 ×) | 1.213 (1.01 ×) |
| velocity spread | 0.0272 | 0.0009 (0.03 ×) | 0.0006 (0.02 ×) | 0.0026 (0.10 ×) | 0.0298 (1.10 ×) |
| velocity r | 0.0403 | 0.0016 (0.04 ×) | 0.0012 (0.03 ×) | 0.0031 (0.08 ×) | 0.0434 (1.08 ×) |
| lag | 1.000 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 1.000 (1.00 ×) |
| peak ratio | 0.0307 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0016 (0.05 ×) | 0.0323 (1.05 ×) |
| closures | 0.500 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0042 (0.01 ×) | 0.504 (1.01 ×) |
| MP width r | 0.0012 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0002 (0.13 ×) | 0.0014 (1.17 ×) |
| MP width spread | 0.0029 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0002 (0.08 ×) | 0.0031 (1.07 ×) |
| MP w/h r | 0.0008 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0005 (0.58 ×) | 0.0013 (1.62 ×) |
| MP w/h spread | 0.0056 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0003 (0.05 ×) | 0.0059 (1.05 ×) |
| MP area ratio | 0.0038 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0001 (0.04 ×) | 0.0039 (1.03 ×) |
| MP area spread | 0.0040 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0001 (0.04 ×) | 0.0041 (1.03 ×) |
| MP area r | 0.0010 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0004 (0.43 ×) | 0.0014 (1.40 ×) |
| MP contour dist | 0.347 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0051 (0.01 ×) | 0.352 (1.01 ×) |
| MP velocity spread | 0.0106 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0022 (0.21 ×) | 0.0128 (1.21 ×) |
| MP velocity r | 0.0052 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0001 (0.02 ×) | 0.0053 (1.02 ×) |
| MP lag | 1.000 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 1.000 (1.00 ×) |
| MP peak ratio | 0.0207 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0021 (0.10 ×) | 0.0228 (1.10 ×) |
| MP closures | 0.0339 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0220 (0.65 ×) | 0.0559 (1.65 ×) |
| blendshape r | 0.0047 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0009 (0.20 ×) | 0.0056 (1.19 ×) |
| blendshape spread | 0.0075 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0001 (0.01 ×) | 0.0076 (1.01 ×) |
| flicker ratio | 0.0568 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0568 (1.00 ×) |
| teeth r | 0.0007 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0001 (0.10 ×) | 0.0008 (1.14 ×) |
| teeth ratio | 0.0050 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0006 (0.12 ×) | 0.0056 (1.12 ×) |
| cavity r | 0.0345 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0033 (0.10 ×) | 0.0378 (1.10 ×) |
| cavity ratio | 0.0197 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0012 (0.06 ×) | 0.0209 (1.06 ×) |
| lip dE | 0.117 | 0.0000 (0.00 ×) | 0.0000 (0.00 ×) | 0.0011 (0.01 ×) | 0.118 (1.01 ×) |
| SyncNet visual dist | 1.116 | 0.0017 (0.00 ×) | 0.0037 (0.00 ×) | 0.0462 (0.04 ×) | 1.162 (1.04 ×) |

**How large it is.**
- **Scoring alone** moves FAN's and SyncNet's metrics by at most 0.25 × their floors: the area ratio under blur σ 4 (0.0009 against 0.0036).
  - Underneath, FAN moved 413 points of the 698 frames, and single SyncNet windows moved by up to 2.7. These average out over the clip.
  - Everything MediaPipe reads does not move at all, nor do the image metrics, the teeth, the cavity, the lip colour or the flicker. MediaPipe runs on the CPU and reads the same frames identically.
- **Generating the same checkpoint again** adds the editor's own GPU differences. Seed 42's `best` and `best_sync` differ by:
  - at most 0.65 × the floor, for MediaPipe's closures (0.022 against 0.034);
  - 0.58 × for MediaPipe's w/h r, and 0.43 × for its area r;
  - at most 0.3 × for every other metric.
- **So the floors already cover the between-process variation**, with the least margin on MediaPipe's tight floors.

**For the pick's ties (DA-03's rule).** Take a tie within the floor plus the largest between-process difference (the last column):
- 1.65 × the floor for MediaPipe's closures;
- 1.58 × for its w/h r, and 1.43 × for its area r;
- 1.3 × or less for every other metric.

One re-read, one re-score and one same-epoch pair are small samples. Read the last column as an order of magnitude, not a bound.

### The constants on the selection clip

`MOUTH_DETAIL_CONFIG`'s teeth and cavity bounds and its blendshape cutoff were set on `obama_bench_test`. The same statistics were computed on DA-03's `obama_bench_select`, from every frame in each clip's `frames/` directory, with the harness's MediaPipe reader at `74c3589`. This uses frames only, so the selection clip's audio was not needed. Teeth and cavity statistics are over the frames whose lips are open, by each clip's own closure threshold.

| Statistic | `obama_bench_test` (706 frames) | `obama_bench_select` (1488 frames) |
|---|---|---|
| Sealed frames (MediaPipe opening under 0.1 × its 95th percentile) | 93 (13%), threshold 0.0192 | 252 (17%), threshold 0.0202 |
| Inner-contour area, sealed frames: min / median / max (px²) | 27 / 66 / 140 | 15 / 62 / 127 |
| Inner-contour area, open frames: min / median / max (px²) | 76 / 654 / 2153 | 85 / 712 / 2161 |
| Inner-mouth L\*: 5th / 25th / 50th / 75th / 95th percentile | 4 / 16 / 30 / 39 / 66 | 4 / 20 / 34 / 45 / 74 |
| Inner-mouth chroma: 5th / 50th / 95th percentile | 12 / 19 / 24 | 10 / 17 / 27 |
| Lips (between the contours): L\* mode; chroma quartiles | 31; 21.7-25.7 | 35; 21.7-26.4 |
| Teeth share of the inner pixels (L\* ≥ 50, chroma ≤ 20) | 12.2% | 18.0% |
| ... at L\* ≥ 45 / ≥ 55 | 15.5% / 9.3% | 21.4% / 14.8% |
| ... at chroma ≤ 15 / ≤ 25 | 5.5% / 13.6% | 12.1% / 18.8% |
| Cavity share (L\* ≤ 15); at ≤ 10 / ≤ 20 | 24.0%; 16.3% / 32.1% | 17.6%; 12.1% / 24.4% |
| Blendshapes under the cutoff (std < 0.01) | 6: `mouthRight` 0.0011, `mouthShrugLower` 0.0021, `mouthLeft` 0.0032, `mouthRollLower` 0.0047, `mouthShrugUpper` 0.0056, `mouthClose` 0.0075 | 5: `mouthRight` 0.0016, `mouthLeft` 0.0029, `mouthClose` 0.0051, `mouthShrugLower` 0.0055, `mouthShrugUpper` 0.0070 |
| Lowest blendshape above the cutoff | `mouthPressRight` 0.0171 | `mouthPressRight` 0.0194 (`mouthRollLower` 0.0205) |

**The constants hold on the selection clip.**
- **Teeth bounds.** The bounds still sit between the lips and the teeth:
  - the lips' L\* mode is 35, against 31 on the test clip, and stays 15 below the teeth's L\* bound;
  - the lips' chroma quartiles (21.7-26.4) stay above the chroma bound of 20.
- **Sensitivity.** Moving a bound by 5 changes the teeth share by about 3-4 points and the cavity share by about 6-8 points. That is the same on both clips, with no cliff at either bound.
- **More teeth on the selection clip.** It shows more teeth than the test clip (18% against 12%) and less cavity (18% against 24%). These shares are properties of the footage. The metrics compare an output with its driver on the same clip, so the clip's level does not enter them.
- **Blendshape cutoff.** On both clips, 0.01 falls in a gap between the blendshapes that barely move (0.0070 at most) and those that do (0.017 at least). The set differs by one: `mouthRollLower` moves on the selection clip (std 0.0205) and is kept there. The cutoff is applied to each target's frames, so the mean blendshape correlation is over 15 coefficients on the selection clip and 14 on the test clip.
- **Sealed areas.** As on the test clip, sealed and open inner-contour areas overlap: sealed frames reach 127 px², and open frames start at 85 px². This overlap is why the teeth and cavity are gated on the opening, not on the area.

### The matrix on the selection clip

Run on 2026-12-09 and 10, after DA-03's clip landed. DA-03 picks on this clip, so its ties use the floors below, not the test clip's.

```
python -m flash_lips.scripts.evaluation validity --clip output/evaluation/characters/obama_bench_select \
    --other-speech <AD-NeRF>/Obama_train.mp4 --out-dir output/evaluation/ex23-select
python -m flash_lips.scripts.evaluation validity-figures --out-dir output/evaluation/ex23-select \
    --figures-dir output/evaluation/ex23-select/figures
```

**Revision and outputs.**
- The run used commit `dd4c2e5`, from a separate `git worktree` of that commit. `matrix.json` records the commit, with `evaluation_code_changed: false`.
- The runner is the test clip's. Since `74c3589` the evaluation code changed only in `e032267`, and only for the trainer's sync check:
  - it adds functions to `mouth_metrics.py` and `syncnet/scorer.py` and removes none;
  - it changes `validation.py`, which the runner does not import.
  - The runner, the perturbations, the metrics, the landmarks and the command line are byte-identical.
- 1485 frames: the clip's 1488 less the 3 that have no audio under its −3-frame audio offset. The clip has 6 gaps.
- The other speech is `Obama_train.mp4` from 115.7 s to 175.1 s, as long as the clip. `Obama_train.mp4` covers 25.9-316.8 s of the source and the selection clip 365.6-425.6 s, so the two share no speech.
- Outputs (gitignored) in `output/evaluation/ex23-select/`: `matrix.json`, `summary.md`, `arrays.npz`, `readings/` and `figures/`.

**Timing and heat.**
- The run took 406 min, from 19:09 to 01:55 UTC. Its threads were capped at 6, and it was the only heavy job of this project; another project's tests shared the CPU.
- Full-clip readings took 385-1011 s, median 631 s: about 3 times the test clip's for 2.1 times the frames. With the CPU shared, that is not a clean timing.
- There were no thermal or GPU events. The System log has no thermal hibernation, display-driver reset or GPU error from 19:00 UTC to the end. The GPU read 52-64 °C at the half-hourly checks.

**Verdicts and floors.** The columns are those of the test clip's table, plus three:
- "Test clip's floor" and "Selection / test" compare the full-clip floors.
- "Tie threshold" is DA-03's: this clip's floor plus the largest between-process difference, as measured on the test clip ("Between processes"). It was not measured on this clip; over twice the frames it is probably smaller, so the column errs toward ties.
- "-": the image metrics are reported beside the pick, not ranked.
- PSNR and PSNR in the mouth box pass and are left out: a no-change reading equals the reference, so their floor is not finite.

| Metric | Verdict | Floor: full / first 250 | Test clip's floor: full | Selection / test | Tie threshold (× floor) | Largest bias (× floor) |
|---|---|---|---|---|---|---|
| Sync-C | passes with a stated bias | 0.063 / 0.145 | 0.102 | 0.62 | 0.084 (1.34 ×) | JPEG 0.212 at 15 (3.4 ×) |
| Sync-D | passes with a stated bias | 0.051 / 0.120 | 0.068 | 0.75 | 0.062 (1.20 ×) | blur 0.334 at σ 4 (6.5 ×) |
| offset | **passes** | 1.00 / 1.00 | 1.00 | 1.00 | 1.00 (1.00 ×) | none |
| opening ratio | **fails** (criterion 2, the warp) | 0.0040 / 0.012 | 0.0048 | 0.85 | 0.0051 (1.27 ×) | blur 0.144 at σ 4 (35.7 ×) |
| spread ratio | passes with a stated bias (test clip: fails, criterion 1, the freeze) | 0.0074 / 0.019 | 0.0076 | 0.97 | 0.0090 (1.22 ×) | blur 0.027 at σ 4 (3.7 ×) |
| opening r | passes with a stated bias | 0.0072 / 0.0083 | 0.0098 | 0.74 | 0.0088 (1.22 ×) | blur 0.144 at σ 4 (20.0 ×) |
| LMD | passes with a stated bias | 0.643 / 0.699 | 0.739 | 0.87 | 0.648 (1.01 ×) | blur 2.95 at σ 4 (4.6 ×) |
| seam dE in | passes with a stated bias | 0.019 / 0.019 | 0.020 | 0.97 | 0.020 (1.02 ×) | freeze 0.616 at 10 (32.0 ×) |
| seam dE out | **passes** | 0.019 / 0.019 | 0.019 | 1.01 | 0.019 (1.00 ×) | none |
| SSIM | **passes** | 0.0067 / 0.0068 | 0.0072 | 0.93 | - | none |
| LPIPS | **passes** | 0.0010 / 0.0011 | 0.0016 | 0.63 | - | none |
| SSIM mouth | **passes** | 0.0053 / 0.0054 | 0.0059 | 0.89 | - | none |
| LPIPS mouth | **passes** | 0.0001 / 0.0002 | 0.0002 | 0.72 | - | none |
| width r | passes with a stated bias | 0.039 / 0.056 | 0.042 | 0.93 | 0.043 (1.09 ×) | warp 0.174 at 0.5 (4.4 ×) |
| width spread | passes with a stated bias | 0.020 / 0.015 | 0.014 | 1.37 | 0.023 (1.16 ×) | JPEG 0.129 at 15 (6.6 ×) |
| w/h r | passes with a stated bias | 0.025 / 0.043 | 0.024 | 1.04 | 0.029 (1.16 ×) | blur 0.200 at σ 4 (7.9 ×) |
| w/h spread | passes with a stated bias | 0.022 / 0.062 | 0.029 | 0.76 | 0.028 (1.26 ×) | blur 0.383 at σ 4 (17.3 ×) |
| area ratio | passes with a stated bias | 0.0048 / 0.014 | 0.0036 | 1.33 | 0.0057 (1.19 ×) | blur 0.205 at σ 4 (42.3 ×) |
| area spread | passes with a stated bias | 0.0070 / 0.015 | 0.0096 | 0.73 | 0.0097 (1.38 ×) | blur 0.081 at σ 4 (11.5 ×) |
| area r | passes with a stated bias | 0.0076 / 0.0093 | 0.0097 | 0.78 | 0.0090 (1.18 ×) | blur 0.120 at σ 4 (15.8 ×) |
| contour dist | passes with a stated bias | 1.03 / 1.08 | 1.20 | 0.85 | 1.04 (1.01 ×) | blur 4.16 at σ 4 (4.0 ×) |
| velocity spread | passes with a stated bias | 0.012 / 0.029 | 0.027 | 0.45 | 0.015 (1.21 ×) | JPEG 0.107 at 15 (8.8 ×) |
| velocity r | passes with a stated bias | 0.032 / 0.042 | 0.040 | 0.79 | 0.035 (1.10 ×) | blur 0.280 at σ 4 (8.8 ×) |
| lag | **passes** | 1.00 / 1.00 | 1.00 | 1.00 | 1.00 (1.00 ×) | none |
| peak ratio | passes with a stated bias | 0.022 / 0.029 | 0.031 | 0.73 | 0.024 (1.07 ×) | blur 0.100 at σ 4 (4.5 ×) |
| closures | passes with a stated bias (test clip: fails, criterion 1, the freeze) | 0.290 / 0 | 0.500 | 0.58 | 0.295 (1.01 ×) | JPEG 0.500 at 15 (1.7 ×) |
| MP width r | passes with a stated bias | 0.0015 / 0.0018 | 0.0012 | 1.24 | 0.0017 (1.13 ×) | blur 0.060 at σ 4 (40.0 ×) |
| MP width spread | passes with a stated bias | 0.0048 / 0.0073 | 0.0029 | 1.68 | 0.0050 (1.04 ×) | warp 0.153 at 0.5 (31.9 ×) |
| MP w/h r | passes with a stated bias | 0.0008 / 0.0008 | 0.0008 | 1.01 | 0.0013 (1.61 ×) | blur 0.068 at σ 4 (82.9 ×) |
| MP w/h spread | passes with a stated bias | 0.0065 / 0.0096 | 0.0056 | 1.17 | 0.0068 (1.05 ×) | blur 0.316 at σ 4 (48.8 ×) |
| MP area ratio | passes with a stated bias | 0.0018 / 0.0034 | 0.0038 | 0.47 | 0.0019 (1.06 ×) | blur 0.162 at σ 4 (90.5 ×) |
| MP area spread | passes with a stated bias | 0.0025 / 0.0059 | 0.0040 | 0.62 | 0.0026 (1.04 ×) | lag 0.056 at 4 (22.4 ×) |
| MP area r | passes with a stated bias | 0.0010 / 0.0013 | 0.0010 | 0.96 | 0.0014 (1.41 ×) | blur 0.072 at σ 4 (73.4 ×) |
| MP contour dist | passes with a stated bias | 0.328 / 0.301 | 0.347 | 0.95 | 0.333 (1.02 ×) | blur 2.85 at σ 4 (8.7 ×) |
| MP velocity spread | passes with a stated bias | 0.0058 / 0.010 | 0.011 | 0.55 | 0.0080 (1.38 ×) | lag 0.050 at 2 (8.6 ×) |
| MP velocity r | passes with a stated bias | 0.0050 / 0.0078 | 0.0052 | 0.97 | 0.0051 (1.02 ×) | blur 0.173 at σ 4 (34.6 ×) |
| MP lag | **passes** | 1.00 / 1.00 | 1.00 | 1.00 | 1.00 (1.00 ×) | none |
| MP peak ratio | passes with a stated bias | 0.011 / 0.012 | 0.021 | 0.52 | 0.013 (1.19 ×) | blur 0.063 at σ 4 (5.8 ×) |
| MP closures | passes with a stated bias | 0.045 / 0.038 | 0.034 | 1.34 | 0.067 (1.48 ×) | JPEG 0.270 at 15 (5.9 ×) |
| blendshape r | passes with a stated bias | 0.0054 / 0.0068 | 0.0047 | 1.16 | 0.0063 (1.17 ×) | blur 0.211 at σ 4 (38.8 ×) |
| blendshape spread | **fails** (criterion 1, the warp) | 0.0096 / 0.011 | 0.0075 | 1.27 | 0.0097 (1.01 ×) | blur 0.241 at σ 4 (25.2 ×) |
| flicker ratio | **passes** | 0.030 / 0.032 | 0.057 | 0.53 | 0.030 (1.00 ×) | none |
| teeth r | passes with a stated bias | 0.0006 / 0.0005 | 0.0007 | 0.80 | 0.0007 (1.18 ×) | warp 0.149 at 0.5 (262.7 ×) |
| teeth ratio | passes with a stated bias | 0.0020 / 0.0024 | 0.0050 | 0.39 | 0.0026 (1.31 ×) | warp 0.117 at 0.5 (59.5 ×) |
| cavity r | passes with a stated bias | 0.019 / 0.038 | 0.034 | 0.55 | 0.022 (1.17 ×) | warp 0.515 at 0.5 (26.9 ×) |
| cavity ratio | passes with a stated bias | 0.0062 / 0.020 | 0.020 | 0.32 | 0.0074 (1.19 ×) | warp 0.280 at 0.5 (44.9 ×) |
| lip dE | passes with a stated bias | 0.124 / 0.128 | 0.117 | 1.06 | 0.125 (1.01 ×) | warp 1.55 at 0.5 (12.5 ×) |
| SSIM mask | **passes** | 0.0067 / 0.0069 | 0.0072 | 0.92 | - | none |
| SyncNet visual dist | passes with a stated bias | 1.02 / 0.970 | 1.12 | 0.91 | 1.06 (1.05 ×) | blur 4.84 at σ 4 (4.8 ×) |

**Verdicts that differ from the test clip.** Two metrics pass here that failed the freeze there (criterion 1):
- **FAN's closures.**
  - Here they read 1, 0.71, 0.63, 0.51 and 0.30 over freeze periods 1 to 10, a steady fall, against a floor of 0.29.
  - The driver has 76 frames sealed by FAN's threshold here, against 16 on the test clip, so one frame is 0.013 of the recall, not 0.06.
  - Its floor is still about 6 times MediaPipe's: 0.29 against 0.045, from 252 sealed frames.
- **EX-21's spread ratio.**
  - Here it reads 1, 0.994, 0.988, 0.992 and 0.980 under the freeze. Its one upward step, +0.004, is within its floor of 0.0074.
  - On the test clip the step was +0.012 against 0.0076.
  - It passes here as EX-21's criterion was written; on the test clip it passed only under EX-21's amendment.

**Verdicts that agree with the test clip.**
- The blendshape spread fails the warp again: 1.79, 1.21, 1.02, 1 and 1.06 at factors 0.5 to 1.15.
- EX-21's opening ratio fails its calibration, as in EX-21. At factors 0.5, 0.7 and 0.85, FAN reads 0.158, 0.416 and 0.699, and MediaPipe 0.301, 0.579 and 0.782.
- Both lags read 0, 1, 2 and 4 frames exactly.
- The lip ΔE follows the colour shift within ±15%: 1.09, 2.07, 3.95 and 7.87 at ΔE 1, 2, 4 and 8.
- **Biases.** They fall in the same groups. Of the metric-and-change pairs, 116 are biases on both clips.
  - Five are biases only here, all 1.4-2.7 × the floor: JPEG on both peak ratios, the colour shift on MediaPipe's velocity spread and on EX-21's spread ratio, and the lag on the teeth ratio.
  - Two are biases only on the test clip: the colour shift on MediaPipe's w/h spread (1.6 ×), and the audio delay on Sync-C (3.1 ×).
- **Of the six expectations that were wrong on the test clip, five are wrong here too.** The second, FAN's closures falling under the freeze, holds here (above). The first, the blendshape spread under the warp, is above; the other four:
  - Warp 0.5 narrows the width: MediaPipe's width spread 0.847, FAN's width r 0.826.
  - At warp 0.5, the teeth ratio reads 0.88 and the cavity ratio 0.72.
  - The lip ΔE reads 1.55 at warp 0.5, 1.06 at freeze 10 and 1.29 at lag 4, with no colour change.
  - At a lag of 4 frames: the area spread 0.935, the velocity spread 0.920, the peak ratio 0.965 and the blendshape spread 1.05.
- The velocity r under the lag again shows no steady fall (no expectation was set): 0.28, −0.16 and −0.04 at 1, 2 and 4 frames.

**Floors against the test clip's.**
- On both clips, 46 of the 49 floors come from the bootstrap. The offset and the two lags take their one-frame resolution.
- A bootstrap floor should narrow with the clip's length, by about √(698/1485) = 0.69. Against the test clip's floors, the ratio has a median of 0.89 and ranges from 0.32 to 1.68. How much a metric varies within the clip matters as much as the clip's length.
- 13 floors differ from the test clip's by more than 1.5 times either way:
  - 12 are smaller here, from 0.32 to 0.63 times:
    - the cavity ratio (0.32 ×), the teeth ratio (0.39 ×), FAN's velocity spread (0.45 ×), MediaPipe's area ratio (0.47 ×), MediaPipe's peak ratio (0.52 ×) and the flicker ratio (0.53 ×);
    - MediaPipe's velocity spread and the cavity r (0.55 ×), FAN's closures (0.58 ×), Sync-C and MediaPipe's area spread (0.62 ×), and LPIPS (0.63 ×).
  - One is larger: MediaPipe's width spread, at 1.68 times (0.0029 → 0.0048).
- Five more are 1.24-1.37 times larger here: the width spread, MediaPipe's closures, the area ratio, the blendshape spread and MediaPipe's width r.
- On the first 250 frames the floors are 0.8 to 3.2 times this clip's full-clip floors, with a median of 1.21 (the test clip: 0.6 to 3.2). FAN's closures read a floor of 0 there.

**For DA-03's pick.**
- Take each tie from this clip's floor (the tie-threshold column). The test clip's floors would make ties too wide on the metrics whose floors are smaller here, and too narrow on MediaPipe's width spread.
- Two verdicts depend on the clip: FAN's closures and EX-21's spread ratio pass here and fail on the test clip.
- **Decided by Oliver (2026-12-10):** the pick counts only the metrics that pass on both clips, with the amendments.
  - EX-21's spread ratio counts. Under the freeze it barely moves on either clip, and it passes on the test clip under EX-21's amendment.
  - FAN's closures do not count.
  - The ties use this clip's floors.

### Figures

In `output/evaluation/ex23/figures/` (gitignored), drawn by `validity-figures` from the test clip's run. The same figures for the selection clip are in `output/evaluation/ex23-select/figures/`.

**`calibration_mouth.png`:** the new metrics against their own changes and their main confounds. Look at:
- the warp's blendshape spread, which rises on both sides of 1.0;
- the freeze's lip ΔE, which rises to 1.0 with no colour change;
- the lag panel, where the lag metric lies on the line y = k.

**`cross_sensitivity_shape.png`, `cross_sensitivity_motion.png` and `cross_sensitivity_appearance.png`:** each new metric's largest movement under each change, over its floor. Look at:
- the blur and JPEG rows, which are blue across the shape metrics;
- the warp row of the appearance panel: teeth and cavity, 19-312 ×.

**`calibration.png`, `cross_sensitivity.png` and `noise_floor.png`:** EX-21's figures, for EX-21's metrics, from this run.

**`contact_warp.png`, `contact_colour.png`, `contact_blur.png`, `contact_jpeg.png`, `contact_freeze.png` and `contact_lag.png`:** three frames per change.
- `contact_lag.png` shows the lag's composites. At 4 frames the half-open frame shows a wide-open mouth from 4 frames earlier, seated in the frame's own face.

## The pick

Recorded in DA-03 and set by Oliver before any pick.
- The metrics fall into four families: shape, motion, appearance and leakage.
- Checkpoints are ranked on each metric that passes EX-21's criteria, with ties within the metric's floor.
- A family's score is its metrics' mean rank.
- The pick is the best mean of the four families' scores.
- Sync-C, Sync-D and the image metrics are reported beside it.

## The trainer's sync check

Decided by Oliver (2026-12-09). The trainer's per-epoch check (`evaluation/validation.py`, about 46 s of a 5 min 50 s epoch for the live and EMA models) gains the readings that cost nothing there: FAN's shape and motion metrics (width, width over height, area, velocity, lag, peaks, closures), read from the FAN landmarks it already takes, and SyncNet's visual distance, from the embeddings it already computes. The blendshapes, the teeth, the cavity and the lip colour need MediaPipe on another 1,000 frames per epoch, about 20-30 s; they stay in the scoring after training. Added once EX-18's arms are all launched, so that every arm of the sweep logs the same numbers.

## Out of scope

- Changing the existing metrics.
- Audio-driven evaluation (Stage 2).
- A learned "realism" judge.

## Done when

- [x] The first batch is in the harness, with unit tests, in the `stage1` JSON and in the validity runner.
- [x] Their expectations are written here before the matrix runs; then their verdicts and floors, on `obama_bench_test` (on the selection clip too, once DA-03 is done). Both done (Results): `obama_bench_test` at commit `74c3589`, the selection clip at `dd4c2e5`.
- [x] The cross-driven videos the score jobs saved (`stage1_cross.mkv`: EX-02's two `best`, EX-22's `best`, `best_sync` and `ema_best_sync` of both seeds) are scored with them by `evaluation video`, as a check that they separate EX-02's landmark mask from the fixed mask in the direction the eye sees. EX-02's checkpoints are deleted; its videos are kept.
- [x] The pick's rule is set in DA-03 (2026-12-09).
- [x] The constants set on `obama_bench_test` (the teeth and cavity bounds, the blendshape cutoff) are checked on DA-03's selection clip, once it lands. They hold (Results).
- [x] The trainer's sync check logs the free readings above, after EX-18's arms are all launched: commit `e032267`.
