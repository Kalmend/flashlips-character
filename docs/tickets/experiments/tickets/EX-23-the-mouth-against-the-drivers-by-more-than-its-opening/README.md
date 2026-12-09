# EX-23: The mouth against the driver's, by more than its opening

| | |
|---|---|
| **Type** | Experiment (measurement: new harness metrics, validated on known changes; no model) |
| **Category** | Measurement and baselines |
| **Source** | Oliver (2026-12-09): the fixed-mask checkpoints cannot be ranked by eye, so the pick relies on metrics against the driver's mouth; "the more metrics the better" |
| **Depends on** | [EX-01](../EX-01-an-evaluation-harness/README.md) (the harness), [EX-21](../EX-21-do-the-metrics-measure-what-they-claim/README.md) (the validity runner, its changes and its criteria) |
| **Related** | [DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md) (the selection clip and the rule that picks on it), [EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md) and [EX-18](../EX-18-self-reconstruction-against-cross-reconstruction/README.md) (the checkpoints to pick among) |
| **Estimate** | 2 days, and a few hours of scoring |
| **Status** | In progress (2026-12-09): the first batch is in the harness and its expectations are written (below); the validity matrix is next |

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
- [ ] Their expectations are written here before the matrix runs; then their verdicts and floors, on `obama_bench_test` (on the selection clip too, once DA-03 is done).
- [ ] The cross-driven videos the score jobs saved (`stage1_cross.mkv`: EX-02's two `best`, EX-22's `best`, `best_sync` and `ema_best_sync` of both seeds) are scored with them by `evaluation video`, as a check that they separate EX-02's landmark mask from the fixed mask in the direction the eye sees. EX-02's checkpoints are deleted; its videos are kept.
- [x] The pick's rule is set in DA-03 (2026-12-09).
- [ ] The constants set on `obama_bench_test` (the teeth and cavity bounds, the blendshape cutoff) are checked on DA-03's selection clip, once it lands.
- [ ] The trainer's sync check logs the free readings above, after EX-18's arms are all launched.
