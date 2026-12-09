# EX-23: The mouth against the driver's, by more than its opening

| | |
|---|---|
| **Type** | Experiment (measurement: new harness metrics, validated on known changes; no model) |
| **Category** | Measurement and baselines |
| **Source** | Oliver (2026-12-09): the fixed-mask checkpoints cannot be ranked by eye, so the pick relies on metrics against the driver's mouth; "the more metrics the better" |
| **Depends on** | [EX-01](../EX-01-an-evaluation-harness/README.md) (the harness), [EX-21](../EX-21-do-the-metrics-measure-what-they-claim/README.md) (the validity runner, its changes and its criteria) |
| **Related** | [DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md) (the selection clip and the rule that picks on it), [EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md) and [EX-18](../EX-18-self-reconstruction-against-cross-reconstruction/README.md) (the checkpoints to pick among) |
| **Estimate** | 2 days, and a few hours of scoring |
| **Status** | Open (2026-12-09) |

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

## The pick

Recorded in DA-03 and set by Oliver before any pick.
- The metrics fall into four families: shape, motion, appearance and leakage.
- Checkpoints are ranked on each metric that passes EX-21's criteria, with ties within the metric's floor.
- A family's score is its metrics' mean rank.
- The pick is the best mean of the four families' scores.
- Sync-C, Sync-D and the image metrics are reported beside it.

## Out of scope

- Changing the existing metrics.
- Audio-driven evaluation (Stage 2).
- A learned "realism" judge.

## Done when

- [ ] The first batch is in the harness, with unit tests, in the `stage1` JSON and in the validity runner.
- [ ] Their expectations are written here before the matrix runs; then their verdicts and floors, on `obama_bench_test` (on the selection clip too, once DA-03 is done).
- [ ] The cross-driven videos the score jobs saved (`stage1_cross.mkv`: EX-02's two `best`, EX-22's `best`, `best_sync` and `ema_best_sync` of both seeds) are scored with them by `evaluation video`, as a check that they separate EX-02's landmark mask from the fixed mask in the direction the eye sees. EX-02's checkpoints are deleted; its videos are kept.
- [ ] The pick's rule is set in DA-03.
