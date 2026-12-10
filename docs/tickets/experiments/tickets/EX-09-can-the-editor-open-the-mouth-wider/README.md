# EX-09: Can the editor open the mouth wider? A gain on the mouth blendshapes, and the mask at full jaw-open

| | |
|---|---|
| **Type** | Experiment (diagnostic; inference only, plus counting frames) |
| **Category** | Lips representation and expressiveness |
| **Source** | [LANDSCAPE.md](../../../research/LANDSCAPE.md) §7.2 items 6 and 7 (Audio2Face-3D's mouth-gain controls; MuseTalk's `bbox_shift`); [AUDIT.md](../../../research/AUDIT.md) §3 E7 and E9 |
| **Depends on** | [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) |
| **Related** | [EX-08](../EX-08-z-lips-as-in-v3/README.md) |
| **Estimate** | 1 day |
| **Status** | In progress (2026-12-10): seed 43 measured, the editor renders the driver's full range when z_lips is widened; seed 42 and a visual check follow |

## Motivation

A muted mouth has two very different explanations: the editor **cannot** render a wider mouth (it never learned to, or the crop and mask leave no room), or it **can** but is never asked to (z_lips arrives too small). A cheap test tells them apart: push the mouth channels past their usual range and see whether the output follows. The answer decides whether to fix the editor or the signal that drives it.

The crop may also limit opening. The audit found the mouth mask touching the bottom edge of the 256 crop on all six test faces, so a wide jaw opening pushes the chin out of the crop, and training frames with large openings are clipped ([AUDIT.md](../../../research/AUDIT.md) §3 E9). MuseTalk's `bbox_shift`, which moves the mask's upper edge, directly changes how far its mouth opens.

**Example.** Audio2Face-3D exposes `lowerFaceStrength`, `lipOpenOffset` and per-blendshape multipliers for exactly this. If multiplying `jawOpen` by 1.5 opens our output's mouth 1.5× wider, the editor is fine and the signal is the problem.

## What to try

1. On the EX-02 Stage 1 checkpoint, driven by held-out frames: multiply the jaw and mouth blendshapes (`jawOpen`, `mouthFunnel`, `mouthPucker`, `mouthStretch*`, `mouthLowerDown*`, `mouthUpperUp*`) by 1.0, 1.25, 1.5 and 2.0, and add the same gain in z_lips space for comparison. The blendshape MLP's `LayerNorm` may cancel a uniform gain (EX-08), so also try a gain on `jawOpen` alone.
2. On the character data: count the frames where any jaw contour landmark lies below y = 250 of the 256 crop (the audit's test), and look at the mouth mask on the widest-open frames.
3. If the crop clips the jaw: re-run preprocessing with more margin below the chin (a smaller face scale in the alignment) and compare mouth opening on the widest frames.

## How to measure

EX-01's mouth-opening ratio for each gain, against the gain; visual artefacts at high gain; the share of frames with a clipped jaw.

## Out of scope

- Shipping a gain as a product setting (that would follow if it works).

## Done when

- [ ] The mouth-opening response to the gain is recorded: does the output follow it, and up to what gain?
- [ ] The share of clipped-jaw frames is known, and whether more margin changes the widest openings.
- [ ] A conclusion: is the muting in the editor, in the signal, or in the crop?

## Progress

### 2026-12-10: the tool, the crop, and the gains on seed 43

**The tool** (`315afff`):
- The sync check's command (`scripts/evaluation/validation.py`) takes `--gain-target` and `--gains`. It builds once, scores the edit without a gain, then each target at each gain.
- For each gain it records how far the gain gets into the lips encoder's two terms and the output's opening over the ungained edit's. `--save-dir` writes each edit's videos.
- `scripts/evaluation/crop_margin.py` counts step 2.

**The checkpoint** is EX-22's fixed-mask Stage 1, `*_best.pt` (EX-22's headline rule). The fixed mask is the default since EX-22, and EX-02's checkpoints, which this ticket names, use the landmark mask, whose runs are closed. The clip is all 698 frames of `obama_bench_test`, with `obama_bench_train`'s pool as the reference, as in the trainer's sync check.

**Where a gain can enter.** The lips encoder sums two terms: z_lips = z_main + z_add (`scripts/models/flashlips_encoder.py`).
- **z_main** comes from the blendshapes through an MLP that ends in a LayerNorm. Every z_main therefore has the same mean and spread over its channels before the LayerNorm's own scale and shift. A blendshape gain can turn z_main, not lengthen it.
- **z_add** comes from the mouth crop, which a blendshape gain does not touch.
- **The z_lips gain** is z̄ + g(z − z̄), with z̄ the mean z_lips over the driver's frames. It widens the motion and leaves the average mouth where it is. A gain on the raw vector would also move the average mouth's code where training never put one.
- **The blendshape gains are not clipped.** At ×2 on the mouth channels, 24.5% of frames have a channel past its maximum on the training frames, and 10% past MediaPipe's scale of 1. At ×2 on jawOpen, the figures are 10% and 0%.

**Step 1, seed 43.** Job `ex09-gain-s43` on Trainer-1, from `315afff`, 15 min. "Spread" is the output's spread of mouth opening over the driver's, "opening" its mean over the driver's. The ground truth reads self Sync-C 8.36.

| Gain | z_lips spread (× ungained) | Self Sync-C | Self spread | Cross Sync-C | Cross opening | Cross spread | Cross peaks | r | r with edited frame |
|---|---|---|---|---|---|---|---|---|---|
| none | 1 | 8.04 | 0.967 | 6.60 | 0.903 | 0.787 | 0.839 | 0.880 | 0.159 |
| mouth ×1.25 | 1.040 | 7.96 | 1.008 | 6.69 | 0.951 | 0.833 | 0.873 | 0.876 | 0.167 |
| mouth ×1.5 | 1.071 | 7.88 | 1.045 | 6.72 | 0.997 | 0.876 | 0.904 | 0.873 | 0.188 |
| mouth ×2 | 1.112 | 7.65 | 1.100 | 6.60 | 1.067 | 0.942 | 0.964 | 0.861 | 0.201 |
| jawOpen ×1.25 | 1.011 | 8.01 | 0.990 | 6.63 | 0.936 | 0.817 | 0.859 | 0.879 | 0.165 |
| jawOpen ×1.5 | 1.020 | 7.96 | 1.017 | 6.72 | 0.964 | 0.842 | 0.886 | 0.880 | 0.168 |
| jawOpen ×2 | 1.035 | 7.91 | 1.052 | 6.68 | 1.020 | 0.891 | 0.924 | 0.875 | 0.194 |
| z_lips ×1.25 | 1.25 | 8.11 | 1.024 | 6.84 | 0.905 | 0.860 | 0.871 | 0.890 | 0.135 |
| z_lips ×1.5 | 1.5 | 8.14 | 1.068 | 7.02 | 0.904 | 0.918 | 0.885 | 0.893 | 0.120 |
| z_lips ×2 | 2 | 8.10 | 1.137 | 7.18 | 0.904 | 0.997 | 0.937 | 0.898 | 0.107 |

- **The editor can render the driver's full range.** With z_lips moved twice as far from its mean, the cross-driven mouth's spread rises from 0.79 to 1.00 of the driver's, and its peaks from 0.84 to 0.94; its mean opening stays at 0.90. Every cross-driven reading improves with it:
  - Sync-C rises from 6.60 to 7.18;
  - r with the driver rises from 0.880 to 0.898;
  - r with the edited frame falls from 0.159 to 0.107.

  The muted cross-driven mouth is therefore not a limit of what the editor can render. Whether ×2 adds artefacts is for the visual check.
- **The editor's response to z_lips is compressed.** Doubling z_lips' spread widens the output's by 1.27 cross-driven and 1.18 self-driven. Without a gain, the self-driven output has 0.97 of the driver's range and the cross-driven 0.79. Self-driven, the edited frame's own face moves with the driver, and cross-driven it does not, so the gap is consistent with z_lips alone carrying too little of the motion. A stronger z_lips also follows the edited frame less.
- **The blendshape gains are a poor handle.** As the LayerNorm predicts, they reach z_lips weakly: ×2 on the nine mouth channels widens z_lips' spread by 1.11, and ×2 on jawOpen by 1.035. They widen the output's motion too (cross spread 0.94 at mouth ×2), but they also:
  - raise the mean opening, from 0.90 to 1.07;
  - make the output follow the driver less (r 0.880 to 0.861) and the edited frame more (0.159 to 0.201);
  - leave Sync-C no better: cross-driven 6.60 to 6.60, self-driven 8.04 to 7.65.

**Step 2: the jaw and lips against the 256 crop.** The jaw points are the chin points the mouth mask is drawn from. They are predicted on the source frame and moved into crop coordinates, so rows past 256 are real positions.

| Clip | Frames | Jaw below row 250 / below the crop | Lowest jaw row p5 / p50 / max | Lowest lip row p50 / p95 / max |
|---|---|---|---|---|
| `obama_bench_train` | 7104 | 100% / 100% | 265.1 / 273.4 / 314.2 | 217.2 / 225.4 / 252.4 |
| `obama_bench_test` | 706 | 100% / 100% | 268.2 / 273.5 / 302.9 | 217.5 / 226.4 / 239.4 |
| `obama_bench_select` | 1488 | 100% / 100% | 266.1 / 274.5 / 293.1 | 217.6 / 225.3 / 236.5 |

- **The audit's test is saturated.** The chin lies below the crop on every frame of all three clips, so "jaw below row 250" says nothing about wide openings.
- **The lips stay in the crop.** The lower lip passes row 250 on 3 of the 7104 training frames, and never leaves the crop. On the test clip it stays at least 16 px above the edge.
- **The jaw moves with the opening.** Over the frames, the chin's row correlates 0.66 to 0.75 with the gap between the lips.
- **Step 3 is not run.** More margin below the chin would put the chin back into the crop. But the editor already renders the full range from this crop (step 1), and new margins would change every latent of the character.

**So far, the muting is in the signal: the editor and the crop leave room.** This rests on one seed and on readings, not yet on a look at the output.
- **Seed 42.** Its `*_best.pt` pair is on Trainer-2. It gets the same sweep there once EX-19's 0.5 arm ends.
- **The visual check.** These four videos of seed 43 are fetched: `output/ec2/trainer-1/ex09-gain-s43-videos/output/visual_editor_best_pool_{ungained_cross,z_lips_x2_cross,z_lips_x2_self,mouth_x2_cross}.mkv`.
- **If both hold,** the levers are on z_lips:
  - a gain at inference, a product setting outside this ticket;
  - training that makes the editor rely on z_lips more: EX-19's cross samples, EX-08's z_lips and EX-11's sync loss.

  Stage 2 drives the editor with z_lips predicted from audio, whose spread may be smaller still. The same gain measured there belongs with Stage 2.

### 2026-12-10: seed 42, and the visual check

**Seed 42.** Its fixed-mask `*_best.pt` pair (`ex22-stage1-fixed`), the same sweep: job `ex09-gain-s42` on Trainer-2, from `315afff`, 13 min. The ground truth reads self Sync-C 8.36.

| Gain | z_lips spread (× ungained) | Self Sync-C | Self spread | Cross Sync-C | Cross opening | Cross spread | Cross peaks | r | r with edited frame |
|---|---|---|---|---|---|---|---|---|---|
| none | 1 | 8.14 | 0.978 | 6.48 | 0.941 | 0.784 | 0.875 | 0.891 | 0.161 |
| mouth ×1.25 | 1.033 | 8.09 | 1.024 | 6.58 | 0.990 | 0.828 | 0.916 | 0.890 | 0.170 |
| mouth ×1.5 | 1.058 | 7.99 | 1.059 | 6.61 | 1.025 | 0.854 | 0.925 | 0.889 | 0.174 |
| mouth ×2 | 1.092 | 7.78 | 1.094 | 6.43 | 1.086 | 0.894 | 0.964 | 0.878 | 0.191 |
| jawOpen ×1.25 | 1.010 | 8.13 | 1.008 | 6.53 | 0.975 | 0.815 | 0.901 | 0.891 | 0.161 |
| jawOpen ×1.5 | 1.019 | 8.07 | 1.028 | 6.51 | 1.004 | 0.837 | 0.918 | 0.891 | 0.164 |
| jawOpen ×2 | 1.032 | 7.95 | 1.061 | 6.48 | 1.048 | 0.869 | 0.954 | 0.887 | 0.164 |
| z_lips ×1.25 | 1.25 | 8.22 | 1.038 | 6.76 | 0.947 | 0.860 | 0.893 | 0.900 | 0.157 |
| z_lips ×1.5 | 1.5 | 8.27 | 1.077 | 6.97 | 0.949 | 0.904 | 0.926 | 0.905 | 0.146 |
| z_lips ×2 | 2 | 8.27 | 1.130 | 7.22 | 0.951 | 0.960 | 0.949 | 0.908 | 0.127 |

**Seed 42 agrees with seed 43 on every finding.**
- **z_lips ×2.** The cross-driven spread rises from 0.78 to 0.96 of the driver's (seed 43: 0.79 to 1.00) and Sync-C from 6.48 to 7.22 (6.60 to 7.18). The mean opening stays (0.94 to 0.95). r with the driver rises and r with the edited frame falls.
- **The blendshape gains.**
  - They raise the mean opening past the driver's: 1.09 at mouth ×2.
  - They leave Sync-C no better (6.43), and they follow the edited frame more (0.191).
- **Self-driven.** z_lips ×2 overshoots the clip's own range (spread 1.13, seed 43: 1.14), while self Sync-C stays at the ground truth's level (8.27 against 8.36).

**The visual check.**
- **The first comparison** put the four seed-43 videos in a 2×2 grid: `output/ec2/trainer-1/ex09-grid/output/ex09_gain_s43_2x2.mp4`.
- **Oliver's first reading:** B (z_lips ×2) moves more than A (ungained), C (mouth ×2) moves most, and D (z_lips ×2, self-driven) looks out of sync.
- **That grid has a flaw.** It carries the cross-driven panels' audio, which is the clip 349 frames later, so D played against another moment's speech. D's own Sync-C is 8.10 (seed 43).
- **The second comparison** shows each output beside the mouth it follows, with that driver's audio. It was built on the laptop by a script in the session scratchpad, which checks every panel against the clip on the top of the crop:
  - `ex09_gain_s43_cross_with_driver.mp4`: the driver, A, B and C;
  - `ex09_gain_s43_self_with_original.mp4`: the clip's own frame and D.

  Both are in the same folder.
- **The readings to compare with.**
  - C's mean opening is above the driver's (1.07 and 1.09 over the two seeds), so it looks the most open.
  - B keeps the driver's mean opening, about 0.90 to 0.95 of it, and widens only the motion.
  - Neither exceeds the driver's range cross-driven (spread 0.94 to 1.00).

  Whether B or C looks exaggerated next to the driver is Oliver's call on the second comparison.
- **Oliver's reading of the second comparison (2026-12-10).**
  - B and C look about equivalent.
  - On several frames C matches the driver where B is smaller, so C looks slightly better. With one seed's videos that is within the margin.
  - Neither path is discarded.

  B's smaller frames agree with its readings. B keeps the ungained edit's average mouth, which is 0.90 to 0.95 of the driver's, and widens only the motion around it. C multiplies the coefficients themselves, rest pose included, so it also raises the average opening.

**Does z_lips ×2 change colour?** z_lips may carry some appearance as well as shape, and a gain amplifies whatever it carries. The four seed-43 videos were scored by EX-01's `video` command: job `ex09-colour-s43` on Trainer-3, from `315afff`, 16 min, all 698 frames of `obama_bench_test`. The cross-driven videos were scored with `--shifted-driver`. The test clip's floors are from EX-23.

| Video | Lip ΔE (floor 0.117) | Lip shift L\*, a\*, b\* | Seam ΔE inside (floor 0.020) | Seam ΔE outside (floor 0.019) | Teeth ratio | Cavity ratio |
|---|---|---|---|---|---|---|
| A ungained, cross | 1.71 | 0.03, −0.52, 0.97 | 1.23 | 1.28 | 0.66 | 0.79 |
| B z_lips ×2, cross | 1.90 | 0.23, −0.36, 1.09 | 1.28 | 1.28 | 0.73 | 0.68 |
| C mouth ×2, cross | 1.67 | 0.04, −0.47, 0.88 | 1.29 | 1.31 | 1.00 | 0.74 |
| D z_lips ×2, self | 1.44 | 0.00, −0.43, 0.79 | 1.16 | 1.22 | 0.91 | 0.76 |

- **The colour change is small.**
  - B's lips move by +0.20 L\*, +0.16 a\* and +0.12 b\* against A's, about 0.3 ΔE in all. A just-noticeable colour difference is about 1 to 2 ΔE.
  - The seam moves by 0.06 inside the mask's edge, as C's does, and not at all outside it.
  - The slightly redder skin seen in one frame of B does not hold over the clip, as Oliver's viewing suggested.
- **The unsigned lip ΔE rises with B's motion (1.71 to 1.90).** As EX-23's reading rule says, it follows the lips' shape, which here moves more. The signed shift is the colour reading.
- **B and C show more teeth than A, and less dark cavity,** as wider openings do.

**Decided (Oliver, 2026-12-10).**
- **Every training fix gets this sweep as a test.** A model that renders the driver's full range needs no gain, so a fix that works moves the best gain toward 1.
- **If a gain is still needed, it is set per model.** A tool calibrates it on the selection clip, for example the gain that brings the cross-driven spread to 1. It stays an inference setting, not baked into Stage 2's targets, so it remains adjustable. Expressiveness will rarely land at exactly 1, so such a tool is likely to be built.

**What separates the two in use.** Stage 2 predicts z_lips from audio (`AudioToLipsPredictor`), with no blendshapes along the way. So in the audio-driven product only a z_lips gain applies. A blendshape gain applies only where a driving video supplies blendshapes. A z_lips gain about the mean also needs that mean: the clip's, as here, or a fixed one per character.
