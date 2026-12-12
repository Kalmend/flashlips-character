# RS-06: The hole's shape: the published half-moons, where they sit, and what the evidence says

| | |
|---|---|
| **Type** | Research (the input for [EX-28](../../../experiments/tickets/EX-28-the-hole-s-shape/README.md)) |
| **Depends on** | |
| **Related** | [EX-28](../../../experiments/tickets/EX-28-the-hole-s-shape/README.md) (the hole's shape, parked), [EX-25](../../../experiments/tickets/EX-25-a-larger-hole/README.md) (the larger holes: Raised hole, arm D), [EX-22](../../../experiments/tickets/EX-22-the-mask-must-not-tell-the-mouth/README.md) (the fixed mask), [EX-24](../../../experiments/tickets/EX-24-an-alignment-that-ignores-the-mouth/README.md) (the alignment), [EX-09](../../../experiments/tickets/EX-09-can-the-editor-open-the-mouth-wider/README.md) (the chin below the crop), [COHESION.md](../../COHESION.md) §2-3 (RS-05: about 20 editors' masks and their defences against the leak) |
| **Baseline** | `dev` @ `17413ac` |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-12), Opus subagent. LatentSync trains and runs with one mask, a notched shape that covers the cheeks up to the nose's middle; the half-moon Oliver sent is a different file that no config loads. No paper compares shapes at the same area. In our crop the chin is below the bottom edge in every frame, so a jaw-containing half-moon turns into arm D's rectangle |

## Motivation

Oliver (2026-12-12): "Surely there is research on the best mask shape to use? I have seen a lot of half-moon shaped ones: flat top, then a half circle downwards. LatentSync uses a mask like that. I'm guessing it covers the entire lower half of the face, and it's circular so as not to include the background as much. How it anchors I'm not sure ... Our current mask seems to be almost the opposite: it's curved at the top, except the rectangle experiment. I suspect the rectangle will work similarly with our particular video."

**Example.** The mask Oliver sent is 256 × 256: a half disc covering 19.3% of the crop, rows 128-217 (50-85% of the height), columns 39-217. [COHESION.md](../../COHESION.md) §2 records LatentSync 1.6's mask as 40.7% of its crop, rows 37-95%. Both readings are right; they are two different files (§1).

## What is asked

1. LatentSync exactly: every mask file in each version (1.0, 1.5, 1.6); which one training and inference load; how the crop is anchored.
2. The same, briefly, for the other fixed-mask editors.
3. The evidence on shape and size: ablations that compare masks, with their numbers.
4. The published holes mapped into our 256 × 256 crop, as far as the alignment templates make the mapping reliable.
5. Oliver's three hypotheses:
   - (a) the half-moon covers the lower face and its curve avoids the background;
   - (b) our hole is "the opposite";
   - (c) the rectangle (arm D) will work like a half-moon on our footage.
6. What EX-28 should test, and what in arm D's result would support or weaken carrying it over to a half-moon. (Scope set by Oliver, 2026-12-12: no further mask runs now. Arm D stands in for a half-moon until EX-28 runs after the full pipeline.)

## Out of scope

Training, changing code, downloading weights.

## How to read this

- **V**: verified in the source on 2026-12-12 (code at the commit linked, the paper's figure or table, or computed here from the repo's data). **I**: inferred; the basis is given. **?**: not found or not published.
- The LatentSync facts (§1, §2) and the load-bearing ablation rows were read for this ticket: LatentSync's Fig. 2, KeySync's Table 4, FastTalk's Table 3 and MuseTalk's `BBOX_SHIFT.md`. The other editors' rows (§3) and the remaining ablations (§4) come from two reading passes over the repos and papers, with the links they give.
- **"Our crop"** is the 256 × 256 crop of `FaceExtractor`. It is a five-point similarity onto a fixed template: the eye centres at row 90, the nose tip at row 141, the mouth corners at row 192 (`scripts/preprocessing/face_extraction.py:49-55`). Rows count from the top.
- **"The test clip"** is `obama_bench_test` (706 frames). Its widest opening is frame 505 (`jawOpen` 0.49).

## What was found

### 1. LatentSync has four mask files and uses one

All four files are 256 × 256, black = blanked. The model input is `pixel_values * mask` ([image_processor.py#L73-L80](https://github.com/bytedance/LatentSync/blob/a229c39/latentsync/utils/image_processor.py#L73-L80)), after the PNG is resized to the model's resolution ([#L26-L31](https://github.com/bytedance/LatentSync/blob/a229c39/latentsync/utils/image_processor.py#L26-L31)). V

| File | Share of LatentSync's crop | Rows (of 256) | Top edge | In the repo since | Loaded by | Paper Fig. 2 panel | Sync conf. without / with SyncNet loss |
|---|---|---|---|---|---|---|---|
| `mask3.png` | 19.3% | 128-217 | flat, at the base of the nose | 1.5 ([75a4a17](https://github.com/bytedance/LatentSync/tree/75a4a17/latentsync/utils)) | nothing | (a), the smallest | 2.5 / 8.3 |
| `mask2.png` | 33.8% | 128-242 | flat, at the base of the nose; jaw-wide | 1.5 | nothing | (b) | 4.3 / 8.6 |
| **`mask.png`** | **40.7%** | **95-242** | at row 95 over the cheeks; a notch (columns 78-177, rows 95-127) leaves the nose visible down to row 128 | 1.0 ([bf00e09](https://github.com/bytedance/LatentSync/tree/bf00e09/latentsync/utils)), unchanged (blob `eb8fdd1f`) | **every version's training and inference** | (c) | 4.6 / 8.9 |
| `mask4.png` | 58.4% | 60-242 | flat, just under the eyes | 1.5 | nothing | (d), the largest | 6.7 / 9.1 |

- **The mask Oliver sent is `mask3.png`, pixel for pixel** (0 of 65,536 pixels differ). V
- **`mask.png` is the one LatentSync uses.** V
  - 1.0: the path is hard-coded ([image_processor.py#L31-L36 @ 992ed80](https://github.com/bytedance/LatentSync/blob/992ed80/latentsync/utils/image_processor.py#L31-L36), dataset [#L52](https://github.com/bytedance/LatentSync/blob/992ed80/latentsync/data/unet_dataset.py#L52)).
  - 1.5 and 1.6: every U-Net config sets `mask_image_path: latentsync/utils/mask.png`. That is all five at 1.6 ([stage2_512.yaml#L15](https://github.com/bytedance/LatentSync/blob/a229c39/configs/unet/stage2_512.yaml#L15), the inference default; [stage1_512.yaml#L15](https://github.com/bytedance/LatentSync/blob/a229c39/configs/unet/stage1_512.yaml#L15), the config `train_unet.sh` trains with).
  - The training dataset ([unet_dataset.py#L50](https://github.com/bytedance/LatentSync/blob/a229c39/latentsync/data/unet_dataset.py#L50)) and the inference pipeline ([lipsync_pipeline.py#L327-L341](https://github.com/bytedance/LatentSync/blob/a229c39/latentsync/pipelines/lipsync_pipeline.py#L327-L341)) read that setting.
- **No code or config names `mask2`, `mask3` or `mask4`.** Every `.py`, `.yaml` and `.sh` file of the 1.5 release (`75a4a17`) and of the 1.6 head (`a229c39`) was searched. V
- **The four files match the four masks of the paper's Fig. 2** ([arXiv 2412.09262v2](https://arxiv.org/html/2412.09262v2), 13 March 2025, the Introduction). The figure's sync numbers are in the table. V for the numbers; I for the match (the shapes and their order agree).
  - Caption: "The shortcut learning problem in the lip-sync task." V
  - The figure reports sync confidence only. It names no dataset and gives no image-quality or leak metric. V
- **The rationale.**
  - §3.1: "The position and shape of the mask are fixed", because "moving landmarks also provide cues about lip movements". V
  - §5.2 gives the only reason for the round bottom: "it hardly shows generated box due to the smooth shape of fixed mask". V
- **1.6 changed only the data.** Its changelog says the code and training strategy are 1.5's; only the training videos are 512 × 512 ([changelog_v1.6.md](https://github.com/bytedance/LatentSync/blob/a229c39/docs/changelog_v1.6.md)). V

**So the half-moon is the smallest mask of LatentSync's own ablation.** It has the worst sync (2.5 without the SyncNet loss), and LatentSync never trained on it. The mask LatentSync uses is `mask.png`: the cheeks covered up to the nose's middle, the nose left visible, a round bottom.

### 2. How LatentSync anchors the crop

- **Three points: the two eyebrows and the nose. No mouth point.** V
  - **1.6** fits InsightFace's 106-point landmarks, the same model as ours ([image_processor.py#L54-L71](https://github.com/bytedance/LatentSync/blob/a229c39/latentsync/utils/image_processor.py#L54-L71), [face_detector.py](https://github.com/bytedance/LatentSync/blob/a229c39/latentsync/utils/face_detector.py), detector at 512):
    - left brow: the mean of points 43, 48, 49, 51 and 50;
    - right brow: the mean of points 101-105;
    - nose: the mean of points 74, 77, 83 and 86 (lower ridge, wings, tip).
  - **1.0 and 1.5** fit face_alignment's 68 points: the means of 17-21, 22-26 and 27-35 (the whole nose, bridge included) ([image_processor.py#L118-L143 @ 75a4a17](https://github.com/bytedance/LatentSync/blob/75a4a17/latentsync/utils/image_processor.py#L118-L143)). Before the fit, the landmarks are smoothed over time (`laplacianSmooth`, α 0.3, [affine_transform.py#L118-L144 @ 75a4a17](https://github.com/bytedance/LatentSync/blob/75a4a17/latentsync/utils/affine_transform.py#L118-L144)).
  - **The switch to InsightFace** came after 1.5. It was a merged community change ([354310f](https://github.com/bytedance/LatentSync/commit/354310f), 2025-04-11). The file has its current form since [36ca2a3](https://github.com/bytedance/LatentSync/commit/36ca2a3) (2025-05-04), before 1.6.
- **The template.**
  - The three points go to (47.6, 56), (162.4, 56) and (105, 112) in a 210 × 280 crop. So the brows sit at 20% of the height and the nose at 40% ([affine_transform.py#L10-L23](https://github.com/bytedance/LatentSync/blob/a229c39/latentsync/utils/affine_transform.py#L10-L23)). V
  - The crop is then resized to the model's square, 256 or 512, without keeping its aspect: ×1.219 across, ×0.914 down. V
  - Every version uses this template. The file says it is adapted from StyleSync. V
- **The fit.**
  - A similarity on the three points (Procrustes, with the scale from the points' standard deviations) ([#L98-L145](https://github.com/bytedance/LatentSync/blob/a229c39/latentsync/utils/affine_transform.py#L98-L145)). V
  - A translation term is smoothed over frames (0.2 old, 0.8 new). It is in normalised units, so it moves the crop by at most 0.31 px on the test clip. V (computed)
  - 1.6 has no landmark smoothing. V
- **Training and inference crop the same way.**
  - Training videos are aligned once in preprocessing ([preprocess/affine_transform.py](https://github.com/bytedance/LatentSync/blob/a229c39/preprocess/affine_transform.py)). The dataset then applies the fixed mask without re-aligning ([unet_dataset.py#L129-L130](https://github.com/bytedance/LatentSync/blob/a229c39/latentsync/data/unet_dataset.py#L129-L130)). V
  - Inference aligns every frame ([lipsync_pipeline.py#L252-L258](https://github.com/bytedance/LatentSync/blob/a229c39/latentsync/pipelines/lipsync_pipeline.py#L252-L258)). It pastes the whole crop back through an eroded, blurred rectangle ([affine_transform.py#L44-L96](https://github.com/bytedance/LatentSync/blob/a229c39/latentsync/utils/affine_transform.py#L44-L96)). V
  - Whether 1.6's released checkpoint was trained on crops from the InsightFace points or from the FAN points: ?. The changelog does not say. The code at the 1.6 release uses InsightFace.
- **Where this face falls in LatentSync's crop** (the test clip's mean landmarks under 1.6's alignment, in the mask's 256 rows). V (computed)

  | Point | Row |
  |---|---|
  | Brows | 47 |
  | Nose tip | 110 |
  | Base of the nose (point 80) | 128 |
  | Top of the upper lip | 150 |
  | Mouth corners | 164 |
  | Chin (point 0), mean | 238 |
  | Chin, range over the clip | 225-263; r 0.73 with `jawOpen`; 5 frames below the crop |

  - So `mask.png`'s chin margin is thin. Its bottom is at row 241 at the centre. In LatentSync's own crop it leaves this face's chin outside in 156 of 706 frames (22%), including the widest opening, where the chin is at row 253.
  - `mask3.png` (bottom at row 217) leaves the chin outside in every frame.

### 3. The other editors, briefly

The rows on S3FD boxes (Wav2Lip, TalkLip, Diff2Lip, VideoReTalking) cannot be mapped reliably: no repo measures where that box sits on a face. The estimate is that its middle row falls about mid-nose (I, from face_alignment's 0.12·h centre correction).

| Method (commit) | Crop anchor | Hole | Top edge | Bottom, against the chin | Fixed or per frame |
|---|---|---|---|---|---|
| Wav2Lip ([bac9a81](https://github.com/Rudrabha/Wav2Lip/tree/bac9a81e63ecc153202353372e5724b83d9e6322)) | S3FD box (+10 px below at inference), squashed to 96² | lower half, full width | box middle (≈ mid-nose, I) | box bottom ≈ chin. The README advises more bottom padding "to include the chin" | fixed in the crop |
| TalkLip ([7ed53ee](https://github.com/Sxjdwang/TalkLip/tree/7ed53ee2f0ffb3636de49e0f24719eef1c757252)), Diff2Lip ([0655a45](https://github.com/soumik-kanad/diff2lip/tree/0655a45b7106d87fdcedab349ec7afa9812c8a06)), VideoReTalking ([d32e8e5](https://github.com/OpenTalker/video-retalking/tree/d32e8e58248255e2d243eeaf3cba545dbe505ca8)) | S3FD box, squashed to 96², 128² or 384² | lower half, full width | box middle | box bottom ≈ chin (VideoReTalking +20 px) | fixed in the crop |
| MuseTalk 1.0 ([058f7dd](https://github.com/TMElyralab/MuseTalk/tree/058f7ddc7fa3eb59a7e05e71e1ae7712cdd1ae2b)) / 1.5 ([c7513c2](https://github.com/TMElyralab/MuseTalk/tree/c7513c27150a86d8c11222a5058940269fd06196)) | landmark box, symmetric about nose point 29 (68-point), squashed to 256² | lower half, full width | nose point 29 (+ `bbox_shift`; 1.5: +5 px) | 1.0: at the chin. 1.5: chin + 10 px at inference, + 0-20 px in training | box per frame |
| JoyGen ([e041bbb](https://github.com/JOY-MM/JoyGen/tree/e041bbb4024b0f7fa7b0334ab26f69f1edcc4831)) | MuseTalk 1.0's box | lower half | point 29 (training jitter ±5% of the box) | at the chin | box per frame |
| DINet ([3b57fb0](https://github.com/MRzzm/DINet/tree/3b57fb0a2482213327890fbb76baeafdaa412597)) | points 29 and 33 plus a radius from the clip's most open frame, aspect kept | square, rows y29 to y29 + 2R | point 29 | chin + 5-15%, inside the crop | per frame, R per clip |
| StyleSync ([d7abd98](https://github.com/guanjz20/StyleSync/tree/d7abd98a786dd38c176173c4355f7b00fd4e227e)) | LatentSync's template (brows, nose) | "U-shape", over the mouth, cheeks and jaw; the mask file is not published | ? | ? Its §5 says a very large jaw "might get out of our masked area" | fixed |
| IP_LAP ([9b9dc03](https://github.com/Weizhi-Zhong/IP_LAP/tree/9b9dc03f0e90b10b92c904b202443c160afe7c45)) | box of all landmarks ± 5 px (25 at inference) | lower half | about (brow top + chin) / 2 (I) | chin + margin | box per frame |
| KeySync ([5e2503b](https://github.com/antonibigata/keysync/tree/5e2503b171c6ddb4d88cd4cb9702347dcc4aa370)) | the whole frame at 512² | rectangle, landmark width | nose point 28 | the frame's bottom (neck and chest) | per frame |
| VidDub ([175ec80](https://github.com/LAW1223/VidDub/tree/175ec80a7b02292c0d374f2c9cdc4374cc1efea8)) | a 1.8 × landmark square per 81-frame clip, 512² | rectangle, cheek to cheek | the nose's base | chin + 0.1 × face height, inside the crop | union over the clip |

V for every row except the marked estimates.
- **Two families of masks.** V
  - Lower-half boxes run to the crop's bottom edge across its full width: the S3FD editors and MuseTalk, whose crop ends near the chin.
  - Shapes drawn on an aligned template stop above the bottom edge: LatentSync, StyleSync.
- **The second family's crops leave room below the chin.** For this face LatentSync's crop ends about 7% of its height below the chin, on average. (I for StyleSync: same template.)

### 4. The evidence on shape and size

| Source | What was compared | Numbers | Where | |
|---|---|---|---|---|
| LatentSync ([2412.09262v2](https://arxiv.org/html/2412.09262v2)) | four fixed masks, growing: half-moon → wide half-disc → notched (shipped) → top under the eyes (§1). Shape and size change together | sync confidence without SyncNet loss 2.5 / 4.3 / 4.6 / 6.7; with it 8.3 / 8.6 / 8.9 / 9.1 | Fig. 2 | V |
| KeySync ([2505.00497v1](https://arxiv.org/html/2505.00497v1)) | rectangles, per frame: mouth-only; full lower face, full image width; face-wide from the nose level to the image bottom; face-wide from slightly above the nose to the image bottom (theirs) | CMMD / FVD / LipScore / LipLeak:<br>mouth-only 0.077 / 200.71 / 0.23 / 0.38<br>full lower face 0.743 / 219.96 / 0.35 / 0.28<br>nose level 0.071 / 199.39 / 0.34 / 0.35<br>above the nose 0.070 / 206.32 / 0.48 / 0.16 | Table 4 | V |
| FastTalk ([Appl. Sci. 16(9):4438](https://www.mdpi.com/2076-3417/16/9/4438), May 2026) | fixed masks on an aligned 256² crop: mouth only (A); half face with the nose left visible (B, theirs, LatentSync-like); half face with the nose covered (C) | FID / CSIM / LSE-C / LSE-D on CMLR:<br>A 5.80 / 0.951 / 6.05 / 7.57<br>B 6.12 / 0.955 / 6.41 / 7.01<br>C 7.40 / 0.948 / 6.42 / 7.23 | Table 3 | V |
| StyleLipSync ([2305.00521v2](https://arxiv.org/abs/2305.00521v2)) | lower-half rectangle vs a "pose-aware" mask (the union of open- and closed-mouth 3DMM lower faces). Shape and pose-awareness change together | SSIM 0.602 → 0.631, LMD 3.057 → 2.696, LSE-C 7.748 → 8.056 (VoxCeleb2) | Table 3 | V |
| SayAnything ([2502.11515v1](https://arxiv.org/html/2502.11515v1)) | an adaptive landmark rectangle (smoothed) vs a larger fixed mask | FID 16.19 → 5.68, Sync-C 6.54 → 7.23 (HDTF) | Table 3 | V |
| MuseTalk ([2410.10122v3](https://arxiv.org/html/2410.10122v3)) | the lower-half hole, with the crop's random bottom margin varied | FID / CSIM / LSE-C: N(20,20) independent 11.95 / 0.81 / 5.78; N(10,10) shared 6.43 / 0.85 / 4.95; N(10,10) independent 6.52 / 0.86 / 6.53 | Table 4 | V |
| MuseTalk [`BBOX_SHIFT.md`](https://github.com/TMElyralab/MuseTalk/blob/main/assets/BBOX_SHIFT.md) | where the hole's top lands: landmark 28, 29 or 30 in 15%, 63% and 22% of the data. Positive shifts, which lower the top, "generally increase mouth openness" | no numbers | repo doc | V |

**No paper compares mask shapes at the same area.** V
- None tests half-disc against rectangle, a flat top against a curved one, or a round bottom against one that runs to the crop's edge.
- What exists changes size and shape together (LatentSync, StyleLipSync), or varies rectangles only (KeySync), or the nose alone (FastTalk).
- Searched and without a mask ablation: StyleSync, AV-CAT, ReSyncer, Dubbing for Everyone, Wav2Lip, Diff2Lip, TalkLip, IP_LAP, VideoReTalking, JoyGen, ComplexSync, Lip Forcing, 2612.05183, DiffDub, OmniSync, VidDub, EfficientSync, LiveSync, UniSync, X-Dub. V

What the comparisons that exist agree on:
- **A larger hole raises sync.** LatentSync, all four steps. KeySync, from the nose level to above it: LipScore 0.34 → 0.48 and LipLeak 0.35 → 0.16. V
- **Image cost:**
  - KeySync: background in the hole costs image quality. The full-width lower face scores CMMD 0.743 against 0.070. V
  - FastTalk: covering the nose costs FID (6.12 → 7.40) for no sync (6.41 → 6.42). It keeps the nose visible as "a stable geometric anchor" (§2.3). V
- **The nose disagrees between sources:**
  - KeySync, on unaligned frames, and this project's EX-25 Step 2 and Raised hole, with an alignment that moves with the mouth: covering the band at the nose's base lowers the leak.
  - FastTalk, on an aligned crop: leaving the nose visible costs no sync (LSE-C 6.41 against 6.42) and gains FID.
  - LatentSync, whose alignment pins the nose, ships a mask that leaves it visible. Its larger mask (d), which also covers the nose and the cheeks up to the eyes, has higher sync: 6.7 against 4.6 without the SyncNet loss, 9.1 against 8.9 with it. So its own figure does not say the visible nose is free.
  - The alignment may decide it. When the nose is an alignment anchor, its position in the crop says little about the mouth, and only its appearance is left to leak. I
- **Rationales for the shape** (quoted, V):
  - The round bottom: no visible box (LatentSync §5.2).
  - Running to the image bottom: "preventing any leakage from jaw movements" (KeySync §3.2).
  - Keeping background out: boundary artifacts (X-Dub App. A.3), and the full-width KeySync row.
  - Rectangles "to avoid potential guidance from mask shapes" (SayAnything §3.2).
- **The jaw must fit at its widest.**
  - StyleSync §5 names a jaw outside its fixed mask as a limitation.
  - X-Dub caps the jaw opening of its masks at 0.4 (App. A.3).
  - StyleLipSync unions open- and closed-mouth meshes.
  - Wav2Lip's README asks for more bottom padding.
  - No paper measures the margin. V

### 5. The published holes in our crop

**How they were mapped.**
- **LatentSync's four masks** go through LatentSync 1.6's own alignment: its three points, template and fit, coded as in §2. The fit is applied to the test clip's mean landmarks, which come from the same InsightFace model. So the map is exact for the mean face. V (computed)
  - 1.5's FAN nose (points 27-35, replaced by their nearest 106-point equivalents) puts every LatentSync row 1-3 rows higher in our crop. I
- **KeySync's and MuseTalk's boxes** are drawn from the mean landmarks. Their nose points 28 and 29 of the 68-point scheme are taken as 106-point 73 and 74. I
- **Not drawn:**
  - the S3FD-box editors: where the box sits is a guess;
  - StyleSync: its mask is not published;
  - DINet and VidDub: their margins are in frame pixels.

The script is kept outside the repository. The figure is `output/evaluation/rs06/rs06_holes_in_our_crop.png` (gitignored): test-clip frame 505, the widest opening, with its jaw line drawn.

**The chin is below our crop's bottom edge in every frame.**
- Point 0 is at rows 264-303 on the test clip and 256-314 on the 5,688 training frames ([EX-28](../../../experiments/tickets/EX-28-the-hole-s-shape/README.md)). V
- So no hole in our crop contains the chin. What a hole can leave visible is the jaw line where it crosses the crop, at the sides (rows about 200-255).
- LatentSync's crop, mapped into ours, spans columns 23-234 and rows 20-293: it reaches 37 rows below our bottom edge. Its 256 × 256 image draws this face 1.21 times as wide and 0.94 times as tall as ours. V (computed)
- **Of the crops in §3, ours frames the chin most tightly.** The five-point template puts the mouth corners at 75% of the height. I

| Hole | Share of our crop | Top edge: centre / column 80 / 60 / 40 | Cheeks beside the mouth covered | Jaw line visible outside the hole (frames of 706) | Hole outside the face | Width at the bottom row |
|---|---|---|---|---|---|---|
| Union hole #1 (current) | 28.2% | 146 / 154 / 167 / 192 | 47% | 0 | 19% | 196 |
| Raised hole (EX-25 B) | 33.1% | 130 / 138 / 151 / 176 | 73% | 0 | 17% | 196 |
| Arm D, rectangle to row 130 | 38.5% | 130 flat | 97% | 0 | 18% | 200 |
| LatentSync `mask3.png` (the half-moon) | 16.8% | 156 flat; columns 57-201 only | 45% | **706** | 0% | 0 (ends at row 252) |
| LatentSync `mask2.png` | 26.4% | 156 flat | 70% | 489 | 10% | 117 |
| LatentSync `mask.png` (used) | 32.5% | 156 under the nose (the notch), 121 over the cheeks | 91% | 489 | 10% | 117 |
| LatentSync `mask4.png` | 47.8% | 83 flat | 91% | 489 | 7% | 117 |
| KeySync box (I) | 47.2% | 102 flat | 100% | 0 | 14% | 201 |
| MuseTalk lower half (I) | 42.0% | 119 flat | 100% | 0 | 16% | 201 |

V (computed), except the I rows. How the columns are measured:
- **Cheeks beside the mouth:** the face between its contour and the mouth corners, from the nose wings' row to the mouth corners' row. That is 8.4% of the crop.
- **Jaw line visible:** the count of frames in which a lower-jaw contour point inside the crop (106-point 2-8 and 18-24) lies outside the hole.
- **Hole outside the face:** inside the hole but outside the 106-point contour: background, neck, collar.

What the table shows:
- **The half-moon's flat top lies at the base of the nose, row 156 in our crop.** That is 10 rows below Union hole #1's top at the centre (146), and 26 below arm D's (130). The half-moon is higher than Union hole #1 only at its two ends (columns 57-77 and 177-201), where Union hole #1's sides slope down. V (computed)
- **In our crop the half-moon leaves the jaw line visible in every frame.** Its round bottom lies inside the jaw. So the jaw's outline, which follows the edited frame's opening, stays in view. That is the cue EX-22 removed from the landmark mask's outline (V there; I here).
- **The background a round bottom saves is small.** The corners below the mouth outside the face are 5.2-5.4% of the crop in our three holes and 1.9% in LatentSync's `mask.png`. V (computed)
- **The alignments differ.** Against LatentSync's brow-and-nose alignment, the nose's base moves in our crop with the mouth: sd 1.9 px, r −0.52 with `jawOpen`. That is EX-24's finding, from another anchor. V (computed)

### 6. Oliver's hypotheses

**(a) "The half-moon covers the entire lower half of the face, and it's circular so as not to include the background."** Partly.
- The half-moon he sent (`mask3.png`) covers the mouth and the middle of the chin from the nose's base down. It is 19.3% of LatentSync's crop. It does not reach the jaw's sides, and in LatentSync's own crop it leaves this face's chin outside in every frame of the test clip. V (§1, §2)
- It is the smallest mask of LatentSync's Fig. 2, with the worst sync, and LatentSync never trained on it. V
- LatentSync's real mask (`mask.png`) does cover the lower face. It reaches up to the nose's middle over the cheeks and leaves the nose visible. Its round bottom follows an average jaw line, so it does keep most background out (10% of its area in our crop against our 19%). V (computed)
- The paper's stated reason for the round shape is the seam, not the background: "it hardly shows generated box" (§5.2). V
- **How it anchors:** on the eyebrows and the nose, never the mouth. The template puts the brows at 20% and the nose at 40% of a 210 × 280 crop, which is then squashed to a square. V (§2)

**(b) "Ours is almost the opposite: curved at the top."** In shape, yes; in position, no.
- Union hole #1's top is a dome: row 146 under the nose, sloping to row 209 at its sides. The half-moon's top is flat. V
- In the middle, though, Union hole #1 already reaches higher than the half-moon (146 against 156). Raised hole and arm D reach 26 rows higher than the half-moon.
- What differs at the bottom:
  - ours runs to the crop's bottom edge between columns 28 and 227;
  - the half-moon rounds off inside the jaw.
- Ours is the union of the character's own mouth-and-jaw hulls. LatentSync's is a drawn template for every face. V

**(c) "The rectangle will work similarly to a half-moon with our particular video."** Yes for a half-moon that contains the jaw; no for the half-moon he sent.
- **In our crop a jaw-containing half-moon is the rectangle.** The chin is below the bottom edge in every frame, and the face is still wide at that edge. So a half-oval that contains the jaw needs nearly vertical sides. Oliver's fitted half-oval is 39.0% of the crop with today's 20 px margin, against arm D's 38.5% ([EX-28](../../../experiments/tickets/EX-28-the-hole-s-shape/README.md), "Oliver's proposal"). V
  - Both have a flat top. In this crop they also share the bottom.
  - So arm D's result carries over to that shape almost as it is. I
- **LatentSync's half-moon is not like arm D in our crop.** It is less than half of D's area (16.8%), its top is 26 rows lower, and it leaves the jaw line in view. I would expect it to leak more than Union hole #1, not less. I (from EX-22 and EX-25 Step 2: the band at the nose's base, and the outline)
- **On fidelity, the caveat holds but is small here.** A half-moon has less to generate. But in our crop the difference is the margin, not the shape: 39.0% at 20 px, 31.0% at 0 px (EX-28). V
  - Without the jaw-line risk, the corners a round bottom could spare are at most about 5% of the crop. I

### 7. For EX-28: what to test, and how arm D's result bears on it

**What arm D's result would say about a half-moon here.**
- **Supports carrying it over:**
  - D's leak and Sync-C are at least Raised hole's.
  - Its self-driven cost in the cheek band it adds over Raised hole is modest. Read it with `hole_cost` (the band each adds, as for Raised hole).
  - The flat top across the cheeks is then worth having, and in this crop a jaw-containing half-moon is D.
- **Weakens it:**
  - D's leak and sync equal Raised hole's, but its image cost is higher. Then a flat top over the cheeks adds nothing once the nose's base is hidden; EX-25 Step 2 already found the cheeks beside the hole carried none of the leak.
  - What matters is the top's height at the centre, which Raised hole already has. A half-moon would earn its place only by sparing the corners.
- **Says nothing about:** a half-moon whose bottom sits inside the jaw (LatentSync's). D never shows the jaw line.

**What EX-28 should test, in order.**
1. **The corners' cost, without training.** Read the self-driven image cost in the hole's part outside the face below the mouth: about 5% of the crop, collar and background. Use the existing renders (`hole_cost`, one more region), for Union hole #1 and arm D. This bounds what any round bottom can save in this crop. If that part costs no more than the rest of the hole, the shape of the bottom does not matter here.
2. **The crop before the shape.** A half-moon rounds off under the chin only if the crop has room below it. LatentSync's ends about 7% below this face's chin; ours ends above it. If the full pipeline's compositing or EX-09's step 3 gives the crop a margin below the chin, test Oliver's fitted half-oval on that crop, at two margins. On today's crop it is the rectangle.
3. **The top edge under the adopted alignment.** If EX-24's stable-point alignment is adopted, the nose stops moving with the mouth in the crop. Then test a LatentSync-style notch: cheeks covered up to the nose's middle, nose visible down to its base. Test it against a hole that covers the nose's base (Raised hole or D). FastTalk found no sync cost in leaving it visible, and LatentSync, whose alignment pins the nose, ships it visible; KeySync and EX-25, without such an alignment, found that covering it lowers the leak (§4). I
4. **Not worth a run:** LatentSync's literal half-moon (`mask3.png`). It has the worst sync in LatentSync's own ablation, it never contains this face's chin, and in our crop it leaves the jaw line visible in every frame.

## Gaps

- **No paper compares shapes at the same area** (§4). Everything about the top edge's shape is from this project's own runs (EX-25) or inferred. ?
- **LatentSync 1.6's training crops:** whether they came from the InsightFace or the FAN points is not stated. The difference moves the masks by 1-3 rows in our crop (§5). ?
- **The S3FD-box editors and StyleSync** are not mapped (§3, §5).
- **The jaw-line leak of a half-moon in our crop** is inferred from EX-22 and EX-25, not measured. A swap of the jaw strip from another moment, as EX-25's Step 2 swapped its parts, would measure it without training. I

## Done when

- [x] LatentSync's mask files in each version, which one training and inference load, and the anchoring, with links at commits (§1, §2).
- [x] The other fixed-mask editors' crop and hole (§3).
- [x] The ablations on mask shape and size, with numbers, and the plain answer that none compares shapes at the same area (§4).
- [x] The published holes in our crop as far as the templates make it reliable, with the figure looked at (§5).
- [x] Oliver's three hypotheses answered (§6), and what EX-28 should test (§7).
