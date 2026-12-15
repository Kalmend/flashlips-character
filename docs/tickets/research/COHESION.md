# Cohesion: a whole face without a muted mouth

Output of [RS-05](tickets/RS-05-a-cohesive-face-without-a-muted-mouth/README.md). Oliver's decisions are in [DECISIONS.md](DECISIONS.md) and win over this document. In particular ([D1](DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse), [D3](DECISIONS.md#d3-the-whole-image-perceptual-term-in-cross-reconstruction-is-deliberate-and-undecided)): the whole-image perceptual term of a cross sample is the incumbent. Everything below is a candidate to test against it, not a verdict.

| | |
|---|---|
| **Date** | 2026-12-07 |
| **Status** | Research only. Nothing is decided |
| **Ticket** | [RS-05](tickets/RS-05-a-cohesive-face-without-a-muted-mouth/README.md), for [EX-19](../experiments/tickets/EX-19-a-seamless-face-without-a-muted-mouth/README.md) |
| **Baseline** | `main` @ `ef8f068` |
| **Sources** | Papers (arXiv HTML, CVF open access) and the official repos' training, mask, data-loader and paste-back code, at the commits named in §2. [LANDSCAPE.md](LANDSCAPE.md) (RS-02) for the repo list, [PAPER.md](PAPER.md) (RS-01) for FlashLips v3, [AUDIT.md](AUDIT.md) (RS-03) for this code. The old design records ADR-002 and ADR-005 in `docs/old-stale-docs/design_decisions/`, deleted after commit 29519cd. Nothing was installed, trained or downloaded. |

## How to read this

- **V**: verified in a primary source on 2026-12-07. The link is next to the claim, or in the row or block it sits in. For code, the link pins a commit and gives line numbers.
- **I**: inferred. The basis is stated.
- **?**: not found, or not published.
- Where a paper and its training code disagree, the code is reported and the disagreement is named.
- The per-method facts in §2 come from four parallel reading passes over the papers and repos. The claims this document leans on hardest were read again for it: FlashLips v3 §3.1, LatentSync §3.1 and Table 2, KeySync §3.2, §5.1 and Tables 1 and 4, X-Dub App. A.3 and B.4, VidDub's cross-audio loss code, and MuseTalk's reference sampler.
- "A" is the frame z_lips comes from. "B" is the frame whose lower face is blanked and rebuilt. "The hole" is B's mouth mask. These are the names in [EX-19](../experiments/tickets/EX-19-a-seamless-face-without-a-muted-mouth/README.md) and its [visual](../experiments/tickets/EX-19-a-seamless-face-without-a-muted-mouth/visual.html).
- Code references without a host are to this repository, for example `training_strategy.py:364-372` means [scripts/training/training_strategy.py](../../../scripts/training/training_strategy.py).

---

## 1. Ranked list for EX-19

**The main finding.** None of the 20 editors read for this document (§2) trains on a sample whose regions are judged against different frames. Each one takes every pixel target from one real frame, or one real clip. Where the mouth and the face must come from different sources, they do one of two things. They put the mismatch on the input side and keep a real target (X-Dub, TBDub, LiveSync, FlashLips' own S̃→S pairs). Or they drop the mouth's reconstruction loss on that sample and let a shape expert judge the mouth (VidDub). V (§2, §3). This repo's cross sample is the only design here with a mixed target. I

**Three pulls toward B's mouth, not one.** The whole-image VGG and VGGFace terms are one. The other two are in the sample itself:
1. The reference of a cross sample is B, unmasked, so B's mouth is in the input (`training_strategy.py:364-372`). V. ADR-002's fix of 2026-01-23 fed B with its mouth masked (ADR-002, "Root Cause #2"). The current docstring makes the unmasked reference deliberate (`training_strategy.py:315-318`). V
2. The hole is drawn from B's own mouth and jaw landmarks, dilated by 20 px (`mask_generator.py:80-110`, `scripts/data/config.py:69-70`). V. Its outline may tell the editor how open B's jaw is. Three of the editors read here say a landmark-shaped mask leaks lip motion (LatentSync, KeySync, X-Dub; §3). I (not measured here)

EX-19's variants change only the loss, so all three keep the second and third pulls. I

The list. "Already in EX-19" means one of its variants 0-5. Inference cost is for the real-time budget.

| # | Candidate | Needs | Mouth motion | Seam | Risk | Inference cost | In EX-19? |
|---|---|---|---|---|---|---|---|
| 1 | Take B's own mouth out of the cross sample's reference | ~5 lines | Up | No change | Low | None | New (also EX-10) |
| 2 | On cross samples, judge the mouth by shape only and drop every in-hole appearance target (VidDub's recipe) | Code; a frozen copy of the lips encoder, a landmark net or a sync expert | Up, strongest evidence | Down | Medium | None | Variant 5, in a different form |
| 3 | Self-reconstruction with a reference that cannot supply the mouth, plus a shape term (the literature's default) | Config; reference sampler; shape term as in 2 | ? (the January 2026 failure) | None from targets | Medium | None | No: EX-18's arm, with EX-10, EX-11 |
| 4 | A mask that does not follow the edited frame's jaw. Measure the leak first | A measurement (no training); then a template mask and new masked latents | Up if the leak is real | Moves; larger hole | Medium | None | New (also EX-09) |
| 5 | Near or matched pairs, with the region split | Pair table (pose, skin colour, lip difference) | Up | Small if the step-1 gap is small | Low-medium | None | Variant 2 (matched pairs new) |
| 6 | Region split, with the colour step removed at compositing | EX-04's harmonisation | Up | Colour step removed; pose step stays | Medium | Small, per frame | Variant 1 + EX-04 (pairing new) |
| 7 | Colour-matched target fitted on skin only | ~50 lines | Up | Colour step down | Medium | None | Variant 3, refined |
| 8 | A discriminator as the cohesion term, in place of VGG to B in the hole | A PatchGAN; tuning | Neutral to up | Down | Medium-high | None | Listed in the visual as rejected; new as a variant |
| 9 | Gradient-domain mouth loss | ~20 lines | Up | Colour step down | Medium-high | None | Variant 4 |

Not recommended: tuning the VGG weight on cross samples (it moves along the same seam-to-mute line, as the visual's §8 says), and a perceptual term that skips only the lips (the chin, which moves with the jaw, would still be pulled toward B's). I

### 1.1 Take B's own mouth out of the cross sample's reference

- **What:** in `CrossReconStrategy.compute_losses` (`training_strategy.py:356-372`), pass B through `corrupt_reference_mouth` with B's mask, as self samples already do, or pass B·(1 − mask), as ADR-002's January fix did. A third option is a third pool frame C. V (code read)
- **Why:** the reference is B and its mouth is sharp. The incumbent's VGG term rewards copying it. So the reference is a direct path to B's mouth, independent of the loss. I
- **Literature:** most editors take the training reference from another time, never the target frame. Diff2Lip says why: "otherwise there could be information leakage" ([2308.09716](https://arxiv.org/abs/2308.09716) §3.2). V. The others: Wav2Lip, MuseTalk (≥ 5 frames away), LatentSync (a window that does not overlap), JoyGen, DINet, StyleSync, VideoReTalking (§2). V. Three take a reference that overlaps the target: Lip Forcing's released code (its paper says a random frame), KeySync's shipped config, and 2612.05183. V/I (§2)
- **Expected effect:** removes one pull toward B's mouth. The seam should not change, because B's skin stays visible in the reference. I
- **Risk:** low. A reference that never shows a mouth may cost teeth detail. EX-10 measures teeth LPIPS. I
- **Where:** EX-19 lists the reference in its table but varies only the loss. Apply this to every EX-19 arm, or add it as arm "0b" (the incumbent with a masked reference) to separate the two causes. The general reference question is [EX-10](../experiments/tickets/EX-10-the-reference-must-not-supply-the-mouth/README.md)'s. I

### 1.2 On cross samples, judge the mouth by shape only

- **What VidDub does** ([code](https://github.com/LAW1223/VidDub/blob/175ec80a7b02292c0d374f2c9cdc4374cc1efea8/viddub/full_context/train.py#L186-L199), [sample choice](https://github.com/LAW1223/VidDub/blob/175ec80a7b02292c0d374f2c9cdc4374cc1efea8/viddub/full_context/train.py#L459-L460)). V
  - 30% of samples take audio from another clip (`p_cross` 0.3).
  - On those, the flow-matching loss is weighted by 1 − mask, so nothing inside the mask is reconstructed.
  - Only low-noise timesteps are used (σ ≤ 0.8). Pixel and LPIPS terms are skipped.
  - A sync expert is the only judge of the mouth. Outside the mask the real clip is the target.
  - Results: cross Sync-C 7.986 → 9.422 on HDTF-30; the source-mouth mask alone adds +0.833 ± 0.040 ([2611.03404](https://arxiv.org/html/2611.03404) Tables 4/16, 17). V
- **For this repo**, on cross samples:
  - Set the in-hole latent, pixel and lips L1 to zero.
  - Restrict VGG and VGGFace to outside the hole.
  - Add a shape term. The hole's appearance is then learned from the self samples only.
- **Shape term options, cheapest first:**
  - (a) A **frozen copy** of the lips encoder applied to the output, compared by L1 with z_lips(A). It is per-frame and needs no new model. This is the cycle consistency ADR-002 rejected without a test. I
  - (b) A differentiable lip-landmark or mouth-opening regressor on the output, like LivePortrait's lip-open ratio loss ([2407.03168](https://arxiv.org/html/2407.03168) Eq. 6). V
  - (c) A sync or lip-reading expert ([EX-11](../experiments/tickets/EX-11-a-sync-or-lip-reading-loss/README.md)). It needs 5-16 frame windows, but Stage 1 samples single frames. So it needs clip sampling, or the end-to-end fine-tune of [EX-15](../experiments/tickets/EX-15-cross-audio-supervision-end-to-end/README.md). I
- **Expected effect:**
  - Mouth motion up. Nothing asks the mouth to look like B, and nothing asks the hole to have A's light. I
  - Seam down. No term asks for A's colour, and self samples teach the editor to fill the hole from its context. I
- **Risks:**
  - The lips encoder trains jointly with the editor. A cycle loss through the live encoder can be satisfied by changing the encoder, so use a frozen copy. I
  - Per-frame shape judges see opening and width, but not teeth or tongue. I
  - Mouth quality on cross samples rests on the self samples. VidDub keeps 70% of them. V
- **How this differs from EX-19 variant 5:** variant 5 says "appearance judged against B everywhere". Inside the hole, that is the incumbent's pull toward B's mouth again. The literature form drops the appearance target inside the hole instead. I

### 1.3 Self-reconstruction with a reference that cannot supply the mouth, plus a shape term

- **What:** `self_recon` (it exists), with a reference that cannot supply the mouth, plus the shape term from 1.2. Reference options:
  - **MuseTalk's sampler:** among frames ≥ 5 apart, the intersection of the 51% most pose-similar (jaw contour 0-16) and the 51% most lip-dissimilar (inner lip 60-67) ([sample_method.py](https://github.com/TMElyralab/MuseTalk/blob/c7513c2/musetalk/data/sample_method.py#L201-L226)). V. In MuseTalk's Table 3, LSE-C is 6.53 against 4.41 for a random frame ([2410.10122](https://arxiv.org/abs/2410.10122)). V
  - **The existing blur at p = 1.** V (code)
  - **A mouth-swapped copy of the target:** the editor's own output with another z_lips, computed without gradient. These are the S̃ of FlashLips §A.2 and the V_syn of X-Dub, used as the reference. It costs one extra forward pass in training. I
- **Why:** this is what all 20 editors do (§2). At inference the reference is usually the frame being edited, with its own mouth (Wav2Lip, MuseTalk, LatentSync, StyleSync, JoyGen; this repo's runner too, AUDIT E10). V. A mouth-swapped reference trains exactly that case. I
- **Risk:** ADR-002 records the editor ignoring z_lips under self-reconstruction in January 2026. That evidence predates ColorJitter (ADR-005), the reference blur, and both ADR-002 fixes. So it is weak, but not nothing. I. Measure it with EX-10's shortcut test.
- **Where:** [EX-18](../experiments/tickets/EX-18-self-reconstruction-against-cross-reconstruction/README.md) owns self-reconstruction; [EX-10](../experiments/tickets/EX-10-the-reference-must-not-supply-the-mouth/README.md) owns the reference; [EX-11](../experiments/tickets/EX-11-a-sync-or-lip-reading-loss/README.md) owns the expert. RS-05's finding is that EX-18's self-reconstruction arm should carry these mechanisms, or it tests a weaker version than the literature uses. I

### 1.4 A mask that does not follow the edited frame's jaw

- **This repo:** the hole is the convex hull of the edited frame's mouth landmarks (52-71), chin (0) and lower jaw (4-8, 20-24), dilated 5×5 × 10 (`mask_generator.py:80-110`). V
  - Its sides and width follow that frame's jaw and mouth width. I
  - It touches the bottom of the crop on all six audit faces (AUDIT E01). So the lower edge may carry little, and the sides most of the leak. V/I
  - The 256² crop itself is aligned on five points, two of them the mouth corners (`scripts/preprocessing/face_extraction.py:38-44`, `:180-186`). So the upper face's position in the crop also moves with the mouth. I
- **Literature:**
  - LatentSync §3.1: "The position and shape of the mask are fixed", and it does not use landmarks "as moving landmarks also provide cues about lip movements" ([2412.09262](https://arxiv.org/html/2412.09262v2)). V
  - KeySync §3.2 extends its box above the nose and to the image bottom, "preventing any leakage from jaw movements". In its Table 4, LipScore / LipLeak is 0.23 / 0.38 with a mouth-only mask and 0.48 / 0.16 with its box ([2505.00497](https://arxiv.org/html/2505.00497v1)). V
  - X-Dub A.3: bounding-box masks whose "size variations often induce lip motion information leakage". It caps the jaw opening of its masks at 0.4 ([2512.25066](https://arxiv.org/html/2512.25066v2)). V
  - MuseTalk:
    - Without its random crop margin, the model "can easily infer the general lip shape … from the relative position of the nose" (Fig. 5). V
    - Its README says the mask's upper bound changes mouth openness (`bbox_shift`, [README](https://github.com/TMElyralab/MuseTalk/blob/c7513c2/README.md)). V
- **Step 1, no training:**
  - Over the character's frames, fit how well the hole's outline predicts the frame's own `jawOpen` and mouth width. Outline features: area, width, side positions, lowest unclipped row.
  - Use the same fit for the crop's eye and nose positions.
  - If R² is small, stop here.
- **If it leaks:** use a template mask in the aligned crop (LatentSync, KeySync), or the union over a window (VidDub unions over 81 frames, [s02_make_clips.py](https://github.com/LAW1223/VidDub/blob/175ec80a7b02292c0d374f2c9cdc4374cc1efea8/data/s02_make_clips.py#L24-L69)). Then rebuild `latents_masked.npy`. V/I
- **Expected effect:**
  - Mouth motion up in both strategies. The hole stops encoding B's (or the edited frame's) jaw opening, and leaves room for a chin lower than that frame's. I
  - The seam moves to a fixed place. A larger hole means more to regenerate: KeySync's plain lower-face mask scored CMMD 0.743 against 0.070 (Table 4). V
- **Where:** mostly [EX-09](../experiments/tickets/EX-09-can-the-editor-open-the-mouth-wider/README.md) (the mask at full jaw-open), with an effect on EX-19. It is new in both.

### 1.5 Near or matched pairs, with the region split

- **What EX-19 has:** variant 2, B from the same video seconds apart, run with variant 0 and variant 1. V
- **What is new, matched pairs:** precompute, for each A, frames with similar head pose (landmarks without mouth and jaw), similar skin colour (ΔE in a ring around the mask), and different inner-lip landmarks.
  - This is MuseTalk's reference rule, used to pick B. V (rule) / I (use).
  - OmniSync built pairs the same way from MEAD: "nearly identical head poses … differ in lip configurations" ([2505.21448](https://arxiv.org/abs/2505.21448) App. A). V
- **Data:** a cross sample's B is drawn today from the 200-frame k-means reference pool (`visual_editor_dataset.py:204`, `scripts/data/config.py:64-65`). Near pairs need B from all training frames, and the source video of each frame. Today the frame-to-video map is written to the wrong folder for Stage 2 (BUG-12). V
- **Expected effect:** with the region split, the mouth follows A. The seam is as small as step 1's A/B gap. I
- **Risk:**
  - B's jaw still differs from A's. That is the motion wanted, not a fault. I
  - Lighting can change within a video. I
  - Fewer distinct pairs. I

### 1.6 Region split, with the colour step removed at compositing

- **What:** run variant 1, which lets the mouth open, then apply [EX-04](../experiments/tickets/EX-04-lab-colour-harmonisation-after-decoding/README.md)'s LAB harmonisation. It fits a smooth correction from skin anchors outside the hole and applies it inside. This is VidDub's algorithm, [LANDSCAPE.md §7.1](LANDSCAPE.md#71-colour-seam). V
- **Why:** every released 2026 editor that corrects colour does it at compositing, in code. Their papers do not describe it (VidDub, TBDub, X-Dub; §4). V. If the incumbent exists to prevent a *colour* seam, a post-hoc fix may give that seam back for free. I
- **Expected effect:**
  - The colour step goes. I
  - A *pose* step (A's jaw outline and shading in B's head) stays. Step 1 of EX-19 says which kind dominates. I
- **Cost:** per-frame, at inference. VidDub's 9-frame median adds 4 frames of latency unless made causal ([LANDSCAPE.md §7.1](LANDSCAPE.md#71-colour-seam)). V/I
- **Where:** EX-04 and [EX-07](../experiments/tickets/EX-07-compositing-where-the-seam-sits/README.md). EX-19 should report variant 1 with and without it. I

### 1.7 Colour-matched target, fitted on skin only

- **What EX-19 has:** variant 3, A + blur(B) − blur(A), or a LAB transfer over the skin. V
- **A risk in the first form:** over the whole hole, blur(B) − blur(A) contains the difference of the two mouths at low frequency. An open mouth is a dark blob; a closed one is a line. So the target would carry B's mouth as a shadow. I
  - A 2026 MuseTalk report found the same thing at inference: a single LAB match over the whole region fails, because open and closed mouths have different statistics ([LANDSCAPE.md §7.1](LANDSCAPE.md#71-colour-seam) item 7). V
- **Refinement:** fit a low-frequency LAB offset field on B − A over a skin ring around the hole, excluding the lips and mouth interior. Add it to A inside the hole, then use the region split.
- **Literature:** no lip-sync paper builds a colour-transferred target. ?
  - FSGAN trains toward a Poisson-optimised composite ([1908.05932](https://arxiv.org/abs/1908.05932) Eq. 11). V
  - X-Dub relights input and target identically, on about 5% of its data (App. B.4). V
- **Expected effect:** the colour step goes down, the pose step stays, the mouth follows A. I

### 1.8 A discriminator as the cohesion term

- **What:** on cross samples, replace VGG and VGGFace to B inside the hole with a patch discriminator on the lower face, or on a band around the hole's edge. A discriminator has no paired target, so it asks for a plausible face, not for B's mouth. I
- **Literature:** most of the GAN-era and single-pass editors use one at a small weight:
  - Wav2Lip: lower half, 0.07.
  - TalkLip: 0.07.
  - MuseTalk 1.5: face and mouth LSGAN, 0.01 each, from step 1000.
  - DINet, IP_LAP (0.25), StyleSync.
  - Diff2Lip: sequence PatchGAN.
  - LiveSync: lower face and lips critics.
  - V (§2). Two ablations bear on it:
  - TalkLip, L1 only → + GAN: LSE-C 5.93 → 7.09 ([2303.17480](https://arxiv.org/abs/2303.17480) Table 1). V
  - LiveSync, "w/o Pair & GAN" FID 32.2 against 16.6 ([2610.23558](https://arxiv.org/html/2610.23558) Table 2). V
- **Status:** ADR-002 rejected GANs as unstable without a test. FlashLips argues for reconstruction without GANs (PAPER.md). V
- **Risk:**
  - Stability, training time, and invented teeth. I
  - MuseTalk reports that its GAN loss made the model "replicate the reference lip movements, especially when the reference image shows teeth" (Fig. 4(d)). V. So combine it with 1.1.

### 1.9 Gradient-domain mouth loss

- **What EX-19 has:** variant 4. Inside the hole, match A's Laplacian; outside, B fixes the absolute colour. V
- **Literature:** Deep Image Blending defines this loss (L_grad on the Laplacian of the blended image, weight about 1e5). It solves each image by L-BFGS; it does not train a network ([1910.11495](https://arxiv.org/abs/1910.11495) Eq. 6). V. GP-GAN combines a gradient term with a low-resolution colour term ([1703.07195](https://arxiv.org/abs/1703.07195) Eqs. 5-8). V. No lip-sync or face-inpainting editor uses a gradient-domain loss in training. ?
- **Expected effect:** about the same as 1.7, because the Poisson solution is A plus a smooth field set by the boundary. I
- **Risk:**
  - A gradient loss fixes low frequencies weakly. I
  - It needs tuning. I
- **When:** only if 1.7 shows the correction must follow the hole's boundary exactly. I

---

## 2. How published mouth editors are trained (ticket item 1)

One row per method, read on 2026-12-07. "Same frame" means the target is the ground-truth frame (or clip) whose masked version is the input.

| Method (version read) | What is blanked | Reference | Losses: what against what, where | Different frames for mouth and face? | Put back into the frame |
|---|---|---|---|---|---|
| **Wav2Lip** ([2008.10010](https://arxiv.org/abs/2008.10010); [repo](https://github.com/Rudrabha/Wav2Lip/tree/bac9a81) bac9a81, train scripts 2020-08-31) | Lower half of a 96² detector-box crop, 50%. Fixed ([hq_wav2lip_train.py#L155-L157](https://github.com/Rudrabha/Wav2Lip/blob/bac9a81/hq_wav2lip_train.py#L155-L157)). V | 5-frame window, same video, random start ≠ target start (may overlap), unmasked (`#L121-L127`). Inference: the same frame (`inference.py#L121-L139`). V | Against the same frame: L1 on the whole face × (1 − s_w − s_g); frozen SyncNet on the lower half, s_w 0.03; lower-half GAN, s_g 0.07. **Code:** s_w starts at 0 and becomes 0.03 only when eval sync loss < 0.75 (`#L289-L290`); paper Eq. 6 fixes it. V | No. V | Hard paste of the box; no feather or colour step ([inference.py#L267-L271](https://github.com/Rudrabha/Wav2Lip/blob/bac9a81/inference.py#L267-L271)). V |
| **VideoReTalking** ([2211.14758](https://arxiv.org/abs/2211.14758) v1; [repo](https://github.com/OpenTalker/video-retalking/tree/d32e8e5) d32e8e5, 2023-11; **no training code**) | Lower half (paper §3); inference zeroes the lower half of a 384 crop (`inference.py#L325-L328`). V | Training: 5 random frames of the same video (App. C.2.3). Inference: the same frame, expression neutralised by D-Net (`#L152-L168`). V | L-Net: L1 1 + perceptual 1 + SyncNet 0.3, against the same frame. E-Net: L1 0.2, perceptual 1, adversarial 100, ArcFace 0.4 (Eqs. 9, 14). Paper only. V | No. V | Hard paste, then GFPGAN with a parsing mask (mouth, lips), a 10-level Laplacian-pyramid blend, and GPEN with a parsing mask and a 6-level pyramid; the flag says "possion" but it is not Poisson ([gpen_face_enhancer.py#L92-L130](https://github.com/OpenTalker/video-retalking/blob/d32e8e5/third_part/GPEN/gpen_face_enhancer.py#L92-L130)). No colour correction. V |
| **DINet** ([2303.03988](https://arxiv.org/abs/2303.03988); [repo](https://github.com/MRzzm/DINet/tree/3b57fb0), files 2023-03-01) | A 2r × 2r rectangle from the nose down in a (3r + r/4) × (2r + r/2) crop: 256² of 416 × 320 at r = 128, 49%. The crop's scale comes from the most open frame of the 9-frame clip ([data_processing.py#L27-L42](https://github.com/MRzzm/DINet/blob/3b57fb0/utils/data_processing.py#L27-L42)). V | 5 random frames from other clips of the same video, unmasked. V | Against the same frame: VGG-19 perceptual × 10 (whole crop), frame and clip LSGAN × 1, SyncNet × 0.1 (clip stage). **No pixel L1** ([train_DINet_clip.py#L108-L128](https://github.com/MRzzm/DINet/blob/3b57fb0/train_DINet_clip.py#L108-L128)). V | No. V | Hard rectangular paste (`inference.py#L149-L155`). V |
| **IP_LAP** ([2305.08293](https://arxiv.org/abs/2305.08293) v1; [repo](https://github.com/Weizhi-Zhong/IP_LAP/tree/9b9dc03) 9b9dc03, 2023-09) | Lower half of a 128² crop; the crop is the box of all landmarks, chin included, + 5 px (25 px at inference), so the boundary scales with the frame's own jaw. V (code) / I | Renderer: 3 random frames of the same video plus sketches; the target is not excluded. Mouth shape arrives through the target's landmark sketch. V | Landmark stage: L1 on 41 lip and 16 jaw landmarks + velocity. Renderer: perceptual 2.5 + 4 × (perceptual + 250 × style) + LSGAN 0.25 + feature matching 2.5, whole face. **No sync expert** ([train_video_renderer.py#L363-L373](https://github.com/Weizhi-Zhong/IP_LAP/blob/9b9dc03/train_video_renderer.py#L363-L373)). V | No. V | Hard paste, then a Gaussian-feathered composite (21 × 21, σ 11) inside a jaw-and-brow hull; no colour step (`inference_single.py#L126-L156`). V |
| **StyleSync** ([2305.05445](https://arxiv.org/abs/2305.05445) v1; [repo](https://github.com/guanjz20/StyleSync/tree/d7abd98) d7abd98; **no training code, no mask file**) | A fixed U-shaped mask over mouth, cheeks and jaw on 256² aligned faces (§3); size ?. Eq. 1 also masks high-resolution encoder features. V | A random unmasked frame of the same video; inference: the same frame. Personalisation: two random frames of the one video (§3.3). V | Adversarial + 10 × (L1 + VGG, whole face) + SyncNet; personalisation adds a weight-change penalty (Eqs. 5-6). Paper only. V | No ("self-reconstruction"). V | Inverse affine with an eroded, blurred mask, w_edge = √area / 20 ([utils.py#L113-L136](https://github.com/guanjz20/StyleSync/blob/d7abd98/utils.py#L113-L136)). V |
| **TalkLip** ([2303.17480](https://arxiv.org/abs/2303.17480) v1; [repo](https://github.com/Sxjdwang/TalkLip/tree/7ed53ee) 7ed53ee, 2023-11) | Lower half of a 96² box crop (`train.py#L318-L319`). V | 5-frame window from another start in the same utterance, unmasked; test: the first frame. V | Code: L1 on the whole face; lower-half GAN 0.07; AV-HuBERT lip-reading cross-entropy 1e-5 on the real video with the generated crops pasted in; audio-visual InfoNCE 1e-3 ([train.py#L484-L493](https://github.com/Sxjdwang/TalkLip/blob/7ed53ee/train.py#L484-L493)). The paper gives no weights. V | No. V | Hard paste. V |
| **Diff2Lip** ([2308.09716](https://arxiv.org/abs/2308.09716) v1; [repo](https://github.com/soumik-kanad/diff2lip/tree/0655a45), inference only) | Lower half of a 128² box crop, filled with noise (§4). V | One random frame, "never the input frame … otherwise there could be information leakage" (§3.2). Inference: the same frame. V | Noise MSE on the masked region, L2 on x̂₀, SyncNet, LPIPS, sequence PatchGAN; weights ?. V | No. V | Hard composite and box paste ([generate.py#L267-L274](https://github.com/soumik-kanad/diff2lip/blob/0655a45/generate.py#L267-L274)). V |
| **MuseTalk 1.5** ([2410.10122](https://arxiv.org/abs/2410.10122) v3; [repo](https://github.com/TMElyralab/MuseTalk/tree/c7513c2) c7513c2, 2026-11-30) | Fixed lower half of the 256 crop. The crop's bottom is the chin plus a random margin N(10, 10) clipped to [0, 20] ("DMS"), so the line's height relative to the nose varies ([train.py#L270-L276](https://github.com/TMElyralab/MuseTalk/blob/c7513c2/train.py#L270-L276), `dataset.py#L88-L129`). V | One unmasked frame, same video, ≥ 5 frames away, pose-similar and lip-dissimilar ([sample_method.py#L201-L226](https://github.com/TMElyralab/MuseTalk/blob/c7513c2/musetalk/data/sample_method.py#L201-L226)). Inference: the same frame. V | Against the same frame: L1 × 1 and VGG × 0.01 on the whole crop; stage 2 adds face and mouth LSGAN × 0.01 each plus feature matching, and a 16-frame SyncNet × 0.05 on the lower half (`train.py#L321-L419`). **Code vs paper:** λ_adv 0.1 and WGAN in the paper; 0.01 + 0.01 and LSGAN in code. V | No. V | BiSeNet parsing, keep the lower 50% of a 1.5× box, Gaussian blur at 5% of its width; no colour step ([blending.py#L35-L93](https://github.com/TMElyralab/MuseTalk/blob/c7513c2/musetalk/utils/blending.py#L35-L93)). V |
| **LatentSync 1.6** ([2412.09262](https://arxiv.org/abs/2412.09262) v2; [repo](https://github.com/bytedance/LatentSync/tree/a229c39) a229c39, 2025-06-20) | A fixed mask image on an aligned crop: 40.7% of pixels, rows at 37-95% of height. "The position and shape of the mask are fixed" (§3.1). V | 16 unmasked frames from a window of the same video that does not overlap the target (`unet_dataset.py#L69-L85`); inference: the current frames. V | Against the same clip: noise MSE × 1, LPIPS on the lower half × 0.1, TREPA × 10, StableSyncNet × 0.05 ([train_unet.py#L359-L420](https://github.com/bytedance/LatentSync/blob/a229c39/scripts/train_unet.py#L359-L420)); no GAN. The paper gives no weights. V | No. V | Hard composite in the crop, then inverse affine with an eroded, blurred rectangle; no colour step ([affine_transform.py#L44-L92](https://github.com/bytedance/LatentSync/blob/a229c39/latentsync/utils/affine_transform.py#L44-L92)). V |
| **KeySync** ([2505.00497](https://arxiv.org/abs/2505.00497) v1; [repo](https://github.com/antonibigata/keysync/tree/5e2503b) 5e2503b, 2026-01-23) | A box per frame: landmark extent left to right, from above the nose (landmark 28) to the image bottom (§3.2; [data_utils.py#L150-L184](https://github.com/antonibigata/keysync/blob/5e2503b/sgm/data/data_utils.py#L150-L184)). V | One unmasked identity frame, dropped 10% for guidance. In the shipped config it is the first target keyframe. V / I | Latent L2 inside the mask only, plus pixel L2 on one decoded frame. No sync, GAN or LPIPS; App. F rejects LPIPS because it makes the mouth "deviate too much from the rest of the image". V | No. V | Latent composite, whole frame decoded; no paste-back. V |
| **OmniSync** ([2505.21448](https://arxiv.org/abs/2505.21448) v2; no code) | Nothing: mask-free. V | Another segment of the same video. For high-noise steps, MEAD pairs with "nearly identical head poses" and different lips (App. A). V | Flow-matching MSE against the target clip only. V | Conditioning from another segment; the target is one real clip. V | None described; inference starts from the noised source. V |
| **JoyGen** ([2501.01798](https://arxiv.org/abs/2501.01798) v1; [repo](https://github.com/JOY-MM/JoyGen/tree/e041bbb)) | Fixed lower half of a 256 crop, plus a 3DMM depth map of the mouth as input. V | A random frame ≥ 5 frames away; inference: the same frame. V | L1 latent + L1 pixel on the lower half. **Code vs paper:** weights swapped (paper 2 / 1, code 1 / 2). V | No. V | MuseTalk v1.0's parsing blend. V |
| **FlashLips v3** ([2512.20033](https://arxiv.org/html/2512.20033v3); no code) | A "lower-face pixel mask" (§3.1.3); shape and size not stated; the figures show a rectangle (PAPER.md §7). V / ? | "A reference frame from the same video, sampled t frames apart" (§3.1.1). Masked or not: ?. V | Eq. 9 against the same frame x_src: latent L1 0.1, masked latent 0.1, pixel L1 in the lower-face mask 10, lips 100, VGG 50, VGGFace 5. V | No, in R_φ. LipsChange pairs are S → S̃ (2/3) and S̃ → S (1/3): the input or the target is synthetic, never a mix (App. A.2). V | None described; inference is mask-free (PAPER.md §4.1). V |
| **ComplexSync** ([2609.29225](https://arxiv.org/html/2609.29225) v1; [repo](https://github.com/Playmate111/ComplexSync/tree/58f99eb1ca043750fd4fb3a2be9d1f01b094112b), inference only) | Training mask ?. Inference code: a box from each frame's landmarks (nose 28 to h − 60), used instead of the fixed mask when landmarks exist (`util/util.py#L173-L207`). V | Sync stream: "a single reference frame" chosen at random (§3.1). Inference: each frame's own face. V | Sync stream: StableSyncNet on a one-step x̂₀, training only audio and temporal layers. Fidelity stream: ε-MSE 1.0 + VGG 1.5. Periodic weight averaging. A relational Gram-matrix term for other audio (§3.1-3.3). V | Yes, other audio: the face is judged only through Gram-matrix relations, not pixels (§3.3). V | Mask dilated and blurred (σ 10), then a hard inset polygon on inverse affine; no colour step. V |
| **Lip Forcing** ([2606.11180](https://arxiv.org/html/2606.11180) v1; [repo](https://github.com/cvlab-kaist/LipForcing/tree/fc864771eb347ca3ccaaef9c0b583ff6ccc9f184) 2026-07-07) | LatentSync's fixed mask on aligned 512 crops. V | **Code vs paper:** the paper says a random frame of the clip; the code takes the first latent of the target clip itself (`omniavatar_diffusion_forcing.py#L133-L134`). V | Teacher (paper): velocity MSE with mouth weight 2.0, SyncNet 0.05, LPIPS 0.15, TREPA 10. Student: DMD plus a SyncNet reward. V | No. V | Mouth-only blend in the crop, inverse warp with an eroded Gaussian feather; no colour step. V |
| **VidDub** ([2611.03404](https://arxiv.org/html/2611.03404) v2; [repo](https://github.com/LAW1223/VidDub/tree/175ec80a7b02292c0d374f2c9cdc4374cc1efea8) 2026-12-04) | A rectangle from landmarks (nose to chin + 0.1 face height, cheek to cheek), unioned over the 81-frame clip ([s02_make_clips.py#L24-L69](https://github.com/LAW1223/VidDub/blob/175ec80a7b02292c0d374f2c9cdc4374cc1efea8/data/s02_make_clips.py#L24-L69)). V | The widest-open-mouth frame outside the window; inference: the widest-open frame of the video. V | Same audio: flow-matching weighted 1 + 2M, sync 0.02, LPIPS 0.1, REPA 0.1. Other audio (30%): weight 1 − M, low noise only, no pixel or LPIPS, sync only ([train.py#L186-L199](https://github.com/LAW1223/VidDub/blob/175ec80a7b02292c0d374f2c9cdc4374cc1efea8/viddub/full_context/train.py#L186-L199)). V | Yes, other audio: the mouth is judged by sync only; outside the mask, by the real clip. V | LAB harmonisation from cheek anchors with a low-frequency field and a smoothstep feather, on by default ([color_harmonization.py](https://github.com/LAW1223/VidDub/blob/175ec80a7b02292c0d374f2c9cdc4374cc1efea8/viddub/full_context/color_harmonization.py)); window cross-fades. Not in the paper. V |
| **TBDub** ([2609.06144](https://arxiv.org/html/2609.06144) v1; [repo](https://github.com/TaoLiveAIGC/TBDub/tree/19e18e4ba8e2a19e6716cb38110ee2de1dae9bb3), inference only) | Nothing in the editor; the *reference's* mouth is degraded under a feathered mouth mask. V | The clip redrawn by a dubbing model with other speech; relighting, colour temperature and background changes on the conditioning only. V | Weighted flow matching (face, mouth, temporal weights ?), then DMD2. V | Target: the real clip. The other mouth is on the input side. V | Border latents replaced from the source; LAB mean/std transfer over the crop; 16 px inner blend and 8 px paste edge ([video_utils.py#L42-L221](https://github.com/TaoLiveAIGC/TBDub/blob/19e18e4ba8e2a19e6716cb38110ee2de1dae9bb3/video_utils.py#L42-L221)). Not in the paper. V |
| **X-Dub** ([2512.25066](https://arxiv.org/html/2512.25066v2) v2; [repo](https://github.com/KlingAIResearch/X-Dub/tree/d4dac9603f80a35e525a121259096cd08994baa7), inference only, public model differs) | The editor: nothing. The inpainter that builds its data: a lower-half 3DMM mask with jaw opening capped at 0.4 (App. A.3). V | V_syn: the same clip with lips redrawn for other audio and the background restored by boundary fusion. Filters: mouth-landmark distance ≥ 1.0, ArcFace ≥ 0.85 (App. B.6). V | Weighted flow matching (lip weight 0.3); SyncNet, CLIP and ArcFace 0.05 each on x̂₀. V | Target: the real clip; the synthetic clip is the input. The same relighting is applied to both on about 5% of the data (App. B.4). V | Code: border latents, RGB mean/std colour transfer measured on unchanged pixels, 16 px inner blend, 8 px paste edge ([utils.py#L53-L204](https://github.com/KlingAIResearch/X-Dub/blob/d4dac9603f80a35e525a121259096cd08994baa7/utils.py#L53-L204)). V |
| **UniSync** ([2603.03882](https://arxiv.org/html/2603.03882) v1; no code) | Nothing in training; pose keypoints as a condition. V | The unmasked source video. V | Weighted MSE only. V | No. V | Latents outside the mouth replaced by the noised source for the first 80% of steps, then a Gaussian composite with a dilated, blurred mouth mask. Without it, LSE-C 5.091 → 4.390 (Table 3). V |
| **LiveSync** ([2610.23558](https://arxiv.org/html/2610.23558) v1; no code) | A mouth-centred rectangle; size ?. V | A pseudo tuple: the real target outside the mask, a mouth generated for other audio inside; filtered by SyncNet, ArcFace, HyperIQA. V | L1 and mask-weighted L1, LPIPS, SyncNet, two WGAN-GP critics (lower face, lips); weights ?. V | Target: the real frame; the other mouth is on the input side. V | Hard paste of the masked region. V |
| **EfficientSync** ([2608.18832](https://arxiv.org/html/2608.18832) v1; no code) | A fixed large mask in a landmark-based 416 × 320 crop; a background frame (an adjacent frame in training). V | 3-7 warped references from 100 candidates. V | Hinge GAN, VGG, mouth LPIPS, SyncNet, TREPA; weights ?. V | No. V | A learned fusion module; its Fig. 9 shows seams without it. V |
| **Lip-reader LatentSync, one character** ([2612.05183](https://arxiv.org/html/2612.05183v1) v1, 2026-12-03; code on request) | LatentSync's fixed mask, 512 crops. V | The reference latents are the target latents. V | ε-MSE 3; auto_avsr lip reading 0.05 on a 96 px mouth crop; L1 + LPIPS 0.6 on a 128 px mouth crop; a temporal term 5 that also penalises over-articulation. Training decodes and pastes as inference does. V | No. V | LatentSync's. V |

What the table shows:
- **No row has a mixed target.** Twenty methods, and no pixel target is ever a mix of two frames. The rows marked "Yes" or "Target: the real clip" keep a single real target and move the second source into the input or the conditioning. V
- **The masks fall into two groups.** Fixed regions of an aligned crop: Wav2Lip, TalkLip, Diff2Lip, MuseTalk, JoyGen, LatentSync, Lip Forcing, StyleSync. Masks drawn per frame or per clip from landmarks: KeySync, VidDub, ComplexSync, X-Dub's inpainter. The second group bounds the mask to stop jaw leakage: KeySync runs to the image bottom, VidDub takes the union over the clip, X-Dub caps the jaw opening. V
- **Colour correction is a 2026 addition.** It appears only in code: VidDub, TBDub, X-Dub. No paper among the 20 describes one. V

---

## 3. How each stops the model copying the reference's mouth (ticket item 2)

ADR-002 added cross-reconstruction because the editor ignored z_lips under self-reconstruction. The literature names the same failure:
- LatentSync calls it "shortcut learning": the model predicts the lips from "visual information around the lips" and ignores audio (§1). V
- VideoReTalking: without neutralisation, the lips are "still moving even when the audio is silent" (Fig. 4). V

| Mechanism | Who | Evidence | For one character? |
|---|---|---|---|
| Reference from another time, never the target frame | Wav2Lip, Diff2Lip, MuseTalk, LatentSync, JoyGen, DINet, StyleSync, VideoReTalking | Diff2Lip §3.2 gives leakage as the reason. V | Yes. Every one is within one video. V |
| Pose-similar, lip-dissimilar reference | MuseTalk 1.5 | HDTF LSE-C 6.53 vs 4.41 for a random frame (Table 3). V | Yes. I |
| Reference mouth degraded or neutralised | TBDub (degraded), VideoReTalking (D-Net to a template expression), this repo (blur, σ ≤ 15, p 0.8) | VideoReTalking Table 3, + D-Net: LSE-C 3.764 → 4.518. V | Yes. D-Net needs a 3DMM fit, which works on one face. I |
| Synthetic reference, real target | X-Dub, TBDub, LiveSync, FlashLips S̃ → S | LiveSync "w/o Pair": FID 16.6 → 28.5, Sync-C 9.14 → 8.94 (Table 2). X-Dub mask-free vs mask model: Sync-C + 6.4% (§4.1). V | Yes, if the editor itself makes the pairs (FlashLips does). I |
| A large, fixed, or jaw-bounded mask | LatentSync, KeySync, X-Dub, MuseTalk (DMS) | KeySync Table 4: LipLeak 0.38 (mouth-only mask) → 0.16 (its box). LatentSync Fig. 2: larger masks raise sync. V | Yes. V |
| A sync or lip-reading expert on the output | Wav2Lip, LatentSync, MuseTalk, Diff2Lip, StyleSync, TalkLip, VidDub, X-Dub, 2612.05183 | §5. LatentSync: Sync conf 4.6 without SyncNet, 8.9 with it in pixel space (Table 2). V | Yes. 2612.05183 trains on one MetaHuman. V |
| Mouth loss masked out on mismatched samples, sync only | VidDub | + 0.833 cross Sync-C (Table 17). V | Yes: other audio of the same speaker. I |
| Two streams with separate parameters | ComplexSync | Fidelity stream only: Sync-C 1.18, LipLeak 0.3116; dual: 6.95 (Table 3). V | Untested. ? |
| Cross-identity data | FlashLips (lips poses "borrowed across identities", §5; use in training not confirmed), OmniSync (MEAD pairs within one identity) | V | No. FlashLips' borrowing needs other people. I |

For this repo:
- The reference blur already covers the "degraded reference" row. V
- The reference pool's k-means picks mouth-open frames on purpose (`reference_selection.py`). V. MuseTalk does the opposite: it picks a reference whose lips *differ* from the target's. I
- The cross sample breaks the first row: its reference is the target frame B. V
- **Not used here yet:** pose-similar, lip-dissimilar sampling; a large fixed mask; an expert loss; synthetic-reference pairs. V (code read)

---

## 4. How each avoids a seam or a colour step (ticket item 3)

**In the training targets.**
- Every method takes its targets from one frame or clip, so the target itself never has a seam (§2). V
- Two methods augment colour so that the editor cannot take its light from the conditioning:
  - X-Dub relights input and target the same way, on about 5% of the data (App. B.4). V
  - TBDub relights and recolours the conditioning only, and keeps the target clean. V
- A cross sample in this repo is the only target here with a seam built in: A inside, B outside. I

**In the loss.**
- **Losses over the whole crop**, unmasked part included, make the editor regenerate the whole crop consistently: Wav2Lip (L1, whole face), MuseTalk (L1 and VGG, whole crop), DINet (VGG and GAN, whole crop), StyleSync. V (§2), effect I
- **A loss on a band around the seam.** VidDub's causal variant has a "keep" L1 outside the mask, within about 16 px of the mask box ([quality.py#L28-L39](https://github.com/LAW1223/VidDub/blob/175ec80a7b02292c0d374f2c9cdc4374cc1efea8/viddub/causal/quality.py#L28-L39)). V. AUDIT C4 found the weakest supervision in exactly that band here. V
- **Discriminators** on the lower face or the whole face: see 1.8. V
- **Gradient-domain losses:** none in lip-sync or face editing. Deep Image Blending and GP-GAN are image-blending methods (1.9). ?
- **A warning about perceptual losses:** KeySync rejected LPIPS because it "causes the mouth region to deviate too much from the rest of the image" (App. F, Fig. 17). V

**At compositing**, where nearly all the seam handling happens:

| Technique | Who |
|---|---|
| Hard paste of a box | Wav2Lip, DINet, TalkLip, Diff2Lip, LiveSync. V. Users report the box ([Wav2Lip #415](https://github.com/Rudrabha/Wav2Lip/issues/415)). V |
| Eroded, Gaussian-feathered mask on inverse affine | StyleSync, LatentSync, Lip Forcing, ComplexSync. V |
| Face parsing, lower half, Gaussian feather | MuseTalk, JoyGen. V. MuseTalk's supplement says "minor seams might be visible" (§5). V |
| Laplacian-pyramid blend with a parsing mask | VideoReTalking. V |
| Feathered composite inside a jaw-and-brow hull | IP_LAP. V |
| Border latents replaced from the source before decoding | TBDub, X-Dub (code), UniSync (paper). V |
| Colour transfer before paste | VidDub (LAB field from skin anchors), TBDub (LAB mean/std), X-Dub (RGB mean/std on unchanged pixels). V |
| No compositing, whole-frame decode | KeySync, FlashLips (mask-free), OmniSync. V |

What this means for EX-19:
- The RS-05 ticket says Wav2Lip, MuseTalk and LatentSync "do not show a seam". They do not avoid it in training. They never face the A/B conflict, and they handle the seam at paste-back. Users still report seams for two of them: Wav2Lip ([#415](https://github.com/Rudrabha/Wav2Lip/issues/415)) and MuseTalk ([#81](https://github.com/TMElyralab/MuseTalk/issues/81)). V
- So what the literature offers for the seam is compositing ([EX-04](../experiments/tickets/EX-04-lab-colour-harmonisation-after-decoding/README.md), [EX-05](../experiments/tickets/EX-05-source-latents-outside-the-mouth/README.md), [EX-07](../experiments/tickets/EX-07-compositing-where-the-seam-sits/README.md)). It offers no loss for a mixed target. I

---

## 5. Supervising the mouth's shape apart from its appearance (ticket item 4)

**Lip-reading experts.**
- TalkLip ([2303.17480](https://arxiv.org/abs/2303.17480), Table 1, LRS2):

  | Variant | WER | LSE-C |
  |---|---|---|
  | L1 only | 116% | 5.93 |
  | + GAN | 104% | 7.09 |
  | + lip-reading loss | 46% | 7.58 |
  | Full | 23% | 8.53 |
  | Real video | 24% | 8.25 |

  It warns that the model learns "more standard lip movement than natural" (§4.2). V
- 2612.05183, one character (Table 3): auto_avsr WER 67.8% without the reader, 20.9% with it; stock LatentSync 53.9%. The mouth L1 + LPIPS term changed colour (ΔE 3.41 → 2.84), not readability. The readers are "blind" to flicker and a smudged mouth interior. V
- SadTalker removes its lip-reading term: LSE-C 7.290 → 6.993. SelfTalk removes its: LVE 4.249 → 4.917 (3D). EMOTE's ablation is qualitative ("a geometric loss alone is insufficient"). V ([2211.12194](https://arxiv.org/abs/2211.12194) Table 3, [2306.10799](https://arxiv.org/abs/2306.10799) Table 4, [2306.08990](https://arxiv.org/abs/2306.08990) §6.2)

**Sync experts.**
- Diff2Lip, reconstruction only: "good image quality but no lip-sync". Sync_c 0.633 → 6.336 with SyncNet; LMD 3.47 → 3.12 (Table 1). V
- LatentSync: Sync conf 4.6 → 8.9 (Table 2). V
- StyleSync without its sync loss: Syncconf 8.25 → 7.41, LMD 1.47 → 1.55 (Table 3). V
- MuseTalk: the SyncNet loss "enables the model to close the mouth during silent periods but results in blurry lip movements" (Fig. 4(c)). V
- SyncTalkFace's visual-to-visual lip-feature loss gives small gains: LMD 1.440 → 1.387 ([2211.00924](https://arxiv.org/abs/2211.00924) Table 1). V

**Landmarks and mouth-opening ratios.**
- IP_LAP supervises lip and jaw landmarks in a separate stage. Its renderer has no landmark loss on its output. LipLMD 0.0129 vs Wav2Lip 0.0200; no ablation removes the landmark stage (Tables 1, 4). V
- LivePortrait re-measures the lip-open ratio on its output and compares it with the target (Eq. 6); no numbers. V
- Imitator adds a lip-contact loss for /m b p/ (3D, qualitative). V

**Re-encoding the output (cycle consistency).**
- GANimation, StarGAN v2 and MegaPortraits re-encode their output and compare it with the driving code. MegaPortraits uses this against appearance leakage: without it, FID 28.6 → 34.8 ([2207.07621](https://arxiv.org/abs/2207.07621) §4.6). V
- No lip-sync editor does it. ? ADR-002 rejected it here as "more complex, doesn't add value", without a test. V

**Pseudo ground truth by warping or colour transfer.**
- FSGAN trains toward a Poisson-optimised composite (Eq. 11). V
- ReliableSwap, X-Dub, SyncAnyone, LiveSync and TBDub put synthetic data on the *input* side and keep a real frame as the target. V
- ReliableSwap measured the cost of blended data: FID 7.28 → 17.45 (Table 9). V
- Self-Blended Images, a deepfake detector: removing source/target colour augmentation drops AUC 93.18 → 70.68 (Table 5). Blend and colour mismatches are easy for a network to learn. V
- No lip-sync paper builds a target by TPS warping or by Reinhard/LAB transfer. ?

**Does any of these show more mouth motion than a pixel loss?**
- None measures opening amplitude with and without the loss. ?
- They show better sync and readability: TalkLip, Diff2Lip, LatentSync, StyleSync, 2612.05183, VidDub. V
- Readability is the closest proxy for amplitude: a muted mouth reads badly. I
- Sync scores can reward exaggeration:
  - Wav2Lip's Sync-C beats real video (LANDSCAPE.md §3.2). V
  - VidDub: Sync-C "rewards … sometimes exaggerated mouth motion" (App. H). V
  - 2612.05183: SyncNet disagrees with both lip readers. Stock LSE-C is 8.35 against the final system's 6.45 (Table 8). V

**For this repo.**
- Stage 1 samples single frames. So a sync or lip-reading expert needs clip sampling (5-16 frames) or the end-to-end fine-tune (EX-11, EX-15). I
- The per-frame options:
  - a frozen copy of the lips encoder (cycle);
  - a differentiable landmark or opening regressor.
- MediaPipe blendshapes on the output are not differentiable. I

---

## 6. Evidence on the muted mouth itself (ticket item 5)

| Source | What it measured | Cause it names, and fix |
|---|---|---|
| Wav2Lip §3.1 ([2008.10010](https://arxiv.org/abs/2008.10010)) | "The lip region corresponds to less than 4% of the total reconstruction loss". The network "begins morphing lips only at around half-way (~11th epoch)". V | A pixel loss is "a weak judge of lip-sync". Fix: a frozen sync expert. V |
| KeySync §5.1, Tables 1 and 4 ([2505.00497](https://arxiv.org/html/2505.00497v1)) | "Most methods produce minimal lip movement or fail to open the mouth sufficiently." LipLeak = share of frames with mouth aspect ratio > 0.25 under silent audio: TalkLip 0.66, DiffDub 0.56, LatentSync 0.33, IP_LAP 0.28, Diff2Lip 0.25, KeySync 0.16. V | Leakage from the visible face. Fix: the larger mask (Table 4). V |
| StyleSync §4.3 ([2305.05445](https://arxiv.org/abs/2305.05445)) | After personalised training on one video, "the mouth opening is less obvious than in the generalized model". Syncconf 8.25 → 7.26, LMD 1.47 → 1.15 (Table 3). V | Not analysed. It is the closest published case to ours: one identity, less opening. I |
| 2612.05183 §8 | The lip solvers under-articulate, and articulation was scaled × 0.85. The generated mouth interior is nearly black: interior/cheek brightness 0.12-0.34 vs 0.79-0.86 for real footage. V | A lip-reader loss plus a temporal term. V |
| TBDub Table 2 ([2609.06144](https://arxiv.org/html/2609.06144)) | "Response Mouth PSNR": how little the mouth changes when the audio changes (higher means more conservative). LatentSync 30.98, the most conservative, yet the highest LSE-C (7.76); KeySync 22.61. V | Sync metrics do not show conservatism. I |
| OmniSync Table 4 | Low audio guidance gives "under-articulated lip movements": LSE-C 4.16 against 7.06. V | Spatially weighted guidance. V |
| DynaForcing ([2608.17707](https://arxiv.org/abs/2608.17707) Table 1) | Dyn-Deg 0.31 → 0.73, Sync-C 7.03 → 7.68. V | Reverse-KL distillation collapses to static motion. Fix: ground-truth-anchored rollouts, a motion reward, reference perturbation. V |
| PD-GS ([2608.05218](https://arxiv.org/abs/2608.05218)) | Regression gives "averaged mouth configurations" and "under-shoot closure amplitudes"; no amplitude metric. V | Phoneme tokens. V |
| CodeTalker, MeshTalk, FaceFormer, Imitator (3D) | MeshTalk: VOCA gives "muted expressions", and a continuous latent "collapses towards mean expressions". Imitator: reconstruction alone learns "an averaged facial expression … improper lip closures". V | Discrete motion priors; a lip-contact loss. V |
| Mathieu et al. ([1511.05440](https://arxiv.org/abs/1511.05440) §2) | An L2 optimum is the average of the possible outcomes. V | Adversarial and gradient-difference losses. V |
| LongCat-Video-Avatar 1.6 ([2611.18822](https://arxiv.org/abs/2611.18822)) | The opposite failure, exaggerated openings. It warns that cutting motion "can suppress necessary speech dynamics". V | RL post-training. V |
| PVSync ([2610.09223](https://arxiv.org/abs/2610.09223)) | Agreement with human rankings of 13 models: Spearman 0.83, against 0.34 for LSE-C. V (abstract) | A metric, not a fix. Code not released. V |

Nobody reports the ratio of generated to real mouth opening for a 2D editor. ? EX-01's mouth-opening ratio would be new. I

For this repo, the evidence points at three mechanisms besides the whole-image term. All are inferred and can be tested:
1. An L1 and perceptual objective learns the conditional mean of the mouth (Mathieu, MeshTalk, Imitator).
2. Training on one identity reduces opening (StyleSync §4.3).
3. Visible context leaks the source frame's own mouth state (KeySync, LatentSync). In this repo that context is the reference (1.1) and, possibly, the hole's outline (1.4).

---

## 7. Notes on EX-19, its visual, and this repo's code

**Where this contradicts EX-19's framing or the visual.**
1. **The ticket's example.** It says Wav2Lip, MuseTalk and LatentSync show no seam. They never train on a mixed target, and they handle the seam at compositing. Users still report seams for Wav2Lip and MuseTalk (§4). V
2. **The way out.** The visual's §8 says the way out is to build a target with A's shape and B's appearance, or to judge shape and appearance separately. The literature's main route is different: no mixed target at all. Either keep a real target and put the other source on the input side (X-Dub, TBDub, LiveSync, FlashLips S̃ → S), or drop the mouth's reconstruction loss on the mismatched sample and judge shape only (VidDub). V (§2)
3. **The reference.** It is B with its mouth visible. That is a second pull toward B's mouth, separate from the VGG term, and every EX-19 variant keeps it.
   - EX-19's history says ADR-002's second January bug "was fixed the same day". That fix fed B with its mouth *masked* (ADR-002, "Root Cause #2"). The current code feeds B unmasked, by design (`training_strategy.py:315-318`, `:364-372`). V
4. **The hole.** EX-19 discusses whether A's lips fall inside B's hole. The hole's own outline follows B's jaw and mouth width, and may be a third pull toward B's mouth (1.4). I
5. **Variant 3.** A + blur(B) − blur(A) over the whole hole carries B's mouth into the target at low frequency (1.7). I
6. **Variant 5.** "Appearance against B everywhere" keeps the incumbent's pull inside the hole. VidDub drops the in-hole appearance target on such samples instead (1.2). V/I
7. **The discriminator.** The visual lists "a discriminator on the seam" as "rejected in ADR-002 as unstable". ADR-002 gives no test. Most of the editors read here use one at weights 0.01-0.25 (1.8). V
8. **The strategy names.** The visual names a `cross_recon` strategy. `create_strategy` accepts only `self_recon` and `alternating` (`training_strategy.py:480-484`). Cross samples exist only inside `alternating`. So EX-18's cross-only arm needs a code change. V
9. **Broken links.** RS-05 and EX-19 link to `EX-04-lab-colour-harmonisation-at-inference`. The folder is `EX-04-lab-colour-harmonisation-after-decoding`. V

**What may be bugs in this repo's code** (not fixed; for the bugs epic to confirm under [D1](DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)):
1. **Every DataLoader worker draws the same references and flips.**
   - `VisualEditorDataset` holds its own `np.random.RandomState(42)` (`scripts/data/visual_editor_dataset.py:75`). It draws the reference (`:204`) and the flip (`:212`) from it.
   - The loaders set no `worker_init_fn` (`scripts/training/train_stage1.py:120-136`). PyTorch reseeds numpy's global generator in each worker, not an instance like this one. So every worker starts from the same state and makes the same draws per item.
   - The comment at `:72-74` says the workers "advance independently". They advance identically.
   - The effect is small, I. With 8 workers (`exp_c.yaml:18`), the 8 batches in flight share one sequence of reference choices and flips, and so share their cross-sample B frames. Not in AUDIT.md or the bug tickets. V (code read) / I (effect)
2. **BUG-03 takes a cross-specific form.**
   - In a cross sample, `z_masked` is a fresh encoding of the flipped, masked B (`training_strategy.py:361-362`).
   - The outside-the-hole latent target and the reference latent `z_ref` come from the pre-computed latent, flipped in latent space (`visual_editor_dataset.py:239-243`; `training_strategy.py:359-360` only encodes when it is `None`).
   - So in flipped cross samples, the outside L1 asks the editor to turn a correct latent into a wrong one, outside the hole. That is a colour mechanism of its own: AUDIT E02 measured ΔE 4.8 for a latent flip, against 1.4.
   - [BUG-03](../bugs/tickets/BUG-03-the-flip-augmentation-is-wrong-for-latents-and-blendshapes/README.md) describes self samples, where input and latent target are wrong together. Its fix covers this case too. Its tests should include a cross sample. V (code read) / I
3. **A docstring cites a record that does not exist.** `CrossReconStrategy` and `AlternatingStrategy` cite "ADR-006" (`training_strategy.py:308`, `:387`, `:392`). The old records stop at ADR-005. Documentation only (the BUG-15 class). V

**Which ticket each finding belongs to.**

| Finding | Ticket |
|---|---|
| Reference of a cross sample (1.1) | EX-19, with EX-10 |
| Shape-only judging of cross samples (1.2) | EX-19 variant 5, with EX-11 for an expert |
| Self-reconstruction with the literature's anti-copy mechanisms (1.3) | EX-18, EX-10, EX-11 |
| Mask outline and crop alignment (1.4) | EX-09 |
| Matched pairs (1.5) | EX-19 variant 2 |
| Harmonisation after a region split (1.6) | EX-04, EX-07 |
| Discriminator (1.8) | EX-19 (new variant) |
| Worker RNG; BUG-03's cross form; ADR-006 | bugs (BUG-03, BUG-15, new) |

---

## 8. Gaps

- **Unreleased training code.** Training code is missing for VideoReTalking, StyleSync, Diff2Lip, ComplexSync, TBDub, X-Dub, OmniSync, UniSync, LiveSync and EfficientSync. Their training facts are from the papers. Several loss weights are not published (?).
- **No amplitude metric anywhere.** No 2D editor reports generated-to-real mouth-opening amplitude, or amplitude with and without a shape loss. ?
- **Untested ideas.** No lip-sync paper uses a gradient-domain loss, a colour-transferred target, or a seam-band discriminator. ?
- **FlashLips v3 leaves gaps.** It does not say whether the Stage 1 reference's mouth is masked, nor the mask's shape. It does not confirm that cross-identity lips poses are used in training. ?
- **This repo was not measured.** Whether the hole's outline predicts jaw opening here (1.4) needs the character data, which RS-04 is preparing. I
- **Agent-read sources.** The VidDub and MuseTalk code lines relied on in §1 were re-read for this document. The other per-method line references come from the parallel reading passes and were not each re-opened.
