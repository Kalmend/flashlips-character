# RS-07: What LipsChange is for, and whether it is for one character

| | |
|---|---|
| **Type** | Research |
| **Depends on** | |
| **Related** | [BUG-21](../../../bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md) (the rehearsal on Union hole #1, EMA 29), [EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) (the first LipsChange run), [RS-08](../RS-08-why-our-lipschange-moves-the-mouth-less/README.md) (our implementation), [PAPER.md](../../PAPER.md) §4.4 and its addendum, [RECIPE.md](../../../RECIPE.md) (the LipsChange row) |
| **Baseline** | `dev` @ `da37653` |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-13), Opus subagent: LipsChange is for running without a mask (no segmentation, fewer glitches, better image quality), not for bridging self- and cross-driven. The paper's one comparison (Table C.5) shows cross-audio sync equal or a little lower with it. For one character with a fixed hole only the appearance half holds; the sources suggest real targets, far lips vectors or a sync loss if it is to help the motion |

## Motivation

Oliver (2026-12-13), on the rehearsal's result: "If LipsChange's goal was to bridge the gap from self-driven to cross-driven in original paper, maybe it doesnt make sense for us. Or at least it should improve the cross driven sync scores and motion. The colour win is very little in my book. Or perhaps our lipschange should differ in some way because we have a single character."

The rehearsal ([BUG-21](../../../bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md)): LipsChange fine-tuned from Union hole #1, EMA epoch 29 (a masked Stage 1 editor, the paper's R_φ) for 10 epochs. On the selection clip, cross-driven:

| | Union hole #1, EMA 29 | LipsChange |
|---|---|---|
| Lip colour ΔE | 3.59 | 1.44 |
| Seam ΔE inside the hole | 2.95 | 1.69 |
| Sync-C (the real footage: 7.95) | 6.34 | 6.08 |
| Spread ratio (1 = the driver's range of opening) | 0.822 | 0.781 |
| Closures made, of the driver's (MediaPipe) | 0.83 | 0.63 |
| Leak: r with the edited frame's mouth (lower better) | 0.148 | 0.181 |

The first LipsChange run ([EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md), Step 2) was no better cross-driven than its base either.

## What is asked

1. **The purpose the paper gives LipsChange**, quoted with its section (FlashLips, arXiv:2512.20033v3: §1, §3.1.2, §4, Appendix A.2 and C, and the CVPR copy if it differs). Is it to bridge self-driven and cross-driven, to remove the mask at inference, to fix appearance and stability, or something else?
2. **What the paper's numbers show it changes**: every table or figure that compares the mask-free LipsChange model with the masked reconstruction model, or with/without the self-refinement stage. Each metric, self- and cross-audio: sync (LSE-C/D or the like), FID/FVD, identity, the mouth's motion or expressiveness. Which improve, which do not, by how much. If no row separates them, say so.
3. **How the paper builds its pseudo-pairs**: the two directions and their shares, where the pair's lips vector comes from (v3 says lips poses can be borrowed across identities), and whether anything else in the paper depends on having many identities.
4. **Comparable schemes elsewhere**: published lip-sync or talking-face editors that train a mask-free (or unmasked-input) model on pairs their own masked model makes, or that use self-refinement, cycle or synthetic-pair training. What each reports the scheme fixes, especially sync and motion, and whether any works on one identity.
5. **Oliver's questions, answered plainly**, each with its evidence and a mark (below):
   - (a) Was LipsChange's goal to bridge the gap between self-driven and cross-driven?
   - (b) By the paper's evidence, should it improve cross-driven sync and motion?
   - (c) Does the case for it hold for one character, with a fixed hole (our editors use a fixed mask whose shape does not depend on the mouth, [EX-22](../../../experiments/tickets/EX-22-the-mask-must-not-tell-the-mouth/README.md)), or what in that setting changes it?
6. **What a single-character LipsChange could do differently**, as far as the paper and the literature suggest. RS-08 covers our code; here, only what the sources support.

## Out of scope

Training, running models, changing code. Our implementation beyond what point 3 needs to compare.

## How to read this

- **V**: verified in the source (the paper's text, table or figure, or a repo at a linked commit), with the section, table or line. **I**: inferred; the basis is given. **?**: not found or not published.
- The arXiv HTML extracts some maths with doubled characters ("11 million" for 1M, "KK" for K): read numbers in the tables and figures, or in the PDF.

## Done when

- [x] The paper's stated purpose, quoted (1), and every comparison it reports, with numbers (2).
- [x] The pseudo-pairs and their dependence on many identities (3).
- [x] Comparable schemes, with what each reports (4).
- [x] Oliver's three questions answered (5), and what the sources suggest for one character (6).

## What was found

Read on 2026-12-13. Sources: the v3 TeX source ([e-print](https://arxiv.org/e-print/2512.20033v3)), its [HTML](https://arxiv.org/html/2512.20033v3) and [Fig. 3](https://arxiv.org/html/2512.20033v3/main_scheme.png); the [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/html/Zinonos_FlashLips_100-FPS_Mask-Free_Latent_Lip-Sync_using_Reconstruction_Instead_of_Diffusion_CVPR_2026_paper.html) and its supplementary PDF; the first author's [thesis](https://doi.org/10.25560/130017), chapters 1, 5 and 6; the papers linked in §4. Every LipsChange passage quoted below has the same wording in the CVPR copy, and its Table C.5 has the same numbers. **V**

### Summary: Oliver's three questions

- **(a) Was LipsChange meant to bridge self-driven and cross-driven? No.** The paper's purpose is to run without a mask: no face segmentation at inference, edits kept to the lips, fewer mouth glitches and less flicker, better image quality and identity, "while maintaining lip–audio alignment". It never mentions a gap between self- and cross-driven. It does judge LipsChange mostly cross-audio, "the real use case", and its gains there are in appearance. **V**
- **(b) By the paper's own numbers, should it improve cross-driven sync and motion? No.** The paper's one comparison of the masked editor with LipsChange (Table C.5, Transformer) shows cross-audio LipScore (its lip-reading sync score) equal at K = 1 and 0.01 to 0.03 lower at every other K: 0.39 → 0.37 at the paper's K = 4. In the same rows FID falls 40%, FVD 57%, and identity rises 0.77 → 0.81. Self-driven LipScore jumps 0.53 → 0.71, so the self/cross gap widens from 0.14 to 0.34. The paper measures no mouth motion and no leak. **V** Our rehearsal has the same shape: colour much better, cross-driven sync a little worse (Sync-C −4% against the paper's LipScore −5%), and the motion and leak losses show because we measure them. **I**
- **(c) Does the case hold for one character with a fixed hole? Only its appearance half.** The main reason, no segmentation at inference, does not apply: a fixed hole needs none. The quality reason applies, and our run reproduced it (lip ΔE 3.59 → 1.44). Lacking other identities is not the problem: X-Dub builds its pairs from the same speaker on purpose. What one character with a fixed hole does change: two thirds of the targets are R_φ's output, which carries R_φ's muting and leak, and at inference LipsChange sees the edited frame's real mouth, which the hole hid. The related papers that report sync gains train on real targets only, most of them filter pairs for a large lip change, and the largest gain (X-Dub's) comes with an added sync loss. **V** (sources), **I** (application)

What the sources suggest for a single-character LipsChange is in §6. **I**

Terms used below:
- **R_φ** is the masked editor (ours: Union hole #1). **L_θ** is LipsChange, a copy of R_φ fine-tuned to edit the whole frame without a hole.
- **S** is a real frame. **S̃** is the same frame with its lips redrawn by R_φ for another lips vector. A **pseudo-pair** is an (input, target) pair: S → S̃ (real input, R_φ-made target) or S̃ → S (R_φ-made input, real target).
- The paper's **reconstruction** protocol corresponds to our **self-driven** and its **cross-audio** to our **cross-driven**. Unlike our Stage 1 scoring, the paper's numbers are end to end: Stage 2 predicts the lips vector from audio. **V**
- **LipScore**: the cosine similarity of a lip-reading network's embeddings of the generated mouth and of the real mouth that spoke the audio ([KeyFace §4.2](https://arxiv.org/html/2503.01715v2)). **FID**: how realistic the frames look. **FVD**: the same for video, including temporal stability. **ID / CSIM**: face-recognition similarity to the source person. **HyperIQA**: image quality without a reference. **Sync-C / LSE-C**: SyncNet confidence. **LMD**: lip-landmark distance to the real video. **V**

### 1. The purpose the paper gives LipsChange

| Where | What it says | Mark |
|---|---|---|
| Abstract | "To remove explicit masks at inference, we use self-supervision via mouth-altered target variants as pseudo ground truth, teaching the network to localize lip edits while preserving the rest." | V |
| §1 | "Our final editor runs *without* explicit mouth masks at inference. After reconstruction training, we self-refine by synthesizing mouth-altered variants and fine-tuning on symmetric source ↔ changed pairs, which focuses edits on the lips while preserving the rest of the frame without any external segmentation. Prior work established mask-free feasibility [OmniSync]; we instead create the supervision on-the-fly with the editor itself, avoiding dataset-constructed pseudo-pairs." | V |
| §1, contributions | "Mask-free self-refinement: no explicit mouth masks at inference; fewer mouth artifacts and a simpler pipeline." | V |
| §1, the cost it removes | Diffusion methods need "pre/post-processing such as explicit mouth masks or alignment to canonical templates [LatentSync, KeySync], which complicates real-time deployment and adds engineering overhead." | V |
| §3.1.2 | Fine-tuning on the pseudo-pairs "teaches the model to localize edits to the lips and preserve surrounding regions, eliminating the need for external segmentation". | V |
| §A.2, "Why two directions?" | S → S̃: "input matches inference (real frames), which preserves lip–audio sync; however, the target S̃ may contain minor artifacts from R_φ". S̃ → S: "target is clean (real S), which discourages artifacts; but the input is synthetic and does not match inference, so training *only* on this direction hurts sync/generalization." | V |
| §A.2, "Mixture" | "We tried various training strategies, but eventually" 2/3 S → S̃ and 1/3 S̃ → S. "Empirically, this preserves lip–audio alignment (same LipScore as the real → synth–only variant) while improving visual quality by avoiding propagation of reconstruction artifacts." | V |
| §C.1 | "To isolate the effect of removing explicit mouth masks … We treat reconstruction as a sanity check and focus primarily on cross-audio, which reflects the real use case of our model." Cross-audio: "Mask removal yields the largest improvements", FID and FVD fall, "indicating cleaner frames and substantially more stable motion" (temporal stability, measured by FVD, not mouth movement); "LipScore remains in the same range of 0.35-0.40, showing that lip–audio alignment is preserved. Qualitatively, mask-free models reduce mouth glitches and flicker while providing more stable backgrounds and facial detail." | V |
| §C.1, "Takeaway" | It "removes the need for segmentation at inference and consistently improves perceptual quality, temporal smoothness, and identity preservation, while maintaining lip–audio alignment comparable to or better than the masked baseline." | V |
| §6 | "self-refinement removing the need of masks at inference"; "a compact, disentangled control vector plus self-refinement are sufficient to localize edits to the mouth, avoid identity/background drift". | V |
| Thesis, ch. 1 p. 6 and ch. 6 p. 117 | "A self-refinement procedure further improves lip edits by removing reliance on masking"; "a mask-free self-refinement stage that sharpens lip edits without requiring external segmentation". Chapter 5 otherwise repeats the paper. | V |

Reading:
- The purposes, in the order of how often and how prominently they appear: (1) no mask, hence no segmentation or alignment step at inference, for speed and simplicity; (2) edits kept to the lips, the rest of the frame preserved; (3) better image quality, temporal stability and identity, fewer mouth glitches; (4) sync kept, not improved. **V** (quotes), **I** (the order)
- Nothing in the paper, the supplement or the thesis calls LipsChange a bridge between reconstruction and cross-audio, or expects it to raise cross-audio sync or mouth motion. Lip-shape leakage through the mask is not given as a reason either, although the other mask-free papers give it (§4). **V** (absence: the TeX source searched for cross, gap, leak and bridge)

### 2. What the paper's numbers show it changes

One table separates the masked editor from LipsChange: **Table C.5** (supplement), summarised in §C.1. It is end to end, driven by Stage 2 from audio, on 100 reconstruction videos and 100 cross-audio pairs from HDTF, CelebV-HQ and CelebV-Text. K is the number of reference lips vectors Stage 2 takes; the paper's main setting is K = 4 (the main Table 1 repeats the K = 4 rows). **V**

Transformer, with mask → mask-free, at K = 4:

| Metric | Reconstruction (self-driven) | Cross-audio (cross-driven) |
|---|---|---|
| LipScore ↑ | 0.53 → 0.71 (+0.18 to +0.20 at every K) | 0.39 → 0.37 (0 at K = 1; −0.01 to −0.03 at K = 4 to 32) |
| FID ↓ | 8.01 → 4.43 | 9.87 → 5.89 (−40%) |
| FVD ↓ | 57.93 → 12.31 | 68.10 → 29.40 (−57%) |
| HyperIQA ↑ | 73.27 → 74.06 | 73.23 → 73.84 |
| ID ↑ | 0.82 → 0.86 | 0.77 → 0.81 |
| PSNR ↑ / SSIM ↑ / LPIPS ↓ | 27.75 → 32.88 / 0.90 → 0.94 / 0.043 → 0.021 | not measured |

Cross-audio LipScore at K = 1, 4, 8, 16, 32: with mask 0.40, 0.39, 0.38, 0.35, 0.34; mask-free 0.40, 0.37, 0.35, 0.34, 0.32. **V**

What the table shows:
- **Cross-audio, appearance and stability improve a lot**, at every K: FID −40%, FVD −57%, ID +0.04, HyperIQA +0.6. **V**
- **Cross-audio sync does not improve.** Mask-free LipScore is never higher; it is equal at K = 1 and lower at K = 4 to 32. The paper gives no spread or confidence interval, so the small drops may be noise. Either way they do not support "comparable to or better than" for cross-audio; that holds only for reconstruction. **V** (numbers), **I** (noise)
- **The self/cross gap widens.** Reconstruction minus cross-audio LipScore at K = 4 is 0.14 with the mask and 0.34 without. In reconstruction the mask-free model is given the real frame, whose mouth already matches the audio; the paper calls that protocol "a sanity check". **V** (numbers, quote), **I** (that keeping the visible mouth explains the jump)
- **Mouth motion is not measured.** There is no opening, landmark-distance or leak metric for LipsChange. VBench's "Dynamic Degree" (whole-frame motion) is reported only for the final mask-free models against other methods (Table C.4). LipLeak, defined by four of the paper's own co-authors in KeySync ([2505.00497](https://arxiv.org/abs/2505.00497)), is not reported. **V**
- **There is no masked U-Net.** The U-Net is reported mask-free only; §C.1: "The mask-free U-Net follows the same trend". **V**
- **Other claims come without numbers.** §A.2's "same LipScore as the real → synth–only variant" and "only S̃ → S hurts sync" have no table. The commented-out to-do list in the v3 TeX source (`sec/4_experiments.tex`) has a struck-through item "Ablation: options for converting masked to non-masked model (e.g., far vectors, cycle-based, reference type)"; no such ablation is in any arXiv version, the CVPR supplement or the thesis. **V**
- **The user study** (§B) compares only the final mask-free models with other methods. **V**

The paper's pattern beside our rehearsal (cross-driven, selection clip, [BUG-21](../../../bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md)):

| | Paper: Transformer, K = 4 | Ours: Union hole #1, EMA 29 → LipsChange |
|---|---|---|
| Appearance | FID −40%, ID 0.77 → 0.81 | Lip ΔE 3.59 → 1.44, seam ΔE 2.95 → 1.69 |
| Sync | LipScore 0.39 → 0.37 (−5%) | Sync-C 6.34 → 6.08 (−4%) |
| Motion | not measured | Spread ratio 0.822 → 0.781, closures 0.83 → 0.63 |
| Leak | not measured | r 0.148 → 0.181 |
| Self-driven | LipScore 0.53 → 0.71, PSNR +5.1 dB | Mouth PSNR 27.4 → 30.2 dB |

Our result follows the paper's pattern. **I**

### 3. How the paper builds its pseudo-pairs

| Step | What v3 says or draws | Where | Mark |
|---|---|---|---|
| When | "Once the reconstruction model converges" | §3.1.2, §A.2 | V |
| The pair's lips vector | "we sample lips vectors" / "a sampled lips-pose vector". Fig. 3 (Mask Removal panel) feeds R_φ the lips vector of a **"Random mouth"**, encoded by the frozen lips encoder; the mouth drawn is another person's. §5: "with a well-disentangled vector, we can borrow lips-poses across identities to increase pose diversity". The sampling distribution is not given. | §3.1.2, §A.2, Fig. 3, §5 | V; distribution ? |
| Making S̃ | S̃ = R_φ(S; z_lips). Fig. 3: R_φ takes the reference frame, the masked real frame and the random mouth's lips vector. R_φ and the lips encoder carry the "frozen" mark. | §A.2, Fig. 3 | V |
| Directions | S → S̃ with probability 2/3, S̃ → S with 1/3. | §A.2 | V |
| What L_θ is given | The text does not say which lips vector each direction gets, or what goes in the reference slot. Fig. 3 draws the S̃ → S direction only: S̃'s latent feeds both of L_θ's image slots (frame to edit and reference), the real frame's own mouth gives the lips vector, and the loss is against the real frame. The inference panel feeds the frames to lip-sync into both slots, with no separate reference image. | Fig. 3 | V (figure), ? (text) |
| Loss | "the same objective as in Section 3.1.3": Eq. 9 (latent L1 0.1 + 0.1, lower-face pixel L1 10, lips L1 100, VGG 50, VGGFace 5). Which mask the masked terms use once there is no hole is not said. | §A.2, §3.1.3 | V; mask ? |
| Start | L_θ ← R_φ. | §3.1.2, §A.2, §A.3 | V |
| Budget | 200k iterations. AdamW, OneCycle 1e-4 → 1e-8, stated once for "Stage 1 (Reconstruction & LipsChange)". The batch of 32 is stated for the reconstruction phase; LipsChange's batch is not restated. | §4.2 | V; batch ? |
| Filtering of pairs | None described. | | V (absence) |

What in the paper depends on many identities:
1. **The pairs' pose diversity.** Borrowing lips poses "across identities" is the only reason §5 gives for a disentangled vector in self-refinement, and Fig. 3 draws a stranger's mouth. **V**
2. **The data.** Stage 1, LipsChange included, trains on about 500 h from MEAD, FEED, HDTF, NeRSemble, CelebV-Text, CelebV-HQ and a private set (§4.1). **V**
3. **The identity gain.** ID in Table C.5 is face-recognition similarity over 100 people. For one character it reduces to appearance fidelity: colour, teeth, skin. **I**
4. **The segmentation cost.** Per-frame masks and alignment cost time on in-the-wild video of many people. A fixed hole on an aligned crop of one character costs nothing extra. **I**
5. Whether the evaluation's cross-audio pairs drive one person with another person's audio is not stated (§4: "driven by a different clip"). **?**

The recipe itself (directions, loss, start from R_φ) has no condition on identities (§A.2). **V**

Against ours ([`lipschange_trainer.py`](../../../../../scripts/training/lipschange_trainer.py) at `da37653`):

| | v3 | Ours | Mark |
|---|---|---|---|
| R_φ while making pairs | Frozen (Fig. 3) | Frozen (lines 126-129) | V |
| The pair's lips vector | Sampled; a stranger's mouth in Fig. 3 | Another frame of the same character, from the same batch (lines 256-258) | V |
| Directions | 2/3 S → S̃, 1/3 S̃ → S | The same, drawn per sample (lines 265-271) | V |
| L_θ's reference slot | S̃ itself in Fig. 3; the frames to lip-sync at inference | The dataset's reference frame (lines 247, 282) | V (figure, code), ? (paper's text) |
| S̃ handed to L_θ | As a latent (Fig. 3) | R_φ's decoded image, encoded again (lines 196-210) | V (figure, code); effect ? |
| Budget | 200k iterations, OneCycle from 1e-4 | About 14k steps at batch 4, 5e-5 cosine ([EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md), BUG-21) | V |

Two corrections to [PAPER.md](../../PAPER.md)'s addendum, for whoever updates it: Fig. 3 does mark R_φ frozen during pair-making, and it does show where the pair's lips vector comes from (a random mouth of another person); only the distribution is unstated (addendum item 5). And "200k iterations at batch 32" (BUG-21, RS-08) assumes LipsChange keeps the reconstruction phase's batch, which v3 does not say. **V**

### 4. Comparable schemes elsewhere

Each trains on pairs that share everything but the lips, made by a model. None trains on one identity.

| Method | Who makes the pairs, and which side is synthetic | What it says the scheme fixes | Sync and motion numbers | One identity? |
|---|---|---|---|---|
| **X-Dub** ([2512.25066v2](https://arxiv.org/html/2512.25066v2)) | A mask-based DiT inpainter redraws a real clip for **other audio of the same speaker**, background restored. Pairs are filtered for lip change (mouth landmark distance ≥ 1.0), identity (ArcFace ≥ 0.85) and quality. The mask-free editor always takes the synthetic clip as input and the **real clip as target** (§3.1, §3.2, App. B.6) | Mask artifacts, identity drift, occlusion, and "lip-shape leakage" through the mask's edges (Abstract, §1) | Against the same backbone with a mask (G*_mask): HDTF Sync-C 8.05 → 8.56, LMD 0.670 → 0.630, CSIM 0.855 → 0.883 (Table 1). Cross-audio X-DubBench: Sync-C 6.51 → 7.28, success rate 66% → 96% (Table 2). But the mask-free editor also trains a "lip phase" with a SyncNet loss: without it Sync-C is 7.68 (Table 4), below the masked model's 8.05. The masked model with the same phases: 8.19 (Table 10). The editor beats its own training data: Sync-C 7.88 → 8.97 (Table 11) | No. Same-speaker audio, "avoiding instability from unseen data or cross-identity audio-visual combinations" (§3.1) |
| **SyncAnyone** ([2512.21736v3](https://arxiv.org/html/2512.21736v3)) | A distilled mask-inpainting Stage 1 redraws frames for random audio, on the fly; the real background is pasted back outside a face-parsing mask. **Synthetic input, real target only** (§3.3, Algorithm 1) | "Mask-induced artifacts", background and identity. The model must "discard" an input mouth that contradicts the audio (§3.3) | Stage 1 → Stage 2 on HDTF: LSE-C 7.85 → 7.95, LMD 7.62 → 7.70 (worse), FID 8.65 → 8.42, FVD 220.5 → 205.4, CSIM 0.858 → 0.865; VFHQ alike (Table 1). Its text: lip accuracy "comparable" (§4.2.3) | No (about 100 h, many speakers) |
| **LiveSync** ([2610.23558v1](https://arxiv.org/html/2610.23558v1)) | The same mask-based GAN, frozen each round, redraws the mouth for unrelated audio; pixels outside the hole are copied from the real frame. The synthetic frame goes in the **reference** slot; the hole stays and the target is real. Filtered by SyncNet, ArcFace, HyperIQA and for a non-trivial mouth change, mixed with real data, repeated over rounds (§3.6, §3.7) | The mismatch between a random reference in training and the aligned frame itself at inference | Without → with the pairs: HDTF Sync-C 8.94 → 9.14, FID 28.5 → 16.6, FVD 194.8 → 142.6; AIGC-LipSync Sync-C 5.736 → 5.746 (flat), FID 24.2 → 15.4. "Its synchronization benefit is not uniform across datasets" (§4.4, Table 2) | No |
| **TBDub** ([2609.06144v1](https://arxiv.org/html/2609.06144v1)) | X-Dub's scheme on livestream footage; "a reference–target articulation test rejects pairs that fail to break the copying shortcut" (§3.1) | "Directly pairing a video with itself creates an undesirable shortcut: the reference already contains the target articulation, so the model can copy the original mouth and ignore the audio" (§3.1); generated references' defects get copied (§2.3, §3.4) | No ablation of the pairs. Measures leak-like conservatism as "Response Mouth PSNR" (§5.2) | Partly: a per-identity "clean oral prior" frame (§3.5) |
| **JUST-DUB-IT** ([2601.22143v2](https://arxiv.org/html/2601.22143v2)) | The audio-video diffusion model itself inpaints language-switched clips of the same speaker; a LoRA learns the edit (§3.2) | Missing paired data | Without "lip augmentation" (exaggerated articulation on the synthetic side) the model learns "lip copy-paste": lip distance from the source 0.0172 → 0.0094, WER 0.31 → 0.51 (Table 3). Plain inpainting "tends to collapse to similar lip shapes across frames" (App. B.2) | No |
| **OmniSync** ([2505.21448v2](https://arxiv.org/html/2505.21448v2)) | No synthetic pairs: another segment of the same video, with near-identical-pose lab pairs (MEAD) for the high-noise steps (§3.2) | Mask leakage, reference frames, stylised faces | No masked-against-mask-free ablation of sync | No; each pair is within one video |
| **UniSync** ([2603.03882v1](https://arxiv.org/html/2603.03882v1)) | No pseudo-pairs: mask-free training anchored by pose, then a mask-based blend at inference (§3.2) | "Local color discrepancies" at mask edges; "strict masking limits natural jaw motion" (§1) | Not separated | No |

No lip-sync editor trains with a cycle (re-encoding the output and comparing it with the driving lips vector); [COHESION.md §5](../../COHESION.md#5-supervising-the-mouths-shape-apart-from-its-appearance-ticket-item-4) found none either. FlashLips lists "cycle-based" among the conversions it tried and did not publish (§2). **V** (searches), **?** (none published)

What the table shows:
- **Every scheme reports appearance gains**: FID, FVD, identity, background. FlashLips does too. **V**
- **Sync gains are small or mixed unless a sync loss is added.** SyncAnyone: +0.1 LSE-C with a worse LMD. LiveSync: +0.2 on HDTF, flat on AIGC. X-Dub's larger gain comes with a SyncNet-trained phase that its masked baseline lacks; without that phase its mask-free editor scores below the masked one. **V** (numbers), **I** (reading)
- **Most of these sync numbers are self-driven.** X-Dub's Table 1, SyncAnyone's Table 1 and LiveSync's HDTF rows report PSNR or LMD against the source video, so they use the clip's own audio, where a mask-free model sees the right mouth. Only X-Dub's X-DubBench and FlashLips' Table C.5 are clearly cross-audio. **I**
- **The schemes that report sync gains train on real targets only.** X-Dub, SyncAnyone, LiveSync and TBDub never train toward a generated frame. X-Dub says real targets keep synthesis errors out, and its editor beats its own data (Table 11). FlashLips is the only one with generated targets, in two thirds of its pairs. **V**
- **Copying the visible mouth is the failure they design against.** TBDub, LiveSync and JUST-DUB-IT name it; they counter it with pairs whose visible mouth is clearly wrong for the target, filtered for a large change or exaggerated. **V**
- **Only JUST-DUB-IT measures motion** (lip distance from the source), and there synthetic pairs with small lip changes gave copying and less motion. **V**
- **No source trains this on one identity.** The nearest: X-Dub's same-speaker audio, TBDub's per-identity oral prior, and StyleSync's personalisation on one video, after which the mouth opened less (Syncconf 8.25 → 7.26; [COHESION.md §6](../../COHESION.md#6-evidence-on-the-muted-mouth-itself-ticket-item-5)). **V**

### 5. Oliver's questions, answered

**(a) Was LipsChange's goal to bridge the gap between self-driven and cross-driven?**

No. Its goal is to run without a mask (no segmentation, edits kept to the lips) with better image quality, temporal stability and identity, and with sync "preserved" (Abstract, §1, §3.1.2, §A.2, §C.1, §6). The paper evaluates it mostly cross-audio because that is the real use, and its gains there are in appearance. **V** In the paper's own table the gap grows: self-driven LipScore +0.18, cross-driven −0.02 (§2). **V** Other mask-free papers argue that dropping the mask removes lip-shape leakage, a cross-driven problem; FlashLips does not make that argument, and the evidence for it is mixed (§4). **V** / **I**

**(b) By the paper's evidence, should it improve cross-driven sync and motion?**

No. Cross-audio LipScore is equal or 0.01 to 0.03 lower at every K (Table C.5), and motion is not measured. §A.2 keeps two thirds of the pairs on real inputs to *preserve* sync and says S̃ → S alone "hurts sync", so the authors treated sync as at risk, not as the gain. **V** The paper's evidence predicts no gain or a small loss; our Sync-C −4% is about its LipScore −5%. **I** In the literature, sync gains without an added sync loss are small and mostly self-driven (§4). **I**

**(c) Does the case hold for one character with a fixed hole, or what in that setting changes it?**

- **The main reason falls away.** The paper drops the mask to save segmentation and alignment at inference. Our fixed hole on an aligned crop needs no per-frame segmentation, so keeping it costs nothing. **I**
- **The appearance reason holds, and our run showed it.** The paper's FID and identity gains correspond to our lip-colour and seam gains. Whether that is worth a motion loss is Oliver's call; colour has other routes too (compositing and colour matching, [COHESION.md §4](../../COHESION.md#4-how-each-avoids-a-seam-or-a-colour-step-ticket-item-3); [EX-04](../../../experiments/tickets/EX-04-lab-colour-harmonisation-after-decoding/README.md), [EX-05](../../../experiments/tickets/EX-05-source-latents-outside-the-mouth/README.md), [EX-07](../../../experiments/tickets/EX-07-compositing-where-the-seam-sits/README.md)). **I**
- **Missing other identities is not what breaks it.** The paper borrows lips poses across identities for diversity (§5), but X-Dub builds its pairs from the same speaker on purpose (§3.1). What one character may lack is pairs with a large lip change: our lips vectors come from the same speech, and nothing rejects pairs that barely change the mouth. X-Dub, TBDub, LiveSync and JUST-DUB-IT all filter or exaggerate for this. **V** (sources), **I** (application)
- **The fixed hole shapes what the generated targets carry.** R_φ makes S̃ through its hole, so S̃ carries R_φ's cross-driven muting (spread ratio 0.822) and leak (r 0.148), and two thirds of LipsChange's targets are S̃. The literature keeps targets real for this reason (X-Dub §3.2, Table 11). EX-02 made the same argument from our first run. **I**
- **The hole was also the leak protection.** [EX-22](../../../experiments/tickets/EX-22-the-mask-must-not-tell-the-mouth/README.md) fixed the hole's shape so that R_φ cannot read the mouth from it. L_θ sees the edited frame's whole real mouth. Only pairs whose visible mouth is wrong for the target teach it to ignore that mouth, and the S → S̃ targets partly follow the visible mouth through R_φ's leak. Our leak rose from 0.148 to 0.181. **I** [RS-08](../RS-08-why-our-lipschange-moves-the-mouth-less/README.md) checks this in the code and the scores.
- Under [D1](../../DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse) the masked editor is the incumbent. Nothing in the paper predicts that LipsChange would beat it on cross-driven sync or motion. **I**

### 6. What a single-character LipsChange could do differently

Each row is what a source supports, with the symptom it targets. RS-08 weighs them against our code and costs.

| # | Change | Source | Targets | Mark |
|---|---|---|---|---|
| 1 | **Real targets only, or mostly** (more S̃ → S). Paste the real frame back outside the hole in S̃, so only the mouth region is synthetic; that narrows the input mismatch §A.2 worries about. | X-Dub §3.2, Table 11; SyncAnyone §3.3; LiveSync §3.6. FlashLips §A.2 says S̃ → S alone "hurts sync/generalization", without numbers | R_φ's muting and leak copied through the targets | V (sources), I (fit) |
| 2 | **Pairs with a large lip change.** Draw the pair's lips vector far from the frame's own (open for closed), or reject pairs whose mouths barely differ (X-Dub: mouth landmark distance ≥ 1.0). | X-Dub App. B.6; TBDub §3.1; LiveSync §3.6; JUST-DUB-IT Table 3; FlashLips' unpublished "far vectors" option (TeX to-do list) | Copying the visible mouth (leak); muted motion | V / I |
| 3 | **Filter R_φ's outputs** on sync, identity and image quality before using them. | LiveSync §3.6; X-Dub App. B.6 | R_φ's failures entering the data | V / I |
| 4 | **A sync or lip-shape loss in this stage.** For a per-frame editor: a frozen lips encoder on the output (the "cycle-based" option FlashLips lists) or a landmark or opening regressor. SyncNet or lip-reading losses need clips. | X-Dub Table 4 (Sync-C −10.3% without its lip phase); COHESION.md §5 | Sync and motion | V / I |
| 5 | **Keep same-speaker lips vectors.** Cross-identity borrowing is not needed. | X-Dub §3.1 | | V / I |
| 6 | **Keep the hole and change the reference instead.** R_φ keeps its fixed hole; its reference slot gets a self-made frame aligned with the target but with the wrong mouth; the target is real. This keeps the hole's leak protection. | LiveSync §3.6, §4.4 | Appearance without giving up the hole | V / I |
| 7 | **Reference slot as Fig. 3 draws it**: S̃ itself in training, the frame itself at inference, instead of a pool frame. Untested anywhere; our curated pool is an incumbent under D1. | Fig. 3 | Matching training to inference | V (figure), ? (effect) |
| 8 | **Score it on what it risks**: leak (our r, KeySync's LipLeak, TBDub's Response Mouth PSNR), closures and spread, cross-driven. Self-driven PSNR and LipScore reward keeping the visible mouth. | Table C.5 (§2); KeySync; TBDub §5.2 | Reading the result | V / I |

## Gaps

- **Not stated in the paper, the supplement or the thesis:** results of the single-direction variants, the "various training strategies", and the "far vectors, cycle-based, reference type" options; how the pair's lips vector is sampled; which lips vector the S → S̃ direction gives L_θ; what fills the reference slot (only the figure shows it); LipsChange's batch size; which masks the masked loss terms use without a hole; which mask the masked Transformer used at inference; whether the cross-audio evaluation pairs cross identities.
- **Not measured by the paper:** a masked U-Net; mouth motion, opening or leak for LipsChange; any spread or confidence interval for LipScore.
- **Not found in the literature:** a mask-free editor trained from its own masked model on one identity; a measurement of mouth amplitude with and without pseudo-pairs, other than JUST-DUB-IT's lip distance from the source.
- **Inferred, not stated:** that X-Dub's Table 1, SyncAnyone's Table 1 and LiveSync's HDTF rows use the clip's own audio (from the PSNR and LMD they report).
- The thesis was searched for its LipsChange passages only. The CVPR comparison video was not watched.
