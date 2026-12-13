# FlashLips since v3: versions, official code, follow-up work

Oliver's decisions are in [DECISIONS.md](DECISIONS.md); where they differ from this document, DECISIONS.md wins. In particular ([D1](DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)): where the code "disagrees with v3", the code's choice stays until an experiment shows v3's is better.

| | |
|---|---|
| **Date** | 2026-12-07 |
| **Baseline** | arXiv:2512.20033v3 (19 April 2026) |
| **Status** | Research only. Nothing is decided |
| **Ticket** | [RS-01](tickets/RS-01-paper-revisions-since-v3/README.md) |
| **Sources** | arXiv abs page, API record, HTML of v1/v2/v3 and the v3 TeX source; the CVPR 2026 open-access paper and supplementary PDF; the project page; the CVPR virtual poster page; GitHub and Hugging Face searches; Semantic Scholar and OpenAlex; the first author's PhD thesis; citing and related arXiv papers. Links are given next to each claim. |

## How to read this

- **V**: verified. I read it in a primary source; the link and section are given.
- **I**: inferred. My reasoning from what I read; not checked.
- **?**: not found.

"§" means a section of v3 unless stated. "The code" means this repository at `main` @ `ef8f068`.

## 1. Summary

1. **The authors have not changed the paper, and they have not released code.** v3 (19 April 2026) is still the latest arXiv version, and there is no v4. The CVPR 2026 published version has the same equations, loss weights, tables and numbers as v3. The project page still says "Code coming soon". There are no weights on GitHub or Hugging Face. **V**
2. **v3 already disagrees with the code in two places, and both touch the symptoms.**
   (a) v3's lips vector is **12-D**: an 8-D expression part and a 4-D mouth-crop residual, **concatenated** (Fig. 4, §5, Table 5, Table A.3 `d_p = 12`). The code sums two 32-D vectors. Only the formula in §3.1.1 reads as a sum. **V**
   (b) §A.1 applies ColorJitter "for Stage 1". It never says the jitter is limited to the lips-encoder input, which is how the code applies it. **V**
3. **The paper says nothing about compositing.** It does not mention paste-back, blending, mask feathering, colour correction, VAE precision, an fp16-fix VAE or the image resolution. Its inference diagram goes Enc → LipsChange → Dec, with no compositing step. Colour is meant to come from the target and reference frames through a mask-free residual edit. **V** If the colour fault is in compositing, the paper offers no recipe for fixing it. **I**
4. **The paper has no loss aimed at how far the mouth moves.** Its levers for expressiveness are the size of the lips vector and its mouth-crop residual (Table 5), K = 4 reference lips vectors, an audio emotion class and flow matching. Its future work includes "prosody- and emotion-aware signals". **V**
5. **Follow-up work is thin.** The first author's thesis calls the SDXL VAE "a core limitation" (§6.3). PVSync (October 2026, Cantina, with co-author Drobyshev) scores lip articulation phoneme by phoneme and could measure the muted-mouth symptom; its code is not out. One paper cites FlashLips (VidDub), and only in a list. **V**

**Does anything change what we should build?** Nothing from the authors does. The re-read of v3 gives RS-03 two checks: the 12-D concatenated lips vector (2a) and the scope of ColorJitter (2b). **I**

## 2. Versions of arXiv:2512.20033

### 2.1 History

| Version | Date (UTC) | What changed | Mark |
|---|---|---|---|
| v1 | 2025-12-23 | First version. | V |
| v2 | 2026-04-10 | Wording only, plus one table fix. The abstract now says the U-Net variant is the one that runs at over 100 FPS. "UNet" becomes "U-Net". The affiliation becomes "NatWest AI Research". **Table A.3 (the Stage 2 FMT) was corrected:** the input embedding goes from `(12+16)→1024` to `12→1024`, and `d_cond` uses `d_p` (12) instead of a 16-D "motion latent" `d_w`. | V |
| v3 | 2026-04-19 | One name added to the acknowledgements, and the Wav2Lip reference corrected. No change to the method or the numbers. | V |
| after v3 | none | The [abs page](https://arxiv.org/abs/2512.20033) lists v3 as current. The [API record](https://export.arxiv.org/api/query?id_list=2512.20033), fetched 2026-12-07, was last updated 2026-04-19. [`/abs/2512.20033v4`](https://arxiv.org/abs/2512.20033v4) returns 404. The Comments and Journal-ref fields are empty. | V |

Method: a line diff of the text of the [v1](https://arxiv.org/html/2512.20033v1), [v2](https://arxiv.org/html/2512.20033v2) and [v3](https://arxiv.org/html/2512.20033v3) HTML pages. **V**

Other copies of the same paper:
- The [CVPR 2026 open-access version](https://openaccess.thecvf.com/content/CVPR2026/html/Zinonos_FlashLips_100-FPS_Mask-Free_Latent_Lip-Sync_using_Reconstruction_Instead_of_Diffusion_CVPR_2026_paper.html), pp. 10898–10908, with a [supplementary zip](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Zinonos_FlashLips_100-FPS_Mask-Free_CVPR_2026_supplemental.zip) that holds the supplementary PDF and a 94 MB comparison video. **V**
- Chapter 5 of the first author's [PhD thesis](https://doi.org/10.25560/130017) (issued 2025-12-29). It has the same text and tables. **V**

### 2.2 Diff: v3 against the latest version

There is no later arXiv version, so the "latest" column is the CVPR 2026 published version (main paper and supplement). I compared every decimal number in the two main bodies and in the two appendices, ran a word-level diff, and read the key sections side by side.

| Area | v3 (arXiv) | Latest (CVPR 2026 published) | Matters here? | Mark |
|---|---|---|---|---|
| Sections | §1–7, App. A–F | Same; App. A–F are in a separate supplementary PDF | No | V |
| Abstract | — | Same wording | No | V |
| Equations 1–12 | — | Same | No | V |
| Eq. 9 loss weights | 0.1, 0.1, 10, 100, 50, 5 | Same | No | V |
| Tables A.1–A.3 (U-Net, Transformer, FMT) | — | Same, including `d_p = 12` in A.3 | No | V |
| Lips vector (Fig. 4, §5, Table 5) | 12-D = 8-D + 4-D, concatenated | Same | Yes: the code uses 32-D (§3) | V |
| Training recipe (§4.2, §A.1, §A.2) | — | Same text | No | V |
| Result tables (1–5, C.4, C.5) | — | Same numbers in the main body; the appendix differs only in text-extraction noise | No | V |
| Affiliation, acknowledgements | "NatWest AI Research"; one extra name | "NatWest"; without that name | No | V |
| Licence | arXiv: CC BY-NC-SA 4.0 | CVF open-access watermark; final version on IEEE Xplore | No | V |

## 3. What this code relies on, checked against v3

None of these items changed after v3. The table records what v3 itself says.

| The code relies on | What v3 says | What it means here | Mark |
|---|---|---|---|
| Eq. 9 weights | Same as the code (§3.1.3). | Nothing to change. | V |
| Table A.1 U-Net, "31 ResNet2D blocks" | The table lists 4+1, 4+1, 4 blocks down, 2 mid and 5+1, 5+1, 5 up: **33 in all**. | The layer list in `scripts/models/flashlips_unet.py` matches the table. The "~31" in its docstring is a counting slip. | V |
| §A.3: 52 channels = 4 + 16 (two-layer CNN) + 32 | "this totals 52 channels in our implementation". `f_ref` is "a small trainable reference backbone". v3 gives no channel split and no layer count. | The 16/32 split comes from the code ([config.py](../../../scripts/models/config.py) line 20: "M=32 from channel arithmetic"). With a 12-D lips vector, 52 = 4 + 36 + 12, so `f_ref` would output 36 channels. | V (absence), I (36) |
| §3.1.1: `z_lips = z_main + z_add`, M = 32 | The formula is `z_main ∈ R^M` plus a "small residual" `z_add`, with M not given. **[Fig. 4](https://arxiv.org/html/2512.20033v3/lipsencoder.png)** shows the frozen ResNet-50 → [B,128] → MLP → **[B,8]**, and the mouth crop → ResNet-50 → **[B,4]**, joined by **"Concatenate" → [B,12]**. §5: "a 12D mouth vector with an 8D encoder component + 4D residual". Table A.3: `d_p = 12`. | The code's vector is 2.7 times wider than v3's, and its mouth-crop residual is 8 times wider. Table 5 ties the residual's size to appearance leakage (§4.4). | V; consequences I |
| The distilled ResNet-34 encoder | §3.1.1 and Fig. 4 say ResNet-34, on a face crop (the figure shows a mouth crop). §4.2 says "a single ResNet-50 that consumes the full image". §A.1: its input is downscaled to 384×384. | v3 contradicts itself here. The code has not implemented this encoder yet. | V |
| §A.1 ColorJitter on the lips-encoder input only | "For Stage 1, we additionally apply random horizontal flips with probability 0.5 and ColorJitter with a coefficient of 0.4 for hue, brightness, and contrast, 3.2 for saturation, and an overall application probability of 0.9." | v3 does not say which tensors are jittered. "Lips-encoder input only" is the code's reading ([config.py](../../../scripts/models/config.py) lines 79–103). See §4.2. | V; scope ? |
| §3.1.2 and §A.2 LipsChange self-refinement | Same as the code: 2/3 real→synthetic, 1/3 synthetic→real, `L_θ ← R_φ`. | Nothing to change. | V |
| Stage 2: FMT, wav2vec 2.0, `e(a)`, K references | Table A.3: 12-D tokens, a 60-frame window, `d_a = 512`, `d_e = 7`, 8 FMT blocks. §5: K = 4. | The code has no `e(a)` and no K references (README). On expressiveness, see §4.4. | V |
| A frozen SDXL VAE | "the SDXL VAE [24, 34]", frozen, on a stride-8 latent grid (§3.1.1, §A.3). No checkpoint and no precision given. | See §4.3. | V; precision ? |

## 4. What v3 says about compositing, colour, the VAE and expressiveness

I searched all of v3, the CVPR supplement, the comments in the TeX source and thesis chapter 5 for paste, blend, composite, feather, colour, fp16, precision, resolution and crop. **V**

### 4.1 Putting the edited face back into the frame

- **v3 has no paste-back, blending, mask-feathering or colour-correction step.** **V** (no match in the text, the supplement, the TeX comments or the thesis)
- Inference in [Fig. 3](https://arxiv.org/html/2512.20033v3/main_scheme.png), panel 3: "Frames to lipsync" → Enc → LipsChange Network → Dec → output frames. The K reference mouths and the new audio feed Audio-to-Lips. There is no compositing step. **V**
- §A.3: "The network predicts a 4‑channel latent residual that is added to the masked latent and decoded by the frozen VAE." **V**
- §3.1.2: self-refinement "teaches the model to localize edits to the lips and preserve surrounding regions, eliminating the need for external segmentation". **V**
- §1 presents pre- and post-processing as costs that diffusion methods carry: "explicit mouth masks or alignment to canonical templates [26, 2]". §2.2 makes the same point about "face alignment". **V**
- The figures show square head-and-shoulders crops with a rectangular mouth mask during training. **V** v3 gives no image resolution, crop or alignment procedure. **?** The commented-out to-do list in the TeX source (`sec/4_experiments.tex`) plans an appendix on "Dataset pre-processing details" that the paper never includes. **V**
- So the whole crop passes through the VAE decoder, and any colour shift from the VAE applies to the whole crop. That avoids a seam inside the crop but can leave one at the crop's edge if the crop is pasted into a larger frame. **I**

### 4.2 Colour consistency

- §1: "appearance (teeth, lip color, skin tone, jawline) and scene details are sourced from the reference and target frames in Stage 1." **V**
- §5: the lips vector should carry "minimal appearance information (skin tone, lip/teeth geometry) that should instead come from the reference identity latent." **V**
- §C.1: mask-free models "reduce mouth glitches and flicker while providing more stable backgrounds and facial detail". In cross-audio, FID drops from about 10.2 to 5.7 for the Transformer. **V**
- v3 has no colour loss, colour metric or colour-matching step. The only whole-frame terms in Eq. 9 are the latent L1 (weight 0.1) and the two perceptual losses. The pixel L1 terms cover only the lower-face mask and the lips. **V**
- What this suggests for the code:
  - With a mask, the masked reconstruction model R_φ has to re-create the mouth region's colour from context. Mask-free LipsChange edits the real latent instead. If inference runs with a mask, a colour step at the mask edge is expected. **I**
  - v3's wording fits ColorJitter applied to the whole Stage-1 sample. That would show the editor many colours and force it to copy colour from the target and reference. In the code, the editor's inputs and targets always have the character's own colours, so it can learn a fixed mouth colour instead of copying it from context. This is ambiguous in v3. **I**
  - A 32-D mouth-crop residual can carry the mouth's colour and lighting into `z_lips`. At inference `z_lips` comes from audio, which knows nothing of the current frame's colour. If the editor learned to read colour from `z_lips`, it would then paint an average colour. ColorJitter on the lips-encoder input is meant to block this; how well it does is for RS-03. **I**

### 4.3 The VAE

- v3 uses "the SDXL VAE [24, 34]" (§3.1.1), frozen, at stride 8 (§A.3). It gives no checkpoint ID and does not mention precision, fp16, bf16 or the fp16-fix VAE. **V / ?**
- §D: "A more fundamental limitation stems from the SDXL VAE, whose performance degrades in a predictable manner under certain framings and head poses. The VAE performs well on tight close-ups, but when the subject appears in wider shots, artifacts become more common". §B blames the small user-study gap to KeySync on these VAE artifacts. **V**
- §A.1: "All images are normalized by dividing by 255 to map pixel values into the range [0, 1]." It does not say how images are scaled for the VAE. **V / ?** The code maps [0, 1] to [−1, 1] and runs the VAE with autocast off, in fp32 (`scripts/models/visual_editor.py` lines 209–262). It stores the pre-computed latents as fp16 (`scripts/preprocessing/precompute_latents.py` lines 125–173). **V**
- For context, the [fp16-fix model card](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) says: "SDXL-VAE generates NaNs in fp16 because the internal activation values are too big". It also says the fix's outputs show "slight discrepancies" from the original. **V** The code runs the VAE in fp32, so this NaN problem should not apply to it. **I**
- At 256×256 (the code), the mouth covers only a few latent cells. v3's §D points the same way: quality drops when the face is small in the frame. **I**

### 4.4 Keeping the mouth expressive

- §3.1.1: "We design the representation to carry *only* lip/jaw configuration to predict it more easily from audio." **V**
- **Table 5** (lips-encoder ablation; cross-audio LipScore and ID):

  | Variant | PSNR (recon.) | LipScore (cross) | ID (cross) |
  |---|---|---|---|
  | V1 2D / 4D / 8D / 16D | 27.11 / 30.74 / 31.63 / 31.95 | 0.30 / 0.32 / 0.34 / 0.34 | 0.83 / 0.83 / 0.83 / 0.82 |
  | V1 8D + V2 2D / 4D / 8D / 16D | 32.16 / 32.86 / 34.86 / 36.86 | 0.36 / 0.38 / 0.38 / 0.40 | 0.81 / 0.80 / 0.74 / 0.63 |

  The expression part saturates near 8-D. The mouth-crop residual raises lip-sync and reconstruction but "hurts disentanglement, especially after the residual reaches size 8". **V** For one character, identity leakage does not matter, but appearance leakage (colour) still does. **I**
- §5, on reference frames: "beyond 4 gains are marginal and we occasionally observe sync degradation—likely because too much identity information reduces the work done by audio-to-lips network". **V**
- §3.2 and Table A.3: Stage 2 is conditioned on wav2vec 2.0 features (512-D), a 7-class audio emotion and K = 4 reference lips vectors, over 60-frame windows, and trained with flow matching. **V**
- §A.2: synthetic→real pairs alone "hurt sync/generalization". The 2/3–1/3 mix keeps "same LipScore as the real → synth–only variant". **V**
- §4.5 claims "smoother and more natural mouth motion without introducing artifacts or over-exaggerated animation." **V**
- §6: "Future work includes improving robustness under occlusions and extreme motion, and enriching the control space with prosody- and emotion-aware signals." **V**
- v3 has no sync loss, lip-reading loss or other loss aimed at mouth amplitude. The only objectives are Eq. 9 (Stage 1) and Eq. 12 (Stage 2). **V**
- Table 1: cross-audio LipScore is 0.38 for the U-Net against 0.70 in reconstruction. Every method in the table drops this way (KeySync goes from 0.56 to 0.36). **V**
- §5 uses lips poses borrowed "across identities to increase pose diversity" for the self-refinement pairs. One character has no other identity to borrow from. **I**

## 5. Venue, project page, code, weights, licences

| Item | Finding | Mark |
|---|---|---|
| Venue | **CVPR 2026**, as a poster on Friday 5 June 2026, 16:00–18:00 MDT ([virtual page](https://cvpr.thecvf.com/virtual/2026/poster/38415)). Proceedings pp. 10898–10908 ([CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Zinonos_FlashLips_100-FPS_Mask-Free_Latent_Lip-Sync_using_Reconstruction_Instead_of_Diffusion_CVPR_2026_paper.html)). The v3 TeX source uses the CVPR 2026 camera-ready template. | V |
| arXiv record | No journal-ref and no comment pointing to CVPR. | V |
| Project page | [azinonos.github.io/FlashLips](https://azinonos.github.io/FlashLips/), fetched 2026-12-07: banner "CVPR 2026", "Code coming soon" (the link goes to `#`), and nothing about weights. Its BibTeX still cites the arXiv preprint. | V |
| Official code | None. A GitHub repository search for "flashlips" finds only this repository. The first author's public repositories hold nothing related. `azinonos/FlashLips` returns 404 on the public API. | V |
| Repository behind the project page | Probably private, since a public repository would show up. | I |
| Weights | None. Hugging Face model, space and dataset searches for "flashlips" are empty, and the [HF paper record](https://huggingface.co/api/papers/2512.20033) has 0 linked models. | V |
| Licences | arXiv paper: CC BY-NC-SA 4.0 (v3 HTML header). CVF copy: open-access watermark; the final version is on IEEE Xplore. Thesis: CC BY-NC 4.0. No code or weights, so nothing else carries a licence. | V |
| Comparison video | In the CVF supplement (94 MB). Not watched. | ? |
| Discussion | No comments on [alphaXiv](https://www.alphaxiv.org/abs/2512.20033). | V |

## 6. Follow-up and citing work, up to December 2026

### 6.1 By the same authors

- **Thesis**: A. Zinonos, *Deep representation learning for audio-visual speech recognition and synthesis*, Imperial College London ([DOI](https://doi.org/10.25560/130017); issued 2025-12-29, awarded 2026-06-01). Chapter 5 is FlashLips and matches the paper. **V** §6.3, Future Work: "A core limitation of our current model is the underlying auto-encoder, whose latent bottleneck can degrade the quality of the output and introduces artifacts. We would therefore like to experiment with more powerful auto-encoders […] as well as with recent approaches that operate directly and efficiently in pixel space". It also proposes "a hybrid solution that uses direct reconstruction for the overall image structure and diffusion or flow-matching models for refining high-frequency regions such as teeth and facial hair". **V**
- **PVSync** ([arXiv:2610.09223](https://arxiv.org/abs/2610.09223), 6 October 2026; Stephen, Menon, Mertens, Drobyshev; USC and Cantina). It is a lip-sync expert that estimates audio-video offset and scores articulation phoneme by phoneme. Against human ratings of 13 generators, it reaches Spearman 0.83, where LSE-C reaches 0.34. Its example failure is "the /p/, where the lips never close". It does not cite FlashLips. "Code and benchmark data will be released upon acceptance." **V** It could measure the muted-mouth symptom in numbers, and possibly serve as a training signal (the paper does not say so). **I**
- The other co-authors (Petridis, Pantic, Bigata, Stypułkowski) have no 2026 lip-sync paper on arXiv. Petridis and Pantic's 2026 papers are on speech recognition and audio representation learning. **V** (arXiv author search, which can miss name variants: **I** for completeness)

### 6.2 Papers citing FlashLips

- The [Semantic Scholar citations endpoint](https://api.semanticscholar.org/graph/v1/paper/arXiv:2512.20033/citations?fields=title,year,externalIds,abstract) lists **one** citing paper. **V**
- **VidDub** ([arXiv:2611.03404](https://arxiv.org/abs/2611.03404), November 2026). It cites FlashLips only in a list of "source-video dubbing methods" and does not compare against it. **V** Its point: self-reconstruction training treats the source mouth as the target even when the audio is replaced. Masking out the source-mouth reconstruction loss on cross-audio samples "improves cross-audio Sync-C by 0.833". It is a two-step diffusion editor for offline use, with code at `github.com/LAW1223/VidDub` per its arXiv comment (not checked). **V** This bears on how the code's cross-reconstruction training supervises the mouth. **I**
- OpenAlex gives `cited_by_count` 0. Its full-text search finds only the thesis and VidDub. **V**
- Google Scholar's "cited by" was not reachable (redirect/block). **?**

### 6.3 Related, not citing FlashLips (for RS-02)

These turned up in searches, but none mentions FlashLips (checked in their HTML or PDF text). **V**
- **LiveSync** ([arXiv:2610.23558](https://arxiv.org/abs/2610.23558), October 2026): iterative self-training on pseudo-pairs. It builds references by "copying pixels outside the edit mask from each source frame".
- **EfficientSync** ([arXiv:2608.18832](https://arxiv.org/abs/2608.18832), August 2026): 166 FPS. An adaptive masking step is "blending the synthesized mouth seamlessly into the background".
- **Lip Forcing** ([arXiv:2606.11180](https://arxiv.org/abs/2606.11180), June 2026): few-step autoregressive diffusion for real-time lip-sync.

## 7. Gaps

- There is no arXiv version after v3, so there is nothing newer to diff. The "latest" column compares v3 with the CVPR published copy.
- Not stated in the paper, the supplement, the TeX comments or the thesis:
  - image resolution
  - crop and alignment procedure
  - paste-back
  - VAE checkpoint and precision
  - the 52-channel split and the architecture of `f_ref`
  - the value of `τ_lips`
  - the mask's shape and size (the figures show a rectangle)
  - the face parser used for the lips mask
  - which tensors ColorJitter is applied to
- Whether "+" in §3.1.1 means sum or concatenation. The text says "+" and the figure says "Concatenate". Without code this cannot be settled; everything else in v3 points to a 12-D concatenation.
- The distilled encoder: ResNet-34 (§3.1.1, Fig. 4) or ResNet-50 (§4.2), and face crop, full image or mouth crop as input. Unresolved.
- The supplementary comparison video was not watched.
- Google Scholar citations were not reachable. The Semantic Scholar paper-details endpoint was rate-limited, though its citations endpoint worked.
- The thesis was read only for chapter 5 and §6.3.

## Addendum (2026-12-13): the training stages and the distillation, read again in v3's HTML

I asked for a re-examination that we are not missing anything from the paper. The following is a quick read of the paper and every claim must be verified and double checked. We have already decided on multiple purposeful diversions and those are clearly marked as such in decisions. Our model is a single-character version of what the paper produces. The agent re-read v3's §3, §4.2 and Appendix A (the arXiv HTML) and kept only what §§1-7 above do not already say. Marks as above.

**Checked (2026-12-13):** [RS-09](tickets/RS-09-paper-md-s-addendum-checked/README.md) checked every claim against the v3 PDF and the figures: 39 of 49 confirmed, 7 wrong or partly wrong, 3 not checkable. The readings below are corrected from it; each correction is marked *(RS-09)*.

**Caution on the HTML.** Its maths is extracted with doubled characters: "88D encoder + 44D residual" in §5 is 8D + 4D, "moving from 11 to 44 references" is 1 to 4, "KK" is K, and "11 million iterations" in §4.2 is 1M, which is what AUDIT.md §2 and EX-17 record. Read numbers in the figures and tables, not in running text. **V**

### The stages, in the order v3 trains them

| # | Stage | What it trains | Budget | Where |
|---|---|---|---|---|
| 1a | Reconstruction | Reference backbone, editor, and the lips-encoder head together, on images alone: no audio, no sync labels, only frames with a visible mouth | 1M iterations, batch 32, AdamW, OneCycle 1e-4 to 1e-8 | §4.1, §4.2 |
| 1a, last 200k iterations | **Distillation of the lips encoder** | A student that predicts the lips vector from the image, so inference needs none of the teacher's alignment and cropping. Its input is unresolved: the full image (§4.2), a face crop (§3.1.1) or a mouth crop (Fig. 4) *(RS-09)* | Inside Stage 1a, no extra run | §3.1.1, §4.2 |
| 1b | LipsChange self-refinement | `L_θ`, initialised from `R_φ`, on pseudo-pairs `R_φ` makes itself | 200k iterations | §3.1.2, §A.2, §4.2 |
| 2 | Audio to lips | A 150M-parameter transformer (FMT) by flow matching | AdamW, constant 5e-5. No steps, batch or hardware given | §3.2, §4.2, Table A.3 |

Pretrained and never trained: the SDXL VAE, the expression encoder inside the teacher, wav2vec 2.0 and the audio emotion encoder `e(a)`. After Stage 1a the lips encoder is frozen too (Fig. 3) *(RS-09)*. Stage 1 uses images only; Stage 2 uses audio-video data (§4.1). **V**

### What is not in the sections above

1. **Distillation is not a stage of its own.** In v3 the student is the lips encoder that runs at inference (Fig. 4's caption: "A distilled ResNet-34 replicates this mapping on inference"); there its only job is Stage 2's K reference latents (I). Our code has no reference vectors, so nothing of ours depends on it *(RS-09)*. It is the only distillation in the paper. The teacher is the frozen expression encoder with its MLP, plus the mouth-crop CNN residual; the student is one ResNet. It is trained by "matching the outputs of the full pipeline over the last 200k iterations of Stage 1 reconstruction training" (§4.2). The reason given is speed: "the expression backbone requires several alignment/cropping steps" at inference. v3 never measures the student against the teacher, and Fig. 3 does not say which encoder LipsChange's pairs use: whether it changes quality, and whether LipsChange uses it, cannot be checked *(RS-09)*. §3.1.2 does not call self-refinement distillation. **V**
2. **What the paper does not say about it.** The distillation loss (Fig. 4 puts the loss between the student's and the teacher's 12-D vectors, so it matches vectors); whether the student runs alone or beside the teacher while it trains; whether Stage 2's z_lips targets come from the teacher or the student. It does replace the mouth-crop branch and its face parsing: §3.1.1 distils "these two models", and §A.2 and §C.1 say inference needs no segmentation *(RS-09)*. §7 above has the ResNet-34/ResNet-50 conflict. **V (absence)**
3. **Stage 2 inputs.** `d_cond = 12·n_id + 512 + 7`: K identity lips vectors of 12-D each, wav2vec 2.0 at 512-D and a 7-D emotion. At training the K lips latents are "randomly sampled"; at inference they come from K reference mouths of the frames to lip-sync (§3.2, Fig. 3 panel 3), and which encoder reads them and how the K frames are chosen is not said *(RS-09)*. The emotion encoder is not named; §3.2 and §4.2 describe one pre-trained encoder that infers one of 7 classes (Table A.3, d_e = 7), and whether the input is one-hot, logits or probabilities is not said *(RS-09)*. The text calls the target `z_mouth` in §3.2 and `z_lips` in Eqs. 10-12. Fig. 3 panel 2 computes Stage 2's training targets with the frozen lips encoder on the ground-truth mouths; teacher or student is not said *(RS-09)*. **V (absence)**
4. **FMT (Table A.3).** 8 blocks, hidden size 1024, 8 heads of 128, MLP 4096, adaptive layer norm in every block, 60-frame sequences, sinusoidal positions and time embedding. It decodes with LayerNorm and AdaLN, then Linear to 12. The transformer editor (Table A.2) is 16 blocks at width 1024 with 16 heads. **V**
5. **LipsChange.** No loss of its own ("the same objective as in Section 3.1.3"), no learning rate of its own (§4.2 gives the OneCycle schedule once, for "Stage 1 (Reconstruction & LipsChange)"), and nothing in the text on whether `R_φ` is frozen. Fig. 3 marks `R_φ` and the lips encoder frozen while LipsChange trains, and draws the pair's lips vector from a "random mouth", another person's (§5: lips poses borrowed across identities "to increase pose diversity"); how the mouth is drawn is not said *(RS-09)*. **V**
6. **Inference never runs `R_φ`.** Audio goes through wav2vec 2.0 and `e(a)`, the FMT predicts z_lips from it and the K reference lips latents, `L_θ` edits the unmasked frame in one pass, and the frozen VAE decodes. The reconstruction editor and the teacher are training-only. The paper gives no number of flow-matching sampling steps. **V; the order of the first two steps I**
7. **The lips encoder is trained inside Stage 1a**, not on its own: "during the Stage 1 reconstruction phase" (§4.2). **V**

### What it means for us

- **The first pass end to end does not need the distilled encoder.** Our audio-driven inference runs no lips encoder at all: Stage 2 takes audio alone (`scripts/inference/audio_to_video.py`). A student would speed up nothing until reference vectors ([EX-13](experiments/tickets/EX-13-stage-2-conditioning-from-v3/README.md)) are computed at inference *(RS-09)*. A student would have to copy a teacher that is still changing (EX-29, EX-27 and the Stage 2 work may each change the crop or the footage), so it is parked until the recipe is locked in: [EX-31](experiments/tickets/EX-31-the-distilled-lips-encoder/README.md). **I**
- **Our Stage 1.5 matches v3's 1b by design but trains about 14k steps against 200k.** **V** (EX-02, §4.2). v3 gives batch 32 for the reconstruction phase only; LipsChange's batch is not stated *(RS-09)*.
- **Stage 2's gaps against v3:** wav2vec 2.0 is in EX-12; `e(a)` and the K references in EX-13. No ticket tests the 150M transformer or the 60-frame window, nor v3's constant 5e-5 learning rate *(RS-09)*. **V**
