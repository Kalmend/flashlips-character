# RS-09: PAPER.md's addendum checked against v3

| | |
|---|---|
| **Type** | Research |
| **Depends on** | |
| **Related** | [PAPER.md](../../PAPER.md) ("Addendum (2026-12-13): the training stages and the distillation"), [EX-31](../../../experiments/tickets/EX-31-the-distilled-lips-encoder/README.md), [EX-12](../../../experiments/tickets/EX-12-pretrained-streaming-speech-features/README.md), [EX-13](../../../experiments/tickets/EX-13-stage-2-conditioning-from-v3/README.md), [DECISIONS.md](../../DECISIONS.md) |
| **Baseline** | `dev` @ `da37653` |
| **Estimate** | Two hours |
| **Status** | Done (2026-12-13), Opus subagent: of the addendum's 49 claims about v3, 39 confirmed, 7 wrong or partly wrong (corrected in PAPER.md), 3 not checkable; two of its 7 claims about this repository wrong. Four differences from v3 that no record covered are now rows of DECISIONS.md |

## Motivation

The addendum was written from a quick read of v3's HTML. Oliver's note on it (2026-12-13): "The following is a quick read of the paper and every claim must be verified and double checked. We have already decided on multiple purposeful diversions and those are clearly marked as such in decisions. Our model is a single-character version of what the paper produces."

## What is asked

1. **Every factual claim of the addendum** (its stages table, the caution on the HTML, points 1-7 and "What it means for us") checked against FlashLips v3 (arXiv:2512.20033v3), in the PDF or the HTML's tables and figures. For each: confirmed, wrong (with the correct reading and where it is), or not checkable. Claims of absence ("the paper does not say ...") are checked by searching the whole paper, appendix included.
2. **The claims about this repository** in "What it means for us" checked against the tickets and the code: the distilled encoder parked in EX-31, "about 14k steps against 200k" for Stage 1.5, and the Stage 2 gaps said to be in EX-12 and EX-13.
3. **Anything the addendum says that a ticket or [DECISIONS.md](../../DECISIONS.md) does not cover**: a difference between v3 and this code that no ticket, decision or RECIPE row records. List each with where v3 says it and where our code does otherwise.

## Out of scope

Training, running models, changing code, editing PAPER.md (this ticket reports; the main session corrects PAPER.md from it).

## How to read this

- **V**: verified in the source (section, table, figure or line). **I**: inferred; the basis is given. **?**: not checkable.
- The arXiv HTML extracts some maths with doubled characters ("11 million" for 1M, "88D" for 8D): read numbers in the tables and figures, or in the PDF.

## Done when

- [x] Every claim of the addendum marked, with the correct reading where it is wrong (1).
- [x] The repository claims checked (2).
- [x] The differences no ticket or decision covers, listed (3).

## What was found

Read on 2026-12-13.

**Sources.**
- The v3 PDF ([arxiv.org/pdf/2512.20033v3](https://arxiv.org/pdf/2512.20033v3)), as text. Every number below comes from it or from a table.
- The v3 HTML, for the doubled characters. It is byte-identical to `output/audit/paper_dl/v3.html`.
- The HTML's images of Fig. 3 (`main_scheme.png`) and Fig. 4 (`lipsencoder.png`). Their frozen (snowflake) and trainable (flame) marks settle several rows below.
- Code and tickets at `da37653`, unless a later commit is named.

**Searches for the claims of absence**, over the whole PDF text, supplement included (§A-§F):
- `distil`: 7 hits, all on the lips encoder. `teacher` and `student`: none.
- `batch`: 1 hit (Stage 1's 32). `iteration`: 3 (1M, 200k, "last 200k"). `epoch`: none.
- `GPU` and `H100`: Stage 1's training and the speed test only.
- `step`: only "one-step" and "alignment/cropping steps". `Euler`, `ODE`, `NFE`, `solver`, `integrat`: none.
- `emotion`: §3.2, §4.2, Fig. 3 and dataset references. `frozen`: 8 hits.

### 1. The addendum against v3

Verdicts: Confirmed, Wrong, Partly wrong, Not checkable.

| # | Part | Claim | Verdict | Source, and the correct reading where it is wrong | Mark |
|---|---|---|---|---|---|
| 1 | Caution | §5's "88D encoder + 44D residual" is 8D + 4D | Confirmed | PDF §5: "8D encoder component + 4D residual"; Table 5 caption: "V1 8D + V2 4D" | V |
| 2 | Caution | "moving from 11 to 44 references" is 1 to 4 | Confirmed | PDF §5; Tables 3 and 4, rows 1, 4, 8, 16, 32 | V |
| 3 | Caution | "KK" is K | Confirmed | HTML §3.2 (below Eq. 12) and §4.2 | V |
| 4 | Caution | "11 million iterations" in §4.2 is 1M | Confirmed | PDF §4.2: "1 million iterations". The same HTML sentence also doubles "8×8×" (8×) and "3232" (batch 32), and "200k200k" appears twice: the addendum's list is not complete | V |
| 5 | Caution | AUDIT.md §2 and EX-17 record 1M | Confirmed | AUDIT.md line 127; EX-17 lines 7 and 15 | V |
| 6 | Stages | 1a trains the reference backbone, the editor and the lips-encoder head together | Confirmed | §3.1.1 ("a small trainable reference backbone"); §4.2 ("We train this head during the Stage 1 reconstruction phase"); Fig. 3 panel 1 marks the Lips Encoder and the Reconstruction Network trainable. Fig. 4: the face ResNet-50 is frozen; the MLP and the mouth-crop ResNet-50 are trainable | V |
| 7 | Stages | 1a uses images alone: no audio, no sync labels, frames with a visible mouth | Confirmed | §4.1 | V |
| 8 | Stages | 1M iterations, batch 32, AdamW, OneCycle 1e-4 to 1e-8 | Confirmed | §4.2 (PDF), on 8 H100 GPUs | V |
| 9 | Stages | Distillation in the last 200k iterations of 1a, no extra run | Confirmed | §4.2 | V |
| 10 | Stages | The student reads "the whole image", so inference needs none of the teacher's alignment and cropping | Not checkable | Only §4.2 says so ("a single ResNet-50 that consumes the full image"). §3.1.1 says "an RGB face crop"; Fig. 4 draws the student on a mouth crop; §A.1 scales its input to 384×384. The table states one of three readings; PAPER.md §7 records the conflict | ? |
| 11 | Stages | 1b: L_θ starts from R_φ and trains on pseudo-pairs R_φ makes, for 200k iterations | Confirmed | §3.1.2, §A.2, §4.2 | V |
| 12 | Stages | Stage 2: a 150M-parameter transformer, trained by flow matching | Confirmed | §4.2, §3.2. Table A.3 adds up to about 155M (8 blocks of 18 × 1024² weights, plus the embeddings) | V; count I |
| 13 | Stages | Stage 2: AdamW, constant 5e-5 | Confirmed | §4.2: "AdamW optimizer with default parameters and a constant 5×10⁻⁵ learning rate" | V |
| 14 | Stages | No steps, batch or hardware for Stage 2 | Confirmed | The searches above | V |
| 15 | Stages | Pretrained and never trained: the SDXL VAE, the expression encoder, wav2vec 2.0, e(a) | Confirmed | §3.1.1: "frozen VAE"; Fig. 4: snowflake on the face ResNet-50; Fig. 3 panel 2: snowflakes on Wav2Vec and the Emotion Encoder; §3.2: "pre-trained audio emotion encoder". The addendum leaves one out: after 1a the lips encoder is frozen too (Fig. 3, Mask Removal and Stage 2 panels) | V |
| 16 | Stages | Stage 1 uses images; Stage 2 uses audio-video data | Confirmed | §4.1 | V |
| 17 | Point 1 | Distillation is not a stage of its own | Confirmed | §4.2 | V |
| 18 | Point 1 | "Nothing downstream depends on it" | Wrong for v3 | Fig. 4 caption: "A distilled ResNet-34 replicates this mapping on inference". At inference, the only step from image to lips vector is Stage 2's K reference latents: §3.2 ("from audio and source lip latents"); Fig. 3 panel 3 ("K reference mouths" taken from the frames to lip-sync). So v3's inference conditioning runs on the student. The claim holds for our code only, which has no reference vectors | V (caption); I (that the references use the student) |
| 19 | Point 1 | It is the only distillation in the paper | Confirmed | `distil`: 7 hits, all the lips encoder (§3.1.1; Fig. 4 twice; §4.2 three times; §A.1). `teacher`, `student`: none | V |
| 20 | Point 1 | Teacher: the frozen expression encoder with its MLP, plus the mouth-crop residual. Student: one ResNet | Confirmed | Fig. 4, §3.1.1, §4.2. Fig. 4 draws the residual's network as a trainable ResNet-50; §5 calls it "a lightweight ResNet" | V |
| 21 | Point 1 | Quote: "matching the outputs of the full pipeline over the last 200k iterations of Stage 1 reconstruction training" | Confirmed | §4.2 | V |
| 22 | Point 1 | The reason is speed: "the expression backbone requires several alignment/cropping steps" | Confirmed | §4.2; §3.1.1: "For faster inference" | V |
| 23 | Point 1 | "It adds nothing to quality" | Not checkable | v3 never measures the student against the teacher | ? |
| 24 | Point 1 | "LipsChange does not use it" | Not checkable | Fig. 3's Mask Removal panel runs a frozen "Lips Encoder" on the random mouth and on the GT mouth, without saying which one. LipsChange starts after reconstruction converges (§A.2), when the student exists | ? |
| 25 | Point 1 | §3.1.2 does not call self-refinement distillation | Confirmed | §3.1.2 | V |
| 26 | Point 2 | The distillation loss is not given | Confirmed, with one addition | No loss type anywhere. But Fig. 4 puts the "Loss" between the student's [B, 12] and the teacher's [B, 12]: it matches vectors, not the editor's output | V |
| 27 | Point 2 | Not said whether the student runs alone or beside the teacher while it trains | Confirmed | §4.2 is the only text, and it does not say which z_lips the editor gets in those 200k iterations | V |
| 28 | Point 2 | Not said whether the student replaces the face-parsing mouth crop; "nothing says that stops at inference" | Wrong | §3.1.1: "we distill these two models into a compact image encoder ... that predicts z_lips directly". Fig. 4: the student alone outputs all 12 dimensions. §A.2 and §C.1: inference needs no "segmentation". So the student replaces the mouth-crop branch and its crop. Only the student's own input is open (row 10). Right: §3.1.3 and §5 put the lips mask and the residual's crop on face parsing | V |
| 29 | Point 2 | Not said whether Stage 2's targets come from the teacher or the student | Confirmed | Fig. 3 panel 2 says only "Lips Encoder" | V |
| 30 | Point 3 | d_cond = 12·n_id + 512 + 7 | Confirmed | Table A.3. v3 does not say which wav2vec 2.0 output is 512-D: its CNN encoder gives 512, its transformer layers 768 or 1024 | V; layer ? |
| 31 | Point 3 | In training the K lips latents are "randomly sampled" | Confirmed | §3.2 (below Eq. 12), §4.2 | V |
| 32 | Point 3 | v3 never says how they are computed at inference | Partly wrong | §3.2: "At inference, we predict the lips pose ... from audio and source lip latents". Fig. 3 panel 3 takes "K reference mouths" from the frames to lip-sync. §5 mentions "references come from a different clip at inference". Open: which encoder, and how the K frames are chosen | V |
| 33 | Point 3 | The emotion encoder is not named | Confirmed | e(a) has no citation (§3.2), and none of the paper's references is a speech emotion model | V |
| 34 | Point 3 | §3.2 and §4.2 differ on the emotion input | Wrong (overstated) | Both describe one model: a pre-trained encoder that infers a class (§3.2, §4.2), 7-D (Table A.3, d_e = 7). Open: whether the 7-D input is one-hot, logits or probabilities | V; I |
| 35 | Point 3 | The target is z_mouth in §3.2 and z_lips in Eqs. 10-12 | Confirmed | §3.2 | V |
| 36 | Point 3 | Nothing says how Stage 2's training targets are computed from video | Wrong | Fig. 3 panel 2: the "GT mouth" of N frames goes through the frozen Lips Encoder to the loss. §3.1.1: "Stage 2 is trained to predict the same vector from audio". §4.2: "the same lips-pose vector definition as Stage 1". Open: teacher or student (row 29), and the frame rate | V |
| 37 | Point 4 | FMT: 8 blocks, hidden size 1024, 8 heads of 128, MLP 4096, adaptive layer norm in every block | Confirmed | Table A.3 | V |
| 38 | Point 4 | 60-frame sequences; sinusoidal positions and time embedding | Confirmed | Table A.3: fixed sinusoidal encoding, T = 60; sinusoidal 256-D timestep embedding with an MLP | V |
| 39 | Point 4 | Decoder: LayerNorm and AdaLN, then Linear to 12 | Confirmed | Table A.3, "Output Decoder". Its text says Linear(d_h → d_w); its dims column says 1024 → 12. "d_w" is left over from v1 (PAPER.md §2.1) | V |
| 40 | Point 4 | Transformer editor: 16 blocks, width 1024, 16 heads | Confirmed | Table A.2 (16 heads × 64 = 1024) | V |
| 41 | Point 5 | LipsChange has no loss of its own | Confirmed | §A.2: "the same objective as in Section 3.1.3" | V |
| 42 | Point 5 | No learning rate of its own | Confirmed | §4.2 gives one schedule, for "Stage 1 (Reconstruction & LipsChange)". Whether it restarts for LipsChange is not said | V |
| 43 | Point 5 | Nothing on whether R_φ is frozen while it makes pairs | Wrong | Fig. 3, Mask Removal panel: the Reconstruction Network and the Lips Encoder carry the frozen mark; only LipsChange carries the trainable one. The text is silent | V |
| 44 | Point 5 | Nothing on the distribution the pair's lips vector comes from | Partly wrong | Fig. 3, Mask Removal panel: a "Random mouth" (another person's) goes through the frozen Lips Encoder into R_φ. §5: "we can borrow lips-poses across identities to increase pose diversity". Open: how the random mouth is drawn | V |
| 45 | Point 6 | Inference never runs R_φ | Confirmed | Fig. 3 panel 3; §A.2: "At test time, L runs without any explicit mouth masks" | V |
| 46 | Point 6 | wav2vec 2.0 and e(a), then the FMT with the K reference latents, then L_θ on the unmasked frame in one pass, then the frozen VAE | Confirmed | §3.2; Fig. 3 panels 2 and 3, and its caption ("in a single pass") | V |
| 47 | Point 6 | R_φ and the teacher are training-only | Confirmed | Fig. 3 panel 3 (R_φ); Fig. 4 caption (the student runs "on inference") | V; teacher I |
| 48 | Point 6 | No number of flow-matching sampling steps | Confirmed | The searches above | V |
| 49 | Point 7 | The lips encoder trains inside 1a | Confirmed | §4.2; Fig. 3 panel 1 | V |

**Count:** 49 claims. 39 confirmed; 7 wrong or partly wrong (rows 18, 28, 32, 34, 36, 43, 44); 3 not checkable (rows 10, 23, 24).

### 2. The repository claims

| # | Claim | Verdict | Source | Mark |
|---|---|---|---|---|
| 50 | The first end-to-end pass does not need the distilled encoder | Confirmed | `scripts/inference/audio_to_video.py:291-316`: Stage 2, then the editor; no lips encoder in the path | V |
| 51 | Our lips encoder "is cheap and already runs at inference" | Wrong | It does not run in the audio path at all (same lines): our Stage 2 takes audio alone. It runs in training (Stage 1; LipsChange, `lipschange_trainer.py:254`; Stage 2's targets, `train_stage2.py:46-73`) and in video-driven scoring. On every frame it needs landmarks and MediaPipe blendshapes (EX-31, Motivation). A student would speed up nothing today. It would matter only if EX-13's reference vectors are computed at inference | V |
| 52 | A student would copy a teacher that is still changing (EX-29, EX-27, the Stage 2 work) | Confirmed in part | EX-31's "Depends on" names EX-29 and EX-27. The Stage 2 work does not change the teacher; EX-08 (the vector's shape) would | V; I |
| 53 | Parked in EX-31 | Confirmed | EX-31's Status: "Parked (2026-12-13)" | V |
| 54 | Our Stage 1.5 matches v3's 1b by design | Confirmed, with recorded exceptions | As in v3: L_θ is a copy of R_φ (`lipschange_trainer.py:504-518`); R_φ and the lips encoder are frozen (`:126-135`), as Fig. 3 draws them; 2/3 S → S̃ and 1/3 S̃ → S; Stage 1's loss (`:288-309`; the asymmetric option is off by default, `train_lipschange.py:55`); the whole frame as input (`:297-303`). Different, and listed in BUG-21's "Unchanged": 5e-5 cosine, batch 4, z_lips drawn within the batch. Not recorded: the reference input (§3 below, row 4) | V |
| 55 | About 14k steps against 200k | Confirmed; one citation wrong | EX-02 Step 2: "about 14k steps at batch 4". The rehearsal (BUG-21) ran the same 10 epochs at batch 4 on the same footage (I). The 200k is in §4.2, not §3.1.2. v3 gives batch 32 only for the reconstruction phase. If LipsChange keeps it, the gap in samples is 6.4M against 56k, far more than 14 to 1 in steps. BUG-21 writes "200k iterations at batch 32" as if v3 said so | V; batch ? |
| 56 | Stage 2's gaps (wav2vec 2.0, e(a), K references, a 150M transformer on 60-frame windows) are in EX-12 and EX-13 | Partly wrong | wav2vec 2.0: EX-12, "What to try" item 2. e(a) and K: EX-13. The 150M transformer is in neither: EX-13 puts "the flow-matching transformer itself" out of scope, and EX-12 tests front ends and look-ahead only. DECISIONS.md records the TCN as intentional and names EX-12 as its test, but EX-12 does not test it. The 60-frame window is named only in EX-13's Source line and, as context, in BUG-23. Ours is 50 frames: 2.0 s at 25 fps (`scripts/data/config.py:193`, `scripts/models/audio_predictor.py:18`) | V |

**Count:** 7 claims. 5 confirmed (one with a wrong citation); 2 wrong or partly wrong (rows 51, 56).

### 3. Differences between v3 and the code that no ticket, DECISIONS.md row or RECIPE.md row records

| # | Difference | Where v3 says it | Where our code does otherwise | Recorded? | Mark |
|---|---|---|---|---|---|
| 1 | Stage 2's optimiser: AdamW with default parameters, constant 5e-5 | §4.2 | AdamW at 1e-4, weight decay 1e-4, and `ReduceLROnPlateau`, which halves the rate after 5 validations without improvement (`train_stage2.py:113`, `:242-252`; `models/config.py:209-210`) | No. AUDIT.md §2 gives v3's rate only; BUG-24 and EX-30 discuss the plateau schedule, but not as a deviation | V |
| 2 | Stage 2's window: T = 60 frames | Table A.3 | 50 frames: 2.0 s chunks at 25 fps (`scripts/data/config.py:193`; `models/audio_predictor.py:18`), and inference windows of the same length (BUG-23) | Only as context: BUG-23 line 34 and EX-13's Source. v3 gives no frame rate, so its window in seconds is unknown | V; seconds ? |
| 3 | The mouth-crop network: a trainable ResNet-50 (Fig. 4); "a lightweight ResNet" (§5); "a lightweight CNN" (§3.1.1) | Fig. 4, §5 | Four stride-2 3×3 convolutions with BatchNorm, on a 64×64 crop (`models/flashlips_encoder.py:71-107`; `models/config.py:33-34`) | No. PAPER.md §3 and AUDIT.md §2 describe v3's side; EX-08 changes only the branch's width | V |
| 4 | LipsChange's reference input. Fig. 3 feeds one encoded image into both latent slots: the lip-altered frame in the Mask Removal panel, the frame to lip-sync at inference. The text names no reference for LipsChange | Fig. 3, a diagram only | A frame of the curated pool, as in Stage 1 (`lipschange_trainer.py:247`, `:301`). At inference, the pool's first frame for every frame (`audio_to_video.py:302-307`) | No. RS-08, in progress, studies what LipsChange's input shows | I |
| 5 | Stage 2's head: a 150M transformer over 60-frame windows | §4.2, Table A.3 | Mel, then a 1D CNN, then a causal TCN of 6 layers of 256 (`models/config.py:188-192`) | Recorded as a deviation (DECISIONS.md, Stage 2 row; RECIPE.md, audio-model row), but no ticket tests it (row 56) | V |
| 6 | At inference the masked editor runs; v3 runs LipsChange mask-free | Fig. 3 panel 3; §A.2 | `audio_to_video.py:72-73`, `:208`. The code runs whichever editor the folder holds, LipsChange first (`models/character_loader.py:90-95`) | At `da37653`, only implicitly (RECIPE.md: LipsChange "Not in the recipe"). Recorded since `7d0bf82`: a DECISIONS.md row and RECIPE.md's LipsChange row | V |

**Covered** (each recorded where it should be):
- the distilled encoder: DECISIONS.md, RECIPE.md, EX-31;
- LipsChange's budget, rate, batch and in-batch z_lips: BUG-21, RECIPE.md, EX-32;
- wav2vec 2.0, e(a) and the K references: DECISIONS.md, EX-12, EX-13;
- the expression branch: DECISIONS.md;
- Stage 1's length and schedule: DECISIONS.md, RECIPE.md, EX-17;
- the 32-D sum: EX-08;
- ColorJitter: EX-06;
- the hole: EX-22, EX-25, EX-28;
- compositing: EX-07.

**No difference:**
- The editor U-Net follows Table A.1 block for block (`models/flashlips_unet.py:144-225`).
- The lips encoder trains with the editor (`train_stage1.py:321-322`) and is frozen afterwards (`lipschange_trainer.py:134-135`, `train_stage2.py:192-193`), as §4.2 and Fig. 3 say.
- Stage 2's targets come from the frozen paired encoder on Stage 1's masks (`train_stage2.py:46-73`), as Fig. 3 panel 2 draws them.

### Wrong or uncovered, most important first

1. **"Nothing downstream depends on" the distilled encoder (row 18) is wrong for v3.** v3's student is its inference lips encoder (Fig. 4 caption). At inference its only job is Stage 2's K reference latents. The claim holds for our code only because we have no reference vectors. EX-31's park stands, but the student matters only once EX-13 is adopted; EX-31 lists EX-13 as related, not as a dependency.
2. **"Nothing says how Stage 2's training targets are computed" (row 36) is wrong.** Fig. 3 panel 2 computes them with the frozen Lips Encoder on the GT mouths. Only teacher or student is open.
3. **"Nothing on whether R_φ is frozen" (row 43) is wrong.** Fig. 3 marks R_φ and the lips encoder frozen during Mask Removal. Our code freezes both, so it agrees with v3.
4. **The student and the face-parsing crop (row 28): wrong.** v3 distils "these two models", the mouth-crop branch included, and says inference needs no segmentation.
5. **"Our lips encoder already runs at inference" (row 51) is wrong.** Our audio path runs no lips encoder.
6. **"Stage 2's gaps are in EX-12 and EX-13" (row 56) is partly wrong.** No ticket tests the transformer head or the 60-frame window. DECISIONS.md's "Tested by EX-12" for the TCN claims more than EX-12 tests.
7. **Uncovered: Stage 2's optimiser and schedule** (§3, row 1).
8. **The K reference latents at inference (row 32) and the pair's lips vector (row 44): partly wrong.** v3 says where they come from (the frames to lip-sync; random mouths, borrowed across identities). It leaves open how they are chosen.
9. **Uncovered, smaller:** Stage 2's window, 60 against 50 frames; the mouth-crop network; and, from Fig. 3 alone, LipsChange's reference input (§3, rows 2-4).
10. **"§3.2 and §4.2 differ" on the emotion input (row 34) is overstated.** Both describe one 7-class encoder.
11. **Citations:** the 200k is in §4.2, not §3.1.2 (row 55). BUG-21's "200k iterations at batch 32" gives LipsChange a batch v3 does not state.

## Gaps

- Fig. 3 and Fig. 4 were read from the HTML's images. The frozen and trainable marks are icons in a diagram, not text. Rows 15, 36, 43 and 44, and §3 row 4, rest on them.
- The CVPR copy and the supplementary video were not re-read. PAPER.md §2.2 found the CVPR copy's method identical to v3's.
- The U-Net of Table A.1 adds up to about 183M parameters by my count; our `flashlips_unet.py` follows the table. §4.2 says 250M. The gap may be the lips encoder's ResNet-50 and other trainable parts; v3 does not say. No record mentions it.
- DECISIONS.md's training-budget row still reads "50 epochs, batch 24, cosine from 2e-4": the `exp_*.yaml` values. The recipe is 100 epochs at batch 16 and 1e-4 (RECIPE.md; `base.yaml`, `l40s.yaml`).
- The rehearsal's step count (row 55) was inferred from its epochs and batch size; its log was not read.
- The addendum's opening paragraph has an editing slip: "The agentI re-read".
- The code was read, not run. No model was built.
