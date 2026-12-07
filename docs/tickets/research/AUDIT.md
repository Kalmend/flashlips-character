# RS-03 Audit: the code against the two symptoms

Oliver's decisions are in [DECISIONS.md](DECISIONS.md); where they differ from this audit, DECISIONS.md wins. In particular ([D1](DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)): the intentional deviations this audit lists among the causes (the ColorJitter scope, the 32-D summed lips vector, cross-reconstruction, the mel + TCN Stage 2) are hypotheses to test, not defects.

| | |
|---|---|
| Date | 2026-12-07 |
| Baseline | `main` @ `ef8f068` |
| Status | Research only. Nothing is decided. No code was changed. |
| Environment | Windows 11, RTX 1000 Ada laptop GPU (6 GB), repo `.venv` (Python 3.12): mediapipe 1.3.0, insightface 2.1, numpy 2.5, opencv 5.1, diffusers 0.43, transformers 5.26, librosa 1.0. No character data, no checkpoints, no training logs. |

## How to read this

Every claim carries a tag.

- **V**: verified. Either I read the code at the cited `path:line` ("V, read") or I ran it ("V, ran"). Experiments are E01 to E05, listed in §7.
- **I**: inferred from verified facts. Not tested.
- **?**: not found or not measured.

Paper references:

- `v3:N` is line N of my text extraction of arXiv 2512.20033 v3, at `output/audit/paper_dl/v3.txt`. I read those lines myself.
- **(RS-01)** marks a fact taken from `docs/tickets/research/PAPER.md` that I did not check myself.

Two symptoms are audited:

- **Lost expressiveness**: the mouth opens and shapes less than the speech or the driving frame asks for.
- **Colour mismatch**: the generated region does not match the colour of the face around it.

---

## 1. Summary

### Lost expressiveness

**Most likely cause: inference feeds the editor a different lips vector from the one it was trained on.** Confidence: high that the mismatch exists (V). Medium that it causes the muting (I).

There are three different z_lips paths:

| Path | Encoder | Mouth crop |
|---|---|---|
| Stage 1 training | live encoder | box from the mouth mask |
| Manual runner (video-driven) | EMA encoder | default box (no mask is passed) |
| Stage 2 targets | live encoder | default box |

The EMA encoder never receives BatchNorm statistics. Its running mean and variance stay at their initial values.

- In E03, a briefly trained encoder gave an EMA z_lips that differed by 106% from the live one.
- The mouth-crop part z_add shrank from norm 4.2 to 0.89.
- The default crop box overlaps the training box with IoU 0.49 to 0.61 (E01).

**Second: the latent-space horizontal flip corrupts half of the training samples** whenever pre-computed latents exist. The README makes pre-computing a standard step. Confidence: medium.

- E02: decoding the flipped latent gives 25.6 dB PSNR, against 38.2 dB for the correct path.
- The latent targets and pixel targets disagree, which pushes the mouth toward an average.

**Third: LipsChange copies R_φ.** Two thirds of its targets are R_φ outputs, and the code itself mentions R_φ's "muted mouths". Confidence: high that it passes on any muting. It is not the root cause.

**Run first:**

1. Load `lips_encoder_ema_best.pt` and print the mouth-CNN BatchNorm buffers. `num_batches_tracked == 0` and `running_var == 1` confirm the EMA bug. This needs no compute.
2. Run the Stage 1 runner's cross-drive three ways:
   - EMA encoder, no mask
   - live encoder, no mask
   - live encoder, mask crop

   For each, measure the inner-lip opening of the output against the driving frame.

### Colour mismatch

**The SDXL VAE is ruled out** (V, ran E02):

- Round trip at 256 px: ΔE2000 1.4, mean colour shift below 1/255.
- Seam from pasting a VAE-decoded mouth back: below 0.6/255.
- fp16 latent storage: 82 dB PSNR against fp32.

**The repo has no paste-back or compositing step** (V). Any seam seen in a full-frame video came from tooling outside the repo, or from the model's own output inside the 256 crop.

**Most likely cause: ColorJitter is applied only to the lips-encoder input** (V). The editor's inputs and its target are never colour-shifted. With one character, the editor can learn a fixed mouth colour instead of reading colour from the surrounding skin. Confidence: medium. It rises to high if the test footage differs in exposure or grade from the training footage (?).

**Second: the latent flip.** It makes the context latent an unreliable colour cue in half of the samples (E02: ΔE 4.8 against 1.4). Confidence: medium.

**Third, for the cross-recon and alternating runs (`exp_c`) only:** the loss trains the mouth region to frame A's colour and the surround to frame B's colour. Confidence: medium.

**Run first:**

1. Check whether `data/<character>/latents/` existed on the training volume. This costs nothing and decides whether the flip bug was active.
2. With a checkpoint, apply global brightness and hue shifts to held-out frames, applying the same shift to frame and reference. Compare the mean Lab colour inside the mask with the 8 px ring outside it. If the mouth colour does not follow the shift, the ColorJitter cause is confirmed.

### Bugs, deviations or design?

The evidence points mainly at **bugs and train/inference mismatches**:

- EMA BatchNorm buffers
- crop box
- latent flip
- the alternating strategy ignoring its blur settings

Second come **deviations**: ColorJitter scope, the 32-D summed lips vector, cross-recon, and the mel + TCN Stage 2.

The **design** amplifies both:

- Deterministic L1 reconstruction regresses toward the mean.
- LipsChange learns to reproduce R_φ.

The paper offsets this with about 1M iterations and many identities (v3:584). This repo has one identity and about 35k steps (I).

---

## 2. Pipeline vs paper

| Stage | Paper | Code | Deviation? | Possible effect | V/I/? |
|---|---|---|---|---|---|
| Face crop and alignment | Not described. Resolution not given (RS-01). | InsightFace 5-point similarity warp to 256×256 (`scripts/preprocessing/face_extraction.py:38-44`, `:180-200`). Transforms are not saved (`scripts/preprocessing/character_data_pipeline.py:362-385`). | ? | The chin sits at the bottom edge of the crop (E01). A wide jaw opening can leave the crop. | V (read, ran E01) |
| Mouth mask | "Lower-face pixel mask" (v3:146). Lips mask from face parsing (v3:148). | Hull of the 106-point mouth landmarks plus jaw points, dilated 5×5 × 10 (`scripts/training/mask_generator.py:78-123`, `scripts/data/config.py:69-70`). Lips mask from landmarks (`mask_generator.py:125-169`). | Minor: landmarks replace parsing. | The mask covers 20–25% of the crop and touches the bottom edge on all six test faces (E01). | V (read, ran E01) |
| Expression branch | Frozen expression encoder plus MLP gives z_main (v3:139, v3:586). EmoPortraits (RS-01). 8-D (v3:605). | MediaPipe 52 blendshapes, then Linear → LayerNorm → ReLU → Linear → LayerNorm to 32-D (`scripts/models/flashlips_encoder.py:175-181`). | Yes (documented in the README). | LayerNorm after the first layer removes overall blendshape magnitude at init (E03-C). The MediaPipe range on speech is unknown. | V (read, ran E03) / ? |
| Mouth-crop branch | Light CNN on a lips crop from face parsing. Small residual, 4-D (v3:139, v3:605). | MouthCropCNN with BatchNorm on a 64×64 crop from the mask box +10%, 32-D (`flashlips_encoder.py:58-82`, `:201-236`). | Yes: 8× wider, and BatchNorm. | Paper Table 5: a larger residual leaks appearance (v3:605). BatchNorm makes the EMA bug possible (§3 E1). | V (read) |
| Combining the two | §3.1.1 writes a sum (v3:140). Fig. 4 caption and §5 say 12-D = 8-D + 4-D (v3:572, v3:605). The figure label says "Concatenate" (RS-01). | Sum of two 32-D vectors (`flashlips_encoder.py:273`; `scripts/models/config.py:22-24`). | Yes. The paper is internally inconsistent; the code follows the §3.1.1 formula. | The paper's control space is 12-D; here it is 32-D. That means more room for appearance and a harder Stage 2 target. | V (read) |
| Editor input | 52 channels: masked latent, f_ref(z_ref), tiled lips vector (v3:127, v3:1100). | 4 + 16 + 32 = 52 (`scripts/models/config.py:20-24`, `:60`). With a 12-D vector, f_ref would have 36 channels (RS-01). | Channel split differs. | Small. The reference gets fewer channels than in the paper. | V (read) / I |
| Editor UNet | Table A.1 (v3:1102-1130). | `scripts/models/flashlips_unet.py` matches Table A.1. It has 33 blocks; the docstring says 31. | No | None | V (read) |
| Residual output | ẑ_src = z_masked + ẑ_target (v3:130-133). | `scripts/models/visual_editor.py:345-348` | No | None | V (read) |
| Reference frame | From the same video, t frames apart (v3:119). | Random frame from a reference pool (`scripts/data/visual_editor_dataset.py:204`). Mouth blurred with σ ≤ 15, p = 0.8 (`scripts/models/config.py:118-119`; `scripts/training/training_strategy.py:277-285`). | Blur is a repo addition. | Unclear | V (read) |
| Augmentation | Stage 1: horizontal flip p = 0.5, ColorJitter (b/c/h 0.4, s 3.2, p 0.9) (v3:1082). Scope not stated (RS-01 agrees). | Images are flipped. Pre-computed latents are flipped in latent space (`visual_editor_dataset.py:232-246`), which is wrong (E02). ColorJitter only on the lips-encoder input (`training_strategy.py:255-257`, `:344-346`). Blendshapes not L/R swapped (`visual_editor_dataset.py:228`). | Yes | Half the samples are corrupted. The editor never sees colour variation. | V (read, ran E02, E04) |
| Losses | Eq. 9: latent L1, masked latent L1, masked pixel MAE, lips MAE when area ≥ τ, VGG, VGGFace (v3:149-167). | Same terms and weights (`scripts/training/losses.py:360-408`). Pixel MAE sums 3 channels over the pixel count (`:377-381`). τ is checked on the batch sum (`:385-396`). | Minor | The pixel terms weigh 3× the paper's MAE. | V (read) |
| Training strategy | Self-reconstruction only. | Adds cross-recon and alternating (`training_strategy.py:322-489`). | Yes | Conflicting targets (§3 E3, §4 C3). | V (read) |
| EMA | Not mentioned in the v3 text (?). | Parameters only; BatchNorm buffers never copied (`scripts/training/stage1_trainer.py:247-266`). The loader prefers the EMA encoder (`scripts/models/character_loader.py:87-90`). Validation uses the live models (`stage1_trainer.py:448-449`, `:486-490`). | Repo addition | The EMA encoder is broken at inference (E03). | V (read, ran E03) |
| Training length | 1M iterations, batch 32, OneCycle 1e-4 → 1e-8 (v3:584). | `exp_a/b/c.yaml`: 50 epochs, batch 24, lr 2e-4, cosine. About 35k steps on about 19.8k frames. | Yes | Under-training; output regresses to the mean. | V (read) / I (step count) |
| LipsChange | Init from the reconstruction weights. Pairs S → S̃ with p = 2/3 and S̃ → S with p = 1/3 (v3:1096). 200k iterations (v3:584). Lips poses can be borrowed across identities (v3:604). | Same direction mix (`scripts/training/lipschange_trainer.py:37-38`, `:206-214`). z_lips by permuting within the batch (`:200-201`). Zero-blendshape and random-encoder fallbacks (`:190-191`, `:476-486`). | One identity only | Inherits R_φ's muting and colour (§3 E4, §4 C5). | V (read) |
| Lips encoder at inference | Distilled ResNet on the full image (v3:141, v3:586). | No distillation. The runner calls the encoder without a mask, so the default box is used (`flashlips_encoder.py:264-267`; `scripts/tests/manual_test_runner_stage1.py:355`, `:491`, `:792`). | Yes | Crop mismatch (§3 E1). | V (read, ran E01, E03) |
| Stage 2 model | Transformer, 150M parameters. wav2vec 2.0, an emotion class and K = 4 reference lips vectors. Constant lr 5e-5 (v3:588, v3:608). | 80-bin mel → 1D CNN → 6-layer dilated TCN with GroupNorm. No reference vectors, no emotion (`scripts/models/audio_encoder.py:45-84`, `:141-161`; `scripts/models/audio_predictor.py:44-78`). | Yes (documented) | GroupNorm over time makes the output non-causal and dependent on chunk length (E05). Convolutional look-ahead is 80 ms. | V (read, ran E05) |
| Stage 2 objective | OT conditional flow matching (v3:174). | OT-CFM, Euler 10 steps. z_t enters by zero-padding into the hidden channels (`audio_predictor.py:174-188`, `:202-234`). | Same objective | — | V (read) |
| Stage 2 targets | The same lips vector as Stage 1 (v3:588). | Live encoder `lips_encoder_best.pt` with no mask, so the default box (`scripts/training/train_stage2.py:101-104`, `:209`, `:251`). | Yes | The targets differ from what the editor was trained on. | V (read) |
| VAE | SDXL VAE (v3:120). Precision not stated (RS-01). | fp32 encode/decode, output clamped; latents stored as fp16 (`visual_editor.py:192-265`; `scripts/preprocessing/precompute_latents.py:125-177`). | No | None measurable (E02). | V (read, ran E02) |
| Compositing | Nothing on paste-back, blending or colour correction (RS-01). | None. `get_inverse_transform` exists but is unused (`face_extraction.py:257-273`). The Stage 2 runner is broken (`scripts/tests/manual_test_runner_stage2.py:117`, `:148`, `:476`). | — | The output is the 256 crop only. There is no working audio → video path. | V (read) |

---

## 3. Lost expressiveness: ranked causes

### E1. Inference z_lips differs from training z_lips: EMA BatchNorm and crop box

**Evidence:**

- `stage1_trainer.py:247-266`: the EMA update loops over `named_parameters()` only. Buffers are never copied (V, read).
- `stage1_trainer.py:217-240`: the EMA encoder is a `deepcopy` made at start-up, so its buffers stay at mean 0, var 1 (V, read).
- `flashlips_encoder.py:61-76`: four BatchNorm2d layers (V, read).
- `character_loader.py:87-90` prefers `lips_encoder_ema_best.pt` (V, read).
- Validation runs the live models (`stage1_trainer.py:448-449`), so the fault never shows in the validation loss (V, read).
- Crop: training passes the mouth mask (`training_strategy.py:265`). The runner passes no mask (`manual_test_runner_stage1.py:355`, `:491`, `:792`), so the default box H 0.55–0.95, W 0.25–0.75 is used (`flashlips_encoder.py:264-267`) (V, read).
- E01: the training box is 1.4 to 1.7× wider than the default box. IoU 0.49 to 0.61 (V, ran).
- E03-A, with ema_decay = 0 so the EMA parameters equal the live ones:
  - EMA first-BN running_var 1.0 against 0.017 live; num_batches_tracked 0.
  - z_lips relative error 106%.
  - z_add norm 0.89 against 4.2 (V, ran).
- E03-D: the default crop differs from the training crop by 35/255 mean absolute pixel difference (V, ran).

**Mechanism:**

- The first BatchNorm divides by 1 instead of about 0.13, so its output is about 7.7× too small.
- z_add collapses and shifts. z_add is the branch that sees the actual mouth.
- A smaller, shifted z_lips asks the editor for a different, weaker edit.
- The crop mismatch shows the CNN a narrower, higher view of the mouth than it was trained on.

**Scope:**

- Video-driven inference through the runner: both faults apply.
- Audio-driven output: only the crop fault applies. Stage 2 targets come from the live encoder with the default box, and LipsChange was trained with the mask box.

**Confidence:** high that the mismatch exists (V). Medium that it causes the muting (I). The size and sign of the effect on trained weights are not measured.

**Cheapest experiment:**

1. `torch.load` the two encoder checkpoints and print `mouth_cnn` BatchNorm buffers (zero compute).
2. Run the runner's cross-drive with (EMA, no mask), (live, no mask) and (live, mask). Measure output inner-lip distance (landmarks 52–71) against the driving frame.

### E2. Latent-space horizontal flip corrupts half the samples

**Evidence:**

- `visual_editor_dataset.py:116-121`: pre-computed latents are used whenever both files exist (V, read).
- `visual_editor_dataset.py:232-246`: `torch.flip` is applied to z_target, z_target_masked and z_reference (V, read).
- The claim "flip_h(encode(x)) == encode(flip_h(x))" is false (`visual_editor_dataset.py:116`, `:234`; `scripts/preprocessing/precompute_latents.py:21-24`).
- `README.md:129-130` makes pre-computing step 3 of the standard pipeline (V, read).
- E02:
  - decode(flip(E(x))) against flip(x): PSNR 25.6 dB, against 38.2 dB for decode(E(flip(x))).
  - Latent relative error 0.75.
  - ΔE 4.8 against 1.4.
  - Visibly blocky, with colour fringes (`output/audit/e02/vis_*.png`) (V, ran).

**Mechanism:**

- In flipped samples the editor gets a wrong masked latent and a wrong reference latent.
- The latent L1 terms target the wrong latent. The pixel and VGG terms target the correctly flipped image.
- Inside the mouth the two targets disagree. An L1 model settles on a smoother, average mouth.
- The editor also learns that context is unreliable.

**Confidence:** medium. It was active only if `latents/` existed during training (?). The README suggests it did (I).

**Cheapest experiment:**

1. Check the training volume for `data/<character>/latents/latents.npy` (zero cost).
2. With a checkpoint, run forward-only loss over a few hundred batches with the flip forced on and then off. A clear loss gap shows the model absorbed the conflict.

### E3. Cross-recon and alternating loss conflict (`exp_c`)

**Evidence:**

- `losses.py:494-505`: VGG (weight 50) and VGGFace (weight 5) compare the whole output image with `identity_source` (frame B, including B's mouth) (V, read).
- `losses.py:464-491`: the latent and pixel mouth terms target frame A (V, read).
- `training_strategy.py:372-384`: the mouth mask comes from B and the lips mask from A (V, read).
- `AlternatingStrategy` builds `SelfReconStrategy()` with config defaults (`training_strategy.py:405-408`). `create_strategy` passes only `warmup_epochs` (`:486-489`), default 0. So `exp_c.yaml`'s `ref_corrupt_sigma_max: 0` is ignored: σ 15, p 0.8 are used (V, read).

**Mechanism:**

- A full-image perceptual loss at weight 50 pulls the mouth toward B's mouth. The L1 terms pull it toward A's.
- The compromise moves the mouth less than A asks for.
- A's lips can also fall outside B's mask, where the loss trains them toward B.

**Confidence:** medium for `exp_c` runs. Not relevant to `self_recon` runs.

**Cheapest experiment:**

1. Read the strategy from the checkpoint's `extra_state` or the run config.
2. On an `exp_c` checkpoint, evaluate VGG-to-B and L1-to-A separately on cross samples. If both cannot be low at once, the conflict is active.

### E4. LipsChange inherits R_φ's muting

**Evidence:**

- `lipschange_trainer.py:206-214`: two thirds of the targets are R_φ outputs (V, read).
- The docstring at `lipschange_trainer.py:58-61` and the comment at `:238` mention R_φ's "muted mouths" and "brightness drift". So do `scripts/training/train_lipschange.py:153-154` (V, read).
- `character_loader.py:58-63` prefers the LipsChange checkpoints at inference (V, read).
- The paper uses the same 2/3 rule (v3:1096), so this is the design.

**Mechanism:** LipsChange is trained to produce what R_φ produces. Any muting in R_φ becomes the LipsChange output.

**Confidence:** high that it propagates muting. It is not the root cause.

**Cheapest experiment:** drive R_φ (`visual_editor_best.pt`) and LipsChange with the same z_lips. If both are equally muted, fix R_φ first.

### E5. Stage 2 design and targets (audio-driven output only)

**Evidence:**

- E05: every TCN block uses GroupNorm over (C, T) (`audio_predictor.py:53-54`). A perturbation 2.4 s later still changes frame 0, by 2–9% of the maximum change. With GroupNorm removed, the look-ahead is 80 ms (V, ran).
- Targets use the default box (`train_stage2.py:209`, `:251`) (V, read).
- There are no reference lips vectors and no emotion class (paper v3:588, v3:608) (V, read).
- The 32-D target includes appearance. The paper says the vector should carry minimal appearance because "Stage 2 … cannot infer appearance from audio" (v3:604) (V, read).

**Mechanism (I):**

- With weak audio evidence, flow-matching samples fall near the mean pose.
- 80 ms of look-ahead is short for mouth shapes that start before the sound.
- Appearance dimensions in the target are noise that audio cannot explain.

**Confidence:** medium for audio-driven muting. It does not explain video-driven muting.

**Cheapest experiment:** on held-out clips, compute the per-dimension standard deviation over time of predicted z_lips against the target z_lips. No decoding is needed. A ratio well below 1 means Stage 2 mutes.

### E6. Under-training and regression to the mean

**Evidence:**

- The paper uses 1M iterations at batch 32 (v3:584) (V, read).
- `exp_a/b/c.yaml:4-5` use 50 epochs at batch 24 (V, read). With about 19.8k frames and an 85% train split, that is about 35k steps (I).

**Mechanism:** an L1-trained deterministic editor first learns the average mouth and the extremes last.

**Confidence:** low-medium.

**Cheapest experiment:** read the validation `l1_pixel_lips` curve from the run logs. If it is still falling at the end, the run stopped early.

### E7. Blendshape MLP loses magnitude at init

**Evidence:**

- `flashlips_encoder.py:175-181` (V, read).
- E03-C: scaling the blendshape vector changes z_main by at most 1e-6. A single-coefficient ramp gives cosine 0.9999999 to the first value (V, ran).
- With a first-layer bias of std 0.1, the minimum cosine is 0.86 (V, ran).

**Mechanism:** LayerNorm(Wx) is invariant to the scale of x when the bias is zero. "Slightly open" and "wide open" start out as the same code. Training must learn biases to separate them.

**Confidence:** low-medium.

**Cheapest experiment:** on the trained encoder, feed a jawOpen ramp from 0 to 0.8 and plot ‖z_main(x) − z_main(0)‖.

### E8. 32-D summed mouth-crop residual, against the paper's 4-D

**Evidence:** `config.py:22-24`, `flashlips_encoder.py:273` (V, read). Paper §5, Table 5 (v3:605): a larger residual improves reconstruction but leaks appearance.

**Mechanism (I):** the editor may come to rely on z_add. When z_add is off at inference (E1), the edit fails. Stage 2 must also predict a wider, appearance-heavy target.

**Confidence:** I, low-medium.

### E9. Chin at the bottom edge of the crop

**Evidence:** E01. The mouth mask touches the bottom edge on all 6 test faces (V, ran).

**Mechanism (I):** a wide jaw opening pushes the chin out of the crop. There is little room to render it, and training data with large openings is clipped.

**Confidence:** low-medium.

**Cheapest experiment:** on the character data, count the frames where any jaw contour landmark lies below y = 250.

### E10. In the runner the reference is the frame being edited

**Evidence:**

- `manual_test_runner_stage1.py:364`, `:499`: the reference is the same frame as the editor input (V, read).
- Training uses a different pool frame (`visual_editor_dataset.py:204`), usually with a blurred mouth (V, read).

**Mechanism (I):** the reference shows the original mouth sharply. The editor can copy it, which pulls the output toward the original pose.

**Confidence:** low-medium.

**Cheapest experiment:** rerun the runner with a different reference frame.

### E11. Flip without a left/right swap of blendshapes

**Evidence:**

- `visual_editor_dataset.py:228` (V, read).
- E04: mouth L/R pairs differ by 0.028 unswapped against 0.021 swapped. 0.021 is MediaPipe's own noise floor (V, ran).

**Confidence:** low. The effect is small.

---

## 4. Colour mismatch: ranked causes

**Ruled out** (V, ran E02 on 6 aligned 256 crops):

- **VAE round trip:** 38.2 dB, ΔE 1.43 overall, 1.8 on the lips. Mean RGB shift below 1/255 in every region.
- **Pasting the decoded mouth into the original:** the seam step is below 0.6/255.
- **fp16 latent storage:** 82 dB against fp32.

**Not in the repo** (V, read): paste-back, blending, colour transfer. Inverse transforms are not saved.

### C1. ColorJitter only on the lips-encoder input

**Evidence:**

- `training_strategy.py:255-257` and `:344-346` jitter `gt_for_lips` only (V, read).
- The masked target, the reference and the loss target are never jittered (V, read).
- The paper applies ColorJitter "for Stage 1" (v3:1082) without naming the inputs (V, read; RS-01 agrees).
- E03-B: jitter moves the crop mean RGB from (0.76, 0.53, 0.40) to (0.61, 0.50, 0.49). Only the encoder sees this (V, ran).

**Mechanism (I):**

- One character and few lighting setups mean the mouth colour is nearly constant across training.
- The editor can paint the average mouth colour without reading the surrounding skin.
- On a frame with different exposure, white balance or grade, the mouth keeps the training colour.
- The paper trains on many identities and scenes, so its editor must read colour from context.

**Confidence:** medium. High if the symptomatic frames differ in colour from the training frames (?).

**Cheapest experiment:**

1. Apply global colour shifts to held-out frames, with the same shift on frame and reference. Measure the Lab mean inside the mask against the 8 px ring outside.
2. Data only, no model: the spread of per-frame mean Lab over the dataset. If it is tiny, the editor never had to read colour.

### C2. Latent-space flip

**Evidence:** as in E2. E02 adds a mean shift of (−0.8, +1.7, −1.4)/255 and ΔE 4.8 for the flipped-latent decode (V, ran).

**Mechanism (I):** in half of the samples the context latent has the wrong colour and texture, while the pixel target has the right colour. The editor learns to trust its own colour prior over the context.

**Confidence:** medium, if `latents/` existed.

**Cheapest experiment:** same as E2.

### C3. Cross-recon trains a colour step at the mask edge (`exp_c`)

**Evidence:**

- `losses.py:456-469`: non-mouth latent → B, mouth latent → A (V, read).
- `:472-491`: mouth and lips pixels → A (V, read).
- `:494-505`: VGG over the whole image → B (V, read).
- A and B are random frames from the pool (`visual_editor_dataset.py:204`) (V, read).

**Mechanism:** when A and B differ in lighting, the loss asks for A's colour inside B's mask and B's colour outside it. That is a colour step at the mask edge.

**Confidence:** medium for `exp_c` runs. None for `self_recon`.

**Cheapest experiment:** on an `exp_c` checkpoint, run the global-shift test from C1, and compare runs with A and B from the same and from different scenes.

### C4. Weak supervision in the band just outside the mask

**Evidence:**

- E02: masking changes the decoded image by 4.6/255 within 8 px outside the mask. 21–24% of the latent residual lies outside the latent mask (V, ran).
- Outside the mask the loss has only full-image latent L1 at weight 0.1, plus VGG (`losses.py:360-408`) (V, read).

**Mechanism (I):** the editor must repair a band outside the mask with weak, mostly perceptual supervision. Errors there show as a halo around the mouth region.

**Confidence:** low-medium.

**Cheapest experiment:** on a checkpoint, measure |output − input| by distance band outside the mask.

### C5. LipsChange inherits R_φ's colour

**Evidence:**

- `lipschange_trainer.py:58-61` and `:238`: "brightness drift" from R_φ outputs (V, read).
- The `--asymmetric-loss` workaround is off by default (`train_lipschange.py:43`, `:150-154`) (V, read).

**Mechanism:** two thirds of LipsChange targets are R_φ outputs, so any colour drift in R_φ becomes LipsChange's output colour.

**Confidence:** medium, as propagation.

**Cheapest experiment:** compare the mean colour error of R_φ and LipsChange on the same frames.

### C6. EMA z_lips out of distribution

**Evidence:** as in E1.

**Mechanism (I):** if z_add carries lip colour, a collapsed z_add shifts the colour.

**Confidence:** low.

### C7. BatchNorm train/eval shift from ColorJitter

**Evidence:** E03-B. Eval-mode z_add differs from train-mode z_add on clean crops by 5% (V, ran).

**Confidence:** low.

### C8. External compositing

**Evidence:** none. The repo has no paste-back (V, read). Where the symptom was seen is unknown (?).

**Mechanism (I):** if the 256 crop was pasted into full frames with outside tooling, a hard paste without blending would show a seam. The VAE adds less than 0.6/255 (E02), so the seam would come from the model or the tooling.

**Confidence:** ? until it is known how the videos were made.

---

## 5. Other bugs (not tied to the symptoms)

All entries are V (read) unless marked otherwise.

1. **Stage 2 crashes at the end of training.** `scripts/training/train_stage2.py:306` uses `num_epochs`, but the parameter is `epochs` (`:51`). The result is a `NameError` when the final checkpoint is saved.
2. **Stage 2 never finds the source indices.** `scripts/data/audio_predictor_dataset.py:136` loads `frames/source_indices.npy`. The pipeline writes `landmarks/source_indices.npy` (`character_data_pipeline.py:415`). Gap detection is silently disabled (`:141-144`), so chunks can span cuts in the source video.
3. **Alternating ignores the reference-blur settings** (`training_strategy.py:405-408`, `:486-489`).
4. **Alternating validation is split by epoch.** It passes `batch_idx=0` (`stage1_trainer.py:488`), and with `(batch_idx + epoch) % 2` (`training_strategy.py:453`) whole epochs are self-recon or cross-recon. Best-checkpoint selection compares different losses on even and odd epochs.
5. **Validation is random.** ColorJitter, reference blur and flip also run on the validation split. `visual_editor_dataset.py:212` has no split check. The validation loss is noisy.
6. **Resume gives the wrong learning-rate schedule.** On resume the cosine scheduler is recreated from step 0, and `base_lrs` are read from the restored (already decayed) optimizer (`stage1_trainer.py:198-207`, `:756`). `best_val_loss` is restored correctly (`:783-784`).
7. **The best EMA checkpoint is chosen by the live models' validation loss.** The EMA models are never evaluated (`stage1_trainer.py:448-449`, `:625-641`).
8. **Silent fallbacks** contrary to AGENTS.md:
   - random-weight lips encoder in LipsChange (`lipschange_trainer.py:476-486`)
   - zero blendshapes (`:190-191`)
   - a default mouth box when no mask is given (`flashlips_encoder.py:264-267`)
   - a zero landmark placeholder (`character_data_pipeline.py:379`)
   - silent skip of unmatched EMA parameter names (`stage1_trainer.py:259-261`)
9. **Wrong landmark indices.** `scripts/data/config.py:28-32` sets eye corners 60/72 and nose tip 54, but these lie inside the mouth range 52–71 (`:37-38`). They are used to normalise in `scripts/preprocessing/reference_selection.py:150-156`. `reference_selection.py:461` uses `CONFIG.UPPER_LIP_CENTER_IDX`, which does not exist.
10. **Two lips-area thresholds.** One is 100 (`scripts/models/config.py:110`), the other 200 (`scripts/data/config.py:81`). The loss compares τ with the batch sum, not per sample (`losses.py:385-396`).
11. **Pixel MAE is three times the paper's MAE.** It sums 3 channels and divides by the pixel count (`losses.py:377-381`).
12. **Inaccurate documentation:**
    - The UNet docstring says 31 blocks; the code has 33.
    - "52 MediaPipe ARKit blendshapes" (`scripts/models/config.py:27-29`, dataset docstrings) is inaccurate. MediaPipe 1.3.0 outputs 52 names including `_neutral` and without `tongueOut` (V, ran E04).
13. **Broken scripts:**
    - `scripts/tests/manual_test_runner_stage2.py:117`, `:148` import a non-existent `LipsEncoder`, and `:476` calls the encoder with the wrong arguments. There is no working audio → video path.
    - `scripts/tests/debug_zlips_usage.py:188`, `:291` pass a `mouth_mask=` keyword that does not exist.
14. **Stale tests** under `--slow`: five fail on the removed `lips_proj` and `LipsEncoder` (§6).
15. **Wrong deployment example.** `scripts/deployment/README.md:52`, `:111` suggest `training.strategy=alternate`. Only `alternating` is valid.
16. **Validation is not truly held out.** Splits are random at frame level, so validation frames have near-duplicate neighbours in training. The reference pool draws from all splits.
17. **Decode clamps to [0, 1]** (`visual_editor.py:265`). Pixels out of range get zero gradient. Minor.
18. **Paste-back is not possible later.** Alignment transforms are not saved, and `get_inverse_transform` is unused (`face_extraction.py:257-273`).
19. **z_t enters Stage 2 by zero-padding** into the first 32 hidden channels (`audio_predictor.py:176`). This is a design oddity, not a crash.
20. **`requirements.txt` is unpinned**, so the environment of the May runs cannot be rebuilt.

---

## 6. Test results

Run in PowerShell from the repo root with `.venv\Scripts\python.exe -m pytest scripts/tests/ -q --tb=short`, without `2>&1`. Logs are in `output/audit/pytest_*.txt`.

| Command | Result | Time |
|---|---|---|
| default | **249 passed, 19 skipped.** Matches the baseline. | 79 s |
| `--with-models` | 249 passed, 19 skipped. Identical. The `requires_models` marker is registered in conftest but no test uses it. | 90 s |
| `--slow` | **261 passed, 6 failed, 1 skipped** | 137 s |

Failures under `--slow`:

- `test_visual_editor_trainable_params`: `AttributeError: lips_proj`. Stale test.
- `test_training_step_no_error`, `test_vram_under_limit`, `test_stage1_trainer_device_placement`, `test_stage1_trainer_gradient_accumulation`: `ImportError: LipsEncoder`. Stale tests.
- `test_inference_speed`: 5.3 FPS against an assertion of > 30. It runs the full editor with the VAE at `z_lips_dim=64` on this laptop GPU. Hardware-bound.
- Skipped: `test_data_pipeline.py:656`, which needs a GPU face model.

Warnings: four `PytestReturnNotNoneWarning`, and a Hugging Face `local_dir_use_symlinks` deprecation.

Coverage gaps (V, read): no test checks any of the following.

- latent-flip equivalence (the track-B flip tests check image mirroring only)
- that EMA buffers are copied
- that the training and inference mouth crops match
- that Stage 2 can find `source_indices.npy`

---

## 7. Experiments run

All scripts are under `output/audit/scripts/` and were run with `.venv\Scripts\python.exe`. Inputs are six public face images: the skimage astronaut and five from the insightface test image. There was no character data.

| ID | Script | Output | Result |
|---|---|---|---|
| E01 | `e01_align_and_masks.py` | `output/audit/e01/` (crops, overlays, `report.json`) | Repo `FaceExtractor` and `MaskGenerator` on 6 faces (a 112 px image failed detection). The mouth mask covers 20–25% of the crop and touches the bottom edge on all 6. The lips mask covers 4–7%. Training box vs default box IoU 0.49–0.61; the training box is 1.4–1.7× wider. |
| E02 | `e02_vae_colour.py` | `output/audit/e02/` (`summary.json`, `vis_*.png`) | SDXL VAE at 256 px through the repo's encode/decode. Round trip 38.2 dB, ΔE 1.43, shift < 1/255. Paste seam < 0.6/255. fp16 82 dB. **Latent flip: 25.6 dB vs 38.2 dB, ΔE 4.8 vs 1.4, latent relative error 0.75.** Masking bleeds 4.6/255 within 8 px outside the mask. |
| E03 | `e03_encoder_bn_ema.py` | `output/audit/e03/` | CPU, repo encoder plus repo EMA code, 300 steps. **The EMA BN buffers stay at init (var 1.0 vs 0.017, tracked 0). z_lips error 106%. z_add norm 4.2 → 0.89.** Train/eval BN shift 5%. The MLP is scale-invariant at init (cos 0.9999999), 0.86 with bias. Default vs training crop: 35/255 pixel difference, 9.5% z_lips difference (untrained). |
| E04 | `e04_mediapipe_blendshapes.py` | `output/audit/e04/` | Repo `extract_blendshapes` with mediapipe 1.3.0 on 12 crops (6 plus flips). 0 detection failures. 52 names including `_neutral`, no `tongueOut`. Flip L/R error 0.028 vs 0.021 swapped. jawOpen 0.001–0.1 on these closed-mouth faces. The tool also wrote `output/debug/extract_blendshapes/audit_char_failed_frames.npy` (gitignored). |
| E05 | `e05_stage2_lookahead.py` | `output/audit/e05/report.json` | Repo `AudioPipeline`, random init. **GroupNorm makes every frame depend on the whole 4 s chunk.** Noise added from frame 60 changes frame 0 by 2% and frame 50 by 8% of the maximum change. Without GroupNorm the look-ahead is 80 ms (2 frames). |
| — | `html2txt.py` | `output/audit/paper_dl/v3.txt` | Text of arXiv v3, used for the `v3:N` citations. |

Downloaded assets, kept under `output/audit/`: InsightFace `buffalo_l` and the MediaPipe `face_landmarker.task`.

---

## 8. Gaps

### Missing artefacts

- No checkpoints, character data or training logs. No effect was measured on trained weights. Every "cause" here is a mechanism plus a planned check.
- It is unknown which run (`self_recon` with σ 15, `exp_a`, `exp_b`, `exp_c`, or LipsChange) produced the symptoms.
- It is unknown whether `latents/` existed during training. This decides whether E2 and C2 apply.
- It is unknown how audio-driven results were produced. The Stage 2 runner is broken and Stage 2 training crashes at the end (§5 item 1).
- It is unknown whether the colour symptom was seen on the 256 crops or on full-frame composites.
- The size of the EMA effect on trained weights is not measured (E03 used a briefly trained encoder).
- The MediaPipe blendshape range on real speech is not measured. Neither is the lighting spread of the dataset.

### Paper

- The Fig. 4 "Concatenate" label comes from RS-01. I read only the caption text, "8D+4D" (v3:572).
- The paper does not give its crop resolution or alignment (RS-01).
- The documents referenced in code comments (D1–D9, Track A/B, ADR-004, ADR-006) are not in the repo.

### Version differences that could matter

- **mediapipe 1.3.0:** the Task API works (V, ran E04). The model downloaded today may differ from the May model, and blendshape values could shift (?).
- **insightface 2.1:** works (V, ran E01). It emits a FutureWarning that skimage `estimate` will be removed in skimage 2.2. That would break alignment in a later environment (V, ran).
- **diffusers 0.43:** `AutoencoderKL` loads and runs the SDXL VAE (V, ran E02).
- **librosa 1.0:** `load`, `resample(orig_sr, target_sr)`, `feature.melspectrogram` and `power_to_db` keep their signatures (V, read). Mel output was not compared with older versions (?).
- **numpy 2.5, opencv 5.1:** no failures seen in the tests or E01–E05 (V, ran).
- **transformers 5.26:** not used by the core pipeline (V, read).
- **`requirements.txt`** is unpinned, so the training environment cannot be rebuilt exactly (V, read).
