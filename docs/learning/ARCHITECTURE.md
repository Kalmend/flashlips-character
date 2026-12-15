# The models as built

As of 2026-12-15, `dev`.

This is how the networks in `scripts/models/` are put together, how they are trained and where
to look when changing them. It describes the code, not the paper: the pipeline in order, and the
paper's pipeline against ours, are in [PIPELINE.md](../PIPELINE.md); the paper's own wording and
gaps in [PAPER.md](../tickets/research/PAPER.md); the data the models read in [DATA.md](DATA.md);
which settings the recipe uses, and what lost to them, in [RECIPE.md](../tickets/RECIPE.md);
Oliver's decisions in [DECISIONS.md](../tickets/research/DECISIONS.md). Every constant quoted
below lives in `scripts/models/config.py` or `scripts/training/configs/base.yaml`; when they
disagree with this page, they win.

Every model is trained for one character (one person's footage) and used on that character
only. There is no generic model and no per-clip fitting at inference.

## Where the code lives

| Path (under `scripts/`) | What it holds |
|---|---|
| `models/visual_editor.py` | `VisualEditor`, the Stage 1 editor: VAE, reference projection, U-Net; `save_checkpoint` / `load_checkpoint` |
| `models/flashlips_unet.py` | `FlashLipsUNet`, the editor's U-Net, and `ResNet2DBlock` |
| `models/flashlips_encoder.py` | `FlashLipsEncoder`, the lips encoder; `mouth_crop_box` |
| `models/editor_mask.py` | `EditorMask`: the hole, landmark or fixed; `FIXED_REGIONS` |
| `models/audio_encoder.py`, `models/audio_predictor.py` | Stage 2: mel encoder, causal TCN, flow matching (`AudioPipeline`) |
| `models/provenance.py` | What each checkpoint records and which pairs of checkpoints may run together |
| `models/character_loader.py` | Loads a character's editor and encoder from a checkpoint directory |
| `models/config.py` | `VISUAL_EDITOR_CONFIG`, `FLASHLIPS_ENCODER_CONFIG`, `AUDIO_PREDICTOR_CONFIG`: sizes, loss weights, augmentation |
| `training/train_stage1.py`, `training/stage1_trainer.py` | Stage 1 entry point and `Stage1Trainer` (optimiser, AMP, EMA, DDP, validation, checkpoints) |
| `training/train_config.py`, `training/configs/*.yaml` | The Stage 1 configuration: `base.yaml`, then a GPU profile, then command-line overrides |
| `training/training_strategy.py` | How a batch becomes a loss: `self_recon`, `mixed`, `alternating` |
| `training/losses.py` | `VisualEditorLoss`, `VGGPerceptualLoss`, `VGGFaceIdentityLoss` |
| `training/mask_generator.py` | The landmark mouth and lips masks |
| `training/epoch_sampling.py` | Epochs of a fixed number of samples drawn from a large training split |
| `training/train_lipschange.py`, `training/lipschange_trainer.py` | Stage 1.5, LipsChange |
| `training/train_stage2.py` | Stage 2 training |
| `data/visual_editor_dataset.py`, `data/latent_cache.py`, `data/real_pairs.py`, `data/audio_predictor_dataset.py` | The datasets ([DATA.md](DATA.md)) |
| `inference/audio_to_video.py` | Audio to a video of edited crops |
| `evaluation/` | The evaluation harness, `python -m flash_lips.scripts.evaluation <command>` ([EX-01](../tickets/experiments/tickets/EX-01-an-evaluation-harness/README.md)) |

`models/small_unet.py` (`SmallUNet`) is built only when `USE_FLASHLIPS_UNET` in `config.py` is
false, and it is true. `models/reference_backbone.py` is exported and tested but the editor does
not use it.

## Stage 1: the editor

`VisualEditor` takes the frame with the hole zeroed, a reference frame of the same character
and a mouth code z_lips, and returns the frame with a mouth painted into the hole. At 256 px:

1. **VAE.** The frozen SDXL VAE (`stabilityai/sdxl-vae`) encodes an RGB crop in [0, 1] to a
   latent of 4 × S/8 × S/8 (4 × 32 × 32), scaled by the VAE's `scaling_factor`. Encode and decode
   always run in fp32, with autocast switched off around them: this VAE overflows in fp16. Its
   weights take no gradient, but gradients flow through the decoder to the U-Net.
2. **Masked frame:** `z_masked`, the latent of the frame with the hole zeroed (4 channels).
   Training reads it pre-computed or from the latent cache when it can ([DATA.md](DATA.md)).
3. **Reference:** the reference's latent goes through `ref_proj`, Conv3×3 4→16, GroupNorm, SiLU,
   Conv3×3 16→16, GroupNorm, SiLU (2,976 parameters): 16 channels. If a reference mouth mask is
   given, the reference is masked before encoding; otherwise it is encoded as is.
4. **Mouth code:** z_lips (32 numbers) is repeated over the 32 × 32 grid: 32 channels, no
   learned parameters.
5. **U-Net:** the three are concatenated, 4 + 16 + 32 = 52 channels, and `FlashLipsUNet`
   predicts a 4-channel correction Δz.
6. **Output:** `z_out = z_masked + Δz`, decoded by the VAE to the edited crop.

The editor checkpoint records its `EditorMask` and its input size, so a model always runs with
the hole and crop size it was trained on.

### FlashLipsUNet

| Part | Blocks | Channels | Resolution at 256 px |
|---|---|---|---|
| Input conv | | 52 → 384 | 32 × 32 |
| Down 1 | 4 + 1, then AvgPool | 384 | 32 → 16 |
| Down 2 | 4 + 1, then AvgPool | 512 | 16 → 8 |
| Down 3 | 4 | 640 | 8 |
| Middle | 2 | 640 | 8 |
| Up 1 | 5 + 1, then nearest Upsample and Conv | 640 (input 1280) | 8 → 16 |
| Up 2 | 5 + 1, then nearest Upsample and Conv | 512 (input 1152) | 16 → 32 |
| Up 3 | 5 | 384 (input 896) | 32 |
| Output | GroupNorm, SiLU, Conv | 384 → 4 | 32 |

A residual block (`ResNet2DBlock`) is GroupNorm(32), SiLU, Conv3×3, GroupNorm, SiLU, Conv3×3,
plus a skip (1×1 conv where the channel count changes). That is 33 residual blocks and about
182.6 M parameters. The output conv is initialised to zero, so an untrained editor returns
`z_masked` as it is. Gradient checkpointing is available (`performance.gradient_checkpointing`).
Some docstrings and tests say 31 blocks; that is wrong
([BUG-15](../tickets/bugs/tickets/BUG-15-stale-tests-and-inaccurate-docs/README.md)).

### The hole: `EditorMask`

Two kinds (`training.editor_mask`, recorded in the checkpoint):
- `landmarks`: each frame's own mouth mask from its landmarks. Its outline follows the frame's
  jaw and tells the editor how open the mouth was
  ([EX-22](../tickets/experiments/tickets/EX-22-the-mask-must-not-tell-the-mouth/README.md)).
- fixed: one region in crop coordinates for every frame, built from the union of the training
  frames' mouth masks and their mirror images. `FIXED_REGIONS` names the variants: `fixed`,
  `fixed_grown8`, `fixed_raised16`, `fixed_rectangle`, `fixed_rectangle_raised16`,
  `fixed_oval_outline10_raised16`, `fixed_lower_head10_raised16`,
  `fixed_lower_head10_raised16_nose`
  ([EX-25](../tickets/experiments/tickets/EX-25-a-larger-hole/README.md),
  [EX-29](../tickets/experiments/tickets/EX-29-a-crop-with-room-below-the-chin/README.md)).
  A fixed mask needs its masked latents (`preprocessing/precompute_latents --editor-mask <name>`)
  or `training.latent_cache=true`.

Whatever the hole, the lips encoder crops the mouth from the landmark mask, and the lips loss is
taken over the target frame's own lips mask.

## The lips encoder

`FlashLipsEncoder` reads z_lips off a real frame. It has two branches whose outputs are summed:

- **Blendshape branch:** the frame's 52 MediaPipe blendshapes (pre-extracted by
  `preprocessing/extract_blendshapes.py`, [DATA.md](DATA.md)) → Linear 52→128, LayerNorm, ReLU,
  Linear 128→32, LayerNorm (11,232 parameters).
- **Mouth-crop branch (`MouthCropCNN`):** the bounding box of the landmark mouth mask, widened by
  `MOUTH_CROP_MARGIN` (0.1 of its size on each side), resized to 64 × 64 → four Conv3×3 of
  stride 2 (3→32→64→128→128), each with BatchNorm and ReLU → adaptive average pooling →
  Linear 128→32 (245,664 parameters).
- **z_lips = z_main + z_add**, 32 numbers; the encoder has about 0.26 M parameters.

`mouth_features()` returns the mouth-crop branch alone, differentiably; the shape judge of the
cross samples uses it (below). In training, ColorJitter is applied to the encoder's input only
(probability 0.9; brightness 0.4, contrast 0.4, saturation 3.2, hue 0.4), so that z_lips cannot
carry the lips' colour or the light; the losses compare against the frame without jitter.

The module docstring of `flashlips_encoder.py` speaks of a distilled ResNet-34 head; none is
built ([EX-31](../tickets/experiments/tickets/EX-31-the-distilled-lips-encoder/README.md)).

## Stage 1 losses

`VisualEditorLoss` (`training/losses.py`) sums six weighted terms (`VISUAL_EDITOR_CONFIG`):

| Term | Weight | Over |
|---|---|---|
| `l1_latent` | 0.1 | the whole latent, mean L1 |
| `l1_latent_masked` | 0.1 | the latent inside the hole (the mask resized to 32 × 32, nearest) |
| `l1_pixel_masked` | 10 | the pixels inside the hole |
| `l1_pixel_lips` | 100 | the pixels inside the lips mask, per sample |
| `vgg` | 50 | the whole image: VGG-19 features at relu1_1 to relu5_1, L1, equal weights, ImageNet normalisation |
| `vggface` | 5 | the whole image: FaceNet `InceptionResnetV1` trained on VGGFace2 (facenet-pytorch), resized to 160 px and prewhitened, L1 of the features after `repeat_1`, `repeat_2`, `repeat_3`, equal weights; frozen |

A masked term is MAE_w: the sum of |pred − target| inside the mask divided by the number of
masked elements (positions × channels). The lips term (the paper's Eq. 6) counts only samples
whose lips mask covers at least τ_lips = `LIPS_MASK_THRESHOLD` = 200 pixels and averages over
those samples, in tensor operations. `MaskGenerator` scales its own cut-off for an empty lips
mask by the crop's `face_scale`²; the loss compares with 200 unscaled.

Cross samples use two other methods of the same class:
- `compute_cross_recon_losses` (`cross_targets=appearance`): the latent L1 outside the hole
  against the edited frame B; the hole's latent, pixel and lips L1 against frame A, whose z_lips
  was used; VGG and VGGFace on the whole image against B.
- `compute_cross_shape_losses` (`cross_targets=shape`, the recipe): the latent L1 outside the
  hole against B; VGG and VGGFace on the output with B's pixels pasted into the hole, against B;
  and `lips_shape` (weight `LOSS_WEIGHT_LIPS_SHAPE` = 25, not in the paper): the L1 between the
  shape judge's `mouth_features` of the output's hole and of A's, both cropped with A's mouth
  box. The judge is the EMA lips encoder, frozen and in eval mode, so this needs
  `performance.ema`.

Why VGG and VGGFace see the whole image is decision D3 in
[DECISIONS.md](../tickets/research/DECISIONS.md).

## Stage 1 training

**Strategies** (`training.strategy`, `training/training_strategy.py`):
- `self_recon`: z_lips from the frame itself, the frame itself the target. The reference's mouth
  is blurred with σ drawn from U(0, `ref_corrupt_sigma_max` = 15 px, scaled with the crop) in a
  fraction `ref_corrupt_probability` = 0.8 of batches.
- `mixed`: self-reconstruction batches with a share `cross_fraction` of cross batches, spread
  evenly over the epoch (batch k is cross when ⌊(k+1)p⌋ − ⌊kp⌋ = 1). A cross batch takes z_lips
  from frame A and edits frame B. `cross_reference` chooses the editor's reference in those
  batches: `visible` (B unmasked) or `blanked` (B with its hole zeroed, the editor's own input).
  `cross_targets` chooses the losses above: `appearance` or `shape`; `shape` needs `blanked`.
  Validation runs both kinds on every batch and reports their 1:1 mean, with the halves logged
  under `self_` and `cross_` prefixes.
- `alternating`: `mixed` at 0.5.

Validation uses no augmentation. The training split is augmented by a random reference from the
pool and a horizontal flip (p 0.5) that flips every spatial tensor, reads the stored latents of
the flipped images and swaps the blendshapes' left/right pairs.

**The recipe's settings** are not the defaults of `base.yaml`; they are given on the command
line. For Framing A, as of today:

```
python -m flash_lips.scripts.training.train_stage1 --config l40s run.character=<character> \
    training.editor_mask=fixed_lower_head10_raised16 training.strategy=mixed \
    training.cross_fraction=0.15 training.cross_reference=blanked training.cross_targets=shape \
    training.keep_ema_every_n_epochs=5
```

[RECIPE.md](../tickets/RECIPE.md) is the source for which settings are current; the ticket of
each run records its full command and commit.

**`Stage1Trainer`:** AdamW (learning rate 1e-4, weight decay 1e-4); linear warm-up over
`lr_schedule_pct` of the epochs (at least one), then cosine decay to `lr_min`; fp16 autocast with
a GradScaler (`performance.amp`; the VAE stays fp32); gradients clipped to norm 1.0
(`GRAD_CLIP_NORM`); an EMA of the editor and the lips encoder at decay 0.999 that also copies
BatchNorm statistics
([BUG-01](../tickets/bugs/tickets/BUG-01-the-ema-models-never-update-their-batchnorm-statistics/README.md));
several GPUs through `torchrun` and DistributedDataParallel, rank 0 alone validating, logging
and saving. The lips encoder and the editor train together, from scratch except for the frozen
VAE.

**Checkpoints** go to `<output_dir>/<character>/` in pairs, `visual_editor_<tag>.pt` beside
`lips_encoder_<tag>.pt`: `*_latest_epochNNN.pt` every `max(1, epochs // 10)` epochs, `*_best.pt`
and `*_ema_best.pt` (lowest validation loss), `*_best_sync.pt` and `*_ema_best_sync.pt` (best
Sync-C on `sync_val_clip`), `*_ema_epochNNN.pt` (every `keep_ema_every_n_epochs`, about 0.7 GB
per epoch kept) and `*_final.pt`. Checkpoints are picked afterwards with DA-03's rule
(`evaluation/pick.py`), not by these names. Resuming a run is not reliable today
([STATUS_AT_HALT.md](../STATUS_AT_HALT.md)).

**Provenance** (`models/provenance.py`): an editor runs only with the lips encoder of the same
tag; LipsChange and Stage 2 checkpoints record the lips encoder file and its SHA-256; every
checkpoint records the crop of the frames it was trained on, and a checkpoint that records none
is refused unless `--allow-unrecorded-crop` is given.

## Stage 1.5: LipsChange

`training/train_lipschange.py` copies a trained editor (R_φ) into L_θ and fine-tunes the copy to
edit the frame without zeroing a hole. R_φ and the lips encoder saved beside it stay frozen; the
reference is an unmasked pool frame. `--pairs synthetic` makes pseudo-pairs with R_φ (two thirds
real frame to synthetic, one third the other way, z_lips from another sample of the batch);
`--pairs real` pastes a donor frame of the same video into R_φ's hole region and targets the real
frame with its own z_lips (it needs a fixed mask). AdamW, cosine schedule; defaults 10 epochs,
batch 4, learning rate 5e-5. Which model runs, the base or its LipsChange, is decision D8
([DECISIONS.md](../tickets/research/DECISIONS.md),
[EX-33](../tickets/experiments/tickets/EX-33-lipschange-on-real-pairs/README.md)).

## Stage 2: audio to z_lips

`AudioPipeline` (`models/audio_predictor.py`) = `AudioEncoder` + `AudioToLipsPredictor`.

- **Audio encoder** (`models/audio_encoder.py`): 16 kHz audio → log-mel spectrogram (80 bands,
  FFT 1024, hop 160, so 100 frames/s; dB in [−80, 0] mapped to about [−1, 1]) → four Conv1d
  (80→128 kernel 3; 128→128 kernel 4 stride 2; 128→256 kernel 3; 256→256 kernel 4 stride 2),
  each with a per-time-step LayerNorm → 256 features at 25 frames/s.
- **Predictor:** the features (Linear to 256), plus an embedding of the flow time t, plus the
  noisy z_t zero-padded from 32 to 256 → a causal TCN of 6 blocks, 256 channels, kernel 3,
  dilations 1 to 32, dropout 0.1, left padding only → Linear to a 32-D velocity.
- **Flow matching:** in training z_t = (1 − t)·noise + t·z_lips with t ~ U(0, 1), and the loss is
  the MSE between the predicted velocity and z_lips − noise. At inference, 10 Euler steps
  (`N_INFERENCE_STEPS`) from noise, each frame integrated in a window of the training chunk
  length (50 frames) that ends `LOOKAHEAD_FRAMES` = 3 frames after it.
- **Targets:** the frozen lips encoder of the editor the model will drive labels every training
  frame, so a Stage 2 model belongs to one Stage 1 model.
- **Training** (`training/train_stage2.py`): AdamW at 1e-4, weight decay 1e-4, gradient norm
  clipped to 1.0, `ReduceLROnPlateau` (factor 0.5, patience 5); defaults 50 epochs, batch 16.
  Checkpoints `audio_pipeline_latest_epochNNN.pt`, `_best.pt`, `_final.pt`.

```
python -m flash_lips.scripts.training.train_stage2 --character <character> \
    --lips-encoder <stage 1 run>/lips_encoder_ema_epoch039.pt --output-dir <new directory>
```

## Inference

`python -m flash_lips.scripts.inference.audio_to_video --checkpoint-dir <dir> --character
<prepared clip> --audio <file> --output <out.mp4|.mkv>`, with `--visual-editor` and
`--audio-pipeline` to name the checkpoints. The steps are in [PIPELINE.md](../PIPELINE.md), 1.5.
No lips encoder runs at inference.

## Testing the models

Run the suite from the repository root, without `2>&1` on PowerShell (AGENTS.md):

```powershell
.venv\Scripts\python.exe -m pytest scripts/tests/ -q --tb=short
```

- `--slow` adds the slow tests (forward passes of the full editor, speed checks). Some of them
  are stale and fail
  ([BUG-15](../tickets/bugs/tickets/BUG-15-stale-tests-and-inaccurate-docs/README.md)).
- Tests marked `downloads` fetch pretrained weights on first use (the SDXL VAE is about 335 MB);
  the marker is a label, nothing skips them.
- Tests that build full models count as a heavy job on the development machine: one at a time
  (AGENTS.md).

The tests by part:

| Part | Tests |
|---|---|
| Editor, U-Net, reference projection | `test_visual_editor.py`, `test_flashlips_unet.py`, `test_flashlips_architecture.py`, `test_paper_alignment_track_a.py`, `test_paper_alignment_track_b.py` |
| Lips encoder | `test_lips_encoder.py` (tests `FlashLipsEncoder`) |
| Hole and crop | `test_editor_mask.py`, `test_crop.py` |
| Strategies and losses | `test_training_strategy.py`, `test_mixed_strategy.py`, `test_strategy_equivalence.py` |
| Trainer | `test_stage1_trainer.py` (logging, EMA; the DDP tests use gloo and skip on Windows), `test_epoch_sampling.py`, `test_latent_cache.py`, `test_precompute_latents.py` |
| LipsChange | `test_lipschange.py`, `test_real_pairs.py` |
| Stage 2 and inference | `test_audio_predictor.py` (causality), `test_train_stage2.py`, `test_audio_to_video.py` |

`scripts/tests/README.md` lists every test file.

**By eye:** `python -m flash_lips.scripts.tests.manual_test_runner_stage1 --name <prepared clip>
--references <trained character> --checkpoint <checkpoint dir>` (or `--editor <file> --encoder
<file>`) shows self-reconstructions and mouth transfers; `--no-visual` prints the numbers only.

**By the numbers:** `python -m flash_lips.scripts.evaluation stage1 --clip <prepared clip>
--checkpoint-dir <dir> --references <trained character>` scores the editor driven by a held-out
clip's own frames (self-driven) and by another stretch of it (cross-driven), with the harness's
metrics ([EX-01](../tickets/experiments/tickets/EX-01-an-evaluation-harness/README.md)), and
times it ([PERFORMANCE.md](PERFORMANCE.md)). Checkpoints are picked on the selection clip and reported on
the test clip (AGENTS.md, "Experiments").

## Earlier design records

The design records of before the restart in December 2026 (ADR-001 to ADR-005) were removed;
tickets still cite them. Read them with
`git show 29519cd:docs/old-stale-docs/design_decisions/<file>`. What still holds of them is on
this page: one model per character, and ColorJitter on the lips encoder's input (also in
DECISIONS.md, D1, and RECIPE.md). Cross-reconstruction as the default strategy, the strategy
classes they describe and the maskless distillation plan do not hold; the strategies are those
above, and LipsChange is the mask-free model.
