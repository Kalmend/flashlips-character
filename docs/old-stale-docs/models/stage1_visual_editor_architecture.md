## Stage 1 Visual Editor Architecture

This document describes the Stage 1 Visual Editor used in the character-specific lip-sync system and the reasoning behind key design choices. It is written for developers who need to understand, extend, or troubleshoot Stage 1.

### Context

Stage 1 is the reconstruction component in a two-stage pipeline inspired by FlashLips. It fills in the masked mouth region of a target frame using:

- The masked target frame (structure and lighting).
- A reference frame of the same identity (identity preservation).
- A compact lip pose vector (`z_lips`) produced by the lips encoder (training) or audio predictor (inference).

This stage is trained with reconstruction losses only (no GANs or diffusion) to achieve real-time inference and stable training.

### High-Level Data Flow

```
target_masked (B,3,256,256)
  │
  ├─> SDXL VAE Encoder (frozen) ──> z_masked (B,4,32,32)
  │
reference (B,3,256,256)
  ├─> Reference Backbone (trainable) ──> z_ref (B,256,32,32)
  │
z_lips (B,64)
  ├─> Linear + Unflatten ──> z_lips_spatial (B,64,32,32)
  │
[z_masked, z_ref, z_lips_spatial] concat ──> Small UNet ──> delta_z (B,4,32,32)
  │
z_out = z_masked + delta_z
  │
SDXL VAE Decoder (frozen) ──> reconstructed (B,3,256,256)
```

### Architecture Components

#### SDXL VAE (Frozen)

- **Role:** Provides a strong latent space prior and a compact 32x32 latent representation.
- **Why SDXL VAE:** High-quality reconstructions; well-understood latent scaling; stable in inference and training.
- **Frozen:** Keeps training focused on the editor (UNet) and prevents large memory/compute overheads.
- **Latent size:** `(4, 32, 32)` per frame.

#### Reference Backbone (Trainable)

- **Role:** Extracts identity features from the reference frame in a spatial form.
- **Why a small CNN:** Identity signals are local and spatial; a lightweight CNN keeps inference fast.
- **Output:** `(B, 256, 32, 32)` so identity conditioning matches latent resolution.

#### z_lips Spatial Projection (Trainable)

- **Role:** Converts the lip pose vector to a spatial map so it can condition the UNet.
- **Why spatial:** UNet expects spatial conditioning; tiling `z_lips` preserves global lip pose intent while allowing localized edits.
- **Output:** `(B, 64, 32, 32)`.

#### Small UNet (Trainable)

- **Role:** Predicts residual corrections in latent space.
- **Why residual prediction:** Stabilizes training; edits are targeted to mouth region, while the base latent preserves global structure.
- **Parameter budget:** ~15–30M (target range for real-time inference).
- **Input channels:** `4 (z_masked) + 256 (z_ref) + 64 (z_lips_spatial) = 324`.

### Loss Design (Reconstruction-Only)

Losses are derived from FlashLips and optimized for reconstruction quality without adversarial components:

- Latent L1 loss on full latent (`0.1`).
- Latent L1 loss on masked region (`0.1`).
- Pixel L1 loss on masked region (`10`).
- Pixel L1 loss on lips region (`100`).
- VGG perceptual loss (`50`).
- VGGFace identity loss (`5`).

**Justification:** These losses align edits to mouth region while maintaining overall identity and perceptual quality. The absence of GAN/diffusion avoids instability and expensive inference.

### Joint Training With Lips Encoder

During Stage 1 training, the lips encoder is trained jointly:

- `z_lips` is computed from the target frame (self-supervised).
- The reconstruction loss trains both the UNet and the lips encoder.
- This ensures `z_lips` captures mouth pose without needing explicit labels.

### Performance and Resource Targets

- **Inference:** 60+ FPS on modern GPUs (single face).
- **VRAM (inference):** < 1 GB.
- **VRAM (training):** < 12 GB at batch size 8.

These targets drive the choice of small UNet, frozen VAE, and compact `z_lips` dimension.

### Key Implementation Files

- `flash_lips/scripts/models/visual_editor.py`
- `flash_lips/scripts/models/reference_backbone.py`
- `flash_lips/scripts/models/small_unet.py`
- `flash_lips/scripts/training/losses.py`
- `flash_lips/scripts/training/trainer.py`

### Extension Points

Common extension points for experimentation:

- **`z_lips` dimension:** Increase to 96/128 if lip fidelity is insufficient.
- **Reference backbone:** Swap with a small ResNet if identity leakage occurs.
- **UNet depth:** Add one extra down/up block if mouth detail is weak.
- **Loss weighting:** Adjust `L1_pixel_lips` weight for sharper lip contours.
- **Optional lips mask:** Provide a tighter lips mask (landmark-based) for more focused training.

### Rationale Summary

This architecture prioritizes:

- **Speed:** Real-time inference using a compact UNet and frozen VAE.
- **Stability:** Reconstruction-only losses and residual prediction.
- **Identity preservation:** Explicit reference conditioning plus VGGFace loss.
- **Simplicity:** Clear responsibility boundaries and minimal moving parts.

It matches FlashLips principles while being optimized for single-character training and deployment.
