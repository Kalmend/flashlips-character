# Models Module - Developer Guide

> **Module:** `flash_lips.scripts.models`
> **Tickets:** C1-2, C1-3, C1-4
> **Status:** ✅ Stage 2 Complete (Audio-to-Lips Predictor)

## Overview

The models module contains neural network architectures for the character-specific lip-sync system.

**Implemented:**
- **LipsEncoder** — Extracts z_lips representation from face crops (C1-2)
- **VisualEditor** — Stage 1 reconstruction model (C1-3)
- **AudioEncoder** — Mel extraction + CNN encoding (C1-4)
- **AudioToLipsPredictor** — Stage 2 audio-to-lips with flow matching (C1-4)
- **AudioPipeline** — Complete audio → z_lips pipeline (C1-4)

**Future additions (planned):**
- **IntegratedPipeline** — End-to-end audio → video (C1-5)

Stage 1 architecture details:
- [[Blendshape lipsync/models/stage1_visual_editor_architecture|Stage 1 Visual Editor Architecture]]

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         LIPS ENCODER                                         │
│                                                                              │
│  Input: Face Crop (B, 3, 256, 256)                                          │
│           │                                                                  │
│           ▼                                                                  │
│  ┌─────────────────────┐                                                    │
│  │  ResNet-18 Backbone │  (pretrained ImageNet, optionally frozen)          │
│  │  conv1 → bn1 → relu │                                                    │
│  │  → maxpool → layer1 │                                                    │
│  │  → layer2 → layer3  │                                                    │
│  │  → layer4 → avgpool │                                                    │
│  └─────────────────────┘                                                    │
│           │                                                                  │
│           ▼  (B, 512)                                                       │
│  ┌─────────────────────┐                                                    │
│  │   MLP Head          │  Linear(512→256) → LayerNorm → ReLU                │
│  │                     │  → Linear(256→64) → LayerNorm                      │
│  └─────────────────────┘                                                    │
│           │                                                                  │
│           ▼                                                                  │
│       z_lips (B, 64)    ← Compact lip pose representation                   │
│                                                                              │
│  Training: Self-supervised via Stage 1 reconstruction loss                  │
│  Inference: NOT USED (audio predictor outputs z_lips directly)              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Module Structure

```
flash_lips/scripts/models/
├── __init__.py              # Public exports
├── config.py                # Centralized configuration (all 3 stages)
├── lips_encoder.py          # Stage 2: LipsEncoder + utilities
├── reference_backbone.py    # Stage 1: Reference feature extraction
├── small_unet.py            # Stage 1: U-Net decoder
├── visual_editor.py         # Stage 1: Complete reconstruction model
├── audio_encoder.py         # Stage 2: Mel extraction + CNN
└── audio_predictor.py       # Stage 2: TCN + flow matching
```

## Configuration (`config.py`)

All hyperparameters are centralized in frozen dataclasses:

```python
from flash_lips.scripts.models.config import (
    LIPS_ENCODER_CONFIG,
    VISUAL_EDITOR_CONFIG,
    AUDIO_PREDICTOR_CONFIG
)

# Lips Encoder (Stage 2 latent space)
LIPS_ENCODER_CONFIG.Z_LIPS_DIM           # 64
LIPS_ENCODER_CONFIG.BACKBONE_OUTPUT_DIM  # 512
LIPS_ENCODER_CONFIG.HIDDEN_DIM           # 256

# Visual Editor (Stage 1 reconstruction)
VISUAL_EDITOR_CONFIG.Z_LIPS_DIM          # 64 (must match)
VISUAL_EDITOR_CONFIG.REF_FEATURE_DIM     # 512
VISUAL_EDITOR_CONFIG.UNET_BASE_CHANNELS  # 64

# Audio Predictor (Stage 2 audio → z_lips)
AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE       # 16000
AUDIO_PREDICTOR_CONFIG.N_MELS            # 80
AUDIO_PREDICTOR_CONFIG.HIDDEN_DIM        # 256
AUDIO_PREDICTOR_CONFIG.N_LAYERS          # 6 (TCN depth)
```

**See also:**
- Stage 1 architecture: [`stage1_visual_editor_architecture.md`](./stage1_visual_editor_architecture.md)
- Stage 2 testing: [`stage2_testing.md`](./stage2_testing.md)

## Core Components

### LipsEncoder

Encodes 256×256 face crops into 64-dimensional z_lips representation.

```python
from flash_lips.scripts.models import LipsEncoder

# Create model
encoder = LipsEncoder(
    z_dim=64,                    # Output dimension
    pretrained=True,             # Load ImageNet weights
    freeze_backbone_layers=0,    # 0=train all, 1-4=freeze early layers
)

# Forward pass
face_crops = torch.randn(8, 3, 256, 256)  # (B, C, H, W)
z_lips = encoder(face_crops)               # (B, 64)

# Parameter counts
print(encoder.get_param_summary())
# {'trainable': 11,240,000, 'frozen': 0, 'total': 11,240,000}
```

**Key features:**
- ResNet-18 backbone with ImageNet pretraining
- Optional layer freezing for transfer learning
- LayerNorm on output for training stability
- ~11M parameters total

### Layer Freezing

Control which backbone layers are trainable:

| `freeze_backbone_layers` | Frozen Components | Trainable |
|--------------------------|-------------------|-----------|
| 0 | None | All (~11M) |
| 1 | conv1, bn1 | ~11M |
| 2 | + layer1 | ~10.5M |
| 3 | + layer2 | ~9M |
| 4 | + layer3 | ~6M |

```python
# Freeze early layers (common for fine-tuning)
encoder = LipsEncoder(freeze_backbone_layers=2)

# Check trainable params
print(f"Trainable: {encoder.get_trainable_params():,}")
```

### Factory Function

Convenience function to create and place model on device:

```python
from flash_lips.scripts.models import create_model

model = create_model(
    z_dim=64,
    pretrained=True,
    freeze_backbone_layers=0,
    device=torch.device("cuda"),  # Auto-detects if None
)
```

## Checkpoint Management

### Saving Checkpoints

```python
from flash_lips.scripts.models import save_checkpoint

checkpoint_path = save_checkpoint(
    model=encoder,
    optimizer=optimizer,           # Optional
    epoch=10,
    checkpoint_dir=Path("checkpoints/my_char/"),
    filename="epoch_10.pt",        # Optional, default: lips_encoder_checkpoint.pt
    extra_state={                  # Optional metadata
        "train_loss": 0.5,
        "val_loss": 0.4,
        "best_epoch": 8,
    },
)
```

**Checkpoint contents:**
```python
{
    "checkpoint_version": 1,
    "epoch": 10,
    "model_state_dict": {...},
    "model_config": {
        "z_dim": 64,
        "pretrained": True,
        "freeze_backbone_layers": 0,
    },
    "optimizer_state_dict": {...},  # If optimizer provided
    "extra_state": {...},           # If extra_state provided
}
```

### Loading Checkpoints

```python
from flash_lips.scripts.models import load_checkpoint

model, optimizer_state, checkpoint = load_checkpoint(
    checkpoint_path="checkpoints/my_char/epoch_10.pt",
    device=torch.device("cuda"),  # Auto-detects if None
    load_optimizer=True,
)

# Resume optimizer state
if optimizer_state:
    optimizer.load_state_dict(optimizer_state)

# Access extra state
if "extra_state" in checkpoint:
    best_epoch = checkpoint["extra_state"]["best_epoch"]
```

> ⚠️ **Security Note:** `load_checkpoint` uses `torch.load` with `weights_only=False` to support optimizer state. Only load checkpoints from trusted sources.

## Training Integration

The LipsEncoder is trained **jointly with Stage 1** (Visual Editor), not separately:

```python
# Simplified training loop (actual implementation in C1-3)
for batch in dataloader:
    reference_frame, target_frame, target_masked = batch
    
    # Encode lip pose from target
    z_lips_gt = lips_encoder(target_frame)  # Ground truth
    
    # Visual editor reconstructs target using z_lips_gt
    reconstructed = visual_editor(target_masked, reference_frame, z_lips_gt)
    
    # Reconstruction loss trains BOTH lips_encoder and visual_editor
    loss = reconstruction_loss(reconstructed, target_frame)
    
    loss.backward()
    optimizer.step()  # Updates both models
```

**Key insight:** The reconstruction loss implicitly trains the lips encoder to produce useful z_lips representations. No separate training phase needed.

## Expected Performance

| Metric | Value |
|--------|-------|
| Parameters | ~11M |
| VRAM (inference, batch=8) | <500MB |
| Inference speed (GPU) | >100 FPS |
| Inference speed (CPU) | >10 FPS |

## File Locations

```
flash_lips/
├── scripts/
│   └── models/
│       ├── __init__.py
│       ├── config.py
│       └── lips_encoder.py
└── checkpoints/
    └── {character_name}/
        └── lips_encoder_checkpoint.pt
```

## Related Documentation

### Testing Guides
- [`stage1_testing.md`](./stage1_testing.md) — Stage 1 Visual Editor testing
- [`stage2_testing.md`](./stage2_testing.md) — Stage 2 Audio Predictor testing

### Architecture Details
- [`stage1_visual_editor_architecture.md`](./stage1_visual_editor_architecture.md) — Stage 1 design rationale

### Other Modules
- [Data Pipeline Dev Guide](../data%20pipeline/dev%20guide.md) — Preparing training data
- [Data Pipeline Testing](../data%20pipeline/testing.md) — Data validation

### Tickets
- [Ticket C1-2](../../Tickets/done/ticket_charspec_002_lips_encoder.md) — Lips Encoder
- [Ticket C1-3](../../Tickets/done/ticket_charspec_003_visual_editor.md) — Visual Editor
- [Ticket C1-4](../../Tickets/ticket_charspec_004_audio_predictor.md) — Audio Predictor
- [Epic](../../Tickets/epic_flash_lips.md) — Project overview

### Research
- [Character-Specific Analysis](../research/character_specific_analysis.md) — Architecture rationale
- [FlashLips Analysis](../research/flashlips_analysis.md) — Prior art review
