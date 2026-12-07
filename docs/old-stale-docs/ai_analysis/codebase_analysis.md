# AI Streamer Codebase Analysis

**Date:** 2026-02-04  
**Analyst:** Roo (AI Assistant)  
**Focus:** [`flash_lips`](../flash_lips) module (current development target)

---

## Executive Summary

The **AI Streamer** project is a collection of AI-powered audio/video streaming tools with a current focus on the [`flash_lips`](../flash_lips) module—a character-specific lip-synchronization system designed for real-time performance. The architecture uses a two-stage training approach inspired by FlashLips, achieving 60-100+ FPS inference with <2GB VRAM.

### Key Characteristics

| Aspect | Details |
|--------|---------|
| **Architecture** | Two-stage: Visual Editor (image reconstruction) + Audio Predictor (audio→lip pose) |
| **Target Performance** | ≥60 FPS inference, <2GB VRAM |
| **Training Paradigm** | Character-specific (train once per character, works on any video) |
| **Core Innovation** | Cross-reconstruction training to enforce z_lips disentanglement |
| **Status** | Active development, Stage 1 implementation complete |

---

## Project Structure Overview

```
ai-streamer/
├── flash_lips/          ⭐ PRIMARY FOCUS (character-specific lip-sync)
│   ├── scripts/
│   │   ├── data/                # Data preprocessing pipeline
│   │   ├── models/              # Neural network architectures
│   │   ├── training/            # Training logic and strategies
│   │   ├── tests/               # Comprehensive test suite
│   │   └── utils/               # Utility functions
│   ├── requirements.txt
│   └── requirements.cuda.txt
├── lip_sync/                    # Real-time LatentSync streaming (separate project)
├── latent_sync_condense/        # LatentSync model condensation experiments
├── head_detection/              # Face detection & tracking (YOLOv9c)
├── youtube_downloader/          # Utility for dataset collection
└── dev_doc/                     # Design decisions, research, tickets
    ├── Design decisions/        # ADRs (Architecture Decision Records)
    └── research/                # Literature analysis
```

---

## Module Deep Dive: [`flash_lips`](../flash_lips)

### Architecture Overview

The system uses a **two-stage architecture** for character-specific lip synchronization:

#### Stage 1: Visual Editor + Lips Encoder

**Purpose:** Learn to reconstruct faces with controllable mouth shapes using a compact lip pose vector (`z_lips`).

```
┌─────────────────────────────────────────────────────────────────────┐
│                          STAGE 1 TRAINING                            │
│                                                                      │
│  Input Frame A (target)     Input Frame B (reference)               │
│         │                            │                               │
│         ├─────────┬─────────────────┤                               │
│         │         │                  │                               │
│    ┌────▼───┐  ┌─▼─────────┐  ┌────▼──────────┐                    │
│    │ Lips   │  │ Mask       │  │ Ref Backbone  │                    │
│    │Encoder │  │ Mouth      │  │ (trainable)   │                    │
│    └────┬───┘  │ Region     │  └────┬──────────┘                    │
│         │      └─┬──────────┘       │                               │
│         │        │                  │                               │
│    z_lips (64)   │              z_ref (identity)                    │
│         │        │                  │                               │
│         │    ┌───▼──────────────────▼───┐                           │
│         └───▶│   SDXL VAE (frozen)      │                           │
│              │   + SmallUNet (trainable)│                           │
│              └──────────┬───────────────┘                           │
│                         │                                           │
│                  Reconstructed Face                                 │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

**Components:**

1. **[`LipsEncoder`](../flash_lips/scripts/models/lips_encoder.py)**: ResNet-18 backbone → 64-dim `z_lips` vector
   - Input: 256×256 RGB face crop
   - Output: 64-dimensional lip pose representation
   - Trained jointly with Visual Editor

2. **[`VisualEditor`](../flash_lips/scripts/models/visual_editor.py)**: Image reconstruction with controllable mouth
   - **Frozen SDXL VAE**: Image ↔ latent space conversion
   - **[`ReferenceBackbone`](../flash_lips/scripts/models/reference_backbone.py)**: Extract identity features from reference
   - **z_lips Projection**: Expand 64-dim vector → spatial features
   - **[`SmallUNet`](../flash_lips/scripts/models/small_unet.py)**: Predict latent residuals (3 resolution levels)

#### Stage 2: Audio-to-Lips Predictor

**Purpose:** Predict `z_lips` directly from audio features (mel spectrograms).

**Status:** Not yet implemented (Stage 1 foundation complete)

---

### Critical Design Decision: Cross-Reconstruction Training

**Problem:** During initial implementation, the Visual Editor ignored the `z_lips` input entirely. It could inpaint mouths from context without using the lip pose vector.

**Solution:** **Cross-reconstruction training** ([ADR-002](../dev_doc/Design%20decisions/ADR-002_cross_reconstruction_training.md))

```python
# Self-reconstruction (BROKEN - model ignores z_lips):
z_lips = encoder(Frame A)
output = visual_editor(masked(Frame A), reference_A, z_lips)
loss = compare(output, Frame A)  # Model can succeed without using z_lips!

# Cross-reconstruction (FORCES z_lips usage):
z_lips = encoder(Frame A)  # Mouth from A
output = visual_editor(masked(Frame B), reference_B, z_lips)  # Apply to B!

# Composite supervision (no single ground truth):
loss_mouth = L1(output * mouth_mask, Frame_A * mouth_mask)      # Mouth from A
loss_identity = VGGFace(output * ~mouth_mask, Frame_B * ~mouth_mask)  # Identity from B
```

**Key Insight:** By forcing the model to transfer a mouth from one frame to another, it MUST use `z_lips` as the only source of mouth information.

**Implementation:** [`training_strategy.py`](../flash_lips/scripts/training/training_strategy.py) with configurable strategies:
- **`"alternate"`** (default): Alternates self/cross per batch (~1× speed, good quality)
- **`"both"`**: Both per batch (~2× slower, best quality)
- **`"ratio"`**: Custom ratio (e.g., 3 self : 1 cross)
- **`"self_only"`**: No cross-recon (fastest, may ignore z_lips ⚠️)

---

### Data Pipeline

The [`CharacterDataPipeline`](../flash_lips/scripts/data/character_data_pipeline.py) processes raw video into training-ready format:

**Input:** Character video files (MP4, AVI, etc.)

**Output Structure:**
```
data/characters/{character_name}/
├── metadata.json              # Processing stats, video sources
├── frames/                    # Face crops (256×256 PNG)
│   ├── 000000.png
│   └── ...
├── audio/
│   └── mel_spectrograms.npy   # (N, 80) mel features @ 16kHz
├── landmarks/
│   ├── landmarks.npy          # (N, 106, 2) InsightFace landmarks
│   ├── confidences.npy        # (N,) detection confidence scores
│   └── source_indices.npy     # Frame index mapping
├── reference_pool/            # Diverse reference frames (K-means selection)
│   ├── ref_000.png
│   └── ...
└── splits/
    ├── train.txt              # 85% of frames
    ├── val.txt                # 10% of frames
    └── test.txt               # 5% of frames
```

**Processing Steps:**

1. **[`FaceExtractor`](../flash_lips/scripts/data/face_extraction.py)**: Detect faces with InsightFace (buffalo_l model)
   - Aligns faces to canonical 256×256 resolution
   - Extracts 106-point landmarks
   - Filters low-confidence detections (>0.8 confidence)

2. **[`MelExtractor`](../flash_lips/scripts/data/audio_features.py)**: Extract audio features
   - 80-mel spectrograms @ 16kHz
   - 10ms hop length (synchronized with 25 FPS video)

3. **[`select_diverse_references`](../flash_lips/scripts/data/reference_selection.py)**: K-means clustering
   - Selects ~200 diverse frames as reference pool
   - Used for training Visual Editor with varied identities/poses

---

### Training System

The [`Stage1Trainer`](../flash_lips/scripts/training/trainer.py) orchestrates joint training with advanced features:

**Features:**
- ✅ Gradient accumulation (effective batch size scaling)
- ✅ Automatic Mixed Precision (AMP) for 2× speedup
- ✅ Exponential Moving Average (EMA) for stable models
- ✅ Learning rate warmup (5 epochs default)
- ✅ Configurable training strategies (cross-reconstruction)
- ✅ TensorBoard logging
- ✅ Checkpoint management

**Loss Functions** ([`losses.py`](../flash_lips/scripts/training/losses.py)):

1. **`VGGPerceptualLoss`**: High-level structural similarity
2. **`VGGFaceIdentityLoss`**: Identity preservation (face recognition features)
3. **`VisualEditorLoss`**: Composite loss with configurable weights
   - L1 pixel loss (masked and full image)
   - L1 latent loss (SDXL VAE latent space)
   - VGG perceptual loss
   - VGGFace identity loss

---

### Key Configuration Files

#### [`flash_lips/scripts/models/config.py`](../flash_lips/scripts/models/config.py)

Centralizes model hyperparameters:

```python
@dataclass(frozen=True)
class LipsEncoderConfig:
    INPUT_SIZE: Tuple[int, int] = (256, 256)
    Z_LIPS_DIM: int = 64
    BACKBONE_OUTPUT_DIM: int = 512  # ResNet-18
    HIDDEN_DIM: int = 256
    DEFAULT_LEARNING_RATE: float = 1e-4

@dataclass(frozen=True)
class VisualEditorConfig:
    VAE_MODEL_ID: str = "stabilityai/sdxl-vae"
    REF_BACKBONE_CHANNELS: int = 256
    UNET_BASE_CHANNELS: int = 128
    UNET_CHANNEL_MULTS: Tuple[int, ...] = (1, 2, 4)
    TRAINING_STRATEGY: str = "alternate"  # Cross-recon strategy
    CROSS_RECON_WEIGHT: float = 0.5      # Loss mixing ratio
```

#### [`flash_lips/scripts/data/config.py`](../flash_lips/scripts/data/config.py)

Data pipeline configuration:

```python
@dataclass(frozen=True)
class PipelineConfig:
    # Face extraction
    DEFAULT_FACE_SIZE: int = 256
    DEFAULT_FACE_MODEL: str = "buffalo_l"  # InsightFace
    MIN_FACE_CONFIDENCE: float = 0.8
    N_LANDMARKS: int = 106  # InsightFace 106-point format
    
    # Audio
    DEFAULT_N_MELS: int = 80
    DEFAULT_SAMPLE_RATE: int = 16000
    DEFAULT_HOP_LENGTH: int = 160  # 10ms @ 16kHz
    
    # Video
    DEFAULT_TARGET_FPS: float = 25.0
    
    # Mouth mask generation
    MASK_DILATION_KERNEL_SIZE: int = 6
    MASK_DILATION_ITERATIONS: int = 3
```

---

## Design Decisions & Architecture Decision Records (ADRs)

### [ADR-001: Character-Specific vs Fixed-Video PCA](../dev_doc/Design%20decisions/ADR-001_character_specific_vs_fixed_video_pca.md)

**Decision:** Use character-specific approach (train once per character) instead of per-video PCA preprocessing.

**Rationale:**
- Eliminates 5-10 min preprocessing per video
- Works on ANY new video of character immediately
- Still achieves 60-100+ FPS with <2GB VRAM
- Requires one-time 2-8 hour training investment

**Status:** ✅ Accepted

---

### [ADR-002: Cross-Reconstruction Training](../dev_doc/Design%20decisions/ADR-002_cross_reconstruction_training.md)

**Decision:** Implement cross-reconstruction training to force `z_lips` usage.

**Problem:** Self-reconstruction alone allows model to ignore `z_lips` and inpaint mouths from context.

**Solution:** Train with mixture of:
- Self-reconstruction: `encoder(A) → editor(masked_A, ref_A) → A`
- Cross-reconstruction: `encoder(A) → editor(masked_B, ref_B) → blend(mouth_A, identity_B)`

**Critical Bug Fixes:**
1. Region-specific losses (mouth vs identity)
2. Correct reference frame input to backbone

**Status:** ✅ Implemented with diagnostic tools

---

### [ADR-003: Training Strategy Refactoring](../dev_doc/Design%20decisions/ADR-003_training_strategy_refactor.md)

**Decision:** Use Strategy Pattern for flexible cross-reconstruction training.

**Strategies:**
- **`RatioStrategy`**: Configurable self/cross ratio
  - `ratio=∞`: Self-only (fastest, may fail)
  - `ratio=1`: Alternating (default, balanced)
  - `ratio=N`: Custom ratio
- **`BothPerBatchStrategy`**: Both per batch (slowest, best quality)

**Benefits:**
- ~2× speedup with "alternate" vs "both"
- Hardware-appropriate quality/speed trade-off
- Preserved research artifacts

**Status:** ✅ Implemented

---

## Technology Stack

### Core Dependencies

| Category | Technology | Purpose |
|----------|-----------|---------|
| **Deep Learning** | PyTorch 2.5+ | Neural network framework |
| | diffusers | SDXL VAE (pre-trained) |
| | torchvision | ResNet-18 backbone |
| **Face Processing** | InsightFace | Face detection & landmarks (106-point) |
| | opencv-python | Image processing |
| **Audio** | librosa | Mel spectrogram extraction |
| | soundfile | Audio I/O |
| **Optimization** | torch.cuda.amp | Mixed precision training |
| | tensorboard | Training visualization |
| **Testing** | pytest | Unit & integration tests |
| | pytest-cov | Code coverage |

### Hardware Requirements

**Training:**
- GPU: NVIDIA with 8GB+ VRAM (RTX 3070/4070+)
- CUDA 11.8+
- 16GB+ system RAM

**Inference (Target):**
- GPU: 1-2GB VRAM
- 60-100+ FPS performance goal

---

## Testing Strategy

### Test Coverage

The [`flash_lips/scripts/tests/`](../flash_lips/scripts/tests/) directory contains comprehensive tests:

#### Unit Tests

- **[`test_lips_encoder.py`](../flash_lips/scripts/tests/test_lips_encoder.py)**: LipsEncoder architecture, forward pass, checkpointing
- **[`test_visual_editor.py`](../flash_lips/scripts/tests/test_visual_editor.py)**: VisualEditor components, integration
- **[`test_data_pipeline.py`](../flash_lips/scripts/tests/test_data_pipeline.py)**: Data preprocessing correctness

#### Integration Tests

- **[`test_real_data.py`](../flash_lips/scripts/tests/test_real_data.py)**: End-to-end pipeline on real videos

#### Diagnostic Tools

- **[`debug_zlips_usage.py`](../flash_lips/scripts/tests/debug_zlips_usage.py)**: Verifies `z_lips` is actually controlling mouth shape
  - Gradient flow analysis
  - Sensitivity tests (different z_lips → different outputs?)
  - Visual comparison of cross-reconstruction

#### Manual Test Runners

- **[`manual_test_runner_stage1.py`](../flash_lips/scripts/tests/manual_test_runner_stage1.py)**: Interactive training testing
- **[`manual_test_runner_data_pipeline.py`](../flash_lips/scripts/tests/manual_test_runner_data_pipeline.py)**: Data pipeline validation

---

## Code Organization Patterns

### 1. Configuration as Code
All magic numbers are centralized in config files:
- [`flash_lips/scripts/models/config.py`](../flash_lips/scripts/models/config.py)
- [`flash_lips/scripts/data/config.py`](../flash_lips/scripts/data/config.py)

### 2. Checkpoint Management
Typed checkpoints with metadata:
- [`checkpoint_types.py`](../flash_lips/scripts/models/checkpoint_types.py) defines `LipsEncoderCheckpoint`, `VisualEditorCheckpoint`
- Includes model state, optimizer state, training metadata

### 3. Strategy Pattern
Training strategies are pluggable ([`training_strategy.py`](../flash_lips/scripts/training/training_strategy.py)):
```python
strategy = create_strategy("alternate")  # or "both", "ratio", etc.
losses = strategy.compute_losses(batch, epoch, ...)
```

### 4. Comprehensive Logging
- Python `logging` module throughout
- TensorBoard for training metrics
- Rich diagnostic output in test scripts

### 5. Modular Architecture
Each component is independently testable:
- Models are pure `nn.Module` subclasses
- Data pipeline stages are separate classes
- Loss functions are composable

---

## Related Modules (Context Only)

### [`lip_sync/`](../lip_sync/)
Separate real-time streaming system using full LatentSync model:
- HLS streaming for web playback
- Real-time microphone/file input
- GStreamer-based video pipeline
- **Not directly related to `flash_lips`**

### [`latent_sync_condense/`](../latent_sync_condense/)
Experiments in compressing LatentSync model:
- Knowledge distillation research
- 3-5× speedup, 70% size reduction
- Adds temporal motion modules
- **Research prototype, separate from `flash_lips`**

### [`head_detection/`](../head_detection/)
YOLOv9c-based face detection & tracking:
- Could be integrated for preprocessing
- Currently independent utility
- Generates bounding box JSON files

---

## Current Status & Next Steps

### ✅ Completed (Stage 1)

1. Data pipeline ([`CharacterDataPipeline`](../flash_lips/scripts/data/character_data_pipeline.py))
2. [`LipsEncoder`](../flash_lips/scripts/models/lips_encoder.py) architecture
3. [`VisualEditor`](../flash_lips/scripts/models/visual_editor.py) architecture
4. Cross-reconstruction training ([`Stage1Trainer`](../flash_lips/scripts/training/trainer.py))
5. Loss functions ([`losses.py`](../flash_lips/scripts/training/losses.py))
6. Training strategies ([`training_strategy.py`](../flash_lips/scripts/training/training_strategy.py))
7. Comprehensive test suite
8. Diagnostic tools for z_lips verification

### 🚧 In Progress

- Model training on real character data
- Hyperparameter tuning
- Quality validation (SyncNet metrics)

### 📋 TODO (Stage 2)

1. **Audio-to-Lips Predictor** implementation
   - Architecture: Temporal Convolutional Network (TCN)
   - Input: Mel spectrograms (80-dimensional)
   - Output: z_lips (64-dimensional)
   - Training: Supervised by Stage 1 encoder outputs

2. **Inference Pipeline**
   - Input: Audio file + reference video
   - Stage 2: Audio → z_lips predictions
   - Stage 1: z_lips + reference → lip-synced frames
   - Post-processing: Blend with original video

3. **Evaluation Framework**
   - SyncNet confidence scoring
   - FID (Fréchet Inception Distance)
   - Manual visual quality assessment
   - Inference speed benchmarking

4. **Deployment**
   - Model export (ONNX/TorchScript)
   - Real-time streaming integration
   - API/CLI interface

---

## Key Insights & Recommendations

### 1. Cross-Reconstruction is Critical
Self-reconstruction training alone is **insufficient** for disentanglement. Cross-reconstruction forces the model to use `z_lips` actively. This is not explicitly mentioned in FlashLips paper but is essential for character-specific training.

### 2. Perceptual Losses Enable Composite Supervision
VGG/VGGFace losses are robust to localized differences (mouth region), allowing training without pixel-perfect ground truth for cross-reconstruction targets.

### 3. Training Strategy Choice Matters
The "alternate" strategy provides 2× speedup vs "both" with minimal quality loss. Hardware-constrained users should start with "alternate".

### 4. Frozen SDXL VAE is Key
Using pre-trained SDXL VAE (frozen) provides:
- Rich latent space for image editing
- Stable training (no VAE divergence)
- Reduced trainable parameters
- Proven quality from billion-parameter pre-training

### 5. Diagnostic Tools are Essential
The [`debug_zlips_usage.py`](../flash_lips/scripts/tests/debug_zlips_usage.py) script was critical for discovering the z_lips ignoring bug. Always validate that latent codes are actually used, not just present in the architecture.

---

## Architecture Diagrams

### Stage 1 Training Data Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                    STAGE 1 TRAINING LOOP                             │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                ┌─────────────────┴─────────────────┐
                │                                   │
         ┌──────▼────────┐                 ┌───────▼──────┐
         │ Self-Recon    │                 │ Cross-Recon  │
         │ (Fast/Stable) │                 │ (z_lips      │
         │               │                 │  Enforcement)│
         └──────┬────────┘                 └───────┬──────┘
                │                                   │
    ┌───────────▼───────────┐         ┌────────────▼──────────────┐
    │ Frame A (target)      │         │ Frame A (mouth source)    │
    │ Frame A (reference)   │         │ Frame B (identity source) │
    │ Mask A                │         │ Mask B                    │
    └───────────┬───────────┘         └────────────┬──────────────┘
                │                                   │
    ┌───────────▼────────────────────────────────────▼──────────┐
    │             LipsEncoder + VisualEditor                    │
    │  (Both trainable, optimized via backprop)                 │
    └───────────┬────────────────────────────────┬──────────────┘
                │                                │
    ┌───────────▼───────────┐        ┌──────────▼──────────────┐
    │ Self-Recon Loss       │        │ Cross-Recon Loss        │
    │ - Full L1             │        │ - Mouth L1 (from A)     │
    │ - VGG perceptual      │        │ - Identity VGGFace (B)  │
    │ - VGGFace identity    │        │ - VGG structure (B)     │
    └───────────┬───────────┘        └──────────┬──────────────┘
                │                                │
                └────────────┬───────────────────┘
                             │
                    ┌────────▼─────────┐
                    │ Weighted Combine │
                    │ (Strategy-based) │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │ Backpropagation  │
                    │ Update Parameters│
                    └──────────────────┘
```

### Model Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    LIPS ENCODER                                   │
│                                                                   │
│  256×256 RGB → ResNet-18 → 512-dim → MLP → 64-dim z_lips        │
│                (pretrained)         (256)                        │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│                    VISUAL EDITOR                                  │
│                                                                   │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  Masked Target Image (256×256)                             │  │
│  └─────────────────────┬──────────────────────────────────────┘  │
│                        │                                          │
│           ┌────────────▼─────────────┐                            │
│           │   SDXL VAE Encoder       │                            │
│           │   (FROZEN, pretrained)   │                            │
│           └────────────┬─────────────┘                            │
│                        │                                          │
│                   z_masked (latent)                               │
│                                                                   │
│  ┌─────────────────┐       ┌──────────────────┐                  │
│  │ Reference Image │──────▶│ ReferenceBackbone│                  │
│  │  (256×256)      │       │  (trainable CNN) │                  │
│  └─────────────────┘       └────────┬─────────┘                  │
│                                     │                             │
│                              z_ref (identity)                     │
│                                                                   │
│  ┌─────────────┐                                                  │
│  │ z_lips (64) │────────────────────┐                            │
│  └─────────────┘                    │                            │
│                                     │                             │
│     ┌───────────────────────────────▼──────────────┐             │
│     │ Concatenate [z_masked, z_ref, z_lips_spatial]│             │
│     └───────────────────────┬──────────────────────┘             │
│                             │                                    │
│              ┌──────────────▼──────────────┐                     │
│              │    SmallUNet (trainable)    │                     │
│              │  - 3 levels: 128, 256, 512  │                     │
│              │  - ResBlocks per level      │                     │
│              │  - Predicts residual Δz     │                     │
│              └──────────────┬──────────────┘                     │
│                             │                                    │
│                       Δz (residual)                              │
│                             │                                    │
│              z_edited = z_masked + Δz                            │
│                             │                                    │
│              ┌──────────────▼──────────────┐                     │
│              │   SDXL VAE Decoder          │                     │
│              │   (FROZEN, pretrained)      │                     │
│              └──────────────┬──────────────┘                     │
│                             │                                    │
│                 Reconstructed Image (256×256)                    │
│                                                                   │
└──────────────────────────────────────────────────────────────────┘
```

---

## Conclusion

The [`flash_lips`](../flash_lips) module represents a sophisticated character-specific lip-sync system with careful architectural decisions backed by research. The implementation demonstrates:

1. **Clean architecture**: Modular, testable components
2. **Research-driven design**: ADRs document critical decisions
3. **Production-ready code**: Comprehensive tests, logging, checkpointing
4. **Performance focus**: Real-time target (60+ FPS, <2GB VRAM)
5. **Innovative training**: Cross-reconstruction for disentanglement

The codebase is well-structured for continued development, with Stage 1 complete and Stage 2 (Audio Predictor) ready to implement on the same architectural foundation.

---

**Next Steps for User:**
1. Review this analysis for accuracy
2. Clarify any specific areas needing deeper investigation
3. Identify specific tasks or features to implement
4. Determine priorities for development work

