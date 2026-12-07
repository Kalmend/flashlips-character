## Ticket: Character-Specific Generalization Research

**Parent Epic:** `epic_flash_lips.md`  
**Status:** ✅ **COMPLETE**  
**Priority:** **CRITICAL** — Blocks architecture decision for entire project  
**Created From:** `ticket_research_001_flashlips.md` (E0-1) — FlashLips research findings  
**Completed:** 2026-01-09

> ⚠️ **This ticket determines project direction.** If character-specific approach works well,
> we skip E1-E2 (PCA preprocessing) and implement character-specific only.

### Objective

Research and design a **character-specific lip-sync model** that trains once per character and works on arbitrary new videos of that character without per-video preprocessing.

### Motivation

Current PCA basis approach requires:
```
New video → Preprocess (5-10 min) → Run inference
```

Character-specific model enables:
```
New video → Run inference immediately (real-time)
```

This is critical for:
- Adding new actions/animations to a character
- Live streaming with pre-trained avatar
- Rapid content iteration without preprocessing delays

### Background

Three tiers of generalization exist:

| Approach | Identity | Context | Dataset | Preprocessing |
|----------|----------|---------|---------|---------------|
| Fully General (FlashLips) | Any | Any | ~100k+ videos | None |
| **Character-Specific** | Fixed | Any | **1-10 hours** | **None** |
| Fixed Video (PCA) | Fixed | Fixed | 1 video | Per-video |

Character-specific is a sweet spot: much less data than fully general, but no per-video preprocessing.

### Research Questions

1. **Minimum dataset size**
   - How many hours of character footage needed?
   - What diversity is required (poses, lighting, expressions)?
   - Can we augment limited data effectively?

2. **Architecture options**
   - Smaller VAE vs learned character basis vs hybrid?
   - Audio encoder: mel sufficient or need wav2vec?
   - Temporal model: TCN vs small transformer?

3. **Quality vs generalization tradeoff**
   - Does character-specific match fixed-video quality?
   - How does it degrade on unseen poses/lighting?
   - Edge cases: extreme angles, occlusions?

4. **Training requirements**
   - GPU hours for character-specific training?
   - Can we fine-tune from a general model?
   - Incremental training with new character footage?

### Scope

#### Phase 1: Literature Review
- [x] Survey character-specific / identity-preserving lip-sync methods
- [x] Review avatar systems (Audio2Face approach for 2D?)
- [x] Analyze face reenactment papers for applicable techniques

#### Phase 2: Architecture Design
- [x] Design character-specific encoder (mouth representation)
- [x] Design audio→pose predictor (character-tuned)
- [x] Design visual decoder (character-specific reconstruction)
- [x] Estimate model size and inference speed

#### Phase 3: Dataset Requirements
- [x] Define minimum character footage requirements
- [x] Specify diversity requirements (pose, lighting, expression)
- [x] Design data collection/augmentation strategy

### Proposed Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│          CHARACTER-SPECIFIC LIP-SYNC MODEL                      │
│                                                                 │
│  Training Phase (once per character):                           │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  Character Videos (1-10 hours)                          │   │
│  │         │                                                │   │
│  │         ▼                                                │   │
│  │  ┌─────────────────┐                                    │   │
│  │  │ Extract Mouth   │ All poses, lighting, expressions   │   │
│  │  │ Regions + Audio │                                    │   │
│  │  └─────────────────┘                                    │   │
│  │         │                                                │   │
│  │         ▼                                                │   │
│  │  ┌─────────────────┐  ┌─────────────────┐               │   │
│  │  │ Character Basis │  │ Audio→Pose      │               │   │
│  │  │ Encoder/Decoder │  │ Predictor       │               │   │
│  │  │ (learns THIS    │  │ (learns THIS    │               │   │
│  │  │  face's space)  │  │  character's    │               │   │
│  │  └─────────────────┘  │  lip movements) │               │   │
│  │                       └─────────────────┘               │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│  Inference Phase (any new video):                               │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  New Video + New Audio                                  │   │
│  │         │                                                │   │
│  │         ▼                                                │   │
│  │  ┌─────────────────┐     ┌─────────────────┐            │   │
│  │  │ Face Detection  │     │ Mel Spectrogram │            │   │
│  │  │ (fast, ~1ms)    │     │ (fast, ~1ms)    │            │   │
│  │  └─────────────────┘     └─────────────────┘            │   │
│  │         │                        │                       │   │
│  │         ▼                        ▼                       │   │
│  │  ┌─────────────────┐     ┌─────────────────┐            │   │
│  │  │ Reference       │     │ Pose Predictor  │            │   │
│  │  │ Extraction      │     │ (pretrained)    │            │   │
│  │  └─────────────────┘     └─────────────────┘            │   │
│  │         │                        │                       │   │
│  │         └────────┬───────────────┘                       │   │
│  │                  ▼                                       │   │
│  │         ┌─────────────────┐                             │   │
│  │         │ Character       │                             │   │
│  │         │ Decoder         │ Real-time reconstruction    │   │
│  │         │ (pretrained)    │                             │   │
│  │         └─────────────────┘                             │   │
│  │                  │                                       │   │
│  │                  ▼                                       │   │
│  │         Lip-synced output (real-time)                   │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### Key Design Decisions to Research

| Decision | Options | Tradeoffs |
|----------|---------|-----------|
| Mouth representation | PCA basis / Learned encoder / VAE | Quality vs speed vs data needs |
| Audio features | Mel spectrogram / wav2vec 2.0 | Speed vs quality |
| Temporal model | TCN / Transformer / LSTM | Speed vs temporal coherence |
| Training strategy | From scratch / Fine-tune general | Data efficiency vs quality |
| Decoder type | Linear (fast) / Neural (flexible) | Speed vs generalization |

### Deliverables

- [x] `scripts/research/character_specific_analysis.md` — Literature review and analysis ✅
- [x] Architecture design document with estimated specs ✅
- [x] Dataset requirements specification ✅
- [x] **DECISION DOCUMENT** — Clear recommendation for project direction ✅

### Acceptance Criteria

- [x] Minimum dataset size determined (hours of footage) — **2 hours recommended, 30 min minimum**
- [x] Architecture designed with speed estimates — **60-100+ FPS, ~40-50M params**
- [x] Quality expectations documented — **Comparable to fixed-video PCA**
- [x] Training time/cost estimated — **4-8 hours on RTX 4090**
- [x] **CRITICAL: Clear decision on project direction:**

```
DECISION OUTPUT (fill one):

□ PROCEED WITH CHARACTER-SPECIFIC ONLY
  - Expected quality: [meets/exceeds] fixed-video PCA
  - Implementation effort: ~X weeks
  - ACTION: Create character-specific implementation tickets, archive E1-E2 tickets

□ PROCEED WITH HYBRID APPROACH  
  - Character-specific quality: [acceptable but not hero-quality]
  - ACTION: Implement both approaches, use char-specific for iteration

□ FALLBACK TO FIXED-VIDEO PCA
  - Character-specific: [not viable / too complex / quality too low]
  - ACTION: Proceed with original E1-E4 plan
```

### Technical Notes

**Potential approaches to evaluate:**

1. **Character-Specific PCA**
   - Train PCA on diverse footage of character (not single video)
   - Should generalize to new poses/lighting of same character
   - Fastest inference, but may have limits

2. **Character-Specific VAE**
   - Small VAE trained only on this character
   - More flexible than PCA, handles novel poses better
   - Slightly slower inference

3. **Fine-tuned General Model**
   - Start with FlashLips-style general model
   - Fine-tune on character footage
   - Best quality, but largest/slowest

4. **Hybrid: PCA + Neural Refinement**
   - PCA for coarse reconstruction
   - Small neural net for refinement
   - Balance of speed and quality

### Dependencies

- Requires diverse character footage (1-10 hours)
- May depend on findings from E0-2 (audio encoder) and E0-3 (basis method)
- Could leverage FlashLips code if/when released

### References

- [[research/flashlips_analysis|FlashLips Analysis]]
- [[research/character_specific_analysis|Character-Specific Analysis]]
- Design decision: `dev_doc/Design decisions/ADR-001_character_specific_vs_fixed_video_pca.md`
- NVIDIA Audio2Face (3D character-specific approach)
- Face reenactment literature (First Order Motion Model, etc.)
- `epic_flash_lips.md`

---

## Additional Information: FlashLips-Based Implementation

**Date Added:** 2026-01-09  
**Context:** Analysis of implementing character-specific model based on FlashLips paper without official code.

### Key Insight: We Can Implement Without Official Code

Based on FlashLips paper analysis, we have **sufficient information** to implement a character-specific version:

| What We Know | What We Need to Design |
|--------------|------------------------|
| ✅ SDXL VAE for encoding | Architecture sizes (layers, channels) |
| ✅ Input format (concat) | z_lips dimensionality (~64-128) |
| ✅ All loss functions with weights | Exact hyperparameters |
| ✅ Flow matching equations | Training schedule |
| ✅ wav2vec 2.0 audio features | — |

### Proposed Character-Specific FlashLips Architecture

This is a **simplified version** of FlashLips optimized for single-character use:

```
┌─────────────────────────────────────────────────────────────────────────┐
│           CHARACTER-SPECIFIC FLASHLIPS IMPLEMENTATION                    │
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │  STAGE 1: Character Visual Editor                                  │ │
│  │                                                                    │ │
│  │  Reference Frame ──┐                                               │ │
│  │         │          │                                               │ │
│  │         ▼          │                                               │ │
│  │  ┌───────────┐     │     ┌───────────┐                            │ │
│  │  │ SDXL VAE  │     │     │ Small     │                            │ │
│  │  │ Encoder   │─────┼────▶│ Reference │──▶ z_ref                   │ │
│  │  │ (frozen)  │     │     │ Backbone  │    (identity features)     │ │
│  │  └───────────┘     │     │ (trainable│                            │ │
│  │                    │     │  CNN)     │                            │ │
│  │  Target Frame ─────┘     └───────────┘                            │ │
│  │  (masked)  │                                                       │ │
│  │            ▼                                                       │ │
│  │  ┌───────────┐                                                    │ │
│  │  │ SDXL VAE  │──────────────────────────▶ z_masked                │ │
│  │  │ Encoder   │                                                    │ │
│  │  └───────────┘                                                    │ │
│  │                                                                    │ │
│  │  z_lips (from Stage 2) ────────────────▶ z_lips_expanded          │ │
│  │                                          (spatially replicated)   │ │
│  │                    ┌─────────────────────────────────────┐        │ │
│  │                    │        CONCAT & PROCESS              │        │ │
│  │                    │  [z_masked, z_ref, z_lips_expanded] │        │ │
│  │                    │              │                       │        │ │
│  │                    │              ▼                       │        │ │
│  │                    │     ┌───────────────┐               │        │ │
│  │                    │     │  Small UNet   │               │        │ │
│  │                    │     │  (~15-30M     │               │        │ │
│  │                    │     │   params)     │               │        │ │
│  │                    │     └───────────────┘               │        │ │
│  │                    │              │                       │        │ │
│  │                    │              ▼                       │        │ │
│  │                    │         Δz_target                   │        │ │
│  │                    │              │                       │        │ │
│  │                    │  z_out = z_masked + Δz_target       │        │ │
│  │                    └─────────────────────────────────────┘        │ │
│  │                                   │                                │ │
│  │                                   ▼                                │ │
│  │                    ┌───────────────────────┐                      │ │
│  │                    │  SDXL VAE Decoder     │                      │ │
│  │                    │  (frozen)             │                      │ │
│  │                    └───────────────────────┘                      │ │
│  │                                   │                                │ │
│  │                                   ▼                                │ │
│  │                          Output Frame                             │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │  STAGE 2: Audio-to-Pose Predictor                                  │ │
│  │                                                                    │ │
│  │  Audio Waveform                                                    │ │
│  │         │                                                          │ │
│  │         ▼                                                          │ │
│  │  ┌───────────────────┐                                            │ │
│  │  │ Mel Spectrogram   │  (or wav2vec 2.0 if quality issues)        │ │
│  │  │ 80 mels, 16kHz    │                                            │ │
│  │  └───────────────────┘                                            │ │
│  │         │                                                          │ │
│  │         ▼                                                          │ │
│  │  ┌───────────────────┐                                            │ │
│  │  │ Audio Encoder     │  Small 1D CNN                              │ │
│  │  │ (trainable)       │  ~2-5M params                              │ │
│  │  └───────────────────┘                                            │ │
│  │         │                                                          │ │
│  │         ▼                                                          │ │
│  │  ┌───────────────────┐                                            │ │
│  │  │ Temporal Model    │  TCN or Small Transformer                  │ │
│  │  │ (4-6 layers)      │  ~5-10M params                             │ │
│  │  │                   │  Flow matching objective                   │ │
│  │  └───────────────────┘                                            │ │
│  │         │                                                          │ │
│  │         ▼                                                          │ │
│  │      z_lips (64 dim)                                              │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │  LIPS ENCODER (Training Only)                                      │ │
│  │                                                                    │ │
│  │  Face Crop (256x256) ──▶ ResNet-18/34 Head ──▶ z_lips (64 dim)   │ │
│  │                                                                    │ │
│  │  Purpose: Generate ground-truth z_lips for training Stage 2       │ │
│  │  Training: Self-supervised reconstruction on character videos     │ │
│  └────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
```

### Simplifications vs Full FlashLips

| Full FlashLips | Character-Specific Version | Reason |
|----------------|---------------------------|--------|
| EmoPortraits encoder | ❌ Skip | Learn character-specific |
| Emotion encoder e(a) | ❌ Skip | Not needed for one character |
| wav2vec 2.0 (768 dim) | ⚠️ Mel spectrogram (80 dim) | No cross-speaker generalization |
| Large UNet (~100M) | Small UNet (~15-30M) | Overfit to one character |
| Large transformer | Small TCN/transformer | Simpler is sufficient |
| 100k+ training videos | 1-10 hours | Same character only |

### Loss Functions (from FlashLips Paper)

```python
# Stage 1 Losses (all documented in paper)
L_total = (
    0.1  * L1_latent +           # MAE on full latent
    0.1  * L1_masked_latent +    # MAE on masked region latent  
    10   * L1_pixel_masked +     # MAE on masked pixel region
    100  * L1_pixel_lips +       # MAE on lips region pixels
    50   * L_VGG +               # VGG-19 perceptual loss
    5    * L_VGGFace             # VGGFace2 identity loss
)

# Stage 2 Loss (Flow Matching)
z_t = (1 - t) * epsilon + t * z_lips  # Interpolation
u = z_lips - epsilon                   # Target velocity
L_FM = ||v_theta(z_t, t, c) - u||^2   # Match velocity field
```

### Available Pre-trained Components

```python
# Ready to use from HuggingFace:
from diffusers import AutoencoderKL
vae = AutoencoderKL.from_pretrained("stabilityai/sdxl-vae")

# Audio encoder (if using wav2vec):
from transformers import Wav2Vec2Model
wav2vec = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")

# Or use torchaudio for mel spectrogram (faster):
import torchaudio
mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=16000, n_mels=80, n_fft=1024, hop_length=256
)

# Backbone for lips encoder:
from torchvision.models import resnet18, resnet34
```

### Estimated Model Sizes

| Component | Parameters | VRAM (inference) |
|-----------|------------|------------------|
| SDXL VAE (frozen) | ~84M | ~300MB |
| Reference backbone | ~5M | ~20MB |
| Small UNet | ~15-30M | ~100MB |
| Audio encoder | ~2-5M | ~20MB |
| Temporal model | ~5-10M | ~40MB |
| **Total trainable** | **~30-50M** | **~500MB** |

### Implementation Timeline Estimate

| Phase | Duration | Description |
|-------|----------|-------------|
| Architecture design | 1-2 days | Finalize network specs |
| Stage 1 implementation | 3-5 days | Visual editor + training |
| Stage 2 implementation | 2-3 days | Audio-to-pose + flow matching |
| Training pipeline | 2-3 days | Data loading, training loop |
| Initial training | 1-2 days | First character model |
| Tuning & iteration | 3-5 days | Optimize quality/speed |
| **Total** | **~2-3 weeks** | For working prototype |

### Project Direction Implications

If this character-specific FlashLips approach works:

**What becomes UNNECESSARY:**
- ❌ Per-video PCA preprocessing (E1-E2 partially)
- ❌ Fixed-video PCA basis construction (E2)
- ❌ Complex hybrid approaches

**What we KEEP:**
- ✅ Face detection & landmarks (still needed for masking)
- ✅ Audio feature extraction (mel or wav2vec)
- ✅ TCN/Transformer temporal model
- ✅ Evaluation framework (SyncNet, metrics)

**New workflow:**
```
BEFORE (Fixed-Video PCA):
  New video → Preprocess (5-10 min) → Inference

AFTER (Character-Specific FlashLips):
  Train once (few hours) → Any new video → Immediate inference
```

---

## Findings

**Completed:** 2026-01-09

### Summary

Comprehensive research validates that **character-specific lip-sync is the recommended approach**. Key findings:

| Question | Finding |
|----------|---------|
| **Minimum dataset** | 30-60 minutes viable, 2-4 hours recommended for high quality |
| **Training time** | 4-8 hours on RTX 4090, 12-20 hours on RTX 3080 |
| **Inference speed** | 60-100+ FPS achievable (exceeds 25 FPS goal) |
| **VRAM (inference)** | ~800MB-1GB (well under 2GB goal) |
| **Quality vs fixed-video** | Comparable; slightly lower on exact-match, better on new videos |

#### Literature Review Highlights

1. **StyleSync (CVPR 2023)**: Demonstrates personalized fine-tuning on just 60 seconds of video achieves high-quality lip-sync in 20-25 minutes training. Validates our approach.

2. **FlashLips (Dec 2025)**: Proves reconstruction-only training (no GANs/diffusion) achieves >100 FPS. Architecture inspiration for our implementation.

3. **VASA-1 (2024)** and **Teller (2025)**: Show real-time audio-driven face animation at 25-45 FPS is achievable with quality preservation.

4. **One-shot methods** (HyperReenact, DiffusionAct): Work but sacrifice quality. For our use case with available character footage, fine-tuning is preferable.

#### Proposed Architecture

Two-stage simplified FlashLips architecture:
- **Stage 1: Visual Editor** - SDXL VAE (frozen) + Small UNet (~15-25M trainable params)
- **Stage 2: Audio-to-Lips** - Mel spectrogram + 1D TCN (~7-12M trainable params)
- **Lips Encoder** - ResNet-18 head for training data preparation (not needed at inference)

Total: ~40-50M trainable parameters, ~800MB inference VRAM

#### Dataset Requirements

| Aspect | Requirement |
|--------|-------------|
| **Duration** | 2 hours recommended (30 min minimum viable) |
| **Phoneme coverage** | All common phonemes (Critical) |
| **Head pose variation** | ±30° yaw, ±20° pitch |
| **Lighting variation** | Multiple conditions |
| **Expression variation** | Neutral, happy, serious minimum |

### Recommendation

**Approach:** ✅ **PROCEED WITH CHARACTER-SPECIFIC ONLY**

**Rationale:**
1. **Workflow is drastically better** — No per-video preprocessing (5-10 min saved per video)
2. **Quality is acceptable** — Literature shows character-specific achieves near fixed-video quality
3. **Implementation effort is similar** — Character-specific is ~same effort as E1-E4
4. **All goals met** — ~1GB VRAM, 60-100+ FPS, <50MB model size
5. **Better for iteration** — New videos work immediately without preprocessing
6. **Future-proof** — Can extend to multi-character if needed

### Decision Output

```
DECISION OUTPUT:

☑ PROCEED WITH CHARACTER-SPECIFIC ONLY
  - Expected quality: MEETS fixed-video PCA for most scenarios
  - Implementation effort: ~3-4 weeks for working prototype
  - ACTION: 
    1. Archive E1-E2 tickets (PCA preprocessing) — not needed
    2. Create character-specific implementation tickets
    3. Proceed with simplified FlashLips architecture

□ PROCEED WITH HYBRID APPROACH  
  - Not recommended; character-specific quality is sufficient

□ FALLBACK TO FIXED-VIDEO PCA
  - Not recommended; character-specific provides better workflow
```

### Implementation Timeline

| Phase | Duration | Description |
|-------|----------|-------------|
| Week 1 | Foundation | Training pipeline, Lips Encoder |
| Week 2 | Visual Editor | Stage 1 UNet + training |
| Week 3 | Audio Predictor | Stage 2 TCN + training |
| Week 4 | Polish | Optimization, edge cases, evaluation |

### Full Analysis

See: [[research/character_specific_analysis|Character-Specific Analysis]]

### Follow-up Actions

1. **Update epic** with decision outcome
2. ✅ **Archive E1-E2 tickets** — PCA preprocessing no longer needed
3. **Create new implementation tickets:**
   - Character data preparation pipeline
   - Lips encoder training
   - Visual editor (Stage 1) implementation
   - Audio-to-lips (Stage 2) implementation
   - End-to-end integration
4. **Begin data collection** — Target 2 hours per character

---

## Resources Created

This research ticket produced the following deliverables:

### Analysis Documents

| Document | Path | Description |
|----------|------|-------------|
| **Character-Specific Analysis** | [[research/character_specific_analysis]] | Full literature review, architecture design, dataset requirements, training estimates |
| **FlashLips Analysis** | [[research/flashlips_analysis]] | Prior research (E0-1) referenced by this ticket |

### Design Decision

| Document | Path | Description |
|----------|------|-------------|
| **ADR-001** | `dev_doc/Design decisions/ADR-001_character_specific_vs_fixed_video_pca.md` | Architectural Decision Record documenting the choice of Character-Specific over Fixed-Video PCA, including rationale, risks, and fallback plan |

### Archived Tickets

The following tickets were archived as a result of this decision (available for resurrection if needed):

| Ticket | Path | Reason Archived |
|--------|------|-----------------|
| E1-1: Face Extraction | `dev_doc/Tickets/archived/ticket_precompute_001_face_extraction.md` | Per-video PCA preprocessing not needed |
| E1-2: Metadata Storage | `dev_doc/Tickets/archived/ticket_precompute_002_metadata_storage.md` | Per-video asset storage not needed |
| E2-1: Mouth Extraction | `dev_doc/Tickets/archived/ticket_basis_001_mouth_extraction.md` | PCA-specific mouth extraction not needed |
| E2-2: PCA Construction | `dev_doc/Tickets/archived/ticket_basis_002_pca_construction.md` | PCA basis construction not needed |

### Related Tickets

| Ticket | Path | Relationship |
|--------|------|--------------|
| E0-1: FlashLips Research | `dev_doc/Tickets/done/ticket_research_001_flashlips.md` | Predecessor - informed this research |
| E5-4: Approach Comparison | `dev_doc/Tickets/ticket_eval_004_approach_comparison.md` | Will validate this decision empirically |

