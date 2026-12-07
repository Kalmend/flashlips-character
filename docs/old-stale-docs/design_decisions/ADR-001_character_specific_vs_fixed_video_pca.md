# ADR-001: Character-Specific vs Fixed-Video PCA Architecture

**Status:** Accepted  
**Date:** 2026-01-09  
**Decision Makers:** Research analysis (E0-4)  
**Related Tickets:** `ticket_research_004_character_specific.md`, `ticket_research_001_flashlips.md`

---

## Context

The blendshape lip-sync project needed to choose between two architectural approaches for real-time lip-sync:

### Option A: Fixed-Video PCA (Original Plan)

```
Workflow: New Video → Preprocess (5-10 min) → Run Inference
```

- Per-video PCA basis construction
- Fastest possible inference (~100+ FPS)
- Lowest VRAM (<1GB)
- Requires preprocessing for every new video

### Option B: Character-Specific (FlashLips-style)

```
Workflow: Train Once (4-8 hours) → Any New Video → Immediate Inference
```

- One-time training per character
- Very fast inference (60-100+ FPS)
- Low VRAM (~1GB)
- Works on ANY new video of the character without preprocessing

---

## Decision

**We chose Option B: Character-Specific approach.**

The character-specific approach using a simplified FlashLips-style architecture (SDXL VAE + Small UNet + TCN) will be implemented.

---

## Rationale

### Why Character-Specific Wins

| Factor | Fixed-Video PCA | Character-Specific | Winner |
|--------|-----------------|-------------------|--------|
| **Workflow** | 5-10min preprocessing per video | Train once, run anywhere | ✅ Character-Specific |
| **Iteration Speed** | Wait for preprocessing | Instant | ✅ Character-Specific |
| **Flexibility** | Same video only | Any video of character | ✅ Character-Specific |
| **Future Extension** | Limited | Can extend to multi-char | ✅ Character-Specific |
| **Quality (same video)** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | Fixed-Video (slight) |
| **Inference Speed** | ~100+ FPS | ~60-100 FPS | Fixed-Video (slight) |
| **VRAM** | <1GB | ~1GB | Fixed-Video (slight) |

### Key Evidence from Literature

1. **StyleSync (CVPR 2023)**: Achieved high-quality personalized lip-sync with just 60 seconds of video and 20-25 minutes of fine-tuning. This directly validates character-specific fine-tuning.

2. **FlashLips (Dec 2025)**: Proved reconstruction-only training (no GANs/diffusion) achieves >100 FPS. Architecture inspiration for our implementation.

3. **VASA-1 (2024) & Teller (2025)**: Demonstrated real-time audio-driven face animation at 25-45 FPS is achievable with quality preservation.

### Meeting Project Goals

| Goal | Target | Character-Specific | Status |
|------|--------|-------------------|--------|
| Real-time | ≥25 FPS | 60-100+ FPS | ✅ Exceeds |
| VRAM | <2GB | ~1GB | ✅ Meets |
| Model size | <50MB | ~40-50MB trainable | ✅ Meets |
| Quality | SyncNet >4.0 | Expected to meet | ⏳ TBD |

---

## Risks and Mitigations

### Known Risks

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Quality lower than PCA on exact-match scenarios | Medium | Medium | **Fallback to PCA archived approach** |
| Training data requirements higher than estimated | Medium | Medium | Data augmentation, collect more footage |
| Implementation harder than expected | Low | Medium | Use proven FlashLips loss functions |
| Literature-based research doesn't translate to practice | Medium | High | **Early prototype validation, empirical E5-4 comparison** |

### Contradictory Evidence

⚠️ **Important Note:** Wav2Lip authors stated that "training on a few minutes of single speaker data may not yield satisfactory results." However, StyleSync contradicts this with successful 60-second fine-tuning. The difference is likely architectural:
- Wav2Lip uses GAN discriminator (hard to train on limited data)
- StyleSync uses StyleGAN2's rich latent space (pre-trained, easier to fine-tune)

Our approach uses SDXL VAE (also pre-trained, rich latent space), which should behave more like StyleSync.

---

## Consequences

### What Changes

1. **E1-E2 tickets archived** — Per-video PCA preprocessing pipeline will not be implemented
2. **New implementation tickets needed** — Character-specific architecture implementation
3. **Training infrastructure required** — Need GPU resources for character training (4-8 hours per character)
4. **Data collection becomes critical** — Need 2+ hours of diverse footage per character

### What Stays the Same

- Face detection & landmarks (still needed for masking)
- Audio feature extraction (mel spectrogram)
- Temporal modeling (TCN)
- Evaluation framework (SyncNet, quality metrics)

---

## Archived Alternative

> ⚠️ **The Fixed-Video PCA approach is ARCHIVED, not deleted.**
> 
> If character-specific fails to meet quality requirements, we can fall back to PCA.

### Archived Tickets

The following tickets have been moved to `dev_doc/Tickets/archived/`:

| Ticket | Description | Why Archived |
|--------|-------------|--------------|
| `ticket_precompute_001_face_extraction.md` | Face detection, landmarks, head pose | Partially superseded; face detection still needed but PCA preprocessing not needed |
| `ticket_precompute_002_metadata_storage.md` | Per-frame metadata storage | Not needed for character-specific |
| `ticket_basis_001_mouth_extraction.md` | Mouth ROI extraction (LAB color space) | PCA-specific, not needed |
| `ticket_basis_002_pca_construction.md` | PCA basis computation | PCA-specific, not needed |

### When to Resurrect PCA Approach

Consider resurrecting the PCA approach if:
1. Character-specific quality is unacceptably low (SyncNet < 3.0)
2. Training time becomes prohibitive (>24 hours per character)
3. VRAM exceeds 4GB (double the budget)
4. User feedback indicates quality issues in production

### Hybrid Option

If character-specific is "good enough" for iteration but not for final output:
- Use character-specific for rapid content iteration
- Use fixed-video PCA for "hero" final renders
- This adds complexity but gives best of both worlds

---

## Validation Plan

### E5-4: Approach Comparison Benchmark

Once both approaches are prototyped, ticket `ticket_eval_004_approach_comparison.md` will:

1. Compare quality metrics (SyncNet confidence, FID, visual inspection)
2. Compare inference speed
3. Compare VRAM usage
4. Validate this decision with empirical data

### Success Criteria

This decision is validated if character-specific achieves:
- [ ] SyncNet confidence ≥ 4.0
- [ ] Inference ≥ 25 FPS (target 60+ FPS)
- [ ] VRAM ≤ 2GB
- [ ] Visual quality acceptable in blind A/B test vs LatentSync

---

## References

- [[research/character_specific_analysis|Character-Specific Research]] — Full research analysis
- [[research/flashlips_analysis|FlashLips Analysis]] — Paper analysis
- [[Tickets/done/ticket_research_004_character_specific|Research Ticket E0-4]] — Research ticket
- [[Tickets/ticket_eval_004_approach_comparison|Comparison Benchmark E5-4]] — Empirical validation

---

## Decision Log

| Date | Action | By |
|------|--------|-----|
| 2026-01-09 | Decision made based on E0-4 research | Research analysis |
| 2026-01-09 | E1-E2 tickets archived | — |
| TBD | Empirical validation (E5-4) | — |
