## Ticket: FlashLips Paper Evaluation

**Parent Epic:** `epic_flash_lips.md`  
**Status:** ✅ Complete

### Objective

Evaluate the FlashLips paper (December 2025) to determine which techniques are applicable to our basis-blendshape lip-sync system. FlashLips achieves >100 FPS on 2D video without GANs or diffusion.

### Background

FlashLips is the most relevant recent work for our use case:
- **2D video** lip-sync (not 3D)
- **>100 FPS** real-time performance
- **No GANs or diffusion** at inference
- Two-stage architecture: audio→pose + latent reconstruction

Paper: [FlashLips: Real-Time Lip-Sync](https://arxiv.org/abs/2512.20033)

### Scope

1. **Paper Analysis**
   - Read and summarize FlashLips architecture
   - Identify key innovations vs traditional approaches
   - Document their "latent-space editor" approach
   - Understand their "flow-matching objective" for audio→pose

2. **Code Availability Check**
   - Search for official implementation (GitHub, project page)
   - Check for third-party implementations
   - Assess code quality and usability if available

3. **Applicability Assessment**
   
   | FlashLips Component | Our Equivalent | Applicable? | Notes |
   |---------------------|----------------|-------------|-------|
   | Audio encoder (wav2vec 2.0) | Mel + CNN | ⚠️ Adapt | Test in E0-2; mel sufficient for fixed videos |
   | Audio→pose transformer | TCN | ✅ Similar | Both temporal; TCN simpler for fixed videos |
   | Flow-matching objective | MSE loss | ⚠️ Consider | Could improve smoothness |
   | Latent-space editor (VAE) | PCA basis | ❌ Skip | PCA simpler/faster for fixed videos |
   | Two-stage pipeline | Our pipeline | ✅ Adopt | Core architecture validated |
   | Disentangled control | Already planned | ✅ Adopt | Critical principle |
   | Self-supervised mask removal | Explicit blend | ❌ Skip | We composite explicitly |

4. **Recommendations**
   - Which FlashLips techniques should we adopt?
   - Which are overkill for fixed-video use case?
   - Estimated implementation effort for each

### Deliverables

- `scripts/research/flashlips_analysis.md` — Detailed paper analysis
- Decision record: adopt, adapt, or skip each technique
- Updated architecture recommendations if needed

### Acceptance Criteria

- [x] Paper fully read and summarized
- [x] Code availability determined
- [x] Each component assessed for applicability
- [x] Clear recommendations documented
- [x] Findings integrated into epic if architecture changes needed

### Technical Notes

**Key Questions to Answer:**
1. How does their "latent-space editor" compare to PCA reconstruction?
2. Is flow-matching necessary or is simple MSE sufficient for fixed videos?
3. What's their audio feature extraction approach?
4. How do they handle temporal smoothing?

**If Code Available:**
```bash
# Clone and evaluate
git clone <flashlips-repo>
# Run on our test video
# Compare quality and speed
```

### References

- FlashLips paper: https://arxiv.org/abs/2512.20033
- `epic_flash_lips.md`

---

## Findings

**Completed:** 2026-01-09

### Summary

FlashLips (arXiv 2512.20033, Dec 2025) is a two-stage lip-sync system achieving **109 FPS** (UNet) / **67 FPS** (Transformer) on a single GPU. It's 19x faster than LatentSync while matching/exceeding quality.

**Key Architecture:**
- **Stage 1: Latent Visual Editor** — One-step reconstruction in SDXL VAE latent space. No GANs/diffusion, just reconstruction losses.
- **Stage 2: Audio-to-Pose Transformer** — wav2vec 2.0 features → lips-pose vector via flow-matching objective.

**Key Innovation:** Demonstrates that **deterministic reconstruction is sufficient** for lip-sync (highly conditioned task). This validates our PCA basis approach.

### Paper Details

| Aspect | Details |
|--------|---------|
| Title | FlashLips: 100-FPS Mask-Free Latent Lip-Sync |
| Authors | Zinonos et al. (Imperial College, Cantina Labs) |
| Submitted | December 23, 2025 |
| Speed | 109 FPS (UNet) / 67 FPS (Transformer) |
| vs LatentSync | 19x faster, better LipScore (0.71 vs 0.55) |

### Code Availability

❌ **No public code available** (paper too recent - Dec 2025)
- No official GitHub repository
- No Papers with Code entry
- No third-party implementations

### Key Technical Details

1. **Lips-Pose Representation**: Low-dimensional vector (M~64-128) capturing only lip/jaw pose, not appearance. Distilled into ResNet-34 head for speed.

2. **Audio Features**: wav2vec 2.0 (768 dim) + emotion encoder. More powerful than mel spectrogram but heavier.

3. **Flow Matching**: Instead of MSE or diffusion, they use flow matching: `L_FM = ||v_θ(z_t, t, c) - u||²`. Provides smoother outputs with single-step inference.

4. **Self-Supervised Mask Removal**: Generate mouth-altered variants to learn implicit masking without explicit segmentation.

### Decision

**Chosen approach:** Proceed with our basis-blendshape architecture, incorporating FlashLips insights.

**Rationale:**
1. **FlashLips validates our core principle** — Reconstruction-only training works for lip-sync
2. **Our fixed-video constraint allows simpler solutions** — PCA instead of VAE, mel instead of wav2vec 2.0
3. **Key principles to adopt:**
   - Disentangled control (pose-only basis)
   - Two-stage architecture (precompute + runtime)
   - Reconstruction losses sufficient

### Applicability Summary

| Technique | Decision | Reason |
|-----------|----------|--------|
| Two-stage architecture | ✅ **Adopt** | Core design validated |
| Disentangled control | ✅ **Adopt** | Critical for basis quality |
| Reconstruction-only training | ✅ **Adopt** | No GANs/diffusion needed |
| Flow matching | ⚠️ **Consider** | Could improve smoothness; test vs MSE |
| wav2vec 2.0 | ⚠️ **Test in E0-2** | Mel likely sufficient for fixed videos |
| SDXL VAE latent editing | ❌ **Skip** | PCA is simpler/faster |
| Self-supervised masking | ❌ **Skip** | We composite explicitly |
| Transformer (vs TCN) | ⚠️ **Compare** | TCN may be sufficient |

### Architecture Implications

No major changes to our planned architecture. FlashLips confirms:
- PCA basis is a valid reconstruction approach (simpler than VAE)
- TCN is appropriate for audio→coefficients (similar to their transformer)
- MSE + smoothness loss likely sufficient (flow matching optional)
- Per-video training enables simpler solutions than general models

### Follow-up Tickets

| Ticket | Description | Priority |
|--------|-------------|----------|
| `ticket_research_002_audio_encoder.md` | Compare mel vs wav2vec 2.0 for our use case | High |
| `ticket_research_003_basis_method.md` | Validate PCA vs learned latent | High |
| **`ticket_research_004_character_specific.md`** | **Character-specific generalization (no per-video preprocessing)** | **High — Created from this research** |
| **`ticket_eval_004_approach_comparison.md`** | **Benchmark Fixed-Video vs Character-Specific vs General** | **High — Created from this research** |
| (Optional) | Test flow matching objective if TCN output has jitter | Low |

### Full Analysis

See: [[research/flashlips_analysis|FlashLips Analysis]]

---

## Additional Information: Implementation Without Official Code

**Date Added:** 2026-01-09  
**Context:** Discussion about whether we can implement FlashLips-style approach without waiting for official code release.

### Implementation Feasibility Assessment

**Can we implement without official code?** ✅ **Yes, with some effort.**

#### What We Know from Paper (Sufficient for Implementation)

| Component | Known? | Details from Paper |
|-----------|--------|-------------------|
| VAE choice | ✅ Yes | SDXL VAE |
| Input format | ✅ Yes | `Concat[z_masked, z_ref, z_lips_expanded]` |
| Output | ✅ Yes | Residual prediction `Δz_target` |
| Loss functions | ✅ Yes | L1 latent (0.1), L1 masked (0.1), L1 pixel M (10), L1 lips (100), VGG (50), VGGFace (5) |
| Audio encoder | ✅ Yes | wav2vec 2.0 |
| Training objective | ✅ Yes | Flow matching (equations provided) |
| Model type | ✅ Yes | UNet or Transformer |

#### What's Missing (Requires Design Decisions)

| Missing Detail | Impact | Workaround |
|----------------|--------|------------|
| z_lips dimensionality (M) | Medium | Try 64-128 (common) |
| Exact UNet/Transformer architecture | High | Use standard architectures, tune |
| Reference backbone f_ref details | Medium | Use small CNN encoder |
| EmoPortraits expression encoder | High | Substitute or learn from scratch |
| Emotion encoder e(a) | Low | Optional, can skip for character-specific |
| Training hyperparameters | Medium | Standard values + tuning |

### Simplified Character-Specific FlashLips Architecture

For **character-specific** use case (same character, arbitrary videos), we can simplify significantly:

| FlashLips Component | Character-Specific Simplification |
|---------------------|-----------------------------------|
| EmoPortraits encoder | ❌ **Skip** — learn character-specific representation |
| Emotion encoder e(a) | ❌ **Skip** — not needed for single character |
| wav2vec 2.0 | ⚠️ **Maybe mel** — no cross-speaker generalization needed |
| Large transformer | ⚠️ **Smaller** — overfit to one character |
| SDXL VAE | ✅ **Keep** — or try smaller VAE |

```
CHARACTER-SPECIFIC FLASHLIPS (Simplified)
=========================================

Stage 1: Character Visual Editor
  Inputs:
  - z_ref: Reference frame (SDXL VAE encoded)
  - z_masked: Target frame masked (SDXL VAE encoded)
  - z_lips: Lip pose vector (learned, ~64 dim)
  
  Network: Small UNet (character-specific)
  - 4-8 encoder blocks, 4-8 decoder blocks
  - ~10-30M parameters (vs ~100M+ for general)
  
  Output: Δz_target → z_out = z_masked + Δz

Stage 2: Audio-to-Pose
  Audio: Mel spectrogram (faster) OR wav2vec 2.0 (if quality issues)
  
  Network: Small Transformer or TCN
  - 4-6 layers, ~256-512 dim
  - ~5-15M parameters
  
  Training: Flow matching OR simple MSE
  Output: z_lips (64 dim)

Lips Encoder (for training data):
  Input: Face crop (256x256)
  Network: ResNet-18 or ResNet-34 head
  Output: z_lips (64 dim)
  
  Training: Self-supervised on character videos
  - Reconstruct mouth region
  - Learn compact lip representation
```

### Implementation Difficulty Assessment

| Aspect | Difficulty | Notes |
|--------|------------|-------|
| Core architecture | 🟡 Medium | Standard components, need to design specifics |
| Training pipeline | 🟡 Medium | Standard PyTorch, losses well-defined |
| Lips encoder | 🟡 Medium | Can design ourselves, skip EmoPortraits |
| Audio encoder | 🟢 Easy | wav2vec or mel, both available |
| Flow matching | 🟡 Medium | Equations provided, libraries exist |
| VAE integration | 🟢 Easy | SDXL VAE on HuggingFace |
| Matching paper results | 🔴 Hard | Without exact details, may differ |

### Estimated Implementation Timeline

| Phase | Duration | Description |
|-------|----------|-------------|
| Architecture design | 1-2 days | Finalize network specs |
| Stage 1 implementation | 3-5 days | Visual editor + training |
| Stage 2 implementation | 2-3 days | Audio-to-pose + flow matching |
| Training pipeline | 2-3 days | Data loading, training loop |
| Initial training | 1-2 days | First character model |
| Tuning & iteration | 3-5 days | Optimize quality/speed |
| **Total** | **~2-3 weeks** | For working prototype |

### Key Insight: Project Direction Change

This implementation analysis suggests a potential **project direction change**:

**Original Plan:** Fixed-video PCA (requires per-video preprocessing)  
**Alternative:** Character-specific FlashLips (no per-video preprocessing)

If character-specific FlashLips works well:
- ❌ No need for per-video preprocessing pipeline (E1-E2)
- ❌ No need for PCA basis construction (E2)
- ✅ Train once per character, works on any new video
- ✅ More flexible for adding new actions/content

**Recommendation:** Research E0-4 (character-specific) should evaluate whether to pivot to FlashLips-style architecture or continue with PCA basis approach.

### Available Resources for Implementation

```python
# Pre-trained models available:
SDXL_VAE = "stabilityai/sdxl-vae"  # HuggingFace
WAV2VEC2 = "facebook/wav2vec2-base-960h"  # HuggingFace

# Libraries:
- diffusers (VAE, flow matching)
- transformers (wav2vec2)
- torchaudio (audio processing)
- torchvision (ResNet backbones)
```

### Follow-up from This Discussion

| Action | Ticket | Priority |
|--------|--------|----------|
| Research character-specific approach | `ticket_research_004_character_specific.md` (E0-4) | **High** |
| Implement simplified FlashLips | New ticket if E0-4 positive | High |
| Benchmark approaches | `ticket_eval_004_approach_comparison.md` (E5-4) | After implementation |
| Decide on project direction | Based on E0-4 findings | Critical |

### Related Tickets Created

This research directly led to the creation of:

1. **E0-4:** `ticket_research_004_character_specific.md`  
   Research character-specific generalization to enable no per-video preprocessing

2. **E5-4:** `ticket_eval_004_approach_comparison.md`  
   Benchmark to compare Fixed-Video PCA vs Character-Specific vs General approaches

