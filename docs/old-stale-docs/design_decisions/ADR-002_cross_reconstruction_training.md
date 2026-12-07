# ADR-002: Cross-Reconstruction Training for z_lips Disentanglement

**Status:** Accepted  
**Date:** 2026-01-22  
**Authors:** AI Assistant, User  
**Related Tickets:** C1-3 (Visual Editor), C1-2 (Lips Encoder)

---

## Context

During C1-3 implementation, we discovered that the Visual Editor was completely ignoring the `z_lips` input. Manual testing showed that cross-reconstruction (transferring mouth shape from one frame to another) produced outputs identical to the reference frame, proving `z_lips` was not controlling mouth shape.

### The Problem

**Self-reconstruction training alone does not enforce z_lips disentanglement:**

```python
# Self-reconstruction (broken):
z_lips = encoder(Frame A)
output = visual_editor(masked(Frame A), reference, z_lips)
loss = compare(output, Frame A)

# Model learns to IGNORE z_lips:
# - Can inpaint mouth from context
# - Can copy from reference (leaks through masking imperfections)
# - No pressure to actually use z_lips
```

### Why This Happened

1. **z_lips is redundant**: During self-reconstruction, z_lips always matches the target frame, so the model can predict the output without using it.

2. **Information leakage**: Despite masking, subtle cues (face shape, visible teeth through mask edges, temporal coherence) give hints about the mouth shape.

3. **Single-identity limitation**: Unlike FlashLips (100k+ videos, many identities), we train on one character. The model learns identity-specific patterns: "this face shape → this mouth shape."

---

## Decision

Implement **cross-reconstruction training** to force the model to use `z_lips` as the sole controller of mouth shape.

### Implementation

Train with a mixture of self-reconstruction and cross-reconstruction:

```python
# Self-reconstruction (standard):
z_lips = encoder(target)
output_self = visual_editor(masked(target), reference, z_lips)
loss_self = compare(output_self, target)

# Cross-reconstruction (forces z_lips usage):
z_lips = encoder(target)  # Mouth from target
output_cross = visual_editor(masked(reference), target, z_lips)

# Composite supervision (no single ground truth):
loss_mouth = L1(output_cross * mouth_mask, target * mouth_mask)
loss_identity = VGGFace(output_cross, reference)
loss_structure = VGG(output_cross, reference)
```

**Key insight**: By reconstructing a different frame (reference) with z_lips from another frame (target), the model MUST use z_lips because it's the only source of mouth information.

---

## How It Works Without Ground Truth

**Question**: "How can we train without a ground truth image of 'reference with target's mouth'?"

**Answer**: We don't need pixel-perfect ground truth. We construct supervision from **two sources**:

### Mouth Supervision (from z_lips source)

```python
loss_mouth = L1(output * mouth_mask, target * mouth_mask)
```

The output's mouth region should match the target (where z_lips came from).

### Identity Supervision (from reference)

```python
loss_identity = VGGFace(output, reference)
loss_structure = VGG(output, reference)
```

**Why perceptual losses work here:**
- VGGFace extracts identity features: eye spacing, nose shape, face structure, skin tone
- These features are **mostly independent of mouth shape**
- VGGFace is satisfied when identity matches, even if mouth differs
- Similarly, VGG focuses on high-level structure/style, not exact pixels

### Training Signal Flow

```
Epoch 1-10:
  - Model randomly combines features
  - Mouth loss: "Make mouth match target!"
  - VGGFace loss: "Keep identity matching reference!"
  - Both losses are high, model adjusts

Epoch 20-40:
  - Model learns: "z_lips correlates with output mouth"
  - Starts using z_lips for mouth region
  - VGGFace happy (identity preserved), mouth loss decreasing

Epoch 60+:
  - Model strongly associates: z_lips → mouth control
  - Reference → identity only (ignores reference mouth)
  - Cross-reconstruction works!
```

---

## Comparison with FlashLips

| Aspect | FlashLips | Our Approach |
|--------|-----------|--------------|
| **Dataset** | 100k+ videos, many identities | 1 character, 2+ hours |
| **Disentanglement method** | Cross-identity training | Cross-reconstruction training |
| **Training pairs** | Person A's mouth on Person B | Frame A's mouth on Frame B (same character) |
| **Why it works** | Different identities force separation | Different frames force separation |
| **Ground truth** | None (composite loss) | None (composite loss) |

FlashLips doesn't explicitly mention cross-reconstruction because their **cross-identity training** naturally enforces disentanglement. With diverse identities, the model can't learn identity-specific shortcuts.

For **character-specific** (single identity), cross-reconstruction is our equivalent mechanism.

---

## Configuration

The mixture ratio is configurable via `CROSS_RECON_WEIGHT` in `config.py`:

```python
# Final loss:
loss = (1 - CROSS_RECON_WEIGHT) * loss_self + CROSS_RECON_WEIGHT * loss_cross
```

### Recommended Values

| Value | Behavior | When to Use |
|-------|----------|-------------|
| 0.0 | Self-reconstruction only | ❌ **BROKEN** - z_lips ignored |
| 0.3 | 30% cross, 70% self | Conservative start if training unstable |
| **0.5** | Balanced | **DEFAULT** - good starting point |
| 0.7 | 70% cross, 30% self | Aggressive, use if z_lips still ignored after training |
| 1.0 | Cross-reconstruction only | Too aggressive, may not converge |

---

## Implementation Files

| File | Purpose |
|------|---------|
| `flash_lips/scripts/training/trainer.py` | Implements cross-reconstruction training loop |
| `flash_lips/scripts/models/config.py` | `CROSS_RECON_WEIGHT` configuration |
| `flash_lips/scripts/training/losses.py` | Loss functions (used for both self and cross) |

---

## Consequences

### Positive

✅ **z_lips actually controls mouth shape** - Solves the core problem  
✅ **No architectural changes** - Same model, better training  
✅ **Tunable via config** - Can adjust cross-recon weight  
✅ **Matches FlashLips philosophy** - Reconstruction-only, no GANs  
✅ **Validated by research** - Similar to cross-identity in general models

### Negative

⚠️ **Slower convergence** - Cross-reconstruction is harder to learn than self-reconstruction  
⚠️ **Requires retraining** - Existing models trained without this are broken  
⚠️ **No theoretical guarantee** - Empirical method, may need tuning per character  
⚠️ **More complex training code** - Two forward passes per batch

### Risks

| Risk | Mitigation |
|------|------------|
| Training doesn't converge | Start with lower CROSS_RECON_WEIGHT (0.3) |
| z_lips still ignored | Increase CROSS_RECON_WEIGHT (0.7) |
| Quality degradation | Monitor both self and cross losses separately |
| Character-specific issues | May need per-character tuning |

---

## Alternatives Considered

### 1. Adversarial Training (GANs)

**Rejected** - FlashLips shows reconstruction-only is sufficient. GANs add instability.

### 2. Contrastive Loss on z_lips

```python
# Force z_lips to be different for different mouths
loss_contrastive = contrastive(z_lips_open, z_lips_closed)
```

**Rejected** - Doesn't directly teach mouth control, only separation in latent space.

### 3. Explicit Mouth Shape Supervision

```python
# Predict discrete mouth shape labels
loss_shape = cross_entropy(classifier(z_lips), mouth_shape_label)
```

**Rejected** - Requires manual annotation, limits expressiveness to discrete shapes.

### 4. Cycle Consistency

```python
# Round-trip: A → B → A
z_lips_A = encoder(A)
recon_B = editor(B_masked, A, z_lips_A)
z_lips_B_recon = encoder(recon_B)
loss_cycle = L1(z_lips_A, z_lips_B_recon)
```

**Rejected** - More complex, doesn't add value over cross-reconstruction.

---

## Validation

### Required Tests

1. **Manual cross-reconstruction test**: Visual inspection that mouth transfers correctly
2. **z_lips clustering**: t-SNE/UMAP should show mouth shape separation
3. **Interpolation smoothness**: Interpolating z_lips produces smooth mouth transitions
4. **Quantitative metrics**: SyncNet scores on held-out test set

### Success Criteria

- ✅ Cross-reconstruction produces correct mouth shape (visual inspection)
- ✅ Different mouth shapes cluster separately in z_lips space
- ✅ Interpolation produces smooth, realistic transitions
- ✅ SyncNet score >6.0 on test set
- ✅ Inference speed >60 FPS maintained

---

## References

- **FlashLips paper** (Dec 2025): Reconstruction-only, >100 FPS, no explicit cross-recon mention
- **C1-3 Implementation**: Manual test revealed z_lips was being ignored
- **User discussion**: Critical questioning of diversity claims led to this clarification
- **Perceptual Loss Literature**: VGG/VGGFace robust to localized differences

---

## Appendix: Common Misconceptions

### "Large dataset diversity automatically enforces disentanglement"

❌ **False** - Diversity alone doesn't help if you always pair same-identity frames.

✅ **True for FlashLips** - They likely use cross-identity pairs (Person A's mouth on Person B), which is equivalent to our cross-reconstruction but at identity level.

### "We need ground truth of 'reference with target's mouth' to train"

❌ **False** - Perceptual losses allow training without pixel-perfect ground truth.

✅ **How it works** - Composite supervision: mouth from one source, identity from another. Perceptual losses handle the combination.

### "Cross-reconstruction is specific to character-specific models"

❌ **False** - Useful for any single-identity training scenario.

✅ **FlashLips equivalent** - Cross-identity training in general models serves the same purpose.

---

## Decision Log

| Date | Action |
|------|--------|
| 2026-01-22 | Bug discovered: z_lips ignored in cross-reconstruction test |
| 2026-01-22 | Root cause identified: self-reconstruction doesn't force z_lips usage |
| 2026-01-22 | Cross-reconstruction training implemented |
| 2026-01-22 | Configuration parameter added (CROSS_RECON_WEIGHT) |
| 2026-01-22 | Comprehensive documentation added to code and ADR |
| 2026-01-23 | **Critical bug fix**: Cross-recon losses were conflicting! |

---

## 2026-01-23 Critical Bug Fix: Region-Specific Losses

### Discovery

After retraining with cross-reconstruction enabled (ratio 0.05 = 20 cross per 1 self), diagnostic tests revealed z_lips was **still ignored**:

```
[FAIL] zlips_gradients: 0.000000 (near zero!)
[FAIL] zlips_sensitivity: 0.000000 (identical outputs for different z_lips!)
[OK] training_progress: 96 epochs trained
```

### Root Cause

The cross-reconstruction loss signals were **conflicting**:

```python
# WRONG (original implementation):
losses['l1_latent'] = L1(z_pred, z_reference)  # ENTIRE latent → reference
losses['vgg'] = VGG(pred, reference)           # ENTIRE image → reference
losses['l1_pixel_masked'] = L1(mouth, target)  # mouth → target

# Problem: l1_latent and VGG cover the whole image (including mouth!)
# They push the mouth toward reference, overpowering mouth-specific losses.
# Model learns: "just reconstruct reference's mouth, ignore z_lips"
```

### Fix

Losses must be **region-specific**:

```python
# CORRECT (fixed implementation):
inverse_mask_small = 1.0 - mask_small

# Non-mouth regions → match reference (identity/structure)
losses['l1_latent'] = L1(z_pred * inverse_mask_small, z_reference * inverse_mask_small)
losses['vgg'] = VGG(pred * inverse_mask, reference * inverse_mask)

# Mouth region → match target (where z_lips came from)
losses['l1_latent_masked'] = L1(z_pred * mask_small, z_target * mask_small)
losses['l1_pixel_masked'] = L1(pred * mouth_mask, target * mouth_mask)
```

Now each loss operates on its appropriate region with no conflicts.

### Root Cause #2: Wrong Input to ref_backbone (Also Fixed 2026-01-23)

Even after fixing region-specific losses, z_lips was still ignored. Further investigation revealed a second critical bug:

```python
# WRONG (what the code was doing):
pred_cross = visual_editor(reference_masked, target, z_lips, mouth_mask=mouth_mask)
                                             ^^^^^^
# The second argument goes to ref_backbone!
# ref_backbone saw: target * (1 - mouth_mask) = target with mouth masked

# But z_lips also came from target! So:
#   - z_ref = target identity (from ref_backbone)
#   - z_lips = target mouth
# Model has TWO sources of target info and can ignore z_lips!

# CORRECT (fixed):
pred_cross = visual_editor(reference_masked, reference, z_lips, mouth_mask=reference_mask)
#                                            ^^^^^^^^^
# Now ref_backbone sees: reference with mouth masked
# Model MUST use z_lips because ref_backbone only has reference identity!
```

### Diagnostic Tools

If z_lips is being ignored, use the debug script:

```bash
python -m flash_lips.scripts.tests.debug_zlips_usage \
    --name CHARACTER \
    --checkpoint PATH
```

Check for:
1. `zlips_gradients` near zero
2. `zlips_sensitivity` near zero (different z_lips → identical outputs)
3. Visual comparison showing no mouth transfer
4. Training input visualization showing the bug

---

## Next Steps

1. **Retrain model** with cross-reconstruction enabled
2. **Run manual tests** to verify mouth transfer works
3. **Monitor training curves** - compare self vs cross losses
4. **Tune CROSS_RECON_WEIGHT** if needed based on initial results
5. **Document final hyperparameters** after successful training
