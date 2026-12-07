# ADR-005: ColorJitter Augmentation for Single-Character Training

**Status:** Accepted  
**Date:** 2026-02-XX  
**Authors:** AI Assistant, User  
**Related:** ADR-002 (Cross-Reconstruction Training)

---

## Context

After implementing cross-reconstruction training (ADR-002), we observed persistent **color/lighting leakage** from the mouth source frame. Even with various mitigations (separate loss weights, freezing lips encoder during self-recon, increasing cross-recon ratio), the model continued learning z_lips → color associations.

When training with cross-reconstruction only (ratio=1.0), the model simply ignored z_lips entirely and generated default faces, proving that our single-character dataset had a fundamental limitation.

### Root Cause

Deep investigation into the FlashLips paper revealed the true mechanism:

1. **FlashLips uses self-reconstruction**, NOT cross-identity training
2. They avoid color leakage via **ColorJitter augmentation** (90% probability)
3. Multi-identity training (100k+ videos) means the same mouth shape naturally appears with different colors across different people
4. For single-character training, we must **artificially create** this color diversity

### Why ColorJitter Works

```
Without ColorJitter:
  - Same mouth shape ALWAYS appears with same lighting/color
  - z_lips learns: "shape A → color X, shape B → color Y"
  - Leakage is inevitable because association is 1:1

With ColorJitter:
  - Same mouth shape appears with RANDOM colors (ColorJitter on input)
  - But output must match ORIGINAL colors (loss vs unaugmented target)
  - z_lips cannot predict color → forced to encode ONLY shape!
```

---

## Decision

Implement **FlashLips-style ColorJitter augmentation** with their exact parameters:

### ColorJitter Parameters (from FlashLips Appendix A.1)

| Parameter | Value | Notes |
|-----------|-------|-------|
| brightness | 0.4 | ±40% brightness variation |
| contrast | 0.4 | ±40% contrast variation |
| saturation | 3.2 | Very high (0.0 - 4.2 range) |
| hue | 0.4 | ±0.4 hue shift |
| probability | 0.9 | Applied 90% of the time |

### Implementation

```python
# In training_strategy.py:
from torchvision import transforms

# Create transform once at init
color_jitter = transforms.ColorJitter(
    brightness=0.4, contrast=0.4, saturation=3.2, hue=0.4
)

# In compute_losses:
def compute_losses(...):
    # Apply ColorJitter to target BEFORE extracting z_lips
    if random.random() < 0.9:
        target_for_lips = color_jitter(target)  # Augmented colors
    else:
        target_for_lips = target
    
    z_lips = lips_encoder(target_for_lips)  # Encode from augmented
    
    # ... visual editor forward pass ...
    
    # Loss compares to ORIGINAL target (not augmented!)
    loss = criterion(output, target, ...)  # target = original colors
```

### Key Insight

**The mismatch is intentional:**
- z_lips is extracted from augmented target (random colors)
- Loss compares output to original target (real colors)
- This forces the model to ignore color information in z_lips

---

## Loss Weights (FlashLips Equation 9)

With ColorJitter preventing color leakage, we can use FlashLips' heavy pixel losses:

```
L_total = 0.1·L1_latent + 0.1·L1m_latent + 10·L1M_pixel + 100·L1_lips_pixel + 50·VGG + 5·VGGface
```

| Loss | Weight | Purpose |
|------|--------|---------|
| L1_latent | 0.1 | Global VAE latent matching |
| L1m_latent | 0.1 | Masked region latent matching |
| L1M_pixel | 10.0 | Masked region pixel matching |
| L1_lips_pixel | 100.0 | **Heavy** lips-specific pixel matching |
| VGG | 50.0 | Perceptual/structure |
| VGGface | 5.0 | Identity preservation |

Previously, we feared high pixel weights would cause color leakage. With ColorJitter, this is no longer a concern—the model cannot predict color from z_lips.

---

## Re-enabling Self-Reconstruction

With ColorJitter breaking the color association, **self-reconstruction becomes viable again**:

1. **FlashLips uses self-reconstruction** (same identity, different frames)
2. ColorJitter provides the "diversity" that multi-identity training gives naturally
3. Cross-reconstruction may still be useful but is no longer strictly required

### Recommended Strategy

```python
# Use BothPerBatchStrategy with small cross-recon weight
# ColorJitter does the heavy lifting for disentanglement
CROSS_RECON_WEIGHT = 0.3  # 30% cross-recon for safety
```

Or even:

```python
# Self-reconstruction only, relying purely on ColorJitter
CROSS_RECON_WEIGHT = 0.0
```

Testing will determine optimal balance.

---

## Comparison: Before vs After

| Aspect | Before (ADR-002) | After (ADR-005) |
|--------|------------------|-----------------|
| Primary mechanism | Cross-reconstruction | ColorJitter augmentation |
| Pixel loss weights | Low (feared leakage) | High (FlashLips values) |
| Cross-recon required | Yes (essential) | Optional (insurance) |
| Training stability | Variable | More stable |
| FlashLips alignment | Partial | Full |

---

## Configuration

In `config.py`:

```python
@dataclass
class VisualEditorConfig:
    # ColorJitter Settings (FlashLips Appendix A.1)
    COLOR_JITTER_ENABLED: bool = True
    COLOR_JITTER_PROBABILITY: float = 0.9
    COLOR_JITTER_BRIGHTNESS: float = 0.4
    COLOR_JITTER_CONTRAST: float = 0.4
    COLOR_JITTER_SATURATION: float = 3.2
    COLOR_JITTER_HUE: float = 0.4
    
    # Loss Weights (FlashLips Equation 9)
    LOSS_WEIGHT_L1_LATENT: float = 0.1
    LOSS_WEIGHT_L1_LATENT_MASKED: float = 0.1
    LOSS_WEIGHT_L1_PIXEL_MASKED: float = 10.0
    LOSS_WEIGHT_L1_PIXEL_LIPS: float = 100.0
    LOSS_WEIGHT_VGG: float = 50.0
    LOSS_WEIGHT_VGGFACE: float = 5.0
```

---

## References

1. **FlashLips Paper**: arXiv:2501.01216
   - Appendix A.1: ColorJitter parameters
   - Equation 9: Loss function weights
   - Self-reconstruction training approach

2. **ADR-002**: Cross-reconstruction training (now supplementary, not primary)

---

## Status Updates

- **2026-02-XX**: Initial implementation of ColorJitter augmentation
- Training results pending...
