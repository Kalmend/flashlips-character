## Ticket: Dual-Mask System for Visual Editor Training

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Future Enhancement  
**Priority:** Medium — Quality improvement, not required for MVP  
**Depends On:** C1-3 (Visual Editor) ✅ Complete  
**Type:** Enhancement

### Objective

Implement a dual-mask system for Visual Editor training that separates the mouth region mask from a tighter lips-only mask, following the FlashLips paper approach. This allows higher loss weight on the most visually important region (lips) while maintaining context reconstruction for the broader mouth area.

### Background

FlashLips uses two distinct masks during training:

1. **Mouth mask (broad)** — L1M_pix loss (weight: 10)
   - Covers entire mouth area (lips + surrounding region)
   - Ensures general mouth context reconstruction

2. **Lips mask (tight)** — L1lips_pix loss (weight: 100)
   - Covers ONLY the lip contours
   - 10× higher weight for precision on lips
   - Applied only if valid and area > threshold τ_lips

**Current implementation:** Uses single `mouth_mask` for both losses, missing the focused precision on lips.

### Benefits

| Benefit | Impact |
|---------|--------|
| **Sharper lip detail** | High-weight loss prevents blurry lips |
| **Hierarchical reconstruction** | Broad context + tight precision |
| **Better visual quality** | Lips are most scrutinized in lip-sync |
| **Graceful degradation** | Falls back to mouth-only if lips mask invalid |

### Implementation

#### 1. Extend MaskGenerator

```python
# scripts/training/mask_generator.py

class MaskGenerator:
    def create_lips_mask(self, frame_idx: int) -> torch.Tensor:
        """
        Create tight lips-only mask (inner lip contours).
        
        Returns:
            mask: Binary mask (1, H, W) where 1=lips region only
        """
        if self.landmarks is not None and frame_idx < len(self.landmarks):
            return self._create_landmark_lips_mask(frame_idx)
        else:
            return self._create_ellipse_lips_mask()
    
    def _create_landmark_lips_mask(self, frame_idx: int) -> torch.Tensor:
        """
        Create lips mask from inner lip contour landmarks.
        
        Uses only inner lip landmarks (smaller subset of MOUTH_ALL_START:MOUTH_ALL_END)
        with minimal dilation for tight fit.
        """
        landmarks = self.landmarks[frame_idx]
        
        # Extract inner lip contours (indices TBD from InsightFace 106-point format)
        # Inner upper lip: ~indices 52-57
        # Inner lower lip: ~indices 64-69
        inner_lip_landmarks = landmarks[52:70]  # Adjust based on format
        
        mask = np.zeros(self.image_size, dtype=np.float32)
        hull = cv2.convexHull(inner_lip_landmarks.astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1.0)
        
        # Minimal dilation (1-2 iterations vs 3 for mouth)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)
        
        return torch.from_numpy(mask).unsqueeze(0)
    
    def _create_ellipse_lips_mask(self) -> torch.Tensor:
        """
        Create fallback ellipse lips mask (smaller than mouth ellipse).
        """
        mask = np.zeros(self.image_size, dtype=np.float32)
        
        center = (128, 180)  # Same as mouth
        axes = (30, 15)  # Smaller: ~60% of mouth ellipse size
        
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
        return torch.from_numpy(mask).unsqueeze(0)
```

#### 2. Update CharacterDataset

```python
# scripts/training/train_stage1.py

def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
    # ... existing code ...
    
    # Create mouth mask (broad)
    mouth_mask = self.mask_generator.create_mouth_mask(frame_idx)
    
    # Create lips mask (tight)
    lips_mask = self.mask_generator.create_lips_mask(frame_idx)
    
    # Validate lips mask area
    lips_area = lips_mask.sum()
    min_area = PIPELINE_CONFIG.MIN_LIPS_MASK_AREA  # e.g., 200 pixels
    
    # Only use lips mask if valid
    if lips_area < min_area:
        lips_mask = None
    
    return {
        'target': target,
        'target_masked': target_masked,
        'reference': reference,
        'mouth_mask': mouth_mask,
        'lips_mask': lips_mask,  # New
        'frame_idx': frame_idx,
    }
```

#### 3. Update VisualEditorLoss

```python
# scripts/training/losses.py

def forward(
    self,
    pred: torch.Tensor,
    target: torch.Tensor,
    z_pred: torch.Tensor,
    z_target: torch.Tensor,
    mouth_mask: torch.Tensor,
    lips_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    ...
    Args:
        lips_mask: Optional tighter lips mask (B, 1, H, W). 
                   If None, uses mouth_mask for lips loss.
    """
    losses = {}
    
    # ... existing losses ...
    
    # L1 on masked pixel region (broad)
    losses['l1_pixel_masked'] = (
        F.l1_loss(pred * mouth_mask, target * mouth_mask) * 10
    )
    
    # L1 on lips region (tight, high weight)
    if lips_mask is not None:
        losses['l1_pixel_lips'] = (
            F.l1_loss(pred * lips_mask, target * lips_mask) * 100
        )
    else:
        # Fallback: use mouth mask if lips mask unavailable
        losses['l1_pixel_lips'] = (
            F.l1_loss(pred * mouth_mask, target * mouth_mask) * 100
        )
    
    # ... rest of losses ...
```

#### 4. Update Configuration

```python
# scripts/data/config.py

@dataclass(frozen=True)
class PipelineConfig:
    # ... existing config ...
    
    # Lips mask generation (tighter than mouth mask)
    LIPS_INNER_START: int = 52  # Inner lip contour start
    LIPS_INNER_END: int = 70    # Inner lip contour end
    LIPS_MASK_DILATION_KERNEL: int = 3   # Smaller kernel
    LIPS_MASK_DILATION_ITERATIONS: int = 1  # Minimal dilation
    MIN_LIPS_MASK_AREA: int = 200  # Minimum valid lips mask area (pixels)
    
    # Ellipse fallback for lips (smaller than mouth)
    ELLIPSE_LIPS_WIDTH_RADIUS: int = 30   # 60px total width (vs 100 for mouth)
    ELLIPSE_LIPS_HEIGHT_RADIUS: int = 15  # 30px total height (vs 60 for mouth)
```

### Acceptance Criteria

- [ ] `MaskGenerator` creates valid lips masks (tight around lip contours)
- [ ] Lips mask is ~40-60% area of mouth mask
- [ ] Loss applies lips mask when available, falls back to mouth mask otherwise
- [ ] Area thresholding prevents invalid lips masks from breaking training
- [ ] Visual inspection: lips mask covers lips only, no surrounding skin

### Testing Requirements

#### Automated Tests

**Unit Tests:**
- `test_lips_mask_smaller_than_mouth` — Verify lips mask area < mouth mask area
- `test_lips_mask_area_threshold` — Invalid masks rejected correctly
- `test_lips_mask_fallback` — Loss uses mouth_mask when lips_mask is None

**Integration Tests:**
- `test_dual_mask_training_step` — Training step with both masks completes
- `test_lips_mask_gradients` — Gradients flow correctly with dual masks

#### Manual Testing

- [ ] Visualize lips mask vs mouth mask for 10 sample frames
- [ ] Verify lips mask covers lip contours tightly
- [ ] Check edge cases: wide open mouth, closed mouth, smile
- [ ] Compare reconstruction quality with/without dual masks

### Expected Impact

| Metric | Before | After (Expected) |
|--------|--------|------------------|
| Lip sharpness | Baseline | +10-20% PSNR in lip region |
| Training loss | Baseline | Similar (rebalanced) |
| Training time | Baseline | +0-5% (minimal overhead) |

### File Locations

```
flash_lips/
├── scripts/
│   ├── training/
│   │   └── mask_generator.py       # Add create_lips_mask()
│   ├── data/
│   │   └── config.py               # Add lips mask config
│   └── tests/
│       └── test_mask_generator.py  # Add lips mask tests
```

### References

- FlashLips paper (Section 3.2): "L1lips_pix loss applied only when valid lips mask exists and area > τ_lips"
- FlashLips alignment review: `dev_doc/research/flashlips_alignment_review.md` (lines 30-31, 61-65)
- Current mask generator: `scripts/training/mask_generator.py`

### Notes

- This is a **quality enhancement**, not required for MVP
- Implement after end-to-end pipeline is working
- Expected effort: ~4-6 hours (implementation + testing)
- Low risk: Falls back to current behavior if lips mask invalid

---

**Status Log:**

- **2026-01-22:** Ticket created — Deferred to post-MVP
