## Ticket: PCA vs Learned Latent Basis Comparison

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Planned

### Objective

Compare PCA-based reconstruction against a learned latent space (small autoencoder) to determine which provides better reconstruction quality for our specific videos.

### Background

Our plan uses PCA for mouth reconstruction, but modern approaches (like FlashLips) use learned latent spaces. Key tradeoffs:

| Approach | Training | Quality | Speed | Complexity |
|----------|----------|---------|-------|------------|
| PCA | None (fit only) | Good for linear | Very fast | Low |
| Tiny Autoencoder | ~1hr per video | Better for non-linear | Fast | Medium |
| VAE | ~2hr per video | Best quality | Moderate | High |

### Scope

1. **PCA Baseline Implementation**
   - Standard PCA on flattened mouth patches (LAB color space)
   - Test 16, 24, 32 components
   - Measure reconstruction error

2. **Tiny Autoencoder Implementation**
   
   ```python
   class MouthAutoencoder(nn.Module):
       """Minimal autoencoder for mouth reconstruction."""
       
       def __init__(self, latent_dim: int = 32):
           super().__init__()
           # Encoder: 128x128x3 → latent_dim
           self.encoder = nn.Sequential(
               nn.Conv2d(3, 32, 4, 2, 1),   # 64x64
               nn.ReLU(),
               nn.Conv2d(32, 64, 4, 2, 1),  # 32x32
               nn.ReLU(),
               nn.Conv2d(64, 128, 4, 2, 1), # 16x16
               nn.ReLU(),
               nn.Conv2d(128, 256, 4, 2, 1), # 8x8
               nn.ReLU(),
               nn.Flatten(),
               nn.Linear(256 * 8 * 8, latent_dim),
           )
           
           # Decoder: latent_dim → 128x128x3
           self.decoder = nn.Sequential(
               nn.Linear(latent_dim, 256 * 8 * 8),
               nn.Unflatten(1, (256, 8, 8)),
               nn.ConvTranspose2d(256, 128, 4, 2, 1), # 16x16
               nn.ReLU(),
               nn.ConvTranspose2d(128, 64, 4, 2, 1),  # 32x32
               nn.ReLU(),
               nn.ConvTranspose2d(64, 32, 4, 2, 1),   # 64x64
               nn.ReLU(),
               nn.ConvTranspose2d(32, 3, 4, 2, 1),    # 128x128
               nn.Sigmoid(),
           )
       
       def encode(self, x): return self.encoder(x)
       def decode(self, z): return self.decoder(z)
       def forward(self, x): return self.decode(self.encode(x))
   ```

3. **Training Protocol**
   - Train on extracted mouth patches from target video
   - Simple MSE loss
   - ~1000 epochs, batch size 32
   - Measure training time

4. **Comparison Metrics**
   
   | Metric | PCA-16 | PCA-24 | PCA-32 | AE-32 | AE-64 |
   |--------|--------|--------|--------|-------|-------|
   | Recon MSE | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
   | Recon PSNR | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
   | Recon SSIM | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
   | Encode time (ms) | ~0.1 | ~0.1 | ~0.1 | _TBD_ | _TBD_ |
   | Decode time (ms) | ~0.1 | ~0.1 | ~0.1 | _TBD_ | _TBD_ |
   | Training time | 0 | 0 | 0 | _TBD_ | _TBD_ |

5. **Visual Comparison**
   - Generate reconstruction videos for both methods
   - Identify artifacts specific to each approach
   - Evaluate on edge cases (wide open mouth, asymmetric expressions)

### Deliverables

All paths relative to `flash_lips/`:

- `scripts/research/basis_comparison/pca_baseline.py` — PCA implementation
- `scripts/research/basis_comparison/autoencoder.py` — Autoencoder implementation
- `scripts/research/basis_comparison/train_autoencoder.py` — Training script
- `scripts/research/basis_comparison/compare_methods.py` — Comparison script
- `scripts/research/basis_comparison_results.md` — Results documentation

### Acceptance Criteria

- [ ] PCA baseline implemented and measured
- [ ] Autoencoder trained on test video
- [ ] Reconstruction quality compared quantitatively
- [ ] Visual comparison completed
- [ ] Clear recommendation with rationale
- [ ] Decision integrated into E2 tickets

### Technical Notes

**When to Choose PCA:**
- Reconstruction quality is "good enough" (PSNR >30dB)
- Simplicity is valued over marginal quality gains
- Training time per video must be zero

**When to Choose Autoencoder:**
- PCA reconstruction has visible artifacts
- Non-linear mouth deformations are significant
- ~1hr training time per video is acceptable

**Hybrid Approach:**
If autoencoder is better but training time is a concern:
- Train one autoencoder on diverse mouth data
- Use as "universal" encoder for all videos
- May not be as good as video-specific, but saves time

### Dependencies

- scikit-learn for PCA
- PyTorch for autoencoder
- `ticket_basis_001_mouth_extraction.md` — Provides mouth patches

### References

- Active Appearance Models (AAM) — PCA approach
- FlashLips "latent-space editor" — learned approach
- `epic_flash_lips.md`

---

## Findings

<!-- Fill this section as research progresses -->

**Completed:** _Not yet_

### Summary

_To be filled after comparison_

### Decision

**Chosen method:** _TBD_

**Rationale:**
1. _TBD_

