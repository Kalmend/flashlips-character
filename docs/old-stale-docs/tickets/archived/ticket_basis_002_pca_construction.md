> ⚠️ **ARCHIVED** — 2026-01-09
> 
> This ticket was archived as part of the architectural decision to use **Character-Specific** 
> approach instead of **Fixed-Video PCA**. See `dev_doc/Design decisions/ADR-001_character_specific_vs_fixed_video_pca.md`
> 
> **Reason:** PCA basis construction is no longer needed. Character-specific approach uses
> learned VAE latent space (SDXL VAE + Small UNet) instead of explicit PCA decomposition.
> 
> **Resurrection conditions:** If character-specific approach fails to meet quality requirements.

---

## Ticket: PCA Basis Construction and Validation

**Parent Epic:** `epic_flash_lips.md`  
**Status:** 🗄️ Archived

### Objective

Compute a PCA basis from extracted mouth crops that captures the principal modes of mouth variation. This basis enables linear reconstruction of any mouth shape from a small set of coefficients.

### Background

PCA (Principal Component Analysis) finds the directions of maximum variance in the mouth shape space. For lip-sync, the primary variations are:
- Jaw opening (vertical)
- Lip spreading (horizontal)  
- Lip rounding
- Asymmetric movements

With 16-32 basis vectors, we can typically capture >95% of the variance.

### Scope

1. **PCA Computation**
   - Compute mean mouth (μ)
   - Compute covariance matrix
   - Extract top-K eigenvectors as basis
   - Store variance explained per component
   
   ```python
   class MouthPCABasis:
       def __init__(self, n_components: int = 24):
           self.n_components = n_components
           self.mean: Optional[np.ndarray] = None  # Shape: (H*W*C,)
           self.components: Optional[np.ndarray] = None  # Shape: (K, H*W*C)
           self.explained_variance_ratio: Optional[np.ndarray] = None
           self.original_shape: Optional[Tuple[int, int, int]] = None
       
       def fit(self, mouths_flat: np.ndarray) -> 'MouthPCABasis':
           """
           Fit PCA to flattened mouth data.
           
           Args:
               mouths_flat: Shape (N, H*W*C) normalized mouth data
           """
           from sklearn.decomposition import PCA
           
           pca = PCA(n_components=self.n_components)
           pca.fit(mouths_flat)
           
           self.mean = pca.mean_
           self.components = pca.components_
           self.explained_variance_ratio = pca.explained_variance_ratio_
           
           return self
       
       def project(self, mouth_flat: np.ndarray) -> np.ndarray:
           """Project mouth to coefficient space."""
           centered = mouth_flat - self.mean
           return centered @ self.components.T
       
       def reconstruct(self, coefficients: np.ndarray) -> np.ndarray:
           """Reconstruct mouth from coefficients."""
           return self.mean + coefficients @ self.components
   ```

2. **Basis Validation**
   - Compute reconstruction error statistics
   - Visualize top components
   - Verify variance coverage
   
   ```python
   def validate_basis(
       basis: MouthPCABasis, 
       mouths_flat: np.ndarray,
       target_variance: float = 0.95
   ) -> Dict[str, Any]:
       """Validate PCA basis quality."""
       
       # Check variance coverage
       cumulative_var = np.cumsum(basis.explained_variance_ratio)
       n_for_target = np.searchsorted(cumulative_var, target_variance) + 1
       
       # Compute reconstruction errors
       coeffs = basis.project(mouths_flat)
       reconstructed = basis.reconstruct(coeffs)
       mse = np.mean((mouths_flat - reconstructed) ** 2)
       
       # Per-pixel error map (useful for debugging)
       error_map = np.mean((mouths_flat - reconstructed) ** 2, axis=0)
       
       return {
           'total_variance_explained': cumulative_var[-1],
           'n_components_for_95': n_for_target,
           'reconstruction_mse': mse,
           'reconstruction_psnr': 10 * np.log10(1.0 / mse),
           'error_map': error_map.reshape(basis.original_shape),
       }
   ```

3. **Component Visualization**
   - Save mean mouth as image
   - Save each component as +/- deviation from mean
   - Create animation of component variations
   
   ```python
   def visualize_basis(
       basis: MouthPCABasis,
       output_dir: str,
       num_components: int = 8
   ) -> None:
       """Save visualization of PCA basis."""
       os.makedirs(output_dir, exist_ok=True)
       H, W, C = basis.original_shape
       
       # Save mean
       mean_img = (basis.mean.reshape(H, W, C) * 255).astype(np.uint8)
       cv2.imwrite(f"{output_dir}/mean.png", cv2.cvtColor(mean_img, cv2.COLOR_RGB2BGR))
       
       # Save components as ±3σ variations
       for i in range(min(num_components, basis.n_components)):
           component = basis.components[i].reshape(H, W, C)
           std = np.sqrt(basis.explained_variance_ratio[i])
           
           # Positive direction
           pos = np.clip(basis.mean.reshape(H, W, C) + 3 * std * component, 0, 1)
           pos_img = (pos * 255).astype(np.uint8)
           cv2.imwrite(f"{output_dir}/pc{i:02d}_pos.png", cv2.cvtColor(pos_img, cv2.COLOR_RGB2BGR))
           
           # Negative direction
           neg = np.clip(basis.mean.reshape(H, W, C) - 3 * std * component, 0, 1)
           neg_img = (neg * 255).astype(np.uint8)
           cv2.imwrite(f"{output_dir}/pc{i:02d}_neg.png", cv2.cvtColor(neg_img, cv2.COLOR_RGB2BGR))
   ```

4. **Incremental PCA for Large Videos**
   - Support videos too large to fit in RAM
   - Use sklearn's IncrementalPCA
   
   ```python
   def fit_incremental_pca(
       mouth_generator,
       n_components: int = 24,
       batch_size: int = 1000
   ) -> MouthPCABasis:
       """Fit PCA incrementally for large videos."""
       from sklearn.decomposition import IncrementalPCA
       
       ipca = IncrementalPCA(n_components=n_components, batch_size=batch_size)
       
       for batch in mouth_generator:
           ipca.partial_fit(batch)
       
       basis = MouthPCABasis(n_components=n_components)
       basis.mean = ipca.mean_
       basis.components = ipca.components_
       basis.explained_variance_ratio = ipca.explained_variance_ratio_
       
       return basis
   ```

5. **Automated Tests** ⚠️ Required
   - `MouthPCABasis.fit()`:
     - Mean is correct (matches np.mean)
     - Components are orthonormal
     - Variance explained sums to ≤1.0
   - `MouthPCABasis.project()` / `reconstruct()`:
     - Round-trip error is low
     - Shape preservation
   - `validate_basis()`:
     - Reports reasonable metrics

### Out of Scope

- Non-linear dimensionality reduction (autoencoders, UMAP)
- Adaptive basis size selection
- Per-phoneme basis sets

### Deliverables

All paths relative to `flash_lips/` project folder:

- `scripts/basis/pca_basis.py` — PCA computation and storage
- `scripts/basis/basis_validation.py` — Validation utilities
- `scripts/basis/basis_visualization.py` — Visualization tools
- `scripts/tests/test_pca_basis.py` — Unit tests
- CLI: `python -m scripts.basis.pca_basis --mouths <path> --output <path>`

### Acceptance Criteria

- [ ] PCA captures ≥95% variance with ≤32 components
- [ ] Reconstruction PSNR ≥30dB for typical mouths
- [ ] Components visualized and interpretable
- [ ] Works incrementally for videos >10,000 frames
- [ ] Basis saved/loaded correctly
- [ ] Unit tests pass

### Technical Notes

**Choosing Number of Components**
```python
# Start with 24 components, validate:
basis = MouthPCABasis(n_components=24)
basis.fit(mouths_flat)

# Check cumulative variance
cumvar = np.cumsum(basis.explained_variance_ratio)
print(f"Variance explained: {cumvar[-1]:.2%}")

# Adjust n_components if needed
# Target: ≥95% variance, ≤32 components
```

**Numerical Stability**
```python
# Center data before PCA (sklearn does this automatically)
# Use float64 for covariance computation if precision issues arise
mouths_centered = mouths_flat - mouths_flat.mean(axis=0)
```

**Storage Format**
```python
# Store as part of BlendshapeVideoAssets
assets.mouth_mean = basis.mean.reshape(H, W, C)
assets.mouth_basis = basis.components.reshape(-1, H, W, C)
assets.basis_variance_explained = basis.explained_variance_ratio
```

### Dependencies

- `ticket_basis_001_mouth_extraction.md` — Provides mouth data
- scikit-learn for PCA
- NumPy for linear algebra

### References

- [sklearn PCA documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
- Active Appearance Models (AAM) literature
- `epic_flash_lips.md`

---

## Implementation Notes

<!-- Fill this section when complete -->

