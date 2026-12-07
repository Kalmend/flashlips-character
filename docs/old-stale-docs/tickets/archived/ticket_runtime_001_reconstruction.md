## Ticket: Linear Mouth Reconstruction from Coefficients

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Planned

### Objective

Implement the core reconstruction formula that converts PCA coefficients to mouth pixel values in **LAB color space**, then convert to RGB for compositing. This must be highly optimized as it runs every frame at inference time.

### Background

The reconstruction formula is:
```
M = μ + Σᵢ αᵢ · Bᵢ
```
Where:
- M is the reconstructed mouth (H×W×C)
- μ is the mean mouth
- αᵢ are the predicted coefficients
- Bᵢ are the PCA basis vectors

This is a simple matrix multiplication, but must be optimized for real-time use.

### Scope

1. **Core Reconstruction Function**
   - NumPy implementation for reference
   - PyTorch implementation for GPU acceleration
   - Batch reconstruction support
   
   ```python
   class MouthReconstructor:
       """Reconstruct mouth images from PCA coefficients."""
       
       def __init__(
           self,
           mean: Union[np.ndarray, torch.Tensor],
           basis: Union[np.ndarray, torch.Tensor],
           device: str = "cuda"
       ):
           """
           Args:
               mean: Shape (H, W, C) mean mouth
               basis: Shape (K, H, W, C) basis vectors
               device: Target device for computation
           """
           self.device = device
           
           # Convert to tensors and flatten for efficient matmul
           if isinstance(mean, np.ndarray):
               mean = torch.from_numpy(mean)
               basis = torch.from_numpy(basis)
           
           self.original_shape = mean.shape  # (H, W, C)
           H, W, C = self.original_shape
           
           # Flatten: (H, W, C) -> (H*W*C,)
           self.mean_flat = mean.flatten().to(device=device, dtype=torch.float32)
           
           # Flatten: (K, H, W, C) -> (K, H*W*C)
           K = basis.shape[0]
           self.basis_flat = basis.reshape(K, -1).to(device=device, dtype=torch.float32)
           
           self.n_coefficients = K
       
       def reconstruct(self, coefficients: torch.Tensor) -> torch.Tensor:
           """
           Reconstruct mouth from coefficients.
           
           Args:
               coefficients: Shape (K,) or (batch, K)
           
           Returns:
               mouth: Shape (H, W, C) or (batch, H, W, C)
           """
           coefficients = coefficients.to(self.device, dtype=torch.float32)
           
           is_batch = coefficients.dim() == 2
           if not is_batch:
               coefficients = coefficients.unsqueeze(0)
           
           # M = μ + α @ B
           # coefficients: (batch, K), basis_flat: (K, D) -> result: (batch, D)
           reconstructed_flat = self.mean_flat + coefficients @ self.basis_flat
           
           # Reshape back to image
           batch_size = reconstructed_flat.shape[0]
           H, W, C = self.original_shape
           reconstructed = reconstructed_flat.reshape(batch_size, H, W, C)
           
           if not is_batch:
               reconstructed = reconstructed.squeeze(0)
           
           return reconstructed
       
      def reconstruct_uint8(self, coefficients: torch.Tensor) -> np.ndarray:
          """Reconstruct LAB, convert to RGB uint8 for compositing."""
          mouth_lab_normalized = self.reconstruct(coefficients)
          return self._lab_normalized_to_rgb(mouth_lab_normalized)
      
      def _lab_normalized_to_rgb(self, mouth_lab: torch.Tensor) -> np.ndarray:
          """Convert normalized LAB tensor to RGB uint8."""
          mouth_np = mouth_lab.cpu().numpy()
          
          # Denormalize LAB: L [0,1]→[0,100], A/B [-1,1]→[0,255]
          mouth_np[..., 0] = mouth_np[..., 0] * 100.0
          mouth_np[..., 1] = mouth_np[..., 1] * 128.0 + 128.0
          mouth_np[..., 2] = mouth_np[..., 2] * 128.0 + 128.0
          mouth_np = np.clip(mouth_np, 0, 255).astype(np.uint8)
          
          # Convert LAB to RGB
          if mouth_np.ndim == 3:
              return cv2.cvtColor(mouth_np, cv2.COLOR_LAB2RGB)
          else:
              # Batch processing
              return np.stack([
                  cv2.cvtColor(m, cv2.COLOR_LAB2RGB) for m in mouth_np
              ])
   ```

2. **Optimized GPU Kernel (Optional)**
   - Fused operation if profiling shows benefit
   - Avoid unnecessary memory allocations
   
   ```python
   @torch.jit.script
   def reconstruct_fused(
       coefficients: torch.Tensor,
       mean_flat: torch.Tensor,
       basis_flat: torch.Tensor
   ) -> torch.Tensor:
       """JIT-compiled reconstruction for maximum speed."""
       return mean_flat + torch.matmul(coefficients, basis_flat)
   ```

3. **CPU Fallback**
   - NumPy implementation for CPU-only deployment
   - SIMD optimization via NumPy's BLAS
   
   ```python
   def reconstruct_numpy(
       coefficients: np.ndarray,
       mean_flat: np.ndarray,
       basis_flat: np.ndarray,
       original_shape: Tuple[int, int, int]
   ) -> np.ndarray:
       """CPU-optimized reconstruction using NumPy."""
       reconstructed_flat = mean_flat + coefficients @ basis_flat
       return reconstructed_flat.reshape(original_shape)
   ```

4. **Value Range Handling**
   - Clamp reconstructed values to valid range
   - Handle out-of-distribution coefficients gracefully
   
   ```python
   def safe_reconstruct(
       self, 
       coefficients: torch.Tensor,
       clamp_coefficients: bool = True,
       max_coefficient_magnitude: float = 5.0
   ) -> torch.Tensor:
       """Reconstruct with safety checks."""
       if clamp_coefficients:
           coefficients = torch.clamp(
               coefficients, 
               -max_coefficient_magnitude, 
               max_coefficient_magnitude
           )
       
       mouth = self.reconstruct(coefficients)
       
       # Clamp pixel values
       mouth = torch.clamp(mouth, 0.0, 1.0)
       
       return mouth
   ```

5. **Benchmarking**
   - Measure reconstruction time for various batch sizes
   - Compare CPU vs GPU performance
   - Report in standardized format
   
   ```python
   def benchmark_reconstruction(
       reconstructor: MouthReconstructor,
       n_iterations: int = 1000
   ) -> Dict[str, float]:
       """Benchmark reconstruction performance."""
       import time
       
       # Warmup
       for _ in range(10):
           dummy_coeffs = torch.randn(reconstructor.n_coefficients, device=reconstructor.device)
           _ = reconstructor.reconstruct(dummy_coeffs)
       
       # Synchronize GPU
       if reconstructor.device != "cpu":
           torch.cuda.synchronize()
       
       # Benchmark
       start = time.perf_counter()
       for _ in range(n_iterations):
           dummy_coeffs = torch.randn(reconstructor.n_coefficients, device=reconstructor.device)
           _ = reconstructor.reconstruct(dummy_coeffs)
       
       if reconstructor.device != "cpu":
           torch.cuda.synchronize()
       
       elapsed = time.perf_counter() - start
       
       return {
           'total_time_ms': elapsed * 1000,
           'per_frame_ms': (elapsed / n_iterations) * 1000,
           'fps': n_iterations / elapsed,
           'device': reconstructor.device,
       }
   ```

6. **Automated Tests** ⚠️ Required
   - `MouthReconstructor.reconstruct()`:
     - Output shape is correct
     - Zero coefficients yield mean mouth
     - Single coefficient yields mean + scaled basis vector
   - `reconstruct_uint8()`:
     - Output is uint8 in [0, 255]
   - Benchmark:
     - GPU achieves >1000 FPS
     - CPU achieves >100 FPS

### Out of Scope

- Mouth animation/interpolation
- Expression blending
- Multi-resolution reconstruction

### Deliverables

All paths relative to `flash_lips/` project folder:

- `scripts/runtime/reconstructor.py` — Core reconstruction module
- `scripts/runtime/benchmark.py` — Benchmarking utilities
- `scripts/tests/test_reconstruction.py` — Unit tests

### Acceptance Criteria

- [ ] Reconstruction time <1ms on GPU per frame
- [ ] Reconstruction time <10ms on CPU per frame
- [ ] Zero coefficients exactly reproduce mean mouth
- [ ] Batch reconstruction works correctly
- [ ] uint8 output for compositing
- [ ] Unit tests pass

### Technical Notes

**Memory Layout Optimization**
```python
# Ensure contiguous memory for fastest matmul
self.basis_flat = self.basis_flat.contiguous()
self.mean_flat = self.mean_flat.contiguous()
```

**Mixed Precision**
```python
# Use float16 on GPU for 2x speedup (if quality acceptable)
self.mean_flat = self.mean_flat.half()
self.basis_flat = self.basis_flat.half()
```

**Pre-computed Reconstruction (Alternative)**
```python
# For very few frames, pre-compute all reconstructions
# Not applicable for audio-driven, but useful for fixed animations
```

### Dependencies

- `ticket_basis_002_pca_construction.md` — Provides PCA basis
- PyTorch for GPU computation
- NumPy for CPU fallback

### References

- `epic_flash_lips.md`
- Linear algebra optimization resources

---

## Implementation Notes

<!-- Fill this section when complete -->

