## Ticket: Warp, Blend, and Composite into Frame

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Planned

### Objective

Implement the final compositing step that takes a reconstructed mouth, warps it back to the original frame coordinates, and blends it seamlessly into the video frame.

### Background

The reconstructed mouth is in canonical space (aligned, cropped). To produce the final output:
1. Warp mouth back to original frame coordinates using inverse affine
2. Blend with surrounding pixels to avoid seams
3. Handle edge cases (face at frame edge, partial occlusion)

### Scope

1. **Inverse Warp to Original Space**
   - Apply inverse affine transform from precomputed data
   - Use bilinear interpolation for quality
   
   ```python
   class MouthCompositor:
       """Composite reconstructed mouth into original video frame."""
       
       def __init__(self, roi_config: MouthROIConfig, canonical_resolution: int = 256):
           self.roi_config = roi_config
           self.canonical_resolution = canonical_resolution
       
       def warp_mouth_to_frame(
           self,
           mouth: np.ndarray,  # Shape (H_roi, W_roi, C), e.g., (128, 128, 3)
           inverse_affine: np.ndarray,  # Shape (2, 3)
           frame_shape: Tuple[int, int]  # (H_frame, W_frame)
       ) -> Tuple[np.ndarray, np.ndarray]:
           """
           Warp mouth from ROI space to frame coordinates.
           
           Returns:
               warped_mouth: Shape (H_frame, W_frame, C)
               valid_mask: Shape (H_frame, W_frame) - where mouth pixels are valid
           """
           H_frame, W_frame = frame_shape
           
           # First, place mouth in canonical face space
           canonical_face = np.zeros((self.canonical_resolution, self.canonical_resolution, 3), dtype=mouth.dtype)
           x1, y1, x2, y2 = self.roi_config.get_crop_box(self.canonical_resolution)
           
           # Resize mouth to canonical ROI size if needed
           roi_h, roi_w = y2 - y1, x2 - x1
           if mouth.shape[:2] != (roi_h, roi_w):
               mouth_resized = cv2.resize(mouth, (roi_w, roi_h))
           else:
               mouth_resized = mouth
           
           canonical_face[y1:y2, x1:x2] = mouth_resized
           
           # Create mask for mouth region
           canonical_mask = np.zeros((self.canonical_resolution, self.canonical_resolution), dtype=np.float32)
           canonical_mask[y1:y2, x1:x2] = 1.0
           
           # Apply inverse affine to warp back to frame space
           warped_mouth = cv2.warpAffine(
               canonical_face, 
               inverse_affine, 
               (W_frame, H_frame),
               flags=cv2.INTER_LINEAR,
               borderMode=cv2.BORDER_CONSTANT,
               borderValue=(0, 0, 0)
           )
           
           warped_mask = cv2.warpAffine(
               canonical_mask,
               inverse_affine,
               (W_frame, H_frame),
               flags=cv2.INTER_LINEAR,
               borderMode=cv2.BORDER_CONSTANT,
               borderValue=0
           )
           
           return warped_mouth, warped_mask
   ```

2. **Seamless Blending**
   - Poisson blending for best quality
   - Feathered alpha blending as fast fallback
   - Configurable blend mode
   
   ```python
   def blend_mouth_into_frame(
       self,
       original_frame: np.ndarray,  # (H, W, C) uint8
       warped_mouth: np.ndarray,    # (H, W, C) uint8
       warped_mask: np.ndarray,     # (H, W) float32 in [0, 1]
       blend_mode: str = "alpha"    # "alpha", "poisson", "feather"
   ) -> np.ndarray:
       """
       Blend reconstructed mouth into original frame.
       
       Args:
           original_frame: Original video frame
           warped_mouth: Mouth warped to frame coordinates
           warped_mask: Mask indicating mouth region
           blend_mode: Blending algorithm to use
       
       Returns:
           composited: Final frame with mouth replaced
       """
       if blend_mode == "alpha":
           return self._alpha_blend(original_frame, warped_mouth, warped_mask)
       elif blend_mode == "poisson":
           return self._poisson_blend(original_frame, warped_mouth, warped_mask)
       elif blend_mode == "feather":
           return self._feathered_blend(original_frame, warped_mouth, warped_mask)
       else:
           raise ValueError(f"Unknown blend mode: {blend_mode}")
   
   def _alpha_blend(
       self,
       background: np.ndarray,
       foreground: np.ndarray,
       mask: np.ndarray
   ) -> np.ndarray:
       """Simple alpha blending - fastest."""
       mask_3ch = mask[:, :, np.newaxis]
       blended = (foreground * mask_3ch + background * (1 - mask_3ch)).astype(np.uint8)
       return blended
   
   def _feathered_blend(
       self,
       background: np.ndarray,
       foreground: np.ndarray,
       mask: np.ndarray,
       feather_radius: int = 5
   ) -> np.ndarray:
       """Alpha blend with feathered (blurred) mask edges."""
       # Blur the mask to create soft edges
       feathered_mask = cv2.GaussianBlur(mask, (feather_radius*2+1, feather_radius*2+1), 0)
       return self._alpha_blend(background, foreground, feathered_mask)
   
   def _poisson_blend(
       self,
       background: np.ndarray,
       foreground: np.ndarray,
       mask: np.ndarray
   ) -> np.ndarray:
       """Poisson seamless cloning - best quality, slower."""
       # Find center of mask
       mask_binary = (mask > 0.5).astype(np.uint8) * 255
       
       # Find centroid
       moments = cv2.moments(mask_binary)
       if moments['m00'] == 0:
           return background  # No valid mask region
       
       cx = int(moments['m10'] / moments['m00'])
       cy = int(moments['m01'] / moments['m00'])
       
       # Seamless clone
       try:
           blended = cv2.seamlessClone(
               foreground, background, mask_binary, (cx, cy), cv2.NORMAL_CLONE
           )
           return blended
       except cv2.error:
           # Fallback if seamless clone fails (e.g., mask at edge)
           return self._feathered_blend(background, foreground, mask)
   ```

3. **Full Compositing Pipeline**
   - Combine reconstruction, warp, and blend
   - Handle missing face frames
   
   ```python
   def composite_frame(
       self,
       original_frame: np.ndarray,
       reconstructed_mouth: np.ndarray,
       face_data: FrameFaceData,
       blend_mode: str = "feather"
   ) -> np.ndarray:
       """
       Full pipeline: mouth → warp → blend → output frame.
       
       Args:
           original_frame: Original video frame (H, W, C) uint8
           reconstructed_mouth: Mouth from PCA reconstruction (H_roi, W_roi, C) float32 [0,1]
           face_data: Precomputed face data with inverse affine
           blend_mode: Blending algorithm
       
       Returns:
           composited_frame: Final output frame (H, W, C) uint8
       """
       if not face_data.has_face:
           # No face detected - return original
           return original_frame
       
       # Convert mouth to uint8
       mouth_uint8 = np.clip(reconstructed_mouth * 255, 0, 255).astype(np.uint8)
       
       # Warp to frame space
       warped_mouth, warped_mask = self.warp_mouth_to_frame(
           mouth_uint8,
           face_data.affine_from_canonical,
           original_frame.shape[:2]
       )
       
       # Blend into frame
       composited = self.blend_mouth_into_frame(
           original_frame, warped_mouth, warped_mask, blend_mode
       )
       
       return composited
   ```

4. **GPU-Accelerated Compositing (Optional)**
   - PyTorch/kornia implementation for GPU
   - Batch processing multiple frames
   
   ```python
   def composite_batch_gpu(
       self,
       frames: torch.Tensor,         # (B, H, W, C)
       mouths: torch.Tensor,          # (B, H_roi, W_roi, C)
       inverse_affines: torch.Tensor, # (B, 2, 3)
       masks: torch.Tensor            # (B, H_roi, W_roi)
   ) -> torch.Tensor:
       """GPU-accelerated batch compositing using kornia."""
       import kornia.geometry.transform as KGT
       
       B, H, W, C = frames.shape
       
       # Warp mouths to frame space
       # ... kornia warp_affine implementation
       
       # Alpha blend
       # ... GPU tensor operations
       
       return composited_frames
   ```

5. **Automated Tests** ⚠️ Required
   - `warp_mouth_to_frame()`:
     - Output shape matches frame shape
     - Identity affine preserves position
   - `blend_mouth_into_frame()`:
     - All blend modes produce valid output
     - Mask correctly controls blending
   - `composite_frame()`:
     - End-to-end works correctly
     - Handles missing face gracefully

### Out of Scope

- Face swapping
- Background replacement
- Video encoding (handled by ffmpeg)

### Deliverables

All paths relative to `flash_lips/` project folder:

- `scripts/runtime/compositor.py` — Compositing module
- `scripts/runtime/blending.py` — Blending algorithms
- `scripts/tests/test_compositing.py` — Unit tests

### Acceptance Criteria

- [ ] Warp correctly places mouth in original frame position
- [ ] No visible seams with feathered blending
- [ ] Poisson blending produces seamless results
- [ ] Handles edge cases (face at frame boundary)
- [ ] Compositing time <5ms per frame (CPU) or <1ms (GPU)
- [ ] Unit tests pass

### Technical Notes

**Mask Refinement**
```python
# The raw mask from warping may have artifacts
# Apply morphological operations:
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
refined_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
```

**Color Correction**
```python
# If lighting differs between mouth and frame, apply correction:
def match_histogram(source, target, mask):
    """Match source colors to target within masked region."""
    # Compute mean/std in masked region
    # Apply linear color transform
    pass
```

**Frame Rate Considerations**
```python
# For real-time (25 FPS), total frame time budget is 40ms
# Compositing should use <10ms to leave room for:
# - Audio processing: ~5ms
# - Reconstruction: ~1ms
# - Video I/O: ~10ms
# - Buffer: ~14ms
```

### Dependencies

- `ticket_runtime_001_reconstruction.md` — Provides reconstructed mouths
- `ticket_precompute_001_face_extraction.md` — Provides inverse affines
- OpenCV for image operations
- kornia (optional) for GPU compositing

### References

- OpenCV seamlessClone documentation
- `epic_flash_lips.md`

---

## Implementation Notes

<!-- Fill this section when complete -->

