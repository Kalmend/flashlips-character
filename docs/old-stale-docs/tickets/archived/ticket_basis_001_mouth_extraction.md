> ⚠️ **ARCHIVED** — 2026-01-09
> 
> This ticket was archived as part of the architectural decision to use **Character-Specific** 
> approach instead of **Fixed-Video PCA**. See `dev_doc/Design decisions/ADR-001_character_specific_vs_fixed_video_pca.md`
> 
> **Reason:** PCA-based mouth extraction and LAB color space conversion is no longer needed.
> Character-specific approach uses VAE latent space instead of explicit PCA basis.
> 
> **Resurrection conditions:** If character-specific approach fails to meet quality requirements.

---

## Ticket: Mouth ROI Extraction and Canonicalization

**Parent Epic:** `epic_flash_lips.md`  
**Status:** 🗄️ Archived

### Objective

Extract mouth region-of-interest (ROI) from aligned face images, **convert to LAB color space** for lighting invariance, normalize to a canonical coordinate system, and prepare the data for PCA basis construction.

### Background

After face extraction (E1-1), we have aligned face crops in canonical space. This ticket focuses on extracting just the mouth region (128×128 or similar) and ensuring all mouth crops are geometrically consistent for PCA.

### Scope

1. **Mouth ROI Definition**
   - Define mouth region within canonical face space
   - Use existing LatentSync mask as reference
   - Configurable ROI size (default 128×128)
   
   ```python
   @dataclass
   class MouthROIConfig:
       """Configuration for mouth extraction."""
       roi_size: Tuple[int, int] = (128, 128)
       
       # Position relative to canonical face (256×256)
       # These define the center and extent of mouth region
       center_y_ratio: float = 0.72  # Mouth center at 72% down
       center_x_ratio: float = 0.50  # Centered horizontally
       height_ratio: float = 0.35    # Mouth region is 35% of face height
       width_ratio: float = 0.50     # Mouth region is 50% of face width
       
       def get_crop_box(self, face_size: int = 256) -> Tuple[int, int, int, int]:
           """Return (x1, y1, x2, y2) for mouth crop."""
           cx = int(face_size * self.center_x_ratio)
           cy = int(face_size * self.center_y_ratio)
           h = int(face_size * self.height_ratio)
           w = int(face_size * self.width_ratio)
           return (cx - w//2, cy - h//2, cx + w//2, cy + h//2)
   ```

2. **Mouth Extraction Pipeline**
   - Read aligned face from video using stored affine
   - Crop mouth region
   - Resize to target ROI size
   - Normalize pixel values
   
   ```python
   class MouthExtractor:
       def __init__(self, config: MouthROIConfig, resolution: int = 256):
           self.config = config
           self.resolution = resolution
       
       def extract_mouth(
           self, 
           frame: np.ndarray, 
           affine_to_canonical: np.ndarray
       ) -> np.ndarray:
           """Extract mouth ROI from original frame."""
           # Apply affine to get canonical face
           aligned = cv2.warpAffine(
               frame, affine_to_canonical, 
               (self.resolution, self.resolution)
           )
           
           # Crop mouth region
           x1, y1, x2, y2 = self.config.get_crop_box(self.resolution)
           mouth = aligned[y1:y2, x1:x2]
           
           # Resize to target ROI size
           mouth = cv2.resize(mouth, self.config.roi_size)
           
           return mouth
       
       def extract_all_mouths(
           self, 
           video_path: str, 
           face_data: VideoFaceData
       ) -> np.ndarray:
           """Extract mouths from all frames with faces."""
           mouths = []
           valid_indices = []
           
           for frame_idx, ffd in enumerate(face_data.frames):
               if not ffd.has_face:
                   continue
               
               frame = read_frame(video_path, frame_idx)
               mouth = self.extract_mouth(frame, ffd.affine_to_canonical)
               mouths.append(mouth)
               valid_indices.append(frame_idx)
           
           return np.stack(mouths), valid_indices
   ```

3. **LAB Color Space Conversion** ⚠️ IMPORTANT
   - Convert RGB to LAB for lighting invariance
   - L channel: lightness (most variation here)
   - A/B channels: color (more stable)
   - PCA on LAB is more robust to lighting changes
   
   ```python
   def rgb_to_lab(mouths: np.ndarray) -> np.ndarray:
       """Convert mouth crops from RGB to LAB color space."""
       # mouths: (N, H, W, 3) in RGB uint8
       mouths_lab = np.stack([
           cv2.cvtColor(m, cv2.COLOR_RGB2LAB) for m in mouths
       ])
       return mouths_lab
   
   def lab_to_rgb(mouths_lab: np.ndarray) -> np.ndarray:
       """Convert mouth crops from LAB to RGB."""
       mouths_rgb = np.stack([
           cv2.cvtColor(m, cv2.COLOR_LAB2RGB) for m in mouths_lab
       ])
       return mouths_rgb
   ```

4. **Pixel Normalization**
   - Convert LAB to float32 with proper scaling
   - L channel: [0, 100] → [0, 1]
   - A/B channels: [-128, 127] → [-1, 1]
   - Document normalization for reconstruction
   
   ```python
   def normalize_for_pca(mouths_lab: np.ndarray) -> Tuple[np.ndarray, dict]:
       """Normalize LAB mouth crops for PCA analysis."""
       mouths_float = mouths_lab.astype(np.float32)
       
       # Normalize LAB channels appropriately
       mouths_float[:, :, :, 0] = mouths_float[:, :, :, 0] / 100.0  # L: [0,100] → [0,1]
       mouths_float[:, :, :, 1] = (mouths_float[:, :, :, 1] - 128) / 128.0  # A: [0,255] → [-1,1]
       mouths_float[:, :, :, 2] = (mouths_float[:, :, :, 2] - 128) / 128.0  # B: [0,255] → [-1,1]
       
       # Flatten spatial dimensions for PCA: (N, H, W, C) -> (N, H*W*C)
       N, H, W, C = mouths_float.shape
       mouths_flat = mouths_float.reshape(N, -1)
       
       normalization_info = {
           'original_shape': (H, W, C),
           'color_space': 'LAB',
           'L_scale': 100.0,
           'AB_offset': 128.0,
           'AB_scale': 128.0,
           'dtype': 'float32'
       }
       
       return mouths_flat, normalization_info
   
   def denormalize_from_pca(
       mouths_flat: np.ndarray, 
       normalization_info: dict
   ) -> np.ndarray:
       """Convert normalized flat PCA output back to LAB uint8."""
       H, W, C = normalization_info['original_shape']
       mouths = mouths_flat.reshape(-1, H, W, C)
       
       # Denormalize LAB
       mouths[:, :, :, 0] = mouths[:, :, :, 0] * 100.0  # L
       mouths[:, :, :, 1] = mouths[:, :, :, 1] * 128.0 + 128.0  # A
       mouths[:, :, :, 2] = mouths[:, :, :, 2] * 128.0 + 128.0  # B
       
       mouths = np.clip(mouths, 0, 255).astype(np.uint8)
       return mouths
   ```

4. **Quality Filtering**
   - Skip blurry frames (Laplacian variance)
   - Skip frames with occluded mouths
   - Minimum face confidence threshold
   
   ```python
   def is_mouth_valid(
       mouth: np.ndarray, 
       blur_threshold: float = 100.0
   ) -> bool:
       """Check if mouth crop is usable for PCA."""
       # Blur detection via Laplacian variance
       gray = cv2.cvtColor(mouth, cv2.COLOR_RGB2GRAY)
       laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
       
       if laplacian_var < blur_threshold:
           return False
       
       # Additional checks could go here
       return True
   ```

5. **Automated Tests** ⚠️ Required
   - `MouthExtractor.extract_mouth()`:
     - Returns correct shape
     - Crops from correct location
     - Works with identity affine
   - `normalize_for_pca()`:
     - Output is float32 in [0, 1]
     - Flattening is correct
   - `is_mouth_valid()`:
     - Rejects blurry images
     - Accepts clear images

### Out of Scope

- Teeth segmentation
- Lip contour extraction
- Mouth state classification (open/closed)

### Deliverables

All paths relative to `flash_lips/` project folder:

- `scripts/preprocessing/mouth_extractor.py` — Main extraction module
- `scripts/preprocessing/mouth_config.py` — ROI configuration
- `scripts/tests/test_mouth_extraction.py` — Unit tests
- CLI: `python -m scripts.preprocessing.mouth_extractor --faces <face_data.pkl>`

### Acceptance Criteria

- [ ] Mouth crops are geometrically consistent across frames
- [ ] ROI position matches LatentSync mask region
- [ ] Quality filtering removes bad frames
- [ ] Output suitable for PCA (float32, normalized)
- [ ] Processing speed >100 FPS (offline)
- [ ] Unit tests pass

### Technical Notes

**Alignment with LatentSync Mask**
```python
# The LatentSync mask.png shows the mouth region to be modified.
# Our ROI should encompass this region with some margin.
# Load mask and analyze to determine optimal ROI:
# Reference: latent_sync_condense/third_party/LatentSync/latentsync/utils/mask.png
mask = cv2.imread('reference/mask.png', 0)  # Copy mask to blendshape project
mouth_region = np.where(mask > 128)
# Use this to calibrate MouthROIConfig
```

**Memory Efficiency**
```python
# For long videos, don't load all mouths into RAM at once.
# Use generator pattern:
def mouth_generator(video_path, face_data, batch_size=100):
    for i in range(0, len(face_data.frames), batch_size):
        batch_frames = face_data.frames[i:i+batch_size]
        # Extract and yield batch
        yield extract_batch(...)
```

### Dependencies

- `ticket_precompute_001_face_extraction.md` — Provides face data with affines
- OpenCV for image operations
- NumPy for array handling

### References

- LatentSync mask (reference): `latent_sync_condense/third_party/LatentSync/latentsync/utils/mask.png`
- `epic_flash_lips.md`

---

## Implementation Notes

<!-- Fill this section when complete -->

