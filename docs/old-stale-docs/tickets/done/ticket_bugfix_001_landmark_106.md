## Ticket: Switch to 106-Point Landmarks (Bug Fix)

**Parent Epic:** `epic_flash_lips.md`  
**Status:** ✅ **COMPLETE**  
**Completed:** 2026-01-22  
**Priority:** Critical — Blocks C1-3 training  
**Depends On:** None  
**Blocks:** C1-3 (Visual Editor training)

---

### Problem

The current 106→68 landmark conversion in `config.py` (lines 118-137) is **incorrect**. The mapping was fabricated/guessed and causes mouth masks to be placed on the nose instead of the mouth, completely breaking Stage 1 training.

### Root Cause

```python
# config.py lines 133-136 - WRONG MAPPING
# Outer lip contour (68-pt indices 48-59)
72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83,
# Inner lip contour (68-pt indices 60-67)
84, 85, 86, 87, 88, 89, 90, 91,
```

InsightFace's 106-point format has mouth landmarks at different indices than assumed.

### Solution

**Remove the 106→68 conversion entirely.** Use InsightFace's native 106-point landmarks directly.

---

### InsightFace 106-Point Mouth Indices

Reference: https://github.com/deepinsight/insightface/blob/master/python-package/insightface/utils/face_align.py

```
106-point format mouth region:
- Outer lip: indices 52-71 (20 points)
- Inner lip: indices 72-83 (12 points)
- Total mouth: indices 52-83 (32 points)
```

---

### Files to Update

| File | Changes |
|------|---------|
| `scripts/data/config.py` | Add 106-point mouth indices, keep 68-point for reference |
| `scripts/data/face_extraction.py` | Remove `_convert_106_to_68()`, return 106-point directly |
| `scripts/training/mask_generator.py` | Use 106-point mouth indices |
| `scripts/data/character_data_pipeline.py` | Store (N, 106, 2) landmarks |
| `scripts/data/reference_selection.py` | Update docstrings (already shape-agnostic) |
| `scripts/tests/conftest.py` | Update test fixtures to 106-point |
| `scripts/tests/test_data_pipeline.py` | Update assertions for 106 shape |

---

### Implementation

#### 1. Update `config.py`

```python
@dataclass(frozen=True)
class PipelineConfig:
    # ... existing fields ...
    
    # Landmark counts
    N_LANDMARKS_106: int = 106  # InsightFace native format
    N_LANDMARKS_68: int = 68    # Deprecated, kept for reference
    N_LANDMARKS_5: int = 5
    
    # Mouth indices for 106-point landmarks (InsightFace format)
    MOUTH_OUTER_START_106: int = 52
    MOUTH_OUTER_END_106: int = 72
    MOUTH_INNER_START_106: int = 72
    MOUTH_INNER_END_106: int = 84
    MOUTH_ALL_START_106: int = 52
    MOUTH_ALL_END_106: int = 84
    
    # Active landmark config (use 106-point)
    N_LANDMARKS: int = 106
    MOUTH_ALL_START: int = 52
    MOUTH_ALL_END: int = 84

# Remove or deprecate LANDMARK_MAPPING_106_TO_68
```

#### 2. Update `face_extraction.py`

```python
@dataclass
class FaceExtractionResult:
    success: bool
    face_crop: Optional[np.ndarray]
    landmarks: Optional[np.ndarray]  # Renamed from landmarks_68
    transform: Optional[np.ndarray]
    confidence: float = 0.0
    error: Optional[str] = None

# In FaceExtractor.extract():
# Remove _convert_106_to_68() call
# Return face.landmark_2d_106 directly (transformed)
```

#### 3. Update `mask_generator.py`

```python
def _create_landmark_mask(self, frame_idx: int) -> torch.Tensor:
    landmarks = self.landmarks[frame_idx]  # Now (106, 2)
    
    # Use 106-point mouth indices
    mouth_landmarks = landmarks[
        PIPELINE_CONFIG.MOUTH_ALL_START:PIPELINE_CONFIG.MOUTH_ALL_END
    ]  # indices 52-83
    
    # Rest unchanged...
```

---

### Data Migration

**Existing character data must be re-processed:**

```bash
# Delete old landmarks
rm -rf flash_lips/data/characters/test_character/landmarks/

# Re-run pipeline (will regenerate with 106-point)
python -m flash_lips.scripts.data.prepare_character \
    --character test_character \
    --video path/to/video.mp4
```

---

### Testing

#### Automated Tests

| Test | Pass Criteria |
|------|---------------|
| `test_face_extraction_landmarks_shape` | Returns (106, 2) |
| `test_mask_generator_covers_mouth` | Mask centroid is in lower face region |
| `test_mask_generator_not_on_nose` | Mask does NOT cover nose tip area |

#### Manual Verification

```python
# Quick visual check
import cv2
import numpy as np

landmarks = np.load("data/characters/test_character/landmarks/landmarks.npy")
frame = cv2.imread("data/characters/test_character/frames/000000.png")

# Draw mouth landmarks (indices 52-83)
for pt in landmarks[0, 52:84]:
    cv2.circle(frame, tuple(pt.astype(int)), 2, (0, 255, 0), -1)

cv2.imwrite("landmark_check.png", frame)
# Verify green dots are on mouth, not nose
```

---

### Acceptance Criteria

- [x] `face_extraction.py` returns 106-point landmarks
- [x] `mask_generator.py` creates masks on mouth region
- [x] Visual verification: masks cover mouth, not nose
- [x] All existing tests updated for 106-point
- [x] `test_character` data re-processed successfully (715 frames)
- [x] Mask parameters tuned for proper coverage (dilation 7x3, offset +8px)

---

### References

- InsightFace landmark layout: https://github.com/deepinsight/insightface/blob/master/alignment/coordinate_reg/
- Original bug report: C1-3 implementing agent
- Decision: Manager approved 106-point switch

---

---

## Completion Report

**Completed:** 2026-01-22

### Changes Made

| File | Change |
|------|--------|
| `scripts/data/config.py` | Removed 68-point constants, updated to 106-point mouth indices (52-71), added mask dilation (7x3) and vertical offset (+8px) |
| `scripts/data/face_extraction.py` | Removed `_convert_106_to_68()`, returns native 106-point landmarks |
| `scripts/training/mask_generator.py` | Updated docstrings for 106-point, added vertical offset support |
| `scripts/data/character_data_pipeline.py` | Updated to store (N, 106, 2) landmarks |
| `scripts/data/reference_selection.py` | Updated docstrings to be format-agnostic |
| `scripts/tests/*.py` | Updated all test assertions for 106-point shape |

### Final Configuration

```python
# Verified mouth landmarks for InsightFace 106-point format
MOUTH_ALL_START: int = 52
MOUTH_ALL_END: int = 72  # Exclusive (52-71 inclusive, 20 points)

# Mask dilation (expands beyond landmarks for full coverage)
MASK_DILATION_KERNEL_SIZE: int = 7
MASK_DILATION_ITERATIONS: int = 3

# Vertical offset (compensates for conservative landmark detection on large lips)
MASK_VERTICAL_OFFSET: int = 8  # Shifts mask down 8 pixels
```

### Data Migration

- Deleted old 68-point landmarks for `test_character`
- Re-ran data preparation with 106-point format
- Success rate maintained at 72% (715/993 frames)

### Verification

Visual inspection confirmed:
- Masks now cover full mouth region (upper + lower lips)
- No coverage of nose region
- Appropriate dilation for large lips
- Ready for Stage 1 training

### Notes

Stage 1 training can now proceed without mask placement errors.
