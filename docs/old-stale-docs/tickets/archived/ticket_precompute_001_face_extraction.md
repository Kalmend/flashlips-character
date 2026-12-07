> ⚠️ **ARCHIVED** — 2026-01-09
> 
> This ticket was archived as part of the architectural decision to use **Character-Specific** 
> approach instead of **Fixed-Video PCA**. See `dev_doc/Design decisions/ADR-001_character_specific_vs_fixed_video_pca.md`
> 
> **Reason:** Per-video PCA preprocessing is no longer needed. Face detection is still required
> but will be handled differently in the character-specific architecture.
> 
> **Resurrection conditions:** If character-specific approach fails to meet quality requirements.

---

## Ticket: Video Face Extraction and Alignment Pipeline

**Parent Epic:** `epic_flash_lips.md`  
**Status:** 🗄️ Archived

### Objective

Create an offline preprocessing pipeline that extracts face regions from all frames of a fixed video, computes alignment transforms, **estimates head pose**, and stores the results for downstream basis construction. Head pose is disentangled to prevent pose contamination in the PCA basis.

### Background

The current LatentSync system already has face detection (InsightFace) and affine transformation code. We need to refactor this into a standalone preprocessing step that runs once per video and outputs structured data for the PCA basis pipeline.

### Scope

1. **Face Extraction Module**
   - Reuse InsightFace detector from LatentSync (`image_processor.py`)
   - Process all frames in video (not just 16-frame batches)
   - Handle frames without detected faces gracefully (interpolation or skip)
   
   ```python
   @dataclass
   class FrameFaceData:
       frame_idx: int
       has_face: bool
       bbox: Optional[Tuple[int, int, int, int]]  # x1, y1, x2, y2
       landmarks_68: Optional[np.ndarray]  # 68-point landmarks
       affine_to_canonical: Optional[np.ndarray]  # 2x3 affine matrix
       affine_from_canonical: Optional[np.ndarray]  # inverse transform
       # HEAD POSE (new - prevents pose contamination in PCA)
       head_pose: Optional[Tuple[float, float, float]]  # yaw, pitch, roll in degrees
       pose_normalized_landmarks: Optional[np.ndarray]  # landmarks after pose removal
   ```

2. **Canonical Space Definition**
   - Define canonical face space (256×256 or configurable)
   - Consistent landmark positions across all frames
   - Use same normalization as LatentSync for compatibility
   
   ```python
   CANONICAL_LANDMARKS = {
       'left_eye': (70, 112),
       'right_eye': (186, 112),
       'nose_tip': (128, 153),
       'mouth_center': (128, 200),
   }
   ```

3. **Head Pose Estimation** ⚠️ NEW
   - Estimate yaw, pitch, roll for each frame
   - Use landmarks-based pose estimation (PnP solve) or InsightFace pose output
   - Store pose separately from landmarks for disentanglement
   
   ```python
   def estimate_head_pose(
       landmarks_68: np.ndarray,
       camera_matrix: Optional[np.ndarray] = None
   ) -> Tuple[float, float, float]:
       """
       Estimate head pose from 68 landmarks using solvePnP.
       
       Returns:
           (yaw, pitch, roll) in degrees
       """
       # 3D face model points (standard face)
       model_points = np.array([
           (0.0, 0.0, 0.0),             # Nose tip (landmark 30)
           (0.0, -330.0, -65.0),        # Chin (landmark 8)
           (-225.0, 170.0, -135.0),     # Left eye corner (landmark 36)
           (225.0, 170.0, -135.0),      # Right eye corner (landmark 45)
           (-150.0, -150.0, -125.0),    # Left mouth corner (landmark 48)
           (150.0, -150.0, -125.0)      # Right mouth corner (landmark 54)
       ], dtype=np.float64)
       
       # Corresponding 2D points from landmarks
       image_points = np.array([
           landmarks_68[30],  # Nose tip
           landmarks_68[8],   # Chin
           landmarks_68[36],  # Left eye
           landmarks_68[45],  # Right eye
           landmarks_68[48],  # Left mouth
           landmarks_68[54],  # Right mouth
       ], dtype=np.float64)
       
       # Camera matrix (approximate if not known)
       if camera_matrix is None:
           focal_length = 512  # Approximate for 512px face
           camera_matrix = np.array([
               [focal_length, 0, 256],
               [0, focal_length, 256],
               [0, 0, 1]
           ], dtype=np.float64)
       
       _, rotation_vector, _ = cv2.solvePnP(
           model_points, image_points, camera_matrix, None
       )
       
       # Convert to Euler angles
       rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
       angles = rotation_matrix_to_euler(rotation_matrix)
       
       return tuple(np.degrees(angles))  # yaw, pitch, roll
   ```

4. **Batch Processing**
   - Process videos in batches of N frames for GPU efficiency
   - Memory-efficient: don't load entire video into RAM
   - Progress reporting and checkpointing
   
   ```python
   def extract_faces_from_video(
       video_path: str,
       output_dir: str,
       batch_size: int = 32,
       resolution: int = 256,
       checkpoint_interval: int = 100,
       estimate_pose: bool = True  # NEW: head pose estimation
   ) -> VideoFaceData:
       """Extract face data from all frames."""
       pass
   ```

4. **Output Storage Format**
   - Single `.pkl` file per video containing all frame data
   - Include video metadata (fps, total_frames, resolution)
   
   ```python
   @dataclass
   class VideoFaceData:
       video_path: str
       video_fps: float
       total_frames: int
       original_resolution: Tuple[int, int]
       canonical_resolution: int
       frames: List[FrameFaceData]
       
       def save(self, path: str) -> None: ...
       
       @classmethod
       def load(cls, path: str) -> 'VideoFaceData': ...
   ```

5. **Automated Tests** ⚠️ Required
   - `FaceExtractor.extract_single_frame()`:
     - Returns valid FrameFaceData for frame with face
     - Returns has_face=False for frame without face
     - Handles various image sizes correctly
   - `FaceExtractor.extract_video()`:
     - Processes video without OOM
     - Checkpointing works (can resume)
     - Output format is correct
   - Integration test with sample video

### Out of Scope

- Multi-face detection (assume single speaker)
- Face tracking (we re-detect each frame)
- Real-time detection (this is offline only)

### Deliverables

All paths relative to `flash_lips/` project folder:

- `scripts/preprocessing/face_extractor.py` — Main extraction module
- `scripts/preprocessing/canonical_space.py` — Canonical space definitions
- `scripts/data_types/face_data.py` — Data classes
- `scripts/tests/test_face_extraction.py` — Unit tests
- CLI entrypoint: `python -m scripts.preprocessing.face_extractor --video <path>`

### Acceptance Criteria

- [ ] Extracts face data from all frames of a video
- [ ] Handles frames without faces (has_face=False, None values)
- [ ] Produces consistent affine transforms to canonical space
- [ ] Output pickle file contains all required metadata
- [ ] Can process 10-minute video without OOM on 8GB GPU
- [ ] Checkpointing allows resumption after interruption
- [ ] Unit tests pass with >90% coverage
- [ ] Processing speed: >50 FPS (offline, not real-time constraint)

### Technical Notes

**Suggested Pattern**
```python
from latentsync.utils.image_processor import ImageProcessor
from insightface.app import FaceAnalysis

class FaceExtractor:
    def __init__(self, resolution: int = 256, device: str = "cuda"):
        self.resolution = resolution
        self.device = device
        self.face_analyzer = FaceAnalysis(
            name='buffalo_l',
            providers=['CUDAExecutionProvider']
        )
        self.face_analyzer.prepare(ctx_id=0, det_size=(640, 640))
    
    def extract_frame(self, frame: np.ndarray) -> FrameFaceData:
        faces = self.face_analyzer.get(frame)
        if not faces:
            return FrameFaceData(has_face=False, ...)
        
        # Use largest face
        face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
        
        # Compute affine transform using landmarks
        affine = self._compute_canonical_affine(face.landmark_2d_106)
        
        return FrameFaceData(
            has_face=True,
            bbox=tuple(face.bbox.astype(int)),
            landmarks_68=self._convert_to_68_landmarks(face.landmark_2d_106),
            affine_to_canonical=affine,
            affine_from_canonical=cv2.invertAffineTransform(affine),
        )
```

**Important Considerations**
- InsightFace returns 106-point landmarks; convert to 68-point for compatibility
- Affine matrix should normalize for pose AND scale
- Store both forward and inverse transforms to avoid redundant computation later

### Dependencies

- InsightFace (`pip install insightface`)
- OpenCV (`pip install opencv-python`)
- Video reading: copy from `latent_sync_condense/third_party/LatentSync/latentsync/utils/util.py`

### References

- LatentSync face processing (reference): `latent_sync_condense/third_party/LatentSync/latentsync/utils/image_processor.py`
- LatentSync affine utilities (reference): `latent_sync_condense/third_party/LatentSync/latentsync/utils/affine_transform.py`
- `epic_flash_lips.md`

---

## Implementation Notes

<!-- Fill this section when the ticket is complete -->

### Files Created

All paths relative to `flash_lips/`:

```
scripts/
├── preprocessing/
│   ├── __init__.py
│   ├── face_extractor.py        # Main module
│   └── canonical_space.py       # Canonical definitions
├── data_types/
│   ├── __init__.py
│   └── face_data.py             # Data classes
└── tests/
    └── test_face_extraction.py  # Unit tests
```

### Technical Decisions

_To be filled during implementation_

### How to Test

```bash
# From flash_lips/ directory:

# Run unit tests
pytest scripts/tests/test_face_extraction.py -v

# Run on sample video
python -m scripts.preprocessing.face_extractor \
    --video data/video/sample.mp4 \
    --output data/cache/sample_faces.pkl
```

### Acceptance Criteria Status

- [ ] All criteria checked off during implementation

### Follow-up Work

| Ticket | Description | Priority |
|--------|-------------|----------|
| `ticket_basis_001_mouth_extraction.md` | Uses face data to extract mouth ROIs | High |

