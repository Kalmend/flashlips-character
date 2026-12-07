> ⚠️ **ARCHIVED** — 2026-01-09
> 
> This ticket was archived as part of the architectural decision to use **Character-Specific** 
> approach instead of **Fixed-Video PCA**. See `dev_doc/Design decisions/ADR-001_character_specific_vs_fixed_video_pca.md`
> 
> **Reason:** Per-video asset storage is no longer needed. Character-specific approach uses
> trained model checkpoints instead of per-video precomputed assets.
> 
> **Resurrection conditions:** If character-specific approach fails to meet quality requirements.

---

## Ticket: Per-Frame Metadata and Asset Storage System

**Parent Epic:** `epic_flash_lips.md`  
**Status:** 🗄️ Archived

### Objective

Design and implement a unified asset storage system that consolidates all precomputed video data (face data, mouth basis, warp parameters) into a single, versioned asset file per video.

### Background

Multiple preprocessing stages produce artifacts that must be coordinated:
- Face extraction (E1-1)
- Mouth basis (E2-1, E2-2)
- Training coefficients (E3-1)

We need a single source of truth per video that can be loaded efficiently at runtime.

### Scope

1. **Unified Asset Schema**
   
   ```python
   @dataclass
   class BlendshapeVideoAssets:
       """Complete precomputed assets for one video."""
       
       # Metadata
       version: str = "1.0.0"
       video_path: str
       video_hash: str  # SHA256 of source video for integrity
       created_at: datetime
       
       # Video properties
       fps: float
       total_frames: int
       original_resolution: Tuple[int, int]
       canonical_resolution: int  # e.g., 256
       
       # Face data (from E1-1)
       frame_face_data: List[FrameFaceData]
       
       # Mouth basis (from E2-2)
       mouth_mean: np.ndarray  # μ, shape (H, W, 3)
       mouth_basis: np.ndarray  # B, shape (K, H, W, 3)
       basis_variance_explained: np.ndarray  # Per-component variance
       
       # Per-frame projection (optional, for training)
       frame_coefficients: Optional[np.ndarray]  # shape (N, K)
       
       # Runtime-optimized tensors (pre-converted)
       mouth_mean_tensor: Optional[torch.Tensor]
       mouth_basis_tensor: Optional[torch.Tensor]
   ```

2. **Versioned Storage Format**
   - Use pickle with version header
   - Support forward/backward compatibility
   - Include integrity checksums
   
   ```python
   class AssetStorage:
       CURRENT_VERSION = "1.0.0"
       MAGIC_HEADER = b"BLENDSHAPE_ASSETS_V1"
       
       @classmethod
       def save(cls, assets: BlendshapeVideoAssets, path: str) -> None:
           """Save assets with version header."""
           with open(path, 'wb') as f:
               f.write(cls.MAGIC_HEADER)
               pickle.dump({
                   'version': cls.CURRENT_VERSION,
                   'checksum': cls._compute_checksum(assets),
                   'data': assets
               }, f)
       
       @classmethod
       def load(cls, path: str, device: str = "cpu") -> BlendshapeVideoAssets:
           """Load and migrate assets if needed."""
           pass
   ```

3. **Incremental Build Support**
   - Track which stages have been completed
   - Allow re-running individual stages
   - Preserve existing data when updating
   
   ```python
   @dataclass
   class AssetBuildStatus:
       face_extraction_complete: bool = False
       mouth_extraction_complete: bool = False
       pca_basis_complete: bool = False
       coefficient_training_complete: bool = False
       
       def is_ready_for_inference(self) -> bool:
           return (self.face_extraction_complete and 
                   self.mouth_extraction_complete and 
                   self.pca_basis_complete)
   ```

4. **Runtime Loading Optimization**
   - Lazy loading of large arrays
   - Memory-mapped access for huge videos
   - Pre-convert to PyTorch tensors on specified device
   
   ```python
   class AssetLoader:
       def __init__(self, asset_path: str, device: str = "cuda"):
           self.path = asset_path
           self.device = device
           self._cached_assets = None
       
       def get_runtime_tensors(self) -> Dict[str, torch.Tensor]:
           """Load only what's needed for runtime inference."""
           return {
               'mouth_mean': self._load_tensor('mouth_mean'),
               'mouth_basis': self._load_tensor('mouth_basis'),
               'inverse_affines': self._load_affines(),
           }
   ```

5. **Automated Tests** ⚠️ Required
   - `AssetStorage.save()` / `AssetStorage.load()`:
     - Round-trip preserves all data
     - Version header is correct
     - Checksum validation works
   - `AssetLoader`:
     - Loads tensors to correct device
     - Handles missing optional fields
   - Incremental build:
     - Can update single stage without losing others

### Out of Scope

- Database storage (files only)
- Cloud storage integration
- Multi-video asset packs

### Deliverables

All paths relative to `flash_lips/` project folder:

- `scripts/data_types/video_assets.py` — Asset data classes
- `scripts/storage/asset_storage.py` — Save/load utilities
- `scripts/storage/asset_loader.py` — Runtime loader
- `scripts/tests/test_asset_storage.py` — Unit tests

### Acceptance Criteria

- [ ] Single `.pkl` file contains all video assets
- [ ] Version header allows future migrations
- [ ] Checksum validates data integrity
- [ ] Incremental builds work (update one stage, keep others)
- [ ] Runtime loading uses <100ms for typical video
- [ ] Memory-efficient for videos >10 minutes
- [ ] Unit tests pass

### Technical Notes

**File Naming Convention**
```
data/cache/
├── {video_name}_assets.pkl           # Full asset file
├── {video_name}_assets.meta.json     # Human-readable metadata
└── {video_name}_assets.version       # Quick version check
```

**Migration Strategy**
```python
def migrate_v0_to_v1(old_data: dict) -> BlendshapeVideoAssets:
    """Example migration from hypothetical v0 format."""
    return BlendshapeVideoAssets(
        version="1.0.0",
        # ... map old fields to new
    )
```

### Dependencies

- `ticket_precompute_001_face_extraction.md` — Produces face data
- `ticket_basis_002_pca_construction.md` — Produces PCA basis

### References

- `epic_flash_lips.md`
- LatentSync cache format (reference): `latent_sync_condense/scripts/utils/inference_video_cache.py`

---

## Implementation Notes

<!-- Fill this section when complete -->

