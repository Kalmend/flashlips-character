# Data Preparation Pipeline - Developer Guide

> **Module:** `flash_lips.scripts.data`  
> **Ticket:** C1-1 Data Preparation  
> **Status:** ✅ Implementation Complete

## Overview

The data preparation pipeline processes character video footage into training-ready format for the character-specific lip-sync model. It extracts aligned face crops, audio features (mel spectrograms), and prepares reference frames for Stage 1 conditioning.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        DATA PREPARATION PIPELINE                             │
│                                                                              │
│  Input: Character Video(s)                                                   │
│         │                                                                    │
│         ▼                                                                    │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  CharacterDataPipeline (Orchestrator)                               │    │
│  │                                                                      │    │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────────┐  │    │
│  │  │FaceExtractor │  │ MelExtractor │  │ ReferenceSelector        │  │    │
│  │  │              │  │              │  │                          │  │    │
│  │  │ InsightFace  │  │ librosa      │  │ K-means / Furthest Point │  │    │
│  │  │ buffalo_l    │  │ mel spectro  │  │ / Stratified / Random    │  │    │
│  │  └──────────────┘  └──────────────┘  └──────────────────────────┘  │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│         │                                                                    │
│         ▼                                                                    │
│  Output: data/characters/{name}/                                             │
│          ├── frames/           (256x256 aligned PNGs)                        │
│          ├── audio/            (mel_spectrograms.npy, waveform_16khz.npy)   │
│          ├── landmarks/        (landmarks.npy, confidences.npy,              │
│          │                      source_indices.npy)                          │
│          ├── reference_pool/   (diverse reference frames)                    │
│          ├── splits/           (train.txt, val.txt, test.txt)                │
│          └── metadata.json                                                   │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Module Structure

```
flash_lips/scripts/data/
├── __init__.py              # Lazy-loading exports
├── config.py                # Centralized configuration constants
├── face_extraction.py       # Face detection & alignment (InsightFace)
├── audio_features.py        # Mel spectrogram extraction (librosa)
├── reference_selection.py   # Diverse reference frame selection
├── character_data_pipeline.py  # Main orchestrator
└── prepare_character.py     # CLI interface
```

## Configuration (`config.py`)

All magic numbers and defaults are centralized in frozen dataclasses:

```python
from flash_lips.scripts.data.config import CONFIG, FILES

# Face extraction defaults
CONFIG.DEFAULT_FACE_SIZE      # 256
CONFIG.DEFAULT_FACE_MODEL     # "buffalo_l"
CONFIG.N_LANDMARKS_68         # 68

# Audio extraction defaults
CONFIG.DEFAULT_N_MELS         # 80
CONFIG.DEFAULT_SAMPLE_RATE    # 16000
CONFIG.DEFAULT_TARGET_FPS     # 25.0

# Reference selection
CONFIG.DEFAULT_N_REFERENCES   # 200
CONFIG.DEFAULT_REFERENCE_METHOD  # "kmeans"

# File naming
FILES.FRAME_PATTERN           # "{:06d}.png"
FILES.MEL_SPECTROGRAMS_FILE   # "mel_spectrograms.npy"
FILES.LANDMARKS_FILE          # "landmarks.npy"
FILES.SOURCE_INDICES_FILE     # "source_indices.npy"

# Audio formats
# - mel_spectrograms.npy: (N_frames, 80) precomputed mels for inspection
# - waveform_16khz.npy: (N_frames, samples_per_frame) raw audio for Stage 2 training
```

## Core Components

### 1. FaceExtractor

Extracts and aligns faces using InsightFace's `buffalo_l` model.

```python
from flash_lips.scripts.data import FaceExtractor

extractor = FaceExtractor(target_size=256)
result = extractor.extract(frame)

if result.success:
    face_crop = result.face_crop       # (256, 256, 3) BGR
    landmarks = result.landmarks_68    # (68, 2) aligned coordinates
    transform = result.transform       # (2, 3) affine transform
    confidence = result.confidence     # Detection confidence
```

**Key features:**
- Lazy initialization (model loads on first use)
- Automatic CUDA/CPU provider selection
- 106→68 landmark conversion for compatibility
- Similarity transform to canonical pose (eyes horizontal)

### 2. MelExtractor

Extracts mel spectrograms aligned to video frame rate.

```python
from flash_lips.scripts.data import MelExtractor

extractor = MelExtractor(n_mels=80, sample_rate=16000)
result = extractor.extract_from_video("video.mp4", target_fps=25.0)

if result.success:
    mel_features = result.mel_features  # (n_frames, 80) float32
    duration = result.duration_seconds
```

**Key features:**
- Automatic FPS alignment (averages mel frames per video frame)
- Normalized to [0, 1] range by default
- Supports video files directly (via librosa)

### 3. ReferenceSelector

Selects diverse reference frames for Stage 1 conditioning.

```python
from flash_lips.scripts.data import select_diverse_references

indices = select_diverse_references(
    landmarks,           # (N, 68, 2) array
    n_references=200,
    method="kmeans",     # or "furthest_point", "stratified", "random"
    random_state=42,
)
```

**Selection methods:**
| Method | Description | Best for |
|--------|-------------|----------|
| `kmeans` | Cluster landmarks, pick centroid-nearest | General use (default) |
| `furthest_point` | Iteratively select most distant | Maximum diversity |
| `stratified` | PCA + binning | Balanced coverage |
| `random` | Uniform random | Baseline comparison |

### 4. CharacterDataPipeline

Main orchestrator that coordinates all extraction steps.

```python
from flash_lips.scripts.data import CharacterDataPipeline

pipeline = CharacterDataPipeline(
    character_name="my_character",
    output_dir="flash_lips/data/characters",
    face_size=256,
    mel_n_mels=80,
    target_fps=25.0,
)

# Process video(s)
stats = pipeline.process_video("video.mp4")

# Select reference frames
ref_indices = pipeline.select_reference_pool(n_references=200)

# Create train/val/test splits
train, val, test = pipeline.create_train_val_split(
    val_ratio=0.1, 
    test_ratio=0.05
)

# Save metadata
pipeline.save_metadata()

# Validate output
validation = pipeline.validate_output()
```

## Output Data Format

### Directory Structure

```
data/characters/{character_name}/
├── metadata.json              # Processing metadata
├── frames/
│   ├── 000000.png            # 256x256 aligned face crops
│   ├── 000001.png
│   └── ...
├── audio/
│   └── mel_spectrograms.npy  # Shape: (N, 80) float32
├── landmarks/
│   ├── landmarks.npy         # Shape: (N, 68, 2) float32
│   ├── confidences.npy       # Shape: (N,) float32
│   └── source_indices.npy    # Shape: (N,) int32 — maps output→source video frame
├── reference_pool/
│   ├── ref_000.png
│   ├── ref_001.png
│   └── reference_indices.txt
└── splits/
    ├── train.txt             # Frame indices (one per line)
    ├── val.txt
    └── test.txt
```

**Note on source_indices.npy:** This file enables correct audio-video alignment when 
face detection fails for some frames. Each entry maps an output frame index to its 
source video frame index at target FPS. Use this to detect gaps/discontinuities in 
the extracted data.

### Loading Data for Training

```python
from flash_lips.scripts.data.character_data_pipeline import load_character_data

mel_features, landmarks, metadata = load_character_data(
    "flash_lips/data/characters/my_character",
    include_confidences=True,
)

# mel_features: (N, 80) float32
# landmarks: (N, 68, 2) float32
# metadata["confidences"]: (N,) float32 (if include_confidences=True)
```

### Frame Access

```python
pipeline = CharacterDataPipeline(character_name="my_character")

# Load specific frame
frame = pipeline.get_frame(idx=100)  # Returns BGR numpy array or None

# Load all mel features
mel = pipeline.get_mel_features()    # Returns (N, 80) array

# Load landmarks
landmarks = pipeline.get_landmarks()  # Returns (N, 68, 2) array

# Load confidences for quality filtering
confidences = pipeline.get_confidences()  # Returns (N,) array
```

## CLI Usage

### Basic Processing

```bash
# Process single video
python -m flash_lips.scripts.data.prepare_character \
    --video path/to/video.mp4 \
    --name character_name

# Process multiple videos
python -m flash_lips.scripts.data.prepare_character \
    --videos video1.mp4 video2.mp4 \
    --name character_name

# Process directory
python -m flash_lips.scripts.data.prepare_character \
    --video-dir path/to/videos/ \
    --name character_name
```

### Advanced Options

```bash
python -m flash_lips.scripts.data.prepare_character \
    --video video.mp4 \
    --name my_char \
    --face-size 256 \
    --target-fps 25 \
    --mel-n-mels 80 \
    --n-references 200 \
    --reference-method kmeans \
    --val-ratio 0.1 \
    --test-ratio 0.05 \
    --verbose
```

### Validation Only

```bash
python -m flash_lips.scripts.data.prepare_character \
    --name character_name \
    --validate-only
```

## Testing

See **[Manual Testing Guide](manual%20testing.md)** for:
- Automated test commands (pytest)
- Real data integration tests
- Manual testing checklist
- Definition of done

## Extending the Pipeline

### Adding a New Reference Selection Method

1. Add method to `ReferenceSelector`:

```python
# reference_selection.py
def _select_my_method(
    self,
    landmarks_flat: np.ndarray,
    n_references: int,
) -> ReferenceSelectionResult:
    # Your selection logic
    selected = [...]
    
    return ReferenceSelectionResult(
        indices=selected,
        n_selected=len(selected),
        method="my_method",
        diversity_score=self._compute_diversity_score(landmarks_flat[selected])
    )
```

2. Register in `select()` method:

```python
elif method == "my_method":
    return self._select_my_method(landmarks_flat, n_references)
```

### Adding New Audio Features

1. Add extraction method to `MelExtractor` or create new extractor class
2. Update `CharacterDataPipeline._extract_and_save_audio()`
3. Add corresponding file constant to `FILES` in `config.py`

### Custom Face Alignment

The canonical landmarks for alignment are defined in `face_extraction.py`:

```python
CANONICAL_LANDMARKS_5_NORMALIZED = np.array([
    [0.31, 0.35],  # Left eye center
    [0.69, 0.35],  # Right eye center
    [0.50, 0.55],  # Nose tip
    [0.35, 0.75],  # Left mouth corner
    [0.65, 0.75],  # Right mouth corner
], dtype=np.float32)
```

Modify these to change the canonical face pose.

## Error Handling

### Result Pattern

Most extractors return result objects with a `success` flag:

```python
result = extractor.extract(frame)
if not result.success:
    # Handle failure
    logger.warning(f"Extraction failed: {result.error_message}")
```

### Validation

Use `validate_output()` to check data integrity:

```python
validation = pipeline.validate_output()
if not validation["valid"]:
    for issue in validation["issues"]:
        print(f"Issue: {issue}")
```

## Performance Notes

- **Face extraction**: ~20-50ms per frame (GPU), ~100-200ms (CPU)
- **Mel extraction**: ~1ms per frame
- **Target**: 2 hours of video in <30 minutes
- **Memory**: Peak RAM <8GB during processing

## Dependencies

Core requirements:
- `insightface>=0.7.3` - Face detection
- `onnxruntime-gpu>=1.15.0` - ONNX inference (or `onnxruntime` for CPU)
- `librosa>=0.10.0` - Audio processing
- `opencv-python>=4.8.0` - Image/video I/O
- `scikit-learn>=1.3.0` - K-means clustering
- `numpy>=1.24.0` - Array operations

See `flash_lips/requirements.txt` for full list.

## Related Documentation

- [[testing]] — Automated and manual testing guide
- [[Tickets/epic_flash_lips|Epic]] — Project overview
- [[Design decisions/ADR-001_character_specific_vs_fixed_video_pca|ADR-001]] — Architecture decision
- [[research/character_specific_analysis|Character-Specific Research]] — Architecture rationale
