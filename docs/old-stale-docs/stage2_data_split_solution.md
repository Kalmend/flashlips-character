# Stage 2 Temporal Split Solution

**For understanding indexing concepts, read [FRAME_INDEXING_GUIDE.md](FRAME_INDEXING_GUIDE.md) first.**

This document provides implementation details for Stage 2 split creation.

---

## Problem Statement

When training Stage 2 (Audio-to-Lips Predictor), you encountered **0 training chunks** despite having 715 processed frames. This was a critical data pipeline failure that prevented training.

## Root Cause Analysis

### The Issue

Stage 1's random splits were **incompatible** with Stage 2's temporal requirements:

1. **Stage 1 random split creation** (line 621-678 in [`character_data_pipeline.py`](../../flash_lips/scripts/data/character_data_pipeline.py:621)):
   - Takes all 715 saved frame numbers [0, 1, 2, ..., 714]
   - **Randomly shuffles** them for diversity
   - Splits into train (609 frames) / val / test

2. **What happens to Stage 2**:
   - Train split contains 609 randomly ordered frames
   - These 609 frames intersect with `source_indices` [268-991] → only 377 frames remain
   - These 377 frames are **highly fragmented** (54 gaps in the sequence)
   - Longest continuous sequence: only **16 frames**
   - Need **50 consecutive frames** for a training chunk
   - Result: **0 chunks** ❌

### Why Stage 1 Works

- Stage 1 (Visual Editor) reconstructs **each frame independently**
- No temporal dependencies
- Random shuffling actually **improves diversity**
- Each frame gets different reference frames, preventing overfitting
- Works perfectly with random splits ✅

### Why Stage 2 Fails

- Stage 2 (Audio-to-Lips) requires **50 consecutive frames** (2 seconds at 25fps)
- Audio-visual synchronization needs temporal context
- Random shuffling **destroys temporal continuity**
- Result: No usable training data ❌

## Solution: Separate Stage 2 Splits

### Design Decision

Create **separate splits for Stage 2** that preserve temporal continuity:

**Arguments FOR:**
1. ✅ Different requirements: Stage 1 needs diversity, Stage 2 needs continuity
2. ✅ No interference: Stage 1 continues working perfectly
3. ✅ Clean separation: Each stage optimized for its specific needs
4. ✅ Flexibility: Can use different split ratios if needed

**Arguments AGAINST:**
1. ❌ Disk space: Minimal (3 small text files)
2. ❌ Code complexity: Minimal (just load different files)
3. ❌ Confusion: Easily mitigated with clear naming (`*_stage2.txt`)

**Decision: APPROVED ✅**

## Implementation

### 1. Stage2DataPipeline

The Stage 2 pipeline in [`stage2_data_pipeline.py`](../../flash_lips/scripts/data/stage2_data_pipeline.py) handles:

```python
class Stage2DataPipeline:
    def create_audio_aware_sequences(self) -> List[List[int]]:
        """
        Create sequences considering both visual and audio continuity.
        
        Two-stage splitting:
        1. Split at temporal gaps (face detection failures)
        2. Split at prolonged silence gaps (WebRTC VAD)
        """
    
    def create_temporal_splits(
        self,
        sequences: List[List[int]],
        val_ratio: float = 0.1,
        test_ratio: float = 0.05,
        random_seed: int = 42
    ) -> Dict[str, List[int]]:
        """
        Create train/val/test splits from sequences.
        
        Key features:
        1. Shuffle sequences (for randomness)
        2. Assign WHOLE sequences to splits (never split a sequence)
        3. Maintain temporal order within each sequence
        4. Sequences can be arbitrarily long (no length-based chunking)
        """
```

**Algorithm:**

1. **Find temporal sequences** from `source_indices`:
   - Splits at gaps where face detection failed
   - Example: [268,269,270,272,273] → [268,269,270] and [272,273]

2. **Apply audio-based splitting**:
   - Within each temporal sequence, split at prolonged silence
   - Uses WebRTC VAD to detect speech vs silence
   - Sequences can be arbitrarily long (no max length)

3. **Allocate sequences to splits**:
   - Shuffle sequences randomly
   - Assign whole sequences to reach target ratios
   - Never split a sequence across train/val/test
   - **Sort sequences by starting frame before saving** (maintains temporal order when flattened)

4. **Save to `stage2/splits/`**:
   - One sequence per line (space-separated indices)
   - Sequences sorted by starting frame within each split
   - `stage2/splits/train.txt`
   - `stage2/splits/val.txt`
   - `stage2/splits/test.txt`

### 2. Updated train_stage2.py

Modified dataset initialization to use Stage 2 splits:

```python
# Try Stage 2 splits first (temporal continuity), fallback to Stage 1 splits
split_file_stage2 = self.character_path / FILES.STAGE2_DIR / FILES.SPLITS_DIR / f"{split}.txt"
split_file_stage1 = self.character_path / FILES.STAGE1_DIR / FILES.SPLITS_DIR / f"{split}.txt"

# Actual paths: stage2/splits/train.txt OR stage1/splits/train.txt
if split_file_stage2.exists():
    split_file = split_file_stage2
    logger.info(f"Using Stage 2 temporal split: {split_file}")
elif split_file_stage1.exists():
    split_file = split_file_stage1
    logger.warning(
        f"Stage 2 temporal split not found, using Stage 1 random split. "
        f"This may result in fewer training chunks due to fragmentation. "
        f"Run Stage 2 data pipeline to create temporal splits."
    )
else:
    raise FileNotFoundError(...)
```

**Key features:**
- Stage 2 splits already contain only valid frames (no filtering needed)
- Loads sequences (one per line, space-separated)
- Dynamic chunking happens during training with configurable overlap

## Usage Guide

### For New Characters (Automatic)

Just run the standard pipeline - both splits are created automatically:

```bash
python -m flash_lips.scripts.data.prepare_character \
    --video path/to/video.mp4 \
    --name my_character
```

This creates:
- Stage 1 splits: `stage1/splits/train.txt`, `val.txt`, `test.txt` (random, for Visual Editor)
- Stage 2 splits: `stage2/splits/train.txt`, `val.txt`, `test.txt` (temporal, for Audio-to-Lips)
- Stage 2 sequences: `stage2/sequences.json` (continuous sequences metadata)
- Stage 2 audio quality: `stage2/audio_quality.npy` (per-frame speech detection)

### For Existing Characters

If you have existing data without Stage 2 splits, rerun the data pipeline with `--debug` flag:

```bash
python -m flash_lips.scripts.data.prepare_character \
    --video path/to/video.mp4 \
    --name existing_character \
    --debug
```

This will create the Stage 2 outputs (sequences, audio quality, splits) without reprocessing frames.

### Training Stage 2

Training automatically uses Stage 2 splits:

```bash
python -m flash_lips.scripts.training.train_stage2 \
    --character test_character \
    --epochs 50 \
    --batch-size 16
```

The dataset will:
1. Look for `stage2/splits/train.txt` first ✅
2. Fallback to `stage1/splits/train.txt` with a warning ⚠️
3. Log which split file is being used
4. Dynamically chunk sequences during training with configurable overlap

## Expected Results

### Before (Stage 1 splits)

```
Filtered 609 split frames to 377 high-quality frames using source_indices
Found 0 continuous sequences, created 0 chunks from 377 frames
ERROR: No chunks created for train split!
```

### After (Stage 2 splits)

```
Using Stage 2 temporal split: stage2/splits/train.txt
Loaded 650 frame indices from 5 sequences
Found 5 continuous sequences, created 601 chunks from 650 frames
Loaded 601 chunks (650 frames) from train split for test_character
```

**Dramatic improvement:**
- From **0 chunks** → **601 chunks** 🎉
- From **0% usable data** → **~84% usable data** (601/715)
- Training is now possible!

## File Structure

After creating Stage 2 splits, your character directory will have:

```
flash_lips/data/characters/test_character/
├── frames/                # 000000.png, 000001.png, ... (715 frames)
│   └── source_indices.npy # Maps saved frames → video frames (MOVED from landmarks/)
├── audio/
│   └── waveform_16khz.npy # Frame-aligned audio at 16kHz
├── landmarks/
│   └── landmarks.npy      # 68-point face landmarks
├── stage1/                ← Stage 1 outputs
│   └── splits/
│       ├── train.txt      # Stage 1 random split (609 frames)
│       ├── val.txt        # Stage 1 random split
│       └── test.txt       # Stage 1 random split
└── stage2/                ← Stage 2 outputs (NEW)
    ├── audio_quality.npy  # Per-frame speech detection (bool array)
    ├── sequences.json     # Continuous sequences metadata
    └── splits/
        ├── train.txt      # Stage 2 temporal split (one sequence per line)
        ├── val.txt        # Stage 2 temporal split
        └── test.txt       # Stage 2 temporal split
```

## Key Insights

### 1. Two-Stage Pipeline Needs Two Types of Splits

- **Stage 1 (Visual Editor)**: Frame-level reconstruction
  - Random splits provide diversity
  - Each frame is independent
  
- **Stage 2 (Audio-to-Lips)**: Temporal sequence modeling
  - Temporal splits preserve continuity
  - Sequences are interdependent

### 2. Source Indices vs Splits

**Three index spaces:**

1. **Original video frames**: [268, 269, ..., 991] (724 frames from video)
2. **Saved frame numbers**: [0, 1, 2, ..., 714] (715 frames after face detection)
3. **Split indices**: Subset of saved frame numbers

**source_indices.npy**: Maps saved frame numbers → original video frame numbers
- Location: `frames/source_indices.npy` (saved with frames for easy access)
- Example: `source_indices[42] = 310` means `000042.png` is video frame 310
- Used to detect temporal gaps (face detection failures)

**Stage 1 splits**: Random selection of saved frame numbers
- Location: `stage1/splits/*.txt`
- Good for Stage 1: diversity
- Bad for Stage 2: fragmentation
- Format: One frame index per line

**Stage 2 splits**: Continuous sequences of saved frame numbers
- Location: `stage2/splits/*.txt`
- Good for Stage 2: temporal continuity
- Would be wasteful for Stage 1 (less diversity)
- Format: One sequence per line (space-separated indices)
- **Sequences sorted by starting frame** - critical for allowing chunks to cross audio boundaries
- Sequences can be arbitrarily long (no length-based chunking in data prep)
- Dynamic chunking happens during training

**Why sorting matters:**
- Audio-aware sequences are shuffled during split allocation (train/val/test)
- Training flattens sequences in file order: `[seq1_frames, seq2_frames, ...]`
- **Without sorting**: `[10,11,12, 3,4,5, 0,1,2]` - creates artificial breaks
- **With sorting**: `[0,1,2, 3,4,5, 10,11,12]` - chunks can cross audio boundaries when temporally consecutive (2→3 allowed if frames 2→3 are consecutive in original video)

### 3. Audio Alignment Is Already Correct

Audio is indexed by **saved frame numbers** (not original video frames):
- `waveform_16khz.npy[42]` = audio for `000042.png`
- Already perfectly aligned ✅
- No changes needed to audio loading

## Testing

Before deploying to production, verify the splits:

```python
from pathlib import Path
import numpy as np

character_path = Path("flash_lips/data/characters/test_character")

# Load Stage 2 train split (sequences, one per line)
with open(character_path / "stage2" / "splits" / "train.txt") as f:
    sequences = []
    for line in f:
        line = line.strip()
        if line:
            seq = [int(idx) for idx in line.split()]
            sequences.append(seq)
    
# Flatten to get all frame indices
train_indices = [idx for seq in sequences for idx in seq]

print(f"Train frames: {len(train_indices)}")

# Check for continuity
gaps = []
for i in range(len(train_indices) - 1):
    if train_indices[i+1] - train_indices[i] > 1:
        gaps.append((train_indices[i], train_indices[i+1]))

print(f"Number of gaps: {len(gaps)}")
print(f"First 10 gaps: {gaps[:10]}")

# Expected: Far fewer gaps than Stage 1 splits
# Each gap represents a sequence boundary
```

## Future Improvements

### 1. Overlap Between Splits

Currently, splits are non-overlapping. Could allow overlap for validation:
- Use same sequences in train and val
- But at different time offsets
- More data for validation without contamination

### 2. Adaptive Sequence Length

Currently uses fixed `min_sequence_length=50`. Could adapt based on:
- Available data
- Desired chunk count
- Training stability

### 3. Quality-Based Splitting

Currently uses all continuous sequences. Could prioritize:
- High confidence detections
- Low motion frames
- Better audio quality segments

## References

- **Implementation**: `flash_lips/scripts/data/stage2_data_pipeline.py` - Stage 2 data preparation
- **Training**: `flash_lips/scripts/training/train_stage2.py` - Stage 2 training with dynamic chunking
- **Utilities**: `flash_lips/scripts/utils/chunking.py` - Shared chunking utilities
- **Config**: `flash_lips/scripts/data/config.py` - File structure constants (FileNames class)
- **Documentation**: 
  - [FRAME_INDEXING_GUIDE.md](FRAME_INDEXING_GUIDE.md) - ⭐ Primary reference for frame indexing concepts
  - [COMPLETE_PIPELINE_EXPLANATION.md](COMPLETE_PIPELINE_EXPLANATION.md) - Full pipeline walkthrough
  - [CHUNK_SAMPLING_STRATEGIES.md](CHUNK_SAMPLING_STRATEGIES.md) - Training-time chunk sampling strategies
