# Complete Data Pipeline Explanation: From Video to Training

## Overview

This document explains the entire data flow from raw video to Stage 1/Stage 2 training, why `source_indices.npy` exists, and why Stage 2 currently fails while Stage 1 works.

---

## Part 1: Raw Video to Processed Frames

### Step 1: Input Video

You start with a video file (e.g., 33 seconds @ 30fps = 990 frames).

```
Input: test_character_video.mp4
- Duration: 33 seconds
- FPS: 30 (original)
- Total frames: 990
```

### Step 2: Video Processing (`CharacterDataPipeline.process_video()`)

The data pipeline does several things:

#### 2a. Frame Extraction
```python
# Extract frames at target FPS (25fps in your case)
frame_skip = original_fps / target_fps  # 30 / 25 = 1.2
# Every 1.2 frames, take one → results in ~825 frames at 25fps
```

#### 2b. Face Detection (The Critical Part!)

For **each frame at target FPS**, MediaPipe tries to detect a face:

```python
for frame_idx in range(0, total_frames, frame_skip):
    result = face_detector.extract(frame)
    
    if result.success:  # Face detected with high confidence
        # Save this frame
        save_face_crop(f"{output_idx:06d}.png")
        source_indices.append(frame_idx)  # Remember where it came from
        output_idx += 1
    else:
        # Skip this frame (no face or low confidence)
        pass
```

**Key insight**: Not all frames have detectable faces!

```
Original video frames (at 25fps):  [0, 1, 2, 3, ..., 824]
Frames with good face detection:    [268, 269, 270, ..., 991]
                                      ↑ First 267 frames skipped!

Saved as:                           000000.png, 000001.png, ..., 000714.png
                                    (715 files total)
```

---

## Part 2: Understanding `source_indices.npy`

### What is it?

`source_indices.npy` is a **mapping array** that answers:
> "For each saved frame file, which original video frame (at 25fps) does it correspond to?"

```python
source_indices = [268, 269, 270, 271, ..., 991]
#                  ↑     ↑     ↑     ↑
#                  |     |     |     |
# Saved files:  000000 000001 000002 000003 ... 000714.png
```

### Why does it exist?

**For audio-video synchronization!**

Audio is continuous (no gaps), but video frames have gaps (failed detections).

```
Audio timeline (continuous):
|----0----|----1----|----2----|----3----| ... |--268--|--269--|--270--|
[silence ] [silence] [silence] [silence]     [speech] [speech] [speech]

Video frames saved:
                                               000000  000001  000002
                                               (268)   (269)   (270)
```

When loading audio for frame `000000.png` (which is video frame 268), we need to:
```python
# WRONG: audio[0 * samples_per_frame]  # This is silence!
# RIGHT: audio[268 * samples_per_frame]  # This has the actual speech!

# source_indices tells us: frame 000000.png → original frame 268
```

---

## Part 3: The Directory Structure

```
test_character/
├── frames/
│   ├── 000000.png  ← Video frame 268 (first good detection)
│   ├── 000001.png  ← Video frame 269
│   ├── 000002.png  ← Video frame 270
│   └── ...
│   └── 000714.png  ← Video frame 991 (last frame)
│
├── landmarks/
│   ├── landmarks_106.npy      # Shape: (715, 106, 2)
│   ├── confidences.npy         # Shape: (715,)
│   └── source_indices.npy      # Shape: (715,) - values: [268, 269, 270, ..., 991]
│
├── audio/
│   ├── mel_spectrograms.npy    # Shape: (715, 80) - aligned to saved frames
│   └── waveform_16khz.npy      # Shape: (715, 640) - aligned to saved frames
│
├── splits/
│   ├── train.txt   # Contains indices: [0, 1, 2, 3, ..., 609]
│   ├── val.txt     # Contains indices: [610, 611, ..., 680]
│   └── test.txt    # Contains indices: [681, 682, ..., 714]
│
└── reference_pool/
    ├── ref_0.png
    ├── ref_1.png
    └── ...
```

### Key Observations:

1. **Frames are numbered consecutively**: `000000.png` through `000714.png` (715 files)
2. **source_indices maps these to original video frames**: [268, 269, 270, ..., 991]
3. **Splits reference the saved frame numbers**: [0, 1, 2, ..., 714]
4. **Audio is pre-aligned to saved frames** (not original video frames)

---

## Part 4: Stage 1 Training (Why It Works!)

### Stage 1 Data Loading

```python
# train_stage1.py
class CharacterDataset:
    def __init__(self, split="train"):
        # Load split indices
        with open("splits/train.txt") as f:
            self.frame_indices = [int(line) for line in f]
        # self.frame_indices = [0, 1, 2, 5, 7, 8, ...] (609 indices)
    
    def __getitem__(self, idx):
        frame_idx = self.frame_indices[idx]  # e.g., 42
        
        # Load frame directly
        frame = load_image(f"frames/{frame_idx:06d}.png")  # frames/000042.png
        
        # Load landmarks directly
        landmarks = all_landmarks[frame_idx]  # landmarks[42]
        
        return frame, landmarks
```

**Why Stage 1 works**:
- ✅ Loads frames by index (0-714)
- ✅ Saved frames exist at these indices
- ✅ No temporal dependency (each frame independent)
- ✅ No need for audio alignment
- ✅ Train/val splits work correctly

**Stage 1 doesn't care about gaps** because:
- It reconstructs individual frames (no temporal sequences)
- It doesn't need audio
- Random sampling from [0, 1, 2, 5, 7, 8...] works fine

---

## Part 5: Stage 2 Training (Why It Fails!)

### Stage 2 Requirements

Unlike Stage 1, Stage 2 needs:
1. **Continuous temporal sequences** (no gaps in frame numbers)
2. **Audio-video alignment** (match audio to video frames)
3. **2-second chunks** (50 frames at 25fps)

### Stage 2 Data Loading (Current Implementation)

```python
# train_stage2.py
class CharacterAudioVideoDataset:
    def __init__(self, split="train"):
        # Step 1: Load split indices
        with open("splits/train.txt") as f:
            split_indices = [int(line) for line in f]
        # split_indices = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, ...] (609 indices)
        
        # Step 2: CRITICAL - Filter by source_indices
        source_indices = np.load("landmarks/source_indices.npy")
        # source_indices = [268, 269, 270, 271, ..., 991]
        
        # Step 3: Keep only frames in BOTH split AND source_indices
        self.frame_indices = [idx for idx in split_indices if idx in source_indices]
```

**This is where the bug happens!**

```python
split_indices = [0, 1, 2, 3, 4, 5, 7, 8, 9, ...]  # Saved frame numbers
source_indices = [268, 269, 270, 271, ...]        # Original video frame numbers

# Intersection:
intersection = [268, 269, 270, 271, ...]  # Only frames >= 268
# Because split has 0-713, source has 268-991
# Intersection is 268-713 = 446 frames maximum
# But split is random, so only ~377 frames match!
```

**Result**:
```
Filtered indices: [268, 270, 272, 277, 279, 282, ...]
                       ↑ GAP  ↑ GAP  ↑ GAP
                       
55 tiny sequences (max length 16 frames)
0 sequences ≥ 50 frames
0 chunks!
```

---

## Part 6: Why Does This Bug Exist?

### The Conceptual Confusion

There are **TWO different numbering systems** being mixed:

| System | Description | Range | Example |
|--------|-------------|-------|---------|
| **Saved Frame Numbers** | Sequential numbering of saved .png files | 0-714 | `000042.png` |
| **Original Video Frame Numbers** | Frame numbers in source video (at 25fps) | 268-991 | Frame 268 of video |

### The Bug

**`source_indices.npy` uses Original Video Frame Numbers**:
```python
source_indices = [268, 269, 270, ..., 991]  # Original video frames
```

**`splits/*.txt` uses Saved Frame Numbers**:
```python
train.txt contains: [0, 1, 2, 3, ..., 609]  # Saved frame indices
```

**Stage 2 incorrectly treats them as the same**:
```python
# WRONG LOGIC:
if idx in source_indices:  # Comparing saved idx (0-714) with video frames (268-991)
    use_this_frame()       # Almost always False for idx < 268!
```

### Why Source_Indices Was Created This Way

The original intent was to store **which video frame each saved frame came from**, for audio alignment:

```python
# When loading audio for saved frame 000042.png:
original_frame = source_indices[42]  # e.g., 310
audio_start = original_frame * samples_per_frame
audio_chunk = waveform[audio_start:audio_start+samples_per_frame]
```

But the **audio is already pre-aligned** during data pipeline:
```python
# _extract_and_save_raw_audio() already did this:
for saved_idx, video_frame in enumerate(source_indices):
    audio_segment = waveform[video_frame * samples_per_frame:]
    waveform_16khz.npy[saved_idx] = audio_segment  # Indexed by saved_idx!
```

---

## Part 7: The Correct Mental Model

### How Data Should Be Indexed

```
Layer 1: Original Video (30fps, 990 frames)
         └─> Downsampled to 25fps: [0, 1, 2, ..., 824] "video frames"
         
Layer 2: Face Detection Filter
         └─> Good detections: [268, 269, 270, ..., 991] "source frames"
         
Layer 3: Saved Files (consecutive numbering)
         └─> Files: 000000.png, 000001.png, ..., 000714.png "saved indices"
         
Layer 4: Audio (pre-aligned to Layer 3)
         └─> waveform_16khz.npy[saved_idx] ← already aligned!
         
Layer 5: Train/Val Splits (Layer 3 subsets)
         └─> train.txt: subset of [0, 1, 2, ..., 714]
```

### What source_indices.npy Actually Represents

```python
source_indices[saved_idx] = video_frame

# Example:
source_indices[0] = 268    # File 000000.png is video frame 268
source_indices[1] = 269    # File 000001.png is video frame 269
source_indices[42] = 310   # File 000042.png is video frame 310
```

**Purpose**: Historical record of which video frames were saved (for debugging/auditing).

**NOT needed for training** because audio is already pre-aligned to saved indices!

---

## Part 8: Why Stage 1 Works But Stage 2 Doesn't

### Stage 1 Logic (Correct)

```python
# Uses saved frame indices directly
frame_idx = train_indices[i]  # e.g., 42
frame = load("frames/{frame_idx:06d}.png")  # frames/000042.png ✓
landmarks = all_landmarks[frame_idx]  # landmarks[42] ✓
```

### Stage 2 Logic (Incorrect)

```python
# Incorrectly filters saved indices by video frame numbers
split_indices = [0, 1, 2, ..., 609]  # Saved frame numbers
source_indices_set = {268, 269, ..., 991}  # Video frame numbers

filtered = [idx for idx in split_indices if idx in source_indices_set]
# Result: [268, 269, ...] - only indices >= 268 pass!
# This is WRONG - we're comparing apples to oranges!
```

**The confusion**: Treating `source_indices` as "which frames to use" when it's actually "which video frames they came from".

---

## Part 9: The Fix

### Option A: Don't Use source_indices in Stage 2 (Recommended)

Since audio is already pre-aligned to saved frame indices, just use the splits directly:

```python
# train_stage2.py
def __init__(self, split="train"):
    # Load split indices
    with open(f"splits/{split}.txt") as f:
        self.frame_indices = [int(line) for line in f]
    
    # NO FILTERING! Audio is already aligned.
    # Just use frame_indices directly.
```

### Option B: Fix Split Creation to Only Use Saved Frames

Create splits from actual saved frames (0-714), which is what already happens but was intended correctly.

---

## Part 10: Summary & Action Plan

### The Truth

1. **Frame files**: Numbered 0-714 consecutively
2. **Audio**: Already aligned to frame files (0-714)
3. **Splits**: Reference frame files (0-714)
4. **source_indices**: Maps frame files to original video frames (for reference only)

### The Bug

Stage 2 incorrectly filters split indices (0-714) by checking if they're in source_indices (268-991), which are different number spaces!

### Why Stage 1 Works

Doesn't use source_indices - just loads frames by split indices directly.

### Why Stage 2 Fails

Incorrectly filters, leaving only overlapping numbers (268-713 from train split), which are highly fragmented.

### The Solution

**Remove the source_indices filtering from Stage 2!** The audio is already correctly aligned to saved frame indices.

```python
# DELETE THIS BLOCK from train_stage2.py:
source_indices_path = self.character_path / "landmarks" / "source_indices.npy"
if source_indices_path.exists():
    source_indices = np.load(source_indices_path)
    self.frame_indices = [idx for idx in split_indices if idx in source_indices]
```

Just use `split_indices` directly - they already reference the correct saved frames with pre-aligned audio!

---

**Next Steps**: I can implement this fix if you confirm this explanation makes sense.