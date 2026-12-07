# Frame Indexing and Temporal Gaps - Essential Guide

## 🎯 The Core Concept (Read This First!)

When processing video, face detection can fail on some frames. This creates **two different index spaces**:

```
Original Video Frames:  [268, 269, 270, 271, 272, 273, ...]
                                            ↓ FAILED (no face detected)
Saved Images:           [  0,   1,   2,   X,   3,   4, ...]
File names:             000000.png, 000001.png, 000002.png, 000003.png, ...
```

**Critical Insight**: Saved images are numbered consecutively (0, 1, 2, 3...), but they correspond to NON-consecutive original frames (268, 269, 270, 272...). **This creates temporal gaps.**

### The Temporal Gap Problem

```
Saved images [0, 1, 2, 3] ARE consecutive numbers
BUT
Original frames [268, 269, 270, 272] have a GAP at frame 271

Video Timeline:  [268]---[269]---[270]---[GAP]---[272]---[273]
Saved Images:    [  0]---[  1]---[  2]---[   ]---[  3]---[  4]
                                            ↑
                                     Temporal discontinuity!
```

If you create a sequence `[0, 1, 2, 3]` for training, it looks continuous but has a temporal gap where the video jumped in time. This breaks temporal modeling.

---

## 📊 The Three Index Spaces

| Type | Description | Example | Storage |
|------|-------------|---------|---------|
| **Original Frames** | Frame numbers in source video | `[268, 269, 270, 272, 273]` | Not stored directly |
| **Saved Images** | Consecutive file numbering | `[0, 1, 2, 3, 4]` | `000000.png, 000001.png, ...` |
| **source_indices** | Maps saved → original | `source_indices[0]=268, [2]=270, [3]=272` | `source_indices.npy` |

### Quick Reference

```python
# Load the mapping
source_indices = np.load("landmarks/source_indices.npy")

# Saved image 3 came from which original frame?
original_frame = source_indices[3]  # → 272

# Is there a temporal gap between saved images 2 and 3?
gap = source_indices[3] - source_indices[2]  # → 272 - 270 = 2
has_gap = (gap > 1)  # → True! Frame 271 is missing
```

---

## 🎬 How Audio is Indexed

**Audio is indexed by SAVED IMAGE NUMBERS (0-714), not original frame numbers.**

During extraction:
```python
# Extract audio at original video timestamps
for i, original_frame in enumerate(source_indices):
    timestamp = original_frame / video_fps  # Use original timing
    audio[i] = extract_audio_at(timestamp)  # Store at saved image index i

# Result: audio[3] = audio from original frame 272's timestamp
```

This means:
- ✅ Audio alignment is CORRECT (uses original timestamps)
- ✅ Audio and images use SAME indexing (saved image numbers)
- ✅ No special conversion needed when loading data

```python
# Load data - everything uses saved image numbers
frame = load_image(f"{idx:06d}.png")      # idx = 3 → 000003.png
audio = audio_waveform[idx]                # idx = 3 → audio[3]
landmarks = landmarks_array[idx]           # idx = 3 → landmarks[3]
# All aligned! ✅
```

---

## 🔄 Stage 1 vs Stage 2: Critical Differences

### Stage 1 (Visual Editor): Frame-Independent

**Training**: Reconstruct individual frames using reference images
- **No temporal dependency**: Each frame processed independently
- **Random splits OK**: Shuffling improves diversity
- **Gaps don't matter**: Frame 3 doesn't need frame 2

```python
# Stage 1 dataset loading
split_indices = [0, 1, 2, 3, 4, 5, 7, 8, ...]  # Random order, gaps OK
for idx in split_indices:
    frame = load_image(f"{idx:06d}.png")
    # Process frame independently ✅
```

**Why it works**: Visual reconstruction doesn't need temporal context.

### Stage 2 (Audio-to-Lips): Temporally Dependent

**Training**: Predict lip movements from audio sequences (2-second chunks = 50 frames)
- **Temporal dependency**: Model learns audio→visual dynamics over time
- **Continuous sequences required**: Need 50 consecutive frames
- **Gaps are fatal**: Can't have temporal jumps in a chunk

```python
# Stage 2 dataset loading - WRONG APPROACH ❌
split_indices = [0, 1, 2, 3, 4, 5, ...]  # Looks continuous!
chunk = split_indices[0:50]  # [0, 1, 2, 3, ..., 49]

# But if source_indices = [268, 269, 270, 272, 273, ...]
# Then chunk has temporal gap between frames 2→3 (270→272)
# Audio-video synchronization breaks! ❌
```

**Why it fails**: Flow matching model learns on audio-video chunk pairs. A temporal gap means the audio is continuous but video jumps forward in time, confusing the model.

---

## ✅ The Two-Stage Solution

### Stage 1: Keep Random Splits
```
stage1/splits/train.txt: [0, 1, 2, 3, 4, 5, 7, 8, ...]
- Random sampling from all 715 frames
- Good diversity for visual reconstruction
```

### Stage 2: Use Temporal Splits

**Step 1: Find temporal gaps using source_indices**
```python
# Detect where original frames have gaps
temporal_sequences = find_continuous_sequences(source_indices)
# Example: [[268,269,270], [272,273,274], ...] - split at 271 gap
```

**Step 2: Map back to saved image indices**
```python
# source_indices = [268, 269, 270, 272, 273, 274, ...]
# Temporal seq [268,269,270] maps to saved images [0,1,2]
# Temporal seq [272,273,274] maps to saved images [3,4,5]
saved_sequences = [[0,1,2], [3,4,5], ...]
```

**Step 3: Apply audio-based splitting**
```python
# Further split each temporal sequence at silence gaps
for seq in saved_sequences:
    audio_split = split_by_silence(seq, audio_presence)
    final_sequences.extend(audio_split)
```

**Result**: 
```
stage2/splits/train.txt: Sequences with both temporal and audio continuity
- No random gaps from face detection failures
- No prolonged silence gaps
- Ready for chunk-based training
```

---

## 🐛 Common Bugs and How to Avoid Them

### Bug #1: Checking if saved images are consecutive
```python
# WRONG ❌
saved_indices = [0, 1, 2, 3, 4, 5]
is_continuous = all(saved_indices[i+1] == saved_indices[i] + 1 
                    for i in range(len(saved_indices)-1))
# Always True! But doesn't check temporal gaps.
```

```python
# CORRECT ✅
source_indices = np.load("source_indices.npy")
original_frames = [source_indices[i] for i in saved_indices]
is_continuous = all(original_frames[i+1] == original_frames[i] + 1
                    for i in range(len(original_frames)-1))
# Detects temporal gaps!
```

### Bug #2: Using Stage 1 splits for Stage 2
```python
# WRONG ❌
split_indices = load_stage1_split()  # Random order
chunks = create_chunks(split_indices, chunk_size=50)
# Creates chunks with temporal gaps!
```

```python
# CORRECT ✅
# Option A: Use dedicated Stage 2 splits
split_indices = load_stage2_split()  # Pre-filtered for continuity

# Option B: Create temporal sequences on-the-fly
temporal_seqs = find_continuous_sequences(source_indices)
saved_seqs = map_to_saved_indices(temporal_seqs)
chunks = create_chunks_from_sequences(saved_seqs, chunk_size=50)
```

### Bug #3: Filtering splits by source_indices
```python
# WRONG ❌
split_indices = [0, 1, 2, 3, ...]  # Saved image numbers (0-714)
source_indices = [268, 269, 270, ...]  # Original frames (268-991)
filtered = [i for i in split_indices if i in source_indices]
# Compares apples to oranges! Only keeps indices ≥268
```

```python
# CORRECT ✅
# source_indices is already the list of valid saved images
# No filtering needed - all saved images came from successful detections
split_indices = [0, 1, 2, 3, ...]  # Use directly
```

---

## 🧪 Testing for Temporal Gaps

```python
def check_temporal_continuity(saved_indices, source_indices):
    """
    Check if saved image indices have temporal gaps.
    
    Args:
        saved_indices: List of saved image numbers [0,1,2,3,...]
        source_indices: Array mapping saved → original frames
    
    Returns:
        gaps: List of (saved_idx, original_gap) tuples
    """
    gaps = []
    for i in range(len(saved_indices) - 1):
        curr_saved = saved_indices[i]
        next_saved = saved_indices[i+1]
        
        curr_original = source_indices[curr_saved]
        next_original = source_indices[next_saved]
        
        original_gap = next_original - curr_original
        if original_gap > 1:
            gaps.append((curr_saved, original_gap))
    
    return gaps

# Example usage
split_indices = [0, 1, 2, 3, 4, 5]
source_indices = np.load("source_indices.npy")  # [268,269,270,272,273,274]

gaps = check_temporal_continuity(split_indices, source_indices)
print(f"Temporal gaps found: {len(gaps)}")
for saved_idx, gap_size in gaps:
    print(f"  Gap at saved image {saved_idx}→{saved_idx+1} "
          f"(skipped {gap_size-1} original frames)")
# Output:
#   Temporal gaps found: 1
#   Gap at saved image 2→3 (skipped 1 original frame)
```

---

## 📋 Quick Checklist

When implementing Stage 2 training:

- [ ] **Use source_indices to detect temporal gaps**, not saved image numbers
- [ ] **Create sequences from continuous original frames**, then map to saved images
- [ ] **Never assume saved images [0,1,2,3] are temporally continuous**
- [ ] **Use dedicated Stage 2 splits** or generate temporal sequences on-the-fly
- [ ] **Verify chunks with `check_temporal_continuity()`** before training
- [ ] **Test with known gaps** (create artificial gaps in test data)

---

## 📚 Implementation Reference

| Component | File | Key Function |
|-----------|------|--------------|
| Temporal gap detection | `utils/chunking.py` | `find_continuous_sequences(source_indices)` |
| Audio-aware splitting | `utils/chunking.py` | `find_audio_aware_sequences()` |
| Stage 2 pipeline | `data/stage2_data_pipeline.py` | `create_audio_aware_sequences()` |
| Stage 2 dataset | `training/train_stage2.py` | `CharacterAudioVideoDataset` |
| Tests | `tests/test_chunking.py` | `TestTwoStageSequenceDetection` |

---

## 🎓 Summary

1. **Saved images are consecutive** (0, 1, 2, 3...) but **original frames may have gaps** (268, 269, 270, 272...)
2. **source_indices maps saved → original**: Check source_indices to detect temporal gaps
3. **Audio uses saved image indexing**: audio[i] aligns with image i and landmarks[i]
4. **Stage 1 doesn't care**: Frame-independent training, random splits work great
5. **Stage 2 requires continuity**: Must detect and split at temporal gaps before creating chunks
6. **Two-stage solution**: 
   - First: Split at temporal gaps (using source_indices)
   - Second: Split at audio silence gaps (using WebRTC VAD)

**The key insight**: Just because saved image numbers are consecutive doesn't mean the video frames are temporally continuous. Always check source_indices for gaps.

---

**Next Steps**: 
- Read the implementation in `stage2_data_pipeline.py:create_audio_aware_sequences()`
- Run tests: `pytest tests/test_chunking.py::TestTwoStageSequenceDetection -v`
- Check your data: Run `check_temporal_continuity()` on your splits
