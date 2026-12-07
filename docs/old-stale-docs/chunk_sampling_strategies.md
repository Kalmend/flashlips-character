# Chunk Sampling Strategies for Stage 2 Training

## The Question

**"Are we taking the same chunks every epoch?"**

Yes - currently we create fixed non-overlapping chunks at dataset initialization, then shuffle their order each epoch. This document explains the trade-offs and recommendations.

---

## Current Implementation: Fixed Non-Overlapping Chunks

### How It Works

Given a continuous sequence of 200 frames `[0, 1, 2, ..., 199]`:

```python
# __init__ creates fixed chunks
chunks = [[0-49], [50-99], [100-149], [150-199]]  # 4 chunks, 50 frames each

# Epoch 1: DataLoader shuffles → [chunk_2, chunk_0, chunk_3, chunk_1]
# Epoch 2: DataLoader shuffles → [chunk_1, chunk_3, chunk_0, chunk_2]
# Epoch 3: DataLoader shuffles → [chunk_3, chunk_1, chunk_2, chunk_0]
```

**Key Properties**:
- ✅ Same chunks every epoch (deterministic)
- ✅ Order changes (shuffled by DataLoader)
- ✅ No overlap between chunks
- ✅ Every frame used exactly once per epoch

### Pros
- **Efficient**: Maximum chunks with no redundancy
- **Clean**: No data leakage between samples
- **Reproducible**: Deterministic epoch size and content
- **Simple**: Easy to reason about and debug

### Cons
- **Limited variety**: Only 4 distinct chunks from 200 frames
- **Boundary sensitivity**: Misses relationships at chunk boundaries
- **Fixed temporal windows**: Can't learn from shifted patterns

---

## Alternative 1: Fixed Overlapping Chunks (Stride-Based)

### How It Works

With 50% overlap (stride=25 frames):

```python
# __init__ creates overlapping chunks
chunks = [
    [0-49],     # chunk 0
    [25-74],    # chunk 1 (overlaps 50% with chunk 0)
    [50-99],    # chunk 2 (overlaps 50% with chunk 1)
    [75-124],   # chunk 3
    [100-149],  # chunk 4
    [125-174],  # chunk 5
    [150-199]   # chunk 6
]  # 7 chunks instead of 4

# Epoch 1: DataLoader shuffles → [chunk_3, chunk_0, chunk_6, ...]
# Epoch 2: DataLoader shuffles → [chunk_1, chunk_5, chunk_2, ...]
```

**Key Properties**:
- ✅ More chunks (~2x with 50% overlap)
- ✅ Still deterministic
- ⚠️ Overlap between chunks (some redundancy)
- ⚠️ Frames used multiple times per epoch

### Pros
- **More samples**: 7 chunks instead of 4 (~75% increase)
- **Better temporal coverage**: Smoother transition learning
- **Still reproducible**: Same chunks every epoch
- **Moderate complexity**: Stride is a simple parameter

### Cons
- **Redundancy**: Same frames appear in multiple chunks
- **Slightly wasteful**: More computation for overlapped regions
- **Still fixed**: Doesn't explore all possible alignments

---

## Alternative 2: Random Chunk Sampling (Your Idea)

### How It Works

**Randomize chunk start positions each epoch**:

```python
# Epoch 1: Random starts → [5-54], [120-169], [80-129], [45-94]
# Epoch 2: Random starts → [15-64], [95-144], [30-79], [165-199,0-14]
# Epoch 3: Random starts → [40-89], [110-159], [70-119], [150-199]
```

**Implementation approach**:
```python
def __getitem__(self, idx):
    # Get the sequence this chunk belongs to
    seq = self.continuous_sequences[idx % len(sequences)]
    
    # Randomly sample a valid start position in this sequence
    max_start = len(seq) - self.chunk_frames
    start_idx = random.randint(0, max_start)
    
    chunk = seq[start_idx:start_idx + self.chunk_frames]
    # ... load audio and frames
```

### Pros
- **Maximum variety**: Different chunks every epoch
- **Full temporal coverage**: Eventually samples all possible alignments
- **Better generalization**: Model sees more diverse patterns
- **Natural augmentation**: Like random cropping for video

### Cons
- **Non-deterministic epoch size**: Can't guarantee all data seen per epoch
- **Potential bias**: Some regions sampled more than others
- **Harder to debug**: Training not reproducible without seed
- **Validation complexity**: How to ensure fair validation?

---

## Detailed Comparison

| Metric | Non-Overlapping (Current) | Fixed Overlap (50%) | Random Sampling |
|--------|---------------------------|---------------------|-----------------|
| **Chunks from 200 frames** | 4 | 7 | ∞ (different each epoch) |
| **Variety** | Low | Medium | High |
| **Redundancy** | None | 50% overlap | Variable |
| **Reproducibility** | Perfect | Perfect | Requires seed |
| **Computation** | Efficient | +75% | Same as non-overlap |
| **Validation strategy** | Straightforward | Straightforward | Requires fixed chunks |
| **Training stability** | Stable | Stable | May be noisy |
| **Data efficiency** | 100% | 150% | ~100% on average |

---

## My Recommendation: Hybrid Approach

**Training**: Random sampling with constraints
**Validation**: Fixed non-overlapping

### Rationale

1. **For Training**: Use random sampling but ensure coverage
   ```python
   train_dataset = CharacterAudioVideoDataset(
       character_name,
       split="train",
       sampling_mode="random",  # Random each epoch
       chunks_per_epoch=len(continuous_sequences) * 2  # 2x coverage
   )
   ```

2. **For Validation**: Use fixed non-overlapping for consistent metrics
   ```python
   val_dataset = CharacterAudioVideoDataset(
       character_name,
       split="val",
       sampling_mode="fixed",  # Same chunks every epoch
       overlap=0.0
   )
   ```

### Implementation Details

```python
class CharacterAudioVideoDataset:
    def __init__(
        self,
        character_name: str,
        split: str = "train",
        sampling_mode: str = "fixed",  # "fixed" or "random"
        overlap: float = 0.0,  # 0.0-0.9 for fixed overlapping
        chunks_per_epoch: Optional[int] = None,  # for random mode
        random_seed: Optional[int] = None,  # for reproducibility
    ):
        # ... existing code ...
        
        if sampling_mode == "fixed":
            # Create fixed chunks (overlapping or non-overlapping)
            stride = int(self.chunk_frames * (1 - overlap))
            self.chunks = self._create_fixed_chunks(stride)
            
        elif sampling_mode == "random":
            # Store sequences, sample randomly in __getitem__
            self.continuous_sequences = continuous_sequences
            self.sampling_mode = "random"
            self._chunks_per_epoch = chunks_per_epoch or len(continuous_sequences)
            self.rng = np.random.RandomState(random_seed)
    
    def __len__(self):
        if self.sampling_mode == "random":
            return self._chunks_per_epoch
        else:
            return len(self.chunks)
    
    def __getitem__(self, idx):
        if self.sampling_mode == "random":
            # Sample random chunk from random sequence
            seq = self.rng.choice(self.continuous_sequences)
            max_start = len(seq) - self.chunk_frames
            start_idx = self.rng.randint(0, max_start + 1)
            chunk = seq[start_idx:start_idx + self.chunk_frames]
        else:
            # Use pre-computed fixed chunk
            chunk = self.chunks[idx]
        
        # ... load and return data
```

---

## Practical Recommendations

### Option A: Start Simple (Current + Small Improvement)
**Best for**: Limited data, want stability

```python
# Training: Fixed 50% overlap
train_dataset = CharacterAudioVideoDataset(
    character_name, split="train",
    sampling_mode="fixed", overlap=0.5
)
# 12 chunks → ~24 chunks

# Validation: Non-overlapping
val_dataset = CharacterAudioVideoDataset(
    character_name, split="val",
    sampling_mode="fixed", overlap=0.0
)
```

**Impact**: 2x more training samples, still deterministic

### Option B: Maximum Augmentation (Your Idea)
**Best for**: Want best generalization, have enough data

```python
# Training: Random sampling
train_dataset = CharacterAudioVideoDataset(
    character_name, split="train",
    sampling_mode="random",
    chunks_per_epoch=100  # Sample 100 random chunks per epoch
)

# Validation: Fixed non-overlapping
val_dataset = CharacterAudioVideoDataset(
    character_name, split="val",
    sampling_mode="fixed", overlap=0.0
)
```

**Impact**: Maximum variety, but non-deterministic training

### Option C: My Personal Recommendation
**Best for**: Balance between stability and variety

```python
# Training: Fixed 50% overlap (first 20 epochs) → Random (remaining epochs)
# Or: Use random sampling with larger chunks_per_epoch

# For now, start with fixed 50% overlap:
train_dataset = CharacterAudioVideoDataset(
    character_name, split="train",
    sampling_mode="fixed", overlap=0.5
)
```

**Rationale**:
- Fixed overlap gives you 2x samples immediately
- Still reproducible and debuggable
- Can switch to random later if needed
- Validation stays consistent

---

## Answer to Your Question

> "If we randomize the chunk start locations from epoch to epoch, will the overlap achieve this?"

**Yes, random sampling achieves maximum variety**, but with trade-offs:

**Random Sampling**:
- ✅ Different chunks every epoch
- ✅ Explores all possible temporal alignments
- ❌ Harder to debug (non-deterministic)
- ❌ Need to carefully handle validation

**Fixed Overlap**:
- ✅ More chunks than non-overlapping (2x with 50%)
- ✅ Still deterministic and reproducible
- ✅ Easier to implement and debug
- ⚠️ Less variety than random (but predictable)

---

## Final Recommendation

**For your current situation (12 chunks)**:

1. **Immediate improvement**: Add fixed 50% overlap
   - Gets you ~24 chunks
   - No complexity added
   - Still reproducible

2. **Future enhancement**: Switch to random sampling when you have more data
   - Implement it now with a flag
   - Use it after you collect more videos
   - Better long-term generalization

**Implementation priority**:
1. ✅ Fixed overlap (simple, immediate benefit)
2. 🔄 Random sampling (more complex, bigger benefit with more data)

Should I implement **Option A (fixed overlap)** first since it's simpler and you mentioned you'll get more data later?
