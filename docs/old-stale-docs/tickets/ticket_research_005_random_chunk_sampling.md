# Research Ticket: Random Chunk Sampling for Stage 2 Training

**Ticket ID**: R0-5  
**Type**: Research / Enhancement  
**Priority**: Low  
**Status**: Proposed  
**Created**: 2026-02-04  

---

## Objective

Research and evaluate whether **random chunk sampling** improves Stage 2 (Audio-to-Lips Predictor) training results compared to the current **fixed overlapping chunks** approach.

---

## Background

### Current Implementation (Fixed Overlap)

Stage 2 currently uses **fixed overlapping chunks** with configurable stride:

```python
# Example: 50% overlap
train_dataset = CharacterAudioVideoDataset(
    character_name,
    split="train",
    chunk_overlap=0.5  # Creates chunks at fixed positions with 50% overlap
)
```

**Properties**:
- ✅ Deterministic (same chunks every epoch)
- ✅ Reproducible results
- ✅ Easy to debug
- ✅ ~2x more training samples with 50% overlap
- ⚠️ Limited variety (fixed temporal windows)

### Proposed Alternative (Random Sampling)

Sample **random chunk start positions** from continuous sequences each epoch:

```python
# Pseudocode
def __getitem__(self, idx):
    seq = random.choice(self.continuous_sequences)
    max_start = len(seq) - chunk_frames
    start = random.randint(0, max_start)
    chunk = seq[start:start + chunk_frames]
    # ... load audio and frames
```

**Properties**:
- ✅ Maximum variety (different chunks every epoch)
- ✅ Full temporal coverage over training
- ✅ Natural data augmentation
- ⚠️ Non-deterministic (requires seed for reproducibility)
- ⚠️ More complex validation strategy

---

## Research Questions

### 1. Generalization Performance

**Question**: Does random sampling improve model generalization compared to fixed overlap?

**Metrics**:
- Validation loss convergence
- Test set performance
- Audio-visual sync metrics (from SyncNet)
- Subjective quality (human evaluation)

**Hypothesis**: Random sampling should provide better temporal coverage and reduce overfitting to fixed temporal windows.

### 2. Training Stability

**Question**: Does random sampling introduce training instability or noise?

**Metrics**:
- Loss curve smoothness
- Gradient variance across epochs
- Convergence speed (epochs to reach target loss)

**Hypothesis**: Random sampling may introduce slight noise but should converge to similar or better final performance.

### 3. Data Efficiency

**Question**: With limited data (e.g., 12-50 chunks), does random sampling help or hurt?

**Metrics**:
- Compare fixed 50% overlap vs random sampling at different data scales
- Measure effective data coverage (unique chunk positions seen)

**Hypothesis**: Random sampling benefits large datasets more; fixed overlap may be better for small datasets.

### 4. Implementation Complexity

**Question**: What are the practical challenges of implementing random sampling?

**Considerations**:
- Validation strategy (fixed chunks for consistent metrics)
- Reproducibility (seeding requirements)
- Debugging difficulty (non-deterministic failures)
- Code maintainability

---

## Experiment Design

### Phase 1: Controlled Comparison

**Setup**:
- Use same character dataset (e.g., test_character)
- Train 3 models with identical hyperparameters:
  1. **Baseline**: Fixed non-overlapping (current default with overlap=0.0)
  2. **Current**: Fixed 50% overlap (overlap=0.5)
  3. **Proposed**: Random sampling

**Training**:
- 50 epochs each
- Same batch size, learning rate, architecture
- Same validation set (fixed non-overlapping chunks)

**Evaluation**:
- Track validation loss curves
- Measure final test performance
- Calculate SyncNet metrics
- Manual quality assessment (5 test clips per model)

### Phase 2: Ablation Study

Test random sampling variations:
- Different chunks_per_epoch settings (1x, 2x, 4x base chunks)
- With/without minimum chunk spacing constraint
- Different random seeds (check stability)

### Phase 3: Scale Testing

Test on datasets of different sizes:
- Small: 10-20 chunks (current test_character)
- Medium: 50-100 chunks
- Large: 200+ chunks

---

## Implementation Sketch

### Dataset Modifications

```python
class CharacterAudioVideoDataset:
    def __init__(
        self,
        character_name: str,
        split: str = "train",
        sampling_mode: str = "fixed",  # "fixed" or "random"
        chunk_overlap: float = 0.5,    # For fixed mode
        chunks_per_epoch: Optional[int] = None,  # For random mode
        random_seed: Optional[int] = None,
    ):
        # ... existing initialization ...
        
        if sampling_mode == "fixed":
            # Current implementation
            stride = int(self.chunk_frames * (1 - chunk_overlap))
            self.chunks, _ = create_continuous_chunks(
                self.frame_indices,
                chunk_size=self.chunk_frames,
                stride=stride
            )
            self.sampling_mode = "fixed"
            
        elif sampling_mode == "random":
            # Store sequences for random sampling
            _, self.continuous_sequences = create_continuous_chunks(
                self.frame_indices,
                chunk_size=self.chunk_frames
            )
            self.sampling_mode = "random"
            self._chunks_per_epoch = chunks_per_epoch or len(self.continuous_sequences)
            self.rng = np.random.RandomState(random_seed)
    
    def __len__(self):
        if self.sampling_mode == "random":
            return self._chunks_per_epoch
        else:
            return len(self.chunks)
    
    def __getitem__(self, idx):
        if self.sampling_mode == "random":
            # Sample random sequence
            seq = self.rng.choice(self.continuous_sequences)
            
            # Sample random start position
            max_start = len(seq) - self.chunk_frames
            start_idx = self.rng.randint(0, max_start + 1)
            chunk_frame_indices = seq[start_idx:start_idx + self.chunk_frames]
        else:
            # Use pre-computed fixed chunk
            chunk_frame_indices = self.chunks[idx]
        
        # ... load audio and frames (same as before)
```

### Training Script Update

```python
# Add CLI argument
parser.add_argument(
    "--sampling-mode",
    type=str,
    default="fixed",
    choices=["fixed", "random"],
    help="Chunk sampling mode (fixed or random)"
)
parser.add_argument(
    "--random-seed",
    type=int,
    default=None,
    help="Random seed for reproducibility (random mode only)"
)

# Pass to dataset
train_dataset = CharacterAudioVideoDataset(
    character_name,
    split="train",
    sampling_mode=args.sampling_mode,
    chunk_overlap=args.chunk_overlap if args.sampling_mode == "fixed" else 0.0,
    random_seed=args.random_seed
)

# Validation always uses fixed mode
val_dataset = CharacterAudioVideoDataset(
    character_name,
    split="val",
    sampling_mode="fixed",
    chunk_overlap=0.0
)
```

---

## Success Criteria

### Minimum Viable Result

Random sampling is considered **viable** if:
- ✅ Converges to similar or better validation loss than fixed 50% overlap
- ✅ No significant training instability (loss variance < 2x fixed mode)
- ✅ Implementation is maintainable and debuggable

### Recommended for Adoption

Random sampling should **replace fixed overlap** if:
- ✅ Improves final test performance by >5%
- ✅ Improves SyncNet metrics by >3%
- ✅ Better subjective quality in manual evaluation
- ✅ Benefits scale with dataset size

### Keep Current Approach

Stick with **fixed overlap** if:
- ❌ Random sampling shows no significant benefit
- ❌ Introduces training instability or debugging difficulty
- ❌ Benefits only appear with very large datasets (>500 chunks)

---

## Risks and Mitigation

| Risk | Impact | Mitigation |
|------|--------|------------|
| **Non-deterministic training** | Hard to reproduce bugs | Require random seed for all experiments |
| **Validation strategy complexity** | Inconsistent metrics | Always use fixed chunks for validation/test |
| **Increased debugging difficulty** | Slower development | Implement detailed logging of chunk indices |
| **No clear benefit** | Wasted effort | Start with small-scale pilot (1-2 characters) |

---

## Timeline

- **Phase 1** (1-2 weeks): Implement and run controlled comparison
- **Phase 2** (1 week): Ablation studies if Phase 1 shows promise
- **Phase 3** (1 week): Scale testing if Phase 2 confirms benefits
- **Decision**: Adopt, reject, or defer based on results

---

## Dependencies

- Requires completed Stage 2 implementation ✅
- Requires multiple character datasets for scale testing ⚠️ (currently limited data)
- Requires SyncNet evaluation setup (from ticket E0-1)

---

## Related Work

### Similar Approaches in Literature

1. **Video frame sampling**: Random temporal cropping commonly used in video understanding tasks
2. **Audio augmentation**: Random audio segment selection for speech recognition
3. **FlashLips approach**: Uses fixed non-overlapping chunks (no overlap or randomization)

### Expected Outcome

Random sampling is a standard augmentation technique in temporal learning. We expect:
- **Likely benefit**: Improved generalization with sufficient data
- **Likely cost**: Slightly more complex implementation and debugging
- **Recommended strategy**: Start with fixed overlap (current), switch to random when data scales up

---

## Deliverables

1. ✅ Implementation of random sampling mode
2. Experiment results (loss curves, metrics, comparisons)
3. Recommendations (adopt/reject/defer with justification)
4. Updated documentation if adopted
5. Example training commands for both modes

---

## References

- [`chunk_sampling_strategies.md`](../Blendshape lipsync/chunk_sampling_strategies.md) - Current analysis
- [`train_stage2.py`](../../flash_lips/scripts/training/train_stage2.py) - Training implementation
- [`chunking.py`](../../flash_lips/scripts/utils/chunking.py) - Chunking utilities

---

## Notes

This is a **low-priority research ticket** because:
- Current fixed overlap already provides 2x data augmentation
- Limited training data makes benefits unclear
- Implementation is straightforward but validation strategy needs care

**Recommendation**: Keep current fixed overlap approach until:
1. Multiple character datasets are available (>100 chunks per character)
2. Fixed overlap shows signs of overfitting to temporal patterns
3. Development bandwidth allows for proper evaluation

---

**Status**: Proposed (not started)  
**Next Action**: Defer until more training data is available or fixed overlap shows limitations
