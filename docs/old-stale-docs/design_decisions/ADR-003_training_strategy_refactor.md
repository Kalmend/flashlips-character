# ADR-003: Training Strategy Refactoring

**Status:** Accepted  
**Date:** 2026-01-23  
**Context:** C1-3 (Visual Editor Training)

---

## Context

During initial implementation of cross-reconstruction training for the Visual Editor, we discovered that computing both self-reconstruction and cross-reconstruction per batch resulted in **~2x training slowdown** compared to self-reconstruction only. This was due to:

1. **2× forward passes** per batch (self + cross)
2. **4× VAE encodes** for loss computation (vs 2× for self-only)
3. **2× perceptual loss** computation (VGG + VGGFace on both branches)
4. **VAE forced to FP32** for stability, doubling compute cost

While the "both per batch" approach offers the best gradient stability and convergence, many users lack the hardware or time to train at 2× slower speeds, especially during development/debugging.

---

## Decision

**Refactor training logic into a Strategy Pattern** with multiple implementations, allowing users to choose the speed/quality trade-off that fits their hardware and use case.

### Strategy Implementations

We use **2 core classes** with a factory for friendly names:

#### Core Classes

1. **`RatioStrategy(ratio)`** — Unified ratio-based strategy
   - `ratio=∞`: Self-only (no cross-recon, fastest, may ignore z_lips)
   - `ratio=1`: Alternating (1 self, 1 cross — **default**)
   - `ratio=3`: 3 self per 1 cross (custom balance)
   - `ratio=0`: Cross-only (experimental, may be unstable)

2. **`BothPerBatchStrategy()`** — Both per batch
   - Every batch computes self + cross, mixes with `CROSS_RECON_WEIGHT`
   - Best quality, slowest (~2× slower)

#### Friendly Names (via `create_strategy()`)

- `"self_only"` → `RatioStrategy(ratio=∞)`
- `"alternate"` → `RatioStrategy(ratio=1)` ← **Default**
- `"ratio"` → `RatioStrategy(ratio=N)` (pass `ratio=N` kwarg)
- `"both"` → `BothPerBatchStrategy()`

This avoids code duplication while keeping the API clean.

### Configuration

```python
# In scripts/models/config.py
VISUAL_EDITOR_CONFIG.TRAINING_STRATEGY = "alternate"  # Default
```

### CLI Override

```bash
# Use alternate strategy (default)
python -m flash_lips.scripts.training.train_stage1 --character test --strategy alternate

# Use both per batch (slowest, best quality)
python -m flash_lips.scripts.training.train_stage1 --character test --strategy both

# Use ratio (3 self, 1 cross)
python -m flash_lips.scripts.training.train_stage1 --character test --strategy ratio
```

---

## Rationale

### Why "Alternate" as Default?

1. **Speed:** Nearly as fast as self-only (no 2× slowdown)
2. **Quality:** Still enforces z_lips usage via cross-reconstruction
3. **Simplicity:** No additional hyperparameters to tune
4. **Empirical precedent:** Many papers alternate tasks per batch successfully

The model still sees both training signals (self + cross), just not in the same gradient step. This prevents oscillation between "good at self" vs "good at cross" over epochs.

### Epoch Rotation for Fair Exposure

**Problem:** With consistent dataset ordering across epochs, batches at the same position always see the same strategy (e.g., batch 0 always does self-recon).

**Solution:** Rotate the pattern by 1 each epoch using `effective_idx = batch_idx + epoch`.

Example (ratio=1, alternate):
- **Epoch 0:** B0→self, B1→cross, B2→self, B3→cross, ...
- **Epoch 1:** B0→cross, B1→self, B2→cross, B3→self, ...
- **Epoch 2:** B0→self, B1→cross, ...

Every sample sees both strategies over 2 epochs.

For custom ratios (e.g., ratio=3), the pattern rotates such that every sample experiences the full cycle (3 self + 1 cross) over 4 epochs.

### Why Keep "Both" Strategy?

Preserved for users with ample hardware or when maximum convergence stability is needed. The "both per batch" approach may converge faster in epochs (even if slower in wall-clock time) and provides the strongest disentanglement signal.

### Why Strategy Pattern?

- **Clean separation of concerns:** Training logic vs loss computation
- **Easy to extend:** New strategies can be added without modifying `trainer.py`
- **Testable:** Each strategy is independently testable
- **Preserves research artifacts:** "Both" strategy logic isn't lost, just moved to a module

---

## Implementation

### Files Changed

1. **`scripts/training/training_strategy.py`** (NEW)
   - `TrainingStrategy` abstract base class
   - `RatioStrategy` (handles self-only, alternate, and custom ratios)
   - `BothPerBatchStrategy` (both per batch, fundamentally different)
   - `create_strategy()` factory function (maps friendly names to implementations)

2. **`scripts/training/trainer.py`**
   - Added `training_strategy` parameter to `__init__` and `from_checkpoints`
   - Replaced hard-coded "both per batch" logic with `self.strategy.compute_losses()`
   - Kept `_compute_cross_recon_loss()` as a helper method (strategies use it)

3. **`scripts/training/train_stage1.py`**
   - Added `training_strategy` parameter to `train_stage1()`
   - Added `--strategy` CLI argument

4. **`scripts/models/config.py`**
   - Added `VISUAL_EDITOR_CONFIG.TRAINING_STRATEGY = "alternate"`

### Backward Compatibility

Existing code that doesn't specify a strategy will default to `"alternate"` (from config). No breaking changes.

---

## Consequences

### Positive

1. **Faster default training** (~2× speedup vs previous implementation)
2. **Flexibility** for different hardware/time budgets
3. **Preserved research artifacts** (both-per-batch logic still available)
4. **Better testing** (can isolate and test each strategy independently)
5. **Clear documentation** of trade-offs

### Negative

1. **More code complexity** (strategy abstraction adds indirection)
2. **Potential confusion** for users unfamiliar with the trade-offs
3. **Validation needed** to confirm "alternate" achieves similar quality to "both"

### Mitigation

- Document strategies clearly in config and CLI help
- Default to "alternate" (good balance)
- Provide examples in docs for when to use each strategy

---

## Testing Plan

1. **Unit tests** for each strategy (mock models, verify forward/loss calls)
2. **Integration test** comparing strategies on same dataset:
   - Train for N epochs with "self_only", "alternate", "both"
   - Compare final validation loss, z_lips usage (via manual test), and training time
3. **Regression test** ensuring "alternate" prevents z_lips ignoring (same as "both")

---

## Future Work

- **Hybrid schedule:** Start with "alternate" for fast convergence, switch to "both" for final fine-tuning
- **Adaptive strategy:** Automatically switch strategies based on detected z_lips usage
- **Benchmark results:** Publish empirical comparison of strategies on standard dataset

---

## References

- ADR-002: Cross-Reconstruction Training (rationale for cross-recon necessity)
- FlashLips paper: Uses cross-identity training (analogous to our cross-frame)
- Strategy Pattern: Design Patterns (Gang of Four)
