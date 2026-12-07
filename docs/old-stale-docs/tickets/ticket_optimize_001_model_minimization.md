## Ticket: Model Size & Performance Minimization (Post-MVP)

<!--
TEMPLATE INSTRUCTIONS:
- Use for refactoring, code cleanup, performance improvements
- Document the current state and why it's problematic
- Explain the improved state clearly
-  If this ticket has a Parent Epic, ADD IT to the epic's "Deliverables & Tickets" table!
-->

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Planned  
**Priority:** Low (Post-MVP)

### Objective
Reduce the size and runtime cost of the character-specific models (Stage 1 and Stage 2) while preserving lip-sync quality within acceptable thresholds.

### Background
The current Stage 1 configuration (reference backbone, UNet, z_lips projection) is sized conservatively to ensure quality for the MVP. For character-specific use, we can likely shrink model capacity substantially. This optimization is deferred until after MVP completion.

### Current State (Problem)

```python
# Current defaults (conservative, not optimized for size)
REF_BACKBONE_CHANNELS = 256
Z_LIPS_SPATIAL_CHANNELS = 64
UNET_BASE_CHANNELS = 128
UNET_CHANNEL_MULTS = (1, 2, 4)
Z_LIPS_DIM = 64
```

**Issues with current approach:**
1. Over-provisioned capacity for single-character modeling
2. Higher VRAM and latency than necessary for real-time targets
3. No built-in size presets or ablation framework

### Proposed Solution

1. **Add model size presets** (baseline / small / tiny)
   - Expose in config and CLI flags
   - Keep defaults as baseline until validated

2. **Reduce Stage 1 capacity** (safe first cuts)
   - `REF_BACKBONE_CHANNELS`: 256  128
   - `Z_LIPS_SPATIAL_CHANNELS`: 64  32
   - `UNET_BASE_CHANNELS`: 128  96 (or 64)
   - `UNET_CHANNEL_MULTS`: (1,2,4)  (1,2,3) or (1,2)

3. **Optional reduction** (moderate risk)
   - `Z_LIPS_DIM`: 64  32

4. **Benchmark and validate**
   - Re-run performance profiling (FPS, VRAM)
   - Re-run quality gates (SyncNet, manual tests)

### Affected Files
- `flash_lips/scripts/models/config.py`  add presets and flags
- `flash_lips/scripts/models/visual_editor.py`  consume presets
- `flash_lips/scripts/models/reference_backbone.py`  reduced channels
- `flash_lips/scripts/models/small_unet.py`  reduced channels
- `flash_lips/scripts/training/train_stage1.py`  config selection
- `flash_lips/scripts/training/train_stage2.py` (if exists)  align z_lips dim
- `dev_doc/Tickets/ticket_eval_002_performance_profiling.md`  benchmark results

### Acceptance Criteria
- [ ] At least one smaller preset implemented ("small" or "tiny")
- [ ] Training completes without instability on reduced config
- [ ] Inference FPS improves vs baseline (target: +25% or more)
- [ ] VRAM usage decreases vs baseline (target: -25% or more)
- [ ] Quality gates pass or degrade within agreed tolerance
- [ ] Manual cross-reconstruction still shows correct mouth transfer

### Testing Plan  Required

**Automated Tests:**
- Existing test suite passes with new presets
- New unit tests (if needed) validate preset selection and shape consistency

**Manual Verification:**
- Run manual test runner for Stage 1 and verify mouth transfer
- Compare output artifacts between baseline and smaller preset

### Out of Scope
- Replacing SDXL VAE with a smaller VAE
- Quantization or distillation
- Multi-character generalization

### References
- `dev_doc/Design decisions/ADR-002_cross_reconstruction_training.md`
- `dev_doc/Tickets/ticket_eval_002_performance_profiling.md`

---

## Implementation Notes

<!-- Fill this section when complete -->

### Summary

### Files Changed

### How to Verify

### Follow-up Work
| Item | Description | Priority |
|------|-------------|----------|
| 1 | | |
