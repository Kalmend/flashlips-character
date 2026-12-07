## Ticket: Hardware Tier Configs (Low / Medium / High)

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Planned  
**Priority:** Medium — enables reliable tests across GPUs

### Objective
Define and implement hardware-tiered configs (low/medium/high) for Stage 1 tests and training defaults, so VRAM and speed expectations scale to the machine instead of failing on capable-but-smaller GPUs.

### Background
Recent test failures indicate the current thresholds assume high-end hardware:

- `test_vram_under_limit` failed at **18.7 GB** peak vs **12 GB** limit (batch_size=8).
- `test_inference_speed` failed at **11.8 FPS** vs **30 FPS** minimum.

These are likely hardware limitations rather than functional bugs, and the test thresholds should be tier-aware.

### Scope
1. **Define hardware tiers**
   - Low: <= 8 GB VRAM or mid-range GPUs
   - Medium: 10-16 GB VRAM
   - High: 20+ GB VRAM
   - Provide explicit thresholds for batch size, FPS, and memory limits per tier

2. **Config structure**
   - Add a config module (or JSON/YAML) with tiered settings
   - Example keys:
     - `batch_size_stage1`
     - `max_vram_mb`
     - `min_fps`
     - `use_amp`
     - `warmup_iters`

3. **Tier detection**
   - Auto-detect GPU VRAM and map to a tier
   - Allow manual override via env var (e.g., `LIPSYNC_HW_TIER=low|medium|high`)

4. **Test alignment**
   - Update `test_vram_under_limit` and `test_inference_speed` to use the tier config
   - Include reason for skip/xfail if hardware doesn’t meet minimum tier requirements

5. **Documentation**
   - Add a short section in `dev_doc/Blendshape lipsync/models/dev guide.md`
   - Include a table of tier thresholds and recommended GPU classes

### Out of Scope
- Reducing model size or architecture changes
- Performance optimizations (xFormers, Torch compile, etc.)

### Deliverables
- `flash_lips/scripts/config/hardware_tiers.py` (or equivalent)
- Updated `flash_lips/scripts/tests/test_visual_editor.py`
- Documentation update in `dev_doc/Blendshape lipsync/models/dev guide.md`

### Acceptance Criteria
- [ ] Tiered config exists and is used by VRAM/FPS tests
- [ ] Tests no longer fail due to hardware tier mismatch
- [ ] Manual override via env var works
- [ ] Docs describe tiers and expected outcomes

### References
- Failing tests in `scripts/tests/test_visual_editor.py` (VRAM + FPS)
- Epic: `epic_flash_lips.md`
