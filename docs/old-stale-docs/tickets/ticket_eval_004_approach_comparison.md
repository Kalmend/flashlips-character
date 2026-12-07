## Ticket: Approach Comparison Benchmark

**Parent Epic:** `epic_flash_lips.md`  
**Status:** ⏸️ Blocked (waiting for implementations)  
**Priority:** High  
**Dependencies:** E0-4 decision → Implementation → This benchmark  
**Created From:** `ticket_research_001_flashlips.md` (E0-1) — FlashLips research findings

> **Note:** This ticket runs AFTER at least one approach is implemented.
> E0-4 research determines which approach(es) to implement first.
> This benchmark then validates the implementation(s) with real data.

### Objective

Benchmark and compare the three lip-sync approaches to determine optimal strategy:

1. **Fixed-Video PCA** — Per-video preprocessing, fastest inference
2. **Character-Specific** — Train once per character, no per-video preprocessing
3. **General Model** — Works on any video (FlashLips-style, if available)

### Motivation

Need data-driven decision on which approach(es) to implement based on:
- Inference speed (FPS)
- Preprocessing time
- Quality (SyncNet, visual)
- Workflow impact (time to first result)
- Resource requirements (VRAM, storage, training time)

### Benchmark Metrics

#### Performance Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **Inference FPS** | Frames per second at runtime | ≥25 FPS (real-time) |
| **Latency** | Time from audio chunk to frame output | <40ms |
| **VRAM Usage** | GPU memory during inference | <2GB |
| **Model Size** | Checkpoint + assets size | <100MB |

#### Quality Metrics

| Metric | Description | Tool |
|--------|-------------|------|
| **SyncNet Confidence** | Audio-visual sync score | SyncNet model |
| **LipScore** | Lip sync accuracy | From FlashLips eval |
| **FID** | Fréchet Inception Distance | torchmetrics |
| **SSIM** | Structural similarity | skimage |
| **PSNR** | Peak signal-to-noise ratio | skimage |

#### Workflow Metrics

| Metric | Description |
|--------|-------------|
| **Time to First Result** | New video → first lip-synced output |
| **Preprocessing Time** | Per-video preprocessing duration |
| **Training Time** | Initial model training time |
| **Incremental Update** | Time to add new video/action |

### Test Protocol

#### Test Data

```
Test Videos:
├── character_A/
│   ├── training/          # 2-5 hours for character-specific training
│   │   ├── video_001.mp4
│   │   ├── video_002.mp4
│   │   └── ...
│   ├── test_seen/         # Test on videos similar to training
│   │   ├── test_001.mp4
│   │   └── ...
│   └── test_unseen/       # Test on new poses/contexts
│       ├── new_action_001.mp4
│       └── ...
│
├── test_audio/            # Audio clips for cross-audio testing
│   ├── speech_001.wav
│   ├── speech_002.wav
│   └── ...
```

#### Benchmark Scenarios

| Scenario | Description | Purpose |
|----------|-------------|---------|
| **Reconstruction** | Same video, same audio | Baseline quality |
| **Cross-Audio** | Same video, different audio | Core lip-sync quality |
| **New Video** | Unseen video, any audio | Generalization test |
| **Extreme Pose** | Challenging head angles | Robustness test |
| **Different Lighting** | Varied lighting conditions | Robustness test |

### Comparison Matrix

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        APPROACH COMPARISON MATRIX                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Metric                  │ Fixed-Video │ Character-  │ General    │         │
│                          │ PCA         │ Specific    │ (FlashLips)│         │
│  ────────────────────────┼─────────────┼─────────────┼────────────┤         │
│  Inference FPS           │ ???         │ ???         │ ~67-109    │         │
│  Latency (ms)            │ ???         │ ???         │ ~10-15     │         │
│  VRAM (GB)               │ ???         │ ???         │ ~2-4       │         │
│  Model Size (MB)         │ ???         │ ???         │ ~100+      │         │
│  ────────────────────────┼─────────────┼─────────────┼────────────┤         │
│  SyncNet Confidence      │ ???         │ ???         │ ~0.71      │         │
│  Quality (subjective)    │ ???         │ ???         │ High       │         │
│  ────────────────────────┼─────────────┼─────────────┼────────────┤         │
│  Preprocessing (per vid) │ 5-10 min    │ NONE        │ NONE       │         │
│  Training Time           │ Minutes     │ Hours       │ Days       │         │
│  Works on New Video      │ ❌ No       │ ✅ Yes      │ ✅ Yes     │         │
│  ────────────────────────┼─────────────┼─────────────┼────────────┤         │
│  Dataset Required        │ 1 video     │ 1-10 hours  │ 100k+ vids │         │
│  Character-Specific      │ ✅ Yes      │ ✅ Yes      │ ❌ General │         │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Implementation Plan

#### Phase 1: Baseline (Fixed-Video PCA)
- [ ] Implement PCA-based lip-sync (from existing tickets E1-E4)
- [ ] Benchmark on test videos
- [ ] Record all metrics

#### Phase 2: Character-Specific Model
- [ ] Implement character-specific approach (based on E0-4 research)
- [ ] Train on character_A training set
- [ ] Benchmark on same test videos
- [ ] Compare metrics vs PCA baseline

#### Phase 3: General Model (if available)
- [ ] Evaluate FlashLips (if code released) or similar
- [ ] Benchmark on same test videos
- [ ] Compare metrics vs both approaches

#### Phase 4: Analysis & Recommendation
- [ ] Compile comparison matrix with real data
- [ ] Analyze workflow impact
- [ ] Recommend primary approach + use cases for each

### Deliverables

- [ ] Benchmark script: `scripts/eval/approach_benchmark.py`
- [ ] Results data: `output/benchmarks/approach_comparison.json`
- [ ] Comparison report: `scripts/eval/approach_comparison_report.md`
- [ ] Recommendation document with decision matrix

### Acceptance Criteria

- [ ] All three approaches benchmarked (or documented why not possible)
- [ ] All metrics collected for each approach
- [ ] Comparison matrix completed with real data
- [ ] Clear recommendation with rationale
- [ ] Workflow analysis for each approach

### Technical Notes

**Benchmark Environment:**
```yaml
GPU: NVIDIA RTX 3090/4090 or equivalent
VRAM: 24GB
CPU: Modern multi-core
Resolution: 512x512 (standard) and 256x256 (fast mode)
Video FPS: 25 FPS target
```

**Measurement Protocol:**
```python
# Inference speed measurement
def benchmark_inference(model, test_frames, warmup=10, runs=100):
    # Warmup
    for _ in range(warmup):
        model.inference(test_frames[0])
    
    # Timed runs
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(runs):
        model.inference(test_frames[i % len(test_frames)])
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    
    return runs / elapsed  # FPS
```

**Quality Measurement:**
```python
# SyncNet evaluation
syncnet_score = evaluate_syncnet(video_path, audio_path)

# Visual quality
ssim = structural_similarity(original, generated)
psnr = peak_signal_noise_ratio(original, generated)
fid = calculate_fid(original_set, generated_set)
```

### Decision Framework

After benchmarking, use this framework to decide:

```
IF inference_fps >= 25 AND quality >= threshold:
    IF approach == "character_specific" AND no_preprocessing_needed:
        → PREFERRED for production avatars
    ELIF approach == "fixed_video" AND highest_quality:
        → USE for hero shots / highest quality needs
    ELIF approach == "general" AND any_character_needed:
        → USE for ad-hoc / new character testing

SIMPLEST OUTCOME (if character-specific is good enough):
    - Character-Specific as ONLY approach
    - No hybrid complexity needed
    - Single training per character, works everywhere
```

### Potential Project Simplification

**Key insight from FlashLips research:** If character-specific approach achieves acceptable quality, we may not need multiple approaches at all.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    DECISION TREE                                         │
│                                                                          │
│  Character-Specific Quality Assessment                                   │
│         │                                                                │
│         ▼                                                                │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │  Is quality >= Fixed-Video PCA?                                 │    │
│  │         │                                                        │    │
│  │    YES  │                           NO                          │    │
│  │         ▼                           ▼                           │    │
│  │  ┌──────────────────┐    ┌──────────────────────────────┐      │    │
│  │  │ USE ONLY         │    │ HYBRID APPROACH               │      │    │
│  │  │ Character-       │    │                               │      │    │
│  │  │ Specific         │    │ - Character-Specific for      │      │    │
│  │  │                  │    │   rapid iteration             │      │    │
│  │  │ Benefits:        │    │ - Fixed-Video PCA for         │      │    │
│  │  │ - Simple         │    │   hero content                │      │    │
│  │  │ - No per-video   │    │                               │      │    │
│  │  │   preprocessing  │    │ Drawback:                     │      │    │
│  │  │ - One model      │    │ - More complex pipeline       │      │    │
│  │  │ - Easy to add    │    │ - Two systems to maintain     │      │    │
│  │  │   new content    │    │                               │      │    │
│  │  └──────────────────┘    └──────────────────────────────┘      │    │
│  └─────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────┘
```

**Why hybrid might NOT be needed:**
1. Character-specific trains on diverse footage → should handle pose/lighting variation
2. VAE latent space is more flexible than PCA for novel poses
3. Neural decoder can interpolate better than linear reconstruction
4. FlashLips achieves high quality without per-video training

### References

- FlashLips paper: `scripts/research/flashlips_analysis.md`
- Character-specific research: `ticket_research_004_character_specific.md`
- SyncNet benchmark: `ticket_eval_001_syncnet_benchmark.md`
- `epic_flash_lips.md`

---

## Additional Information: Implementation Feasibility

**Date Added:** 2026-01-09  
**Context:** FlashLips research revealed we can implement character-specific approach without waiting for official code.

### Updated Approach Expectations

Based on FlashLips paper analysis, we now have better estimates for character-specific approach:

| Metric | Fixed-Video PCA | Character-Specific (FlashLips-style) | Source |
|--------|-----------------|--------------------------------------|--------|
| Inference FPS | ~100+ (linear) | ~60-100 (neural) | Estimated |
| VRAM | <1GB | ~1-2GB | Estimated |
| Model Size | ~10-20MB | ~50-100MB | Estimated |
| Preprocessing | 5-10 min/video | **NONE** | Architecture |
| Training | Minutes | Hours | Architecture |
| Works on new video | ❌ No | ✅ **Yes** | Architecture |

### Character-Specific Implementation Details

We can implement a **simplified FlashLips** without official code:

**Available Components:**
- ✅ SDXL VAE: `stabilityai/sdxl-vae` (HuggingFace)
- ✅ Audio: mel spectrogram (torchaudio) or wav2vec2 (HuggingFace)
- ✅ Loss functions: All documented in paper
- ✅ Flow matching: Equations provided, libraries available

**To Design Ourselves:**
- Small UNet (~15-30M params instead of ~100M)
- Lips encoder (ResNet-18/34 head)
- Temporal model (TCN or small transformer)

**Estimated Implementation:** ~2-3 weeks for working prototype

### Key Decision Point

**If character-specific quality matches or exceeds fixed-video PCA:**
- Eliminates need for per-video preprocessing pipeline
- Simplifies architecture (one approach instead of hybrid)
- Saves development time on PCA basis construction
- Better workflow for adding new content

**This benchmark becomes critical** for determining project direction.

### Updated Comparison Matrix (Expected)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    EXPECTED COMPARISON (Pre-Benchmark)                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Metric                  │ Fixed-Video │ Character-  │ Notes              │ │
│                          │ PCA         │ Specific    │                    │ │
│  ────────────────────────┼─────────────┼─────────────┼────────────────────┤ │
│  Inference FPS           │ ~100+       │ ~60-100     │ Both real-time     │ │
│  Latency (ms)            │ <10         │ <20         │ Both acceptable    │ │
│  VRAM (GB)               │ <1          │ ~1-2        │ Both practical     │ │
│  Model Size (MB)         │ ~10-20      │ ~50-100     │ Both deployable    │ │
│  ────────────────────────┼─────────────┼─────────────┼────────────────────┤ │
│  Quality (expected)      │ High        │ High        │ TBD via benchmark  │ │
│  Temporal smoothness     │ ?           │ Better?     │ Neural advantage   │ │
│  Novel poses             │ Poor        │ Good        │ VAE generalization │ │
│  ────────────────────────┼─────────────┼─────────────┼────────────────────┤ │
│  Preprocessing (per vid) │ 5-10 min    │ NONE        │ KEY DIFFERENCE     │ │
│  Training Time           │ Minutes     │ Hours       │ One-time cost      │ │
│  Works on New Video      │ ❌ No       │ ✅ Yes      │ KEY DIFFERENCE     │ │
│  ────────────────────────┼─────────────┼─────────────┼────────────────────┤ │
│  Implementation effort   │ ~2 weeks    │ ~2-3 weeks  │ Similar            │ │
│  Complexity              │ Lower       │ Higher      │ But more flexible  │ │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Benchmark Priority

Given the potential to **eliminate hybrid complexity**, this benchmark should focus on:

1. **Quality comparison** — Does character-specific match fixed-video?
2. **Novel pose handling** — How does character-specific perform on unseen poses?
3. **Workflow impact** — Time savings from no preprocessing

If character-specific wins on all counts → **single approach, simpler project**.

---

## Results

**Completed:** _Not yet_

### Benchmark Data

_To be filled after benchmarking_

### Comparison Matrix (Actual)

_To be filled with real measurements_

### Recommendation

**Primary Approach:** _TBD_

**Rationale:**
1. _TBD_

### Use Case Mapping

| Use Case | Recommended Approach | Reason |
|----------|---------------------|--------|
| _TBD_ | _TBD_ | _TBD_ |

---

## Project Direction Impact

**This benchmark will determine project direction:**

| Outcome | Project Direction |
|---------|-------------------|
| Character-specific ≥ Fixed-video quality | **Simplify**: Use character-specific only, drop PCA pipeline |
| Character-specific < Fixed-video quality | **Hybrid**: Character-specific for iteration, PCA for hero content |
| Character-specific fails | **Fallback**: Continue with original PCA approach |

**Expected outcome (based on FlashLips research):** Character-specific should be sufficient, enabling project simplification.

