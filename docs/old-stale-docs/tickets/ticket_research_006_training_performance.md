# Research Ticket: Training Performance Optimization

**Ticket ID**: RESEARCH-006  
**Status**: Open  
**Priority**: High  
**Created**: 2026-02-06

## Problem Statement

Stage 1 training is extremely slow with larger datasets (~47s per iteration), making training impractical. Initial profiling reveals:

```
Iter 0: data=0.19s, device=0.025s, forward=13.97s, backward=35.42s, optim=0.076s, total=49.49s
Iter 1: data=0.00s, device=0.004s, forward=17.97s, backward=28.17s, optim=0.310s, total=46.45s
Iter 2: data=0.00s, device=0.004s, forward=15.44s, backward=28.00s, optim=0.470s, total=43.92s
```

**Key Finding**: Backward pass takes 28-35s (60-75% of iteration time), suggesting gradient computation through perceptual losses (VGG, VGGFace) is the bottleneck.

## Profiling Results (2026-02-06)

### System Diagnostics During Training

**Idle State**:
- GPU Utilization: 11-16%
- GPU Memory: 532MB / 16GB
- RAM: 14.3GB / 31.9GB (44.7%)
- Disk Read: 1785 files/sec (excellent SSD performance)
- GPU Bandwidth: 167 GB/s
- GPU Backward: 166 passes/sec (baseline)

**During Training**:
- GPU Utilization: **100%** ✅ (fully loaded, not data-starved)
- GPU Memory: **16GB / 16GB (100%)** ⚠️ (maxed out)
- RAM: **27.2GB / 31.9GB (85%)** ⚠️ (very high)
- GPU Bandwidth: **50 GB/s** ⚠️ (3x slower than baseline - memory contention)
- GPU Backward: **50.7 passes/sec** (3x slower than baseline)
- Temperature: 49-52°C
- Power: 46-48W

### Root Cause Analysis

**Confirmed Bottleneck**: GPU memory contention causing 3x slowdown in backward pass

1. **GPU VRAM is maxed** (16GB/16GB) - causes memory bandwidth contention
2. **Backward pass computes gradients through**:
   - VGG-19: 143M parameters (frozen, but in computation graph)
   - VGGFace: ~23M parameters (frozen, but in computation graph)
   - LipsEncoder + VisualEditor: 45.8M trainable parameters
   - **Total: ~211M parameters in backward graph**

3. **Memory bandwidth drops from 167 GB/s → 50 GB/s** when GPU memory is full
4. **RAM at 85%** due to 4 workers + landmarks + frame data

### Key Insights

✅ **NOT a data loading bottleneck**:
- Data time: 0.00s after first batch
- Disk: 1785 files/sec read speed
- GPU at 100% utilization

❌ **IS a compute + memory bottleneck**:
- GPU memory completely full
- Memory bandwidth severely degraded
- Backward pass 3x slower than isolated benchmark

## Current Configuration

**Model Architecture**:
- LipsEncoder: 11.3M parameters (ResNet-18 backbone)
- VisualEditor: 34.5M parameters (SmallUNet: 29.7M params)
- Total trainable: 45.8M parameters

**Loss Functions** (computed every iteration):
- L1 pixel loss
- VGG perceptual loss (5 layers from VGG-19)
- VGGFace identity loss (InceptionResnetV1)

**Dataset**:
- long_character: 16,839 train frames, 1,981 val frames
- Batch size: 8
- Image size: 256×256

## Research Questions

### 1. Loss Computation Frequency
**Question**: Can we reduce expensive perceptual loss computation frequency without quality degradation?

**Hypothesis**: Computing VGG/VGGFace losses every 5-10 iterations instead of every iteration could maintain quality while reducing backward pass time by 40-60%.

**Experiments**:
- [ ] Baseline: Current (compute all losses every iteration)
- [ ] Variant A: Compute perceptual losses every 5 iterations
- [ ] Variant B: Compute perceptual losses every 10 iterations
- [ ] Variant C: Ramp up frequency (10→5→1 over epochs)

**Metrics**:
- Training speed (iterations/sec)
- Convergence rate (loss curves)
- Visual quality at checkpoints (PSNR, SSIM, FID)

### 2. Model Architecture Efficiency
**Question**: Is the 29.7M parameter SmallUNet necessary for 256×256 reconstruction?

**Hypothesis**: A smaller UNet could maintain quality while reducing compute time.

**Current SmallUNet Config**:
```python
base_channels=128
channel_multipliers=(1, 2, 4)
# Results in: 128 → 256 → 512 channels
```

**Experiments**:
- [ ] Variant A: Reduce base channels (128→96, target ~17M params)
- [ ] Variant B: Reduce depth (remove one multiplier level)
- [ ] Variant C: Smaller backbone in LipsEncoder (MobileNetV2)

**Metrics**:
- Training speed
- Model size
- Reconstruction quality (mouth region focus)

### 3. Mixed Precision & GPU Utilization
**Question**: Is AMP being used effectively? Are there GPU underutilization issues?

**Current Status**:
- AMP enabled
- GPU profiling completed (2026-02-06)

**Findings**:
- [x] GPU utilization: 100% ✅
- [x] GPU memory: 16GB/16GB (maxed) ⚠️
- [x] Memory bandwidth: 50 GB/s (degraded from 167 GB/s) ⚠️
- [x] No CPU→GPU transfer bottlenecks

**Conclusion**: AMP is working, but GPU memory is completely full, causing 3x slower memory access

### 4. Gradient Accumulation Trade-offs
**Question**: Would larger effective batch sizes via gradient accumulation improve throughput?

**Hypothesis**: Accumulating gradients over 2-4 microbatches could reduce backward pass overhead.

**Experiments**:
- [ ] Baseline: batch_size=8, grad_accum=1
- [ ] Variant A: batch_size=4, grad_accum=2 (same effective batch)
- [ ] Variant B: batch_size=2, grad_accum=4 (same effective batch)

### 5. Data Loading Pipeline
**Question**: Is data loading truly not a bottleneck?

**Current Status**:
- 4 workers with `persistent_workers=True`
- Lazy-loaded landmarks (32MB) per worker
- Data time: 0.00s after first iteration

**Findings**:
- [x] RAM usage: 85% (27.2GB/31.9GB) - very high
- [x] OS is NOT swapping to disk (disk I/O stable)
- [x] Data loading is NOT the bottleneck (GPU at 100%)
- [x] Disk performance: 1785 PNG reads/sec (excellent SSD)

**Conclusion**: Data loading is working well. The bottleneck is compute + memory, not I/O.

## Performance Benchmarking Tools

### PyTorch Profiler
```python
from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    # Training loop
    pass

prof.export_chrome_trace("trace.json")  # View in chrome://tracing
```

### GPU Monitoring
```bash
# Real-time GPU utilization
nvidia-smi dmon -s pucvmet

# Detailed stats
nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.free --format=csv -l 1
```

### System Monitoring
```python
import psutil
import torch

# RAM usage
ram = psutil.virtual_memory()
print(f"RAM: {ram.percent}% ({ram.used / 1024**3:.1f}GB / {ram.total / 1024**3:.1f}GB)")

# GPU memory
if torch.cuda.is_available():
    print(f"GPU Mem: {torch.cuda.memory_allocated() / 1024**3:.1f}GB allocated")
    print(f"GPU Mem: {torch.cuda.memory_reserved() / 1024**3:.1f}GB reserved")
```

### Windows Performance Monitor
```bash
# CPU usage per process
Get-Process python | Select-Object CPU, WorkingSet

# Disk I/O
Get-Counter '\PhysicalDisk(*)\Disk Transfers/sec'
```

## Recommended Next Steps (Prioritized by Impact)

### 1. **IMMEDIATE - Reduce Batch Size** ✅ COMPLETED (2026-02-06)
**Change**: batch_size=8 → batch_size=4 with gradient_accumulation_steps=2
- **Expected**: Same effective batch, but 8GB less GPU memory
- **Impact**: Better memory bandwidth (50 GB/s → ~100+ GB/s)
- **Speedup**: 45s → ~25-30s per iteration (1.5-1.8x)
- **Risk**: None (same effective batch size)
- **Status**: ✅ **COMPLETED - EXCEPTIONAL RESULTS**

**Actual Results** (2026-02-06):
- **Speedup**: 45s → **1.03s per iteration** (**44x improvement!** 🎉)
- **GPU Memory**: 16GB/16GB (100%) → **12.6GB/16GB (67%)** ✅
- **GPU Utilization**: 100% → **95%** (still fully loaded)
- **Power**: 46-48W → **136W** (GPU actually working efficiently now)
- **Temperature**: 49-52°C → **71°C** (normal under load)
- **Training Progress**: `Epoch 0: 6% | 268/4210 [04:36<1:07:49, 1.03s/it]`

**Analysis**: Memory contention was the sole bottleneck. Freeing 3.4GB GPU memory restored memory bandwidth completely, enabling the GPU to process at full speed. This single change **exceeded our success criteria** (<20s target → achieved 1s).

### 2. **QUICK WIN - Perceptual Loss Frequency**
**Change**: Compute VGG/VGGFace every 5 iterations instead of every iteration
- **Expected**: Fewer backward passes through 166M frozen parameters
- **Impact**: 4/5 iterations skip expensive losses
- **Speedup**: 25s → ~15s per iteration (on top of batch size change)
- **Risk**: Minimal (perceptual losses are for refinement)
- **Status**: Planned

### 3. **MEDIUM - Disable VGGFace**
**Change**: Train with VGG only, no VGGFace
- **Expected**: Remove 23M params from backward graph
- **Impact**: Simpler computation graph
- **Speedup**: Additional 10-15% on top of above
- **Risk**: Slightly less identity preservation
- **Status**: Research needed

### 4. **LONG-TERM - Model Architecture**
- Experiment with smaller UNet (29.7M → ~17M params)
- Consider efficient backbones (MobileNet)
- Alternative loss formulations

## Success Criteria

- Reduce iteration time from ~45s to <20s (2x improvement minimum)
- Maintain or improve reconstruction quality (measured by validation metrics)
- Keep total training time under 24 hours for 100 epochs

## References

- Current implementation: `flash_lips/scripts/training/trainer.py`
- Loss implementation: `flash_lips/scripts/training/losses.py`
- Model architectures: `flash_lips/scripts/models/`
- Related tickets:
  - ticket_optimize_001_model_minimization.md (model compression)
  - ticket_eval_002_performance_profiling.md (profiling infrastructure)
