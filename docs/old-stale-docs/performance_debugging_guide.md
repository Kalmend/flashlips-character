# Performance Debugging Guide

## Quick Diagnostics

### 1. Run System Diagnostics
```bash
python -m flash_lips.scripts.utils.diagnose_performance
```

This will test:
- Disk I/O speed (PNG read/write)
- GPU compute performance
- DataLoader throughput with different worker counts
- RAM/GPU utilization
- Common bottleneck detection

### 2. Monitor GPU in Real-Time
```bash
# Windows PowerShell
nvidia-smi dmon -s pucvmet

# Or detailed stats every 1 second
nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.free,temperature.gpu --format=csv -l 1
```

**What to look for:**
- **GPU Utilization < 50%**: Data loading bottleneck
- **GPU Utilization > 90%**: GPU compute bottleneck (good!)
- **Memory Used > 90%**: Reduce batch size

### 3. Monitor RAM Usage
```bash
# PowerShell
Get-Process python | Select-Object ProcessName, WorkingSet, CPU

# Or use Task Manager
```

**What to look for:**
- WorkingSet > 80% of total RAM: Risk of swapping to disk
- Steadily increasing: Memory leak

### 4. Profile Training with PyTorch Profiler

Add to your training script:

```python
from flash_lips.scripts.utils import PerformanceMonitor

monitor = PerformanceMonitor()
monitor.start_profiling()

# Training loop - run just a few iterations
for i, batch in enumerate(train_loader):
    if i >= 10:  # Profile first 10 iterations
        break
    # ... training code ...

monitor.stop_profiling()
monitor.print_report()
monitor.export_chrome_trace('trace.json')
```

Then open `chrome://tracing` in Chrome and load `trace.json` to see:
- Timeline of CPU/GPU operations
- Which operations are slowest
- CPU→GPU memory transfers
- Kernel launch overhead

### 5. Check System Stats During Training

```python
from flash_lips.scripts.utils import PerformanceMonitor

monitor = PerformanceMonitor()

# During training
monitor.print_system_stats()
```

## Common Issues & Solutions

### Issue: Iteration time = 45s, backward pass = 28s

**Diagnosis**: Expensive perceptual losses (VGG, VGGFace) computed every iteration

**Solutions**:
1. Compute perceptual losses every 5-10 iterations:
   ```python
   if batch_idx % 5 == 0:
       vgg_loss = criterion.vgg_loss(pred, target)
   else:
       vgg_loss = 0
   ```

2. Reduce loss weights (faster convergence with lower quality):
   ```python
   criterion = VisualEditorLoss(
       use_vgg=True,
       use_vggface=False,  # Disable VGGFace
       vgg_weight=0.5       # Reduce VGG weight
   )
   ```

3. Use smaller model:
   ```python
   visual_editor = VisualEditor(
       base_channels=96,  # Down from 128
       # Results in ~17M params instead of 29M
   )
   ```

### Issue: data=5.0s per iteration

**Diagnosis**: Disk I/O bottleneck

**Solutions**:
1. Enable frame caching (if RAM allows):
   ```python
   cache_frames_in_memory=True  # Already implemented
   ```

2. Reduce workers if on HDD:
   ```python
   num_workers=2  # Less seeking on HDD
   ```

3. Move data to SSD

### Issue: GPU utilization < 50%

**Diagnosis**: GPU waiting for data

**Solutions**:
1. Increase `prefetch_factor`:
   ```python
   DataLoader(..., prefetch_factor=4)  # Up from 2
   ```

2. Increase batch size (if GPU memory allows)

3. Enable frame caching to eliminate disk I/O

### Issue: RAM > 90%, system very slow

**Diagnosis**: System swapping to disk (virtual memory)

**Solutions**:
1. Disable frame caching:
   ```python
   cache_frames_in_memory=False
   ```

2. Reduce num_workers:
   ```python
   num_workers=2  # Each worker uses memory
   ```

3. Close other applications

### Issue: GPU memory OOM

**Diagnosis**: Batch size too large for GPU

**Solutions**:
1. Reduce batch size:
   ```bash
   --batch-size 4  # Down from 8
   ```

2. Enable gradient accumulation:
   ```python
   gradient_accumulation_steps=2  # Effective batch stays same
   ```

## Performance Profiling Workflow

1. **Baseline**: Run diagnostics
   ```bash
   python -m flash_lips.scripts.utils.diagnose_performance
   ```

2. **Monitor**: Start training with monitoring
   ```bash
   # Terminal 1: Training
   python -m flash_lips.scripts.training.train_stage1 --character long_character
   
   # Terminal 2: GPU monitoring
   nvidia-smi dmon -s pucvmet
   ```

3. **Profile**: Add PyTorch profiler for detailed analysis
   ```python
   monitor.start_profiling()
   # ... train 10 iterations ...
   monitor.stop_profiling()
   monitor.export_chrome_trace('trace.json')
   ```

4. **Analyze**: Open trace in Chrome
   - Look for large gaps between operations
   - Check CPU→GPU transfer times
   - Identify slowest kernels

5. **Optimize**: Implement fixes and re-measure

## Key Metrics to Track

| Metric | Good | Warning | Bad |
|--------|------|---------|-----|
| **GPU Utilization** | >80% | 50-80% | <50% |
| **GPU Memory** | 50-80% | 80-95% | >95% |
| **RAM Usage** | <70% | 70-85% | >85% |
| **Data Load Time** | <0.5s | 0.5-2s | >2s |
| **Disk Read Speed** | >100 files/s | 50-100 | <50 |

## Reference

- Research ticket: `dev_doc/Tickets/ticket_research_006_training_performance.md`
- Performance monitor: `flash_lips/scripts/utils/performance_monitor.py`
- Diagnostics: `flash_lips/scripts/utils/diagnose_performance.py`
