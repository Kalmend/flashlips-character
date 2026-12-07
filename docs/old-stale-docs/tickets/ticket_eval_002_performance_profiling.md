## Ticket: FPS, Latency, and VRAM Profiling

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Planned

### Objective

Implement comprehensive performance profiling to measure FPS, per-frame latency, VRAM usage, and identify optimization opportunities.

### Background

The primary goal of the blendshape architecture is **real-time performance**. We need rigorous profiling to:
1. Verify we meet the ≥25 FPS target
2. Identify bottlenecks for optimization
3. Compare against LatentSync baseline
4. Report performance metrics for go/no-go decisions

### Scope

1. **Timing Profiler**
   - Per-component timing breakdown
   - Statistical analysis (mean, std, p95, p99)
   
   ```python
   class PipelineProfiler:
       """Profile pipeline performance."""
       
       def __init__(self):
           self.timings = defaultdict(list)
           self._current_frame = {}
       
       @contextmanager
       def measure(self, component_name: str):
           """Context manager for timing a component."""
           start = time.perf_counter()
           yield
           elapsed = time.perf_counter() - start
           self.timings[component_name].append(elapsed * 1000)  # ms
           self._current_frame[component_name] = elapsed * 1000
       
       def start_frame(self):
           """Mark start of new frame."""
           self._current_frame = {}
       
       def end_frame(self):
           """Record frame total."""
           total = sum(self._current_frame.values())
           self.timings['total_frame'].append(total)
       
       def get_stats(self) -> Dict[str, Dict[str, float]]:
           """Get statistical summary."""
           stats = {}
           for component, times in self.timings.items():
               times_arr = np.array(times)
               stats[component] = {
                   'mean_ms': np.mean(times_arr),
                   'std_ms': np.std(times_arr),
                   'min_ms': np.min(times_arr),
                   'max_ms': np.max(times_arr),
                   'p50_ms': np.percentile(times_arr, 50),
                   'p95_ms': np.percentile(times_arr, 95),
                   'p99_ms': np.percentile(times_arr, 99),
               }
           return stats
       
       def get_fps(self) -> float:
           """Calculate achieved FPS."""
           if 'total_frame' not in self.timings:
               return 0.0
           mean_ms = np.mean(self.timings['total_frame'])
           return 1000.0 / mean_ms if mean_ms > 0 else 0.0
   ```

2. **VRAM Monitor**
   - Track GPU memory usage over time
   - Identify memory leaks
   
   ```python
   class VRAMMonitor:
       """Monitor GPU memory usage."""
       
       def __init__(self, device: str = "cuda:0"):
           self.device = device
           self.samples = []
       
       def sample(self, label: str = "") -> Dict[str, float]:
           """Record current VRAM state."""
           torch.cuda.synchronize(self.device)
           
           allocated = torch.cuda.memory_allocated(self.device) / 1e9  # GB
           reserved = torch.cuda.memory_reserved(self.device) / 1e9
           max_allocated = torch.cuda.max_memory_allocated(self.device) / 1e9
           
           sample = {
               'timestamp': time.time(),
               'label': label,
               'allocated_gb': allocated,
               'reserved_gb': reserved,
               'max_allocated_gb': max_allocated,
           }
           self.samples.append(sample)
           return sample
       
       def reset_peak(self):
           """Reset peak memory tracking."""
           torch.cuda.reset_peak_memory_stats(self.device)
       
       def get_summary(self) -> Dict[str, float]:
           """Get memory usage summary."""
           return {
               'peak_allocated_gb': max(s['allocated_gb'] for s in self.samples),
               'peak_reserved_gb': max(s['reserved_gb'] for s in self.samples),
               'mean_allocated_gb': np.mean([s['allocated_gb'] for s in self.samples]),
               'final_allocated_gb': self.samples[-1]['allocated_gb'] if self.samples else 0,
           }
   ```

3. **Benchmark Suite**
   - Standardized benchmark scenarios
   - Comparison with LatentSync baseline
   
   ```python
   class BenchmarkSuite:
       """Run standardized benchmarks."""
       
       def __init__(self, pipeline, latentsync_pipeline=None):
           self.pipeline = pipeline
           self.latentsync = latentsync_pipeline
           self.results = {}
       
       def run_all(
           self,
           test_video: str,
           test_audio: str,
           warmup_frames: int = 10,
           benchmark_frames: int = 100
       ) -> Dict[str, Any]:
           """Run full benchmark suite."""
           
           results = {
               'test_video': test_video,
               'test_audio': test_audio,
               'timestamp': datetime.now().isoformat(),
           }
           
           # Warmup
           print("Warming up...")
           self._warmup(test_video, test_audio, warmup_frames)
           
           # Blendshape pipeline benchmarks
           print("Benchmarking blendshape pipeline...")
           results['blendshape'] = self._benchmark_pipeline(
               self.pipeline, test_video, test_audio, benchmark_frames
           )
           
           # LatentSync baseline (if available)
           if self.latentsync:
               print("Benchmarking LatentSync baseline...")
               results['latentsync'] = self._benchmark_pipeline(
                   self.latentsync, test_video, test_audio, benchmark_frames
               )
               results['speedup'] = (
                   results['latentsync']['mean_frame_ms'] / 
                   results['blendshape']['mean_frame_ms']
               )
           
           return results
       
       def _benchmark_pipeline(
           self, 
           pipeline, 
           video_path: str, 
           audio_path: str,
           n_frames: int
       ) -> Dict[str, float]:
           """Benchmark a single pipeline."""
           profiler = PipelineProfiler()
           vram_monitor = VRAMMonitor()
           
           vram_monitor.reset_peak()
           vram_monitor.sample("before")
           
           # Run pipeline with profiling
           # (Implementation depends on pipeline interface)
           
           vram_monitor.sample("after")
           
           return {
               **profiler.get_stats()['total_frame'],
               'fps': profiler.get_fps(),
               **vram_monitor.get_summary(),
           }
   ```

4. **Performance Report Generation**
   
   ```python
   def generate_report(
       results: Dict[str, Any],
       output_path: str
   ) -> None:
       """Generate human-readable performance report."""
       
       report = []
       report.append("=" * 60)
       report.append("BLENDSHAPE LIP-SYNC PERFORMANCE REPORT")
       report.append("=" * 60)
       report.append(f"Date: {results['timestamp']}")
       report.append(f"Test video: {results['test_video']}")
       report.append("")
       
       # Blendshape results
       blend = results['blendshape']
       report.append("BLENDSHAPE PIPELINE:")
       report.append(f"  FPS: {blend['fps']:.1f}")
       report.append(f"  Mean frame time: {blend['mean_ms']:.2f}ms")
       report.append(f"  P95 frame time: {blend['p95_ms']:.2f}ms")
       report.append(f"  Peak VRAM: {blend['peak_allocated_gb']:.2f}GB")
       report.append("")
       
       # Comparison if available
       if 'latentsync' in results:
           latent = results['latentsync']
           report.append("LATENTSYNC BASELINE:")
           report.append(f"  FPS: {latent['fps']:.1f}")
           report.append(f"  Mean frame time: {latent['mean_ms']:.2f}ms")
           report.append(f"  Peak VRAM: {latent['peak_allocated_gb']:.2f}GB")
           report.append("")
           report.append(f"SPEEDUP: {results['speedup']:.1f}x")
       
       # Pass/fail
       report.append("")
       report.append("PASS/FAIL CRITERIA:")
       fps_pass = blend['fps'] >= 25.0
       vram_pass = blend['peak_allocated_gb'] <= 2.0
       report.append(f"  FPS >= 25: {'✅ PASS' if fps_pass else '❌ FAIL'} ({blend['fps']:.1f})")
       report.append(f"  VRAM <= 2GB: {'✅ PASS' if vram_pass else '❌ FAIL'} ({blend['peak_allocated_gb']:.2f}GB)")
       
       report_text = "\n".join(report)
       
       with open(output_path, 'w') as f:
           f.write(report_text)
       
       print(report_text)
   ```

5. **Automated Tests** ⚠️ Required
   - `PipelineProfiler`:
     - Timing measurements are accurate (within 10%)
     - Statistics are computed correctly
   - `VRAMMonitor`:
     - Detects allocation changes
   - `BenchmarkSuite`:
     - Produces valid results

### Out of Scope

- Distributed profiling
- Network latency (for streaming)
- CPU profiling (focus on GPU pipeline)

### Deliverables

All paths relative to `flash_lips/` project folder:

- `scripts/eval/profiler.py` — Timing profiler
- `scripts/eval/vram_monitor.py` — VRAM monitoring
- `scripts/eval/benchmark.py` — Benchmark suite
- `scripts/eval/report_generator.py` — Report generation
- `scripts/tests/test_profiler.py` — Unit tests

### Acceptance Criteria

- [ ] Timing measurements accurate to ±10%
- [ ] VRAM monitoring detects allocations
- [ ] Benchmark suite runs without errors
- [ ] Reports clearly show pass/fail status
- [ ] Comparison with LatentSync is fair
- [ ] Unit tests pass

### Technical Notes

**GPU Synchronization**
```python
# Always sync before timing GPU operations
torch.cuda.synchronize()
start = time.perf_counter()
# ... GPU operations ...
torch.cuda.synchronize()
end = time.perf_counter()
```

**Warmup Importance**
```python
# GPU kernels compile on first run; always warmup before benchmarking
for _ in range(10):
    _ = model(dummy_input)
torch.cuda.synchronize()
```

**Fair Comparison**
```python
# Use identical inputs for both pipelines
# Clear GPU cache between runs
torch.cuda.empty_cache()
```

### Dependencies

- PyTorch for GPU profiling
- numpy for statistics

### References

- PyTorch profiler documentation
- `epic_flash_lips.md`

---

## Implementation Notes

<!-- Fill this section when complete -->

