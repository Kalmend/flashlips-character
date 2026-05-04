"""
Performance monitoring utilities for training diagnostics.

Usage:
    from flash_lips.scripts.utils.performance_monitor import PerformanceMonitor
    
    monitor = PerformanceMonitor()
    monitor.start_profiling()
    
    # Your training loop
    for batch in dataloader:
        with monitor.profile_section('forward'):
            output = model(batch)
        # ...
    
    monitor.stop_profiling()
    monitor.print_report()
    monitor.export_chrome_trace('trace.json')
"""

import logging
import time
from contextlib import contextmanager
from typing import Optional

import psutil
import torch

logger = logging.getLogger(__name__)


class PerformanceMonitor:
    """
    Monitor CPU, GPU, and RAM usage during training.
    """
    
    def __init__(self):
        self.profiler = None
        self.section_times = {}
        self.cuda_available = torch.cuda.is_available()
        
    def start_profiling(self, use_cuda: bool = True, profile_memory: bool = True):
        """Start PyTorch profiler."""
        activities = [torch.profiler.ProfilerActivity.CPU]
        if self.cuda_available and use_cuda:
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        
        self.profiler = torch.profiler.profile(
            activities=activities,
            profile_memory=profile_memory,
            record_shapes=True,
            with_stack=True,
        )
        self.profiler.__enter__()
        logger.info("Performance profiling started")
    
    def stop_profiling(self):
        """Stop PyTorch profiler."""
        if self.profiler:
            self.profiler.__exit__(None, None, None)
            logger.info("Performance profiling stopped")
    
    def print_report(self):
        """Print profiler statistics."""
        if not self.profiler:
            logger.warning("No profiler active")
            return
        
        print("\n" + "="*80)
        print("PERFORMANCE PROFILING REPORT")
        print("="*80)
        
        # CPU time breakdown
        print("\n--- TOP 10 CPU OPERATIONS ---")
        print(self.profiler.key_averages().table(
            sort_by="cpu_time_total",
            row_limit=10
        ))
        
        if self.cuda_available:
            # GPU time breakdown
            print("\n--- TOP 10 CUDA OPERATIONS ---")
            print(self.profiler.key_averages().table(
                sort_by="cuda_time_total",
                row_limit=10
            ))
            
            # Memory usage
            print("\n--- TOP 10 MEMORY OPERATIONS ---")
            print(self.profiler.key_averages().table(
                sort_by="self_cuda_memory_usage",
                row_limit=10
            ))
    
    def export_chrome_trace(self, path: str = "trace.json"):
        """Export trace for Chrome tracing (chrome://tracing)."""
        if not self.profiler:
            logger.warning("No profiler active")
            return
        
        self.profiler.export_chrome_trace(path)
        logger.info(f"Trace exported to {path}. Open in Chrome at chrome://tracing")
    
    @contextmanager
    def profile_section(self, name: str):
        """Context manager to profile a code section."""
        start = time.time()
        try:
            yield
        finally:
            elapsed = time.time() - start
            if name not in self.section_times:
                self.section_times[name] = []
            self.section_times[name].append(elapsed)
    
    def get_system_stats(self) -> dict:
        """Get current system statistics."""
        stats = {}
        
        # RAM
        ram = psutil.virtual_memory()
        stats['ram_percent'] = ram.percent
        stats['ram_used_gb'] = ram.used / 1024**3
        stats['ram_total_gb'] = ram.total / 1024**3
        stats['ram_available_gb'] = ram.available / 1024**3
        
        # CPU
        stats['cpu_percent'] = psutil.cpu_percent(interval=0.1)
        stats['cpu_count'] = psutil.cpu_count()
        
        # Disk I/O (if available)
        try:
            disk_io = psutil.disk_io_counters()
            stats['disk_read_mb'] = disk_io.read_bytes / 1024**2
            stats['disk_write_mb'] = disk_io.write_bytes / 1024**2
        except:
            pass
        
        # GPU
        if self.cuda_available:
            stats['gpu_allocated_gb'] = torch.cuda.memory_allocated() / 1024**3
            stats['gpu_reserved_gb'] = torch.cuda.memory_reserved() / 1024**3
            stats['gpu_max_allocated_gb'] = torch.cuda.max_memory_allocated() / 1024**3
            
            # NVIDIA-SMI stats (if available)
            try:
                import subprocess
                result = subprocess.run(
                    ['nvidia-smi', '--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.free,temperature.gpu,power.draw',
                     '--format=csv,noheader,nounits'],
                    capture_output=True,
                    text=True,
                    timeout=1
                )
                if result.returncode == 0:
                    values = result.stdout.strip().split(',')
                    stats['gpu_utilization_percent'] = float(values[0].strip())
                    stats['gpu_memory_utilization_percent'] = float(values[1].strip())
                    stats['gpu_memory_used_mb'] = float(values[2].strip())
                    stats['gpu_memory_free_mb'] = float(values[3].strip())
                    stats['gpu_temperature_c'] = float(values[4].strip())
                    stats['gpu_power_watts'] = float(values[5].strip())
            except:
                pass
        
        return stats
    
    def print_system_stats(self):
        """Print current system statistics."""
        stats = self.get_system_stats()
        
        print("\n" + "="*60)
        print("SYSTEM STATISTICS")
        print("="*60)
        
        print(f"\n[RAM]")
        print(f"  Used: {stats['ram_used_gb']:.1f}GB / {stats['ram_total_gb']:.1f}GB ({stats['ram_percent']:.1f}%)")
        print(f"  Available: {stats['ram_available_gb']:.1f}GB")
        
        print(f"\n[CPU]")
        print(f"  Usage: {stats['cpu_percent']:.1f}%")
        print(f"  Cores: {stats['cpu_count']}")
        
        if 'disk_read_mb' in stats:
            print(f"\n[Disk I/O]")
            print(f"  Read: {stats['disk_read_mb']:.0f}MB")
            print(f"  Write: {stats['disk_write_mb']:.0f}MB")
        
        if self.cuda_available:
            print(f"\n[GPU Memory]")
            print(f"  Allocated: {stats['gpu_allocated_gb']:.2f}GB")
            print(f"  Reserved: {stats['gpu_reserved_gb']:.2f}GB")
            print(f"  Peak: {stats['gpu_max_allocated_gb']:.2f}GB")
            
            if 'gpu_utilization_percent' in stats:
                print(f"\n[GPU Utilization]")
                print(f"  GPU: {stats['gpu_utilization_percent']:.0f}%")
                print(f"  Memory: {stats['gpu_memory_utilization_percent']:.0f}%")
                print(f"  Memory Used: {stats['gpu_memory_used_mb']:.0f}MB")
                print(f"  Memory Free: {stats['gpu_memory_free_mb']:.0f}MB")
                print(f"  Temperature: {stats['gpu_temperature_c']:.0f}°C")
                print(f"  Power: {stats['gpu_power_watts']:.1f}W")
        
        print("="*60 + "\n")
    
    def log_section_times(self):
        """Log average times for profiled sections."""
        if not self.section_times:
            return
        
        print("\n" + "="*60)
        print("CUSTOM SECTION TIMINGS")
        print("="*60)
        for name, times in self.section_times.items():
            avg = sum(times) / len(times)
            total = sum(times)
            print(f"  {name}: avg={avg:.3f}s, total={total:.2f}s, count={len(times)}")
        print("="*60 + "\n")


def monitor_gpu_utilization(duration_sec: int = 5, interval_sec: float = 0.5):
    """
    Monitor GPU utilization over time.
    
    Args:
        duration_sec: How long to monitor
        interval_sec: Sampling interval
    """
    if not torch.cuda.is_available():
        print("CUDA not available")
        return
    
    import subprocess
    
    print(f"Monitoring GPU for {duration_sec} seconds...")
    print(f"{'Time(s)':<8} {'GPU%':<6} {'Mem%':<6} {'MemUsed(MB)':<12} {'Temp(C)':<8} {'Power(W)':<10}")
    print("-" * 60)
    
    start_time = time.time()
    while time.time() - start_time < duration_sec:
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=utilization.gpu,utilization.memory,memory.used,temperature.gpu,power.draw',
                 '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True,
                timeout=1
            )
            if result.returncode == 0:
                values = result.stdout.strip().split(',')
                elapsed = time.time() - start_time
                print(f"{elapsed:<8.1f} {values[0].strip():<6} {values[1].strip():<6} "
                      f"{values[2].strip():<12} {values[3].strip():<8} {values[4].strip():<10}")
        except Exception as e:
            print(f"Error: {e}")
        
        time.sleep(interval_sec)


if __name__ == "__main__":
    # Demo usage
    monitor = PerformanceMonitor()
    monitor.print_system_stats()
    
    # Monitor GPU for 10 seconds
    if torch.cuda.is_available():
        monitor_gpu_utilization(duration_sec=10, interval_sec=1.0)
