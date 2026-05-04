"""
System diagnostics for training performance issues.

Run this script to get a comprehensive report on your system's performance characteristics.

Usage:
    python -m flash_lips.scripts.utils.diagnose_performance
"""

import logging
import time

import numpy as np
import torch

from .performance_monitor import PerformanceMonitor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_disk_speed(num_files: int = 100, file_size_mb: float = 1.0):
    """Test PNG read/write performance."""
    import cv2
    import tempfile
    from pathlib import Path
    
    print("\n" + "="*60)
    print("DISK I/O PERFORMANCE TEST")
    print("="*60)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        
        # Create test data
        img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        
        # Write test
        write_start = time.time()
        for i in range(num_files):
            cv2.imwrite(str(tmpdir / f"test_{i:06d}.png"), img)
        write_time = time.time() - write_start
        write_speed = num_files / write_time
        
        # Read test
        read_start = time.time()
        for i in range(num_files):
            _ = cv2.imread(str(tmpdir / f"test_{i:06d}.png"))
        read_time = time.time() - read_start
        read_speed = num_files / read_time
        
        print(f"Files: {num_files} × 256×256 PNGs")
        print(f"Write: {write_time:.2f}s ({write_speed:.1f} files/sec)")
        print(f"Read: {read_time:.2f}s ({read_speed:.1f} files/sec)")
        
        if read_speed < 50:
            print("⚠️  WARNING: Slow disk read speed! Consider:")
            print("   - Using frame caching (cache_frames_in_memory=True)")
            print("   - Moving data to SSD")
            print("   - Reducing num_workers")


def test_gpu_compute():
    """Test GPU computation speed."""
    if not torch.cuda.is_available():
        print("\n❌ CUDA not available - GPU tests skipped")
        return
    
    print("\n" + "="*60)
    print("GPU COMPUTE PERFORMANCE TEST")
    print("="*60)
    
    device = torch.device("cuda")
    
    # Warmup
    x = torch.randn(8, 3, 256, 256, device=device)
    for _ in range(10):
        y = torch.nn.functional.conv2d(x, torch.randn(64, 3, 3, 3, device=device))
    
    torch.cuda.synchronize()
    
    # Test forward pass speed
    num_iters = 100
    start = time.time()
    for _ in range(num_iters):
        y = torch.nn.functional.conv2d(x, torch.randn(64, 3, 3, 3, device=device))
    torch.cuda.synchronize()
    forward_time = time.time() - start
    forward_speed = num_iters / forward_time
    
    print(f"Forward passes: {num_iters}")
    print(f"Time: {forward_time:.2f}s ({forward_speed:.1f} iter/sec)")
    
    # Test backward pass speed
    x.requires_grad_(True)
    conv = torch.nn.Conv2d(3, 64, 3, padding=1).to(device)
    
    start = time.time()
    for _ in range(num_iters):
        y = conv(x)
        loss = y.sum()
        loss.backward()
        conv.zero_grad()
    torch.cuda.synchronize()
    backward_time = time.time() - start
    backward_speed = num_iters / backward_time
    
    print(f"Backward passes: {num_iters}")
    print(f"Time: {backward_time:.2f}s ({backward_speed:.1f} iter/sec)")
    
    # Memory bandwidth test
    size_mb = 100
    size_bytes = size_mb * 1024 * 1024
    num_elements = size_bytes // 4  # float32
    
    x = torch.randn(num_elements, device=device)
    torch.cuda.synchronize()
    
    start = time.time()
    for _ in range(10):
        y = x + 1.0
    torch.cuda.synchronize()
    mem_time = time.time() - start
    bandwidth_gbps = (size_mb * 2 * 10) / mem_time / 1024  # Read + write
    
    print(f"\nMemory Bandwidth: {bandwidth_gbps:.1f} GB/s")
    
    if bandwidth_gbps < 100:
        print("⚠️  WARNING: Low memory bandwidth. Check:")
        print("   - GPU is not in power saving mode")
        print("   - PCIe connection is x16")
        print("   - GPU drivers are up to date")


class DummyDataset(torch.utils.data.Dataset):
    """Dummy dataset for DataLoader testing (must be top-level for Windows pickling)."""
    def __len__(self):
        return 1000
    
    def __getitem__(self, idx):
        # Simulate PNG loading + processing
        img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        img = img.astype(np.float32) / 255.0
        return torch.from_numpy(img).permute(2, 0, 1)


def test_dataloader_speed():
    """Test DataLoader performance."""
    from torch.utils.data import DataLoader
    
    print("\n" + "="*60)
    print("DATALOADER PERFORMANCE TEST")
    print("="*60)
    
    dataset = DummyDataset()
    
    for num_workers in [0, 2, 4]:
        loader = DataLoader(
            dataset,
            batch_size=8,
            num_workers=num_workers,
            prefetch_factor=2 if num_workers > 0 else None
        )
        
        # Warmup
        for i, batch in enumerate(loader):
            if i >= 5:
                break
        
        # Measure
        start = time.time()
        count = 0
        for i, batch in enumerate(loader):
            count += 1
            if i >= 100:
                break
        elapsed = time.time() - start
        speed = count / elapsed
        
        print(f"Workers: {num_workers}, Speed: {speed:.1f} batches/sec ({elapsed:.2f}s for 100 batches)")
    
    print("\n💡 Optimal num_workers is typically 2-4 on Windows")


def check_bottlenecks():
    """Check common bottlenecks."""
    print("\n" + "="*60)
    print("BOTTLENECK ANALYSIS")
    print("="*60)
    
    monitor = PerformanceMonitor()
    stats = monitor.get_system_stats()
    
    issues = []
    
    # RAM
    if stats['ram_percent'] > 90:
        issues.append("❌ RAM > 90% - System may be swapping to disk")
    elif stats['ram_percent'] > 80:
        issues.append("⚠️  RAM > 80% - Close other applications")
    else:
        issues.append("✅ RAM usage OK")
    
    # CPU
    if stats['cpu_percent'] > 90:
        issues.append("⚠️  CPU > 90% - May bottleneck data loading")
    else:
        issues.append("✅ CPU usage OK")
    
    # GPU
    if torch.cuda.is_available():
        if 'gpu_utilization_percent' in stats:
            if stats['gpu_utilization_percent'] < 50:
                issues.append("⚠️  GPU < 50% - Possible data loading bottleneck")
            else:
                issues.append("✅ GPU utilization good")
            
            if stats['gpu_memory_utilization_percent'] > 90:
                issues.append("⚠️  GPU memory > 90% - Consider reducing batch size")
            else:
                issues.append("✅ GPU memory OK")
    
    for issue in issues:
        print(f"  {issue}")
    
    print("\n💡 Recommendations:")
    if stats['ram_percent'] > 80:
        print("  - Enable frame caching with caution (monitor RAM)")
        print("  - Reduce num_workers")
    else:
        print("  - Enable frame caching (cache_frames_in_memory=True)")
    
    if torch.cuda.is_available() and 'gpu_utilization_percent' in stats:
        if stats['gpu_utilization_percent'] < 50:
            print("  - Increase batch size if GPU memory allows")
            print("  - Add more prefetch_factor to DataLoader")
            print("  - Profile to find CPU→GPU transfer bottlenecks")


def main():
    """Run all diagnostic tests."""
    print("\n" + "="*80)
    print("TRAINING PERFORMANCE DIAGNOSTICS")
    print("="*80)
    
    # System stats
    monitor = PerformanceMonitor()
    monitor.print_system_stats()
    
    # Tests
    test_disk_speed(num_files=100)
    test_gpu_compute()
    test_dataloader_speed()
    check_bottlenecks()
    
    print("\n" + "="*80)
    print("DIAGNOSTICS COMPLETE")
    print("="*80)
    print("\nFor detailed profiling during training, use:")
    print("  from flash_lips.scripts.utils.performance_monitor import PerformanceMonitor")
    print("  monitor = PerformanceMonitor()")
    print("  monitor.start_profiling()")
    print("  # ... training loop ...")
    print("  monitor.stop_profiling()")
    print("  monitor.print_report()")
    print("  monitor.export_chrome_trace('trace.json')")
    print("\nThen open chrome://tracing and load trace.json for visualization")
    print()


if __name__ == "__main__":
    main()
