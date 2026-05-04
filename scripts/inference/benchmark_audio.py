"""
Benchmark script for Audio-to-Lips Predictor (Stage 2).

Measures inference speed, VRAM usage, and temporal smoothness.

Usage:
    python -m flash_lips.scripts.inference.benchmark_audio \
        --checkpoint path/to/audio_pipeline.pt \
        --audio_file path/to/audio.wav
"""

import argparse
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ..models.audio_encoder import AudioEncoder
from ..models.audio_predictor import AudioPipeline
from ..models.config import AUDIO_PREDICTOR_CONFIG, LIPS_ENCODER_CONFIG

logger = logging.getLogger(__name__)


def load_audio_waveform(
    audio_path: str,
    sample_rate: int = AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE,
    duration: Optional[float] = None
) -> torch.Tensor:
    """
    Load audio waveform from file.
    
    Args:
        audio_path: Path to audio file
        sample_rate: Target sample rate
        duration: Duration to load (None = entire file)
        
    Returns:
        waveform: (1, num_samples) tensor
    """
    import soundfile as sf
    
    audio, sr = sf.read(audio_path)
    
    # Resample if needed
    if sr != sample_rate:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
    
    # Trim to duration
    if duration is not None:
        max_samples = int(duration * sample_rate)
        audio = audio[:max_samples]
    
    # Convert to mono if stereo
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    
    # Convert to tensor
    waveform = torch.from_numpy(audio).float()
    return waveform.unsqueeze(0)  # (1, num_samples)


def benchmark_inference_speed(
    model: AudioPipeline,
    waveform: torch.Tensor,
    n_iterations: int = 100,
    n_warmup: int = 10,
    device: str = "cuda"
) -> dict:
    """
    Benchmark inference speed.
    
    Args:
        model: Audio pipeline model
        waveform: Input waveform
        n_iterations: Number of iterations for benchmarking
        n_warmup: Number of warmup iterations
        device: Device to run on
        
    Returns:
        dict with timing statistics
    """
    model = model.to(device).eval()
    waveform = waveform.to(device)
    
    # Warmup
    logger.info(f"Warming up ({n_warmup} iterations)...")
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model.inference(waveform, n_steps=10)
    
    if device == "cuda":
        torch.cuda.synchronize()
    
    # Benchmark
    logger.info(f"Benchmarking ({n_iterations} iterations)...")
    times = []
    
    with torch.no_grad():
        for _ in range(n_iterations):
            if device == "cuda":
                torch.cuda.synchronize()
            
            start = time.time()
            _ = model.inference(waveform, n_steps=10)
            
            if device == "cuda":
                torch.cuda.synchronize()
            
            elapsed = time.time() - start
            times.append(elapsed)
    
    times = np.array(times)
    
    # Calculate statistics
    audio_duration = waveform.shape[1] / AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE
    
    return {
        'mean_time_ms': times.mean() * 1000,
        'std_time_ms': times.std() * 1000,
        'min_time_ms': times.min() * 1000,
        'max_time_ms': times.max() * 1000,
        'fps': 1.0 / times.mean(),
        'audio_duration_s': audio_duration,
        'real_time_factor': audio_duration / times.mean(),
    }


def benchmark_vram_usage(
    model: AudioPipeline,
    waveform: torch.Tensor,
    batch_sizes: list = [1, 2, 4, 8]
) -> dict:
    """
    Benchmark VRAM usage at different batch sizes.
    
    Args:
        model: Audio pipeline model
        waveform: Input waveform (single sample)
        batch_sizes: Batch sizes to test
        
    Returns:
        dict with VRAM statistics
    """
    if not torch.cuda.is_available():
        logger.warning("CUDA not available, skipping VRAM benchmark")
        return {}
    
    model = model.cuda().eval()
    results = {}
    
    for batch_size in batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        # Create batch
        batch_waveform = waveform.repeat(batch_size, 1).cuda()
        
        # Run inference
        with torch.no_grad():
            _ = model.inference(batch_waveform, n_steps=10)
        
        peak_memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
        results[f'batch_{batch_size}_mb'] = peak_memory_mb
    
    return results


def analyze_temporal_smoothness(z_lips: torch.Tensor) -> dict:
    """
    Analyze temporal smoothness of z_lips predictions.
    
    Args:
        z_lips: (1, T, z_lips_dim) predicted lip poses
        
    Returns:
        dict with smoothness metrics
    """
    z_lips = z_lips.squeeze(0).cpu().numpy()  # (T, z_lips_dim)
    
    # Compute first derivative (velocity)
    velocity = np.diff(z_lips, axis=0)
    
    # Compute second derivative (acceleration)
    acceleration = np.diff(velocity, axis=0)
    
    # Compute metrics
    return {
        'mean_velocity': np.abs(velocity).mean(),
        'max_velocity': np.abs(velocity).max(),
        'mean_acceleration': np.abs(acceleration).mean(),
        'max_acceleration': np.abs(acceleration).max(),
        'velocity_std': velocity.std(),
        'jitter_score': np.abs(acceleration).mean(),  # Lower is smoother
    }


def visualize_z_lips_over_time(
    z_lips: torch.Tensor,
    output_path: str,
    n_dims_to_plot: int = 8
):
    """
    Visualize z_lips values over time.
    
    Args:
        z_lips: (1, T, z_lips_dim) predicted lip poses
        output_path: Path to save plot
        n_dims_to_plot: Number of dimensions to plot
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed, skipping visualization")
        return
    
    z_lips = z_lips.squeeze(0).cpu().numpy()  # (T, z_lips_dim)
    T, z_dim = z_lips.shape
    
    n_dims = min(n_dims_to_plot, z_dim)
    
    fig, axes = plt.subplots(n_dims, 1, figsize=(12, 2*n_dims))
    if n_dims == 1:
        axes = [axes]
    
    for i in range(n_dims):
        axes[i].plot(z_lips[:, i])
        axes[i].set_ylabel(f'z_lips[{i}]')
        axes[i].grid(True, alpha=0.3)
    
    axes[-1].set_xlabel('Frame')
    plt.suptitle('z_lips Over Time')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    logger.info(f"Saved z_lips visualization to {output_path}")


def main():
    """Main benchmark entry point."""
    parser = argparse.ArgumentParser(description="Benchmark Audio-to-Lips Predictor")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to audio pipeline checkpoint")
    parser.add_argument("--audio_file", type=str, required=True, help="Path to test audio file")
    parser.add_argument("--duration", type=float, default=10.0, help="Audio duration to test (seconds)")
    parser.add_argument("--n_iterations", type=int, default=100, help="Number of benchmark iterations")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    parser.add_argument("--output_dir", type=str, default="benchmark_results", help="Output directory")
    parser.add_argument("--visualize", action="store_true", help="Generate visualizations")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    logger.info(f"Loading model from {args.checkpoint}")
    audio_encoder = AudioEncoder()
    audio_pipeline = AudioPipeline(audio_encoder=audio_encoder)
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    audio_pipeline.load_state_dict(checkpoint['audio_pipeline_state_dict'])
    audio_pipeline.eval()
    
    # Load audio
    logger.info(f"Loading audio from {args.audio_file}")
    waveform = load_audio_waveform(args.audio_file, duration=args.duration)
    logger.info(f"Audio duration: {waveform.shape[1] / AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE:.2f}s")
    
    # Benchmark inference speed
    logger.info("\n" + "="*60)
    logger.info("INFERENCE SPEED BENCHMARK")
    logger.info("="*60)
    speed_results = benchmark_inference_speed(
        audio_pipeline, waveform, n_iterations=args.n_iterations, device=args.device
    )
    
    logger.info(f"\nResults:")
    logger.info(f"  Mean inference time: {speed_results['mean_time_ms']:.2f} ± {speed_results['std_time_ms']:.2f} ms")
    logger.info(f"  Min/Max: {speed_results['min_time_ms']:.2f} / {speed_results['max_time_ms']:.2f} ms")
    logger.info(f"  FPS: {speed_results['fps']:.1f}")
    logger.info(f"  Real-time factor: {speed_results['real_time_factor']:.1f}x")
    
    target_fps = 200
    if speed_results['fps'] >= target_fps:
        logger.info(f"  ✅ Meets target (>{target_fps} FPS)")
    else:
        logger.warning(f"  ⚠️  Below target ({speed_results['fps']:.1f} < {target_fps} FPS)")
    
    # Benchmark VRAM usage
    if args.device == "cuda":
        logger.info("\n" + "="*60)
        logger.info("VRAM USAGE BENCHMARK")
        logger.info("="*60)
        vram_results = benchmark_vram_usage(audio_pipeline, waveform)
        
        logger.info(f"\nResults:")
        for key, value in vram_results.items():
            logger.info(f"  {key}: {value:.1f} MB")
        
        if vram_results.get('batch_1_mb', 0) < 500:
            logger.info(f"  ✅ Meets target (<500 MB)")
        else:
            logger.warning(f"  ⚠️  Above target (>{vram_results['batch_1_mb']:.1f} MB)")
    
    # Analyze temporal smoothness
    logger.info("\n" + "="*60)
    logger.info("TEMPORAL SMOOTHNESS ANALYSIS")
    logger.info("="*60)
    
    with torch.no_grad():
        z_lips = audio_pipeline.inference(waveform.to(args.device), n_steps=10)
    
    smoothness_results = analyze_temporal_smoothness(z_lips)
    
    logger.info(f"\nResults:")
    logger.info(f"  Mean velocity: {smoothness_results['mean_velocity']:.4f}")
    logger.info(f"  Max velocity: {smoothness_results['max_velocity']:.4f}")
    logger.info(f"  Jitter score: {smoothness_results['jitter_score']:.4f} (lower is better)")
    
    # Visualize if requested
    if args.visualize:
        logger.info("\n" + "="*60)
        logger.info("VISUALIZATION")
        logger.info("="*60)
        
        viz_path = output_dir / "z_lips_over_time.png"
        visualize_z_lips_over_time(z_lips, str(viz_path))
    
    # Save results
    results_path = output_dir / "benchmark_results.txt"
    with open(results_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("AUDIO-TO-LIPS PREDICTOR BENCHMARK RESULTS\n")
        f.write("="*60 + "\n\n")
        
        f.write("INFERENCE SPEED:\n")
        for key, value in speed_results.items():
            f.write(f"  {key}: {value}\n")
        
        if args.device == "cuda":
            f.write("\nVRAM USAGE:\n")
            for key, value in vram_results.items():
                f.write(f"  {key}: {value:.1f} MB\n")
        
        f.write("\nTEMPORAL SMOOTHNESS:\n")
        for key, value in smoothness_results.items():
            f.write(f"  {key}: {value:.4f}\n")
    
    logger.info(f"\n📊 Results saved to {results_path}")
    logger.info("\n✅ Benchmark complete!")


if __name__ == "__main__":
    main()
