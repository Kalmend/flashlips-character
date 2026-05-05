#!/usr/bin/env python3
"""
Interactive Manual Testing Runner for C1-4 Audio-to-Lips Predictor (Stage 2).

Guides the tester through all manual checks with automated data gathering
and interactive visual verification of audio-driven lip predictions.

Usage:
    python -m flash_lips.scripts.tests.manual_test_runner_stage2 --name character_name
    python -m flash_lips.scripts.tests.manual_test_runner_stage2 --name character_name --checkpoint path/to/checkpoint
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_ROOT = Path(__file__).parents[2]  # flash_lips/

import numpy as np
import torch

# Optional imports for visual tests
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import matplotlib.pyplot as plt
    HAS_PLT = True
except ImportError:
    HAS_PLT = False


@dataclass
class TestResult:
    """Result of a single test."""
    name: str
    passed: bool
    details: str = ""
    requires_manual: bool = False
    skipped: bool = False


@dataclass
class TestReport:
    """Complete test report."""
    character_name: str
    timestamp: str
    checkpoint_path: Optional[str] = None
    results: List[TestResult] = field(default_factory=list)
    
    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed and not r.skipped)
    
    @property
    def failed_count(self) -> int:
        return sum(1 for r in self.results if not r.passed and not r.skipped)
    
    @property
    def skipped_count(self) -> int:
        return sum(1 for r in self.results if r.skipped)
    
    @property
    def all_passed(self) -> bool:
        return self.failed_count == 0


class Stage2ManualTestRunner:
    """Interactive manual test runner for Audio-to-Lips Predictor."""
    
    def __init__(
        self,
        character_name: str,
        checkpoint_path: Optional[str] = None,
        enable_visual: bool = True,
        n_samples: int = 5
    ):
        self.character_name = character_name
        self.checkpoint_path = checkpoint_path
        self.enable_visual = enable_visual and (HAS_CV2 or HAS_PLT)
        self.n_samples = n_samples
        
        self.data_path = _ROOT / "data/characters" / character_name
        self.output_path = _ROOT / "output/tests/manual_test_runner_stage2" / character_name
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        self.report = TestReport(
            character_name=character_name,
            timestamp=datetime.now().isoformat(),
            checkpoint_path=str(checkpoint_path) if checkpoint_path else None
        )
        
        # Check data exists
        if not self.data_path.exists():
            print(f"\n❌ Character data not found: {self.data_path}")
            print("Run the data preparation pipeline first:")
            print(f"  python -m flash_lips.scripts.preprocessing.prepare_character --video VIDEO --name {character_name}")
            sys.exit(1)
        
        # Load models
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load_models()
    
    def _load_models(self):
        """Load Audio Pipeline and Lips Encoder models."""
        print(f"\n[INFO] Loading models on {self.device}...")
        
        try:
            from flash_lips.scripts.models import (
                AudioPipeline, AudioEncoder, LipsEncoder
            )
            
            if self.checkpoint_path:
                # Load from checkpoint
                checkpoint_path = Path(self.checkpoint_path)
                
                if checkpoint_path.is_dir():
                    # Look for best or latest checkpoint
                    ap_ckpt = checkpoint_path / "audio_pipeline_best.pt"
                    le_ckpt = checkpoint_path / "lips_encoder_best.pt"
                    
                    if not ap_ckpt.exists():
                        ap_ckpt = checkpoint_path / "audio_pipeline_final.pt"
                        le_ckpt = checkpoint_path / "lips_encoder_final.pt"
                    
                    if not ap_ckpt.exists():
                        print(f"❌ No checkpoint found in {checkpoint_path}")
                        sys.exit(1)
                else:
                    ap_ckpt = checkpoint_path
                    le_ckpt = checkpoint_path.parent / "lips_encoder_best.pt"
                
                print(f"  Loading Audio Pipeline from {ap_ckpt.name}")
                audio_encoder = AudioEncoder()
                self.audio_pipeline = AudioPipeline(audio_encoder=audio_encoder)
                self.audio_pipeline.load_state_dict(torch.load(ap_ckpt, map_location=self.device))
                self.audio_pipeline.to(self.device)
                
                print(f"  Loading Lips Encoder from {le_ckpt.name}")
                self.lips_encoder = LipsEncoder(z_dim=64, pretrained=True).to(self.device)
                self.lips_encoder.load_state_dict(torch.load(le_ckpt, map_location=self.device))
                
            else:
                # Create fresh models (untrained - for architecture tests only)
                print("  ⚠️  WARNING: No checkpoint specified - using UNTRAINED models")
                print("         Predictions will be RANDOM (model not trained)")
                print("         Only architecture tests are meaningful without training")
                print("         To test a trained model, use: --checkpoint path/to/checkpoint.pt")
                audio_encoder = AudioEncoder()
                self.audio_pipeline = AudioPipeline(audio_encoder=audio_encoder).to(self.device)
                self.lips_encoder = LipsEncoder(z_dim=64, pretrained=True).to(self.device)
            
            self.audio_pipeline.eval()
            self.lips_encoder.eval()
            
            print("  ✅ Models loaded successfully")
            
        except ImportError as e:
            print(f"\n❌ Failed to import models: {e}")
            print("Ensure all dependencies are installed")
            sys.exit(1)
        except Exception as e:
            print(f"\n❌ Failed to load models: {e}")
            sys.exit(1)
    
    def run_all_tests(self) -> TestReport:
        """Run all manual tests interactively."""
        self._print_header()
        
        print("\n" + "="*60)
        print("NOTE: This runner focuses on MANUAL verification tests.")
        print("For automated tests, run: pytest test_audio_predictor.py")
        print("="*60)
        
        # Section 1: Temporal Quality (Visual Inspection)
        print("\n" + "="*60)
        print("SECTION 1: TEMPORAL QUALITY (VISUAL INSPECTION)")
        print("="*60)
        self._test_temporal_smoothness()
        
        # Section 2: Audio-Speech Correlation
        print("\n" + "="*60)
        print("SECTION 2: AUDIO-SPEECH CORRELATION")
        print("="*60)
        self._test_phoneme_response()
        
        # Section 3: Audio-Visual Sync Quality
        print("\n" + "="*60)
        print("SECTION 3: AUDIO-VISUAL SYNC QUALITY")
        print("="*60)
        self._test_audio_visual_sync()
        
        # Final Report
        self._print_report()
        
        return self.report
    
    def _print_header(self):
        """Print test header."""
        print("\n" + "="*60)
        print("MANUAL TEST RUNNER - C1-4 Audio-to-Lips Predictor (Stage 2)")
        print("="*60)
        print(f"Character: {self.character_name}")
        print(f"Data path: {self.data_path}")
        print(f"Output path: {self.output_path}")
        print(f"Device: {self.device}")
        print(f"Visual tests: {'Enabled' if self.enable_visual else 'Disabled'}")
        if self.checkpoint_path:
            print(f"Checkpoint: {self.checkpoint_path}")
        print("="*60)
    
    def _add_result(self, result: TestResult):
        """Add a test result to the report."""
        self.report.results.append(result)
        status = "✅ PASS" if result.passed else ("⏭️  SKIP" if result.skipped else "❌ FAIL")
        print(f"  {status}: {result.name}")
        if result.details:
            for line in result.details.split("\n"):
                print(f"         {line}")
    
    def _ask_pass_fail(self, prompt: str) -> Optional[bool]:
        """Ask user for pass/fail confirmation."""
        while True:
            response = input(f"\n  {prompt} (y/n/s=skip): ").strip().lower()
            if response in ('y', 'yes'):
                return True
            elif response in ('n', 'no'):
                return False
            elif response in ('s', 'skip'):
                return None
            print("  Please enter 'y' for pass, 'n' for fail, or 's' to skip")
    
    # -------------------------------------------------------------------------
    # Manual Test Section 1: Temporal Quality
    # -------------------------------------------------------------------------
    
    def _test_temporal_smoothness(self):
        """Test temporal smoothness of predictions."""
        print("\n[Test] Temporal Smoothness...")
        
        if not (self.enable_visual and HAS_PLT):
            self._add_result(TestResult(
                name="Temporal smoothness",
                passed=True,
                skipped=True,
                details="Visualization disabled (matplotlib not available)"
            ))
            return
        
        waveform_path = self.data_path / "audio" / "waveform_16khz.npy"
        
        if not waveform_path.exists():
            self._add_result(TestResult(
                name="Temporal smoothness",
                passed=False,
                details="Waveform data not found"
            ))
            return
        
        try:
            # Load 5 seconds of audio
            waveform = np.load(waveform_path)
            audio_chunk = waveform[:125].flatten()  # 5 seconds
            audio_tensor = torch.from_numpy(audio_chunk).unsqueeze(0).float().to(self.device)
            
            with torch.no_grad():
                gen = torch.Generator(device=self.device)
                gen.manual_seed(789)
                z_lips = self.audio_pipeline.inference(audio_tensor, n_steps=10, generator=gen)
            
            # Convert to numpy
            z_lips_np = z_lips.cpu().squeeze(0).numpy()  # (T, 64)
            
            # Plot first 8 dimensions over time
            fig, axes = plt.subplots(4, 2, figsize=(12, 10))
            axes = axes.flatten()
            
            for i in range(min(8, z_lips_np.shape[1])):
                axes[i].plot(z_lips_np[:, i])
                axes[i].set_title(f'z_lips[{i}]')
                axes[i].set_xlabel('Frame')
                axes[i].grid(True, alpha=0.3)
            
            plt.tight_layout()
            output_path = self.output_path / "temporal_smoothness.png"
            plt.savefig(output_path, dpi=150)
            plt.close()
            
            print(f"\n  Saved temporal plot to: {output_path}")
            print("  Check that:")
            print("    - Curves are smooth (no sudden jumps)")
            print("    - No jitter or high-frequency noise")
            print("    - Gradual changes corresponding to speech")
            
            result = self._ask_pass_fail("Are the temporal curves smooth?")
            if result is None:
                self._add_result(TestResult(name="Temporal smoothness", passed=True, skipped=True))
            else:
                self._add_result(TestResult(
                    name="Temporal smoothness",
                    passed=result,
                    requires_manual=True,
                    details=f"Plot saved to {output_path}"
                ))
        except Exception as e:
            self._add_result(TestResult(
                name="Temporal smoothness",
                passed=False,
                details=f"Error: {e}"
            ))
    
    def _test_phoneme_response(self):
        """Test that model responds to different phonemes by visualizing audio+predictions."""
        print("\n[Test] Phoneme Response...")
        
        if not (self.enable_visual and HAS_PLT):
            self._add_result(TestResult(
                name="Phoneme response",
                passed=True,
                skipped=True,
                details="Visualization disabled (matplotlib not available)"
            ))
            return
        
        waveform_path = self.data_path / "audio" / "waveform_16khz.npy"
        
        if not waveform_path.exists():
            self._add_result(TestResult(
                name="Phoneme response",
                passed=False,
                details="Waveform data not found"
            ))
            return
        
        try:
            # Load 5 seconds of audio
            waveform = np.load(waveform_path)
            audio_chunk = waveform[:125].flatten()  # 5 seconds at 25fps
            audio_tensor = torch.from_numpy(audio_chunk).unsqueeze(0).float().to(self.device)
            
            with torch.no_grad():
                gen = torch.Generator(device=self.device)
                gen.manual_seed(789)
                z_lips = self.audio_pipeline.inference(audio_tensor, n_steps=10, generator=gen)
            
            # Convert to numpy
            z_lips_np = z_lips.cpu().squeeze(0).numpy()  # (T, 64)
            audio_np = audio_chunk[:len(z_lips_np) * 640]  # Align audio length
            
            # Create visualization: audio waveform + z_lips dimensions
            fig, axes = plt.subplots(3, 1, figsize=(14, 10))
            
            # Plot 1: Audio waveform
            time_audio = np.arange(len(audio_np)) / 16000  # seconds
            axes[0].plot(time_audio, audio_np, linewidth=0.5, color='blue', alpha=0.7)
            axes[0].set_title('Audio Waveform', fontsize=12, fontweight='bold')
            axes[0].set_xlabel('Time (s)')
            axes[0].set_ylabel('Amplitude')
            axes[0].grid(True, alpha=0.3)
            axes[0].set_xlim(0, time_audio[-1])
            
            # Plot 2: First 4 z_lips dimensions
            time_zlips = np.arange(z_lips_np.shape[0]) / 25  # seconds (25 FPS)
            for i in range(4):
                axes[1].plot(time_zlips, z_lips_np[:, i], label=f'z[{i}]', linewidth=1.5)
            axes[1].set_title('Predicted z_lips (first 4 dimensions)', fontsize=12, fontweight='bold')
            axes[1].set_xlabel('Time (s)')
            axes[1].set_ylabel('z_lips value')
            axes[1].legend(loc='upper right')
            axes[1].grid(True, alpha=0.3)
            axes[1].set_xlim(0, time_zlips[-1])
            
            # Plot 3: z_lips magnitude over time (L2 norm)
            z_lips_magnitude = np.linalg.norm(z_lips_np, axis=1)
            axes[2].plot(time_zlips, z_lips_magnitude, color='red', linewidth=2)
            axes[2].set_title('z_lips Magnitude (L2 norm) - Shows overall mouth activity', fontsize=12, fontweight='bold')
            axes[2].set_xlabel('Time (s)')
            axes[2].set_ylabel('||z_lips||')
            axes[2].grid(True, alpha=0.3)
            axes[2].set_xlim(0, time_zlips[-1])
            
            plt.tight_layout()
            output_path = self.output_path / "phoneme_response.png"
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"\n  Saved audio-to-z_lips correlation plot to: {output_path}")
            print("\n  Check that:")
            print("    - z_lips values change in response to audio variations")
            print("    - Magnitude spikes correlate with speech activity (not silence)")
            print("    - Different phonemes produce different z_lips patterns")
            print(f"    - Compare timestamps with source video frames")
            
            result = self._ask_pass_fail("Does z_lips respond appropriately to audio?")
            if result is None:
                self._add_result(TestResult(name="Phoneme response", passed=True, skipped=True))
            else:
                self._add_result(TestResult(
                    name="Phoneme response",
                    passed=result,
                    requires_manual=True,
                    details=f"Audio-z_lips correlation plot saved to {output_path}"
                ))
        except Exception as e:
            self._add_result(TestResult(
                name="Phoneme response",
                passed=False,
                details=f"Error: {e}"
            ))
    
    # -------------------------------------------------------------------------
    # Section 5: Audio-Visual Sync
    # -------------------------------------------------------------------------
    
    def _test_audio_visual_sync(self):
        """Test audio-visual synchronization with visual comparison."""
        print("\n[Test] Audio-Visual Sync...")
        
        if not (self.enable_visual and HAS_PLT and HAS_CV2):
            self._add_result(TestResult(
                name="Audio-visual sync",
                passed=True,
                skipped=True,
                details="Visualization disabled (matplotlib or cv2 not available)"
            ))
            return
        
        waveform_path = self.data_path / "audio" / "waveform_16khz.npy"
        frames_dir = self.data_path / "frames"
        
        if not waveform_path.exists() or not frames_dir.exists():
            self._add_result(TestResult(
                name="Audio-visual sync",
                passed=False,
                details="Required data not found"
            ))
            return
        
        try:
            # Load audio and frames
            waveform = np.load(waveform_path)
            frames = sorted(frames_dir.glob("*.png"))
            
            # Sample 50 frames
            np.random.seed(999)
            sample_indices = np.random.choice(len(frames) - 50, size=1)[0]
            
            # Extract audio for these frames
            audio_chunk = waveform[sample_indices:sample_indices+50].flatten()
            audio_tensor = torch.from_numpy(audio_chunk).unsqueeze(0).float().to(self.device)
            
            # Predict z_lips from audio
            with torch.no_grad():
                gen = torch.Generator(device=self.device)
                gen.manual_seed(111)
                z_lips_pred = self.audio_pipeline.inference(audio_tensor, n_steps=10, generator=gen)
            
            # Extract ground truth z_lips from frames
            z_lips_gt_list = []
            for i in range(50):
                frame_path = frames[sample_indices + i]
                img = cv2.imread(str(frame_path))
                
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
                    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
                    
                    with torch.no_grad():
                        z_lips_gt = self.lips_encoder(img_tensor)
                        z_lips_gt_list.append(z_lips_gt)
            
            if not z_lips_gt_list:
                self._add_result(TestResult(
                    name="Audio-visual sync",
                    passed=False,
                    details="Could not load frames for comparison"
                ))
                return
            
            z_lips_gt = torch.cat(z_lips_gt_list, dim=0).unsqueeze(0)  # (1, T, 64)
            
            # Align temporal dimensions
            T_pred = z_lips_pred.shape[1]
            T_gt = z_lips_gt.shape[1]
            T_min = min(T_pred, T_gt)
            
            # Trim to same length
            z_pred_np = z_lips_pred[0, :T_min, :].cpu().numpy()
            z_gt_np = z_lips_gt[0, :T_min, :].cpu().numpy()
            
            # Compute MSE
            mse = np.mean((z_pred_np - z_gt_np) ** 2)
            
            # Create comparison visualization
            fig, axes = plt.subplots(3, 1, figsize=(14, 10))
            
            time = np.arange(T_min) / 25  # 25 FPS
            
            # Plot 1: First 4 dimensions comparison
            for i in range(4):
                axes[0].plot(time, z_pred_np[:, i], label=f'Pred z[{i}]', linestyle='--', linewidth=1.5)
                axes[0].plot(time, z_gt_np[:, i], label=f'GT z[{i}]', linestyle='-', linewidth=1.5, alpha=0.7)
            axes[0].set_title('Predicted vs Ground Truth z_lips (first 4 dimensions)', fontsize=12, fontweight='bold')
            axes[0].set_xlabel('Time (s)')
            axes[0].set_ylabel('z_lips value')
            axes[0].legend(loc='upper right', fontsize=8, ncol=4)
            axes[0].grid(True, alpha=0.3)
            
            # Plot 2: Per-dimension MSE
            per_dim_mse = np.mean((z_pred_np - z_gt_np) ** 2, axis=0)
            axes[1].bar(range(len(per_dim_mse)), per_dim_mse, color='coral')
            axes[1].set_title(f'Per-Dimension MSE (Overall MSE: {mse:.4f})', fontsize=12, fontweight='bold')
            axes[1].set_xlabel('z_lips dimension')
            axes[1].set_ylabel('MSE')
            axes[1].grid(True, alpha=0.3, axis='y')
            
            # Plot 3: Temporal error (L2 distance over time)
            temporal_error = np.linalg.norm(z_pred_np - z_gt_np, axis=1)
            axes[2].plot(time, temporal_error, color='red', linewidth=2)
            axes[2].axhline(y=np.mean(temporal_error), color='blue', linestyle='--', label=f'Mean: {np.mean(temporal_error):.4f}')
            axes[2].set_title('Temporal Prediction Error (L2 distance)', fontsize=12, fontweight='bold')
            axes[2].set_xlabel('Time (s)')
            axes[2].set_ylabel('||z_pred - z_gt||')
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)
            
            plt.tight_layout()
            output_path = self.output_path / "audio_visual_sync.png"
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"\n  Saved sync comparison plot to: {output_path}")
            print(f"\n  Metrics:")
            print(f"    - Overall MSE: {mse:.6f}")
            print(f"    - Mean temporal error: {np.mean(temporal_error):.4f}")
            print(f"    - Frames compared: {T_min}")
            print(f"\n  Check that:")
            print(f"    - Predicted and ground truth curves follow similar patterns")
            print(f"    - MSE is reasonably low (trained model: <0.1, untrained: ~1.0)")
            print(f"    - Temporal error doesn't have large spikes")
            
            result = self._ask_pass_fail("Is the audio-visual sync quality acceptable?")
            if result is None:
                self._add_result(TestResult(name="Audio-visual sync", passed=True, skipped=True))
            else:
                details = f"MSE: {mse:.6f}, Frames: {T_min}, Plot: {output_path}"
                self._add_result(TestResult(
                    name="Audio-visual sync",
                    passed=result,
                    requires_manual=True,
                    details=details
                ))
        except Exception as e:
            self._add_result(TestResult(
                name="Audio-visual sync",
                passed=False,
                details=f"Error: {e}"
            ))
    
    # -------------------------------------------------------------------------
    # Report
    # -------------------------------------------------------------------------
    
    def _print_report(self):
        """Print final test report."""
        print("\n" + "="*60)
        print("FINAL TEST REPORT")
        print("="*60)
        print(f"Character: {self.report.character_name}")
        print(f"Timestamp: {self.report.timestamp}")
        if self.report.checkpoint_path:
            print(f"Checkpoint: {self.report.checkpoint_path}")
        print("-"*60)
        print(f"Passed:  {self.report.passed_count}")
        print(f"Failed:  {self.report.failed_count}")
        print(f"Skipped: {self.report.skipped_count}")
        print("-"*60)
        
        if self.report.all_passed:
            print("✅ ALL TESTS PASSED")
        else:
            print("❌ SOME TESTS FAILED:")
            for r in self.report.results:
                if not r.passed and not r.skipped:
                    print(f"  - {r.name}")
        
        print("="*60)
        
        # Save report
        report_path = self.output_path / "test_report.json"
        
        report_data = {
            "character_name": self.report.character_name,
            "timestamp": self.report.timestamp,
            "checkpoint_path": self.report.checkpoint_path,
            "passed": int(self.report.passed_count),
            "failed": int(self.report.failed_count),
            "skipped": int(self.report.skipped_count),
            "all_passed": bool(self.report.all_passed),
            "results": [
                {
                    "name": str(r.name),
                    "passed": bool(r.passed),
                    "skipped": bool(r.skipped),
                    "details": str(r.details)
                }
                for r in self.report.results
            ]
        }
        
        with open(report_path, 'w') as f:
            json.dump(report_data, f, indent=2)
        
        print(f"\n📄 Report saved to: {report_path}")
        print(f"📁 Test outputs saved to: {self.output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Interactive manual testing for C1-4 Audio-to-Lips Predictor (Stage 2)"
    )
    parser.add_argument(
        "--name", "-n",
        required=True,
        help="Character name (must have processed data)"
    )
    parser.add_argument(
        "--checkpoint", "-c",
        help="Path to checkpoint file or directory"
    )
    parser.add_argument(
        "--no-visual",
        action="store_true",
        help="Disable visual tests (skip plots/displays)"
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=5,
        help="Number of samples for testing (default: 5)"
    )
    
    args = parser.parse_args()
    
    if not (HAS_CV2 or HAS_PLT) and not args.no_visual:
        print("⚠️  Warning: OpenCV or matplotlib not available. Visual tests will be limited.")
        print("Install with: pip install opencv-python matplotlib")
    
    runner = Stage2ManualTestRunner(
        character_name=args.name,
        checkpoint_path=args.checkpoint,
        enable_visual=not args.no_visual,
        n_samples=args.n_samples
    )
    
    report = runner.run_all_tests()
    
    sys.exit(0 if report.all_passed else 1)


if __name__ == "__main__":
    main()
