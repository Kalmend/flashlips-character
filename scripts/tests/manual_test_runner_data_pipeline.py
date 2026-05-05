#!/usr/bin/env python3
"""
Interactive Manual Testing Runner for C1-1 Data Preparation Pipeline.

Guides the tester through all manual checks with automated data gathering
and interactive prompts for visual verification.

Usage:
    python -m flash_lips.scripts.tests.manual_test_runner --name character_name
    python -m flash_lips.scripts.tests.manual_test_runner --name character_name --no-visual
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

# Optional imports for visual tests
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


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


class ManualTestRunner:
    """Interactive manual test runner."""
    
    def __init__(self, character_name: str, enable_visual: bool = True):
        self.character_name = character_name
        self.enable_visual = enable_visual and HAS_CV2
        self.base_path = _ROOT / "data/characters" / character_name
        self.output_path = _ROOT / "output/tests/manual_test_runner_data_pipeline" / character_name
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.report = TestReport(
            character_name=character_name,
            timestamp=datetime.now().isoformat()
        )
        
        if not self.base_path.exists():
            print(f"\n❌ Character data not found: {self.base_path}")
            print("Run the data preparation pipeline first:")
            print(f"  python -m flash_lips.scripts.preprocessing.prepare_character --video VIDEO --name {character_name}")
            sys.exit(1)
    
    def run_all_tests(self) -> TestReport:
        """Run all manual tests interactively."""
        self._print_header()
        
        # Section 1: Output Structure
        print("\n" + "="*60)
        print("SECTION 1: OUTPUT STRUCTURE VALIDATION")
        print("="*60)
        self._test_required_files()
        self._test_frame_count_alignment()
        self._test_source_indices()
        
        # Section 2: Data Integrity
        print("\n" + "="*60)
        print("SECTION 2: DATA INTEGRITY")
        print("="*60)
        self._test_frame_numbering()
        self._test_file_sizes()
        self._test_metadata()
        
        # Section 3: Visual Quality (requires manual inspection)
        print("\n" + "="*60)
        print("SECTION 3: VISUAL QUALITY (Manual Inspection)")
        print("="*60)
        self._test_face_alignment_visual()
        self._test_reference_diversity_visual()
        self._test_cropping_artifacts_visual()
        
        # Section 4: Audio-Video Sync
        print("\n" + "="*60)
        print("SECTION 4: AUDIO-VIDEO SYNC")
        print("="*60)
        self._test_audio_video_sync()
        
        # Section 5: Performance Stats
        print("\n" + "="*60)
        print("SECTION 5: PROCESSING STATISTICS")
        print("="*60)
        self._test_processing_stats()
        
        # Final Report
        self._print_report()
        
        return self.report
    
    def _print_header(self):
        """Print test header."""
        print("\n" + "="*60)
        print("MANUAL TEST RUNNER - C1-1 Data Preparation Pipeline")
        print("="*60)
        print(f"Character: {self.character_name}")
        print(f"Data path: {self.base_path}")
        print(f"Visual tests: {'Enabled' if self.enable_visual else 'Disabled'}")
        print("="*60)
    
    def _add_result(self, result: TestResult):
        """Add a test result to the report."""
        self.report.results.append(result)
        status = "✅ PASS" if result.passed else ("⏭️ SKIP" if result.skipped else "❌ FAIL")
        print(f"  {status}: {result.name}")
        if result.details:
            for line in result.details.split("\n"):
                print(f"         {line}")
    
    def _ask_pass_fail(self, prompt: str) -> bool:
        """Ask user for pass/fail confirmation."""
        while True:
            response = input(f"\n  {prompt} (y/n/s=skip): ").strip().lower()
            if response in ('y', 'yes'):
                return True
            elif response in ('n', 'no'):
                return False
            elif response in ('s', 'skip'):
                return None  # Skip
            print("  Please enter 'y' for pass, 'n' for fail, or 's' to skip")
    
    # -------------------------------------------------------------------------
    # Section 1: Output Structure
    # -------------------------------------------------------------------------
    
    def _test_required_files(self):
        """Check all required files exist."""
        print("\n[Test] Required Files...")
        
        required = [
            ("metadata.json", "Metadata file"),
            ("frames", "Frames directory"),
            ("audio/mel_spectrograms.npy", "Mel spectrograms"),
            ("landmarks/landmarks.npy", "Landmarks"),
            ("landmarks/confidences.npy", "Confidences"),
            ("landmarks/source_indices.npy", "Source indices (audio sync)"),
            ("stage1/reference_pool", "Reference pool directory"),
            ("stage1/splits/train.txt", "Train split"),
            ("stage1/splits/val.txt", "Validation split"),
            ("stage1/splits/test.txt", "Test split"),
        ]
        
        missing = []
        for path, desc in required:
            full_path = self.base_path / path
            if not full_path.exists():
                missing.append(f"{desc} ({path})")
        
        if missing:
            self._add_result(TestResult(
                name="Required files exist",
                passed=False,
                details="Missing:\n" + "\n".join(f"  - {m}" for m in missing)
            ))
        else:
            self._add_result(TestResult(
                name="Required files exist",
                passed=True,
                details=f"All {len(required)} required files/directories present"
            ))
    
    def _test_frame_count_alignment(self):
        """Check frame counts match across all data files."""
        print("\n[Test] Frame Count Alignment...")
        
        counts = {}
        
        # Count frames
        frames_dir = self.base_path / "frames"
        if frames_dir.exists():
            counts["frames"] = len(list(frames_dir.glob("*.png")))
        
        # Count mel features
        mel_path = self.base_path / "audio/mel_spectrograms.npy"
        if mel_path.exists():
            counts["mel"] = len(np.load(mel_path))
        
        # Count landmarks
        landmarks_path = self.base_path / "landmarks/landmarks.npy"
        if landmarks_path.exists():
            counts["landmarks"] = len(np.load(landmarks_path))
        
        # Count source indices
        source_path = self.base_path / "landmarks/source_indices.npy"
        if source_path.exists():
            counts["source_indices"] = len(np.load(source_path))
        
        # Count confidences
        conf_path = self.base_path / "landmarks/confidences.npy"
        if conf_path.exists():
            counts["confidences"] = len(np.load(conf_path))
        
        details = "\n".join(f"  {k}: {v}" for k, v in counts.items())
        
        unique_counts = set(counts.values())
        if len(unique_counts) == 1:
            self._add_result(TestResult(
                name="Frame count alignment",
                passed=True,
                details=f"All counts match: {list(unique_counts)[0]}\n{details}"
            ))
        else:
            self._add_result(TestResult(
                name="Frame count alignment",
                passed=False,
                details=f"Count mismatch!\n{details}"
            ))
    
    def _test_source_indices(self):
        """Check source indices for gaps (missing face detections)."""
        print("\n[Test] Source Indices (Audio Sync)...")
        
        source_path = self.base_path / "landmarks/source_indices.npy"
        if not source_path.exists():
            self._add_result(TestResult(
                name="Source indices analysis",
                passed=False,
                details="source_indices.npy not found - audio sync may be broken"
            ))
            return
        
        source_indices = np.load(source_path)
        n_frames = len(source_indices)
        
        # Check for gaps
        if n_frames > 1:
            diffs = np.diff(source_indices)
            gaps = np.where(diffs > 1)[0]
            n_gaps = len(gaps)
            
            # Calculate total missing frames
            total_missing = int(np.sum(diffs[diffs > 1] - 1))
            
            details = f"Total frames: {n_frames}\n"
            details += f"Gaps (discontinuities): {n_gaps}\n"
            details += f"Total missing frames: {total_missing}"
            
            if n_gaps > 0:
                details += f"\nFirst 5 gap locations: {gaps[:5].tolist()}"
                # This is informational, not a failure
                self._add_result(TestResult(
                    name="Source indices analysis",
                    passed=True,
                    details=details + "\n(Gaps are normal if face detection failed)"
                ))
            else:
                self._add_result(TestResult(
                    name="Source indices analysis", 
                    passed=True,
                    details=details + "\nNo gaps - continuous face detection"
                ))
        else:
            self._add_result(TestResult(
                name="Source indices analysis",
                passed=True,
                details=f"Total frames: {n_frames}"
            ))
    
    # -------------------------------------------------------------------------
    # Section 2: Data Integrity
    # -------------------------------------------------------------------------
    
    def _test_frame_numbering(self):
        """Check frame files are sequentially numbered."""
        print("\n[Test] Frame Numbering...")
        
        frames_dir = self.base_path / "frames"
        if not frames_dir.exists():
            self._add_result(TestResult(
                name="Frame numbering",
                passed=False,
                details="Frames directory not found"
            ))
            return
        
        frames = sorted(frames_dir.glob("*.png"))
        if not frames:
            self._add_result(TestResult(
                name="Frame numbering",
                passed=False,
                details="No frame files found"
            ))
            return
        
        indices = [int(f.stem) for f in frames]
        expected = list(range(min(indices), max(indices) + 1))
        missing = set(expected) - set(indices)
        
        if missing:
            self._add_result(TestResult(
                name="Frame numbering",
                passed=False,
                details=f"Missing frame indices: {sorted(missing)[:20]}{'...' if len(missing) > 20 else ''}"
            ))
        else:
            self._add_result(TestResult(
                name="Frame numbering",
                passed=True,
                details=f"Sequential: {min(indices)} to {max(indices)} ({len(indices)} frames)"
            ))
    
    def _test_file_sizes(self):
        """Check frame file sizes are reasonable."""
        print("\n[Test] Frame File Sizes...")
        
        frames_dir = self.base_path / "frames"
        if not frames_dir.exists():
            self._add_result(TestResult(
                name="Frame file sizes",
                passed=False,
                details="Frames directory not found"
            ))
            return
        
        frames = list(frames_dir.glob("*.png"))
        if not frames:
            self._add_result(TestResult(
                name="Frame file sizes",
                passed=False,
                details="No frame files found"
            ))
            return
        
        sizes_kb = [f.stat().st_size / 1024 for f in frames]
        avg_size = np.mean(sizes_kb)
        min_size = np.min(sizes_kb)
        max_size = np.max(sizes_kb)
        
        # Expected: 20-50KB for 256x256 PNG
        passed = 10 < avg_size < 100
        
        self._add_result(TestResult(
            name="Frame file sizes",
            passed=passed,
            details=f"Avg: {avg_size:.1f} KB, Min: {min_size:.1f} KB, Max: {max_size:.1f} KB\n(Expected: 20-50 KB for 256x256 PNG)"
        ))
    
    def _test_metadata(self):
        """Check metadata.json is valid and contains expected fields."""
        print("\n[Test] Metadata Validation...")
        
        metadata_path = self.base_path / "metadata.json"
        if not metadata_path.exists():
            self._add_result(TestResult(
                name="Metadata validation",
                passed=False,
                details="metadata.json not found"
            ))
            return
        
        try:
            with open(metadata_path) as f:
                meta = json.load(f)
            
            required_fields = [
                "character_name", "n_frames", "face_size", 
                "mel_n_mels", "target_fps", "processing_stats"
            ]
            missing_fields = [f for f in required_fields if f not in meta]
            
            if missing_fields:
                self._add_result(TestResult(
                    name="Metadata validation",
                    passed=False,
                    details=f"Missing fields: {missing_fields}"
                ))
            else:
                details = f"n_frames: {meta.get('n_frames')}\n"
                details += f"face_size: {meta.get('face_size')}\n"
                details += f"target_fps: {meta.get('target_fps')}\n"
                details += f"video_sources: {len(meta.get('video_sources', []))}"
                
                self._add_result(TestResult(
                    name="Metadata validation",
                    passed=True,
                    details=details
                ))
        except json.JSONDecodeError as e:
            self._add_result(TestResult(
                name="Metadata validation",
                passed=False,
                details=f"Invalid JSON: {e}"
            ))
    
    # -------------------------------------------------------------------------
    # Section 3: Visual Quality
    # -------------------------------------------------------------------------
    
    def _test_face_alignment_visual(self):
        """Visual check: face crops are properly aligned."""
        print("\n[Test] Face Alignment (Visual)...")
        
        if not self.enable_visual:
            self._add_result(TestResult(
                name="Face alignment",
                passed=True,
                skipped=True,
                details="Visual tests disabled (use --visual to enable)"
            ))
            return
        
        frames_dir = self.base_path / "frames"
        frames = list(frames_dir.glob("*.png"))
        
        if len(frames) < 10:
            self._add_result(TestResult(
                name="Face alignment",
                passed=False,
                details=f"Not enough frames ({len(frames)})"
            ))
            return
        
        # Select 10 random frames
        np.random.seed(42)
        sample_frames = np.random.choice(frames, size=min(10, len(frames)), replace=False)
        
        print("\n  Displaying 10 random face crops...")
        print("  Check that:")
        print("    - Eyes are approximately horizontal")
        print("    - Face is centered in the 256x256 crop")
        print("    - No black borders or distortion")
        print("\n  Press any key to advance, ESC to finish early\n")
        
        for i, frame_path in enumerate(sample_frames):
            img = cv2.imread(str(frame_path))
            if img is not None:
                # Add frame name overlay
                cv2.putText(img, frame_path.name, (10, 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(img, f"Frame {i+1}/10", (10, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("Face Alignment Check", img)
                key = cv2.waitKey(0)
                if key == 27:  # ESC
                    break
        
        cv2.destroyAllWindows()
        
        result = self._ask_pass_fail("Are the face crops properly aligned?")
        if result is None:
            self._add_result(TestResult(name="Face alignment", passed=True, skipped=True))
        else:
            self._add_result(TestResult(
                name="Face alignment",
                passed=result,
                requires_manual=True
            ))
    
    def _test_reference_diversity_visual(self):
        """Visual check: reference pool shows diversity."""
        print("\n[Test] Reference Pool Diversity (Visual)...")
        
        if not self.enable_visual:
            self._add_result(TestResult(
                name="Reference diversity",
                passed=True,
                skipped=True,
                details="Visual tests disabled"
            ))
            return
        
        ref_dir = self.base_path / "stage1" / "reference_pool"
        refs = sorted(ref_dir.glob("ref_*.png"))
        
        if len(refs) == 0:
            self._add_result(TestResult(
                name="Reference diversity",
                passed=False,
                details="No reference frames found"
            ))
            return
        
        print(f"\n  Found {len(refs)} reference frames")
        print("  Displaying grid of references...")
        print("  Check for variation in:")
        print("    - Head pose (different angles)")
        print("    - Mouth position (open/closed)")
        print("    - Expression (neutral/smile/talking)")
        print("\n  Press any key to close\n")
        
        # Create grid of first 20 references
        n_show = min(20, len(refs))
        cols = 5
        rows = (n_show + cols - 1) // cols
        
        cell_size = 128
        grid = np.zeros((rows * cell_size, cols * cell_size, 3), dtype=np.uint8)
        
        for i, ref_path in enumerate(refs[:n_show]):
            img = cv2.imread(str(ref_path))
            if img is not None:
                img = cv2.resize(img, (cell_size, cell_size))
                row = i // cols
                col = i % cols
                grid[row*cell_size:(row+1)*cell_size, col*cell_size:(col+1)*cell_size] = img
        
        cv2.imshow("Reference Pool Diversity", grid)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        result = self._ask_pass_fail("Does the reference pool show good diversity?")
        if result is None:
            self._add_result(TestResult(name="Reference diversity", passed=True, skipped=True))
        else:
            self._add_result(TestResult(
                name="Reference diversity",
                passed=result,
                requires_manual=True,
                details=f"Reviewed {n_show} of {len(refs)} references"
            ))
    
    def _test_cropping_artifacts_visual(self):
        """Visual check: no cropping artifacts."""
        print("\n[Test] Cropping Artifacts (Visual)...")
        
        if not self.enable_visual:
            self._add_result(TestResult(
                name="Cropping artifacts",
                passed=True,
                skipped=True,
                details="Visual tests disabled"
            ))
            return
        
        frames_dir = self.base_path / "frames"
        frames = list(frames_dir.glob("*.png"))
        
        if len(frames) < 5:
            self._add_result(TestResult(
                name="Cropping artifacts",
                passed=False,
                details="Not enough frames"
            ))
            return
        
        print("\n  Displaying frames to check for artifacts...")
        print("  Look for:")
        print("    - Black borders at edges")
        print("    - Distortion or warping")
        print("    - Inconsistent lighting")
        print("\n  Press any key to advance, ESC to finish\n")
        
        # Check first, middle, and last frames plus 2 random
        indices = [0, len(frames)//2, len(frames)-1]
        np.random.seed(123)
        indices.extend(np.random.choice(len(frames), size=2, replace=False).tolist())
        
        for idx in indices[:5]:
            frame_path = frames[idx]
            img = cv2.imread(str(frame_path))
            if img is not None:
                cv2.putText(img, frame_path.name, (10, 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("Artifact Check", img)
                key = cv2.waitKey(0)
                if key == 27:
                    break
        
        cv2.destroyAllWindows()
        
        result = self._ask_pass_fail("Are the crops free of artifacts?")
        if result is None:
            self._add_result(TestResult(name="Cropping artifacts", passed=True, skipped=True))
        else:
            self._add_result(TestResult(
                name="Cropping artifacts",
                passed=result,
                requires_manual=True
            ))
    
    # -------------------------------------------------------------------------
    # Section 4: Audio-Video Sync
    # -------------------------------------------------------------------------
    
    def _test_audio_video_sync(self):
        """Check audio-video synchronization."""
        print("\n[Test] Audio-Video Sync Analysis...")
        
        mel_path = self.base_path / "audio/mel_spectrograms.npy"
        if not mel_path.exists():
            self._add_result(TestResult(
                name="Audio-video sync",
                passed=False,
                details="Mel spectrograms not found"
            ))
            return
        
        mel = np.load(mel_path)
        n_frames = len(mel)
        
        # Analyze mel energy distribution
        mel_energy = mel.mean(axis=1)
        
        # Find high-energy (speech) and low-energy (silence) frames
        threshold = np.percentile(mel_energy, 50)
        speech_frames = np.sum(mel_energy > threshold)
        silence_frames = n_frames - speech_frames
        
        details = f"Total frames: {n_frames}\n"
        details += f"Speech frames (high energy): {speech_frames} ({100*speech_frames/n_frames:.1f}%)\n"
        details += f"Silence frames (low energy): {silence_frames} ({100*silence_frames/n_frames:.1f}%)\n"
        details += f"Mel energy range: [{mel_energy.min():.3f}, {mel_energy.max():.3f}]"
        
        # Sample some frame timestamps for manual verification
        print("\n  Sample frames for manual sync verification:")
        sample_indices = [0, n_frames//4, n_frames//2, 3*n_frames//4, n_frames-1]
        for idx in sample_indices:
            if idx < n_frames:
                timestamp = idx / 25.0  # Assuming 25 FPS
                energy = mel_energy[idx]
                print(f"    Frame {idx}: {timestamp:.2f}s (energy: {energy:.3f})")
        
        print("\n  To verify sync manually:")
        print("  1. Play the original video")
        print("  2. Go to the timestamps shown above")
        print("  3. Check if high energy = speech, low energy = silence")
        
        result = self._ask_pass_fail("Does audio-video sync appear correct?")
        if result is None:
            self._add_result(TestResult(
                name="Audio-video sync",
                passed=True,
                skipped=True,
                details=details
            ))
        else:
            self._add_result(TestResult(
                name="Audio-video sync",
                passed=result,
                requires_manual=True,
                details=details
            ))
    
    # -------------------------------------------------------------------------
    # Section 5: Processing Stats
    # -------------------------------------------------------------------------
    
    def _test_processing_stats(self):
        """Review processing statistics."""
        print("\n[Test] Processing Statistics...")
        
        metadata_path = self.base_path / "metadata.json"
        if not metadata_path.exists():
            self._add_result(TestResult(
                name="Processing statistics",
                passed=False,
                details="metadata.json not found"
            ))
            return
        
        with open(metadata_path) as f:
            meta = json.load(f)
        
        stats = meta.get("processing_stats", {})
        
        if not stats:
            self._add_result(TestResult(
                name="Processing statistics",
                passed=True,
                details="No processing stats recorded"
            ))
            return
        
        details_lines = []
        all_success_rates = []
        
        for video_path, video_stats in stats.items():
            video_name = Path(video_path).name
            processed = video_stats.get("processed_frames", 0)
            failed = video_stats.get("failed_frames", 0)
            success_rate = video_stats.get("success_rate", 0)
            all_success_rates.append(success_rate)
            
            details_lines.append(f"{video_name}:")
            details_lines.append(f"  Processed: {processed}, Failed: {failed}")
            details_lines.append(f"  Success rate: {success_rate*100:.1f}%")
        
        avg_success = np.mean(all_success_rates) if all_success_rates else 0
        passed = avg_success >= 0.95  # 95% threshold
        
        details = "\n".join(details_lines)
        details += f"\n\nAverage success rate: {avg_success*100:.1f}%"
        details += f"\n(Target: ≥95%)"
        
        self._add_result(TestResult(
            name="Processing statistics",
            passed=passed,
            details=details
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
        
        # Save report to file
        report_path = self.output_path / "test_report.json"
        
        # Helper to convert numpy types to Python native types
        def to_json_serializable(obj):
            if isinstance(obj, dict):
                return {k: to_json_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [to_json_serializable(v) for v in obj]
            elif isinstance(obj, (np.bool_, np.integer)):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        report_data = {
            "character_name": self.report.character_name,
            "timestamp": self.report.timestamp,
            "passed": self.report.passed_count,
            "failed": self.report.failed_count,
            "skipped": self.report.skipped_count,
            "all_passed": bool(self.report.all_passed),
            "results": [
                {
                    "name": r.name,
                    "passed": bool(r.passed),
                    "skipped": bool(r.skipped),
                    "details": to_json_serializable(r.details)
                }
                for r in self.report.results
            ]
        }
        with open(report_path, 'w') as f:
            json.dump(report_data, f, indent=2)
        print(f"\nReport saved to: {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Interactive manual testing for C1-1 Data Preparation Pipeline"
    )
    parser.add_argument(
        "--name", "-n",
        required=True,
        help="Character name (must have processed data)"
    )
    parser.add_argument(
        "--no-visual",
        action="store_true",
        help="Disable visual tests (skip image display)"
    )
    
    args = parser.parse_args()
    
    if not HAS_CV2 and not args.no_visual:
        print("Warning: OpenCV not available. Visual tests will be skipped.")
        print("Install with: pip install opencv-python")
    
    runner = ManualTestRunner(
        character_name=args.name,
        enable_visual=not args.no_visual
    )
    
    report = runner.run_all_tests()
    
    sys.exit(0 if report.all_passed else 1)


if __name__ == "__main__":
    main()
