#!/usr/bin/env python3
"""
Interactive manual checks of a trained Stage 1 visual editor.

The editor gets the inputs it is trained on: the frame being edited with its editor mask
zeroed (the whole frame for a LipsChange editor), a reference drawn from the trained
character's reference pool, and z_lips from the lips encoder on a driving frame's
blendshapes and mouth crop. The reference is never the frame being edited, so the mouth
of an output can only come from z_lips.

Usage:
    # The best checkpoints of a directory (character_loader's priority: EMA first)
    python -m flash_lips.scripts.tests.manual_test_runner_stage1 --name obama_bench_test \\
        --references obama_bench_train --checkpoint output/ec2/<host>/<run>/output/obama_bench_train

    # Two given checkpoint files
    python -m flash_lips.scripts.tests.manual_test_runner_stage1 --name obama_bench_test \\
        --references obama_bench_train --editor <dir>/visual_editor_best.pt --encoder <dir>/lips_encoder_best.pt

--name is the character whose frames are edited (a held-out clip, or the trained
character); --references is the trained character, whose reference pool supplies the
references. The checkpoint directory defaults to checkpoints/<references>.
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

_ROOT = Path(__file__).parents[2]  # flash_lips/

import numpy as np
import torch

# Optional imports for visual tests
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG
from flash_lips.scripts.evaluation.metrics import crop_boxes, mouth_boxes, psnr

# The self-reconstruction PSNR the editor should reach in the box around the lips
MOUTH_PSNR_TARGET_DB = 25.0
# Outputs for different z_lips whose mean absolute difference stays below this are taken
# as identical: the editor ignores z_lips
IDENTICAL_OUTPUT_DIFF = 1e-4


def select_diverse_mouths(landmarks: np.ndarray, candidates: Sequence[int], n: int,
                          seed: int) -> List[int]:
    """n of the candidate frames whose mouth shapes differ most (farthest-point sampling).

    A shape is the frame's InsightFace mouth points, centred on their mean and scaled to
    unit norm, so where the mouth sits and how large it is do not count.

    Args:
        landmarks: (N, 106, 2) InsightFace landmarks of the character's frames.
        candidates: frame indices to choose from.
        seed: draws the first frame.

    Raises:
        ValueError: fewer than n candidates.
    """
    candidates = np.asarray(candidates)
    if len(candidates) < n:
        raise ValueError(f"{n} mouth shapes requested from {len(candidates)} candidate frames")
    mouth = landmarks[:, PIPELINE_CONFIG.MOUTH_ALL_START:PIPELINE_CONFIG.MOUTH_ALL_END, :].astype(np.float64)
    mouth = mouth - mouth.mean(axis=1, keepdims=True)
    mouth = mouth.reshape(len(mouth), -1)
    norms = np.linalg.norm(mouth, axis=1, keepdims=True)
    mouth = mouth / np.where(norms > 0, norms, 1.0)

    shapes = mouth[candidates]
    first = int(np.random.RandomState(seed).randint(len(candidates)))
    selected = [int(candidates[first])]
    nearest = np.linalg.norm(shapes - shapes[first], axis=1)
    while len(selected) < n:
        k = int(np.argmax(nearest))
        selected.append(int(candidates[k]))
        nearest = np.minimum(nearest, np.linalg.norm(shapes - shapes[k], axis=1))
    return selected


def mouth_psnr(output: np.ndarray, target: np.ndarray, lips_mask: np.ndarray) -> float:
    """PSNR in dB of an RGB uint8 frame against its target in the box around the target's
    lips: EX-01's psnr_mouth for one frame.

    Args:
        output, target: (H, W, 3) RGB uint8.
        lips_mask: (H, W) the target's lips mask (MaskGenerator.create_lips_mask).
    """
    box = mouth_boxes(lips_mask[None])
    out_crop, tgt_crop = crop_boxes(output[None], box)[0], crop_boxes(target[None], box)[0]
    return float(psnr(out_crop[None], tgt_crop[None])[0])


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


def _label(panel: np.ndarray, text: str) -> np.ndarray:
    panel = panel.copy()
    cv2.putText(panel, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return panel


class Stage1ManualTestRunner:
    """Interactive manual test runner for the Stage 1 visual editor."""

    def __init__(
        self,
        character_name: str,
        references_name: str,
        checkpoint_dir: Optional[Path] = None,
        editor_path: Optional[Path] = None,
        encoder_path: Optional[Path] = None,
        enable_visual: bool = True,
        n_samples: int = 10,
        n_transfers: int = 8,
        device: Optional[str] = None,
    ):
        self.character_name = character_name
        self.enable_visual = enable_visual and HAS_CV2
        self.n_samples = n_samples
        self.n_transfers = n_transfers

        self.data_path = _ROOT / "data/characters" / character_name
        self.references_path = _ROOT / "data/characters" / references_name
        self.output_path = _ROOT / "output/tests/manual_test_runner_stage1" / character_name
        self.output_path.mkdir(parents=True, exist_ok=True)

        if not self.data_path.exists():
            print(f"\n[ERROR] Character data not found: {self.data_path}")
            print("Run the data preparation pipeline first:")
            print(f"  python -m flash_lips.scripts.preprocessing.prepare_character --video VIDEO --name {character_name}")
            sys.exit(1)

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._load_models(checkpoint_dir, editor_path, encoder_path)
        self.report = TestReport(
            character_name=character_name,
            timestamp=datetime.now().isoformat(),
            checkpoint_path=f"{self.editor_path} + {self.encoder_path}",
        )
        self._load_character()
        self._load_references()

    def _load_models(self, checkpoint_dir: Optional[Path], editor_path: Optional[Path],
                     encoder_path: Optional[Path]):
        """Load the visual editor and lips encoder: two given files, or the best of a directory."""
        print(f"\n[INFO] Loading models on {self.device}...")
        from flash_lips.scripts.models.character_loader import load_character_models, load_models

        try:
            if editor_path is not None:
                models = load_models(editor_path, encoder_path, device=self.device)
            else:
                models = load_character_models(checkpoint_dir, device=self.device)
        except (FileNotFoundError, ValueError) as e:
            print(f"\n[ERROR] {e}")
            sys.exit(1)

        self.visual_editor = models.visual_editor
        self.lips_encoder = models.lips_encoder
        self.editor_type = models.editor_type
        self.editor_path, self.encoder_path = models.editor_path, models.encoder_path
        print(f"  [{models.editor_type}] Visual Editor: {models.editor_path}")
        print(f"  Lips Encoder:    {models.encoder_path}")
        print("  [OK] Models loaded successfully")

    def _load_character(self):
        """The edited character's frames, landmarks (for the masks) and blendshapes."""
        from flash_lips.scripts.training.mask_generator import MaskGenerator

        self.frames = sorted((self.data_path / "frames").glob("*.png"))
        if not self.frames:
            print(f"\n[ERROR] No frames in {self.data_path / 'frames'}")
            sys.exit(1)

        landmarks_path = self.data_path / "landmarks" / "landmarks.npy"
        blendshapes_path = self.data_path / "landmarks" / "blendshapes.npy"
        for path, fix in ((landmarks_path, "prepare_character"), (blendshapes_path, "extract_blendshapes")):
            if not path.exists():
                print(f"\n[ERROR] Not found: {path}")
                print(f"  Run: python -m flash_lips.scripts.preprocessing.{fix} --name {self.character_name}")
                sys.exit(1)
        self.landmarks = np.load(landmarks_path)
        self.blendshapes = np.load(blendshapes_path)
        self.mask_generator = MaskGenerator(image_size=(256, 256), landmarks=self.landmarks)
        print(f"  [OK] {len(self.frames)} frames, landmarks {self.landmarks.shape}, "
              f"blendshapes {self.blendshapes.shape}")

    def _load_references(self):
        """The trained character's reference pool, and one reference per frame drawn as the
        evaluation harness draws them."""
        from flash_lips.scripts.evaluation.stage1 import reference_choice, reference_pool

        try:
            self.reference_pool = reference_pool(self.references_path)
        except FileNotFoundError as e:
            print(f"\n[ERROR] {e}")
            print("  --references names the trained character, whose reference pool the editor saw in training.")
            sys.exit(1)
        n_frames = int(self.frames[-1].stem) + 1
        self.reference_index = reference_choice(n_frames, len(self.reference_pool))
        print(f"  [OK] {len(self.reference_pool)} references from {self.references_path.name}")

    # -------------------------------------------------------------------------
    # Inputs and outputs
    # -------------------------------------------------------------------------

    def _frame(self, frame_path: Path) -> Tuple[np.ndarray, torch.Tensor]:
        """(BGR uint8 for display, (1, 3, H, W) RGB tensor in [0, 1])."""
        bgr = cv2.imread(str(frame_path))
        return bgr, self._tensor(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def _tensor(self, rgb: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(self.device)

    def _reference(self, frame_idx: int) -> Tuple[np.ndarray, torch.Tensor]:
        """The pool reference of a frame: (BGR uint8, tensor)."""
        rgb = self.reference_pool[self.reference_index[frame_idx]]
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), self._tensor(rgb)

    def _z_lips(self, frame_idx: int, image: torch.Tensor) -> torch.Tensor:
        """z_lips of a frame: its blendshapes and the mouth crop its training mask boxes."""
        blendshapes = torch.from_numpy(self.blendshapes[frame_idx]).float().unsqueeze(0).to(self.device)
        mask = self.mask_generator.create_mouth_mask(frame_idx).unsqueeze(0).to(self.device)
        return self.lips_encoder(blendshapes, image, mask)

    def _edit(self, target_idx: int, target: torch.Tensor, reference: torch.Tensor,
              z_lips: torch.Tensor) -> torch.Tensor:
        """The target frame edited to z_lips. A Stage 1 editor (R_phi) was trained on
        frames with its editor mask zeroed (editor_mask_of), a LipsChange editor (L_theta)
        on whole frames."""
        from flash_lips.scripts.models.editor_mask import editor_mask_of

        if self.editor_type == "lipschange":
            editor_input = target
        else:
            mask = editor_mask_of(self.visual_editor).mask(self.mask_generator, target_idx)
            editor_input = target * (1 - mask.unsqueeze(0).to(self.device))
        return self.visual_editor(editor_input, reference, z_lips)

    @staticmethod
    def _rgb(output: torch.Tensor) -> np.ndarray:
        return (output.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)

    def _show(self, title: str, images: List[np.ndarray]):
        print("\n  Press any key to advance, ESC to finish early\n")
        for img in images:
            cv2.imshow(title, img)
            if cv2.waitKey(0) == 27:  # ESC
                break
        cv2.destroyAllWindows()

    # -------------------------------------------------------------------------
    # Run
    # -------------------------------------------------------------------------

    def run_all_tests(self) -> TestReport:
        """Run all manual tests interactively."""
        self._print_header()

        print("\n" + "=" * 60)
        print("SECTION 1: MODEL ARCHITECTURE VALIDATION")
        print("=" * 60)
        self._test_model_loaded()
        self._test_forward_pass()

        print("\n" + "=" * 60)
        print("SECTION 2: SELF-RECONSTRUCTION QUALITY")
        print("=" * 60)
        self._test_self_reconstruction()

        print("\n" + "=" * 60)
        print("SECTION 3: CROSS-RECONSTRUCTION (Mouth Transfer)")
        print("=" * 60)
        self._test_cross_reconstruction()

        print("\n" + "=" * 60)
        print("SECTION 4: VISUAL ARTIFACT INSPECTION")
        print("=" * 60)
        self._test_mask_boundaries()
        self._test_identity_preservation()

        print("\n" + "=" * 60)
        print("SECTION 5: QUANTITATIVE METRICS")
        print("=" * 60)
        self._test_psnr_metrics()

        self._print_report()
        return self.report

    def _print_header(self):
        print("\n" + "=" * 60)
        print("MANUAL TEST RUNNER - Stage 1 Visual Editor")
        print("=" * 60)
        print(f"Character:   {self.character_name}")
        print(f"Data path:   {self.data_path}")
        print(f"References:  {self.references_path}")
        print(f"Output path: {self.output_path}")
        print(f"Device:      {self.device}")
        print(f"Visual tests: {'Enabled' if self.enable_visual else 'Disabled'}")
        print(f"Editor:      {self.editor_path} ({self.editor_type})")
        print(f"Encoder:     {self.encoder_path}")
        print("=" * 60)

    def _add_result(self, result: TestResult):
        self.report.results.append(result)
        status = "[SKIP]" if result.skipped else ("[PASS]" if result.passed else "[FAIL]")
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

    def _add_manual_result(self, name: str, question: str, details: str = ""):
        answer = self._ask_pass_fail(question)
        if answer is None:
            self._add_result(TestResult(name=name, passed=True, skipped=True))
        else:
            self._add_result(TestResult(name=name, passed=answer, requires_manual=True, details=details))

    def _skip_visual(self, name: str) -> bool:
        if not self.enable_visual:
            self._add_result(TestResult(name=name, passed=True, skipped=True, details="Visual tests disabled"))
            return True
        return False

    # -------------------------------------------------------------------------
    # Section 1: Model Architecture
    # -------------------------------------------------------------------------

    def _test_model_loaded(self):
        """Verify models loaded successfully."""
        print("\n[Test] Model Loading...")
        try:
            ve_params = self.visual_editor.get_param_summary()
            le_params = self.lips_encoder.get_param_summary()
            details = f"Visual Editor: {ve_params['trainable']:,} trainable params\n"
            details += f"Lips Encoder: {le_params['total']:,} total params"
            self._add_result(TestResult(name="Models loaded", passed=True, details=details))
        except Exception as e:
            self._add_result(TestResult(name="Models loaded", passed=False, details=f"Error: {e}"))

    def _test_forward_pass(self):
        """Test basic forward pass."""
        print("\n[Test] Forward Pass...")
        try:
            with torch.no_grad():
                target_masked = torch.randn(1, 3, 256, 256, device=self.device)
                reference = torch.randn(1, 3, 256, 256, device=self.device)
                z_lips = torch.randn(1, self.visual_editor.z_lips_dim, device=self.device)
                output = self.visual_editor(target_masked, reference, z_lips)
                assert output.shape == (1, 3, 256, 256), f"Unexpected shape: {output.shape}"
                assert not torch.isnan(output).any(), "Output contains NaN"
                assert not torch.isinf(output).any(), "Output contains Inf"
                self._add_result(TestResult(
                    name="Forward pass",
                    passed=True,
                    details=f"Output shape: {tuple(output.shape)}, range: [{output.min():.3f}, {output.max():.3f}]"
                ))
        except Exception as e:
            self._add_result(TestResult(name="Forward pass", passed=False, details=f"Error: {e}"))

    # -------------------------------------------------------------------------
    # Section 2: Self-Reconstruction
    # -------------------------------------------------------------------------

    def _test_self_reconstruction(self):
        """Each frame edited to its own z_lips, with a pool reference."""
        print("\n[Test] Self-Reconstruction Quality...")
        if self._skip_visual("Self-reconstruction"):
            return
        if len(self.frames) < self.n_samples:
            self._add_result(TestResult(name="Self-reconstruction", passed=False,
                                        details=f"Not enough frames ({len(self.frames)} < {self.n_samples})"))
            return

        sample = np.random.RandomState(42).choice(len(self.frames), size=self.n_samples, replace=False)
        print(f"\n  Processing {self.n_samples} frames for self-reconstruction...")
        results = []
        with torch.no_grad():
            for i in sample:
                frame_path = self.frames[i]
                frame_idx = int(frame_path.stem)
                bgr, image = self._frame(frame_path)
                ref_bgr, reference = self._reference(frame_idx)
                output = self._edit(frame_idx, image, reference, self._z_lips(frame_idx, image))
                out_bgr = cv2.cvtColor(self._rgb(output), cv2.COLOR_RGB2BGR)
                comparison = np.hstack([
                    _label(bgr, f"Original {frame_path.stem}"),
                    _label(ref_bgr, "Reference"),
                    _label(out_bgr, "Reconstructed"),
                ])
                results.append(comparison)
                cv2.imwrite(str(self.output_path / f"self_recon_{frame_path.stem}.png"), comparison)

        print(f"  Saved {len(results)} comparison images to {self.output_path}")
        print("\n  Check that:")
        print("    - The mouth matches the original's, not the reference's")
        print(f"    - It is as sharp as the original (Section 5 measures PSNR > {MOUTH_PSNR_TARGET_DB:g} dB)")
        print("    - No visible artifacts or colour shifts")
        self._show("Self-Reconstruction Check", results)
        self._add_manual_result("Self-reconstruction", "Does the mouth region match the original closely?",
                                f"Reviewed {len(results)} frames")

    # -------------------------------------------------------------------------
    # Section 3: Cross-Reconstruction
    # -------------------------------------------------------------------------

    def _test_cross_reconstruction(self):
        """One frame edited to the z_lips of frames with the most different mouths."""
        print("\n[Test] Cross-Reconstruction (Mouth Transfer)...")
        if self._skip_visual("Cross-reconstruction"):
            return
        if len(self.frames) <= self.n_transfers:
            self._add_result(TestResult(name="Cross-reconstruction", passed=False, details="Not enough frames"))
            return

        target_path = self.frames[np.random.RandomState(123).randint(len(self.frames))]
        target_idx = int(target_path.stem)
        candidates = [int(p.stem) for p in self.frames if int(p.stem) != target_idx]
        sources = select_diverse_mouths(self.landmarks, candidates, self.n_transfers, seed=42)
        print(f"\n  Target frame {target_path.stem}; {len(sources)} mouth sources of the most different shapes")

        results, z_all, out_all = [], [], []
        with torch.no_grad():
            target_bgr, target = self._frame(target_path)
            ref_bgr, reference = self._reference(target_idx)
            frame_paths = {int(p.stem): p for p in self.frames}
            for src_idx in sources:
                src_path = frame_paths[src_idx]
                src_bgr, src = self._frame(src_path)
                z_lips = self._z_lips(src_idx, src)
                output = self._edit(target_idx, target, reference, z_lips)
                z_all.append(z_lips)
                out_all.append(output)
                out_bgr = cv2.cvtColor(self._rgb(output), cv2.COLOR_RGB2BGR)
                comparison = np.hstack([
                    _label(target_bgr, f"Target {target_path.stem}"),
                    _label(ref_bgr, "Reference"),
                    _label(src_bgr, f"Mouth source {src_path.stem}"),
                    _label(out_bgr, "Result"),
                ])
                results.append(comparison)
                cv2.imwrite(str(self.output_path / f"cross_recon_{src_path.stem}.png"), comparison)
        print(f"  Saved {len(results)} cross-reconstruction examples to {self.output_path}")

        pairs = [(i, j) for i in range(len(out_all)) for j in range(i + 1, len(out_all))]
        z_diff = np.array([(z_all[i] - z_all[j]).abs().mean().item() for i, j in pairs])
        out_diff = np.array([(out_all[i] - out_all[j]).abs().mean().item() for i, j in pairs])
        print(f"  z_lips between sources:  mean |diff| {z_diff.mean():.4f} (min {z_diff.min():.4f})")
        print(f"  Outputs between sources: mean |diff| {out_diff.mean():.4f} (min {out_diff.min():.4f})")
        if out_diff.max() < IDENTICAL_OUTPUT_DIFF:
            self._add_result(TestResult(
                name="Cross-reconstruction", passed=False,
                details="All outputs are identical: the editor ignores z_lips",
            ))
            return

        print("\n  Check that:")
        print("    - The result has the target's face and the reference's identity (eyes, nose, skin)")
        print("    - The result has the mouth source's mouth shape, as open as the source")
        print("    - No artifacts or inconsistencies")
        self._show("Cross-Reconstruction Check", results)
        self._add_manual_result("Cross-reconstruction",
                                "Does mouth shape transfer correctly while preserving identity?",
                                f"Reviewed {len(results)} transfers")

    # -------------------------------------------------------------------------
    # Section 4: Visual Artifacts
    # -------------------------------------------------------------------------

    def _test_mask_boundaries(self):
        """Check for mask boundary artifacts."""
        print("\n[Test] Mask Boundary Artifacts...")
        if self._skip_visual("Mask boundaries"):
            return
        self._add_manual_result(
            "Mask boundaries",
            "Review saved images in output folder. Are mask edges seamless (no visible seams/color shifts)?",
            f"Review images in {self.output_path}",
        )

    def _test_identity_preservation(self):
        """Check identity is preserved outside mouth region."""
        print("\n[Test] Identity Preservation...")
        if self._skip_visual("Identity preservation"):
            return
        self._add_manual_result("Identity preservation",
                                "In cross-reconstruction, does the non-mouth region match the target's?")

    # -------------------------------------------------------------------------
    # Section 5: Quantitative Metrics
    # -------------------------------------------------------------------------

    def _test_psnr_metrics(self):
        """Self-reconstruction PSNR in the box around the lips (EX-01's psnr_mouth) of 20 frames."""
        print("\n[Test] PSNR Metrics...")
        n = 20
        if len(self.frames) < n:
            self._add_result(TestResult(name="PSNR metrics", passed=False, details="Not enough frames"))
            return

        sample = np.random.RandomState(456).choice(len(self.frames), size=n, replace=False)
        values = []
        with torch.no_grad():
            for i in sample:
                frame_path = self.frames[i]
                frame_idx = int(frame_path.stem)
                bgr, image = self._frame(frame_path)
                _, reference = self._reference(frame_idx)
                output = self._edit(frame_idx, image, reference, self._z_lips(frame_idx, image))
                lips = self.mask_generator.create_lips_mask(frame_idx)[0].numpy()
                values.append(mouth_psnr(self._rgb(output), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), lips))

        values = np.array(values)
        details = (f"Average PSNR around the lips: {values.mean():.2f} dB\n"
                   f"Range: [{values.min():.2f}, {values.max():.2f}] dB\n"
                   f"Target: > {MOUTH_PSNR_TARGET_DB:g} dB")
        self._add_result(TestResult(name="PSNR metrics", passed=bool(values.mean() > MOUTH_PSNR_TARGET_DB),
                                    details=details))

    # -------------------------------------------------------------------------
    # Report
    # -------------------------------------------------------------------------

    def _print_report(self):
        """Print the final report and save it as JSON."""
        print("\n" + "=" * 60)
        print("FINAL TEST REPORT")
        print("=" * 60)
        print(f"Character: {self.report.character_name}")
        print(f"Timestamp: {self.report.timestamp}")
        print(f"Checkpoint: {self.report.checkpoint_path}")
        print("-" * 60)
        print(f"Passed:  {self.report.passed_count}")
        print(f"Failed:  {self.report.failed_count}")
        print(f"Skipped: {self.report.skipped_count}")
        print("-" * 60)
        if self.report.all_passed:
            print("[OK] ALL TESTS PASSED")
        else:
            print("[FAIL] SOME TESTS FAILED:")
            for r in self.report.results:
                if not r.passed and not r.skipped:
                    print(f"  - {r.name}")
        print("=" * 60)

        report_data = {
            "character_name": self.report.character_name,
            "references": self.references_path.name,
            "timestamp": self.report.timestamp,
            "checkpoint_path": self.report.checkpoint_path,
            "passed": int(self.report.passed_count),
            "failed": int(self.report.failed_count),
            "skipped": int(self.report.skipped_count),
            "all_passed": bool(self.report.all_passed),
            "results": [
                {"name": r.name, "passed": bool(r.passed), "skipped": bool(r.skipped), "details": r.details}
                for r in self.report.results
            ],
        }
        report_path = self.output_path / "test_report.json"
        with open(report_path, 'w') as f:
            json.dump(report_data, f, indent=2)
        print(f"\nReport saved to: {report_path}")
        print(f"Visual outputs saved to: {self.output_path}")


def main():
    parser = argparse.ArgumentParser(description="Interactive manual checks of a Stage 1 visual editor")
    parser.add_argument("--name", "-n", required=True,
                        help="Character whose frames are edited (a held-out clip, or the trained character)")
    parser.add_argument("--references", "-r", required=True,
                        help="The trained character: its reference pool supplies the references")
    parser.add_argument("--checkpoint", "-c", type=Path,
                        help="Checkpoint directory; its best checkpoints are used, EMA first "
                             "(default: checkpoints/<references>)")
    parser.add_argument("--editor", type=Path, help="A visual editor checkpoint file (with --encoder)")
    parser.add_argument("--encoder", type=Path, help="A lips encoder checkpoint file (with --editor)")
    parser.add_argument("--device", help="cuda or cpu (default: cuda when available)")
    parser.add_argument("--no-visual", action="store_true", help="Disable visual tests (skip image display)")
    parser.add_argument("--n-samples", type=int, default=10,
                        help="Frames for self-reconstruction (default: %(default)s)")
    parser.add_argument("--n-transfers", type=int, default=8,
                        help="Mouth sources for cross-reconstruction (default: %(default)s)")
    args = parser.parse_args()

    if (args.editor is None) != (args.encoder is None):
        parser.error("give both --editor and --encoder, or neither")
    if args.editor is not None and args.checkpoint is not None:
        parser.error("give --checkpoint or --editor/--encoder, not both")
    if args.checkpoint is not None and not args.checkpoint.is_dir():
        parser.error(f"--checkpoint must be a directory, got {args.checkpoint}; "
                     "name single files with --editor and --encoder")
    if not HAS_CV2 and not args.no_visual:
        print("Warning: OpenCV not available. Visual tests will be skipped.")
        print("Install with: pip install opencv-python")

    checkpoint_dir = args.checkpoint
    if args.editor is None and checkpoint_dir is None:
        checkpoint_dir = _ROOT / "checkpoints" / args.references
        print(f"\n[INFO] No checkpoint specified, using default: {checkpoint_dir}")

    runner = Stage1ManualTestRunner(
        character_name=args.name,
        references_name=args.references,
        checkpoint_dir=checkpoint_dir,
        editor_path=args.editor,
        encoder_path=args.encoder,
        enable_visual=not args.no_visual,
        n_samples=args.n_samples,
        n_transfers=args.n_transfers,
        device=args.device,
    )
    report = runner.run_all_tests()
    sys.exit(0 if report.all_passed else 1)


if __name__ == "__main__":
    main()
