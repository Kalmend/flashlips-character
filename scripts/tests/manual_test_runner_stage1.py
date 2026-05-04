#!/usr/bin/env python3
"""
Interactive Manual Testing Runner for C1-3 Visual Editor (Stage 1).

Guides the tester through all manual checks with automated data gathering
and interactive visual verification of reconstruction quality.

Usage:
    python -m flash_lips.scripts.tests.manual_test_runner_stage1 --name character_name
    python -m flash_lips.scripts.tests.manual_test_runner_stage1 --name character_name --checkpoint path/to/checkpoint
    
By default, looks for checkpoints in flash_lips/checkpoints/{character_name}/
Priority: best > latest > final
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


class Stage1ManualTestRunner:
    """Interactive manual test runner for Visual Editor."""
    
    def __init__(
        self,
        character_name: str,
        checkpoint_path: Optional[str] = None,
        enable_visual: bool = True,
        n_samples: int = 10
    ):
        self.character_name = character_name
        self.checkpoint_path = checkpoint_path
        self.enable_visual = enable_visual and HAS_CV2
        self.n_samples = n_samples
        
        self.data_path = _ROOT / "data/characters" / character_name
        self.output_path = _ROOT / "output/tests/manual_test_runner_stage1" / character_name
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        self.report = TestReport(
            character_name=character_name,
            timestamp=datetime.now().isoformat(),
            checkpoint_path=str(checkpoint_path) if checkpoint_path else None
        )
        
        # Check data exists
        if not self.data_path.exists():
            print(f"\n[ERROR] Character data not found: {self.data_path}")
            print("Run the data preparation pipeline first:")
            print(f"  python -m flash_lips.scripts.data.prepare_character --video VIDEO --name {character_name}")
            sys.exit(1)
        
        # Load models and mask generator
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load_models()
        self._load_mask_generator()
    
    def _load_mask_generator(self):
        """Load mask generator with landmarks."""
        print(f"\n[INFO] Loading mask generator...")
        
        try:
            from flash_lips.scripts.training.mask_generator import MaskGenerator
            
            # Load landmarks if available
            landmarks_path = self.data_path / "landmarks" / "landmarks.npy"
            if landmarks_path.exists():
                landmarks = np.load(landmarks_path)
                print(f"  [OK] Loaded landmarks: {landmarks.shape}")
            else:
                landmarks = None
                print(f"  [WARN] No landmarks found, will use ellipse fallback")
            
            self.mask_generator = MaskGenerator(image_size=(256, 256), landmarks=landmarks)
            
            # Load blendshapes for FlashLipsEncoder (MediaPipe ARKit 52-coefficient inputs)
            blendshapes_path = self.data_path / "landmarks" / "blendshapes.npy"
            if blendshapes_path.exists():
                self._blendshapes = np.load(blendshapes_path)
                print(f"  [OK] Loaded blendshapes: {self._blendshapes.shape}")
            else:
                self._blendshapes = None
                print(f"  [WARN] No blendshapes found (run extract_blendshapes.py), using zeros")
            
        except Exception as e:
            print(f"\n[ERROR] Failed to load mask generator: {e}")
            sys.exit(1)
    
    def _load_models(self):
        """Load Visual Editor and Lips Encoder models."""
        print(f"\n[INFO] Loading models on {self.device}...")
        
        try:
            from flash_lips.scripts.models import (
                FlashLipsEncoder, VisualEditor,
                load_flashlips_encoder, load_visual_editor
            )
            
            # Load from checkpoint
            checkpoint_path = Path(self.checkpoint_path)
            
            # Determine if this is a directory with multiple checkpoints or a single file
            if checkpoint_path.is_dir():
                # Look for best, then latest, then final checkpoint
                ve_ckpt = checkpoint_path / "visual_editor_best.pt"
                le_ckpt = checkpoint_path / "lips_encoder_best.pt"
                
                if not ve_ckpt.exists():
                    # Look for latest checkpoint
                    latest_ve = sorted(checkpoint_path.glob("visual_editor_latest_epoch*.pt"))
                    latest_le = sorted(checkpoint_path.glob("lips_encoder_latest_epoch*.pt"))
                    if latest_ve and latest_le:
                        ve_ckpt = latest_ve[-1]  # Get most recent
                        le_ckpt = latest_le[-1]
                    else:
                        # Fall back to final
                        ve_ckpt = checkpoint_path / "visual_editor_final.pt"
                        le_ckpt = checkpoint_path / "lips_encoder_final.pt"
                
                if not ve_ckpt.exists():
                    print(f"\n[ERROR] No trained checkpoint found in {checkpoint_path}")
                    print("Available checkpoints:")
                    checkpoints = list(checkpoint_path.glob("*.pt"))
                    if checkpoints:
                        for ckpt in sorted(checkpoints):
                            print(f"  - {ckpt.name}")
                    else:
                        print(f"  (no .pt files found)")
                    print("\nTrain a model first:")
                    print(f"  python -m flash_lips.scripts.training.train_stage1 \\")
                    print(f"      --character {self.character_name} --epochs 100")
                    sys.exit(1)
            else:
                ve_ckpt = checkpoint_path
                le_ckpt = checkpoint_path.parent / "lips_encoder_best.pt"
            
            print(f"  Loading Visual Editor from {ve_ckpt.name}")
            ve_result = load_visual_editor(ve_ckpt, device=self.device)
            self.visual_editor = ve_result.model
            
            print(f"  Loading Lips Encoder from {le_ckpt.name}")
            le_result = load_flashlips_encoder(le_ckpt, device=self.device)
            self.lips_encoder = le_result.model
            
            self.visual_editor.eval()
            self.lips_encoder.eval()
            
            print("  [OK] Models loaded successfully")
            
        except ImportError as e:
            print(f"\n[ERROR] Failed to import models: {e}")
            print("Ensure diffusers is installed: pip install diffusers")
            sys.exit(1)
        except Exception as e:
            print(f"\n[ERROR] Failed to load models: {e}")
            sys.exit(1)
    
    def run_all_tests(self) -> TestReport:
        """Run all manual tests interactively."""
        self._print_header()
        
        # Section 1: Model Architecture
        print("\n" + "="*60)
        print("SECTION 1: MODEL ARCHITECTURE VALIDATION")
        print("="*60)
        self._test_model_loaded()
        self._test_forward_pass()
        
        # Section 2: Self-Reconstruction Quality
        print("\n" + "="*60)
        print("SECTION 2: SELF-RECONSTRUCTION QUALITY")
        print("="*60)
        self._test_self_reconstruction()
        
        # Section 3: Cross-Reconstruction
        print("\n" + "="*60)
        print("SECTION 3: CROSS-RECONSTRUCTION (Mouth Transfer)")
        print("="*60)
        self._test_cross_reconstruction()
        
        # Section 4: Visual Artifacts
        print("\n" + "="*60)
        print("SECTION 4: VISUAL ARTIFACT INSPECTION")
        print("="*60)
        self._test_mask_boundaries()
        self._test_identity_preservation()
        
        # Section 5: Quantitative Metrics
        print("\n" + "="*60)
        print("SECTION 5: QUANTITATIVE METRICS")
        print("="*60)
        self._test_psnr_metrics()
        
        # Final Report
        self._print_report()
        
        return self.report
    
    def _print_header(self):
        """Print test header."""
        print("\n" + "="*60)
        print("MANUAL TEST RUNNER - C1-3 Visual Editor (Stage 1)")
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
        status = "[PASS]" if result.passed else ("[SKIP]" if result.skipped else "[FAIL]")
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
            
            self._add_result(TestResult(
                name="Models loaded",
                passed=True,
                details=details
            ))
        except Exception as e:
            self._add_result(TestResult(
                name="Models loaded",
                passed=False,
                details=f"Error: {e}"
            ))
    
    def _test_forward_pass(self):
        """Test basic forward pass."""
        print("\n[Test] Forward Pass...")
        
        try:
            with torch.no_grad():
                # Create dummy inputs
                target_masked = torch.randn(1, 3, 256, 256, device=self.device)
                reference = torch.randn(1, 3, 256, 256, device=self.device)
                z_lips = torch.randn(1, self.visual_editor.z_lips_dim, device=self.device)
                
                # Forward pass
                output = self.visual_editor(target_masked, reference, z_lips)
                
                # Verify output
                assert output.shape == (1, 3, 256, 256), f"Unexpected shape: {output.shape}"
                assert not torch.isnan(output).any(), "Output contains NaN"
                assert not torch.isinf(output).any(), "Output contains Inf"
                
                self._add_result(TestResult(
                    name="Forward pass",
                    passed=True,
                    details=f"Output shape: {tuple(output.shape)}, range: [{output.min():.3f}, {output.max():.3f}]"
                ))
        except Exception as e:
            self._add_result(TestResult(
                name="Forward pass",
                passed=False,
                details=f"Error: {e}"
            ))
    
    # -------------------------------------------------------------------------
    # Section 2: Self-Reconstruction
    # -------------------------------------------------------------------------
    
    def _test_self_reconstruction(self):
        """Test self-reconstruction quality."""
        print("\n[Test] Self-Reconstruction Quality...")
        
        if not self.enable_visual:
            self._add_result(TestResult(
                name="Self-reconstruction",
                passed=True,
                skipped=True,
                details="Visual tests disabled"
            ))
            return
        
        # Load test frames
        frames_dir = self.data_path / "frames"
        frames = sorted(frames_dir.glob("*.png"))
        
        if len(frames) < self.n_samples:
            self._add_result(TestResult(
                name="Self-reconstruction",
                passed=False,
                details=f"Not enough frames ({len(frames)} < {self.n_samples})"
            ))
            return
        
        # Select random frames
        np.random.seed(42)
        sample_indices = np.random.choice(len(frames), size=self.n_samples, replace=False)
        
        print(f"\n  Processing {self.n_samples} frames for self-reconstruction...")
        
        results = []
        
        with torch.no_grad():
            for idx in sample_indices:
                frame_path = frames[idx]
                frame_idx = int(frame_path.stem)
                
                # Load frame
                img = cv2.imread(str(frame_path))
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
                img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
                
                # Extract z_lips
                blendshapes_np = self._blendshapes[frame_idx] if self._blendshapes is not None else np.zeros(52, dtype=np.float32)
                bs_tensor = torch.from_numpy(blendshapes_np).float().unsqueeze(0).to(self.device)
                z_lips = self.lips_encoder(bs_tensor, img_tensor)
                
                # Create mask using same method as training
                mask = self.mask_generator.create_mouth_mask(frame_idx).unsqueeze(0).to(self.device)
                
                # Masked input
                img_masked = img_tensor * (1 - mask)
                
                # Reconstruct (pass mask to enforce disentanglement)
                output = self.visual_editor(img_masked, img_tensor, z_lips, ref_mouth_mask=mask)

                # Convert back to numpy
                output_np = output.cpu().squeeze(0).permute(1, 2, 0).numpy()
                output_np = np.clip(output_np * 255, 0, 255).astype(np.uint8)
                output_bgr = cv2.cvtColor(output_np, cv2.COLOR_RGB2BGR)
                
                # Create comparison image
                comparison = np.hstack([img, output_bgr])
                
                # Add labels
                cv2.putText(comparison, "Original", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(comparison, "Reconstructed", (256 + 10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(comparison, f"Frame {frame_path.stem}", (10, 250),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                results.append(comparison)
                
                # Save individual result
                output_path = self.output_path / f"self_recon_{frame_path.stem}.png"
                cv2.imwrite(str(output_path), comparison)
        
        print(f"  Saved {len(results)} comparison images to {self.output_path}")
        print("\n  Displaying comparison images...")
        print("  Check that:")
        print("    - Mouth region closely matches original")
        print("    - PSNR in mouth region > 25 dB (expected)")
        print("    - No visible artifacts or color shifts")
        print("\n  Press any key to advance, ESC to finish early\n")
        
        for i, img in enumerate(results):
            cv2.imshow("Self-Reconstruction Check", img)
            key = cv2.waitKey(0)
            if key == 27:  # ESC
                break
        
        cv2.destroyAllWindows()
        
        result = self._ask_pass_fail("Does the mouth region match the original closely?")
        if result is None:
            self._add_result(TestResult(name="Self-reconstruction", passed=True, skipped=True))
        else:
            self._add_result(TestResult(
                name="Self-reconstruction",
                passed=result,
                requires_manual=True,
                details=f"Reviewed {len(results)} frames"
            ))
    
    # -------------------------------------------------------------------------
    # Section 3: Cross-Reconstruction
    # -------------------------------------------------------------------------
    
    def _test_cross_reconstruction(self):
        """Test cross-reconstruction (mouth transfer)."""
        print("\n[Test] Cross-Reconstruction (Mouth Transfer)...")
        
        if not self.enable_visual:
            self._add_result(TestResult(
                name="Cross-reconstruction",
                passed=True,
                skipped=True,
                details="Visual tests disabled"
            ))
            return
        
        frames_dir = self.data_path / "frames"
        frames = sorted(frames_dir.glob("*.png"))
        
        if len(frames) < 5:
            self._add_result(TestResult(
                name="Cross-reconstruction",
                passed=False,
                details="Not enough frames"
            ))
            return
        
        print("\n  Creating mouth transfer examples...")
        print("  Selecting maximally different mouth shapes...")
        
        # Pick a reference frame
        np.random.seed(123)
        ref_idx = np.random.choice(len(frames))
        ref_frame_path = frames[ref_idx]
        
        # Select 5 frames with maximally different mouth shapes
        source_indices = self._select_diverse_mouth_shapes(
             frames, 
             ref_idx=ref_idx, 
             n_samples=50
        )
        
        results = []
        
        # DEBUG: Track outputs to detect if z_lips is being used
        all_z_lips = []
        all_outputs = []
        
        with torch.no_grad():
            # Load reference
            ref_img = cv2.imread(str(ref_frame_path))
            ref_rgb = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB) / 255.0
            ref_tensor = torch.from_numpy(ref_rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
            
            # Create mask for reference
            ref_frame_idx = int(ref_frame_path.stem)
            mask = self.mask_generator.create_mouth_mask(ref_frame_idx).unsqueeze(0).to(self.device)
            ref_masked = ref_tensor * (1 - mask)
            
            print(f"\n  DEBUG: Reference frame {ref_frame_idx}")
            print(f"  DEBUG: Mask coverage: {mask.sum().item() / mask.numel() * 100:.1f}%")
            
            for src_idx in source_indices:
                src_frame_path = frames[src_idx]
                
                # Load source frame for z_lips
                src_img = cv2.imread(str(src_frame_path))
                src_rgb = cv2.cvtColor(src_img, cv2.COLOR_BGR2RGB) / 255.0
                src_tensor = torch.from_numpy(src_rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
                
                # Extract z_lips from source
                src_frame_idx = int(src_frame_path.stem)
                blendshapes_np = self._blendshapes[src_frame_idx] if self._blendshapes is not None else np.zeros(52, dtype=np.float32)
                bs_tensor = torch.from_numpy(blendshapes_np).float().unsqueeze(0).to(self.device)
                z_lips = self.lips_encoder(bs_tensor, src_tensor)
                all_z_lips.append(z_lips.clone())
                
                # DEBUG: Print z_lips stats
                print(f"\n  DEBUG: Source frame {src_frame_path.stem}")
                print(f"    z_lips mean: {z_lips.mean().item():.6f}, std: {z_lips.std().item():.6f}")
                print(f"    z_lips min: {z_lips.min().item():.6f}, max: {z_lips.max().item():.6f}")
                
                # Reconstruct: reference identity + source mouth
                # CRITICAL: Pass mouth_mask to prevent reference from leaking mouth info
                # Without this, ref_backbone sees full reference and ignores z_lips!
                output = self.visual_editor(ref_masked, ref_tensor, z_lips, ref_mouth_mask=mask)
                all_outputs.append(output.clone())
                
                # Convert back
                output_np = output.cpu().squeeze(0).permute(1, 2, 0).numpy()
                output_np = np.clip(output_np * 255, 0, 255).astype(np.uint8)
                output_bgr = cv2.cvtColor(output_np, cv2.COLOR_RGB2BGR)
                
                # Create comparison: reference | source | output
                comparison = np.hstack([ref_img, src_img, output_bgr])
                
                cv2.putText(comparison, "Reference", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(comparison, "Mouth Source", (256 + 10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(comparison, "Result", (512 + 10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                results.append(comparison)
                
                # Save
                output_path = self.output_path / f"cross_recon_{src_frame_path.stem}.png"
                cv2.imwrite(str(output_path), comparison)
        
        print(f"  Saved {len(results)} cross-reconstruction examples to {self.output_path}")
        
        # DEBUG: Compare z_lips and outputs across different sources
        print("\n" + "="*60)
        print("  DEBUG: z_lips COMPARISON (should be DIFFERENT)")
        print("="*60)
        for i in range(len(all_z_lips)):
            for j in range(i + 1, len(all_z_lips)):
                diff = (all_z_lips[i] - all_z_lips[j]).abs().mean().item()
                print(f"    z_lips[{i}] vs z_lips[{j}]: diff = {diff:.6f}")
        
        print("\n" + "="*60)
        print("  DEBUG: OUTPUT COMPARISON (should be DIFFERENT if z_lips works)")
        print("="*60)
        for i in range(len(all_outputs)):
            for j in range(i + 1, len(all_outputs)):
                diff = (all_outputs[i] - all_outputs[j]).abs().mean().item()
                max_diff = (all_outputs[i] - all_outputs[j]).abs().max().item()
                print(f"    output[{i}] vs output[{j}]: mean_diff = {diff:.6f}, max_diff = {max_diff:.6f}")
        
        if len(all_outputs) >= 2:
            total_output_diff = sum(
                (all_outputs[i] - all_outputs[j]).abs().mean().item()
                for i in range(len(all_outputs))
                for j in range(i + 1, len(all_outputs))
            )
            if total_output_diff < 0.0001:
                print("\n  [ERROR] ALL OUTPUTS ARE IDENTICAL! z_lips is being IGNORED!")
                print("  This is a bug - even untrained models should produce different outputs.")
                
                # Trace through visual_editor internals to diagnose
                print("\n  DEEP DEBUG: Tracing through VisualEditor components...")
                z1, z2 = all_z_lips[0], all_z_lips[1]
                
                # z_lips is tiled spatially (no learned projection — paper §3.1.1)
                latent_h, latent_w = 32, 32
                z1_spatial = z1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, latent_h, latent_w)
                z2_spatial = z2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, latent_h, latent_w)
                spatial_diff = (z1_spatial - z2_spatial).abs().mean().item()
                print(f"    z_lips tiled diff: {spatial_diff:.6f}")
                
                # Check full conditioning
                z_masked = self.visual_editor.encode(ref_masked)
                z_ref = self.visual_editor.encode(ref_tensor)
                z_ref_adapted = self.visual_editor.ref_proj(z_ref)
                
                cond1 = torch.cat([z_masked, z_ref_adapted, z1_spatial], dim=1)
                cond2 = torch.cat([z_masked, z_ref_adapted, z2_spatial], dim=1)
                cond_diff = (cond1 - cond2).abs().mean().item()
                print(f"    conditioning diff: {cond_diff:.6f}")
                
                # Check UNet output
                delta1 = self.visual_editor.unet(cond1)
                delta2 = self.visual_editor.unet(cond2)
                delta_diff = (delta1 - delta2).abs().mean().item()
                print(f"    UNet delta_z diff: {delta_diff:.6f}")
                
                # Check final latent
                z_out1 = z_masked + delta1
                z_out2 = z_masked + delta2
                latent_diff = (z_out1 - z_out2).abs().mean().item()
                print(f"    Final latent diff: {latent_diff:.6f}")
                
                if spatial_diff < 0.0001:
                    print("\n  [ROOT CAUSE] z_lips vectors are identical — encoder not producing different outputs!")
                elif delta_diff < 0.0001:
                    print("\n  [ROOT CAUSE] UNet ignores z_lips_spatial in conditioning!")
                else:
                    print("\n  [ROOT CAUSE] Difference exists but is lost in VAE decode?")
            else:
                print(f"\n  [OK] Outputs differ (total diff: {total_output_diff:.6f})")
        
        print("\n  Displaying results...")
        print("  Check that:")
        print("    - Result has reference's identity (eyes, nose, skin)")
        print("    - Result has source's mouth shape")
        print("    - No artifacts or inconsistencies")
        print("\n  Press any key to advance, ESC to finish\n")
        
        for img in results:
            cv2.imshow("Cross-Reconstruction Check", img)
            key = cv2.waitKey(0)
            if key == 27:
                break
        
        cv2.destroyAllWindows()
        
        result = self._ask_pass_fail("Does mouth shape transfer correctly while preserving identity?")
        if result is None:
            self._add_result(TestResult(name="Cross-reconstruction", passed=True, skipped=True))
        else:
            self._add_result(TestResult(
                name="Cross-reconstruction",
                passed=result,
                requires_manual=True,
                details=f"Reviewed {len(results)} transfers"
            ))
    
    def _select_diverse_mouth_shapes(self, frames: List[Path], ref_idx: int, n_samples: int = 5) -> List[int]:
        """Select frames with maximally different mouth shapes using landmarks.
        
        Uses iterative farthest point sampling on mouth landmark distances.
        """
        landmarks_path = self.data_path / "landmarks" / "landmarks.npy"
        
        if not landmarks_path.exists():
            print("  [WARN] No landmarks found, falling back to random selection")
            available_indices = [i for i in range(len(frames)) if i != ref_idx]
            return list(np.random.choice(available_indices, size=min(n_samples, len(available_indices)), replace=False))
        
        landmarks = np.load(landmarks_path)
        
        # Extract mouth landmarks (indices 48-67 in 68-point model)
        # Flatten (x,y) coordinates into a single vector per frame
        mouth_landmarks = landmarks[:, 48:68, :].reshape(len(landmarks), -1)
        
        # Normalize by subtracting mean (center the mouth shape)
        mouth_landmarks = mouth_landmarks - mouth_landmarks.mean(axis=1, keepdims=True)
        
        # Compute norms for normalization
        norms = np.linalg.norm(mouth_landmarks, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)  # Avoid division by zero
        mouth_landmarks = mouth_landmarks / norms
        
        # Create candidate pool (exclude reference)
        candidates = [i for i in range(len(frames)) if i != ref_idx and i < len(landmarks)]
        
        if len(candidates) < n_samples:
            print(f"  [WARN] Only {len(candidates)} candidates available")
            return candidates
        
        # Iterative farthest point sampling
        selected = []
        
        # Start with a random candidate
        np.random.seed(42)
        selected.append(np.random.choice(candidates))
        
        while len(selected) < n_samples:
            # Compute minimum distance from each candidate to any selected frame
            min_distances = []
            for cand_idx in candidates:
                if cand_idx in selected:
                    min_distances.append(-1)  # Already selected
                    continue
                
                # Distance to all selected frames
                distances = [
                    np.linalg.norm(mouth_landmarks[cand_idx] - mouth_landmarks[sel_idx])
                    for sel_idx in selected
                ]
                min_distances.append(min(distances))
            
            # Select the candidate with maximum minimum distance
            min_distances = np.array(min_distances)
            valid_mask = min_distances >= 0
            if not valid_mask.any():
                break
            
            farthest_idx = candidates[np.argmax(min_distances)]
            selected.append(farthest_idx)
        
        print(f"  Selected {len(selected)} diverse mouth shapes")
        
        # Debug: print diversity metrics
        if len(selected) > 1:
            pairwise_dists = []
            for i in range(len(selected)):
                for j in range(i + 1, len(selected)):
                    dist = np.linalg.norm(mouth_landmarks[selected[i]] - mouth_landmarks[selected[j]])
                    pairwise_dists.append(dist)
            print(f"  Mouth shape diversity (mean pairwise distance): {np.mean(pairwise_dists):.4f}")
        
        return selected
    
    # -------------------------------------------------------------------------
    # Section 4: Visual Artifacts
    # -------------------------------------------------------------------------
    
    def _test_mask_boundaries(self):
        """Check for mask boundary artifacts."""
        print("\n[Test] Mask Boundary Artifacts...")
        
        if not self.enable_visual:
            self._add_result(TestResult(
                name="Mask boundaries",
                passed=True,
                skipped=True,
                details="Visual tests disabled"
            ))
            return
        
        result = self._ask_pass_fail(
            "Review saved images in output folder. Are mask edges seamless (no visible seams/color shifts)?"
        )
        
        if result is None:
            self._add_result(TestResult(name="Mask boundaries", passed=True, skipped=True))
        else:
            self._add_result(TestResult(
                name="Mask boundaries",
                passed=result,
                requires_manual=True,
                details=f"Review images in {self.output_path}"
            ))
    
    def _test_identity_preservation(self):
        """Check identity is preserved outside mouth region."""
        print("\n[Test] Identity Preservation...")
        
        if not self.enable_visual:
            self._add_result(TestResult(
                name="Identity preservation",
                passed=True,
                skipped=True,
                details="Visual tests disabled"
            ))
            return
        
        result = self._ask_pass_fail(
            "In cross-reconstruction, does the non-mouth region match the reference identity?"
        )
        
        if result is None:
            self._add_result(TestResult(name="Identity preservation", passed=True, skipped=True))
        else:
            self._add_result(TestResult(
                name="Identity preservation",
                passed=result,
                requires_manual=True
            ))
    
    # -------------------------------------------------------------------------
    # Section 5: Quantitative Metrics
    # -------------------------------------------------------------------------
    
    def _test_psnr_metrics(self):
        """Compute PSNR metrics for self-reconstruction."""
        print("\n[Test] PSNR Metrics...")
        
        frames_dir = self.data_path / "frames"
        frames = sorted(frames_dir.glob("*.png"))
        
        if len(frames) < 20:
            self._add_result(TestResult(
                name="PSNR metrics",
                passed=False,
                details="Not enough frames"
            ))
            return
        
        # Sample frames
        np.random.seed(456)
        sample_indices = np.random.choice(len(frames), size=20, replace=False)
        
        psnr_values = []
        
        with torch.no_grad():
            for idx in sample_indices:
                frame_path = frames[idx]
                frame_idx = int(frame_path.stem)
                
                # Load and process
                img = cv2.imread(str(frame_path))
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
                img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
                
                # Extract z_lips and reconstruct
                blendshapes_np = self._blendshapes[frame_idx] if self._blendshapes is not None else np.zeros(52, dtype=np.float32)
                bs_tensor = torch.from_numpy(blendshapes_np).float().unsqueeze(0).to(self.device)
                z_lips = self.lips_encoder(bs_tensor, img_tensor)
                mask = self.mask_generator.create_mouth_mask(frame_idx).unsqueeze(0).to(self.device)
                img_masked = img_tensor * (1 - mask)
                output = self.visual_editor(img_masked, img_tensor, z_lips, ref_mouth_mask=mask)

                # Compute PSNR in mouth region
                mouth_orig = img_tensor[:, :, 160:200, 100:156]
                mouth_recon = output[:, :, 160:200, 100:156]
                
                mse = torch.mean((mouth_orig - mouth_recon) ** 2).item()
                if mse > 0:
                    psnr = 10 * np.log10(1.0 / mse)
                    psnr_values.append(psnr)
        
        if psnr_values:
            avg_psnr = np.mean(psnr_values)
            min_psnr = np.min(psnr_values)
            max_psnr = np.max(psnr_values)
            
            details = f"Average PSNR: {avg_psnr:.2f} dB\n"
            details += f"Range: [{min_psnr:.2f}, {max_psnr:.2f}] dB\n"
            details += f"Target: > 25 dB"
            
            passed = avg_psnr > 25.0
            
            self._add_result(TestResult(
                name="PSNR metrics",
                passed=passed,
                details=details
            ))
        else:
            self._add_result(TestResult(
                name="PSNR metrics",
                passed=False,
                details="Failed to compute PSNR"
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
            print("[OK] ALL TESTS PASSED")
        else:
            print("[FAIL] SOME TESTS FAILED:")
            for r in self.report.results:
                if not r.passed and not r.skipped:
                    print(f"  - {r.name}")
        
        print("="*60)
        
        # Save report
        report_path = self.output_path / "test_report.json"
        
        # Convert numpy types to native Python types for JSON serialization
        def to_json_safe(obj):
            """Convert numpy types to Python native types."""
            if isinstance(obj, (np.bool_, bool)):
                return bool(obj)
            elif isinstance(obj, (np.integer, int)):
                return int(obj)
            elif isinstance(obj, (np.floating, float)):
                return float(obj)
            elif isinstance(obj, str):
                return str(obj)
            elif obj is None:
                return None
            return obj
        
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
        
        print(f"\nReport saved to: {report_path}")
        print(f"Visual outputs saved to: {self.output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Interactive manual testing for C1-3 Visual Editor (Stage 1)"
    )
    parser.add_argument(
        "--name", "-n",
        required=True,
        help="Character name (must have processed data)"
    )
    parser.add_argument(
        "--checkpoint", "-c",
        help="Path to checkpoint file or directory (default: flash_lips/checkpoints/{character_name})"
    )
    parser.add_argument(
        "--no-visual",
        action="store_true",
        help="Disable visual tests (skip image display)"
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=10,
        help="Number of samples for self-reconstruction (default: 10)"
    )
    
    args = parser.parse_args()
    
    if not HAS_CV2 and not args.no_visual:
        print("Warning: OpenCV not available. Visual tests will be skipped.")
        print("Install with: pip install opencv-python")
    
    # Auto-detect checkpoint directory if not provided
    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = _ROOT / "checkpoints" / args.name
        print(f"\n[INFO] No checkpoint specified, using default: {checkpoint_path}")
    
    runner = Stage1ManualTestRunner(
        character_name=args.name,
        checkpoint_path=checkpoint_path,
        enable_visual=not args.no_visual,
        n_samples=args.n_samples
    )
    
    report = runner.run_all_tests()
    
    sys.exit(0 if report.all_passed else 1)


if __name__ == "__main__":
    main()
