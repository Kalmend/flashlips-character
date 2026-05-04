#!/usr/bin/env python3
"""
Debug script to investigate why z_lips is being ignored.

Checks:
1. Data overlap between train/test splits
2. Mask coverage (is the mouth actually hidden?)
3. Model gradient flow (is z_lips pathway receiving gradients?)
4. Reference backbone seeing mouth (is masking working?)
5. Training progress (how long did it actually train?)
"""

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).parents[2]  # flash_lips/
sys.path.insert(0, str(_ROOT.parent))

import cv2
import numpy as np
import torch
from tqdm import tqdm

from flash_lips.scripts.data.config import FileNames as FILES


def check_data_overlap(character_name: str):
    """Check for overlap between train and test splits."""
    print("\n" + "="*60)
    print("CHECK 1: Data Split Overlap")
    print("="*60)
    
    data_path = _ROOT / "data/characters" / character_name
    
    # Load splits
    train_file = data_path / FILES.STAGE1_DIR / FILES.SPLITS_DIR / "train.txt"
    val_file = data_path / FILES.STAGE1_DIR / FILES.SPLITS_DIR / "val.txt"
    test_file = data_path / FILES.STAGE1_DIR / FILES.SPLITS_DIR / "test.txt"
    
    if not train_file.exists():
        print(f"[ERROR] Train split not found: {train_file}")
        return
    
    with open(train_file) as f:
        train_indices = set(int(line.strip()) for line in f)
    
    with open(val_file) as f:
        val_indices = set(int(line.strip()) for line in f)
    
    if test_file.exists():
        with open(test_file) as f:
            test_indices = set(int(line.strip()) for line in f)
    else:
        test_indices = set()
    
    # Check overlaps
    train_val_overlap = train_indices & val_indices
    train_test_overlap = train_indices & test_indices
    val_test_overlap = val_indices & test_indices
    
    print(f"Train set size: {len(train_indices)}")
    print(f"Val set size: {len(val_indices)}")
    print(f"Test set size: {len(test_indices)}")
    print()
    print(f"Train/Val overlap: {len(train_val_overlap)} samples")
    print(f"Train/Test overlap: {len(train_test_overlap)} samples")
    print(f"Val/Test overlap: {len(val_test_overlap)} samples")
    
    if train_val_overlap or train_test_overlap or val_test_overlap:
        print("\n[WARNING] Data leakage detected!")
        return False
    else:
        print("\n[OK] No overlap detected")
        return True


def check_mask_coverage(character_name: str):
    """Check if masks actually cover the mouth."""
    print("\n" + "="*60)
    print("CHECK 2: Mask Coverage")
    print("="*60)
    
    import sys
    from pathlib import Path
    # Add project root to path
    project_root = Path(__file__).parent.parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    data_path = _ROOT / "data/characters" / character_name
    frames_dir = data_path / "frames"
    output_dir = _ROOT / "output/tests/debug_zlips_usage" / "debug_masks"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load mask generator
    try:
        
        from flash_lips.scripts.training.mask_generator import MaskGenerator
        
        landmarks_path = data_path / "landmarks" / "landmarks.npy"
        if landmarks_path.exists():
            landmarks = np.load(landmarks_path)
        else:
            print("[ERROR] No landmarks found")
            return False
        
        mask_gen = MaskGenerator(image_size=(256, 256), landmarks=landmarks)
    except Exception as e:
        print(f"[ERROR] Failed to load mask generator: {e}")
        return False
    
    # Check a few frames
    frames = sorted(frames_dir.glob("*.png"))[:5]
    
    for frame_path in frames:
        frame_idx = int(frame_path.stem)
        
        # Load frame
        img = cv2.imread(str(frame_path))
        
        # Create mask
        mask = mask_gen.create_mouth_mask(frame_idx).numpy()
        mask_vis = (mask[0] * 255).astype(np.uint8)
        mask_vis_bgr = cv2.cvtColor(mask_vis, cv2.COLOR_GRAY2BGR)
        
        # Apply mask overlay
        overlay = img.copy()
        overlay[mask[0] > 0.5] = [0, 0, 255]  # Red for masked region
        blended = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)
        
        # Combine
        comparison = np.hstack([img, mask_vis_bgr, blended])
        
        cv2.putText(comparison, "Original", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(comparison, "Mask", (256 + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(comparison, "Overlay", (512 + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        output_path = output_dir / f"mask_check_{frame_path.stem}.png"
        cv2.imwrite(str(output_path), comparison)
    
    print(f"[OK] Saved mask visualizations to {output_dir}")
    print(f"     Check that red overlay covers the entire mouth region")
    return True


def check_zlips_gradient_flow(character_name: str, checkpoint_path: str):
    """Check if z_lips pathway receives gradients."""
    print("\n" + "="*60)
    print("CHECK 3: z_lips Gradient Flow")
    print("="*60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        import sys
        from pathlib import Path
        project_root = Path(__file__).parent.parent.parent.parent
        sys.path.insert(0, str(project_root))
        
        from flash_lips.scripts.models import load_flashlips_encoder, load_visual_editor
        
        checkpoint_path = Path(checkpoint_path)
        ve_ckpt = checkpoint_path / "visual_editor_best.pt"
        le_ckpt = checkpoint_path / "lips_encoder_best.pt"
        
        if not ve_ckpt.exists():
            ve_ckpt = checkpoint_path / "visual_editor_final.pt"
            le_ckpt = checkpoint_path / "lips_encoder_final.pt"
        
        visual_editor = load_visual_editor(ve_ckpt, device=device).model
        lips_encoder = load_flashlips_encoder(le_ckpt, device=device).model
        
        visual_editor.train()
        lips_encoder.train()
        
    except Exception as e:
        print(f"[ERROR] Failed to load models: {e}")
        return False
    
    # Create dummy batch
    target = torch.randn(2, 3, 256, 256, device=device, requires_grad=True)
    reference = torch.randn(2, 3, 256, 256, device=device)
    mask = torch.ones(2, 1, 256, 256, device=device)
    
    target_masked = target * (1 - mask)
    reference_masked = reference * (1 - mask)
    
    # Forward pass
    # blendshapes: zeros for gradient-flow check (random tensors, no real frames)
    dummy_blendshapes = torch.zeros(target.shape[0], 52, device=target.device)
    z_lips = lips_encoder(dummy_blendshapes, target)
    output = visual_editor(reference_masked, reference, z_lips, mouth_mask=mask)
    
    # Compute simple loss
    loss = output.mean()
    loss.backward()
    
    # Check gradients
    zlips_grad_norm = z_lips.grad.norm().item() if z_lips.grad is not None else 0
    target_grad_norm = target.grad.norm().item() if target.grad is not None else 0
    
    print(f"z_lips gradient norm: {zlips_grad_norm:.6f}")
    print(f"target gradient norm: {target_grad_norm:.6f}")
    
    if zlips_grad_norm < 1e-6:
        print("\n[ERROR] z_lips gradients are near zero!")
        print("        This means the pathway is not being used")
        return False
    else:
        print("\n[OK] z_lips gradients are flowing")
        return True


def check_zlips_sensitivity(character_name: str, checkpoint_path: str):
    """Check if model output changes when z_lips changes."""
    print("\n" + "="*60)
    print("CHECK 4: z_lips Sensitivity")
    print("="*60)
    
    import sys
    from pathlib import Path
    project_root = Path(__file__).parent.parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = _ROOT / "data/characters" / character_name
    output_dir = _ROOT / "output/tests/debug_zlips_usage" / "debug_zlips_sensitivity"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        
        from flash_lips.scripts.models import load_flashlips_encoder, load_visual_editor
        from flash_lips.scripts.training.mask_generator import MaskGenerator
        
        checkpoint_path = Path(checkpoint_path)
        ve_ckpt = checkpoint_path / "visual_editor_best.pt"
        le_ckpt = checkpoint_path / "lips_encoder_best.pt"
        
        if not ve_ckpt.exists():
            ve_ckpt = checkpoint_path / "visual_editor_final.pt"
            le_ckpt = checkpoint_path / "lips_encoder_final.pt"
        
        visual_editor = load_visual_editor(ve_ckpt, device=device).model
        lips_encoder = load_flashlips_encoder(le_ckpt, device=device).model
        
        visual_editor.eval()
        lips_encoder.eval()
        
        # Load mask generator and blendshapes
        landmarks_path = data_path / "landmarks" / "landmarks.npy"
        landmarks = np.load(landmarks_path) if landmarks_path.exists() else None
        mask_gen = MaskGenerator(image_size=(256, 256), landmarks=landmarks)
        blendshapes_path = data_path / "landmarks" / "blendshapes.npy"
        blendshapes_data = np.load(blendshapes_path) if blendshapes_path.exists() else None
        
    except Exception as e:
        print(f"[ERROR] Failed to load: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Load reference frame
    frames_dir = data_path / "frames"
    frames = sorted(frames_dir.glob("*.png"))
    
    if len(frames) < 3:
        print("[ERROR] Not enough frames")
        return False
    
    ref_frame = frames[0]
    src1_frame = frames[10] if len(frames) > 10 else frames[1]
    src2_frame = frames[20] if len(frames) > 20 else frames[2]
    
    # Load images
    ref_img = cv2.imread(str(ref_frame))
    src1_img = cv2.imread(str(src1_frame))
    src2_img = cv2.imread(str(src2_frame))
    
    ref_rgb = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB) / 255.0
    src1_rgb = cv2.cvtColor(src1_img, cv2.COLOR_BGR2RGB) / 255.0
    src2_rgb = cv2.cvtColor(src2_img, cv2.COLOR_BGR2RGB) / 255.0
    
    ref_tensor = torch.from_numpy(ref_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device)
    src1_tensor = torch.from_numpy(src1_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device)
    src2_tensor = torch.from_numpy(src2_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device)
    
    # Create mask
    ref_idx = int(ref_frame.stem)
    ref_mask = mask_gen.create_mouth_mask(ref_idx).unsqueeze(0).to(device)
    ref_masked = ref_tensor * (1 - ref_mask)
    
    with torch.no_grad():
        # Extract z_lips from different sources
        src1_idx = int(src1_frame.stem)
        src2_idx = int(src2_frame.stem)
        src1_bs = torch.from_numpy(blendshapes_data[src1_idx]).float().unsqueeze(0).to(device) if blendshapes_data is not None else torch.zeros(1, 52, device=device)
        src2_bs = torch.from_numpy(blendshapes_data[src2_idx]).float().unsqueeze(0).to(device) if blendshapes_data is not None else torch.zeros(1, 52, device=device)
        z_lips1 = lips_encoder(src1_bs, src1_tensor)
        z_lips2 = lips_encoder(src2_bs, src2_tensor)
        
        # Also try zero z_lips (should produce different output)
        z_lips_zero = torch.zeros_like(z_lips1)
        
        # Reconstruct with different z_lips
        output1 = visual_editor(ref_masked, ref_tensor, z_lips1, mouth_mask=ref_mask)
        output2 = visual_editor(ref_masked, ref_tensor, z_lips2, mouth_mask=ref_mask)
        output_zero = visual_editor(ref_masked, ref_tensor, z_lips_zero, mouth_mask=ref_mask)
        
        # Compute differences
        diff_1_2 = torch.mean((output1 - output2) ** 2).item()
        diff_1_zero = torch.mean((output1 - output_zero) ** 2).item()
        diff_2_zero = torch.mean((output2 - output_zero) ** 2).item()
        
        print(f"Output difference (src1 vs src2): {diff_1_2:.6f}")
        print(f"Output difference (src1 vs zero): {diff_1_zero:.6f}")
        print(f"Output difference (src2 vs zero): {diff_2_zero:.6f}")
        
        # Convert to images
        def tensor_to_bgr(t):
            t_np = t.cpu().squeeze(0).permute(1, 2, 0).numpy()
            t_np = np.clip(t_np * 255, 0, 255).astype(np.uint8)
            return cv2.cvtColor(t_np, cv2.COLOR_RGB2BGR)
        
        out1_bgr = tensor_to_bgr(output1)
        out2_bgr = tensor_to_bgr(output2)
        out_zero_bgr = tensor_to_bgr(output_zero)
        
        # Create comparison
        comparison = np.vstack([
            np.hstack([ref_img, src1_img, out1_bgr]),
            np.hstack([ref_img, src2_img, out2_bgr]),
            np.hstack([ref_img, np.zeros_like(ref_img), out_zero_bgr])
        ])
        
        cv2.putText(comparison, "Ref", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(comparison, "Src1", (256 + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(comparison, "Output1", (512 + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(comparison, "Src2", (256 + 10, 286),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(comparison, "Output2", (512 + 10, 286),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(comparison, "Output (zero z_lips)", (512 + 10, 542),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        output_path = output_dir / "zlips_sensitivity_test.png"
        cv2.imwrite(str(output_path), comparison)
    
    print(f"[OK] Saved comparison to {output_path}")
    
    if diff_1_2 < 0.001:
        print("\n[ERROR] Outputs are nearly identical! Model is ignoring z_lips!")
        print("        All three outputs should look different")
        return False
    elif diff_1_zero < 0.001 or diff_2_zero < 0.001:
        print("\n[WARNING] Zero z_lips produces same output as real z_lips!")
        print("          Model may not be using z_lips properly")
        return False
    else:
        print("\n[OK] Model responds to z_lips changes")
        return True


def check_reference_masking(character_name: str, checkpoint_path: str):
    """Check if reference backbone sees mouth when it shouldn't."""
    print("\n" + "="*60)
    print("CHECK 5: Reference Masking")
    print("="*60)
    
    import sys
    from pathlib import Path
    project_root = Path(__file__).parent.parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = _ROOT / "data/characters" / character_name
    output_dir = _ROOT / "output/tests/debug_zlips_usage" / "debug_reference"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        
        from flash_lips.scripts.models import load_flashlips_encoder, load_visual_editor
        from flash_lips.scripts.training.mask_generator import MaskGenerator
        
        checkpoint_path = Path(checkpoint_path)
        ve_ckpt = checkpoint_path / "visual_editor_best.pt"
        le_ckpt = checkpoint_path / "lips_encoder_best.pt"
        
        if not ve_ckpt.exists():
            ve_ckpt = checkpoint_path / "visual_editor_final.pt"
            le_ckpt = checkpoint_path / "lips_encoder_final.pt"
        
        visual_editor = load_visual_editor(ve_ckpt, device=device).model
        lips_encoder = load_flashlips_encoder(le_ckpt, device=device).model
        
        visual_editor.eval()
        lips_encoder.eval()
        
        # Load mask generator and blendshapes
        landmarks_path = data_path / "landmarks" / "landmarks.npy"
        landmarks = np.load(landmarks_path) if landmarks_path.exists() else None
        mask_gen = MaskGenerator(image_size=(256, 256), landmarks=landmarks)
        blendshapes_path = data_path / "landmarks" / "blendshapes.npy"
        blendshapes_data = np.load(blendshapes_path) if blendshapes_path.exists() else None
        
    except Exception as e:
        print(f"[ERROR] Failed to load: {e}")
        return False
    
    # Load two frames
    frames_dir = data_path / "frames"
    frames = sorted(frames_dir.glob("*.png"))
    
    if len(frames) < 2:
        print("[ERROR] Not enough frames")
        return False
    
    ref_frame = frames[0]
    src_frame = frames[10] if len(frames) > 10 else frames[-1]
    
    # Load images
    ref_img = cv2.imread(str(ref_frame))
    src_img = cv2.imread(str(src_frame))
    
    ref_rgb = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB) / 255.0
    src_rgb = cv2.cvtColor(src_img, cv2.COLOR_BGR2RGB) / 255.0
    
    ref_tensor = torch.from_numpy(ref_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device)
    src_tensor = torch.from_numpy(src_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device)
    
    # Create masks
    ref_idx = int(ref_frame.stem)
    src_idx = int(src_frame.stem)
    
    ref_mask = mask_gen.create_mouth_mask(ref_idx).unsqueeze(0).to(device)
    src_mask = mask_gen.create_mouth_mask(src_idx).unsqueeze(0).to(device)
    
    with torch.no_grad():
        # Extract z_lips from source
        src_bs = torch.from_numpy(blendshapes_data[src_idx]).float().unsqueeze(0).to(device) if blendshapes_data is not None else torch.zeros(1, 52, device=device)
        z_lips = lips_encoder(src_bs, src_tensor)
        
        # Test 1: WITH mouth_mask (correct)
        ref_masked = ref_tensor * (1 - ref_mask)
        output_correct = visual_editor(ref_masked, ref_tensor, z_lips, mouth_mask=ref_mask)
        
        # Test 2: WITHOUT mouth_mask (wrong - should see ref mouth leak)
        output_wrong = visual_editor(ref_masked, ref_tensor, z_lips, mouth_mask=None)
        
        # Convert to images
        out_correct_np = output_correct.cpu().squeeze(0).permute(1, 2, 0).numpy()
        out_correct_np = np.clip(out_correct_np * 255, 0, 255).astype(np.uint8)
        out_correct_bgr = cv2.cvtColor(out_correct_np, cv2.COLOR_RGB2BGR)
        
        out_wrong_np = output_wrong.cpu().squeeze(0).permute(1, 2, 0).numpy()
        out_wrong_np = np.clip(out_wrong_np * 255, 0, 255).astype(np.uint8)
        out_wrong_bgr = cv2.cvtColor(out_wrong_np, cv2.COLOR_RGB2BGR)
        
        # Create comparison
        comparison = np.vstack([
            np.hstack([ref_img, src_img, out_correct_bgr]),
            np.hstack([ref_img, src_img, out_wrong_bgr])
        ])
        
        cv2.putText(comparison, "Ref", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(comparison, "Src", (256 + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(comparison, "WITH mask (correct)", (512 + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(comparison, "WITHOUT mask (wrong)", (512 + 10, 286),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        output_path = output_dir / "reference_masking_test.png"
        cv2.imwrite(str(output_path), comparison)
    
    print(f"[OK] Saved comparison to {output_path}")
    print("     Top row (WITH mask): should show source mouth")
    print("     Bottom row (WITHOUT mask): should show reference mouth")
    print("     If both rows look the same → model ignoring z_lips!")
    return True


def check_training_progress(checkpoint_path: str):
    """Check how long the model actually trained."""
    print("\n" + "="*60)
    print("CHECK 5: Training Progress")
    print("="*60)
    
    checkpoint_path = Path(checkpoint_path)
    ve_ckpt = checkpoint_path / "visual_editor_best.pt"
    
    if not ve_ckpt.exists():
        ve_ckpt = checkpoint_path / "visual_editor_final.pt"
    
    if not ve_ckpt.exists():
        print(f"[ERROR] No checkpoint found in {checkpoint_path}")
        return False
    
    try:
        ckpt = torch.load(ve_ckpt, map_location='cpu', weights_only=False)
        epoch = ckpt.get('epoch', 'unknown')
        extra_state = ckpt.get('extra_state', {})
        val_losses = extra_state.get('val_losses', {})
        
        print(f"Checkpoint epoch: {epoch}")
        print(f"Validation losses:")
        for key, value in val_losses.items():
            print(f"  {key}: {value:.4f}")
        
        if epoch == 'unknown' or (isinstance(epoch, int) and epoch < 10):
            print("\n[WARNING] Model barely trained! Need at least 20-50 epochs")
            return False
        else:
            print("\n[OK] Model trained for sufficient epochs")
            return True
            
    except Exception as e:
        print(f"[ERROR] Failed to load checkpoint: {e}")
        return False


def visualize_training_inputs(character_name: str):
    """Visualize exactly what the model sees during training cross-reconstruction."""
    print("\n" + "="*60)
    print("CHECK 6: Training Input Visualization")
    print("="*60)
    
    import sys
    from pathlib import Path
    project_root = Path(__file__).parent.parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    data_path = _ROOT / "data/characters" / character_name
    output_dir = _ROOT / "output/tests/debug_zlips_usage" / "debug_training_inputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        from flash_lips.scripts.training.mask_generator import MaskGenerator
        
        landmarks_path = data_path / "landmarks" / "landmarks.npy"
        landmarks = np.load(landmarks_path) if landmarks_path.exists() else None
        mask_gen = MaskGenerator(image_size=(256, 256), landmarks=landmarks)
    except Exception as e:
        print(f"[ERROR] Failed to load: {e}")
        return False
    
    frames_dir = data_path / "frames"
    frames = sorted(frames_dir.glob("*.png"))
    
    if len(frames) < 2:
        print("[ERROR] Not enough frames")
        return False
    
    # Pick two different frames
    target_frame = frames[0]
    ref_frame = frames[20] if len(frames) > 20 else frames[-1]
    
    target_img = cv2.imread(str(target_frame))
    ref_img = cv2.imread(str(ref_frame))
    
    target_idx = int(target_frame.stem)
    ref_idx = int(ref_frame.stem)
    
    target_mask = mask_gen.create_mouth_mask(target_idx).numpy()[0]
    ref_mask = mask_gen.create_mouth_mask(ref_idx).numpy()[0]
    
    # Create visualizations for cross-reconstruction training
    # What the model SHOULD see:
    # 1. z_masked input: reference with reference's mouth masked
    # 2. ref_backbone input: reference with reference's mouth masked (identity source)
    # 3. z_lips: from target (mouth source)
    # 4. Supervision: output mouth → target, output identity → reference
    
    # Visualize each input
    ref_masked_vis = ref_img.copy()
    ref_masked_vis[ref_mask > 0.5] = 0  # Black out mouth
    
    target_masked_vis = target_img.copy()
    target_masked_vis[target_mask > 0.5] = 0
    
    # Create detailed visualization
    h, w = 256, 256
    canvas = np.zeros((h * 3, w * 4, 3), dtype=np.uint8)
    
    # Row 1: The two source frames
    canvas[0:h, 0:w] = target_img
    canvas[0:h, w:2*w] = ref_img
    cv2.putText(canvas, "TARGET (mouth src)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(canvas, "REFERENCE (identity)", (w+10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Row 2: What model inputs SHOULD be (CORRECT)
    canvas[h:2*h, 0:w] = ref_masked_vis  # z_masked: reference with ref mouth masked
    canvas[h:2*h, w:2*w] = ref_masked_vis  # ref_backbone: reference with ref mouth masked
    canvas[h:2*h, 2*w:3*w] = target_img  # z_lips source: target (full, encoder sees this)
    cv2.putText(canvas, "CORRECT: z_masked", (10, h+30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(canvas, "CORRECT: ref_backbone", (w+10, h+30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(canvas, "z_lips from TARGET", (2*w+10, h+30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(canvas, "(ref masked)", (10, h+50), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    cv2.putText(canvas, "(ref masked)", (w+10, h+50), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    # Row 3: What model inputs WERE (WRONG - the bug)
    canvas[2*h:3*h, 0:w] = ref_masked_vis  # z_masked: reference with ref mouth masked (OK)
    canvas[2*h:3*h, w:2*w] = target_masked_vis  # ref_backbone: TARGET with target mouth masked (WRONG!)
    canvas[2*h:3*h, 2*w:3*w] = target_img  # z_lips source: target
    cv2.putText(canvas, "BUG: z_masked", (10, 2*h+30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(canvas, "BUG: ref_backbone", (w+10, 2*h+30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(canvas, "z_lips from TARGET", (2*w+10, 2*h+30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(canvas, "(ref masked) OK", (10, 2*h+50), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    cv2.putText(canvas, "(TARGET masked) WRONG!", (w+10, 2*h+50), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    
    # Add explanation
    explanation = np.zeros((100, w * 4, 3), dtype=np.uint8)
    cv2.putText(explanation, "BUG: ref_backbone saw TARGET (with mask), so it had target's identity.", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(explanation, "z_lips also came from TARGET. Model could ignore z_lips and use ref_backbone!", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(explanation, "FIX: ref_backbone now sees REFERENCE (with mask), forcing use of z_lips for mouth.", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    final = np.vstack([canvas, explanation])
    
    output_path = output_dir / "training_inputs_visualization.png"
    cv2.imwrite(str(output_path), final)
    
    print(f"[OK] Saved visualization to {output_path}")
    print()
    print("THE BUG:")
    print("  In cross-reconstruction, ref_backbone was receiving TARGET (with mask)")
    print("  But z_lips also came from TARGET!")
    print("  Model could reconstruct target's mouth from ref_backbone alone,")
    print("  completely ignoring z_lips.")
    print()
    print("THE FIX:")
    print("  ref_backbone now receives REFERENCE (with mask)")
    print("  z_lips comes from TARGET")
    print("  Model MUST use z_lips because ref_backbone only has reference identity.")
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Debug why z_lips is being ignored"
    )
    parser.add_argument("--name", required=True, help="Character name")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory")
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("Z_LIPS DEBUG DIAGNOSTIC")
    print("="*60)
    print(f"Character: {args.name}")
    print(f"Checkpoint: {args.checkpoint}")
    
    results = {}
    
    # Run all checks
    results['data_overlap'] = check_data_overlap(args.name)
    results['mask_coverage'] = check_mask_coverage(args.name)
    results['zlips_gradients'] = check_zlips_gradient_flow(args.name, args.checkpoint)
    results['zlips_sensitivity'] = check_zlips_sensitivity(args.name, args.checkpoint)
    results['reference_masking'] = check_reference_masking(args.name, args.checkpoint)
    results['training_progress'] = check_training_progress(args.checkpoint)
    results['training_inputs'] = visualize_training_inputs(args.name)
    
    # Summary
    print("\n" + "="*60)
    print("DIAGNOSTIC SUMMARY")
    print("="*60)
    for check, passed in results.items():
        status = "[OK]" if passed else "[FAIL]"
        print(f"{status} {check}")
    
    all_passed = all(results.values())
    
    if not all_passed:
        print("\n[ACTION REQUIRED] Fix failed checks above")
        sys.exit(1)
    else:
        print("\n[OK] All diagnostic checks passed")
        print("     If mouth still doesn't transfer, model may need more training")
        sys.exit(0)


if __name__ == "__main__":
    main()
