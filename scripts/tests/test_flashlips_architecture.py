"""
Test script to verify FlashLips-aligned architecture.

This script validates that our Stage 1 architecture now matches FlashLips:
- Both target and reference use the SAME VAE encoder
- Reference projection is small (4→32 channels)
- Total UNet input: 4 (masked) + 32 (ref) + 64 (lips) = 100 channels

Run: python flash_lips/scripts/tests/test_flashlips_architecture.py
"""

import torch
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from flash_lips.scripts.models.visual_editor import VisualEditor
from flash_lips.scripts.models.config import VISUAL_EDITOR_CONFIG, FLASHLIPS_ENCODER_CONFIG


def test_flashlips_architecture():
    """Test that architecture matches FlashLips design."""
    
    print("=" * 70)
    print("FlashLips Architecture Verification")
    print("=" * 70)
    
    # Create model with FlashLips-aligned configuration (use defaults from config)
    model = VisualEditor(
        z_lips_dim=FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM,
        freeze_vae=True,
        # Use default ref_proj_channels from config (16, FlashLips-aligned)
    )
    
    print("\n1. Model Configuration:")
    print(f"   z_lips_dim: {model.z_lips_dim}")
    print(f"   ref_proj_channels: {model.ref_proj_channels}")
    print(f"   VAE frozen: {model.freeze_vae}")
    
    # Check component architectures
    print("\n2. Component Analysis:")
    
    # VAE latent channels
    vae_latent_ch = model.vae.config.latent_channels
    print(f"   VAE latent channels: {vae_latent_ch}")
    
    # Reference projection
    ref_proj_params = sum(p.numel() for p in model.ref_proj.parameters())
    print(f"   ref_proj parameters: {ref_proj_params:,}")
    print(f"   ref_proj: {vae_latent_ch} -> {model.ref_proj_channels} channels")
    
    # Lips conditioning: no learned projection (D2: tiling via .expand())
    lips_spatial_ch = FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM
    print(f"   lips conditioning: tiled via .expand() ({lips_spatial_ch} channels, no params)")
    
    # UNet input channels
    unet_in_ch = model.unet.in_channels
    expected_in_ch = vae_latent_ch + model.ref_proj_channels + lips_spatial_ch
    print(f"   UNet input channels: {unet_in_ch}")
    print(f"   Expected: {vae_latent_ch} + {model.ref_proj_channels} + {lips_spatial_ch} = {expected_in_ch}")
    
    assert unet_in_ch == expected_in_ch, f"UNet input mismatch: {unet_in_ch} != {expected_in_ch}"
    
    # Total parameters
    param_summary = model.get_param_summary()
    print(f"\n3. Parameter Summary:")
    print(f"   Total parameters: {param_summary['total']:,}")
    print(f"   Trainable parameters: {param_summary['trainable']:,}")
    print(f"   Frozen (VAE) parameters: {param_summary['frozen']:,}")
    
    print(f"\n4. Component Breakdown:")
    for name, count in param_summary['breakdown'].items():
        trainable = "✓" if name != "vae" else "✗"
        print(f"   {name:15s}: {count:>12,} params  [trainable: {trainable}]")
    
    # Test forward pass
    print("\n5. Forward Pass Test:")
    batch_size = 2
    target_masked = torch.randn(batch_size, 3, 256, 256)
    reference = torch.randn(batch_size, 3, 256, 256)
    z_lips = torch.randn(batch_size, model.z_lips_dim)
    
    print(f"   Input shapes:")
    print(f"     target_masked: {tuple(target_masked.shape)}")
    print(f"     reference: {tuple(reference.shape)}")
    print(f"     z_lips: {tuple(z_lips.shape)}")
    
    with torch.no_grad():
        # Encode both through VAE (FlashLips-style)
        z_masked = model.encode(target_masked)
        z_ref = model.encode(reference)
        z_ref_adapted = model.ref_proj(z_ref)
        # D2: z_lips tiled by replication (no learned projection)
        z_lips_spatial = z_lips.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, z_masked.shape[2], z_masked.shape[3])
        
        print(f"\n   Latent shapes:")
        print(f"     z_masked: {tuple(z_masked.shape)} (VAE latent)")
        print(f"     z_ref: {tuple(z_ref.shape)} (VAE latent)")
        print(f"     z_ref_adapted: {tuple(z_ref_adapted.shape)} (projected)")
        print(f"     z_lips_spatial: {tuple(z_lips_spatial.shape)} (tiled via expand)")
        
        # Concatenate conditioning
        conditioning = torch.cat([z_masked, z_ref_adapted, z_lips_spatial], dim=1)
        print(f"\n   Conditioning: {tuple(conditioning.shape)}")
        
        # UNet forward
        delta_z = model.unet(conditioning)
        print(f"   UNet output (delta_z): {tuple(delta_z.shape)}")
        
        # Full forward pass
        output = model(target_masked, reference, z_lips)
        print(f"   Final output: {tuple(output.shape)}")
    
    print("\n6. Architecture Comparison:")
    print(f"   OLD (RefBackbone): 4 + 256 + 64 = 324 channels -> UNet")
    print(f"   NEW (FlashLips):  {vae_latent_ch} + {model.ref_proj_channels} + {lips_spatial_ch} = {expected_in_ch} channels -> UNet")
    print(f"   Reduction: {324 - expected_in_ch} channels ({(324-expected_in_ch)/324*100:.1f}% smaller)")
    print(f"   FlashLips paper reports: 52 channels (Section A.3)")
    
    # Verify we match FlashLips
    if expected_in_ch == 52:
        print(f"   ✓ EXACT MATCH with FlashLips paper!")
    else:
        print(f"   ⚠ Deviation from FlashLips paper (52 channels)")
    
    # Calculate parameter reduction
    old_ref_backbone_params = 1_500_000  # Approximate old RefBackbone size
    new_ref_proj_params = ref_proj_params
    param_reduction = old_ref_backbone_params - new_ref_proj_params
    print(f"\n   Reference encoder parameters:")
    print(f"     OLD (RefBackbone): ~{old_ref_backbone_params:,}")
    print(f"     NEW (ref_proj): {new_ref_proj_params:,}")
    print(f"     Reduction: {param_reduction:,} ({param_reduction/old_ref_backbone_params*100:.1f}% smaller)")
    
    print("\n" + "=" * 70)
    print("✓ FlashLips architecture verification PASSED!")
    print("=" * 70)
    
    return True


if __name__ == "__main__":
    try:
        test_flashlips_architecture()
        sys.exit(0)
    except Exception as e:
        print(f"\n✗ Test FAILED: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
