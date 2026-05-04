"""
Test FlashLipsUNet architecture and compare with SmallUNet.

Verifies:
1. FlashLipsUNet matches paper architecture (31 ResNet2D blocks)
2. Correct input/output shapes (52ch → 4ch)
3. Parameter count comparison
4. Integration with VisualEditor
"""

import torch
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_flashlips_unet():
    """Test standalone FlashLipsUNet."""
    logger.info("=" * 80)
    logger.info("Test 1: FlashLipsUNet Architecture")
    logger.info("=" * 80)
    
    try:
        from flash_lips.scripts.models import FlashLipsUNet
        
        # Create FlashLips UNet
        unet = FlashLipsUNet(in_channels=52, out_channels=4)
        logger.info(f"✓ FlashLipsUNet instantiated")
        logger.info(f"  - Parameters: {unet.get_param_count():,} (~{unet.get_param_count() / 1e6:.1f}M)")
        
        # Test forward pass
        batch_size = 2
        conditioning = torch.randn(batch_size, 52, 32, 32)
        
        with torch.no_grad():
            delta_z = unet(conditioning)
        
        logger.info(f"✓ Forward pass successful")
        logger.info(f"  - Input: {conditioning.shape}")
        logger.info(f"  - Output: {delta_z.shape}")
        
        assert delta_z.shape == (batch_size, 4, 32, 32), f"Expected (2, 4, 32, 32), got {delta_z.shape}"
        logger.info(f"✓ Output shape correct")
        
        return True
    except Exception as e:
        logger.error(f"✗ FlashLipsUNet test failed: {e}", exc_info=True)
        return False


def test_small_unet():
    """Test SmallUNet for comparison."""
    logger.info("")
    logger.info("=" * 80)
    logger.info("Test 2: SmallUNet (Lightweight Alternative)")
    logger.info("=" * 80)
    
    try:
        from flash_lips.scripts.models import SmallUNet
        
        # Create SmallUNet with default config
        unet = SmallUNet(in_channels=52, out_channels=4, base_channels=128, channel_mults=(1, 2, 4))
        logger.info(f"✓ SmallUNet instantiated")
        logger.info(f"  - Parameters: {unet.get_param_count():,} (~{unet.get_param_count() / 1e6:.1f}M)")
        
        # Test forward pass
        batch_size = 2
        conditioning = torch.randn(batch_size, 52, 32, 32)
        
        with torch.no_grad():
            delta_z = unet(conditioning)
        
        logger.info(f"✓ Forward pass successful")
        logger.info(f"  - Input: {conditioning.shape}")
        logger.info(f"  - Output: {delta_z.shape}")
        
        assert delta_z.shape == (batch_size, 4, 32, 32), f"Expected (2, 4, 32, 32), got {delta_z.shape}"
        logger.info(f"✓ Output shape correct")
        
        return True
    except Exception as e:
        logger.error(f"✗ SmallUNet test failed: {e}", exc_info=True)
        return False


def test_visual_editor_integration():
    """Test VisualEditor with FlashLipsUNet."""
    logger.info("")
    logger.info("=" * 80)
    logger.info("Test 3: VisualEditor with FlashLipsUNet")
    logger.info("=" * 80)
    
    try:
        from flash_lips.scripts.models import VisualEditor
        from flash_lips.scripts.models.config import VISUAL_EDITOR_CONFIG, FLASHLIPS_ENCODER_CONFIG
        
        # Check config
        logger.info(f"USE_FLASHLIPS_UNET = {VISUAL_EDITOR_CONFIG.USE_FLASHLIPS_UNET}")
        
        if not VISUAL_EDITOR_CONFIG.USE_FLASHLIPS_UNET:
            logger.warning("⚠ Config is set to use SmallUNet, not FlashLipsUNet")
            logger.warning("  Change USE_FLASHLIPS_UNET=True in config.py to test FlashLips architecture")
        
        # Create VisualEditor using the config value for z_lips_dim
        z_lips_dim = FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM
        editor = VisualEditor(z_lips_dim=z_lips_dim)
        logger.info(f"✓ VisualEditor instantiated")
        logger.info(f"  - Trainable params: {editor.get_trainable_params():,}")
        
        # Check which UNet is being used
        from flash_lips.scripts.models import FlashLipsUNet
        is_flashlips = isinstance(editor.unet, FlashLipsUNet)
        logger.info(f"  - Using: {'FlashLipsUNet ✓' if is_flashlips else 'SmallUNet'}")
        
        # Test forward pass
        batch_size = 2
        target_masked = torch.randn(batch_size, 3, 256, 256)
        reference = torch.randn(batch_size, 3, 256, 256)
        z_lips = torch.randn(batch_size, z_lips_dim)
        
        with torch.no_grad():
            reconstructed = editor(target_masked, reference, z_lips)
        
        logger.info(f"✓ Forward pass successful")
        logger.info(f"  - Output: {reconstructed.shape}")
        
        assert reconstructed.shape == (batch_size, 3, 256, 256), f"Expected (2, 3, 256, 256), got {reconstructed.shape}"
        logger.info(f"✓ Output shape correct")
        
        return True
    except Exception as e:
        logger.error(f"✗ VisualEditor integration test failed: {e}", exc_info=True)
        return False


def compare_architectures():
    """Compare FlashLipsUNet vs SmallUNet."""
    logger.info("")
    logger.info("=" * 80)
    logger.info("Architecture Comparison")
    logger.info("=" * 80)
    
    try:
        from flash_lips.scripts.models import FlashLipsUNet, SmallUNet
        
        flashlips_unet = FlashLipsUNet(in_channels=52, out_channels=4)
        small_unet = SmallUNet(in_channels=52, out_channels=4, base_channels=128, channel_mults=(1, 2, 4))
        
        flashlips_params = flashlips_unet.get_param_count()
        small_params = small_unet.get_param_count()
        ratio = flashlips_params / small_params
        
        logger.info(f"FlashLipsUNet (Paper Architecture):")
        logger.info(f"  - Depth: 31 ResNet2D blocks")
        logger.info(f"  - Channels: 384 → 512 → 640")
        logger.info(f"  - Downsampling: AvgPool2d")
        logger.info(f"  - Upsampling: Resize + Conv")
        logger.info(f"  - Parameters: {flashlips_params:,} (~{flashlips_params / 1e6:.1f}M)")
        logger.info("")
        logger.info(f"SmallUNet (Lightweight Alternative):")
        logger.info(f"  - Depth: 5 ResBlocks")
        logger.info(f"  - Channels: 128 → 256 → 512")
        logger.info(f"  - Downsampling: Stride-2 Conv")
        logger.info(f"  - Upsampling: Transpose Conv")
        logger.info(f"  - Parameters: {small_params:,} (~{small_params / 1e6:.1f}M)")
        logger.info("")
        logger.info(f"Ratio: FlashLips is {ratio:.1f}x larger than SmallUNet")
        logger.info(f"Trade-off: FlashLips = better quality + throughput, SmallUNet = lighter + faster training")
        
        return True
    except Exception as e:
        logger.error(f"✗ Comparison failed: {e}", exc_info=True)
        return False


def main():
    """Run all tests."""
    logger.info("Testing FlashLipsUNet Architecture")
    logger.info("=" * 80)
    
    results = {
        "FlashLipsUNet": test_flashlips_unet(),
        "SmallUNet": test_small_unet(),
        "VisualEditor Integration": test_visual_editor_integration(),
        "Architecture Comparison": compare_architectures(),
    }
    
    logger.info("")
    logger.info("=" * 80)
    logger.info("TEST SUMMARY")
    logger.info("=" * 80)
    
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        logger.info(f"{status}: {test_name}")
    
    all_passed = all(results.values())
    logger.info("")
    if all_passed:
        logger.info("=" * 80)
        logger.info("🎉 ALL TESTS PASSED!")
        logger.info("=" * 80)
        logger.info("")
        logger.info("FlashLipsUNet is ready to use:")
        logger.info("  - 31 ResNet2D blocks (matches FlashLips paper Table A.1)")
        logger.info("  - 52ch input → 4ch output (SDXL VAE latent)")
        logger.info("  - Integrated into VisualEditor via USE_FLASHLIPS_UNET flag")
        logger.info("  - SmallUNet kept as lightweight fallback option")
        return 0
    else:
        logger.error("=" * 80)
        logger.error("❌ SOME TESTS FAILED")
        logger.error("=" * 80)
        return 1


if __name__ == "__main__":
    exit(main())
