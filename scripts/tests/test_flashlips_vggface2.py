"""
Quick test to verify FlashLipsEncoder with VGGFace2 InceptionResnet.

Tests:
1. facenet-pytorch is installed correctly
2. FlashLipsEncoder can be imported and instantiated
3. VGGFace2 InceptionResnet loads successfully
4. Forward pass produces 12D output
5. Trainable/frozen parameters are correct
"""

import torch
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_facenet_pytorch():
    """Test that facenet-pytorch is installed."""
    logger.info("=" * 80)
    logger.info("Test 1: Check facenet-pytorch installation")
    logger.info("=" * 80)
    
    try:
        from facenet_pytorch import InceptionResnetV1
        logger.info("✓ facenet-pytorch is installed")
        
        # Try loading VGGFace2 weights
        model = InceptionResnetV1(pretrained='vggface2')
        model.eval()  # Set to eval mode
        logger.info("✓ VGGFace2 pretrained weights loaded successfully")
        
        # Test forward pass (use batch_size > 1 for BatchNorm in eval mode)
        test_input = torch.randn(2, 3, 160, 160)  # InceptionResnet expects 160x160
        with torch.no_grad():
            output = model(test_input)
        logger.info(f"✓ VGGFace2 InceptionResnet output shape: {output.shape}")
        assert output.shape == (2, 512), f"Expected (2, 512), got {output.shape}"
        logger.info("✓ VGGFace2 InceptionResnet outputs 512D embeddings")
        
        return True
    except ImportError as e:
        logger.error(f"✗ facenet-pytorch not installed: {e}")
        logger.error("Install with: pip install facenet-pytorch")
        return False
    except Exception as e:
        logger.error(f"✗ Error loading VGGFace2 model: {e}")
        return False


def test_flashlips_encoder():
    """Test FlashLipsEncoder with VGGFace2."""
    logger.info("")
    logger.info("=" * 80)
    logger.info("Test 2: FlashLipsEncoder with VGGFace2 InceptionResnet")
    logger.info("=" * 80)
    
    try:
        from flash_lips.scripts.models import FlashLipsEncoder
        from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG
        
        logger.info("✓ FlashLipsEncoder imported successfully")
        
        # Create encoder
        encoder = FlashLipsEncoder(
            z_main_dim=FLASHLIPS_ENCODER_CONFIG.Z_MAIN_DIM,
            z_add_dim=FLASHLIPS_ENCODER_CONFIG.Z_ADD_DIM,
            freeze_expression=FLASHLIPS_ENCODER_CONFIG.FREEZE_EXPRESSION,
        )
        logger.info("✓ FlashLipsEncoder instantiated successfully")
        logger.info(f"  - z_main_dim (frozen path): {encoder.z_main_dim}")
        logger.info(f"  - z_add_dim (trainable path): {encoder.z_add_dim}")
        logger.info(f"  - Total z_lips_dim: {encoder.z_dim}")
        
        # Count parameters
        total_params = sum(p.numel() for p in encoder.parameters())
        trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        
        logger.info(f"✓ Parameter counts:")
        logger.info(f"  - Total: {total_params:,}")
        logger.info(f"  - Trainable: {trainable_params:,}")
        logger.info(f"  - Frozen: {frozen_params:,}")
        
        # Test forward pass
        batch_size = 4
        face_crops = torch.randn(batch_size, 3, 256, 256)
        mouth_mask = torch.zeros(batch_size, 1, 256, 256)
        # Simulate mouth region at y=160-240, x=80-176
        mouth_mask[:, :, 160:240, 80:176] = 1.0
        
        logger.info(f"✓ Test input shapes:")
        logger.info(f"  - Face crops: {face_crops.shape}")
        logger.info(f"  - Mouth mask: {mouth_mask.shape}")
        
        with torch.no_grad():
            z_lips = encoder(face_crops, mouth_mask)
        
        logger.info(f"✓ Forward pass successful!")
        logger.info(f"  - Output z_lips shape: {z_lips.shape}")
        
        # Verify output shape
        expected_shape = (batch_size, 12)
        assert z_lips.shape == expected_shape, f"Expected {expected_shape}, got {z_lips.shape}"
        logger.info(f"✓ Output shape correct: {z_lips.shape} (batch_size={batch_size}, z_lips_dim=12)")
        
        # Test that expression backbone is truly frozen
        expression_frozen = all(not p.requires_grad for p in encoder.expression_backbone.parameters())
        assert expression_frozen, "Expression backbone should be frozen!"
        logger.info("✓ Expression backbone (VGGFace2 InceptionResnet) is frozen")
        
        # Test that MLP and mouth CNN are trainable
        mlp_trainable = all(p.requires_grad for p in encoder.expression_mlp.parameters())
        mouth_cnn_trainable = all(p.requires_grad for p in encoder.mouth_cnn.parameters())
        assert mlp_trainable, "Expression MLP should be trainable!"
        assert mouth_cnn_trainable, "Mouth CNN should be trainable!"
        logger.info("✓ Expression MLP is trainable")
        logger.info("✓ Mouth CNN is trainable")
        
        return True
    except Exception as e:
        logger.error(f"✗ Error testing FlashLipsEncoder: {e}", exc_info=True)
        return False


def test_model_imports():
    """Test that all model imports work correctly."""
    logger.info("")
    logger.info("=" * 80)
    logger.info("Test 3: Model imports")
    logger.info("=" * 80)
    
    try:
        from flash_lips.scripts.models import (
            FlashLipsEncoder,
            MouthCropCNN,
            VisualEditor,
            create_flashlips_encoder,
            load_flashlips_encoder,
            save_flashlips_encoder,
        )
        logger.info("✓ All FlashLips model imports successful")
        
        # Verify legacy LipsEncoder is NOT importable
        try:
            from flash_lips.scripts.models import LipsEncoder
            logger.warning("⚠ Legacy LipsEncoder is still importable (should be removed)")
            return False
        except ImportError:
            logger.info("✓ Legacy LipsEncoder correctly removed from imports")
        
        return True
    except ImportError as e:
        logger.error(f"✗ Import error: {e}")
        return False


def test_config():
    """Test configuration is correctly set up."""
    logger.info("")
    logger.info("=" * 80)
    logger.info("Test 4: Configuration")
    logger.info("=" * 80)
    
    try:
        from flash_lips.scripts.models.config import (
            FLASHLIPS_ENCODER_CONFIG,
            VISUAL_EDITOR_CONFIG,
            get_z_lips_dim,
        )
        
        logger.info("✓ Config imports successful")
        
        # Check z_lips dimensions
        z_lips_dim = get_z_lips_dim()
        assert z_lips_dim == 12, f"Expected z_lips_dim=12, got {z_lips_dim}"
        logger.info(f"✓ get_z_lips_dim() returns 12")
        
        # Check FlashLips config values
        assert FLASHLIPS_ENCODER_CONFIG.Z_MAIN_DIM == 8
        assert FLASHLIPS_ENCODER_CONFIG.Z_ADD_DIM == 4
        assert FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM == 12
        logger.info("✓ FlashLipsEncoderConfig values correct (8D + 4D = 12D)")
        
        # Verify legacy config is NOT importable
        try:
            from flash_lips.scripts.models.config import LIPS_ENCODER_CONFIG
            logger.warning("⚠ Legacy LIPS_ENCODER_CONFIG still exists (should be removed)")
            return False
        except ImportError:
            logger.info("✓ Legacy LIPS_ENCODER_CONFIG correctly removed")
        
        # Verify USE_FLASHLIPS_ENCODER flag is removed
        try:
            from flash_lips.scripts.models.config import USE_FLASHLIPS_ENCODER
            logger.warning("⚠ USE_FLASHLIPS_ENCODER flag still exists (should be removed)")
            return False
        except ImportError:
            logger.info("✓ USE_FLASHLIPS_ENCODER flag correctly removed")
        
        return True
    except Exception as e:
        logger.error(f"✗ Config test error: {e}")
        return False


def main():
    """Run all tests."""
    logger.info("Testing FlashLipsEncoder with VGGFace2 InceptionResnet")
    logger.info("=" * 80)
    
    results = {
        "facenet-pytorch": test_facenet_pytorch(),
        "FlashLipsEncoder": test_flashlips_encoder(),
        "Model imports": test_model_imports(),
        "Configuration": test_config(),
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
        logger.info("FlashLipsEncoder is ready to use with VGGFace2 InceptionResnet:")
        logger.info("  - 12D z_lips output (8D frozen + 4D trainable)")
        logger.info("  - VGGFace2-pretrained expression backbone (frozen)")
        logger.info("  - Trainable MLP and mouth CNN paths")
        logger.info("  - Legacy code completely removed")
        return 0
    else:
        logger.error("=" * 80)
        logger.error("❌ SOME TESTS FAILED")
        logger.error("=" * 80)
        return 1


if __name__ == "__main__":
    exit(main())
