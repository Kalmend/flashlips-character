"""
Test suite for LipsEncoder model.

Run with: pytest flash_lips/scripts/tests/test_lips_encoder.py -v

Coverage: pytest flash_lips/scripts/tests/test_lips_encoder.py --cov=flash_lips/scripts/models --cov-report=html

Ticket: C1-2 (ticket_charspec_002_lips_encoder.md)
"""

import logging
import tempfile
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).parents[2]  # flash_lips/

# Configure logging for tests
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set RNG seed for CPU and CUDA (if available)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def device():
    """Get the best available device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def sample_face_crop():
    """Create a sample 256x256 face crop tensor."""
    return torch.randn(1, 3, 256, 256)


@pytest.fixture
def sample_face_batch():
    """Create a batch of 8 face crops."""
    return torch.randn(8, 3, 256, 256)


@pytest.fixture
def lips_encoder():
    """Create a LipsEncoder instance with default config."""
    from flash_lips.scripts.models.lips_encoder import LipsEncoder
    return LipsEncoder(z_dim=64, pretrained=True, freeze_backbone_layers=0)


@pytest.fixture
def lips_encoder_no_pretrained():
    """Create a LipsEncoder instance without pretrained weights."""
    from flash_lips.scripts.models.lips_encoder import LipsEncoder
    return LipsEncoder(z_dim=64, pretrained=False, freeze_backbone_layers=0)


# =============================================================================
# Unit Tests: Forward Pass and Output Shape
# =============================================================================

class TestForwardPass:
    """Tests for LipsEncoder forward pass."""
    
    def test_forward_output_shape(self, lips_encoder, sample_face_crop):
        """Test output shape is (B, 64) for input (B, 3, 256, 256)."""
        lips_encoder.eval()
        with torch.no_grad():
            z_lips = lips_encoder(sample_face_crop)
        
        assert z_lips.shape == (1, 64), f"Expected shape (1, 64), got {z_lips.shape}"
    
    def test_forward_batch_size_1(self, lips_encoder):
        """Test with batch size 1."""
        lips_encoder.eval()
        input_tensor = torch.randn(1, 3, 256, 256)
        
        with torch.no_grad():
            z_lips = lips_encoder(input_tensor)
        
        assert z_lips.shape == (1, 64)
    
    def test_forward_batch_size_4(self, lips_encoder):
        """Test with batch size 4."""
        lips_encoder.eval()
        input_tensor = torch.randn(4, 3, 256, 256)
        
        with torch.no_grad():
            z_lips = lips_encoder(input_tensor)
        
        assert z_lips.shape == (4, 64)
    
    def test_forward_batch_size_16(self, lips_encoder):
        """Test with batch size 16."""
        lips_encoder.eval()
        input_tensor = torch.randn(16, 3, 256, 256)
        
        with torch.no_grad():
            z_lips = lips_encoder(input_tensor)
        
        assert z_lips.shape == (16, 64)
    
    def test_forward_batch_size_32(self, lips_encoder):
        """Test with batch size 32."""
        lips_encoder.eval()
        input_tensor = torch.randn(32, 3, 256, 256)
        
        with torch.no_grad():
            z_lips = lips_encoder(input_tensor)
        
        assert z_lips.shape == (32, 64)
    
    def test_forward_deterministic(self, lips_encoder, sample_face_crop):
        """Test that same input gives same output in eval mode."""
        lips_encoder.eval()
        
        with torch.no_grad():
            output1 = lips_encoder(sample_face_crop)
            output2 = lips_encoder(sample_face_crop)
        
        torch.testing.assert_close(output1, output2)
    
    def test_forward_no_nan_inf(self, lips_encoder, sample_face_batch):
        """Test output contains no NaN or Inf values."""
        lips_encoder.eval()
        
        with torch.no_grad():
            z_lips = lips_encoder(sample_face_batch)
        
        assert not torch.isnan(z_lips).any(), "Output contains NaN values"
        assert not torch.isinf(z_lips).any(), "Output contains Inf values"
    
    def test_output_normalized(self, lips_encoder, sample_face_batch):
        """Test z_lips has reasonable magnitude (LayerNorm effect)."""
        lips_encoder.eval()
        
        with torch.no_grad():
            z_lips = lips_encoder(sample_face_batch)
        
        # LayerNorm should produce outputs with mean ~0 and std ~1
        # Allow some tolerance due to learnable affine params
        mean_magnitude = z_lips.abs().mean().item()
        assert mean_magnitude < 10.0, f"Output magnitude {mean_magnitude} too large"
        assert mean_magnitude > 0.01, f"Output magnitude {mean_magnitude} too small"
    
    def test_different_inputs_different_outputs(self, lips_encoder):
        """Test that different face crops produce different z_lips."""
        lips_encoder.eval()
        
        # Create visually different inputs
        set_seed(42)
        input1 = torch.randn(1, 3, 256, 256)
        set_seed(123)
        input2 = torch.randn(1, 3, 256, 256)
        
        with torch.no_grad():
            z_lips1 = lips_encoder(input1)
            z_lips2 = lips_encoder(input2)
        
        # Outputs should be different
        l2_distance = torch.norm(z_lips1 - z_lips2).item()
        assert l2_distance > 0.1, f"Outputs too similar: L2 distance = {l2_distance}"
    
    def test_forward_different_input_sizes(self, lips_encoder):
        """Test model handles different input sizes (ResNet is flexible)."""
        lips_encoder.eval()
        
        # ResNet-18 uses adaptive pooling, so different sizes work
        # but 256x256 is the expected/optimal size
        for size in [128, 224, 256, 512]:
            x = torch.randn(1, 3, size, size)
            with torch.no_grad():
                z_lips = lips_encoder(x)
            assert z_lips.shape == (1, 64), f"Failed for input size {size}"
    
    def test_forward_wrong_channels_fails(self, lips_encoder):
        """Test that wrong number of channels fails appropriately."""
        lips_encoder.eval()
        
        # 1-channel input should fail (ResNet expects 3 channels)
        x = torch.randn(1, 1, 256, 256)
        with pytest.raises(RuntimeError):
            lips_encoder(x)


# =============================================================================
# Unit Tests: Model Initialization
# =============================================================================

class TestModelInitialization:
    """Tests for LipsEncoder initialization."""
    
    def test_pretrained_weights_load(self):
        """Test pretrained ImageNet weights load without errors."""
        from flash_lips.scripts.models.lips_encoder import LipsEncoder
        
        # Should not raise any exceptions
        model = LipsEncoder(z_dim=64, pretrained=True)
        
        assert model is not None
        assert model.pretrained is True
    
    def test_no_pretrained_weights(self):
        """Test model initializes correctly without pretrained weights."""
        from flash_lips.scripts.models.lips_encoder import LipsEncoder
        
        model = LipsEncoder(z_dim=64, pretrained=False)
        
        assert model is not None
        assert model.pretrained is False
    
    def test_custom_z_dim(self):
        """Test model with custom z_dim values."""
        from flash_lips.scripts.models.lips_encoder import LipsEncoder
        
        for z_dim in [32, 64, 128, 256]:
            model = LipsEncoder(z_dim=z_dim, pretrained=False)
            x = torch.randn(1, 3, 256, 256)
            
            model.eval()
            with torch.no_grad():
                z_lips = model(x)
            
            assert z_lips.shape == (1, z_dim), f"z_dim={z_dim} failed"
    
    def test_model_attributes(self, lips_encoder):
        """Test model has expected attributes."""
        assert hasattr(lips_encoder, "backbone")
        assert hasattr(lips_encoder, "head")
        assert hasattr(lips_encoder, "z_dim")
        assert hasattr(lips_encoder, "pretrained")
        assert hasattr(lips_encoder, "freeze_backbone_layers")


# =============================================================================
# Unit Tests: Layer Freezing
# =============================================================================

class TestLayerFreezing:
    """Tests for backbone layer freezing."""
    
    def test_freeze_layers_0(self):
        """Test no layers frozen when freeze_backbone_layers=0."""
        from flash_lips.scripts.models.lips_encoder import LipsEncoder
        
        model = LipsEncoder(z_dim=64, pretrained=False, freeze_backbone_layers=0)
        
        # All parameters should be trainable
        for param in model.parameters():
            assert param.requires_grad, "All params should be trainable"
    
    def test_freeze_layers_1(self):
        """Test first layer frozen when freeze_backbone_layers=1."""
        from flash_lips.scripts.models.lips_encoder import LipsEncoder
        
        model = LipsEncoder(z_dim=64, pretrained=False, freeze_backbone_layers=1)
        
        # conv1 and bn1 should be frozen
        for param in model.backbone[0].parameters():  # conv1
            assert not param.requires_grad, "conv1 should be frozen"
        for param in model.backbone[1].parameters():  # bn1
            assert not param.requires_grad, "bn1 should be frozen"
        
        # layer4 and head should still be trainable
        for param in model.backbone[7].parameters():  # layer4
            assert param.requires_grad, "layer4 should be trainable"
        for param in model.head.parameters():
            assert param.requires_grad, "head should be trainable"
    
    def test_freeze_layers_2(self):
        """Test layers frozen when freeze_backbone_layers=2."""
        from flash_lips.scripts.models.lips_encoder import LipsEncoder
        
        model = LipsEncoder(z_dim=64, pretrained=False, freeze_backbone_layers=2)
        
        # layer1 should be frozen
        for param in model.backbone[4].parameters():  # layer1
            assert not param.requires_grad, "layer1 should be frozen"
        
        # layer2 should be trainable
        for param in model.backbone[5].parameters():  # layer2
            assert param.requires_grad, "layer2 should be trainable"
    
    def test_freeze_layers_4(self):
        """Test maximum freezing when freeze_backbone_layers=4."""
        from flash_lips.scripts.models.lips_encoder import LipsEncoder
        
        model = LipsEncoder(z_dim=64, pretrained=False, freeze_backbone_layers=4)
        
        # layer3 should be frozen
        for param in model.backbone[6].parameters():  # layer3
            assert not param.requires_grad, "layer3 should be frozen"
        
        # layer4 should be trainable
        for param in model.backbone[7].parameters():  # layer4
            assert param.requires_grad, "layer4 should be trainable"
        
        # head should be trainable
        for param in model.head.parameters():
            assert param.requires_grad, "head should be trainable"
    
    def test_trainable_param_count_decreases(self):
        """Test that freezing layers decreases trainable param count."""
        from flash_lips.scripts.models.lips_encoder import LipsEncoder
        
        model_0 = LipsEncoder(z_dim=64, pretrained=False, freeze_backbone_layers=0)
        model_2 = LipsEncoder(z_dim=64, pretrained=False, freeze_backbone_layers=2)
        model_4 = LipsEncoder(z_dim=64, pretrained=False, freeze_backbone_layers=4)
        
        trainable_0 = model_0.get_trainable_params()
        trainable_2 = model_2.get_trainable_params()
        trainable_4 = model_4.get_trainable_params()
        
        assert trainable_0 > trainable_2 > trainable_4, (
            f"Trainable params should decrease: {trainable_0} > {trainable_2} > {trainable_4}"
        )
    
    def test_freeze_layers_invalid_raises(self):
        """Test that invalid freeze_backbone_layers raises ValueError."""
        from flash_lips.scripts.models.lips_encoder import LipsEncoder
        
        # Test values > 4
        with pytest.raises(ValueError, match="freeze_backbone_layers must be 0-4"):
            LipsEncoder(z_dim=64, pretrained=False, freeze_backbone_layers=5)
        
        with pytest.raises(ValueError, match="freeze_backbone_layers must be 0-4"):
            LipsEncoder(z_dim=64, pretrained=False, freeze_backbone_layers=10)
        
        # Test negative values
        with pytest.raises(ValueError, match="freeze_backbone_layers must be 0-4"):
            LipsEncoder(z_dim=64, pretrained=False, freeze_backbone_layers=-1)
        
        with pytest.raises(ValueError, match="freeze_backbone_layers must be 0-4"):
            LipsEncoder(z_dim=64, pretrained=False, freeze_backbone_layers=-100)


# =============================================================================
# Unit Tests: Gradient Flow
# =============================================================================

class TestGradientFlow:
    """Tests for gradient computation and backpropagation."""
    
    def test_gradient_flow(self, lips_encoder_no_pretrained, sample_face_crop):
        """Test gradients flow to trainable parameters."""
        model = lips_encoder_no_pretrained
        model.train()
        
        # Forward pass
        z_lips = model(sample_face_crop)
        
        # Create a dummy loss
        loss = z_lips.mean()
        
        # Backward pass
        loss.backward()
        
        # Check gradients exist for trainable parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"
    
    def test_gradient_not_flow_to_frozen(self):
        """Test gradients don't flow to frozen parameters."""
        from flash_lips.scripts.models.lips_encoder import LipsEncoder
        
        model = LipsEncoder(z_dim=64, pretrained=False, freeze_backbone_layers=2)
        model.train()
        
        x = torch.randn(1, 3, 256, 256)
        z_lips = model(x)
        loss = z_lips.mean()
        loss.backward()
        
        # Frozen parameters should have no gradients
        for param in model.backbone[0].parameters():  # conv1
            assert param.grad is None, "Frozen conv1 should have no gradient"
        for param in model.backbone[4].parameters():  # layer1
            assert param.grad is None, "Frozen layer1 should have no gradient"


# =============================================================================
# Unit Tests: Checkpoint Save/Load
# =============================================================================

class TestCheckpointSaveLoad:
    """Tests for checkpoint saving and loading."""
    
    def test_checkpoint_save_load(self, lips_encoder_no_pretrained, sample_face_crop):
        """Test model produces same output after save/reload."""
        from flash_lips.scripts.models.lips_encoder import (
            load_checkpoint,
            save_checkpoint,
        )
        
        model = lips_encoder_no_pretrained
        model.eval()
        
        # Get output before saving
        with torch.no_grad():
            output_before = model(sample_face_crop)
        
        # Save checkpoint
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = save_checkpoint(
                model=model,
                optimizer=None,
                epoch=10,
                checkpoint_dir=Path(tmpdir),
            )
            
            # Load checkpoint into new model
            loaded_model, _, checkpoint = load_checkpoint(checkpoint_path)
            loaded_model.eval()
            
            # Get output after loading
            with torch.no_grad():
                output_after = loaded_model(sample_face_crop)
        
        # Outputs should match
        torch.testing.assert_close(output_before, output_after)
        
        # Epoch should be saved
        assert checkpoint["epoch"] == 10
    
    def test_checkpoint_with_optimizer(self, lips_encoder_no_pretrained):
        """Test checkpoint saves optimizer state."""
        from flash_lips.scripts.models.lips_encoder import (
            load_checkpoint,
            save_checkpoint,
        )
        
        model = lips_encoder_no_pretrained
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        
        # Take a step to modify optimizer state
        x = torch.randn(1, 3, 256, 256)
        loss = model(x).mean()
        loss.backward()
        optimizer.step()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=5,
                checkpoint_dir=Path(tmpdir),
            )
            
            _, opt_state, _ = load_checkpoint(checkpoint_path, load_optimizer=True)
        
        assert opt_state is not None
        assert "state" in opt_state
    
    def test_checkpoint_extra_state(self, lips_encoder_no_pretrained):
        """Test checkpoint saves extra state dict."""
        from flash_lips.scripts.models.lips_encoder import (
            load_checkpoint,
            save_checkpoint,
        )
        
        model = lips_encoder_no_pretrained
        extra = {"train_loss": 0.5, "val_loss": 0.4, "best_epoch": 3}
        
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = save_checkpoint(
                model=model,
                optimizer=None,
                epoch=10,
                checkpoint_dir=Path(tmpdir),
                extra_state=extra,
            )
            
            _, _, checkpoint = load_checkpoint(checkpoint_path)
        
        assert "extra_state" in checkpoint
        assert checkpoint["extra_state"]["train_loss"] == 0.5
        assert checkpoint["extra_state"]["best_epoch"] == 3
    
    def test_checkpoint_model_config_saved(self, lips_encoder_no_pretrained):
        """Test model configuration is saved in checkpoint."""
        from flash_lips.scripts.models.lips_encoder import (
            load_checkpoint,
            save_checkpoint,
        )
        
        model = lips_encoder_no_pretrained
        
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = save_checkpoint(
                model=model,
                optimizer=None,
                epoch=1,
                checkpoint_dir=Path(tmpdir),
            )
            
            _, _, checkpoint = load_checkpoint(checkpoint_path)
        
        assert "model_config" in checkpoint
        assert checkpoint["model_config"]["z_dim"] == 64
    
    def test_checkpoint_version_saved(self, lips_encoder_no_pretrained):
        """Test checkpoint includes version for future compatibility."""
        from flash_lips.scripts.models.lips_encoder import (
            load_checkpoint,
            save_checkpoint,
        )
        
        model = lips_encoder_no_pretrained
        
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = save_checkpoint(
                model=model,
                optimizer=None,
                epoch=1,
                checkpoint_dir=Path(tmpdir),
            )
            
            _, _, checkpoint = load_checkpoint(checkpoint_path)
        
        assert "checkpoint_version" in checkpoint
        assert checkpoint["checkpoint_version"] == 1


# =============================================================================
# Unit Tests: Parameter Summary
# =============================================================================

class TestParameterSummary:
    """Tests for parameter counting utilities."""
    
    def test_get_trainable_params(self, lips_encoder):
        """Test trainable parameter count."""
        trainable = lips_encoder.get_trainable_params()
        
        # ResNet-18 + MLP head should be ~11M params
        assert trainable > 10_000_000, "Too few trainable params"
        assert trainable < 15_000_000, "Too many trainable params"
    
    def test_get_total_params(self, lips_encoder):
        """Test total parameter count."""
        total = lips_encoder.get_total_params()
        
        assert total > 10_000_000, "Too few total params"
        assert total < 15_000_000, "Too many total params"
    
    def test_get_param_summary(self, lips_encoder):
        """Test parameter summary dict."""
        summary = lips_encoder.get_param_summary()
        
        assert "trainable" in summary
        assert "frozen" in summary
        assert "total" in summary
        assert summary["trainable"] + summary["frozen"] == summary["total"]


# =============================================================================
# Integration Tests
# =============================================================================

class TestIntegration:
    """Integration tests with real or realistic data."""
    
    @pytest.mark.requires_models
    def test_with_real_face_crop(self, lips_encoder, device):
        """Test with real face crop from test_character data."""
        from pathlib import Path
        from PIL import Image
        from torchvision import transforms
        
        # Try to load a real face crop from test data
        test_frame_path = _ROOT / "data/characters/test_character/frames/000000.png"
        
        if not test_frame_path.exists():
            pytest.skip("Test character data not available")
        
        # Load and preprocess image
        img = Image.open(test_frame_path).convert("RGB")
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ])
        face_crop = transform(img).unsqueeze(0).to(device)
        
        lips_encoder = lips_encoder.to(device)
        lips_encoder.eval()
        
        with torch.no_grad():
            z_lips = lips_encoder(face_crop)
        
        # Check output is valid
        assert z_lips.shape == (1, 64)
        assert not torch.isnan(z_lips).any()
        assert not torch.isinf(z_lips).any()
    
    @pytest.mark.slow
    def test_memory_usage(self, device):
        """Test VRAM usage is reasonable (<500MB for batch_size=8)."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available for memory test")
        
        from flash_lips.scripts.models.lips_encoder import LipsEncoder
        
        torch.cuda.reset_peak_memory_stats()
        
        model = LipsEncoder(z_dim=64, pretrained=True).to(device)
        model.eval()
        
        x = torch.randn(8, 3, 256, 256, device=device)
        
        with torch.no_grad():
            _ = model(x)
        
        peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        
        assert peak_memory_mb < 500, f"Memory usage {peak_memory_mb:.1f}MB exceeds 500MB limit"
        logger.info(f"Peak memory usage: {peak_memory_mb:.1f}MB")
    
    @pytest.mark.slow
    def test_inference_speed(self, device):
        """Test inference speed (>100 FPS for single image on GPU)."""
        import time
        
        from flash_lips.scripts.models.lips_encoder import LipsEncoder
        
        model = LipsEncoder(z_dim=64, pretrained=True).to(device)
        model.eval()
        
        x = torch.randn(1, 3, 256, 256, device=device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(10):
                _ = model(x)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        # Benchmark
        n_iterations = 100
        start_time = time.perf_counter()
        
        with torch.no_grad():
            for _ in range(n_iterations):
                _ = model(x)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        elapsed = time.perf_counter() - start_time
        fps = n_iterations / elapsed
        
        logger.info(f"Inference speed: {fps:.1f} FPS")
        
        # GPU should easily exceed 100 FPS, CPU might be slower
        if torch.cuda.is_available():
            assert fps > 100, f"GPU inference too slow: {fps:.1f} FPS"
        else:
            assert fps > 10, f"CPU inference too slow: {fps:.1f} FPS"


# =============================================================================
# Factory Function Tests
# =============================================================================

class TestFactoryFunction:
    """Tests for create_model factory function."""
    
    def test_create_model_default(self, device):
        """Test create_model with default config."""
        from flash_lips.scripts.models.lips_encoder import create_model
        
        model = create_model(device=device)
        
        assert model is not None
        assert model.z_dim == 64
    
    def test_create_model_custom(self, device):
        """Test create_model with custom config."""
        from flash_lips.scripts.models.lips_encoder import create_model
        
        model = create_model(
            z_dim=128,
            pretrained=False,
            freeze_backbone_layers=2,
            device=device,
        )
        
        assert model.z_dim == 128
        assert model.freeze_backbone_layers == 2


# =============================================================================
# Config Tests
# =============================================================================

class TestConfig:
    """Tests for model configuration."""
    
    def test_config_values(self):
        """Test config has expected default values."""
        from flash_lips.scripts.models.config import LIPS_ENCODER_CONFIG
        
        assert LIPS_ENCODER_CONFIG.Z_LIPS_DIM == 64
        assert LIPS_ENCODER_CONFIG.BACKBONE_OUTPUT_DIM == 512
        assert LIPS_ENCODER_CONFIG.HIDDEN_DIM == 256
        assert LIPS_ENCODER_CONFIG.DEFAULT_PRETRAINED is True
    
    def test_config_is_frozen(self):
        """Test config dataclass is immutable."""
        from flash_lips.scripts.models.config import LIPS_ENCODER_CONFIG
        
        with pytest.raises(Exception):  # FrozenInstanceError
            LIPS_ENCODER_CONFIG.Z_LIPS_DIM = 128


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])
