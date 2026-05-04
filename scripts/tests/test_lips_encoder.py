"""
Test suite for FlashLipsEncoder.

Run with: .venv\\Scripts\\python.exe -m pytest scripts/tests/test_lips_encoder.py -v
"""

import logging
import sys
import tempfile
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).parents[2]  # flash_lips/
sys.path.insert(0, str(_ROOT.parent))

from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG

M = FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM      # M-dim lip pose vector
BS = FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM  # MediaPipe blendshape coefficients

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def sample_blendshapes():
    return torch.rand(1, BS)  # [0, 1] range, as real blendshape coefficients


@pytest.fixture
def sample_face_crop():
    return torch.rand(1, 3, 256, 256)


@pytest.fixture
def sample_face_batch():
    return torch.rand(8, 3, 256, 256)


@pytest.fixture
def sample_blendshape_batch():
    return torch.rand(8, BS)


@pytest.fixture
def encoder():
    from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder
    return FlashLipsEncoder()


@pytest.fixture
def encoder_custom():
    """Encoder with non-default dims for testing shape propagation."""
    from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder
    return FlashLipsEncoder(z_main_dim=16, z_add_dim=16, blendshape_hidden_dim=64)


# =============================================================================
# Unit Tests: Forward Pass and Output Shape
# =============================================================================

class TestForwardPass:
    """Tests for FlashLipsEncoder forward pass."""

    def test_forward_output_shape(self, encoder, sample_blendshapes, sample_face_crop):
        """Output shape is (B, M) for default M=32."""
        encoder.eval()
        with torch.no_grad():
            z_lips = encoder(sample_blendshapes, sample_face_crop)
        assert z_lips.shape == (1, M), f"Expected (1, {M}), got {z_lips.shape}"

    @pytest.mark.parametrize("batch_size", [1, 4, 16, 32])
    def test_forward_batch_sizes(self, encoder, batch_size):
        """Output batch dimension matches input."""
        encoder.eval()
        bs = torch.rand(batch_size, BS)
        fc = torch.rand(batch_size, 3, 256, 256)
        with torch.no_grad():
            z_lips = encoder(bs, fc)
        assert z_lips.shape == (batch_size, M)

    def test_forward_deterministic(self, encoder, sample_blendshapes, sample_face_crop):
        """Same inputs produce the same output in eval mode."""
        encoder.eval()
        with torch.no_grad():
            out1 = encoder(sample_blendshapes, sample_face_crop)
            out2 = encoder(sample_blendshapes, sample_face_crop)
        torch.testing.assert_close(out1, out2)

    def test_forward_no_nan_inf(self, encoder, sample_blendshape_batch, sample_face_batch):
        """Output contains no NaN or Inf values."""
        encoder.eval()
        with torch.no_grad():
            z_lips = encoder(sample_blendshape_batch, sample_face_batch)
        assert not torch.isnan(z_lips).any(), "Output contains NaN"
        assert not torch.isinf(z_lips).any(), "Output contains Inf"

    def test_output_reasonable_magnitude(self, encoder, sample_blendshape_batch, sample_face_batch):
        """LayerNorm keeps output in a sane range."""
        encoder.eval()
        with torch.no_grad():
            z_lips = encoder(sample_blendshape_batch, sample_face_batch)
        mag = z_lips.abs().mean().item()
        assert mag < 10.0, f"Output magnitude {mag} too large"
        assert mag > 0.001, f"Output magnitude {mag} too small"

    def test_different_blendshapes_different_outputs(self, encoder):
        """Different blendshapes (same face) produce different z_lips."""
        encoder.eval()
        set_seed(42)
        bs1 = torch.rand(1, BS)
        set_seed(123)
        bs2 = torch.rand(1, BS)
        fc = torch.rand(1, 3, 256, 256)
        with torch.no_grad():
            z1 = encoder(bs1, fc)
            z2 = encoder(bs2, fc)
        assert torch.norm(z1 - z2).item() > 0.01

    def test_forward_without_mouth_mask(self, encoder):
        """Forward pass works when mouth_mask is not provided (uses default region)."""
        encoder.eval()
        bs = torch.rand(2, BS)
        fc = torch.rand(2, 3, 256, 256)
        with torch.no_grad():
            z_lips = encoder(bs, fc, mouth_mask=None)
        assert z_lips.shape == (2, M)

    def test_forward_with_explicit_mouth_mask(self, encoder):
        """Forward pass works with an explicit mouth mask."""
        encoder.eval()
        bs = torch.rand(2, BS)
        fc = torch.rand(2, 3, 256, 256)
        mask = torch.zeros(2, 1, 256, 256)
        mask[:, :, 140:200, 64:192] = 1.0
        with torch.no_grad():
            z_lips = encoder(bs, fc, mask)
        assert z_lips.shape == (2, M)

    def test_z_lips_is_sum_of_branches(self, encoder):
        """z_lips = z_main + z_add (sum semantics, paper §3.1.1)."""
        encoder.eval()
        bs = torch.rand(1, BS)
        fc = torch.rand(1, 3, 256, 256)
        with torch.no_grad():
            z_main = encoder.blendshape_mlp(bs)
            # Force default mask so _extract_mouth_crop matches forward()
            H, W = fc.shape[2], fc.shape[3]
            mask = torch.zeros(1, 1, H, W)
            mask[:, :, int(H*0.55):int(H*0.95), int(W*0.25):int(W*0.75)] = 1.0
            mouth_crop = encoder._extract_mouth_crop(fc, mask)
            z_add = encoder.mouth_cnn(mouth_crop)
            z_lips_manual = z_main + z_add
            z_lips_forward = encoder(bs, fc, mouth_mask=None)
        torch.testing.assert_close(z_lips_forward, z_lips_manual)


# =============================================================================
# Unit Tests: Model Initialization
# =============================================================================

class TestModelInitialization:
    """Tests for FlashLipsEncoder initialization."""

    def test_default_attributes(self, encoder):
        """Model has expected default attributes."""
        assert encoder.z_main_dim == M
        assert encoder.z_add_dim == M
        assert encoder.z_dim == M
        assert encoder.blendshape_dim == BS
        assert encoder.blendshape_hidden_dim == 128
        assert encoder.mouth_crop_size == 64

    def test_mismatched_dims_raises(self):
        """z_main_dim != z_add_dim raises ValueError (sum requires equal dims)."""
        from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder
        with pytest.raises(ValueError, match="must equal"):
            FlashLipsEncoder(z_main_dim=32, z_add_dim=64)

    def test_custom_dims(self):
        """Custom z_dim produces correctly-shaped output."""
        from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder
        for dim in [8, 16, 32, 64]:
            model = FlashLipsEncoder(z_main_dim=dim, z_add_dim=dim)
            model.eval()
            with torch.no_grad():
                z = model(torch.rand(1, BS), torch.rand(1, 3, 256, 256))
            assert z.shape == (1, dim)

    def test_submodules_exist(self, encoder):
        """Expected submodules are present."""
        assert hasattr(encoder, "blendshape_mlp")
        assert hasattr(encoder, "mouth_cnn")


# =============================================================================
# Unit Tests: Gradient Flow
# =============================================================================

class TestGradientFlow:
    """Tests for gradient computation and backpropagation."""

    def test_gradients_flow_to_all_params(self, encoder):
        """All parameters receive gradients after a backward pass."""
        encoder.train()
        bs = torch.rand(2, BS)
        fc = torch.rand(2, 3, 256, 256)
        z_lips = encoder(bs, fc)
        z_lips.mean().backward()
        for name, param in encoder.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"

    def test_blendshape_mlp_gradient(self, encoder):
        """Blendshape MLP receives gradients separately from mouth CNN."""
        encoder.train()
        bs = torch.rand(1, BS, requires_grad=True)
        fc = torch.rand(1, 3, 256, 256)
        z_lips = encoder(bs, fc)
        z_lips.mean().backward()
        mlp_grad = sum(
            p.grad.abs().sum().item()
            for p in encoder.blendshape_mlp.parameters()
            if p.grad is not None
        )
        assert mlp_grad > 0, "Blendshape MLP received no gradient"


# =============================================================================
# Unit Tests: Checkpoint Save/Load
# =============================================================================

class TestCheckpointSaveLoad:
    """Tests for checkpoint saving and loading."""

    def test_roundtrip_same_output(self, encoder):
        """Model produces identical output before and after save/load."""
        device = torch.device("cpu")
        encoder = encoder.to(device)
        encoder.eval()
        bs = torch.rand(1, BS)
        fc = torch.rand(1, 3, 256, 256)
        with torch.no_grad():
            out_before = encoder(bs, fc)

        from flash_lips.scripts.models.flashlips_encoder import (
            load_flashlips_encoder,
            save_flashlips_encoder,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = save_flashlips_encoder(encoder, None, epoch=10, checkpoint_dir=Path(tmpdir))
            result = load_flashlips_encoder(ckpt_path, device=device)

        result.model.eval()
        with torch.no_grad():
            out_after = result.model(bs, fc)

        torch.testing.assert_close(out_before, out_after)
        assert result.metadata["epoch"] == 10

    def test_optimizer_state_saved(self, encoder):
        """Optimizer state is preserved in checkpoint."""
        from flash_lips.scripts.models.flashlips_encoder import (
            load_flashlips_encoder,
            save_flashlips_encoder,
        )
        optimizer = torch.optim.AdamW(encoder.parameters(), lr=1e-4)
        bs = torch.rand(1, BS)
        fc = torch.rand(1, 3, 256, 256)
        encoder(bs, fc).mean().backward()
        optimizer.step()

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = save_flashlips_encoder(encoder, optimizer, epoch=5, checkpoint_dir=Path(tmpdir))
            result = load_flashlips_encoder(ckpt_path, load_optimizer=True)

        assert result.optimizer_state is not None
        assert "state" in result.optimizer_state

    def test_extra_state_saved(self, encoder):
        """Extra state dict is preserved in checkpoint."""
        from flash_lips.scripts.models.flashlips_encoder import (
            load_flashlips_encoder,
            save_flashlips_encoder,
        )
        extra = {"best_val_loss": 0.3, "best_epoch": 7}
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = save_flashlips_encoder(encoder, None, epoch=7,
                                                checkpoint_dir=Path(tmpdir), extra_state=extra)
            result = load_flashlips_encoder(ckpt_path)

        assert result.metadata["extra_state"]["best_val_loss"] == 0.3
        assert result.metadata["extra_state"]["best_epoch"] == 7

    def test_model_config_saved(self, encoder):
        """Model config is stored in checkpoint and round-trips correctly."""
        from flash_lips.scripts.models.flashlips_encoder import (
            load_flashlips_encoder,
            save_flashlips_encoder,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = save_flashlips_encoder(encoder, None, epoch=1, checkpoint_dir=Path(tmpdir))
            result = load_flashlips_encoder(ckpt_path)

        cfg = result.metadata["model_config"]
        assert cfg["z_main_dim"] == encoder.z_main_dim
        assert cfg["z_add_dim"] == encoder.z_add_dim
        assert cfg["blendshape_dim"] == encoder.blendshape_dim

    def test_checkpoint_version_saved(self, encoder):
        """Checkpoint version field is present."""
        from flash_lips.scripts.models.flashlips_encoder import (
            load_flashlips_encoder,
            save_flashlips_encoder,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = save_flashlips_encoder(encoder, None, epoch=1, checkpoint_dir=Path(tmpdir))
            result = load_flashlips_encoder(ckpt_path)

        assert result.metadata["checkpoint_version"] == 1


# =============================================================================
# Unit Tests: Parameter Summary
# =============================================================================

class TestParameterSummary:
    """Tests for parameter counting utilities."""

    def test_get_trainable_params(self, encoder):
        trainable = encoder.get_trainable_params()
        assert trainable > 0

    def test_get_total_params(self, encoder):
        total = encoder.get_total_params()
        assert total > 0

    def test_param_summary_keys(self, encoder):
        summary = encoder.get_param_summary()
        assert "trainable" in summary
        assert "frozen" in summary
        assert "total" in summary
        assert "breakdown" in summary
        assert summary["trainable"] + summary["frozen"] == summary["total"]

    def test_param_summary_breakdown_keys(self, encoder):
        breakdown = encoder.get_param_summary()["breakdown"]
        assert "blendshape_mlp" in breakdown
        assert "mouth_cnn" in breakdown

    def test_all_params_trainable(self, encoder):
        """FlashLipsEncoder has no frozen layers — all params trainable."""
        summary = encoder.get_param_summary()
        assert summary["frozen"] == 0


# =============================================================================
# Factory Function Tests
# =============================================================================

class TestFactoryFunction:
    """Tests for create_flashlips_encoder factory function."""

    def test_create_default(self, device):
        from flash_lips.scripts.models.flashlips_encoder import create_flashlips_encoder
        model = create_flashlips_encoder(device=device)
        assert model.z_dim == M
        assert next(model.parameters()).device.type == device.type

    def test_create_custom_dims(self, device):
        from flash_lips.scripts.models.flashlips_encoder import create_flashlips_encoder
        model = create_flashlips_encoder(z_main_dim=16, z_add_dim=16, device=device)
        assert model.z_dim == 16


# =============================================================================
# Config Tests
# =============================================================================

class TestConfig:
    """Tests for FlashLipsEncoderConfig."""

    def test_config_values(self):
        from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG
        assert FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM == M
        assert FLASHLIPS_ENCODER_CONFIG.Z_MAIN_DIM == M
        assert FLASHLIPS_ENCODER_CONFIG.Z_ADD_DIM == M
        assert FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM == BS

    def test_config_is_frozen(self):
        from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG
        with pytest.raises(Exception):
            FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM = 999


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
