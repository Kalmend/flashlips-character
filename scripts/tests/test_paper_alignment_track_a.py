import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(_ROOT.parent.parent))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_encoder():
    from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder
    return FlashLipsEncoder()


def _make_editor():
    from flash_lips.scripts.models.visual_editor import VisualEditor
    return VisualEditor(freeze_vae=True)


def _mouth_mask(B, H=256, W=256):
    mask = torch.zeros(B, 1, H, W)
    mask[:, :, 160:220, 80:176] = 1.0
    return mask


def _blendshapes(B, dim=52):
    return torch.rand(B, dim)


# ===========================================================================
# D4
# ===========================================================================

class TestD4Dim:

    def test_config_z_lips_dim(self):
        from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG
        assert FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM == 32

    def test_config_main_add_equal(self):
        from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG
        assert FLASHLIPS_ENCODER_CONFIG.Z_MAIN_DIM == FLASHLIPS_ENCODER_CONFIG.Z_ADD_DIM

    def test_encoder_z_dim(self):
        enc = _make_encoder()
        assert enc.z_dim == 32
        assert enc.z_main_dim == 32
        assert enc.z_add_dim == 32

    def test_encoder_output_shape(self):
        enc = _make_encoder()
        enc.eval()
        with torch.no_grad():
            z = enc(_blendshapes(2), torch.rand(2, 3, 256, 256), _mouth_mask(2))
        assert z.shape == (2, 32)

    def test_unequal_dims_raises(self):
        from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder
        with pytest.raises(ValueError, match="must equal"):
            FlashLipsEncoder(z_main_dim=16, z_add_dim=8)

    def test_unet_input_52_channels(self):
        editor = _make_editor()
        assert editor.unet.in_channels == 52


# ===========================================================================
# D1
# ===========================================================================

class TestD1Sum:

    def test_sum_gives_m_dim_output(self):
        enc = _make_encoder()
        enc.eval()
        with torch.no_grad():
            z = enc(_blendshapes(3), torch.rand(3, 3, 256, 256), _mouth_mask(3))
        assert z.shape == (3, 32)

    def test_z_lips_is_not_concatenation(self):
        enc = _make_encoder()
        enc.eval()
        with torch.no_grad():
            z = enc(_blendshapes(1), torch.rand(1, 3, 256, 256), _mouth_mask(1))
        assert z.shape[-1] == enc.z_main_dim

    def test_sum_semantics_verified_via_manual_paths(self):
        enc = _make_encoder()
        enc.eval()
        bs = _blendshapes(1)
        face = torch.rand(1, 3, 256, 256)
        mask = _mouth_mask(1)
        with torch.no_grad():
            z_main = enc.blendshape_mlp(bs)
            mouth_crops = enc._extract_mouth_crop(face, mask)
            z_add = enc.mouth_cnn(mouth_crops)
            z_expected = z_main + z_add
            z_actual = enc(bs, face, mask)
        assert torch.allclose(z_actual, z_expected, atol=1e-5)


# ===========================================================================
# D2
# ===========================================================================

class TestD2Tiling:

    def test_no_lips_proj_attribute(self):
        editor = _make_editor()
        assert not hasattr(editor, "lips_proj")

    def test_spatial_tiling_is_uniform(self):
        B, M = 2, 32
        z_lips = torch.randn(B, M)
        z_spatial = z_lips.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 32, 32)
        diff = (z_spatial - z_spatial[:, :, 0:1, 0:1]).abs().max().item()
        assert diff == 0.0

    def test_full_forward_uses_tiling(self):
        editor = _make_editor()
        editor.eval()
        with torch.no_grad():
            out = editor(torch.rand(2, 3, 256, 256), torch.rand(2, 3, 256, 256), torch.randn(2, 32))
        assert out.shape == (2, 3, 256, 256)

    def test_tiling_preserves_channel_count_52(self):
        assert _make_editor().unet.in_channels == 52


# ===========================================================================
# D3 — Blendshape MLP
# ===========================================================================

class TestD3BlendshapeMLP:

    def test_blendshape_mlp_exists(self):
        enc = _make_encoder()
        assert hasattr(enc, "blendshape_mlp")
        assert isinstance(enc.blendshape_mlp, nn.Sequential)

    def test_no_frozen_backbone(self):
        enc = _make_encoder()
        assert not hasattr(enc, "expression_backbone")
        assert not hasattr(enc, "expression_mlp")

    def test_blendshape_mlp_is_trainable(self):
        enc = _make_encoder()
        frozen = [p for p in enc.blendshape_mlp.parameters() if not p.requires_grad]
        assert len(frozen) == 0

    def test_all_params_trainable(self):
        enc = _make_encoder()
        frozen = [p for p in enc.parameters() if not p.requires_grad]
        assert len(frozen) == 0

    def test_blendshape_mlp_input_dim(self):
        enc = _make_encoder()
        assert enc.blendshape_mlp[0].in_features == 52

    def test_blendshape_mlp_output_dim(self):
        enc = _make_encoder()
        last_linear = None
        for m in enc.blendshape_mlp.modules():
            if isinstance(m, nn.Linear):
                last_linear = m
        assert last_linear.out_features == 32

    def test_forward_accepts_blendshape_first_arg(self):
        enc = _make_encoder()
        enc.eval()
        with torch.no_grad():
            z = enc(_blendshapes(4), torch.rand(4, 3, 256, 256), _mouth_mask(4))
        assert z.shape == (4, 32)

    def test_different_blendshapes_different_z_lips(self):
        enc = _make_encoder()
        enc.eval()
        face = torch.rand(1, 3, 256, 256)
        mask = _mouth_mask(1)
        with torch.no_grad():
            z_a = enc(torch.zeros(1, 52), face, mask)
            z_b = enc(torch.ones(1, 52), face, mask)
        assert (z_a - z_b).abs().mean().item() > 1e-4

    def test_same_blendshapes_same_z_main(self):
        enc = _make_encoder()
        enc.eval()
        bs = _blendshapes(1)
        with torch.no_grad():
            z1 = enc.blendshape_mlp(bs)
            z2 = enc.blendshape_mlp(bs)
        assert torch.allclose(z1, z2, atol=1e-6)

    def test_checkpoint_metadata(self):
        import tempfile
        from flash_lips.scripts.models.flashlips_encoder import save_flashlips_encoder
        enc = _make_encoder()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = save_flashlips_encoder(enc, optimizer=None, epoch=0, checkpoint_dir=tmpdir)
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        assert ckpt["model_config"].get("backbone") == "mediapipe_blendshapes_52"


# ===========================================================================
# Integration
# ===========================================================================

class TestIntegration:

    def test_encoder_output_feeds_editor(self):
        enc = _make_encoder()
        editor = _make_editor()
        enc.eval(); editor.eval()
        B = 2
        bs = _blendshapes(B)
        face = torch.rand(B, 3, 256, 256)
        mask = _mouth_mask(B)
        with torch.no_grad():
            z_lips = enc(bs, face, mask)
            out = editor(face * (1.0 - mask), torch.rand(B, 3, 256, 256), z_lips)
        assert z_lips.shape == (B, 32)
        assert out.shape == (B, 3, 256, 256)
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_different_z_lips_produce_different_outputs(self):
        editor = _make_editor()
        nn.init.kaiming_normal_(editor.unet.output_conv.weight)
        nn.init.zeros_(editor.unet.output_conv.bias)
        editor.eval()
        B = 1
        target_masked = torch.rand(B, 3, 256, 256)
        reference = torch.rand(B, 3, 256, 256)
        z_a = torch.randn(B, 32)
        z_b = torch.randn(B, 32)
        with torch.no_grad():
            out_a = editor(target_masked, reference, z_a)
            out_b = editor(target_masked, reference, z_b)
        diff = (out_a - out_b).abs().mean().item()
        assert diff > 1e-4, f"diff={diff:.2e}"