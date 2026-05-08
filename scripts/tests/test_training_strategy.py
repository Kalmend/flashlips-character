"""
Unit tests for SelfReconStrategy (with reference mouth corruption) and create_strategy().

Covers:
- SelfReconStrategy with corruption disabled produces valid loss dict
- SelfReconStrategy with corruption enabled encodes corrupted reference
- corrupt_reference_mouth: sigma=0 is identity, sigma>0 changes mouth region only
- create_strategy() factory accepts "self_recon" / "self_only", rejects unknown names
- VisualEditorLoss forward: keys, total sum, no NaN/Inf
"""

import pytest
import torch
from unittest.mock import MagicMock

from flash_lips.scripts.training.training_strategy import (
    SelfReconStrategy,
    corrupt_reference_mouth,
    create_strategy,
)
from flash_lips.scripts.training.losses import VisualEditorLoss


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rand(device, *shape):
    return torch.rand(*shape, device=device)


def _mock_encoder(device, M=32):
    enc = MagicMock()
    enc.return_value = _rand(device, 2, M)
    return enc


def _mock_visual_editor(device):
    from flash_lips.scripts.models.visual_editor import VisualEditorOutput
    ve = MagicMock()
    ve.encode.return_value = _rand(device, 2, 4, 32, 32)
    ve.return_value = VisualEditorOutput(
        image=_rand(device, 2, 3, 256, 256),
        z_out=_rand(device, 2, 4, 32, 32),
    )
    return ve


# ---------------------------------------------------------------------------
# corrupt_reference_mouth
# ---------------------------------------------------------------------------

class TestCorruptReferenceMouth:
    def test_sigma_zero_is_identity(self):
        ref = torch.rand(2, 3, 256, 256)
        mask = torch.zeros(2, 1, 256, 256)
        mask[:, :, 100:150, 80:170] = 1.0
        out = corrupt_reference_mouth(ref, mask, sigma=0.0)
        assert torch.equal(out, ref)

    def test_sigma_positive_changes_mouth_region(self):
        ref = torch.rand(2, 3, 256, 256)
        mask = torch.zeros(2, 1, 256, 256)
        mask[:, :, 100:150, 80:170] = 1.0
        out = corrupt_reference_mouth(ref, mask, sigma=5.0)
        # Mouth region should differ
        assert not torch.equal(out[:, :, 100:150, 80:170], ref[:, :, 100:150, 80:170])

    def test_sigma_positive_preserves_non_mouth(self):
        ref = torch.rand(2, 3, 256, 256)
        mask = torch.zeros(2, 1, 256, 256)
        mask[:, :, 100:150, 80:170] = 1.0
        out = corrupt_reference_mouth(ref, mask, sigma=5.0)
        # Top rows (above mouth) should be identical
        assert torch.equal(out[:, :, :50, :], ref[:, :, :50, :])

    def test_output_clamped(self):
        ref = torch.rand(2, 3, 256, 256)
        mask = torch.ones(2, 1, 256, 256)
        out = corrupt_reference_mouth(ref, mask, sigma=10.0)
        assert out.min() >= 0.0
        assert out.max() <= 1.0


# ---------------------------------------------------------------------------
# SelfReconStrategy
# ---------------------------------------------------------------------------

class TestSelfReconStrategy:
    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def _run(self, device, sigma_max=0.0, corrupt_probability=0.0):
        B = 2
        strategy = SelfReconStrategy(sigma_max=sigma_max, corrupt_probability=corrupt_probability)
        enc = _mock_encoder(device)
        ve = _mock_visual_editor(device)
        criterion = MagicMock(return_value={
            "total": torch.tensor(1.0),
            "l1_latent": torch.tensor(0.1),
        })
        losses = strategy.compute_losses(
            batch_idx=0, epoch=0,
            lips_encoder=enc,
            visual_editor=ve,
            criterion=criterion,
            gt_frame=_rand(device, B, 3, 256, 256),
            gt_frame_masked=_rand(device, B, 3, 256, 256),
            ref_frame=_rand(device, B, 3, 256, 256),
            gt_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(),
            ref_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(),
            device=device,
            blendshapes=_rand(device, B, 52),
        )
        return losses, ve, criterion

    def test_no_corruption_calls_criterion(self, device):
        losses, _, criterion = self._run(device, sigma_max=0.0, corrupt_probability=0.0)
        criterion.assert_called_once()

    def test_corruption_enabled_still_calls_criterion(self, device):
        losses, _, criterion = self._run(device, sigma_max=10.0, corrupt_probability=1.0)
        criterion.assert_called_once()

    def test_description_no_corruption(self, device):
        s = SelfReconStrategy(sigma_max=0.0, corrupt_probability=0.0)
        assert "paper" in s.get_description()

    def test_description_with_corruption(self, device):
        s = SelfReconStrategy(sigma_max=10.0, corrupt_probability=0.8)
        desc = s.get_description()
        assert "corruption" in desc
        assert "10.0" in desc

    def test_corruption_probability_zero_uses_precomputed_zref(self, device):
        """When corrupt_probability=0, z_ref pre-computed latent must be used (no extra encode)."""
        B = 2
        strategy = SelfReconStrategy(sigma_max=10.0, corrupt_probability=0.0)
        enc = _mock_encoder(device)
        ve = _mock_visual_editor(device)
        criterion = MagicMock(return_value={"total": torch.tensor(1.0)})
        precomputed_z_ref = _rand(device, B, 4, 32, 32)

        strategy.compute_losses(
            batch_idx=0, epoch=0,
            lips_encoder=enc, visual_editor=ve, criterion=criterion,
            gt_frame=_rand(device, B, 3, 256, 256),
            gt_frame_masked=_rand(device, B, 3, 256, 256),
            ref_frame=_rand(device, B, 3, 256, 256),
            gt_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(),
            ref_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(),
            device=device,
            blendshapes=_rand(device, B, 52),
            z_ref=precomputed_z_ref,
        )
        # encode should only be called for gt_masked, not for z_ref
        # (gt and gt_masked are None so 2 encodes; z_ref was provided so 0 extra)
        assert ve.encode.call_count == 2


# ---------------------------------------------------------------------------
# VisualEditorLoss
# ---------------------------------------------------------------------------

class TestVisualEditorLoss:
    @pytest.fixture
    def criterion(self):
        return VisualEditorLoss(use_vgg=False, use_vggface=False)

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_returns_expected_keys(self, criterion, device):
        B = 2
        losses = criterion(
            _rand(device, B, 3, 256, 256),
            _rand(device, B, 3, 256, 256),
            _rand(device, B, 4, 32, 32),
            _rand(device, B, 4, 32, 32),
            torch.ones(B, 1, 256, 256, device=device),
        )
        for k in ("total", "l1_latent", "l1_latent_masked", "l1_pixel_masked",
                  "l1_pixel_lips", "vgg", "vggface"):
            assert k in losses, f"Missing key: {k}"

    def test_total_is_sum(self, criterion, device):
        B = 2
        losses = criterion(
            _rand(device, B, 3, 256, 256),
            _rand(device, B, 3, 256, 256),
            _rand(device, B, 4, 32, 32),
            _rand(device, B, 4, 32, 32),
            torch.ones(B, 1, 256, 256, device=device),
        )
        component_sum = sum(v for k, v in losses.items() if k != "total")
        assert torch.allclose(losses["total"], component_sum, atol=1e-5)

    def test_no_nan_inf(self, criterion, device):
        B = 2
        losses = criterion(
            _rand(device, B, 3, 256, 256),
            _rand(device, B, 3, 256, 256),
            _rand(device, B, 4, 32, 32),
            _rand(device, B, 4, 32, 32),
            _rand(device, B, 1, 256, 256).gt(0.5).float(),
        )
        for k, v in losses.items():
            assert not torch.isnan(v), f"{k} is NaN"
            assert not torch.isinf(v), f"{k} is Inf"


# ---------------------------------------------------------------------------
# create_strategy factory
# ---------------------------------------------------------------------------

class TestCreateStrategy:
    def test_self_recon(self):
        s = create_strategy("self_recon")
        assert isinstance(s, SelfReconStrategy)

    def test_self_only_alias(self):
        s = create_strategy("self_only")
        assert isinstance(s, SelfReconStrategy)

    def test_custom_corruption_params(self):
        s = create_strategy("self_recon", sigma_max=20.0, corrupt_probability=0.5)
        assert s.sigma_max == 20.0
        assert s.corrupt_probability == 0.5

    def test_sigma_zero_disables_corruption(self):
        s = create_strategy("self_recon", sigma_max=0.0, corrupt_probability=0.9)
        assert "paper" in s.get_description()

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown strategy"):
            create_strategy("cross_only")

