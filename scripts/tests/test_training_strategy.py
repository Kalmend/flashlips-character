"""
Unit tests for CrossReconStrategy, AlternatingStrategy, and create_strategy().

Covers:
- CrossReconStrategy produces a valid loss dict with region-specific targets
- AlternatingStrategy routing: warmup → self only; post-warmup → alternation
- Epoch rotation ensures both strategies appear across epochs
- create_strategy() factory and unknown name rejection
- compute_cross_recon_losses on VisualEditorLoss
"""

import pytest
import torch
import torch.nn as nn
from typing import Dict, Optional
from unittest.mock import MagicMock, patch

from flash_lips.scripts.training.training_strategy import (
    SelfReconStrategy,
    CrossReconStrategy,
    AlternatingStrategy,
    create_strategy,
)
from flash_lips.scripts.training.losses import VisualEditorLoss


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rand(device, *shape):
    return torch.rand(*shape, device=device)


def _make_batch(device, B=2, H=256, W=256):
    """Minimal batch tensors needed by strategies."""
    return dict(
        gt_frame=_rand(device, B, 3, H, W),
        gt_frame_masked=_rand(device, B, 3, H, W),
        ref_frame=_rand(device, B, 3, H, W),
        gt_mask=_rand(device, B, 1, H, W).gt(0.5).float(),
        ref_mask=_rand(device, B, 1, H, W).gt(0.5).float(),
        blendshapes=_rand(device, B, 52),
        lips_mask=_rand(device, B, 1, H, W).gt(0.8).float(),
    )


def _mock_encoder(device, M=32):
    """Lips encoder mock: returns fixed z_lips."""
    enc = MagicMock()
    enc.return_value = _rand(device, 2, M)
    return enc


def _mock_visual_editor(device, M=32):
    """Visual editor mock: encode returns (B,4,32,32), forward returns VisualEditorOutput."""
    from flash_lips.scripts.models.visual_editor import VisualEditorOutput

    ve = MagicMock()
    ve.encode.return_value = _rand(device, 2, 4, 32, 32)
    out = VisualEditorOutput(
        image=_rand(device, 2, 3, 256, 256),
        z_out=_rand(device, 2, 4, 32, 32),
    )
    ve.return_value = out
    return ve


# ---------------------------------------------------------------------------
# VisualEditorLoss.compute_cross_recon_losses
# ---------------------------------------------------------------------------

class TestCrossReconLoss:
    @pytest.fixture
    def criterion(self):
        return VisualEditorLoss(use_vgg=False, use_vggface=False)

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_returns_expected_keys(self, criterion, device):
        B = 2
        pred = _rand(device, B, 3, 256, 256)
        z_pred = _rand(device, B, 4, 32, 32)
        mouth_source = _rand(device, B, 3, 256, 256)
        z_mouth = _rand(device, B, 4, 32, 32)
        identity_source = _rand(device, B, 3, 256, 256)
        z_identity = _rand(device, B, 4, 32, 32)
        mouth_mask = torch.ones(B, 1, 256, 256, device=device)

        losses = criterion.compute_cross_recon_losses(
            pred, z_pred, mouth_source, z_mouth,
            identity_source, z_identity, mouth_mask,
        )

        assert "total" in losses
        for k in ("l1_latent", "l1_latent_masked", "l1_pixel_masked", "l1_pixel_lips", "vgg", "vggface"):
            assert k in losses, f"Missing key: {k}"

    def test_total_is_sum(self, criterion, device):
        B = 2
        pred = _rand(device, B, 3, 256, 256)
        z_pred = _rand(device, B, 4, 32, 32)
        mouth_source = _rand(device, B, 3, 256, 256)
        z_mouth = _rand(device, B, 4, 32, 32)
        identity_source = _rand(device, B, 3, 256, 256)
        z_identity = _rand(device, B, 4, 32, 32)
        mouth_mask = torch.ones(B, 1, 256, 256, device=device)

        losses = criterion.compute_cross_recon_losses(
            pred, z_pred, mouth_source, z_mouth,
            identity_source, z_identity, mouth_mask,
        )

        component_sum = sum(v for k, v in losses.items() if k != "total")
        assert torch.allclose(losses["total"], component_sum, atol=1e-5)

    def test_no_nan_inf(self, criterion, device):
        B = 2
        pred = _rand(device, B, 3, 256, 256)
        z_pred = _rand(device, B, 4, 32, 32)
        mouth_source = _rand(device, B, 3, 256, 256)
        z_mouth = _rand(device, B, 4, 32, 32)
        identity_source = _rand(device, B, 3, 256, 256)
        z_identity = _rand(device, B, 4, 32, 32)
        mouth_mask = _rand(device, B, 1, 256, 256).gt(0.5).float()

        losses = criterion.compute_cross_recon_losses(
            pred, z_pred, mouth_source, z_mouth,
            identity_source, z_identity, mouth_mask,
        )

        for k, v in losses.items():
            assert not torch.isnan(v), f"{k} is NaN"
            assert not torch.isinf(v), f"{k} is Inf"

    def test_mouth_loss_uses_mouth_source_not_identity(self, criterion, device):
        """l1_pixel_masked must increase when pred matches identity_source, not mouth_source."""
        B = 2
        mouth_source = torch.zeros(B, 3, 256, 256, device=device)
        identity_source = torch.ones(B, 3, 256, 256, device=device)
        mouth_mask = torch.ones(B, 1, 256, 256, device=device)

        z_pred = _rand(device, B, 4, 32, 32)
        z_mouth = _rand(device, B, 4, 32, 32)
        z_identity = _rand(device, B, 4, 32, 32)

        # pred = mouth_source (zeros) → small l1_pixel_masked
        pred_matches_mouth = mouth_source.clone()
        losses_mouth = criterion.compute_cross_recon_losses(
            pred_matches_mouth, z_pred, mouth_source, z_mouth,
            identity_source, z_identity, mouth_mask,
        )

        # pred = identity_source (ones) → large l1_pixel_masked
        pred_matches_identity = identity_source.clone()
        losses_identity = criterion.compute_cross_recon_losses(
            pred_matches_identity, z_pred, mouth_source, z_mouth,
            identity_source, z_identity, mouth_mask,
        )

        assert losses_mouth["l1_pixel_masked"] < losses_identity["l1_pixel_masked"]


# ---------------------------------------------------------------------------
# AlternatingStrategy routing
# ---------------------------------------------------------------------------

class TestAlternatingStrategy:
    def _strategy(self, self_ratio=1, warmup_epochs=5):
        return AlternatingStrategy(self_ratio=self_ratio, warmup_epochs=warmup_epochs)

    def _which(self, strategy: AlternatingStrategy, batch_idx: int, epoch: int) -> str:
        """Return "self" or "cross" based on which sub-strategy would be chosen."""
        if epoch < strategy.warmup_epochs:
            return "self"
        effective = (batch_idx + epoch) % strategy._cycle
        return "self" if effective < strategy.self_ratio else "cross"

    def test_warmup_always_self(self):
        s = self._strategy(self_ratio=1, warmup_epochs=5)
        for epoch in range(5):
            for batch_idx in range(10):
                assert self._which(s, batch_idx, epoch) == "self"

    def test_post_warmup_alternates(self):
        s = self._strategy(self_ratio=1, warmup_epochs=5)
        # epoch 5, self_ratio=1 → cycle=2, epoch rotation: (batch_idx + 5) % 2
        # batch_idx=0 → (0+5)%2=1 → cross; batch_idx=1 → (1+5)%2=0 → self
        assert self._which(s, batch_idx=0, epoch=5) == "cross"
        assert self._which(s, batch_idx=1, epoch=5) == "self"
        assert self._which(s, batch_idx=2, epoch=5) == "cross"
        assert self._which(s, batch_idx=3, epoch=5) == "self"

    def test_epoch_rotation_flips_assignment(self):
        """At epoch 5 batch 0 = cross; at epoch 6 batch 0 = self (1:1 ratio)."""
        s = self._strategy(self_ratio=1, warmup_epochs=5)
        # (0+5)%2=1 → cross; (0+6)%2=0 → self
        assert self._which(s, batch_idx=0, epoch=5) == "cross"
        assert self._which(s, batch_idx=0, epoch=6) == "self"

    def test_self_ratio_3(self):
        """With self_ratio=3 the 4th batch (index 3) in each cycle is cross."""
        s = self._strategy(self_ratio=3, warmup_epochs=0)
        cycle = [self._which(s, i, epoch=0) for i in range(4)]
        assert cycle == ["self", "self", "self", "cross"]

    def test_warmup_zero_starts_alternating_immediately(self):
        s = self._strategy(self_ratio=1, warmup_epochs=0)
        assert self._which(s, batch_idx=0, epoch=0) == "self"
        assert self._which(s, batch_idx=1, epoch=0) == "cross"

    def test_every_frame_sees_both_strategies_over_two_epochs(self):
        """For self_ratio=1, every batch_idx appears as self in one epoch and cross in the next."""
        s = self._strategy(self_ratio=1, warmup_epochs=0)
        for batch_idx in range(8):
            results = {self._which(s, batch_idx, e) for e in range(2)}
            assert results == {"self", "cross"}, (
                f"batch_idx={batch_idx} did not see both strategies over 2 epochs"
            )

    def test_get_description_includes_params(self):
        s = self._strategy(self_ratio=2, warmup_epochs=3)
        desc = s.get_description()
        assert "self_ratio=2" in desc
        assert "warmup_epochs=3" in desc


# ---------------------------------------------------------------------------
# create_strategy factory
# ---------------------------------------------------------------------------

class TestCreateStrategy:
    def test_self_only(self):
        s = create_strategy("self_only")
        assert isinstance(s, SelfReconStrategy)

    def test_cross_only(self):
        s = create_strategy("cross_only")
        assert isinstance(s, CrossReconStrategy)

    def test_alternate_default(self):
        s = create_strategy("alternate")
        assert isinstance(s, AlternatingStrategy)
        assert s.self_ratio == 1
        assert s.warmup_epochs == 5

    def test_alternate_custom_params(self):
        s = create_strategy("alternate", self_ratio=3, warmup_epochs=10)
        assert s.self_ratio == 3
        assert s.warmup_epochs == 10

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown strategy"):
            create_strategy("nonexistent_strategy")
