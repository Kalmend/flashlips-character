"""
Unit tests for SelfReconStrategy (with reference mouth corruption), CrossReconStrategy,
AlternatingStrategy, and create_strategy().

Covers:
- SelfReconStrategy with corruption disabled produces valid loss dict
- SelfReconStrategy with corruption enabled encodes corrupted reference
- corrupt_reference_mouth: sigma=0 is identity, sigma>0 changes mouth region only
- CrossReconStrategy calls compute_cross_recon_losses with correct arguments
- CrossReconStrategy always encodes ref_frame and ref_frame_masked
- CrossReconStrategy uses the stored B-masked reference latents instead of encoding
- AlternatingStrategy routes to self-recon during warmup
- AlternatingStrategy alternates 1:1 self/cross post-warmup via (batch_idx+epoch) % 2
- AlternatingStrategy validates both halves on every batch
- create_strategy() factory accepts "self_recon" / "alternating", rejects unknown names,
  and gives the reference-blur settings (from a config) to alternating's self-recon half
- VisualEditorLoss forward: keys, total sum, no NaN/Inf
"""

import pytest
import torch
from unittest.mock import MagicMock

from flash_lips.scripts.training.training_strategy import (
    SelfReconStrategy,
    CrossReconStrategy,
    AlternatingStrategy,
    corrupt_reference_mouth,
    create_strategy,
)
from flash_lips.scripts.training.losses import VisualEditorLoss


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rand(device, *shape):
    return torch.rand(*shape, device=device)


def _editor_masks(device, B):
    """gt_editor_mask and ref_editor_mask of a batch of B samples."""
    return {key: _rand(device, B, 1, 256, 256).gt(0.5).float() for key in ("gt_editor_mask", "ref_editor_mask")}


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
            ref_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(), **_editor_masks(device, B),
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
            ref_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(), **_editor_masks(device, B),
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

    def test_alternating(self):
        s = create_strategy("alternating")
        assert isinstance(s, AlternatingStrategy)

    def test_alternating_warmup_kwarg(self):
        s = create_strategy("alternating", warmup_epochs=3)
        assert s.warmup_epochs == 3

    def test_alternating_gets_the_corruption_settings(self):
        s = create_strategy("alternating", sigma_max=7.0, corrupt_probability=0.25)
        assert (s.self_strategy.sigma_max, s.self_strategy.corrupt_probability) == (7.0, 0.25)

    def test_config_without_blur_gives_alternating_no_blur(self, monkeypatch):
        """exp_c sets ref_corrupt_sigma_max: 0; its alternating self-recon half never blurs."""
        from flash_lips.scripts.training import training_strategy
        from flash_lips.scripts.training.train_config import load_config

        cfg = load_config("exp_c", overrides=["run.character=x"])
        assert cfg.training.strategy == "alternating" and cfg.training.ref_corrupt_sigma_max == 0
        s = create_strategy(
            cfg.training.strategy,
            sigma_max=cfg.training.ref_corrupt_sigma_max,
            corrupt_probability=cfg.training.ref_corrupt_probability,
        )
        blurs = []
        monkeypatch.setattr(training_strategy, "corrupt_reference_mouth",
                            lambda *args: blurs.append(args) or args[0])
        device = torch.device("cpu")
        kwargs, _ = TestAlternatingStrategy()._make_common_kwargs(device)
        for batch_idx in range(8):
            s.compute_losses(batch_idx=batch_idx, epoch=0, **kwargs)
        assert blurs == []
        assert s.self_strategy.sigma_max == 0


# ---------------------------------------------------------------------------
# CrossReconStrategy
# ---------------------------------------------------------------------------

def _cross_recon_losses():
    return {
        "total": torch.tensor(1.0),
        "l1_latent": torch.tensor(0.2),
        "l1_latent_masked": torch.tensor(0.2),
        "l1_pixel_masked": torch.tensor(0.2),
        "l1_pixel_lips": torch.tensor(0.2),
        "vgg": torch.tensor(0.1),
        "vggface": torch.tensor(0.1),
    }


class TestCrossReconStrategy:
    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def _run(self, device):
        B = 2
        strategy = CrossReconStrategy()
        enc = _mock_encoder(device)
        ve = _mock_visual_editor(device)
        criterion = MagicMock()
        criterion.compute_cross_recon_losses.return_value = _cross_recon_losses()
        gt_frame = _rand(device, B, 3, 256, 256)
        ref_frame = _rand(device, B, 3, 256, 256)
        losses = strategy.compute_losses(
            batch_idx=0, epoch=0,
            lips_encoder=enc,
            visual_editor=ve,
            criterion=criterion,
            gt_frame=gt_frame,
            gt_frame_masked=_rand(device, B, 3, 256, 256),
            ref_frame=ref_frame,
            gt_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(),
            ref_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(), **_editor_masks(device, B),
            device=device,
            blendshapes=_rand(device, B, 52),
        )
        return losses, ve, criterion, gt_frame, ref_frame

    def test_calls_compute_cross_recon_losses(self, device):
        _, _, criterion, _, _ = self._run(device)
        criterion.compute_cross_recon_losses.assert_called_once()
        # Regular forward() must NOT be called
        criterion.assert_not_called()

    def test_cross_recon_losses_mouth_source_is_gt(self, device):
        _, _, criterion, gt_frame, _ = self._run(device)
        call_kwargs = criterion.compute_cross_recon_losses.call_args.kwargs
        assert torch.equal(call_kwargs["mouth_source"], gt_frame)

    def test_cross_recon_losses_identity_source_is_ref(self, device):
        _, _, criterion, _, ref_frame = self._run(device)
        call_kwargs = criterion.compute_cross_recon_losses.call_args.kwargs
        assert torch.equal(call_kwargs["identity_source"], ref_frame)

    def test_encodes_ref_frame(self, device):
        """CrossRecon must encode ref_frame (for z_ref) and ref_frame_masked."""
        _, ve, _, _, _ = self._run(device)
        # At minimum: z_ref (ref_frame) + z_ref_masked (ref_frame * (1-mask))
        assert ve.encode.call_count >= 2

    def test_missing_blendshapes_raises(self, device):
        B = 2
        strategy = CrossReconStrategy()
        with pytest.raises(ValueError, match="blendshapes"):
            strategy.compute_losses(
                batch_idx=0, epoch=0,
                lips_encoder=_mock_encoder(device),
                visual_editor=_mock_visual_editor(device),
                criterion=MagicMock(),
                gt_frame=_rand(device, B, 3, 256, 256),
                gt_frame_masked=_rand(device, B, 3, 256, 256),
                ref_frame=_rand(device, B, 3, 256, 256),
                gt_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(),
                ref_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(), **_editor_masks(device, B),
                device=device,
                blendshapes=None,
            )

    def test_description(self, device):
        assert "Cross" in CrossReconStrategy().get_description()

    def _run_with_stored(self, device):
        """CrossRecon with pre-computed z_gt, z_ref and B-masked reference latents."""
        B = 2
        ve = _mock_visual_editor(device)
        criterion = MagicMock()
        criterion.compute_cross_recon_losses.return_value = _cross_recon_losses()
        stored = _rand(device, B, 4, 32, 32)
        CrossReconStrategy().compute_losses(
            batch_idx=0, epoch=0,
            lips_encoder=_mock_encoder(device), visual_editor=ve, criterion=criterion,
            gt_frame=_rand(device, B, 3, 256, 256),
            gt_frame_masked=_rand(device, B, 3, 256, 256),
            ref_frame=_rand(device, B, 3, 256, 256),
            gt_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(),
            ref_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(), **_editor_masks(device, B),
            device=device, blendshapes=_rand(device, B, 52),
            z_gt=_rand(device, B, 4, 32, 32), z_ref=_rand(device, B, 4, 32, 32),
            z_cross_input=stored,
        )
        return ve, stored

    def test_stored_latents_skip_the_encode(self, device):
        ve, stored = self._run_with_stored(device)
        ve.encode.assert_not_called()
        assert ve.call_args.kwargs["z_masked"] is stored


# ---------------------------------------------------------------------------
# AlternatingStrategy
# ---------------------------------------------------------------------------

class TestAlternatingStrategy:
    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def _make_common_kwargs(self, device):
        B = 2
        ve = _mock_visual_editor(device)
        criterion = MagicMock()
        criterion.return_value = {"total": torch.tensor(1.0)}
        criterion.compute_cross_recon_losses.return_value = _cross_recon_losses()
        return dict(
            lips_encoder=_mock_encoder(device),
            visual_editor=ve,
            criterion=criterion,
            gt_frame=_rand(device, B, 3, 256, 256),
            gt_frame_masked=_rand(device, B, 3, 256, 256),
            ref_frame=_rand(device, B, 3, 256, 256),
            gt_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(),
            ref_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(), **_editor_masks(device, B),
            device=device,
            blendshapes=_rand(device, B, 52),
        ), criterion

    def test_warmup_always_self_recon(self, device):
        """All batches during warmup must use self-recon (criterion(), not compute_cross_recon_losses)."""
        strategy = AlternatingStrategy(warmup_epochs=5)
        kwargs, criterion = self._make_common_kwargs(device)
        for batch_idx in range(4):
            criterion.reset_mock()
            strategy.compute_losses(batch_idx=batch_idx, epoch=2, **kwargs)
            criterion.assert_called_once()
            criterion.compute_cross_recon_losses.assert_not_called()

    def test_post_warmup_even_is_self_recon(self, device):
        """(batch_idx + epoch) % 2 == 0 → self-recon."""
        strategy = AlternatingStrategy(warmup_epochs=0)
        kwargs, criterion = self._make_common_kwargs(device)
        # batch_idx=0, epoch=0 → 0 % 2 == 0 → self
        strategy.compute_losses(batch_idx=0, epoch=0, **kwargs)
        criterion.assert_called_once()
        criterion.compute_cross_recon_losses.assert_not_called()

    def test_post_warmup_odd_is_cross_recon(self, device):
        """(batch_idx + epoch) % 2 == 1 → cross-recon."""
        strategy = AlternatingStrategy(warmup_epochs=0)
        kwargs, criterion = self._make_common_kwargs(device)
        # batch_idx=1, epoch=0 → 1 % 2 == 1 → cross
        strategy.compute_losses(batch_idx=1, epoch=0, **kwargs)
        criterion.compute_cross_recon_losses.assert_called_once()
        criterion.assert_not_called()

    def test_alternation_pattern_over_batches(self, device):
        """Verify strict alternation: self, cross, self, cross across 4 batches."""
        strategy = AlternatingStrategy(warmup_epochs=0)
        kwargs, criterion = self._make_common_kwargs(device)
        expected = ["self", "cross", "self", "cross"]
        for batch_idx, expected_type in enumerate(expected):
            criterion.reset_mock()
            strategy.compute_losses(batch_idx=batch_idx, epoch=0, **kwargs)
            if expected_type == "self":
                criterion.assert_called_once()
                criterion.compute_cross_recon_losses.assert_not_called()
            else:
                criterion.compute_cross_recon_losses.assert_called_once()
                criterion.assert_not_called()

    def test_epoch_rotation(self, device):
        """Epoch parity shifts the alternation so batch_idx=0 flips between epochs."""
        strategy = AlternatingStrategy(warmup_epochs=0)
        kwargs, criterion = self._make_common_kwargs(device)
        # epoch=1, batch_idx=0 → (0+1)%2 == 1 → cross
        strategy.compute_losses(batch_idx=0, epoch=1, **kwargs)
        criterion.compute_cross_recon_losses.assert_called_once()

    def test_cross_batches_use_the_stored_masked_latents(self, device):
        """The stored B-masked reference latents reach CrossRecon: no encode."""
        strategy = AlternatingStrategy(warmup_epochs=0)
        kwargs, criterion = self._make_common_kwargs(device)
        B = kwargs["gt_frame"].shape[0]
        stored = _rand(device, B, 4, 32, 32)
        strategy.compute_losses(
            batch_idx=1, epoch=0, **kwargs,
            z_gt=_rand(device, B, 4, 32, 32), z_gt_masked=_rand(device, B, 4, 32, 32),
            z_ref=_rand(device, B, 4, 32, 32),
            z_cross_input=stored,
        )
        criterion.compute_cross_recon_losses.assert_called_once()
        kwargs["visual_editor"].encode.assert_not_called()
        assert kwargs["visual_editor"].call_args.kwargs["z_masked"] is stored

    def test_validation_measures_both_halves(self, device):
        """Every validation batch is measured both ways; the losses are reported apart and
        averaged, the same in every epoch, warmup included."""
        strategy = AlternatingStrategy(warmup_epochs=5, sigma_max=0.0, corrupt_probability=0.0)
        kwargs, criterion = self._make_common_kwargs(device)
        criterion.return_value = {"total": torch.tensor(1.0)}
        criterion.compute_cross_recon_losses.return_value = {"total": torch.tensor(3.0)}
        for epoch in (0, 7):
            criterion.reset_mock()
            losses = strategy.compute_validation_losses(batch_idx=0, epoch=epoch, **kwargs)
            criterion.assert_called_once()
            criterion.compute_cross_recon_losses.assert_called_once()
            assert {k: v.item() for k, v in losses.items()} == {
                "total": 2.0, "self_total": 1.0, "cross_total": 3.0,
            }

    def test_description(self, device):
        s = AlternatingStrategy(warmup_epochs=3)
        desc = s.get_description()
        assert "Alternating" in desc
        assert "3" in desc

