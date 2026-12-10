"""
Unit tests for SelfReconStrategy (with reference mouth corruption), CrossReconStrategy,
MixedStrategy, and create_strategy().

Covers:
- SelfReconStrategy with corruption disabled produces valid loss dict
- SelfReconStrategy with corruption enabled encodes corrupted reference
- corrupt_reference_mouth: sigma=0 is identity, sigma>0 changes mouth region only
- CrossReconStrategy calls compute_cross_recon_losses with correct arguments
- CrossReconStrategy always encodes ref_frame and ref_frame_masked
- CrossReconStrategy uses the stored B-masked reference latents instead of encoding
- CrossReconStrategy's reference: visible by default, B and its latent as given; blanked,
  B with its editor mask zeroed and the stored latent of that (the encode of it without
  one), the same encodes, loss targets and random draws as visible; unknown forms refused
- CrossReconStrategy's targets: appearance by default, the same calls and draws as given
  explicitly; shape, the same calls and draws but compute_cross_shape_losses with the
  editor's output, A and its landmark mask, B, B's editor mask and the judge; refused
  without its judge, with the visible reference, and unknown
- compute_cross_shape_losses: the appearance keys (the in-hole ones 0) and 'lips_shape';
  no term but the shape term sends gradient into the hole (the perceptual terms see B's
  pixels there), while the appearance targets do; the shape term reaches the hole alone
  and A's side of it takes no gradient; the judge gets no gradient and keeps its state; the
  term is the weighted L1 of the judge's readings, 0 for a hole that holds A; a judge that
  is missing, training or trainable is refused
- through a cross sample, the shape term trains the editor and the live lips encoder, not
  the judge
- MixedStrategy's schedule: at cross fraction 0.5 the alternation (batch_idx+epoch) % 2;
  each epoch's exact share of cross batches, spread evenly; the epoch rotation; 1 is cross
  only and 0 self only; the warmup is self only; each batch goes where the schedule says
- MixedStrategy at 0 trains as SelfReconStrategy does, draw for draw
- MixedStrategy refuses a cross fraction outside [0, 1]
- MixedStrategy validates both halves on every batch, unaugmented, identically whatever the
  cross fraction, warmup, epoch and batch
- MixedStrategy gives its cross reference to the cross batches of training and to the cross
  half of validation, and refuses a blanked one at 0
- MixedStrategy gives its cross targets and the shape judge to the cross batches of training
  and to the cross half of validation, and refuses shape targets at 0 and at 1; a training
  batch's losses are the half's own, with a copy of each under its kind's prefix
- create_strategy() factory accepts "self_recon" / "mixed" / "alternating", rejects unknown
  names, requires a cross fraction for "mixed" and refuses it for the others, and gives the
  reference-blur settings (from a config) to the self-recon batches of the mixed strategy;
  it gives the cross reference to the cross batches, refuses a blanked one where there are
  none ("self_recon", "mixed" at 0), and refuses an unknown one; likewise the cross targets,
  with shape refused for "self_recon", for "mixed" at 0 and 1, and with the visible reference
- VisualEditorLoss forward: keys, total sum, no NaN/Inf
"""

import math
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F
from unittest.mock import MagicMock

from flash_lips.scripts.training.training_strategy import (
    ALTERNATING_CROSS_FRACTION,
    CROSS_REFERENCE_BLANKED,
    CROSS_REFERENCE_VISIBLE,
    CROSS_TARGETS_APPEARANCE,
    CROSS_TARGETS_SHAPE,
    STRATEGY_NAMES,
    SelfReconStrategy,
    CrossReconStrategy,
    MixedStrategy,
    corrupt_reference_mouth,
    create_strategy,
)
from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG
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


def _same(a, b):
    """Equal values, tensors compared element for element, in nested lists, tuples and dicts."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    return a == b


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

    def test_the_names(self):
        assert set(STRATEGY_NAMES) == {"self_recon", "mixed", "alternating"}

    def test_alternating_is_mixed_at_one_half(self):
        s = create_strategy("alternating")
        assert isinstance(s, MixedStrategy)
        assert s.cross_fraction == ALTERNATING_CROSS_FRACTION

    def test_mixed(self):
        s = create_strategy("mixed", cross_fraction=0.25, warmup_epochs=2)
        assert isinstance(s, MixedStrategy)
        assert (s.cross_fraction, s.warmup_epochs) == (0.25, 2)

    @pytest.mark.parametrize("name", ["alternating", "mixed"])
    def test_warmup_kwarg(self, name):
        s = create_strategy(name, warmup_epochs=3, **({"cross_fraction": 1.0} if name == "mixed" else {}))
        assert s.warmup_epochs == 3

    @pytest.mark.parametrize("name", ["alternating", "mixed"])
    def test_the_self_recon_batches_get_the_corruption_settings(self, name):
        s = create_strategy(name, sigma_max=7.0, corrupt_probability=0.25,
                            **({"cross_fraction": 0.75} if name == "mixed" else {}))
        assert (s.self_strategy.sigma_max, s.self_strategy.corrupt_probability) == (7.0, 0.25)

    def test_mixed_needs_its_cross_fraction(self):
        with pytest.raises(ValueError, match="training.cross_fraction"):
            create_strategy("mixed")
        with pytest.raises(ValueError, match="training.cross_fraction"):
            create_strategy("mixed", cross_fraction=None)

    @pytest.mark.parametrize("name", ["self_recon", "alternating"])
    @pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
    def test_the_other_strategies_refuse_a_cross_fraction(self, name, p):
        with pytest.raises(ValueError, match="cross_fraction"):
            create_strategy(name, cross_fraction=p)

    def test_a_cross_fraction_outside_zero_to_one_is_refused(self):
        with pytest.raises(ValueError, match=r"in \[0, 1\]"):
            create_strategy("mixed", cross_fraction=1.25)

    @pytest.mark.parametrize("name,kwargs", [
        ("mixed", {"cross_fraction": 0.25}), ("mixed", {"cross_fraction": 1.0}), ("alternating", {}),
    ])
    def test_the_cross_reference_reaches_the_cross_batches(self, name, kwargs):
        assert create_strategy(name, **kwargs).cross_strategy.reference == CROSS_REFERENCE_VISIBLE
        s = create_strategy(name, cross_reference=CROSS_REFERENCE_BLANKED, **kwargs)
        assert s.cross_strategy.reference == CROSS_REFERENCE_BLANKED
        assert CROSS_REFERENCE_BLANKED in s.get_description()

    def test_self_recon_takes_the_visible_cross_reference(self):
        assert isinstance(create_strategy("self_recon", cross_reference=CROSS_REFERENCE_VISIBLE), SelfReconStrategy)

    @pytest.mark.parametrize("name,kwargs", [
        ("self_recon", {}), ("mixed", {"cross_fraction": 0.0}), ("mixed", {"cross_fraction": 0}),
    ])
    def test_blanked_is_refused_without_cross_batches(self, name, kwargs):
        with pytest.raises(ValueError, match="cross_reference"):
            create_strategy(name, cross_reference=CROSS_REFERENCE_BLANKED, **kwargs)

    @pytest.mark.parametrize("name", STRATEGY_NAMES)
    @pytest.mark.parametrize("value", ["masked", "Blanked", "", None])
    def test_an_unknown_cross_reference_is_refused(self, name, value):
        kwargs = {"cross_fraction": 0.5} if name == "mixed" else {}
        with pytest.raises(ValueError, match="cross_reference"):
            create_strategy(name, cross_reference=value, **kwargs)

    @pytest.mark.parametrize("name,kwargs", [
        ("mixed", {"cross_fraction": 0.25}), ("mixed", {"cross_fraction": 0.75}), ("alternating", {}),
    ])
    def test_the_cross_targets_reach_the_cross_batches(self, name, kwargs):
        default = create_strategy(name, **kwargs)
        assert default.cross_strategy.targets == CROSS_TARGETS_APPEARANCE and not default.needs_shape_judge
        s = create_strategy(name, cross_reference=CROSS_REFERENCE_BLANKED, cross_targets=CROSS_TARGETS_SHAPE, **kwargs)
        assert s.cross_strategy.targets == CROSS_TARGETS_SHAPE and s.needs_shape_judge
        assert CROSS_TARGETS_SHAPE in s.get_description()

    def test_self_recon_takes_the_appearance_targets(self):
        s = create_strategy("self_recon", cross_targets=CROSS_TARGETS_APPEARANCE)
        assert isinstance(s, SelfReconStrategy) and not s.needs_shape_judge

    @pytest.mark.parametrize("name,kwargs", [
        ("self_recon", {}),
        ("mixed", {"cross_fraction": 0.0, "cross_reference": CROSS_REFERENCE_BLANKED}),
        ("mixed", {"cross_fraction": 0, "cross_reference": CROSS_REFERENCE_BLANKED}),
        ("mixed", {"cross_fraction": 1.0, "cross_reference": CROSS_REFERENCE_BLANKED}),
        ("mixed", {"cross_fraction": 1, "cross_reference": CROSS_REFERENCE_BLANKED, "warmup_epochs": 3}),
        ("mixed", {"cross_fraction": 0.5}),
        ("alternating", {}),
        ("alternating", {"cross_reference": CROSS_REFERENCE_VISIBLE}),
    ])
    def test_shape_is_refused_where_it_cannot_apply(self, name, kwargs):
        """Without cross batches, without self batches, or with B's mouth in the reference."""
        with pytest.raises(ValueError, match="cross_targets"):
            create_strategy(name, cross_targets=CROSS_TARGETS_SHAPE, **kwargs)

    @pytest.mark.parametrize("name", STRATEGY_NAMES)
    @pytest.mark.parametrize("value", ["Shape", "pixels", "", None])
    def test_unknown_cross_targets_are_refused(self, name, value):
        kwargs = {"cross_fraction": 0.5} if name == "mixed" else {}
        with pytest.raises(ValueError, match="cross_targets"):
            create_strategy(name, cross_reference=CROSS_REFERENCE_BLANKED if name != "self_recon" else
                            CROSS_REFERENCE_VISIBLE, cross_targets=value, **kwargs)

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
        kwargs, _ = TestMixedStrategy()._make_common_kwargs(device)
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

    # --- the reference: visible or blanked -------------------------------------

    def _sample(self, device, stored, call_kwargs=None, **strategy_kwargs):
        """One cross sample of fixed inputs under seed 0: the inputs, the lips encoder, the
        visual editor (each encode a new tensor computed from its images) and the criterion,
        and the next random draw. call_kwargs go to compute_losses."""
        B = 2
        g = torch.Generator().manual_seed(1)
        r = lambda *shape: torch.rand(*shape, generator=g)
        mask = lambda: r(B, 1, 256, 256).gt(0.5).float()
        inputs = dict(
            gt_frame=r(B, 3, 256, 256), gt_frame_masked=r(B, 3, 256, 256), ref_frame=r(B, 3, 256, 256),
            gt_mask=mask(), ref_mask=mask(), gt_editor_mask=mask(), ref_editor_mask=mask(),
            lips_mask=mask(), blendshapes=r(B, 52),
        )
        if stored:
            inputs.update(z_gt=r(B, 4, 32, 32), z_gt_masked=r(B, 4, 32, 32), z_ref=r(B, 4, 32, 32),
                          z_cross_input=r(B, 4, 32, 32))
        torch.manual_seed(0)
        enc, ve = _mock_encoder(device), _mock_visual_editor(device)
        ve.encode.side_effect = lambda images, deterministic=True: F.avg_pool2d(images, 8)[:, :1].repeat(1, 4, 1, 1)
        criterion = MagicMock()
        criterion.compute_cross_recon_losses.return_value = _cross_recon_losses()
        criterion.compute_cross_shape_losses.return_value = {**_cross_recon_losses(), "lips_shape": torch.tensor(0.3)}
        CrossReconStrategy(**strategy_kwargs).compute_losses(
            batch_idx=0, epoch=0, lips_encoder=enc, visual_editor=ve, criterion=criterion,
            device=device, **inputs, **(call_kwargs or {}),
        )
        return inputs, enc, ve, criterion, torch.rand(4)

    def test_the_default_reference_is_b_unmasked(self, device):
        assert CrossReconStrategy().reference == CROSS_REFERENCE_VISIBLE
        inputs, _, ve, _, _ = self._sample(device, stored=True)
        assert ve.call_args.args[1] is inputs["ref_frame"]
        assert ve.call_args.kwargs["z_ref"] is inputs["z_ref"]
        assert ve.call_args.kwargs["z_masked"] is inputs["z_cross_input"]

    @pytest.mark.parametrize("stored", [True, False])
    def test_visible_is_the_default(self, device, stored):
        def calls(sample):
            _, enc, ve, criterion, draw = sample
            return [enc.call_args_list, ve.call_args_list, ve.encode.call_args_list,
                    criterion.compute_cross_recon_losses.call_args_list, draw]

        default = calls(self._sample(device, stored))
        assert _same(default, calls(self._sample(device, stored, reference=CROSS_REFERENCE_VISIBLE)))
        assert all(len(c) > 0 for c in default[:2] + default[3:4])

    @pytest.mark.parametrize("stored", [True, False])
    def test_blanked_passes_the_editor_input_as_the_reference(self, device, stored):
        inputs, _, ve, _, _ = self._sample(device, stored, reference=CROSS_REFERENCE_BLANKED)
        (masked, reference, _), kwargs = ve.call_args
        assert torch.equal(reference, inputs["ref_frame"] * (1.0 - inputs["ref_editor_mask"]))
        assert reference is masked
        assert kwargs["z_ref"] is kwargs["z_masked"]
        if stored:  # the stored latent of the editor input: no encode
            assert kwargs["z_ref"] is inputs["z_cross_input"]
            ve.encode.assert_not_called()
        else:  # the encode of the editor input
            assert torch.equal(kwargs["z_ref"], ve.encode(reference))

    @pytest.mark.parametrize("stored", [True, False])
    def test_blanked_changes_only_the_editors_reference(self, device, stored):
        """The same lips encoder calls, encodes, loss targets and random draws as visible;
        the editor call differs in its reference and z_ref alone."""
        visible = self._sample(device, stored)
        inputs, enc, ve, criterion, draw = self._sample(device, stored, reference=CROSS_REFERENCE_BLANKED)
        assert _same(enc.call_args_list, visible[1].call_args_list)
        assert _same(ve.encode.call_args_list, visible[2].encode.call_args_list)
        assert torch.equal(draw, visible[4])

        targets = criterion.compute_cross_recon_losses.call_args.kwargs
        assert _same(targets, visible[3].compute_cross_recon_losses.call_args.kwargs)
        assert targets["identity_source"] is inputs["ref_frame"]
        assert targets["mouth_source"] is inputs["gt_frame"]
        assert targets["mouth_mask"] is inputs["ref_editor_mask"]
        if stored:
            assert targets["z_identity_source"] is inputs["z_ref"]
            assert targets["z_mouth_source"] is inputs["z_gt"]

        (call,), (visible_call,) = ve.call_args_list, visible[2].call_args_list
        assert not _same(call.args[1], visible_call.args[1])
        assert not _same(call.kwargs["z_ref"], visible_call.kwargs["z_ref"])
        assert _same([call.args[0], call.args[2]], [visible_call.args[0], visible_call.args[2]])
        assert _same({k: v for k, v in call.kwargs.items() if k != "z_ref"},
                     {k: v for k, v in visible_call.kwargs.items() if k != "z_ref"})

    @pytest.mark.parametrize("value", ["masked", "Blanked", "", None])
    def test_an_unknown_reference_is_refused(self, value):
        with pytest.raises(ValueError, match="cross_reference"):
            CrossReconStrategy(reference=value)

    def test_the_description_names_the_reference(self):
        for reference in (CROSS_REFERENCE_VISIBLE, CROSS_REFERENCE_BLANKED):
            assert reference in CrossReconStrategy(reference).get_description()

    # --- the targets: appearance or shape --------------------------------------

    @staticmethod
    def _calls(sample):
        """The lips encoder, editor, encode and criterion calls of a sample, and its next draw."""
        _, enc, ve, criterion, draw = sample
        return [enc.call_args_list, ve.call_args_list, ve.encode.call_args_list,
                criterion.compute_cross_recon_losses.call_args_list,
                criterion.compute_cross_shape_losses.call_args_list, draw]

    @pytest.mark.parametrize("stored", [True, False])
    @pytest.mark.parametrize("reference", [CROSS_REFERENCE_VISIBLE, CROSS_REFERENCE_BLANKED])
    def test_appearance_is_the_default(self, device, stored, reference):
        """The same calls and random draws as the appearance targets given explicitly, and
        never the shape losses."""
        default = self._calls(self._sample(device, stored, reference=reference))
        explicit = self._calls(self._sample(device, stored, reference=reference, targets=CROSS_TARGETS_APPEARANCE))
        assert _same(default, explicit)
        assert len(default[3]) == 1 and len(default[4]) == 0
        assert CrossReconStrategy(reference).targets == CROSS_TARGETS_APPEARANCE
        assert not CrossReconStrategy(reference).needs_shape_judge

    @pytest.mark.parametrize("stored", [True, False])
    def test_shape_changes_only_the_criterion_call(self, device, stored):
        """The same lips encoder calls, editor calls, encodes and random draws as the
        appearance targets; the editor's output, A and its landmark mask, B and its latent,
        B's editor mask and the judge go to compute_cross_shape_losses instead."""
        judge = torch.nn.Identity()
        appearance = self._sample(device, stored, reference=CROSS_REFERENCE_BLANKED)
        inputs, enc, ve, criterion, draw = shape = self._sample(
            device, stored, call_kwargs={"shape_judge": judge},
            reference=CROSS_REFERENCE_BLANKED, targets=CROSS_TARGETS_SHAPE,
        )
        same, different = self._calls(appearance), self._calls(shape)
        assert _same(same[:3] + same[5:], different[:3] + different[5:])
        criterion.compute_cross_recon_losses.assert_not_called()
        criterion.compute_cross_shape_losses.assert_called_once()

        targets = criterion.compute_cross_shape_losses.call_args.kwargs
        out = ve.return_value
        assert targets["pred"] is out.image and targets["z_pred"] is out.z_out
        assert targets["mouth_source"] is inputs["gt_frame"]
        assert targets["mouth_source_mask"] is inputs["gt_mask"]
        assert targets["identity_source"] is inputs["ref_frame"]
        assert targets["mouth_mask"] is inputs["ref_editor_mask"]
        assert targets["judge"] is judge
        expected_z_ref = appearance[3].compute_cross_recon_losses.call_args.kwargs["z_identity_source"]
        assert torch.equal(targets["z_identity_source"], expected_z_ref)
        if stored:
            assert targets["z_identity_source"] is inputs["z_ref"]

    def test_shape_returns_the_shape_losses(self, device):
        losses = {"total": torch.tensor(2.0), "lips_shape": torch.tensor(0.5)}
        criterion = MagicMock()
        criterion.compute_cross_shape_losses.return_value = losses
        B = 2
        got = CrossReconStrategy(CROSS_REFERENCE_BLANKED, CROSS_TARGETS_SHAPE).compute_losses(
            batch_idx=0, epoch=0, lips_encoder=_mock_encoder(device), visual_editor=_mock_visual_editor(device),
            criterion=criterion, gt_frame=_rand(device, B, 3, 256, 256),
            gt_frame_masked=_rand(device, B, 3, 256, 256), ref_frame=_rand(device, B, 3, 256, 256),
            gt_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(),
            ref_mask=_rand(device, B, 1, 256, 256).gt(0.5).float(), **_editor_masks(device, B),
            device=device, blendshapes=_rand(device, B, 52), shape_judge=torch.nn.Identity(),
        )
        assert got is losses

    def test_shape_without_its_judge_is_refused(self, device):
        B = 2
        criterion = VisualEditorLoss(use_vgg=False, use_vggface=False)
        with pytest.raises(ValueError, match="judge"):
            CrossReconStrategy(CROSS_REFERENCE_BLANKED, CROSS_TARGETS_SHAPE).compute_losses(
                batch_idx=0, epoch=0, lips_encoder=_mock_encoder(device),
                visual_editor=_mock_visual_editor(device), criterion=criterion,
                gt_frame=_rand(device, B, 3, 256, 256), gt_frame_masked=_rand(device, B, 3, 256, 256),
                ref_frame=_rand(device, B, 3, 256, 256), gt_mask=_box_mask(B, 130, 200, 60, 196),
                ref_mask=_box_mask(B, 130, 200, 60, 196), gt_editor_mask=_box_mask(B, 140, 220, 70, 186),
                ref_editor_mask=_box_mask(B, 140, 220, 70, 186), device=device,
                blendshapes=_rand(device, B, 52),
            )

    def test_shape_needs_the_blanked_reference(self):
        with pytest.raises(ValueError, match="cross_targets"):
            CrossReconStrategy(targets=CROSS_TARGETS_SHAPE)
        with pytest.raises(ValueError, match="cross_targets"):
            CrossReconStrategy(CROSS_REFERENCE_VISIBLE, CROSS_TARGETS_SHAPE)
        strategy = CrossReconStrategy(CROSS_REFERENCE_BLANKED, CROSS_TARGETS_SHAPE)
        assert strategy.targets == CROSS_TARGETS_SHAPE and strategy.needs_shape_judge

    @pytest.mark.parametrize("value", ["Shape", "pixels", "", None])
    def test_unknown_targets_are_refused(self, value):
        with pytest.raises(ValueError, match="cross_targets"):
            CrossReconStrategy(CROSS_REFERENCE_BLANKED, value)

    def test_the_description_names_the_targets(self):
        assert CROSS_TARGETS_APPEARANCE in CrossReconStrategy().get_description()
        assert CROSS_TARGETS_SHAPE in CrossReconStrategy(CROSS_REFERENCE_BLANKED, CROSS_TARGETS_SHAPE).get_description()


# ---------------------------------------------------------------------------
# VisualEditorLoss.compute_cross_shape_losses
# ---------------------------------------------------------------------------

def _box_mask(B, y0, y1, x0, x1, size=256):
    mask = torch.zeros(B, 1, size, size)
    mask[:, :, y0:y1, x0:x1] = 1.0
    return mask


class _Features(torch.nn.Module):
    """A frozen stand-in for VGG and FaceNet: L1 between features of two 5x5 convolutions,
    whose receptive fields cross the hole's edge."""

    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(3, 8, 5, padding=2), torch.nn.ReLU(), torch.nn.Conv2d(8, 8, 5, padding=2, stride=2),
        )
        for param in self.parameters():
            param.requires_grad_(False)

    def forward(self, pred, target):
        return F.l1_loss(self.net(pred), self.net(target))


def _shape_criterion():
    """VisualEditorLoss with frozen stand-ins for its VGG and FaceNet terms."""
    torch.manual_seed(5)
    criterion = VisualEditorLoss(use_vgg=False, use_vggface=False)
    criterion.use_vgg = criterion.use_vggface = True
    criterion.vgg, criterion.vggface = _Features(), _Features()
    return criterion


def _frozen_judge():
    """A lips encoder in eval mode whose parameters require no gradient."""
    from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder

    torch.manual_seed(3)
    judge = FlashLipsEncoder().eval()
    for param in judge.parameters():
        param.requires_grad_(False)
    return judge


def _shape_inputs(seed=0, B=2):
    """compute_cross_shape_losses' inputs. A's crop box (its landmark mask plus the margin)
    crosses the edge of B's hole; the prediction and its latent require gradients."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape: torch.rand(*shape, generator=g)
    return dict(
        pred=r(B, 3, 256, 256).requires_grad_(), z_pred=r(B, 4, 32, 32).requires_grad_(),
        mouth_source=r(B, 3, 256, 256), mouth_source_mask=_box_mask(B, 130, 200, 60, 196),
        identity_source=r(B, 3, 256, 256), z_identity_source=r(B, 4, 32, 32),
        mouth_mask=_box_mask(B, 140, 220, 70, 186),
    )


def _grad(loss, x):
    """d loss / d x, zeros where loss does not depend on x."""
    (g,) = torch.autograd.grad(loss, x, retain_graph=True, allow_unused=True)
    return torch.zeros_like(x) if g is None else g


class TestCrossShapeLosses:

    def _hole(self, inputs):
        return inputs["mouth_mask"].expand_as(inputs["pred"]).bool()

    def test_the_keys_and_the_total(self):
        criterion, inputs = _shape_criterion(), _shape_inputs()
        losses = criterion.compute_cross_shape_losses(**inputs, judge=_frozen_judge())
        appearance = criterion.compute_cross_recon_losses(
            pred=inputs["pred"], z_pred=inputs["z_pred"], mouth_source=inputs["mouth_source"],
            z_mouth_source=inputs["z_pred"], identity_source=inputs["identity_source"],
            z_identity_source=inputs["z_identity_source"], mouth_mask=inputs["mouth_mask"],
        )
        assert set(losses) == set(appearance) | {"lips_shape"}
        for key in ("l1_latent_masked", "l1_pixel_masked", "l1_pixel_lips"):
            assert losses[key].item() == 0 and not losses[key].requires_grad
        for key in ("l1_latent", "vgg", "vggface", "lips_shape"):
            assert losses[key].item() > 0
        torch.testing.assert_close(losses["total"], sum(v for k, v in losses.items() if k != "total"))

    def test_no_appearance_or_perceptual_term_reaches_the_hole(self):
        """Every term but the shape term: no gradient on the prediction's pixels in the hole,
        nor on its latent in the hole; the prediction outside the hole gets one."""
        criterion, inputs = _shape_criterion(), _shape_inputs()
        losses = criterion.compute_cross_shape_losses(**inputs, judge=_frozen_judge())
        rest = losses["total"] - losses["lips_shape"]
        hole = self._hole(inputs)
        g = _grad(rest, inputs["pred"])
        assert torch.all(g[hole] == 0) and g[~hole].abs().sum() > 0
        perceptual = _grad(losses["vgg"] + losses["vggface"], inputs["pred"])
        assert torch.all(perceptual[hole] == 0) and perceptual[~hole].abs().sum() > 0

        latent_hole = F.interpolate(inputs["mouth_mask"], size=(32, 32), mode="nearest")
        latent_hole = latent_hole.expand_as(inputs["z_pred"]).bool()
        gz = _grad(losses["total"], inputs["z_pred"])
        assert torch.all(gz[latent_hole] == 0) and torch.all(gz[~latent_hole] != 0)

    def test_the_appearance_targets_judge_the_hole(self):
        """The check above can fail: the incumbent's targets, with the same stand-ins, send
        gradient into the hole from A's L1 terms and from the perceptual terms."""
        criterion, inputs = _shape_criterion(), _shape_inputs()
        lips = _box_mask(2, 160, 190, 100, 156)
        losses = criterion.compute_cross_recon_losses(
            pred=inputs["pred"], z_pred=inputs["z_pred"], mouth_source=inputs["mouth_source"],
            z_mouth_source=inputs["z_pred"].detach() + 1, identity_source=inputs["identity_source"],
            z_identity_source=inputs["z_identity_source"], mouth_mask=inputs["mouth_mask"], lips_mask=lips,
        )
        hole = self._hole(inputs)
        for terms in (["l1_pixel_masked", "l1_pixel_lips"], ["vgg", "vggface"]):
            assert _grad(sum(losses[k] for k in terms), inputs["pred"])[hole].abs().sum() > 0

    def test_the_shape_term_reaches_the_hole_alone(self):
        """The shape term's gradient is on the prediction's pixels in the hole, none outside;
        A's side of it takes no gradient."""
        criterion, inputs = _shape_criterion(), _shape_inputs()
        inputs["mouth_source"].requires_grad_()
        losses = criterion.compute_cross_shape_losses(**inputs, judge=_frozen_judge())
        hole = self._hole(inputs)
        g = _grad(losses["lips_shape"], inputs["pred"])
        assert g[hole].abs().sum() > 0 and torch.all(g[~hole] == 0)
        assert torch.all(_grad(losses["total"], inputs["mouth_source"]) == 0)
        assert torch.all(_grad(losses["lips_shape"], inputs["z_pred"]) == 0)

    def test_the_judge_gets_no_gradient_and_keeps_its_state(self):
        criterion, inputs, judge = _shape_criterion(), _shape_inputs(), _frozen_judge()
        before = {k: v.clone() for k, v in judge.state_dict().items()}
        criterion.compute_cross_shape_losses(**inputs, judge=judge)["total"].backward()
        assert all(param.grad is None for param in judge.parameters())
        assert all(torch.equal(before[k], v) for k, v in judge.state_dict().items())

    def test_the_shape_term_is_the_weighted_l1_of_the_judges_readings(self):
        from flash_lips.scripts.models.config import VISUAL_EDITOR_CONFIG

        criterion, inputs, judge = _shape_criterion(), _shape_inputs(), _frozen_judge()
        m, a, b = inputs["mouth_mask"], inputs["mouth_source"], inputs["identity_source"]
        losses = criterion.compute_cross_shape_losses(**inputs, judge=judge)
        with torch.no_grad():
            read = lambda image: judge.mouth_features(image * m + b * (1 - m), inputs["mouth_source_mask"])
            expected = F.l1_loss(read(inputs["pred"]), read(a)) * VISUAL_EDITOR_CONFIG.LOSS_WEIGHT_LIPS_SHAPE
        torch.testing.assert_close(losses["lips_shape"].detach(), expected)

    def test_a_hole_that_holds_a_reads_as_a(self):
        """The prediction with A's pixels in the hole has the shape term 0, whatever is
        outside the hole; other pixels in the hole do not."""
        criterion, inputs, judge = _shape_criterion(), _shape_inputs(), _frozen_judge()
        m = inputs["mouth_mask"]
        inputs["pred"] = (inputs["mouth_source"] * m + torch.rand_like(m) * (1 - m)).requires_grad_()
        assert criterion.compute_cross_shape_losses(**inputs, judge=judge)["lips_shape"].item() == 0
        inputs["pred"] = torch.rand_like(inputs["pred"]).requires_grad_()
        assert criterion.compute_cross_shape_losses(**inputs, judge=judge)["lips_shape"].item() > 0

    @pytest.mark.parametrize("problem", ["missing", "training", "trainable"])
    def test_a_judge_that_is_not_frozen_is_refused(self, problem):
        judge = _frozen_judge()
        if problem == "missing":
            judge = None
        elif problem == "training":
            judge.train()
        else:
            judge.mouth_cnn.fc.weight.requires_grad_(True)
        with pytest.raises(ValueError, match="judge"):
            _shape_criterion().compute_cross_shape_losses(**_shape_inputs(), judge=judge)


class _SmallEditor(torch.nn.Module):
    """A trainable editor with the visual editor's call signature, whose image depends on
    its input, its reference and z_lips."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(6, 3, 3, padding=1)
        self.lips = torch.nn.Linear(FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM, 3)

    def encode(self, images, deterministic=True):
        return F.avg_pool2d(images, 8)[:, :1].repeat(1, 4, 1, 1)

    def forward(self, masked, reference, z_lips, ref_mouth_mask=None, z_masked=None, z_ref=None,
                return_latent=False):
        from flash_lips.scripts.models.visual_editor import VisualEditorOutput

        image = torch.sigmoid(self.conv(torch.cat([masked, reference], 1)) + self.lips(z_lips)[:, :, None, None])
        return VisualEditorOutput(image=image, z_out=self.encode(image))


def test_the_shape_term_trains_the_editor_and_the_lips_encoder_not_the_judge():
    """A cross sample with shape targets, real lips encoders: the shape term reaches the
    editor's weights, and the live lips encoder's through z_lips; the judge gets nothing."""
    import copy

    from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder

    torch.manual_seed(0)
    encoder, editor = FlashLipsEncoder(), _SmallEditor()
    judge = copy.deepcopy(encoder).eval()
    for param in judge.parameters():
        param.requires_grad_(False)
    inputs = _shape_inputs()
    B = 2
    losses = CrossReconStrategy(CROSS_REFERENCE_BLANKED, CROSS_TARGETS_SHAPE).compute_losses(
        batch_idx=0, epoch=0, lips_encoder=encoder, visual_editor=editor, criterion=_shape_criterion(),
        gt_frame=inputs["mouth_source"], gt_frame_masked=inputs["mouth_source"] * (1 - inputs["mouth_mask"]),
        ref_frame=inputs["identity_source"], gt_mask=inputs["mouth_source_mask"],
        ref_mask=inputs["mouth_source_mask"], gt_editor_mask=inputs["mouth_mask"],
        ref_editor_mask=inputs["mouth_mask"], device=torch.device("cpu"),
        blendshapes=torch.rand(B, FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM),
        augment=False, shape_judge=judge,
    )
    for module in (editor, encoder):
        grads = torch.autograd.grad(losses["lips_shape"], list(module.parameters()), retain_graph=True,
                                    allow_unused=True)
        assert any(g is not None and g.abs().sum() > 0 for g in grads)
    losses["total"].backward()
    assert all(param.grad is None for param in judge.parameters())


# ---------------------------------------------------------------------------
# MixedStrategy
# ---------------------------------------------------------------------------

# The cross fractions of the sweep over the share of cross-reconstruction batches
SWEEP_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
# Fractions whose float is the exact binary fraction, so their schedule is exactly a/b
BINARY_FRACTIONS = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)


def _cross_pattern(strategy, epoch, batches):
    return [strategy.is_cross_batch(batch_idx, epoch) for batch_idx in range(batches)]


class TestMixedStrategy:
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

    def _kinds(self, strategy, device, epoch, batches):
        """The kind each training batch is routed to, read from the criterion it calls."""
        kwargs, criterion = self._make_common_kwargs(device)
        kinds = []
        for batch_idx in range(batches):
            criterion.reset_mock()
            strategy.compute_losses(batch_idx=batch_idx, epoch=epoch, **kwargs)
            called = (criterion.call_count, criterion.compute_cross_recon_losses.call_count)
            assert called in ((1, 0), (0, 1))
            kinds.append(called == (0, 1))
        return kinds

    # --- the schedule ------------------------------------------------------

    @pytest.mark.parametrize("warmup", [0, 3])
    def test_one_half_is_the_alternating_schedule(self, warmup):
        """At 0.5: self when (batch_idx + epoch) is even, cross when odd, after the warmup."""
        strategy = MixedStrategy(ALTERNATING_CROSS_FRACTION, warmup_epochs=warmup)
        for epoch in range(10):
            for batch_idx in range(41):
                expected = epoch >= warmup and (batch_idx + epoch) % 2 == 1
                assert strategy.is_cross_batch(batch_idx, epoch) == expected, (epoch, batch_idx)

    @pytest.mark.parametrize("p", BINARY_FRACTIONS)
    @pytest.mark.parametrize("batches", [1, 2, 7, 16, 100, 101, 357])
    def test_each_epoch_has_its_exact_share(self, p, batches):
        strategy = MixedStrategy(p)
        exact = Fraction(p)
        for epoch in range(9):
            count = sum(_cross_pattern(strategy, epoch, batches))
            assert count == math.floor((epoch + batches) * exact) - math.floor(epoch * exact)
            assert count in (math.floor(batches * exact), math.ceil(batches * exact))
            if (batches * exact).denominator == 1:
                assert count == batches * exact

    @pytest.mark.parametrize("p", [0.1, 0.3, 0.25, 0.6, 0.75, 0.9])
    def test_cross_batches_are_spread_evenly(self, p):
        """Any n consecutive batches of an epoch hold floor(n p) or ceil(n p) cross batches."""
        strategy = MixedStrategy(p)
        exact = Fraction(p)
        for epoch in (0, 3):
            pattern = _cross_pattern(strategy, epoch, 200)
            for n in range(1, 25):
                for start in range(len(pattern) - n + 1):
                    count = sum(pattern[start:start + n])
                    assert count in (math.floor(n * exact), math.ceil(n * exact)), (epoch, start, n)

    @pytest.mark.parametrize("p", [0.25, 0.375, 0.5, 0.75])
    @pytest.mark.parametrize("warmup", [0, 2])
    def test_every_batch_position_takes_both_kinds_over_the_epochs(self, p, warmup):
        """At p = a/b each batch position is cross in a of every b consecutive epochs."""
        strategy = MixedStrategy(p, warmup_epochs=warmup)
        a, b = Fraction(p).numerator, Fraction(p).denominator
        for first_epoch in range(warmup, warmup + 2 * b):
            for batch_idx in range(3 * b):
                count = sum(strategy.is_cross_batch(batch_idx, epoch)
                            for epoch in range(first_epoch, first_epoch + b))
                assert count == a, (first_epoch, batch_idx)

    def test_one_is_cross_only_after_the_warmup(self, device):
        strategy = MixedStrategy(1.0, warmup_epochs=2)
        for epoch in range(6):
            assert self._kinds(strategy, device, epoch, batches=5) == [epoch >= 2] * 5

    def test_zero_is_self_only(self, device):
        strategy = MixedStrategy(0.0)
        for epoch in range(6):
            assert self._kinds(strategy, device, epoch, batches=5) == [False] * 5

    @pytest.mark.parametrize("p", SWEEP_FRACTIONS)
    def test_the_warmup_is_self_only(self, device, p):
        strategy = MixedStrategy(p, warmup_epochs=3)
        for epoch in range(3):
            assert self._kinds(strategy, device, epoch, batches=6) == [False] * 6

    @pytest.mark.parametrize("p", SWEEP_FRACTIONS)
    def test_batches_go_where_the_schedule_says(self, device, p):
        strategy = MixedStrategy(p)
        for epoch in (0, 1, 2, 5):
            assert self._kinds(strategy, device, epoch, batches=8) == _cross_pattern(strategy, epoch, 8)

    def test_zero_trains_as_self_recon_does(self, device):
        """The same inputs and seed give the same calls, draw for draw (ColorJitter and the
        reference blur both on)."""
        def calls(strategy):
            torch.manual_seed(0)
            kwargs, criterion = self._make_common_kwargs(device)
            for epoch in range(3):
                for batch_idx in range(4):
                    strategy.compute_losses(batch_idx=batch_idx, epoch=epoch, **kwargs)
            return (kwargs["lips_encoder"].call_args_list, kwargs["visual_editor"].call_args_list,
                    kwargs["visual_editor"].encode.call_args_list, criterion.call_args_list)

        blur = dict(sigma_max=10.0, corrupt_probability=0.5)
        expected, got = calls(SelfReconStrategy(**blur)), calls(MixedStrategy(0.0, **blur))
        for expected_calls, got_calls in zip(expected, got):
            assert len(expected_calls) == len(got_calls) > 0
            for e, g in zip(expected_calls, got_calls):
                assert len(e.args) == len(g.args) and e.kwargs.keys() == g.kwargs.keys()
                for x, y in zip(list(e.args) + list(e.kwargs.values()), list(g.args) + list(g.kwargs.values())):
                    assert torch.equal(x, y) if isinstance(x, torch.Tensor) else x == y

    @pytest.mark.parametrize("p", [-0.25, 1.5, float("nan"), float("inf"), True, "0.5", None])
    def test_a_fraction_outside_zero_to_one_is_refused(self, p):
        with pytest.raises(ValueError, match="cross_fraction"):
            MixedStrategy(p)

    # --- the inputs of the two kinds ---------------------------------------

    def test_cross_batches_use_the_stored_masked_latents(self, device):
        """The stored B-masked reference latents reach CrossRecon: no encode."""
        strategy = MixedStrategy(1.0)
        kwargs, criterion = self._make_common_kwargs(device)
        B = kwargs["gt_frame"].shape[0]
        stored = _rand(device, B, 4, 32, 32)
        strategy.compute_losses(
            batch_idx=0, epoch=0, **kwargs,
            z_gt=_rand(device, B, 4, 32, 32), z_gt_masked=_rand(device, B, 4, 32, 32),
            z_ref=_rand(device, B, 4, 32, 32),
            z_cross_input=stored,
        )
        criterion.compute_cross_recon_losses.assert_called_once()
        kwargs["visual_editor"].encode.assert_not_called()
        assert kwargs["visual_editor"].call_args.kwargs["z_masked"] is stored

    @pytest.mark.parametrize("p", [0.25, 0.5, 1.0])
    def test_the_cross_reference_reaches_training_and_validation(self, device, p):
        """Blanked: the cross batches of training and the cross half of validation take B with
        its editor mask zeroed, and its stored latent; the self batches keep their reference."""
        strategy = MixedStrategy(p, sigma_max=0.0, cross_reference=CROSS_REFERENCE_BLANKED)
        kwargs, _ = self._make_common_kwargs(device)
        B = kwargs["gt_frame"].shape[0]
        latents = {key: _rand(device, B, 4, 32, 32) for key in ("z_gt", "z_gt_masked", "z_ref", "z_cross_input")}
        ve = kwargs["visual_editor"]

        def check(call, cross):
            reference, z_ref = call.args[1], call.kwargs["z_ref"]
            if cross:
                assert torch.equal(reference, kwargs["ref_frame"] * (1.0 - kwargs["ref_editor_mask"]))
                assert z_ref is latents["z_cross_input"]
            else:
                assert reference is kwargs["ref_frame"] and z_ref is latents["z_ref"]

        strategy.compute_validation_losses(batch_idx=0, epoch=0, **kwargs, **latents)
        self_call, cross_call = ve.call_args_list
        check(self_call, cross=False)
        check(cross_call, cross=True)

        kinds = []
        for batch_idx in range(4):
            ve.reset_mock()
            strategy.compute_losses(batch_idx=batch_idx, epoch=0, **kwargs, **latents)
            kinds.append(strategy.is_cross_batch(batch_idx, 0))
            check(ve.call_args, cross=kinds[-1])
        assert any(kinds)

    def test_blanked_is_refused_at_zero(self):
        with pytest.raises(ValueError, match="cross_reference"):
            MixedStrategy(0.0, cross_reference=CROSS_REFERENCE_BLANKED)
        assert MixedStrategy(0.0).cross_strategy.reference == CROSS_REFERENCE_VISIBLE

    # --- the cross targets ---------------------------------------------------

    @pytest.mark.parametrize("p,warmup", [(0.0, 0), (1.0, 0), (1.0, 3), (1, 0)])
    def test_shape_is_refused_without_both_kinds(self, p, warmup):
        with pytest.raises(ValueError, match="cross_targets"):
            MixedStrategy(p, warmup_epochs=warmup, cross_reference=CROSS_REFERENCE_BLANKED,
                          cross_targets=CROSS_TARGETS_SHAPE)

    def test_shape_is_refused_with_the_visible_reference(self):
        with pytest.raises(ValueError, match="cross_targets"):
            MixedStrategy(0.5, cross_targets=CROSS_TARGETS_SHAPE)

    def test_only_shape_needs_a_judge(self):
        assert not MixedStrategy(0.5).needs_shape_judge
        assert not MixedStrategy(0.5, cross_reference=CROSS_REFERENCE_BLANKED).needs_shape_judge
        assert MixedStrategy(0.5, cross_reference=CROSS_REFERENCE_BLANKED,
                             cross_targets=CROSS_TARGETS_SHAPE).needs_shape_judge

    @pytest.mark.parametrize("p", [0.25, 0.5, 0.75])
    def test_the_shape_targets_and_judge_reach_training_and_validation(self, device, p):
        """Shape: the cross batches of training and the cross half of validation call the
        shape losses with the judge; the self batches and the self half are unchanged."""
        strategy = MixedStrategy(p, sigma_max=0.0, cross_reference=CROSS_REFERENCE_BLANKED,
                                 cross_targets=CROSS_TARGETS_SHAPE)
        kwargs, criterion = self._make_common_kwargs(device)
        criterion.compute_cross_shape_losses.return_value = {"total": torch.tensor(5.0), "lips_shape": torch.tensor(0.5)}
        judge = torch.nn.Identity()

        losses = strategy.compute_validation_losses(batch_idx=0, epoch=0, shape_judge=judge, **kwargs)
        criterion.assert_called_once()
        criterion.compute_cross_recon_losses.assert_not_called()
        assert criterion.compute_cross_shape_losses.call_args.kwargs["judge"] is judge
        assert {k: v.item() for k, v in losses.items()} == {
            "total": 3.0, "self_total": 1.0, "cross_total": 5.0, "cross_lips_shape": 0.5,
        }

        for batch_idx in range(4):
            criterion.reset_mock()
            strategy.compute_losses(batch_idx=batch_idx, epoch=0, shape_judge=judge, **kwargs)
            cross = strategy.is_cross_batch(batch_idx, 0)
            assert criterion.compute_cross_shape_losses.call_count == int(cross)
            assert criterion.call_count == int(not cross)
            criterion.compute_cross_recon_losses.assert_not_called()

    @pytest.mark.parametrize("targets", [CROSS_TARGETS_APPEARANCE, CROSS_TARGETS_SHAPE])
    def test_a_training_batch_has_its_kinds_copy_of_each_loss(self, device, targets):
        """The losses of the half that trains the batch, the same tensors, and each again
        under 'self_' or 'cross_'."""
        strategy = MixedStrategy(0.5, sigma_max=0.0, cross_reference=CROSS_REFERENCE_BLANKED, cross_targets=targets)
        kwargs, criterion = self._make_common_kwargs(device)
        half_losses = {"self": {"total": torch.tensor(1.0), "l1_latent": torch.tensor(0.1)},
                       "cross": {"total": torch.tensor(4.0), "l1_latent": torch.tensor(0.2)}}
        criterion.return_value = half_losses["self"]
        criterion.compute_cross_recon_losses.return_value = half_losses["cross"]
        criterion.compute_cross_shape_losses.return_value = half_losses["cross"]
        for batch_idx in (0, 1):
            kind = "cross" if strategy.is_cross_batch(batch_idx, 0) else "self"
            losses = strategy.compute_losses(batch_idx=batch_idx, epoch=0, shape_judge=torch.nn.Identity(), **kwargs)
            expected = half_losses[kind]
            assert set(losses) == set(expected) | {f"{kind}_{key}" for key in expected}
            for key, value in expected.items():
                assert losses[key] is value and losses[f"{kind}_{key}"] is value

    # --- validation ----------------------------------------------------------

    def test_validation_measures_both_halves(self, device):
        """Every validation batch is measured both ways; the losses are reported apart and
        averaged, the same in every epoch, warmup included."""
        strategy = MixedStrategy(ALTERNATING_CROSS_FRACTION, warmup_epochs=5,
                                 sigma_max=0.0, corrupt_probability=0.0)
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

    def test_validation_is_the_same_for_every_fraction(self, device):
        """Both halves on every batch and their 1:1 mean, whatever p, warmup, epoch and batch."""
        kwargs, criterion = self._make_common_kwargs(device)
        criterion.return_value = {"total": torch.tensor(1.0), "vgg": torch.tensor(0.5)}
        criterion.compute_cross_recon_losses.return_value = {"total": torch.tensor(4.0), "vgg": torch.tensor(1.5)}
        expected = {"total": 2.5, "vgg": 1.0, "self_total": 1.0, "self_vgg": 0.5,
                    "cross_total": 4.0, "cross_vgg": 1.5}
        for p in SWEEP_FRACTIONS:
            for warmup in (0, 5):
                strategy = MixedStrategy(p, warmup_epochs=warmup)
                for epoch, batch_idx in ((0, 0), (0, 3), (7, 1), (8, 2)):
                    criterion.reset_mock()
                    losses = strategy.compute_validation_losses(batch_idx=batch_idx, epoch=epoch, **kwargs)
                    assert (criterion.call_count, criterion.compute_cross_recon_losses.call_count) == (1, 1)
                    assert {k: v.item() for k, v in losses.items()} == expected, (p, warmup, epoch)

    def test_validation_is_not_augmented(self, device):
        """Each half validates with augment=False, whatever p."""
        for p in SWEEP_FRACTIONS:
            strategy = MixedStrategy(p)
            seen = []
            for half in (strategy.self_strategy, strategy.cross_strategy):
                half.compute_losses = MagicMock(side_effect=lambda **kw: seen.append(kw["augment"])
                                                or {"total": torch.tensor(1.0)})
            kwargs, _ = self._make_common_kwargs(device)
            strategy.compute_validation_losses(batch_idx=0, epoch=0, **kwargs)
            assert seen == [False, False]

    def test_description(self, device):
        desc = MixedStrategy(0.25, warmup_epochs=3).get_description()
        assert "0.25" in desc and "warmup_epochs=3" in desc and CROSS_REFERENCE_VISIBLE in desc
        assert CROSS_REFERENCE_BLANKED in MixedStrategy(1.0, cross_reference=CROSS_REFERENCE_BLANKED).get_description()
