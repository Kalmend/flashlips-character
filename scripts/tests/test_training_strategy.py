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
- MixedStrategy's schedule: at cross fraction 0.5 the alternation (batch_idx+epoch) % 2;
  each epoch's exact share of cross batches, spread evenly; the epoch rotation; 1 is cross
  only and 0 self only; the warmup is self only; each batch goes where the schedule says
- MixedStrategy at 0 trains as SelfReconStrategy does, draw for draw
- MixedStrategy refuses a cross fraction outside [0, 1]
- MixedStrategy validates both halves on every batch, unaugmented, identically whatever the
  cross fraction, warmup, epoch and batch
- MixedStrategy gives its cross reference to the cross batches of training and to the cross
  half of validation, and refuses a blanked one at 0
- create_strategy() factory accepts "self_recon" / "mixed" / "alternating", rejects unknown
  names, requires a cross fraction for "mixed" and refuses it for the others, and gives the
  reference-blur settings (from a config) to the self-recon batches of the mixed strategy;
  it gives the cross reference to the cross batches, refuses a blanked one where there are
  none ("self_recon", "mixed" at 0), and refuses an unknown one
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
    STRATEGY_NAMES,
    SelfReconStrategy,
    CrossReconStrategy,
    MixedStrategy,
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

    def _sample(self, device, stored, **strategy_kwargs):
        """One cross sample of fixed inputs under seed 0: the inputs, the lips encoder, the
        visual editor (each encode a new tensor computed from its images) and the criterion,
        and the next random draw."""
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
        CrossReconStrategy(**strategy_kwargs).compute_losses(
            batch_idx=0, epoch=0, lips_encoder=enc, visual_editor=ve, criterion=criterion,
            device=device, **inputs,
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
