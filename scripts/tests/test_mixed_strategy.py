"""
The mixed strategy (training_strategy.MixedStrategy) in a Stage 1 run: its config keys
training.cross_fraction, training.cross_reference and training.cross_targets through
train_stage1.build_trainer, and its steps on the dataset's batches with either editor mask.

Covers:
- the base config keeps self_recon, no cross fraction and the visible cross reference; a
  command line sets the strategy, the fraction and the cross reference, create_strategy
  builds the mixed strategy from them, and the resolved config records the cross reference
- build_trainer gives the trainer the mixed strategy at training.cross_fraction, with
  training.cross_reference, when it builds fresh models, when it resumes from the latest
  checkpoint and from run.resume
- build_trainer refuses mixed without a cross fraction, and a cross fraction with
  self_recon or alternating; a blanked cross reference with self_recon or mixed at 0, and
  an unknown one
- with the landmark and the fixed editor mask, a self batch and a cross batch of the mixed
  strategy zero and score the editor masks (the target's in a self batch, the reference's
  in a cross batch), crop the lips from the landmark mask, and use the stored latents of
  the frames masked with the same editor mask (no VAE encode); with the blanked cross
  reference, a cross batch's reference is its input and the reference's latent the stored
  latent of that input, and its loss targets are unchanged
- the base config keeps the appearance cross targets; the variant 2 arm's command line sets
  shape; build_trainer gives them to fresh and resumed runs, and refuses shape with
  self_recon, mixed at 0 or 1, the visible reference or without the EMA, and unknown ones
- with either editor mask, a default mixed step gives the incumbent criterion's losses on
  the same output, and again under its kind's prefix; a shape cross step reads A's landmark
  crop in the hole of B's editor mask
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG
from flash_lips.scripts.data.crop import Crop
from flash_lips.scripts.models.editor_mask import (
    EDITOR_MASK_FIXED,
    EDITOR_MASK_KINDS,
    EDITOR_MASK_LANDMARKS,
    LANDMARK_EDITOR_MASK,
    EditorMask,
)
from flash_lips.scripts.preprocessing.precompute_latents import precompute_latents
from flash_lips.scripts.tests.test_editor_mask import _region_file, _tiny_vae
from flash_lips.scripts.tests.test_precompute_latents import _MirrorBlindEncoder
from flash_lips.scripts.tools.make_synthetic_character import make_character
from flash_lips.scripts.training import stage1_trainer, train_stage1
from flash_lips.scripts.training.losses import VisualEditorLoss
from flash_lips.scripts.training.stage1_trainer import Stage1Trainer
from flash_lips.scripts.training.train_config import dump_config, load_config, parse_args_and_load
from flash_lips.scripts.training.training_strategy import (
    ALTERNATING_CROSS_FRACTION,
    CROSS_REFERENCE_BLANKED,
    CROSS_REFERENCE_VISIBLE,
    CROSS_TARGETS_APPEARANCE,
    CROSS_TARGETS_SHAPE,
    MixedStrategy,
    SelfReconStrategy,
    create_strategy,
)

NAME = "synth"
FRAMES = 40
CPU = torch.device("cpu")


# --------------------------------------------------------------------------- the config

class TestConfig:

    def test_the_base_config_keeps_self_recon_without_a_cross_fraction(self):
        cfg = load_config()
        assert cfg.training.strategy == "self_recon"
        assert cfg.training.cross_fraction is None
        assert isinstance(create_strategy(cfg.training.strategy, cross_fraction=cfg.training.cross_fraction),
                          SelfReconStrategy)

    @pytest.mark.parametrize("value,expected", [("0", 0.0), ("0.25", 0.25), ("0.75", 0.75), ("1", 1.0)])
    def test_a_command_line_sets_the_mixed_strategy(self, value, expected):
        cfg = parse_args_and_load([
            "--config", "l40s", "run.character=x", "training.strategy=mixed",
            f"training.cross_fraction={value}",
        ])
        strategy = create_strategy(
            cfg.training.strategy, cross_fraction=cfg.training.cross_fraction,
            sigma_max=cfg.training.ref_corrupt_sigma_max,
            corrupt_probability=cfg.training.ref_corrupt_probability,
        )
        assert isinstance(strategy, MixedStrategy)
        assert strategy.cross_fraction == expected

    def test_the_base_config_keeps_the_visible_cross_reference(self):
        assert load_config().training.cross_reference == CROSS_REFERENCE_VISIBLE

    def test_the_base_config_keeps_the_appearance_cross_targets(self):
        assert load_config().training.cross_targets == CROSS_TARGETS_APPEARANCE

    def test_a_command_line_sets_the_shape_cross_targets(self):
        """The arm of EX-19's variant 2."""
        cfg = parse_args_and_load([
            "--config", "l40s", "run.character=x", "training.strategy=mixed", "training.cross_fraction=0.5",
            f"training.cross_reference={CROSS_REFERENCE_BLANKED}", f"training.cross_targets={CROSS_TARGETS_SHAPE}",
            "training.editor_mask=fixed",
        ])
        assert f"cross_targets: {CROSS_TARGETS_SHAPE}" in dump_config(cfg)
        assert cfg.performance.ema
        strategy = create_strategy(
            cfg.training.strategy, cross_fraction=cfg.training.cross_fraction,
            cross_reference=cfg.training.cross_reference, cross_targets=cfg.training.cross_targets,
        )
        assert strategy.cross_fraction == 0.5 and strategy.needs_shape_judge
        assert strategy.cross_strategy.targets == CROSS_TARGETS_SHAPE

    @pytest.mark.parametrize("value,expected", [("1", 1.0), ("0.5", 0.5)])
    def test_a_command_line_sets_the_blanked_cross_reference(self, value, expected):
        """The arms of EX-19's variant 1."""
        cfg = parse_args_and_load([
            "--config", "l40s", "run.character=x", "training.strategy=mixed",
            f"training.cross_fraction={value}", f"training.cross_reference={CROSS_REFERENCE_BLANKED}",
            "training.editor_mask=fixed",
        ])
        assert f"cross_reference: {CROSS_REFERENCE_BLANKED}" in dump_config(cfg)
        strategy = create_strategy(
            cfg.training.strategy, cross_fraction=cfg.training.cross_fraction,
            cross_reference=cfg.training.cross_reference,
        )
        assert strategy.cross_fraction == expected
        assert strategy.cross_strategy.reference == CROSS_REFERENCE_BLANKED


@pytest.fixture
def small_models(monkeypatch):
    """build_trainer and Stage1Trainer.from_checkpoints build small editors (a tiny VAE in
    place of SDXL's) and a loss without the pretrained VGG and FaceNet."""
    from flash_lips.scripts.models import visual_editor as visual_editor_module

    monkeypatch.setattr(visual_editor_module.AutoencoderKL, "from_pretrained", lambda *a, **k: _tiny_vae())

    def small_editor(z_lips_dim, use_gradient_checkpointing, editor_mask, input_size):
        return visual_editor_module.VisualEditor(
            z_lips_dim=z_lips_dim, vae=_tiny_vae(), unet_base_channels=32, unet_channel_mults=(1, 2),
            use_gradient_checkpointing=use_gradient_checkpointing, editor_mask=editor_mask, input_size=input_size,
        )

    def small_loss(**kwargs):
        return VisualEditorLoss(use_vgg=False, use_vggface=False)

    monkeypatch.setattr(train_stage1, "VisualEditor", small_editor)
    monkeypatch.setattr(train_stage1, "VisualEditorLoss", small_loss)
    monkeypatch.setattr(stage1_trainer, "VisualEditorLoss", small_loss)


def _cfg(*overrides):
    return load_config(overrides=["run.character=x", "performance.amp=false", *overrides])


def _build(cfg, output_dir):
    trainer, start_epoch = train_stage1.build_trainer(
        cfg, CPU, output_dir, output_dir / "logs", editor_mask=LANDMARK_EDITOR_MASK,
        crop=Crop.placed(PIPELINE_CONFIG.DEFAULT_FACE_ALIGNMENT, PIPELINE_CONFIG.DEFAULT_FACE_SIZE),
    )
    trainer.writer.close()
    return trainer, start_epoch


class TestBuildTrainer:

    def test_a_fresh_run_gets_the_mixed_strategy(self, tmp_path, small_models):
        cfg = _cfg("training.strategy=mixed", "training.cross_fraction=0.25")
        trainer, start_epoch = _build(cfg, tmp_path)
        assert start_epoch == 0
        assert isinstance(trainer.strategy, MixedStrategy)
        assert trainer.strategy.cross_fraction == 0.25
        assert trainer.strategy.self_strategy.sigma_max == cfg.training.ref_corrupt_sigma_max

    @pytest.mark.parametrize("explicit", [False, True])
    def test_a_resumed_run_gets_the_mixed_strategy(self, tmp_path, small_models, explicit):
        cfg = _cfg("training.strategy=mixed", "training.cross_fraction=0.75")
        trainer, _ = _build(cfg, tmp_path)
        trainer.save_checkpoint(0, None)
        resume = [f"run.resume={(tmp_path / 'visual_editor_latest_epoch000.pt').as_posix()}"] if explicit else []
        resumed, start_epoch = _build(_cfg("training.strategy=mixed", "training.cross_fraction=0.75", *resume),
                                      tmp_path)
        assert start_epoch == 1
        assert isinstance(resumed.strategy, MixedStrategy)
        assert resumed.strategy.cross_fraction == 0.75

    def test_alternating_is_mixed_at_one_half(self, tmp_path, small_models):
        trainer, _ = _build(_cfg("training.strategy=alternating"), tmp_path)
        assert isinstance(trainer.strategy, MixedStrategy)
        assert trainer.strategy.cross_fraction == ALTERNATING_CROSS_FRACTION

    @pytest.mark.parametrize("overrides", [
        ["training.strategy=mixed"],
        ["training.strategy=self_recon", "training.cross_fraction=0.5"],
        ["training.strategy=alternating", "training.cross_fraction=0.5"],
        ["training.strategy=mixed", "training.cross_fraction=1.5"],
    ])
    def test_a_strategy_and_fraction_that_do_not_go_together_are_refused(self, tmp_path, small_models, overrides):
        with pytest.raises(ValueError, match="cross_fraction"):
            _build(_cfg(*overrides), tmp_path)

    def test_a_fresh_run_gets_the_cross_reference(self, tmp_path, small_models):
        trainer, _ = _build(_cfg("training.strategy=mixed", "training.cross_fraction=1",
                                 f"training.cross_reference={CROSS_REFERENCE_BLANKED}"), tmp_path)
        assert trainer.strategy.cross_strategy.reference == CROSS_REFERENCE_BLANKED
        default, _ = _build(_cfg("training.strategy=alternating"), tmp_path / "default")
        assert default.strategy.cross_strategy.reference == CROSS_REFERENCE_VISIBLE

    @pytest.mark.parametrize("explicit", [False, True])
    def test_a_resumed_run_gets_the_cross_reference(self, tmp_path, small_models, explicit):
        overrides = ["training.strategy=mixed", "training.cross_fraction=0.5",
                     f"training.cross_reference={CROSS_REFERENCE_BLANKED}"]
        trainer, _ = _build(_cfg(*overrides), tmp_path)
        trainer.save_checkpoint(0, None)
        resume = [f"run.resume={(tmp_path / 'visual_editor_latest_epoch000.pt').as_posix()}"] if explicit else []
        resumed, start_epoch = _build(_cfg(*overrides, *resume), tmp_path)
        assert start_epoch == 1
        assert resumed.strategy.cross_fraction == 0.5
        assert resumed.strategy.cross_strategy.reference == CROSS_REFERENCE_BLANKED

    @pytest.mark.parametrize("overrides", [
        ["training.strategy=self_recon", f"training.cross_reference={CROSS_REFERENCE_BLANKED}"],
        ["training.strategy=mixed", "training.cross_fraction=0", f"training.cross_reference={CROSS_REFERENCE_BLANKED}"],
        ["training.strategy=mixed", "training.cross_fraction=1", "training.cross_reference=masked"],
        ["training.strategy=alternating", "training.cross_reference=null"],
    ])
    def test_a_cross_reference_without_cross_batches_or_unknown_is_refused(self, tmp_path, small_models, overrides):
        with pytest.raises(ValueError, match="cross_reference"):
            _build(_cfg(*overrides), tmp_path)

    SHAPE = [f"training.cross_reference={CROSS_REFERENCE_BLANKED}", f"training.cross_targets={CROSS_TARGETS_SHAPE}"]

    def test_a_fresh_run_gets_the_cross_targets(self, tmp_path, small_models):
        trainer, _ = _build(_cfg("training.strategy=mixed", "training.cross_fraction=0.5", *self.SHAPE), tmp_path)
        assert trainer.strategy.cross_strategy.targets == CROSS_TARGETS_SHAPE and trainer.needs_shape_judge
        default, _ = _build(_cfg("training.strategy=alternating"), tmp_path / "default")
        assert default.strategy.cross_strategy.targets == CROSS_TARGETS_APPEARANCE and not default.needs_shape_judge

    @pytest.mark.parametrize("explicit", [False, True])
    def test_a_resumed_run_gets_the_cross_targets(self, tmp_path, small_models, explicit):
        overrides = ["training.strategy=mixed", "training.cross_fraction=0.5", *self.SHAPE]
        trainer, _ = _build(_cfg(*overrides), tmp_path)
        trainer.save_checkpoint(0, None)
        resume = [f"run.resume={(tmp_path / 'visual_editor_latest_epoch000.pt').as_posix()}"] if explicit else []
        resumed, start_epoch = _build(_cfg(*overrides, *resume), tmp_path)
        assert start_epoch == 1
        assert resumed.strategy.cross_strategy.targets == CROSS_TARGETS_SHAPE

    @pytest.mark.parametrize("overrides,match", [
        (["training.strategy=self_recon", f"training.cross_targets={CROSS_TARGETS_SHAPE}"], "cross_targets"),
        (["training.strategy=mixed", "training.cross_fraction=0", *SHAPE], "cross_targets"),
        (["training.strategy=mixed", "training.cross_fraction=1", *SHAPE], "cross_targets"),
        (["training.strategy=alternating", f"training.cross_targets={CROSS_TARGETS_SHAPE}"], "cross_targets"),
        (["training.strategy=mixed", "training.cross_fraction=0.5", f"training.cross_reference={CROSS_REFERENCE_BLANKED}",
          "training.cross_targets=pixels"], "cross_targets"),
        (["training.strategy=mixed", "training.cross_fraction=0.5", *SHAPE, "performance.ema=false"], "performance.ema"),
    ])
    def test_shape_targets_where_they_cannot_apply_are_refused(self, tmp_path, small_models, overrides, match):
        with pytest.raises(ValueError, match=match):
            _build(_cfg(*overrides), tmp_path)


# --------------------------------------------------------------------------- editor masks

class _StandInEditor(torch.nn.Module):
    """The visual editor's calls: records its inputs and its encodes."""

    def __init__(self):
        super().__init__()
        self.calls, self.encodes = [], 0

    def encode(self, images, deterministic=True):
        self.encodes += 1
        return _MirrorBlindEncoder().encode(images)

    def forward(self, masked, reference, z_lips, ref_mouth_mask=None, z_masked=None, z_ref=None,
                return_latent=False):
        from flash_lips.scripts.models.visual_editor import VisualEditorOutput

        self.calls.append(dict(masked=masked, reference=reference, z_masked=z_masked, z_ref=z_ref))
        return VisualEditorOutput(image=masked, z_out=z_masked)


@pytest.fixture
def mirror_blind_vae(monkeypatch):
    monkeypatch.setattr("flash_lips.scripts.models.VisualEditor", _MirrorBlindEncoder)
    return _MirrorBlindEncoder()


def _batch(tmp_path, kind):
    """A training batch of the synthetic character with the editor mask `kind`, as the
    trainer hands it to the strategy, and the dataset's editor mask."""
    from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

    make_character(tmp_path, NAME, frames=FRAMES)
    precompute_latents(NAME, tmp_path, device=CPU, editor_mask=kind)
    dataset = VisualEditorDataset(NAME, tmp_path, split="train", editor_mask=kind)
    batch = default_collate([dataset[i] for i in range(4)])
    return Stage1Trainer._batch_to_device(SimpleNamespace(device=CPU), batch), dataset.editor_mask


@pytest.mark.parametrize("kind", EDITOR_MASK_KINDS)
def test_a_mixed_step_uses_the_editor_masks(tmp_path, mirror_blind_vae, kind):
    inputs, editor_mask = _batch(tmp_path, kind)
    if kind == EDITOR_MASK_FIXED:
        region = torch.from_numpy(np.load(_region_file(tmp_path / NAME)).astype(np.float32))
        assert editor_mask == EditorMask.fixed(region.numpy().astype(bool))
        assert all(torch.equal(m[0], region) for m in inputs["ref_editor_mask"])
        assert not torch.equal(inputs["ref_editor_mask"], inputs["ref_mask"])
    else:
        assert kind == EDITOR_MASK_LANDMARKS
        assert torch.equal(inputs["ref_editor_mask"], inputs["ref_mask"])
    stored = lambda images: mirror_blind_vae.encode(images).half().float()  # the fp16 files

    strategy = MixedStrategy(ALTERNATING_CROSS_FRACTION, sigma_max=0.0)
    strategy.self_strategy.color_jitter = strategy.cross_strategy.color_jitter = None
    assert [strategy.is_cross_batch(batch_idx, 0) for batch_idx in (0, 1)] == [False, True]
    for batch_idx in (0, 1):
        encoder, editor, criterion = MagicMock(return_value=torch.zeros(4, 4)), _StandInEditor(), MagicMock()
        strategy.compute_losses(batch_idx=batch_idx, epoch=0, lips_encoder=encoder, visual_editor=editor,
                                criterion=criterion, device=CPU, **inputs)
        (call,) = editor.calls
        assert editor.encodes == 0  # the stored latents
        assert encoder.call_args.args[2] is inputs["gt_mask"]  # the lips encoder's landmark crop
        if batch_idx == 0:  # self-reconstruction: the target's editor mask
            criterion.compute_cross_recon_losses.assert_not_called()
            assert torch.equal(call["masked"], inputs["gt_frame"] * (1.0 - inputs["gt_editor_mask"]))
            assert call["z_masked"] is inputs["z_gt_masked"]
            torch.testing.assert_close(call["z_masked"], stored(call["masked"]))
            assert criterion.call_args.args[4] is inputs["gt_editor_mask"]
        else:  # cross-reconstruction: the reference's editor mask
            criterion.assert_not_called()
            assert torch.equal(call["masked"], inputs["ref_frame"] * (1.0 - inputs["ref_editor_mask"]))
            assert call["z_masked"] is inputs["z_cross_input"]
            torch.testing.assert_close(call["z_masked"], stored(call["masked"]))
            assert call["reference"] is inputs["ref_frame"]
            assert call["z_ref"] is inputs["z_ref"]
            assert criterion.compute_cross_recon_losses.call_args.kwargs["mouth_mask"] is inputs["ref_editor_mask"]


@pytest.mark.parametrize("kind", EDITOR_MASK_KINDS)
def test_a_blanked_cross_step_takes_its_input_as_the_reference(tmp_path, mirror_blind_vae, kind):
    """The reference is the reference frame with its editor mask zeroed, and its latent the
    stored latent of that image (no VAE encode); the loss targets are those of visible."""
    inputs, _ = _batch(tmp_path, kind)
    stored = lambda images: mirror_blind_vae.encode(images).half().float()  # the fp16 files

    strategy = MixedStrategy(1.0, cross_reference=CROSS_REFERENCE_BLANKED)
    strategy.cross_strategy.color_jitter = None
    encoder, editor, criterion = MagicMock(return_value=torch.zeros(4, 4)), _StandInEditor(), MagicMock()
    strategy.compute_losses(batch_idx=0, epoch=0, lips_encoder=encoder, visual_editor=editor,
                            criterion=criterion, device=CPU, **inputs)
    (call,) = editor.calls
    assert editor.encodes == 0
    blanked = inputs["ref_frame"] * (1.0 - inputs["ref_editor_mask"])
    assert torch.equal(call["masked"], blanked) and torch.equal(call["reference"], blanked)
    assert call["z_ref"] is inputs["z_cross_input"] and call["z_masked"] is inputs["z_cross_input"]
    torch.testing.assert_close(call["z_ref"], stored(call["reference"]))

    targets = criterion.compute_cross_recon_losses.call_args.kwargs
    assert targets["identity_source"] is inputs["ref_frame"]
    assert targets["z_identity_source"] is inputs["z_ref"]
    assert targets["mouth_source"] is inputs["gt_frame"]
    assert targets["z_mouth_source"] is inputs["z_gt"]
    assert targets["mouth_mask"] is inputs["ref_editor_mask"]


@pytest.mark.parametrize("kind", EDITOR_MASK_KINDS)
def test_a_default_step_gives_the_incumbent_losses(tmp_path, mirror_blind_vae, kind):
    """With the default targets, a mixed step's losses are those of the incumbent's
    criterion calls on the same output: compute_cross_recon_losses with A in the hole and B
    elsewhere on a cross batch, the criterion on the target on a self batch; and each again
    under its kind's prefix."""
    inputs, _ = _batch(tmp_path, kind)
    criterion = VisualEditorLoss(use_vgg=False, use_vggface=False)
    strategy = MixedStrategy(ALTERNATING_CROSS_FRACTION, sigma_max=0.0)
    strategy.self_strategy.color_jitter = strategy.cross_strategy.color_jitter = None
    for batch_idx, kind_name in ((0, "self"), (1, "cross")):
        losses = strategy.compute_losses(batch_idx=batch_idx, epoch=0, lips_encoder=MagicMock(return_value=torch.zeros(4, 4)),
                                         visual_editor=_StandInEditor(), criterion=criterion, device=CPU, **inputs)
        if kind_name == "cross":
            masked = inputs["ref_frame"] * (1.0 - inputs["ref_editor_mask"])
            expected = criterion.compute_cross_recon_losses(
                pred=masked, z_pred=inputs["z_cross_input"], mouth_source=inputs["gt_frame"],
                z_mouth_source=inputs["z_gt"], identity_source=inputs["ref_frame"], z_identity_source=inputs["z_ref"],
                mouth_mask=inputs["ref_editor_mask"], lips_mask=inputs["lips_mask"],
            )
        else:
            expected = criterion(inputs["gt_frame_masked"], inputs["gt_frame"], inputs["z_gt_masked"], inputs["z_gt"],
                                 inputs["gt_editor_mask"], inputs["lips_mask"])
        assert set(losses) == set(expected) | {f"{kind_name}_{key}" for key in expected}
        for key, value in expected.items():
            assert torch.equal(losses[key], value) and torch.equal(losses[f"{kind_name}_{key}"], value), key


@pytest.mark.parametrize("kind", EDITOR_MASK_KINDS)
def test_a_shape_cross_step_reads_a_in_the_hole_of_b(tmp_path, mirror_blind_vae, kind):
    """With the shape targets, a cross step on the dataset's batch: the shape losses get the
    reference's editor mask as the hole, the target's landmark mask as the judge's crop and
    the judge passed; the shape term is read, and the in-hole appearance terms are 0."""
    from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder

    inputs, _ = _batch(tmp_path, kind)
    criterion = VisualEditorLoss(use_vgg=False, use_vggface=False)
    criterion.compute_cross_shape_losses = MagicMock(wraps=criterion.compute_cross_shape_losses)
    torch.manual_seed(0)
    judge = FlashLipsEncoder().eval().requires_grad_(False)
    strategy = MixedStrategy(ALTERNATING_CROSS_FRACTION, cross_reference=CROSS_REFERENCE_BLANKED,
                             cross_targets=CROSS_TARGETS_SHAPE)
    strategy.cross_strategy.color_jitter = None
    assert strategy.is_cross_batch(1, 0)
    losses = strategy.compute_losses(batch_idx=1, epoch=0, lips_encoder=MagicMock(return_value=torch.zeros(4, 4)),
                                     visual_editor=_StandInEditor(), criterion=criterion, device=CPU,
                                     shape_judge=judge, **inputs)
    call = criterion.compute_cross_shape_losses.call_args.kwargs
    assert call["mouth_mask"] is inputs["ref_editor_mask"]
    assert call["mouth_source_mask"] is inputs["gt_mask"]
    assert call["judge"] is judge
    assert losses["cross_lips_shape"] > 0 and torch.isfinite(losses["total"])
    assert losses["l1_pixel_masked"] == 0 and losses["l1_pixel_lips"] == 0 and losses["l1_latent_masked"] == 0
