"""
The mixed strategy (training_strategy.MixedStrategy) in a Stage 1 run: its config key
training.cross_fraction through train_stage1.build_trainer, and its steps on the dataset's
batches with either editor mask.

Covers:
- the base config keeps self_recon and no cross fraction; a command line sets the strategy
  and the fraction, and create_strategy builds the mixed strategy from them
- build_trainer gives the trainer the mixed strategy at training.cross_fraction, when it
  builds fresh models, when it resumes from the latest checkpoint and from run.resume
- build_trainer refuses mixed without a cross fraction, and a cross fraction with
  self_recon or alternating
- with the landmark and the fixed editor mask, a self batch and a cross batch of the mixed
  strategy zero and score the editor masks (the target's in a self batch, the reference's
  in a cross batch), crop the lips from the landmark mask, and use the stored latents of
  the frames masked with the same editor mask (no VAE encode)
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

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
from flash_lips.scripts.training.train_config import load_config, parse_args_and_load
from flash_lips.scripts.training.training_strategy import (
    ALTERNATING_CROSS_FRACTION,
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


@pytest.fixture
def small_models(monkeypatch):
    """build_trainer and Stage1Trainer.from_checkpoints build small editors (a tiny VAE in
    place of SDXL's) and a loss without the pretrained VGG and FaceNet."""
    from flash_lips.scripts.models import visual_editor as visual_editor_module

    monkeypatch.setattr(visual_editor_module.AutoencoderKL, "from_pretrained", lambda *a, **k: _tiny_vae())

    def small_editor(z_lips_dim, use_gradient_checkpointing, editor_mask):
        return visual_editor_module.VisualEditor(
            z_lips_dim=z_lips_dim, vae=_tiny_vae(), unet_base_channels=32, unet_channel_mults=(1, 2),
            use_gradient_checkpointing=use_gradient_checkpointing, editor_mask=editor_mask,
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
            assert criterion.compute_cross_recon_losses.call_args.kwargs["mouth_mask"] is inputs["ref_editor_mask"]
