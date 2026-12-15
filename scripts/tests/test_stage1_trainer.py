"""
Stage 1 trainer: buffered loss logging, the EMA models, DistributedDataParallel on the CPU
(gloo), and the dataset's stored latents and flip.

Covers:
- losses read back every log_interval micro-batches reach TensorBoard at the same steps and
  with the same values as a read-back on every micro-batch, with one read-back per interval
- the EMA models copy the live BatchNorm statistics, fail on a name they lack, match the live
  models at decay 0, are validated themselves and saved as *_ema_best by their own loss
- validation runs every val_every_n_epochs epochs and on the last one; the best and EMA-best
  checkpoints are chosen among the validated epochs, and the periodic checkpoints are kept
- VisualEditorDataset returns the stored latents of the images of each sample (the flipped
  files for a flipped sample) and swaps the left/right blendshapes on a flip
- validation is fixed: the val split is not flipped and keeps one reference per frame, the
  strategies validate without their random augmentations, and two validation passes give
  the same losses whatever the number of workers or the rank
- the mixed strategy validates both kinds on every batch and gives the same validation
  losses whatever its cross fraction; a cross fraction cannot be set on a built strategy
- the trainer builds the mixed strategy with its cross reference, whose blanked form changes
  the cross half of validation alone; a cross reference cannot be set on a built strategy
- a mixed training batch is logged under its kind too (train/self_*, train/cross_*), and
  the epoch averages each key over the batches that have it
- the trainer builds the mixed strategy with its cross targets; shape targets get the EMA
  lips encoder as their judge in training and in both validations (other strategies get
  none), need the EMA, and cannot be set on a built strategy; on the synthetic character
  they change the cross half of validation alone, and an epoch never trains the judge
- every DataLoader worker (and rank) draws its own references and flips, reproducibly
- a run stopped and resumed follows the learning-rate schedule of an uninterrupted run
- two gloo ranks with batch b train to the parameters (and EMA, and logged losses) of one
  process with batch 2b at the same gradient accumulation; every rank reads the global loss
- only rank 0 keeps the EMA models, a TensorBoard writer, validates and saves; the saved
  modules are the plain modules, not their DDP wrappers; the sampler gets each epoch
- with a shape judge, every rank keeps the EMA lips encoder (identical across the ranks,
  frozen) and judges with it; rank 0 alone keeps the EMA editor

The models are tiny stand-ins for the lips encoder and the visual editor (same call
signatures), so the trainer's loop runs in a fraction of a second on the CPU.
"""

import copy
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, default_collate
from torch.utils.data.distributed import DistributedSampler

from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG
from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG, VISUAL_EDITOR_CONFIG
from flash_lips.scripts.training import stage1_trainer
from flash_lips.scripts.training.stage1_trainer import Stage1Trainer
from flash_lips.scripts.training.training_strategy import (
    ALTERNATING_CROSS_FRACTION,
    CROSS_REFERENCE_BLANKED,
    CROSS_REFERENCE_VISIBLE,
    CROSS_REFERENCES,
    CROSS_TARGETS,
    CROSS_TARGETS_APPEARANCE,
    CROSS_TARGETS_SHAPE,
    MixedStrategy,
    TrainingStrategy,
)

M = FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM
BS = FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM
IMAGE = 16  # side of the tiny frames
# The latents' side of the synthetic character's crops (the default crop)
LATENT_SIDE = PIPELINE_CONFIG.DEFAULT_FACE_SIZE // VISUAL_EDITOR_CONFIG.VAE_DOWNSAMPLING


# ---------------------------------------------------------------------------
# Tiny stand-ins
# ---------------------------------------------------------------------------

class _TinyLipsEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Linear(BS, M)

    def forward(self, blendshapes, frames, mask):
        return self.mlp(blendshapes)


class _TinyEditor(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 3, padding=1)
        self.lips = nn.Linear(M, 3)

    def encode(self, images, deterministic=True):
        return images[:, :, ::4, ::4]

    def forward(self, reference, z_lips):
        return self.conv(reference) + self.lips(z_lips)[:, :, None, None]


class _TinyStrategy(TrainingStrategy):
    """Per-sample losses averaged over the batch, as the real losses are."""

    def compute_losses(self, batch_idx, epoch, lips_encoder, visual_editor, criterion, device,
                       gt_frame, ref_frame, blendshapes, **unused):
        pred = visual_editor(ref_frame, lips_encoder(blendshapes, gt_frame, torch.ones_like(gt_frame[:, :1])))
        l1 = (pred - gt_frame).abs().mean()
        l2 = ((pred - gt_frame) ** 2).mean()
        return {"total": l1 + l2, "l1_pixel_masked": l1, "l2": l2}

    def get_description(self):
        return "tiny"


class _Frames(Dataset):
    def __init__(self, n):
        g = torch.Generator().manual_seed(1)
        self.target = torch.rand(n, 3, IMAGE, IMAGE, generator=g)
        self.reference = torch.rand(n, 3, IMAGE, IMAGE, generator=g)
        self.blendshapes = torch.rand(n, BS, generator=g)

    def __len__(self):
        return len(self.target)

    def __getitem__(self, i):
        return {"target": self.target[i], "reference": self.reference[i], "blendshapes": self.blendshapes[i]}


class _Recorder:
    """Stands in for the SummaryWriter: keeps every scalar."""

    def __init__(self):
        self.scalars = {}

    def add_scalar(self, tag, value, step):
        self.scalars.setdefault(tag, {})[step] = value

    def close(self):
        pass


def _trainer(tmp_path, log_interval=1, accumulation=2, val_every_n_epochs=1):
    torch.manual_seed(0)
    lips_encoder, visual_editor = _TinyLipsEncoder(), _TinyEditor()
    optimizer = torch.optim.AdamW(list(lips_encoder.parameters()) + list(visual_editor.parameters()), lr=1e-2)
    trainer = Stage1Trainer(
        lips_encoder, visual_editor, criterion=nn.Identity(), optimizer=optimizer,
        device=torch.device("cpu"), output_dir=tmp_path, training_strategy=_TinyStrategy(),
        gradient_accumulation_steps=accumulation, use_amp=False, use_ema=True, total_epochs=2,
        log_interval=log_interval, val_every_n_epochs=val_every_n_epochs,
    )
    if trainer.writer is not None:
        trainer.writer.close()
        trainer.writer = _Recorder()
    return trainer


def _params(trainer):
    return {
        "lips": {k: v.detach().clone() for k, v in trainer.lips_encoder.state_dict().items()},
        "editor": {k: v.detach().clone() for k, v in trainer.visual_editor.state_dict().items()},
    }


# ---------------------------------------------------------------------------
# Buffered loss logging
# ---------------------------------------------------------------------------

class TestBufferedLossLogging:

    def _epoch(self, tmp_path, log_interval):
        trainer = _trainer(tmp_path / f"i{log_interval}", log_interval=log_interval)
        reads = []
        read_losses = trainer._read_losses
        trainer._read_losses = lambda pending: reads.append(len(pending)) or read_losses(pending)
        loader = DataLoader(_Frames(14), batch_size=2)
        averages = trainer.train_epoch(loader)
        return trainer, averages, reads

    def test_same_scalars_as_reading_every_step(self, tmp_path):
        every, every_avg, _ = self._epoch(tmp_path, 1)
        buffered, buffered_avg, _ = self._epoch(tmp_path, 3)
        train_tags = {t for t in every.writer.scalars if t.startswith("train/")}
        assert train_tags == {"train/total", "train/l1_pixel_masked", "train/l2"}
        for tag in train_tags:
            assert every.writer.scalars[tag] == buffered.writer.scalars[tag]
        assert sorted(every.writer.scalars["train/total"]) == list(range(7))
        assert every_avg == buffered_avg
        for a, b in zip(_params(every)["editor"].values(), _params(buffered)["editor"].values()):
            assert torch.equal(a, b)

    def test_one_read_back_per_interval(self, tmp_path):
        _, _, reads = self._epoch(tmp_path, 3)
        assert reads == [3, 3, 1]

    def test_throughput_is_logged_per_read_back(self, tmp_path):
        trainer, _, _ = self._epoch(tmp_path, 3)
        assert sorted(trainer.writer.scalars["perf/samples_per_s"]) == [2, 5, 6]

    def test_interval_must_be_positive(self, tmp_path):
        with pytest.raises(ValueError, match="log_interval"):
            _trainer(tmp_path, log_interval=0)


# ---------------------------------------------------------------------------
# EMA models
# ---------------------------------------------------------------------------

def _ema_trainer(tmp_path, ema_decay=0.999):
    """A trainer whose lips encoder is the real FlashLipsEncoder (its mouth CNN has BatchNorm)."""
    from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder

    torch.manual_seed(0)
    lips_encoder, visual_editor = FlashLipsEncoder(), _TinyEditor()
    optimizer = torch.optim.AdamW(list(lips_encoder.parameters()) + list(visual_editor.parameters()), lr=1e-2)
    trainer = Stage1Trainer(
        lips_encoder, visual_editor, criterion=nn.Identity(), optimizer=optimizer,
        device=torch.device("cpu"), output_dir=tmp_path, training_strategy=_TinyStrategy(),
        gradient_accumulation_steps=1, use_amp=False, use_ema=True, ema_decay=ema_decay, total_epochs=2,
    )
    trainer.writer.close()
    trainer.writer = _Recorder()
    return trainer


def _record_saves_with_epoch(saves):
    def save(model, optimizer, epoch, output_dir, filename, extra_state=None):
        saves.append((epoch, filename, extra_state))
    return save


class TestEma:

    def test_batchnorm_statistics_follow_the_live_encoder(self, tmp_path):
        trainer = _ema_trainer(tmp_path)
        trainer.train_epoch(DataLoader(_Frames(8), batch_size=2))
        live = dict(trainer.lips_encoder.named_buffers())
        ema = dict(trainer.ema_lips_encoder.named_buffers())
        assert ema.keys() == live.keys() and any(k.endswith("running_var") for k in live)
        for name, buffer in live.items():
            assert torch.equal(ema[name], buffer), name
        counts = [v.item() for k, v in ema.items() if k.endswith("num_batches_tracked")]
        assert counts and all(count > 0 for count in counts)
        variances = [v for k, v in ema.items() if k.endswith("running_var")]
        assert not all(torch.equal(v, torch.ones_like(v)) for v in variances)

    def test_a_buffer_missing_in_the_ema_model_raises(self, tmp_path):
        trainer = _ema_trainer(tmp_path)
        trainer.lips_encoder.register_buffer("extra_statistic", torch.zeros(1))
        with pytest.raises(KeyError, match="extra_statistic"):
            trainer._update_ema()

    def test_a_parameter_missing_in_the_ema_model_raises(self, tmp_path):
        trainer = _ema_trainer(tmp_path)
        trainer.visual_editor.extra = nn.Linear(1, 1)
        with pytest.raises(KeyError, match="extra.weight"):
            trainer._update_ema()

    def test_decay_zero_gives_the_live_z_lips(self, tmp_path):
        trainer = _ema_trainer(tmp_path, ema_decay=0.0)
        trainer.train_epoch(DataLoader(_Frames(8), batch_size=2))
        trainer.lips_encoder.eval()
        frames = _Frames(4)
        mask = torch.ones(4, 1, IMAGE, IMAGE)
        with torch.no_grad():
            live = trainer.lips_encoder(frames.blendshapes, frames.target, mask)
            ema = trainer.ema_lips_encoder(frames.blendshapes, frames.target, mask)
        assert torch.equal(ema, live)

    def test_the_ema_models_are_validated_themselves(self, tmp_path):
        trainer = _ema_trainer(tmp_path)
        loader = DataLoader(_Frames(8), batch_size=2)
        trainer.train_epoch(loader)
        live, ema = trainer.validate(loader), trainer.validate_ema(loader)
        assert ema["total"] != live["total"]
        assert trainer.writer.scalars["val_ema/total"][0] == ema["total"]
        assert trainer.writer.scalars["val/total"][0] == live["total"]

    def test_ema_best_is_chosen_by_the_ema_validation_loss(self, tmp_path):
        trainer = _ema_trainer(tmp_path)
        live_totals, ema_totals = iter([1.0, 0.5, 0.7]), iter([1.0, 2.0, 0.9])
        trainer.train_epoch = lambda loader: {"total": 0.0, "l1_pixel_masked": 0.0}
        trainer.validate = lambda loader: {"total": next(live_totals), "l1_pixel_masked": 0.0}
        trainer.validate_ema = lambda loader: {"total": next(ema_totals)}
        saves = []
        savers = stage1_trainer.save_flashlips_encoder, stage1_trainer.save_visual_editor
        stage1_trainer.save_flashlips_encoder = _record_saves_with_epoch(saves)
        stage1_trainer.save_visual_editor = _record_saves_with_epoch(saves)
        try:
            trainer.train(None, None, epochs=3)
        finally:
            stage1_trainer.save_flashlips_encoder, stage1_trainer.save_visual_editor = savers
        best = [(epoch, name) for epoch, name, _ in saves if name.endswith("_best.pt")]
        assert best == [
            (0, "lips_encoder_best.pt"), (0, "visual_editor_best.pt"),
            (0, "lips_encoder_ema_best.pt"), (0, "visual_editor_ema_best.pt"),
            (1, "lips_encoder_best.pt"), (1, "visual_editor_best.pt"),
            (2, "lips_encoder_ema_best.pt"), (2, "visual_editor_ema_best.pt"),
        ]
        ema_best_state = [state for epoch, name, state in saves if (epoch, name) == (2, "lips_encoder_ema_best.pt")][0]
        assert ema_best_state["val_losses"]["total"] == 0.9 and ema_best_state["best_ema_val_loss"] == 0.9
        assert (trainer.best_val_loss, trainer.best_ema_val_loss) == (0.5, 0.9)


# ---------------------------------------------------------------------------
# Validation every N epochs
# ---------------------------------------------------------------------------

class TestValidateEveryN:
    """train() with stubbed epochs, validations and saves: which epochs are validated, which
    are chosen as best, and which are saved."""

    def _run(self, tmp_path, monkeypatch, n, epochs, live_totals, ema_totals=None):
        """Run train(); the validation losses are taken in order from live_totals (and
        ema_totals). Returns the trainer, the validated epochs (live, EMA) and the saves."""
        trainer = _trainer(tmp_path, val_every_n_epochs=n)
        live_totals = iter(live_totals)
        ema_totals = iter(ema_totals if ema_totals is not None else [])
        validated, ema_validated = [], []

        def validate(loader):
            validated.append(trainer.current_epoch)
            return {"total": next(live_totals), "l1_pixel_masked": 0.0}

        def validate_ema(loader):
            ema_validated.append(trainer.current_epoch)
            return {"total": next(ema_totals)}

        trainer.train_epoch = lambda loader: {"total": 0.0, "l1_pixel_masked": 0.0}
        trainer.validate, trainer.validate_ema = validate, validate_ema
        saves = []
        monkeypatch.setattr(stage1_trainer, "save_flashlips_encoder", _record_saves_with_epoch(saves))
        monkeypatch.setattr(stage1_trainer, "save_visual_editor", _record_saves_with_epoch(saves))
        trainer.train(None, None, epochs=epochs)
        return trainer, validated, ema_validated, saves

    def test_every_nth_epoch_and_the_last_are_validated(self, tmp_path, monkeypatch):
        _, validated, ema_validated, _ = self._run(
            tmp_path, monkeypatch, n=3, epochs=7, live_totals=[1.0] * 3, ema_totals=[1.0] * 3,
        )
        assert validated == [2, 5, 6]
        assert ema_validated == [2, 5, 6]

    def test_n_of_one_validates_every_epoch(self, tmp_path, monkeypatch):
        _, validated, ema_validated, _ = self._run(
            tmp_path, monkeypatch, n=1, epochs=4, live_totals=[1.0] * 4, ema_totals=[1.0] * 4,
        )
        assert validated == ema_validated == [0, 1, 2, 3]

    def test_the_bests_are_chosen_among_the_validated_epochs(self, tmp_path, monkeypatch):
        # Validated epochs 1, 3, 5 (and 5 is the last): live best at 3, EMA best at 5
        trainer, _, _, saves = self._run(
            tmp_path, monkeypatch, n=2, epochs=6,
            live_totals=[1.0, 0.5, 0.7], ema_totals=[1.0, 2.0, 0.9],
        )
        best = [(epoch, name) for epoch, name, _ in saves if name.endswith("_best.pt")]
        assert best == [
            (1, "lips_encoder_best.pt"), (1, "visual_editor_best.pt"),
            (1, "lips_encoder_ema_best.pt"), (1, "visual_editor_ema_best.pt"),
            (3, "lips_encoder_best.pt"), (3, "visual_editor_best.pt"),
            (5, "lips_encoder_ema_best.pt"), (5, "visual_editor_ema_best.pt"),
        ]
        assert (trainer.best_val_loss, trainer.best_ema_val_loss) == (0.5, 0.9)

    def test_the_periodic_checkpoints_are_kept_on_epochs_not_validated(self, tmp_path, monkeypatch):
        # 7 epochs save every epoch; the epochs not validated save without validation losses
        _, _, _, saves = self._run(
            tmp_path, monkeypatch, n=3, epochs=7, live_totals=[3.0, 2.0, 1.0], ema_totals=[3.0, 2.0, 1.0],
        )
        latest = {
            epoch: state for epoch, name, state in saves
            if name == f"visual_editor_latest_epoch{epoch:03d}.pt"
        }
        assert sorted(latest) == list(range(7))
        for epoch, state in latest.items():
            if epoch in (2, 5, 6):
                assert state["val_losses"]["total"] == {2: 3.0, 5: 2.0, 6: 1.0}[epoch]
            else:
                assert state["val_losses"] is None
            assert state["best_val_loss"] == {0: float("inf"), 1: float("inf"), 2: 3.0, 3: 3.0,
                                              4: 3.0, 5: 2.0, 6: 1.0}[epoch]
        ema_latest = [
            state for epoch, name, state in saves
            if name == f"visual_editor_ema_latest_epoch{epoch:03d}.pt" and epoch in (0, 1, 3, 4)
        ]
        assert len(ema_latest) == 4 and all(state["val_losses"] is None for state in ema_latest)

    def test_n_must_be_positive(self, tmp_path):
        with pytest.raises(ValueError, match="val_every_n_epochs"):
            _trainer(tmp_path, val_every_n_epochs=0)

    def test_the_base_config_validates_every_epoch(self):
        from flash_lips.scripts.training.train_config import load_config

        assert load_config().training.val_every_n_epochs == 1


# ---------------------------------------------------------------------------
# Validation of the mixed strategy
# ---------------------------------------------------------------------------

# The cross fractions of the sweep over the share of cross-reconstruction batches
SWEEP_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


class _Labelled(TrainingStrategy):
    """A stand-in half of the mixed strategy: a fixed loss, and a count of calls."""

    def __init__(self, value):
        self.value, self.calls = value, 0

    def compute_losses(self, **unused):
        self.calls += 1
        return {"total": torch.tensor(self.value), "l1_pixel_masked": torch.tensor(self.value / 10)}

    def get_description(self):
        return "labelled"


class TestMixedValidation:

    def _trainer(self, tmp_path, p, warmup_epochs=0):
        trainer = _trainer(tmp_path)
        strategy = MixedStrategy(p, warmup_epochs=warmup_epochs, sigma_max=0.0, corrupt_probability=0.0)
        strategy.self_strategy, strategy.cross_strategy = _Labelled(1.0), _Labelled(3.0)
        trainer.strategy = strategy
        return trainer, strategy

    @pytest.mark.parametrize("p", SWEEP_FRACTIONS)
    def test_one_validation_epoch_contains_both_kinds(self, tmp_path, p):
        trainer, strategy = self._trainer(tmp_path, p)
        losses = trainer.validate(DataLoader(_Frames(6), batch_size=2))
        assert (strategy.self_strategy.calls, strategy.cross_strategy.calls) == (3, 3)
        assert losses["self_total"] == 1.0 and losses["cross_total"] == 3.0
        assert losses["total"] == 2.0
        assert trainer.writer.scalars["val/cross_total"][0] == 3.0

    @pytest.mark.parametrize("p", SWEEP_FRACTIONS)
    def test_every_epoch_measures_the_same(self, tmp_path, p):
        trainer, _ = self._trainer(tmp_path, p, warmup_epochs=2)
        loader = DataLoader(_Frames(6), batch_size=2)
        first = trainer.validate(loader)
        for epoch in (1, 2, 5):
            trainer.current_epoch = epoch
            assert trainer.validate(loader) == first

    def test_a_cross_fraction_needs_a_strategy_name(self, tmp_path):
        encoder, editor = _TinyLipsEncoder(), _TinyEditor()
        with pytest.raises(ValueError, match="cross_fraction"):
            Stage1Trainer(
                encoder, editor, criterion=nn.Identity(),
                optimizer=torch.optim.AdamW(list(encoder.parameters()) + list(editor.parameters())),
                device=torch.device("cpu"), output_dir=tmp_path, training_strategy=_TinyStrategy(),
                use_amp=False, use_ema=False, total_epochs=1, cross_fraction=0.5,
            )

    def test_a_cross_reference_needs_a_strategy_name(self, tmp_path):
        encoder, editor = _TinyLipsEncoder(), _TinyEditor()
        with pytest.raises(ValueError, match="cross_reference"):
            Stage1Trainer(
                encoder, editor, criterion=nn.Identity(),
                optimizer=torch.optim.AdamW(list(encoder.parameters()) + list(editor.parameters())),
                device=torch.device("cpu"), output_dir=tmp_path, training_strategy=_TinyStrategy(),
                use_amp=False, use_ema=False, total_epochs=1, cross_reference=CROSS_REFERENCE_BLANKED,
            )

    def test_cross_targets_need_a_strategy_name(self, tmp_path):
        encoder, editor = _TinyLipsEncoder(), _TinyEditor()
        with pytest.raises(ValueError, match="cross_targets"):
            Stage1Trainer(
                encoder, editor, criterion=nn.Identity(),
                optimizer=torch.optim.AdamW(list(encoder.parameters()) + list(editor.parameters())),
                device=torch.device("cpu"), output_dir=tmp_path, training_strategy=_TinyStrategy(),
                use_amp=False, use_ema=True, total_epochs=1, cross_targets=CROSS_TARGETS_SHAPE,
            )


class _Scaled(TrainingStrategy):
    """A stand-in half of the mixed strategy: _TinyStrategy's losses times a factor."""

    def __init__(self, factor):
        self.factor = factor

    def compute_losses(self, **kwargs):
        return {key: value * self.factor for key, value in _TinyStrategy().compute_losses(**kwargs).items()}

    def get_description(self):
        return "scaled"


def test_a_mixed_training_batch_is_logged_by_its_kind(tmp_path):
    """train/self_* and train/cross_* at the steps of their kind, train/* at every step; the
    epoch's averages of each over the batches that have it."""
    trainer = _trainer(tmp_path, accumulation=1)
    strategy = MixedStrategy(ALTERNATING_CROSS_FRACTION, sigma_max=0.0, corrupt_probability=0.0)
    strategy.self_strategy, strategy.cross_strategy = _Scaled(1.0), _Scaled(3.0)
    trainer.strategy = strategy
    averages = trainer.train_epoch(DataLoader(_Frames(8), batch_size=2))
    scalars = trainer.writer.scalars
    assert sorted(scalars["train/total"]) == [0, 1, 2, 3]
    assert sorted(scalars["train/self_total"]) == [0, 2] and sorted(scalars["train/cross_total"]) == [1, 3]
    for kind in ("self", "cross"):
        steps = scalars[f"train/{kind}_total"]
        assert all(scalars["train/total"][step] == value for step, value in steps.items())
        assert averages[f"{kind}_total"] == pytest.approx(sum(steps.values()) / 2)
        assert averages[f"{kind}_l2"] == pytest.approx(sum(scalars[f"train/{kind}_l2"].values()) / 2)
    assert averages["total"] == pytest.approx(sum(scalars["train/total"].values()) / 4)


# ---------------------------------------------------------------------------
# The shape judge (cross targets "shape")
# ---------------------------------------------------------------------------

class _JudgedStrategy(_TinyStrategy):
    """_TinyStrategy that needs a shape judge, and records each call's augment flag and judge."""

    needs_shape_judge = True

    def __init__(self):
        self.judges = []

    def compute_losses(self, **kwargs):
        self.judges.append((kwargs.get("augment", True), kwargs.get("shape_judge")))
        return super().compute_losses(**kwargs)


def _tiny_trainer(tmp_path, strategy, use_ema=True, **kwargs):
    encoder, editor = _TinyLipsEncoder(), _TinyEditor()
    trainer = Stage1Trainer(
        encoder, editor, criterion=nn.Identity(),
        optimizer=torch.optim.AdamW(list(encoder.parameters()) + list(editor.parameters())),
        device=torch.device("cpu"), output_dir=tmp_path, training_strategy=strategy,
        use_amp=False, use_ema=use_ema, total_epochs=1, **kwargs,
    )
    trainer.writer.close()
    trainer.writer = _Recorder()
    return trainer


class TestShapeJudge:

    def test_the_ema_lips_encoder_judges_training_and_both_validations(self, tmp_path):
        strategy = _JudgedStrategy()
        trainer = _tiny_trainer(tmp_path, strategy)
        loader = DataLoader(_Frames(4), batch_size=2)
        trainer.train_epoch(loader)
        trainer.validate(loader)
        trainer.validate_ema(loader)
        assert [augment for augment, _ in strategy.judges] == [True] * 2 + [False] * 4
        assert all(judge is trainer.ema_lips_encoder for _, judge in strategy.judges)

    def test_a_strategy_without_shape_targets_gets_no_judge(self, tmp_path):
        seen = []

        class Recording(_TinyStrategy):
            def compute_losses(self, **kwargs):
                seen.append("shape_judge" in kwargs)
                return super().compute_losses(**kwargs)

        trainer = _tiny_trainer(tmp_path, Recording())
        loader = DataLoader(_Frames(4), batch_size=2)
        trainer.train_epoch(loader)
        trainer.validate(loader)
        assert seen == [False] * 4

    def test_the_shape_targets_need_the_ema(self, tmp_path):
        with pytest.raises(ValueError, match="performance.ema"):
            _tiny_trainer(tmp_path / "built", _JudgedStrategy(), use_ema=False)
        with pytest.raises(ValueError, match="performance.ema"):
            _tiny_trainer(tmp_path / "named", "mixed", use_ema=False, cross_fraction=0.5,
                          cross_reference=CROSS_REFERENCE_BLANKED, cross_targets=CROSS_TARGETS_SHAPE)

    def test_a_strategy_name_with_shape_targets(self, tmp_path):
        trainer = _tiny_trainer(tmp_path, "mixed", cross_fraction=0.5, cross_reference=CROSS_REFERENCE_BLANKED,
                                cross_targets=CROSS_TARGETS_SHAPE)
        assert trainer.strategy.cross_strategy.targets == CROSS_TARGETS_SHAPE
        assert trainer.needs_shape_judge
        default = _tiny_trainer(tmp_path / "default", "mixed", cross_fraction=0.5)
        assert default.strategy.cross_strategy.targets == CROSS_TARGETS_APPEARANCE
        assert not default.needs_shape_judge


# ---------------------------------------------------------------------------
# Stored latents and the flip (dataset)
# ---------------------------------------------------------------------------

def _latent_rows(frames, variant):
    """Stored rows that name their frame (channel 0) and file (channel 1)."""
    channels, h, w = VISUAL_EDITOR_CONFIG.LATENT_CHANNELS, LATENT_SIDE, LATENT_SIDE
    rows = np.zeros((frames, channels, h, w), dtype=np.float16)
    rows[:, 0] = np.arange(frames, dtype=np.float16)[:, None, None]
    rows[:, 1] = variant
    return rows


def _write_latents(dataset, frames, flipped=True):
    """Variant 0, 1, 2, 3: latents, latents_masked, latents_flipped, latents_masked_flipped."""
    files = [dataset._latents_full_file, dataset._latents_masked_file]
    if flipped:
        files += [dataset._latents_full_flipped_file, dataset._latents_masked_flipped_file]
    files[0].parent.mkdir(exist_ok=True)
    for variant, path in enumerate(files):
        np.save(path, _latent_rows(frames, variant))


def _is_flipped(dataset, item):
    frame = dataset._load_frame(item["frame_idx"])
    if torch.equal(item["target"], frame):
        return False
    assert torch.equal(item["target"], frame.flip(-1))
    return True


class TestDatasetLatentsAndFlip:

    FRAMES = 20

    def _dataset(self, tmp_path):
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset
        from flash_lips.scripts.tools.make_synthetic_character import make_character

        make_character(tmp_path, "synth", frames=self.FRAMES)
        return VisualEditorDataset("synth", tmp_path, split="train")

    def test_each_sample_gets_the_stored_latents_of_its_own_images(self, tmp_path):
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        plain = self._dataset(tmp_path)
        assert not plain.has_precomputed_latents
        _write_latents(plain, self.FRAMES)
        dataset = VisualEditorDataset("synth", tmp_path, split="train")
        assert dataset.has_precomputed_latents
        channels, h, w = VISUAL_EDITOR_CONFIG.LATENT_CHANNELS, LATENT_SIDE, LATENT_SIDE
        seen = set()
        for i in range(len(dataset)):
            item = dataset[i]
            flipped = _is_flipped(dataset, item)
            seen.add(flipped)
            full, masked = (2, 3) if flipped else (0, 1)

            def names(z):
                assert z.dtype == torch.float32 and tuple(z.shape) == (channels, h, w)
                return int(z[0, 0, 0]), int(z[1, 0, 0])

            assert names(item["z_target"]) == (item["frame_idx"], full)
            assert names(item["z_target_masked"]) == (item["frame_idx"], masked)
            ref_idx, variant = names(item["z_reference"])
            assert variant == full and ref_idx in dataset.ref_indices
            assert names(item["z_reference_masked"]) == (ref_idx, masked)
            reference = dataset._load_frame(ref_idx)
            assert torch.equal(item["reference"], reference.flip(-1) if flipped else reference)
        assert seen == {True, False}

    def test_latents_without_the_flipped_files_raise(self, tmp_path):
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        _write_latents(self._dataset(tmp_path), self.FRAMES, flipped=False)
        with pytest.raises(FileNotFoundError, match="latents_flipped.npy"):
            VisualEditorDataset("synth", tmp_path, split="train")

    def test_a_flip_swaps_the_left_and_right_blendshapes(self, tmp_path):
        import json

        dataset = self._dataset(tmp_path)
        names = json.loads((dataset.data_dir / "landmarks" / "blendshapes_names.json").read_text())
        stored = np.load(dataset.blendshapes_file)
        seen = set()
        for i in range(len(dataset)):
            item = dataset[i]
            flipped = _is_flipped(dataset, item)
            seen.add(flipped)
            original = dict(zip(names, stored[item["frame_idx"]].tolist()))
            got = dict(zip(names, item["blendshapes"].tolist()))
            for name in names:
                if flipped and name.endswith("Left"):
                    expected = original[name[:-4] + "Right"]
                elif flipped and name.endswith("Right"):
                    expected = original[name[:-5] + "Left"]
                else:
                    expected = original[name]
                assert got[name] == pytest.approx(expected), name
        assert seen == {True, False}
        assert "mouthLeft" in names and "mouthSmileRight" in names

    def test_missing_blendshape_names_raise(self, tmp_path):
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        dataset = self._dataset(tmp_path)
        (dataset.data_dir / "landmarks" / "blendshapes_names.json").unlink()
        with pytest.raises(FileNotFoundError, match="blendshapes_names.json"):
            VisualEditorDataset("synth", tmp_path, split="train")

    def test_an_unpaired_side_raises(self):
        from flash_lips.scripts.data.visual_editor_dataset import blendshape_flip_order

        assert blendshape_flip_order(["jawOpen", "eyeBlinkLeft", "eyeBlinkRight"]).tolist() == [0, 2, 1]
        with pytest.raises(ValueError, match="cheekSquintRight"):
            blendshape_flip_order(["jawOpen", "cheekSquintLeft"])

    def test_collated_batch_has_the_latents(self, tmp_path):
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        _write_latents(self._dataset(tmp_path), self.FRAMES)
        dataset = VisualEditorDataset("synth", tmp_path, split="train")
        batch = default_collate([dataset[0], dataset[1]])
        assert tuple(batch["z_reference_masked"].shape)[0] == 2


# ---------------------------------------------------------------------------
# Fixed validation, and per-worker draws
# ---------------------------------------------------------------------------

def _synthetic(tmp_path, frames=40):
    from flash_lips.scripts.tools.make_synthetic_character import make_character

    make_character(tmp_path, "synth", frames=frames)
    return tmp_path


def _draws(dataset, items):
    """(reference frame, flipped) of each item."""
    references = {r: dataset._load_frame(r) for r in dataset.ref_indices}
    out = []
    for item in items:
        flipped = _is_flipped(dataset, item)
        reference = item["reference"].flip(-1) if flipped else item["reference"]
        (ref_idx,) = [r for r, frame in references.items() if torch.equal(frame, reference)]
        out.append((ref_idx, flipped))
    return out


def _unbatch(batches):
    """The items of batches of size 1."""
    return [{k: v[0] for k, v in batch.items()} for batch in batches]


class _ColourLipsEncoder(nn.Module):
    """z_lips depends on the frame's colour, so ColorJitter changes it."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Linear(BS, M)
        self.colour = nn.Linear(3, M)

    def forward(self, blendshapes, frames, mask):
        return self.mlp(blendshapes) + self.colour(frames.mean((2, 3)))


class _EditorStandIn(nn.Module):
    """The visual editor's call signature; the output depends on the reference it sees."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 3, padding=1)
        self.lips = nn.Linear(M, 3)

    def encode(self, images, deterministic=True):
        return F.avg_pool2d(images, 8)

    def forward(self, masked, reference, z_lips, ref_mouth_mask=None, z_masked=None, z_ref=None,
                return_latent=False):
        image = masked + self.conv(reference) + self.lips(z_lips)[:, :, None, None]
        return SimpleNamespace(image=image, z_out=z_masked + z_ref)


class _L1(nn.Module):
    """VisualEditorLoss's two entry points, as plain L1 terms."""

    def forward(self, pred, target, z_pred, z_target, mask, lips_mask):
        total = (pred - target).abs().mean() + (z_pred - z_target).abs().mean()
        return {"total": total}

    def compute_cross_recon_losses(self, pred, z_pred, mouth_source, z_mouth_source,
                                   identity_source, z_identity_source, mouth_mask, lips_mask):
        mouth = ((pred - mouth_source).abs() * mouth_mask).mean()
        rest = ((pred - identity_source).abs() * (1 - mouth_mask)).mean()
        return {"total": mouth + rest + (z_pred - z_identity_source).abs().mean()}


class TestFixedValidation:

    def test_the_val_split_is_not_augmented_and_keeps_its_references(self, tmp_path, monkeypatch):
        from flash_lips.scripts.data import visual_editor_dataset as module

        val = module.VisualEditorDataset("synth", _synthetic(tmp_path), split="val")
        passes = [_draws(val, [val[i] for i in range(len(val))]) for _ in range(2)]
        assert passes[0] == passes[1]
        assert not any(flipped for _, flipped in passes[0])
        # The same samples in a DataLoader worker, whatever its seed
        for worker_seed in (7, 8):
            monkeypatch.setattr(module, "get_worker_info", lambda: SimpleNamespace(seed=worker_seed, id=0))
            worker_copy = copy.deepcopy(val)
            assert _draws(val, [worker_copy[i] for i in range(len(val))]) == passes[0]

    def test_the_val_split_is_the_same_on_every_rank(self, tmp_path):
        from flash_lips.scripts.models.editor_mask import EDITOR_MASK_LANDMARKS
        from flash_lips.scripts.training.train_stage1 import make_datasets

        cfg = OmegaConf.create({"run": {"character": "synth", "data_root": str(_synthetic(tmp_path))},
                                "training": {"editor_mask": EDITOR_MASK_LANDMARKS}})
        (train0, val0), (train1, val1) = make_datasets(cfg, rank=0), make_datasets(cfg, rank=1)
        assert _draws(val0, [val0[i] for i in range(len(val0))]) == \
            _draws(val1, [val1[i] for i in range(len(val1))])
        first = lambda d: _draws(d, [d[i] for i in range(len(d))])
        assert first(train0) != first(train1)

    def test_two_validation_passes_give_the_same_losses(self, tmp_path):
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        root = _synthetic(tmp_path)
        loader = DataLoader(VisualEditorDataset("synth", root, split="val"), batch_size=2)
        torch.manual_seed(0)
        lips_encoder, editor = _ColourLipsEncoder(), _EditorStandIn()
        # The mixed strategy: both halves, the reference blur and ColorJitter
        strategy = MixedStrategy(ALTERNATING_CROSS_FRACTION, sigma_max=15.0, corrupt_probability=1.0)
        trainer = Stage1Trainer(
            lips_encoder, editor, criterion=_L1(),
            optimizer=torch.optim.AdamW(list(lips_encoder.parameters()) + list(editor.parameters())),
            device=torch.device("cpu"), output_dir=tmp_path / "out", training_strategy=strategy,
            use_amp=False, use_ema=False, total_epochs=1,
        )
        trainer.writer = _Recorder()
        results = []
        for seed in (1, 2):
            torch.manual_seed(seed)
            results.append(trainer.validate(loader))
        assert results[0] == results[1]

        # The training losses of the same batch are augmented: they differ from draw to draw
        batch = trainer._batch_to_device(next(iter(loader)))
        with torch.no_grad():
            train_losses = [
                strategy.self_strategy.compute_losses(
                    batch_idx=0, epoch=0, lips_encoder=lips_encoder, visual_editor=editor,
                    criterion=trainer.criterion, device=trainer.device, **batch,
                )["total"]
                for _ in range(2)
            ]
        assert train_losses[0] != train_losses[1]

    def test_every_cross_fraction_gives_the_same_validation(self, tmp_path):
        """The real halves of the mixed strategy on the synthetic character's val split: the
        same losses, both kinds and their 1:1 mean, whatever the cross fraction and warmup."""
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        loader = DataLoader(VisualEditorDataset("synth", _synthetic(tmp_path), split="val"), batch_size=2)
        torch.manual_seed(0)
        lips_encoder, editor = _ColourLipsEncoder(), _EditorStandIn()
        trainer = Stage1Trainer(
            lips_encoder, editor, criterion=_L1(),
            optimizer=torch.optim.AdamW(list(lips_encoder.parameters()) + list(editor.parameters())),
            device=torch.device("cpu"), output_dir=tmp_path / "out", use_amp=False, use_ema=False,
            total_epochs=1,
        )
        trainer.writer = _Recorder()
        results = []
        for p in SWEEP_FRACTIONS:
            for warmup_epochs in (0, 3):
                trainer.strategy = MixedStrategy(p, warmup_epochs=warmup_epochs,
                                                 sigma_max=15.0, corrupt_probability=1.0)
                results.append(trainer.validate(loader))
        assert all(result == results[0] for result in results)
        first = results[0]
        assert first["total"] == pytest.approx((first["self_total"] + first["cross_total"]) / 2)
        assert first["self_total"] != first["cross_total"]

    def test_the_blanked_cross_reference_changes_only_the_cross_half(self, tmp_path):
        """The trainer builds the mixed strategy with the cross reference it is given. On the
        synthetic character's val split, without stored latents, the blanked reference
        changes the cross half of validation and leaves the self half."""
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        loader = DataLoader(VisualEditorDataset("synth", _synthetic(tmp_path), split="val"), batch_size=2)
        results = {}
        for cross_reference in CROSS_REFERENCES:
            torch.manual_seed(0)
            lips_encoder, editor = _ColourLipsEncoder(), _EditorStandIn()
            trainer = Stage1Trainer(
                lips_encoder, editor, criterion=_L1(),
                optimizer=torch.optim.AdamW(list(lips_encoder.parameters()) + list(editor.parameters())),
                device=torch.device("cpu"), output_dir=tmp_path / cross_reference, use_amp=False,
                use_ema=False, total_epochs=1, training_strategy="mixed", cross_fraction=1.0,
                cross_reference=cross_reference,
            )
            trainer.writer.close()
            trainer.writer = _Recorder()
            assert trainer.strategy.cross_strategy.reference == cross_reference
            results[cross_reference] = trainer.validate(loader)
        visible, blanked = results[CROSS_REFERENCE_VISIBLE], results[CROSS_REFERENCE_BLANKED]
        assert blanked["self_total"] == visible["self_total"]
        assert blanked["cross_total"] != visible["cross_total"]


class TestShapeTargetsOnTheSyntheticCharacter:
    """The mixed strategy with the blanked reference and either cross targets, a real lips
    encoder (so its EMA copy can judge) and the real loss without its pretrained networks."""

    def _trainer(self, tmp_path, cross_targets):
        from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder
        from flash_lips.scripts.training.losses import VisualEditorLoss

        torch.manual_seed(0)
        lips_encoder, editor = FlashLipsEncoder(), _EditorStandIn()
        trainer = Stage1Trainer(
            lips_encoder, editor, criterion=VisualEditorLoss(use_vgg=False, use_vggface=False),
            optimizer=torch.optim.AdamW(list(lips_encoder.parameters()) + list(editor.parameters()), lr=1e-3),
            device=torch.device("cpu"), output_dir=tmp_path / cross_targets, use_amp=False, use_ema=True,
            total_epochs=1, training_strategy="mixed", cross_fraction=ALTERNATING_CROSS_FRACTION,
            cross_reference=CROSS_REFERENCE_BLANKED, cross_targets=cross_targets,
        )
        trainer.writer.close()
        trainer.writer = _Recorder()
        return trainer

    def test_shape_changes_only_the_cross_half_of_validation(self, tmp_path):
        """The self half is the same; the cross half drops the in-hole terms, keeps the latent
        term outside the hole, and adds the shape term."""
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        loader = DataLoader(VisualEditorDataset("synth", _synthetic(tmp_path), split="val"), batch_size=2)
        results = {targets: self._trainer(tmp_path, targets).validate(loader) for targets in CROSS_TARGETS}
        appearance, shape = results[CROSS_TARGETS_APPEARANCE], results[CROSS_TARGETS_SHAPE]
        assert {k: v for k, v in shape.items() if k.startswith("self_")} == \
            {k: v for k, v in appearance.items() if k.startswith("self_")}
        assert shape["cross_total"] != appearance["cross_total"]
        assert shape["cross_l1_latent"] == appearance["cross_l1_latent"]
        for key in ("cross_l1_latent_masked", "cross_l1_pixel_masked"):
            assert shape[key] == 0 and appearance[key] > 0
        assert shape["cross_lips_shape"] > 0 and "cross_lips_shape" not in appearance
        assert "lips_shape" not in shape  # the 1:1 mean covers the keys both halves have

    def test_a_shape_epoch_never_trains_its_judge(self, tmp_path):
        """The EMA lips encoder judges the cross batches: it gets no gradient and stays in eval
        mode, and moves only as the EMA of the live encoder. The shape term is logged at the
        cross batches' steps."""
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        loader = DataLoader(VisualEditorDataset("synth", _synthetic(tmp_path), split="train"), batch_size=2)
        trainer = self._trainer(tmp_path, CROSS_TARGETS_SHAPE)
        judge = trainer.ema_lips_encoder
        initial = {k: v.clone() for k, v in judge.state_dict().items()}
        averages = trainer.train_epoch(loader)
        assert not judge.training
        assert all(param.grad is None and not param.requires_grad for param in judge.parameters())
        assert any(not torch.equal(initial[k], v) for k, v in judge.state_dict().items())
        scalars = trainer.writer.scalars
        cross_steps = sorted(scalars["train/cross_lips_shape"])
        assert cross_steps and cross_steps == sorted(scalars["train/cross_total"])
        assert set(cross_steps).isdisjoint(scalars["train/self_total"])
        assert "train/self_lips_shape" not in scalars
        assert averages["cross_lips_shape"] > 0


class TestWorkerDraws:
    """A DataLoader worker holds its own copy of the dataset and a torch seed: the loader's
    base seed plus the worker id, the base seed drawn from torch's generator for every
    pass of a non-persistent loader. The workers are simulated here with those copies and
    seeds; the slow test runs a real loader."""

    N = 12  # draws per worker

    def _workers(self, dataset, monkeypatch, base_seed, workers=2):
        """The (reference, flip) draws of the first N samples of each worker."""
        from flash_lips.scripts.data import visual_editor_dataset as module

        result = []
        for worker_id in range(workers):
            info = SimpleNamespace(seed=base_seed + worker_id, id=worker_id)
            monkeypatch.setattr(module, "get_worker_info", lambda: info)
            worker_copy = copy.deepcopy(dataset)
            result.append(_draws(dataset, [worker_copy[i] for i in range(self.N)]))
        return result

    def test_workers_draw_their_own_sequences_reproducibly(self, tmp_path, monkeypatch):
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        dataset = VisualEditorDataset("synth", _synthetic(tmp_path), split="train")
        run = self._workers(dataset, monkeypatch, base_seed=1000)
        assert run[0] != run[1]
        assert self._workers(dataset, monkeypatch, base_seed=1000) == run
        # Another pass of a non-persistent loader (another base seed) draws anew
        assert self._workers(dataset, monkeypatch, base_seed=2000) != run

    @pytest.mark.slow  # spawns DataLoader workers (about 40 s on Windows)
    def test_a_real_loader_gives_each_worker_its_own_draws(self, tmp_path):
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        dataset = VisualEditorDataset("synth", _synthetic(tmp_path), split="train")
        torch.manual_seed(0)
        draws = _draws(dataset, _unbatch(DataLoader(dataset, batch_size=1, num_workers=2)))
        # Batch k comes from worker k % 2
        assert draws[0::2] != draws[1::2]

    def test_the_worker_seed_mixes_in_the_dataset_seed(self, tmp_path, monkeypatch):
        """Two ranks (rng_seed DEFAULT_RNG_SEED + rank) draw differently even from the same
        worker seed."""
        from flash_lips.scripts.data import visual_editor_dataset as module

        root = _synthetic(tmp_path)
        monkeypatch.setattr(module, "get_worker_info", lambda: SimpleNamespace(seed=123, id=0))
        draws = []
        for rank in (0, 1):
            dataset = module.VisualEditorDataset(
                "synth", root, split="train", rng_seed=module.DEFAULT_RNG_SEED + rank,
            )
            draws.append(_draws(dataset, [dataset[i] for i in range(len(dataset))]))
        assert draws[0] != draws[1]


# ---------------------------------------------------------------------------
# Resume: the learning-rate schedule
# ---------------------------------------------------------------------------

class TestResumeSchedule:
    """A run stopped after epoch k and resumed as from_checkpoints resumes it (the optimizer
    state loaded into a new optimizer built with the config's rate, a new trainer, the
    checkpoint's schedule restored) has every later epoch's learning rate of an
    uninterrupted run, in the warmup and in the cosine."""

    EPOCHS = 12
    LR = 1e-2
    SCHEDULE_PCT = 0.2  # a 2-epoch warmup

    def _trainer(self, tmp_path, optimizer_state=None):
        torch.manual_seed(0)
        lips_encoder, visual_editor = _TinyLipsEncoder(), _TinyEditor()
        optimizer = torch.optim.AdamW(
            list(lips_encoder.parameters()) + list(visual_editor.parameters()), lr=self.LR,
        )
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
        trainer = Stage1Trainer(
            lips_encoder, visual_editor, criterion=nn.Identity(), optimizer=optimizer,
            device=torch.device("cpu"), output_dir=tmp_path, training_strategy=_TinyStrategy(),
            use_amp=False, use_ema=False, total_epochs=self.EPOCHS,
            lr_schedule_pct=self.SCHEDULE_PCT, lr_min=1e-4,
        )
        trainer.writer = _Recorder()
        return trainer

    def _run(self, trainer, start_epoch=0, stop_after=None):
        """Learning rate of each epoch run; the checkpoint state saved after stop_after."""
        rates, saved = {}, {}

        def train_epoch(loader):
            trainer._apply_warmup_lr(trainer.current_epoch)
            rates[trainer.current_epoch] = trainer.optimizer.param_groups[0]['lr']
            return {'total': 0.0, 'l1_pixel_masked': 0.0}

        def save_checkpoint(epoch, val_losses, **kwargs):
            if epoch == stop_after:
                saved['optimizer'] = copy.deepcopy(trainer.optimizer.state_dict())
                saved['extra_state'] = copy.deepcopy({
                    'scheduler_state': trainer.scheduler.state_dict(),
                    'base_lrs': list(trainer.base_lrs),
                })

        trainer.train_epoch = train_epoch
        trainer.validate = lambda loader: {'total': 1.0, 'l1_pixel_masked': 1.0}
        trainer.save_checkpoint = save_checkpoint
        epochs = self.EPOCHS if stop_after is None else stop_after + 1
        trainer.train(None, None, epochs=epochs, start_epoch=start_epoch)
        return rates, saved

    @pytest.mark.parametrize("stop_after", [0, 5, 10])
    def test_a_resumed_run_has_the_learning_rates_of_an_uninterrupted_one(
        self, tmp_path, monkeypatch, stop_after,
    ):
        # The final save of train() writes the tiny modules: skipped
        monkeypatch.setattr(stage1_trainer, "save_flashlips_encoder", lambda *a, **k: None)
        monkeypatch.setattr(stage1_trainer, "save_visual_editor", lambda *a, **k: None)
        uninterrupted, _ = self._run(self._trainer(tmp_path / "a"))
        assert uninterrupted[0] < uninterrupted[1] == pytest.approx(self.LR)  # warmup
        assert uninterrupted[self.EPOCHS - 1] < uninterrupted[2]               # cosine

        first, saved = self._run(self._trainer(tmp_path / "b"), stop_after=stop_after)
        resumed_trainer = self._trainer(tmp_path / "b", optimizer_state=saved['optimizer'])
        resumed_trainer.restore_schedule(saved['extra_state'])
        resumed, _ = self._run(resumed_trainer, start_epoch=stop_after + 1)

        assert {**first, **resumed} == pytest.approx(uninterrupted)

    def test_save_checkpoint_stores_the_schedule(self, tmp_path, monkeypatch):
        trainer = self._trainer(tmp_path)
        stored = []
        record = lambda *args, extra_state=None, **kwargs: stored.append(extra_state)
        monkeypatch.setattr(stage1_trainer, "save_flashlips_encoder", record)
        monkeypatch.setattr(stage1_trainer, "save_visual_editor", record)
        trainer.save_checkpoint(0, {'total': 1.0}, is_best=False)
        assert stored and all(
            s['scheduler_state'] == trainer.scheduler.state_dict() and s['base_lrs'] == [self.LR]
            for s in stored
        )

    def test_a_checkpoint_without_the_schedule_raises(self, tmp_path):
        with pytest.raises(KeyError, match="learning-rate schedule"):
            self._trainer(tmp_path).restore_schedule({'best_val_loss': 1.0})


# ---------------------------------------------------------------------------
# DistributedDataParallel on the CPU (gloo)
# ---------------------------------------------------------------------------

WORLD = 2
SAMPLES = 16
RANK_BATCH = 2
EPOCHS = 2


def _record_saves(saves):
    def save(model, optimizer, epoch, output_dir, filename, extra_state=None):
        saves.append((filename, isinstance(model, DistributedDataParallel)))
    return save


def _train(trainer, train_loader, val_loader):
    """trainer.train() with checkpoint writes recorded instead of written (the tiny modules
    are not the models the checkpoint functions save). Returns what the run did."""
    saves, epochs, validations = [], [], []
    savers = stage1_trainer.save_flashlips_encoder, stage1_trainer.save_visual_editor
    stage1_trainer.save_flashlips_encoder = _record_saves(saves)
    stage1_trainer.save_visual_editor = _record_saves(saves)
    train_epoch, validate = trainer.train_epoch, trainer.validate
    trainer.train_epoch = lambda loader: epochs.append(train_epoch(loader)) or epochs[-1]
    trainer.validate = lambda loader: validations.append(validate(loader)) or validations[-1]
    try:
        trainer.train(train_loader, val_loader, epochs=EPOCHS)
    finally:
        stage1_trainer.save_flashlips_encoder, stage1_trainer.save_visual_editor = savers
    ema = None
    if trainer.use_ema:
        ema = {k: v.detach().clone() for k, v in trainer.ema_visual_editor.state_dict().items()}
    return {
        "params": _params(trainer), "ema": ema, "epoch_losses": epochs, "validations": len(validations),
        "saves": saves, "writer": trainer.writer is not None,
        "scalars": trainer.writer.scalars if trainer.writer is not None else None,
        "sampler_epoch": getattr(train_loader.sampler, "epoch", None),
    }


def _ddp_rank(rank, init_file, out_dir):
    dist.init_process_group("gloo", init_method=f"file:///{init_file}", rank=rank, world_size=WORLD,
                            timeout=timedelta(seconds=120))
    try:
        dataset = _Frames(SAMPLES)
        sampler = DistributedSampler(dataset, num_replicas=WORLD, rank=rank, shuffle=False)
        train_loader = DataLoader(dataset, batch_size=RANK_BATCH, sampler=sampler)
        val_loader = DataLoader(_Frames(4), batch_size=2) if rank == 0 else None
        trainer = _trainer(out_dir / f"rank{rank}")
        result = _train(trainer, train_loader, val_loader)
        result["ranks"] = trainer.world_size
        torch.save(result, out_dir / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def _gloo_error(init_file):
    """Why this torch build cannot run a gloo process group, or None when it can (some
    Windows wheels register no gloo transport: "unsupported gloo device")."""
    try:
        dist.init_process_group("gloo", init_method=f"file:///{init_file}", rank=0, world_size=1)
    except RuntimeError as error:
        return str(error)
    dist.destroy_process_group()
    return None


@pytest.fixture(scope="module")
def ddp_and_single(tmp_path_factory):
    """Two gloo ranks with batch RANK_BATCH, and one process with batch WORLD * RANK_BATCH."""
    out_dir = tmp_path_factory.mktemp("ddp")
    error = _gloo_error((out_dir / "probe").as_posix())
    if error is not None:
        pytest.skip(f"gloo is unavailable in this torch build: {error}")
    mp.spawn(_ddp_rank, args=((out_dir / "pg_init").as_posix(), out_dir), nprocs=WORLD, join=True)
    ranks = [torch.load(out_dir / f"rank{r}.pt", weights_only=False) for r in range(WORLD)]

    single_trainer = _trainer(out_dir / "single")
    train_loader = DataLoader(_Frames(SAMPLES), batch_size=WORLD * RANK_BATCH)
    single = _train(single_trainer, train_loader, DataLoader(_Frames(4), batch_size=2))
    return ranks, single


class TestDistributed:

    def test_ranks_end_with_the_single_process_parameters(self, ddp_and_single):
        ranks, single = ddp_and_single
        assert ranks[0]["ranks"] == WORLD
        for rank in ranks:
            for part in ("lips", "editor"):
                for key, value in single["params"][part].items():
                    torch.testing.assert_close(rank["params"][part][key], value, rtol=1e-5, atol=1e-6)

    def test_ranks_stay_identical(self, ddp_and_single):
        ranks, _ = ddp_and_single
        for part in ("lips", "editor"):
            for key, value in ranks[0]["params"][part].items():
                assert torch.equal(ranks[1]["params"][part][key], value)

    def test_every_rank_reads_the_global_losses(self, ddp_and_single):
        ranks, single = ddp_and_single
        for rank in ranks:
            for got, expected in zip(rank["epoch_losses"], single["epoch_losses"]):
                assert got.keys() == expected.keys()
                for key in expected:
                    assert got[key] == pytest.approx(expected[key], rel=1e-5)
        for step, value in single["scalars"]["train/total"].items():
            assert ranks[0]["scalars"]["train/total"][step] == pytest.approx(value, rel=1e-5)

    def test_rank0_alone_keeps_ema_logs_validates_and_saves(self, ddp_and_single):
        ranks, single = ddp_and_single
        main, other = ranks
        assert main["writer"] and not other["writer"]
        assert main["ema"] is not None and other["ema"] is None
        for key, value in single["ema"].items():
            torch.testing.assert_close(main["ema"][key], value, rtol=1e-5, atol=1e-6)
        assert main["validations"] == EPOCHS and other["validations"] == 0
        assert main["saves"] == single["saves"] and other["saves"] == []
        assert main["saves"] and not any(is_ddp for _, is_ddp in main["saves"])

    def test_sampler_gets_each_epoch(self, ddp_and_single):
        ranks, _ = ddp_and_single
        assert [r["sampler_epoch"] for r in ranks] == [EPOCHS - 1] * WORLD


def _ddp_judged_rank(rank, init_file, out_dir):
    """One gloo rank of an epoch whose strategy needs a shape judge. Saves the judge each
    training call got, against the rank's EMA lips encoder, and the rank's EMA models."""
    dist.init_process_group("gloo", init_method=f"file:///{init_file}", rank=rank, world_size=WORLD,
                            timeout=timedelta(seconds=120))
    try:
        dataset = _Frames(SAMPLES)
        sampler = DistributedSampler(dataset, num_replicas=WORLD, rank=rank, shuffle=False)
        torch.manual_seed(0)
        encoder, editor = _TinyLipsEncoder(), _TinyEditor()
        strategy = _JudgedStrategy()
        trainer = Stage1Trainer(
            encoder, editor, criterion=nn.Identity(),
            optimizer=torch.optim.AdamW(list(encoder.parameters()) + list(editor.parameters()), lr=1e-2),
            device=torch.device("cpu"), output_dir=out_dir / f"judged{rank}", training_strategy=strategy,
            use_amp=False, use_ema=True, total_epochs=1,
        )
        if trainer.writer is not None:
            trainer.writer.close()
            trainer.writer = _Recorder()
        trainer.train_epoch(DataLoader(dataset, batch_size=RANK_BATCH, sampler=sampler))
        judge = trainer.ema_lips_encoder
        torch.save({
            "judged_by_own_ema": [j is judge for _, j in strategy.judges],
            "judge": {k: v.detach().clone() for k, v in judge.state_dict().items()},
            "judge_frozen": not judge.training and not any(p.requires_grad for p in judge.parameters()),
            "live": {k: v.detach().clone() for k, v in trainer.lips_encoder.state_dict().items()},
            "ema_editor": hasattr(trainer, "ema_visual_editor"),
        }, out_dir / f"judged{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def ddp_judged(tmp_path_factory):
    """Two gloo ranks of one epoch with a strategy that needs a shape judge."""
    out_dir = tmp_path_factory.mktemp("ddp_judged")
    error = _gloo_error((out_dir / "probe").as_posix())
    if error is not None:
        pytest.skip(f"gloo is unavailable in this torch build: {error}")
    mp.spawn(_ddp_judged_rank, args=((out_dir / "pg_init").as_posix(), out_dir), nprocs=WORLD, join=True)
    return [torch.load(out_dir / f"judged{r}.pt", weights_only=False) for r in range(WORLD)]


class TestDistributedShapeJudge:

    def test_every_rank_judges_with_its_own_frozen_ema_lips_encoder(self, ddp_judged):
        for rank in ddp_judged:
            assert rank["judged_by_own_ema"] == [True] * (SAMPLES // (WORLD * RANK_BATCH))
            assert rank["judge_frozen"]

    def test_the_judges_of_the_ranks_stay_identical(self, ddp_judged):
        main, other = ddp_judged
        for key, value in main["judge"].items():
            assert torch.equal(other["judge"][key], value)
            assert not torch.equal(main["live"][key], value)  # an average, not the live weights

    def test_rank0_alone_keeps_the_ema_editor(self, ddp_judged):
        assert [rank["ema_editor"] for rank in ddp_judged] == [True, False]


# ---------------------------------------------------------------------------
# The reference of a frame's own video
# ---------------------------------------------------------------------------

def _write_frames(char_dir, file_name, frames):
    from flash_lips.scripts.data.config import FileNames as FILES

    (char_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR / file_name).write_text("".join(f"{int(i)}\n" for i in frames))


def _pool_file(char_dir):
    from flash_lips.scripts.data.config import FileNames as FILES

    return char_dir / FILES.STAGE1_DIR / FILES.REFERENCE_DIR / FILES.REFERENCE_INDICES_FILE


VIDEOS = 3
VIDEO_FRAMES = 150
VIDEO_REFERENCES = 40


def _videos_character(tmp_path, val_videos=(2,)):
    """A synthetic character of VIDEOS videos of VIDEO_FRAMES frames, split by whole videos
    (val_videos held out), with VIDEO_REFERENCES references selected of each video."""
    from flash_lips.scripts.data.config import FileNames as FILES
    from flash_lips.scripts.preprocessing.character_data_pipeline import select_reference_pool, video_split
    from flash_lips.scripts.tools.make_synthetic_character import make_character

    char_dir = make_character(tmp_path, "synth", frames=VIDEOS * VIDEO_FRAMES, videos=VIDEOS)
    train, val, test = video_split([VIDEO_FRAMES] * VIDEOS, val_videos, ())
    for name, frames in ((FILES.TRAIN_SPLIT, train), (FILES.VAL_SPLIT, val), (FILES.TEST_SPLIT, test)):
        _write_frames(char_dir, name, frames)
    select_reference_pool(char_dir, n_references=VIDEO_REFERENCES)
    return char_dir


def _min_gap(char_dir):
    from flash_lips.scripts.data.character_metadata import character_frame_rate

    return max(round(PIPELINE_CONFIG.SPLIT_GAP_SECONDS * character_frame_rate(char_dir)), 1)


class TestReferenceOfTheFramesVideo:

    def test_one_video_draws_as_a_single_pool_did(self, tmp_path):
        """The draws of a character of one video are those of one pool for the character:
        the training split's from the dataset's RandomState, the others' from rng_seed."""
        from flash_lips.scripts.data.config import FileNames as FILES
        from flash_lips.scripts.data.visual_editor_dataset import DEFAULT_RNG_SEED, VisualEditorDataset

        root = _synthetic(tmp_path, frames=120)
        char_dir = root / "synth"
        # Val frames at least the split gap from every training frame, as segment_split leaves them
        _write_frames(char_dir, FILES.VAL_SPLIT, range(10))
        _write_frames(char_dir, FILES.TRAIN_SPLIT, range(10 + _min_gap(char_dir), 120))
        _pool_file(char_dir).write_text("".join(f"{i}\n" for i in range(119, 10 + _min_gap(char_dir), -9)))
        train = VisualEditorDataset("synth", root, split="train")
        pool = train.ref_indices

        reference_draws, flip_draws = np.random.RandomState(7), []
        expected = []
        for _ in range(60):
            expected.append(pool[reference_draws.randint(0, len(pool))])
            flip_draws.append(reference_draws.rand())
        train.rng = np.random.RandomState(7)
        drawn = []
        for i in range(60):
            drawn.append(train._reference(i % len(train)))
            train.rng.rand()
        assert drawn == expected

        val = VisualEditorDataset("synth", root, split="val")
        old = [pool[i] for i in np.random.RandomState(DEFAULT_RNG_SEED).randint(0, len(pool), len(val))]
        assert val._fixed_ref_indices.tolist() == old

    def test_each_frame_takes_a_reference_of_its_own_video(self, tmp_path):
        from flash_lips.scripts.data.character_metadata import frame_videos
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        char_dir = _videos_character(tmp_path)
        video_of = frame_videos(char_dir)
        train = VisualEditorDataset("synth", tmp_path, split="train")
        assert sorted(set(train.sample_videos.tolist())) == [0, 1]
        drawn_videos = set()
        for i in range(0, len(train), 7):
            for _ in range(5):
                reference = train._reference(i)
                assert video_of[reference] == video_of[train.frame_indices[i]]
                drawn_videos.add(int(video_of[reference]))
        assert drawn_videos == {0, 1}

    def test_a_video_held_out_whole_takes_references_of_its_own_frames_away_from_each_frame(self, tmp_path):
        from flash_lips.scripts.data.character_metadata import frame_videos
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        char_dir = _videos_character(tmp_path)
        video_of = frame_videos(char_dir)
        val = VisualEditorDataset("synth", tmp_path, split="val")
        references = val._fixed_ref_indices
        assert (video_of[references] == 2).all()
        assert set(references.tolist()) <= set(val.frame_indices.tolist())
        assert (np.abs(references - val.frame_indices) >= _min_gap(char_dir)).all()
        # The training videos' references are training frames
        train = VisualEditorDataset("synth", tmp_path, split="train")
        pool = np.array(train.ref_indices)
        assert set(pool[video_of[pool] < 2].tolist()) <= set(train.frame_indices.tolist())
        # Drawn once: the same every time
        again = VisualEditorDataset("synth", tmp_path, split="val")
        assert again._fixed_ref_indices.tolist() == references.tolist()

    def test_a_video_without_references_is_refused(self, tmp_path):
        from flash_lips.scripts.data.character_metadata import frame_videos
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        char_dir = _videos_character(tmp_path)
        video_of = frame_videos(char_dir)
        pool = [int(i) for i in _pool_file(char_dir).read_text().split()]
        _pool_file(char_dir).write_text("".join(f"{i}\n" for i in pool if video_of[i] != 1))
        with pytest.raises(ValueError, match="synthetic_1.*own video"):
            VisualEditorDataset("synth", tmp_path, split="train")
        VisualEditorDataset("synth", tmp_path, split="val")  # video 2 keeps its references

    def test_a_reference_of_the_split_is_never_next_to_its_frame(self):
        from flash_lips.scripts.data.visual_editor_dataset import fixed_references

        frames, videos = np.arange(10, 20), np.zeros(10, dtype=np.int64)
        start, size = np.array([0]), np.array([3])
        # 10 and 15 are frames of the split, near every frame; 50 is far
        references = fixed_references(frames, videos, np.array([10, 15, 50]), start, size, seed=1, min_gap=25)
        assert references.tolist() == [50] * 10
        with pytest.raises(ValueError, match="Frame 10 has no reference"):
            fixed_references(frames, videos, np.array([10, 15, 18]), start, size, seed=1, min_gap=25)
        # Training frames are kept wherever they are: the split placed them
        pool = np.array([22, 24])
        references = fixed_references(frames, videos, pool, start, np.array([2]), seed=1, min_gap=25)
        assert references.tolist() == pool[np.random.RandomState(1).randint(0, 2, 10)].tolist()

    def test_the_training_split_can_be_a_part_of_train_txt(self, tmp_path):
        from flash_lips.scripts.data.config import FileNames as FILES
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        char_dir = _videos_character(tmp_path)
        train = [int(i) for i in (char_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR / FILES.TRAIN_SPLIT).read_text().split()]
        part = [i for i in train if i < VIDEO_FRAMES]  # video 0
        _write_frames(char_dir, "train_video0.txt", part)
        dataset = VisualEditorDataset("synth", tmp_path, split="train", train_split="train_video0.txt")
        assert dataset.frame_indices.tolist() == part and dataset.augment
        assert set(dataset.sample_videos.tolist()) == {0}
        val = VisualEditorDataset("synth", tmp_path, split="val", train_split="train_video0.txt")
        assert not val.augment and len(val) == VIDEO_FRAMES

        _write_frames(char_dir, "train_leaky.txt", part + [2 * VIDEO_FRAMES])  # a val frame
        with pytest.raises(ValueError, match="not in train.txt"):
            VisualEditorDataset("synth", tmp_path, split="train", train_split="train_leaky.txt")


class TestRunOptionsAtScale:

    def _cfg(self, root, **training):
        from flash_lips.scripts.models.editor_mask import EDITOR_MASK_LANDMARKS

        return OmegaConf.create({"run": {"character": "synth", "data_root": str(root), "seed": 42},
                                 "training": {"editor_mask": EDITOR_MASK_LANDMARKS, **training}})

    def test_make_datasets_takes_the_training_split_and_a_validation_subset(self, tmp_path):
        from torch.utils.data import Subset
        from flash_lips.scripts.training.epoch_sampling import validation_subset
        from flash_lips.scripts.training.train_stage1 import make_datasets

        char_dir = _videos_character(tmp_path, val_videos=(1, 2))
        _write_frames(char_dir, "train_part.txt", range(0, VIDEO_FRAMES, 2))
        train, val = make_datasets(self._cfg(tmp_path, train_split="train_part.txt", val_samples=30))
        assert train.frame_indices.tolist() == list(range(0, VIDEO_FRAMES, 2))
        assert isinstance(val, Subset) and len(val) == 30
        assert val.indices == validation_subset(val.dataset.sample_videos, 30, 42).tolist()
        assert sorted(np.bincount(val.dataset.sample_videos[val.indices]).tolist()) == [0, 15, 15]
        _, whole = make_datasets(self._cfg(tmp_path))
        assert len(whole) == 2 * VIDEO_FRAMES

    def test_the_train_sampler_follows_epoch_samples(self, tmp_path):
        from flash_lips.scripts.training.epoch_sampling import EpochSampler
        from flash_lips.scripts.training.train_stage1 import make_train_sampler

        dataset = list(range(40))
        cfg = self._cfg(tmp_path, epoch_samples=12)
        sampler = make_train_sampler(cfg, dataset)
        assert isinstance(sampler, EpochSampler) and len(sampler) == 12 and sampler.seed == 42
        assert len(make_train_sampler(cfg, dataset, rank=1, world_size=2)) == 6
        assert make_train_sampler(self._cfg(tmp_path), dataset) is None
        assert isinstance(make_train_sampler(self._cfg(tmp_path), dataset, rank=1, world_size=2), DistributedSampler)
        with pytest.raises(ValueError, match="multiple of the number of GPUs"):
            make_train_sampler(self._cfg(tmp_path, epoch_samples=13), dataset, rank=0, world_size=2)

    def test_the_sync_validation_of_a_character_of_many_videos_needs_references_of_one(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock
        from flash_lips.scripts.evaluation import validation
        from flash_lips.scripts.tools.make_synthetic_character import make_character
        from flash_lips.scripts.training.train_stage1 import make_sync_validation

        _videos_character(tmp_path)
        clip = make_character(tmp_path, "clip", frames=40)
        built = MagicMock()
        monkeypatch.setattr(validation, "Stage1SyncValidation", built)
        cfg = self._cfg(tmp_path, sync_val_clip=str(clip), sync_val_frames=20)
        cfg.performance = {"amp": False}
        with pytest.raises(ValueError, match="sync_val_references"):
            make_sync_validation(cfg, torch.device("cpu"))
        built.assert_not_called()
        cfg.training.sync_val_references = str(clip)
        make_sync_validation(cfg, torch.device("cpu"))
        assert built.call_args.kwargs["reference_dir"] == clip


class TestEpochSamples:

    def test_each_epoch_trains_its_own_draw_of_epoch_samples(self, tmp_path):
        from flash_lips.scripts.training.epoch_sampling import EpochSampler

        seen = []

        class _Seen(_Frames):
            def __getitem__(self, i):
                seen.append(i)
                return super().__getitem__(i)

        sampler = EpochSampler(SAMPLES, 6, seed=3)
        loader = DataLoader(_Seen(SAMPLES), batch_size=RANK_BATCH, sampler=sampler)
        trainer = _trainer(tmp_path)
        result = _train(trainer, loader, DataLoader(_Frames(4), batch_size=2))
        assert len(loader) == 3 and result["sampler_epoch"] == EPOCHS - 1
        assert seen == sampler.epoch_draw(0).tolist() + sampler.epoch_draw(1).tolist()
        assert seen[:6] != seen[6:]
