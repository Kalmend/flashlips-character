"""
Stage 1 trainer: buffered loss logging, the EMA models, DistributedDataParallel on the CPU
(gloo), and the dataset's stored latents and flip.

Covers:
- losses read back every log_interval micro-batches reach TensorBoard at the same steps and
  with the same values as a read-back on every micro-batch, with one read-back per interval
- the EMA models copy the live BatchNorm statistics, fail on a name they lack, match the live
  models at decay 0, are validated themselves and saved as *_ema_best by their own loss
- VisualEditorDataset returns the stored latents of the images of each sample (the flipped
  files for a flipped sample) and swaps the left/right blendshapes on a flip
- two gloo ranks with batch b train to the parameters (and EMA, and logged losses) of one
  process with batch 2b at the same gradient accumulation; every rank reads the global loss
- only rank 0 keeps EMA weights, a TensorBoard writer, validates and saves; the saved
  modules are the plain modules, not their DDP wrappers; the sampler gets each epoch

The models are tiny stand-ins for the lips encoder and the visual editor (same call
signatures), so the trainer's loop runs in a fraction of a second on the CPU.
"""

from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, default_collate
from torch.utils.data.distributed import DistributedSampler

from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG, VISUAL_EDITOR_CONFIG
from flash_lips.scripts.training import stage1_trainer
from flash_lips.scripts.training.stage1_trainer import Stage1Trainer
from flash_lips.scripts.training.training_strategy import TrainingStrategy

M = FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM
BS = FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM
IMAGE = 16  # side of the tiny frames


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


def _trainer(tmp_path, log_interval=1, accumulation=2):
    torch.manual_seed(0)
    lips_encoder, visual_editor = _TinyLipsEncoder(), _TinyEditor()
    optimizer = torch.optim.AdamW(list(lips_encoder.parameters()) + list(visual_editor.parameters()), lr=1e-2)
    trainer = Stage1Trainer(
        lips_encoder, visual_editor, criterion=nn.Identity(), optimizer=optimizer,
        device=torch.device("cpu"), output_dir=tmp_path, training_strategy=_TinyStrategy(),
        gradient_accumulation_steps=accumulation, use_amp=False, use_ema=True, total_epochs=2,
        log_interval=log_interval,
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
# Validation of the alternating strategy
# ---------------------------------------------------------------------------

class _Labelled(TrainingStrategy):
    """A stand-in half of the alternating strategy: a fixed loss, and a count of calls."""

    def __init__(self, value):
        self.value, self.calls = value, 0

    def compute_losses(self, **unused):
        self.calls += 1
        return {"total": torch.tensor(self.value), "l1_pixel_masked": torch.tensor(self.value / 10)}

    def get_description(self):
        return "labelled"


class TestAlternatingValidation:

    def _trainer(self, tmp_path):
        from flash_lips.scripts.training.training_strategy import AlternatingStrategy

        trainer = _trainer(tmp_path)
        strategy = AlternatingStrategy(warmup_epochs=0, sigma_max=0.0, corrupt_probability=0.0)
        strategy.self_strategy, strategy.cross_strategy = _Labelled(1.0), _Labelled(3.0)
        trainer.strategy = strategy
        return trainer, strategy

    def test_one_validation_epoch_contains_both_kinds(self, tmp_path):
        trainer, strategy = self._trainer(tmp_path)
        losses = trainer.validate(DataLoader(_Frames(6), batch_size=2))
        assert (strategy.self_strategy.calls, strategy.cross_strategy.calls) == (3, 3)
        assert losses["self_total"] == 1.0 and losses["cross_total"] == 3.0
        assert losses["total"] == 2.0
        assert trainer.writer.scalars["val/cross_total"][0] == 3.0

    def test_every_epoch_measures_the_same(self, tmp_path):
        trainer, _ = self._trainer(tmp_path)
        loader = DataLoader(_Frames(6), batch_size=2)
        first = trainer.validate(loader)
        trainer.current_epoch = 1
        assert trainer.validate(loader) == first


# ---------------------------------------------------------------------------
# Stored latents and the flip (dataset)
# ---------------------------------------------------------------------------

def _latent_rows(frames, variant):
    """Stored rows that name their frame (channel 0) and file (channel 1)."""
    channels, (h, w) = VISUAL_EDITOR_CONFIG.LATENT_CHANNELS, VISUAL_EDITOR_CONFIG.LATENT_SIZE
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
        channels, (h, w) = VISUAL_EDITOR_CONFIG.LATENT_CHANNELS, VISUAL_EDITOR_CONFIG.LATENT_SIZE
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
