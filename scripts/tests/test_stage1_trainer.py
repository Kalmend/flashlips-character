"""
Stage 1 trainer: buffered loss logging, DistributedDataParallel on the CPU (gloo), and the
dataset's stored latent of the mouth-masked reference.

Covers:
- losses read back every log_interval micro-batches reach TensorBoard at the same steps and
  with the same values as a read-back on every micro-batch, with one read-back per interval
- VisualEditorDataset returns the stored latent of the masked reference, marked exact only
  for unflipped samples, and the reference image it belongs to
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


class _TinyStrategy:
    """Per-sample losses averaged over the batch, as the real losses are."""

    def compute_losses(self, batch_idx, epoch, lips_encoder, visual_editor, criterion, device,
                       gt_frame, ref_frame, blendshapes, **unused):
        pred = visual_editor(ref_frame, lips_encoder(blendshapes, gt_frame, None))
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
# Stored latent of the masked reference (dataset)
# ---------------------------------------------------------------------------

def test_dataset_returns_the_masked_reference_latent(tmp_path):
    from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset
    from flash_lips.scripts.tools.make_synthetic_character import make_character

    frames = 20
    make_character(tmp_path, "synth", frames=frames)
    plain = VisualEditorDataset("synth", tmp_path, split="train")
    assert not plain.has_precomputed_latents

    # Each stored row encodes its frame index; the values rise along the width, so a
    # flipped row is told apart from an unflipped one (integers < 2048 are exact in fp16).
    channels, (h, w) = VISUAL_EDITOR_CONFIG.LATENT_CHANNELS, VISUAL_EDITOR_CONFIG.LATENT_SIZE
    width_ramp = np.arange(w, dtype=np.float32)
    rows = np.arange(frames, dtype=np.float32)[:, None, None, None] * w + width_ramp
    stored = np.broadcast_to(rows, (frames, channels, h, w)).astype(np.float16)
    plain._latents_full_file.parent.mkdir()
    np.save(plain._latents_full_file, stored + np.float16(0.5))
    np.save(plain._latents_masked_file, stored)

    dataset = VisualEditorDataset("synth", tmp_path, split="train")
    assert dataset.has_precomputed_latents
    seen_exact = set()
    for i in range(len(dataset)):
        item = dataset[i]
        z = item["z_reference_masked"]
        exact = item["z_reference_masked_exact"]
        seen_exact.add(exact)
        row = z[0, 0]
        ref_idx = int(row[0] if exact else row[-1]) // w
        expected = torch.from_numpy(ref_idx * w + width_ramp)
        assert torch.equal(row, expected if exact else expected.flip(0))
        assert ref_idx in dataset.ref_indices
        reference = dataset._load_frame(ref_idx)
        assert torch.equal(item["reference"], reference if exact else reference.flip(-1))
        assert z.dtype == torch.float32 and tuple(z.shape) == (channels, h, w)
    assert seen_exact == {True, False}

    flags = default_collate([dataset[0], dataset[1]])["z_reference_masked_exact"]
    assert flags.dtype == torch.bool and tuple(flags.shape) == (2,)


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
