"""
Tests for Stage 1.5, LipsChange (training/lipschange_trainer.py, training/train_lipschange.py),
and for the pairing of editors with their lips encoders (models/provenance.py).

Covers the pseudo-pairs (each sample takes another sample's z_lips; validation takes real
targets only, the same pairs every epoch), the real pairs (the batch's input, A's own z_lips
and A as the target, without R_φ; a landmark-mask R_φ refused), the EMA and the checkpoints
the loop keeps (each recording its pair mode), the epochs of a fixed length (each its own
draw), the run's checks (R_φ's own lips encoder, the character's editor mask against R_φ's,
a fresh output directory, the pair mode's dataset), the run's training split and budget
(the split file, the epoch sampler, the validation subset in its fixed order, and the
command line), and the loaders' refusal of an editor with another encoder. The real pairs'
dataset is test_real_pairs.py's.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, RandomSampler

from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG, FileNames as FILES
from flash_lips.scripts.data.crop import CROP_KEY, Crop
from flash_lips.scripts.models.editor_mask import LANDMARK_EDITOR_MASK, EditorMask
from flash_lips.scripts.models.provenance import (
    LIPS_ENCODER_FILE_KEY,
    LIPS_ENCODER_SHA256_KEY,
    check_lips_encoder_pair,
    crop_record,
    editor_lips_encoder,
    file_sha256,
    lips_encoder_record,
    paired_lips_encoder,
)
from flash_lips.scripts.tests.test_paper_alignment_track_b import _make_batch, _make_encoder
from flash_lips.scripts.training import lipschange_trainer
from flash_lips.scripts.training.epoch_sampling import EpochSampler, validation_subset
from flash_lips.scripts.training.lipschange_trainer import (
    _REAL_TO_SYNTH_PROB,
    PAIR_MODE_KEY,
    PAIRS_REAL,
    PAIRS_SYNTHETIC,
    LipsChangeTrainer,
    _copy_sharing_vae,
    batch_derangement,
)

CPU = torch.device("cpu")
SIZE = 256


def _region(top=150, bottom=250, left=40, right=216):
    region = np.zeros((SIZE, SIZE), dtype=bool)
    region[top:bottom, left:right] = True
    return region


class _TinyEditor(nn.Module):
    """A deterministic stand-in for VisualEditor: the output is the input frame scaled by a
    trainable weight, shifted by z_lips' mean; the latent is the frame pooled to 32x32."""

    def __init__(self, editor_mask=None):
        super().__init__()
        self.vae = nn.Linear(1, 1)  # stands in for the frozen VAE the copies share
        self.vae.requires_grad_(False)
        self.unet = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self.unet.weight, 0.5)
        self.ref_proj = nn.Linear(1, 1)
        self.editor_mask = EditorMask.fixed(_region()) if editor_mask is None else editor_mask

    def encode(self, images, deterministic=False):
        return nn.functional.adaptive_avg_pool2d(images, 32)

    def forward(self, target_masked, reference, z_lips, ref_mouth_mask=None, return_latent=False):
        from flash_lips.scripts.models.visual_editor import VisualEditorOutput

        image = target_masked * self.unet.weight[0, 0] + z_lips.mean(1)[:, None, None, None]
        if return_latent:
            return VisualEditorOutput(image=image, z_out=self.encode(image))
        return image


def _l1_criterion():
    def loss(pred, target, z_pred, z_target, mouth_mask, lips_mask=None):
        total = (pred - target).abs().mean() + (z_pred - z_target).abs().mean()
        return {"total": total}

    criterion = MagicMock(side_effect=loss)
    criterion.to = lambda *a, **k: criterion
    return criterion


def _trainer(tmp_path, r_phi_mask=None, **kwargs):
    R_phi, L_theta = _TinyEditor(r_phi_mask), _TinyEditor(r_phi_mask)
    nn.init.constant_(L_theta.unet.weight, 0.9)
    options = dict(use_amp=False, use_ema=True, ema_decay=0.5, total_epochs=2, val_seed=7)
    options.update(kwargs)
    return LipsChangeTrainer(
        reconstruction_editor=R_phi, lipschange_editor=L_theta, lips_encoder=_make_encoder().eval(),
        criterion=_l1_criterion(), optimizer=torch.optim.SGD(L_theta.parameters(), lr=0.1),
        device=CPU, output_dir=tmp_path / "out", **options,
    )


def _batches(n, batch_size=4, seed=0):
    torch.manual_seed(seed)
    return [_make_batch(B=batch_size) for _ in range(n)]


def _real_batches(n, batch_size=4, seed=0):
    """RealPairDataset-like batches: each with a source, A's frame with another frame's pixels."""
    batches = _batches(n, batch_size, seed)
    for batch in batches:
        batch["source"] = torch.rand_like(batch["target"])
    return batches


# --------------------------------------------------------------------------- the pairs

@pytest.mark.parametrize("batch_size", [2, 3, 4, 16])
def test_every_sample_takes_another_samples_z_lips(batch_size):
    generator = torch.Generator().manual_seed(0)
    for _ in range(20):
        perm = batch_derangement(batch_size, generator)
        assert sorted(perm.tolist()) == list(range(batch_size))
        assert (perm != torch.arange(batch_size)).all()


def test_a_batch_of_one_is_refused():
    with pytest.raises(ValueError, match="at least 2"):
        batch_derangement(1)


def test_validation_pairs_have_real_targets_and_their_own_z_lips(tmp_path):
    trainer = _trainer(tmp_path)
    batch = _batches(1)[0]
    pairs = trainer._pseudo_pairs(batch, generator=torch.Generator().manual_seed(0), real_targets_only=True)

    z_actual = trainer.encoder(batch["blendshapes"], batch["target"], batch["mouth_mask"])
    assert torch.equal(pairs["target"], batch["target"])
    assert torch.allclose(pairs["z_lips"], z_actual)
    assert not pairs["synthetic_target"].any()
    assert torch.equal(pairs["lips_mask"], batch["lips_mask"])
    # The source is R_φ's edit of the target with another sample's z_lips
    assert not torch.allclose(pairs["source"], pairs["target"])


def test_a_synthetic_targets_lips_term_covers_both_frames_lips(tmp_path):
    trainer = _trainer(tmp_path)
    batch = _batches(1)[0]
    lips = torch.zeros(4, 1, SIZE, SIZE)
    for i in range(4):
        lips[i, :, 180:190, 60 + 30 * i:80 + 30 * i] = 1.0
    batch["lips_mask"] = lips
    generator = torch.Generator().manual_seed(3)
    perm = batch_derangement(4, torch.Generator().manual_seed(3))
    pairs = trainer._pseudo_pairs(batch, generator=generator)

    for i in range(4):
        if pairs["synthetic_target"][i]:
            assert torch.equal(pairs["lips_mask"][i], torch.maximum(lips[i], lips[perm[i]]))
            assert torch.allclose(pairs["source"][i], batch["target"][i])
        else:
            assert torch.equal(pairs["lips_mask"][i], lips[i])
            assert torch.allclose(pairs["target"][i], batch["target"][i])


def test_two_thirds_of_training_pairs_have_a_synthetic_target(tmp_path):
    trainer = _trainer(tmp_path)
    batch = _batches(1, batch_size=16)[0]
    generator = torch.Generator().manual_seed(0)
    share = torch.stack([
        trainer._pseudo_pairs(batch, generator=generator)["synthetic_target"] for _ in range(60)
    ]).float().mean()
    assert abs(share - _REAL_TO_SYNTH_PROB) < 0.05


def test_the_asymmetric_loss_gives_synthetic_targets_no_masked_terms(tmp_path):
    trainer = _trainer(tmp_path, asymmetric_pixel_loss=True)
    seen = {}

    def loss(pred, target, z_pred, z_target, mouth_mask, lips_mask=None):
        seen["mouth_mask"], seen["lips_mask"] = mouth_mask, lips_mask
        return {"total": (pred - target).abs().mean()}

    trainer.criterion = MagicMock(side_effect=loss)
    batch = _batches(1, batch_size=16)[0]
    pairs = trainer._pseudo_pairs(batch, generator=torch.Generator().manual_seed(0))
    trainer._losses(trainer.L_theta, pairs)

    synthetic = pairs["synthetic_target"]
    assert synthetic.any() and (~synthetic).any()
    assert seen["mouth_mask"][synthetic].sum() == 0 and seen["lips_mask"][synthetic].sum() == 0
    assert torch.equal(seen["mouth_mask"][~synthetic], pairs["edit_mask"][~synthetic])


# --------------------------------------------------------------------------- validation and EMA

def test_validation_gives_the_same_losses_every_time(tmp_path):
    trainer = _trainer(tmp_path)
    batches = _batches(3)
    first, second = trainer.val_epoch(batches), trainer.val_epoch(batches)
    assert first == second
    assert set(first) == {"live", "ema"}


def test_the_ema_starts_as_l_theta_and_shares_its_vae(tmp_path):
    trainer = _trainer(tmp_path)
    assert trainer.ema_editor.vae is trainer.L_theta.vae
    assert trainer.ema_editor.unet.weight is not trainer.L_theta.unet.weight
    assert torch.equal(trainer.ema_editor.unet.weight, trainer.L_theta.unet.weight)
    assert not any(p.requires_grad for p in trainer.ema_editor.parameters())


def test_a_copy_sharing_the_vae_copies_everything_else():
    editor = _TinyEditor()
    copy = _copy_sharing_vae(editor)
    assert copy.vae is editor.vae
    assert copy.unet.weight is not editor.unet.weight and torch.equal(copy.unet.weight, editor.unet.weight)
    assert copy.editor_mask == editor.editor_mask


def test_ema_needs_its_decay(tmp_path):
    with pytest.raises(ValueError, match="ema_decay"):
        _trainer(tmp_path, ema_decay=None)


def test_the_loop_keeps_the_best_and_the_ema_of_every_nth_epoch(tmp_path, monkeypatch):
    saved = []

    def save(model, optimizer, epoch, checkpoint_dir, filename, extra_state=None):
        saved.append((filename, epoch, model, extra_state))
        return Path(checkpoint_dir) / filename

    monkeypatch.setattr(lipschange_trainer, "save_visual_editor", save)
    trainer = _trainer(tmp_path, keep_ema_every_n_epochs=2, total_epochs=3,
                       provenance={"character": "synth", LIPS_ENCODER_SHA256_KEY: "abc"})
    trainer.train(_batches(2), _batches(1, seed=1), epochs=3)

    names = [name for name, *_ in saved]
    assert "lipschange_best.pt" in names and "lipschange_ema_best.pt" in names
    assert [n for n in names if n.startswith("lipschange_ema_epoch")] == [
        "lipschange_ema_epoch001.pt", "lipschange_ema_epoch002.pt"]
    assert [n for n in names if n.startswith("lipschange_latest")] == [
        f"lipschange_latest_epoch{e:03d}.pt" for e in range(3)]
    for name, _, model, extra in saved:
        assert (model is trainer.ema_editor) == ("_ema_" in name)
        assert extra["character"] == "synth" and extra[LIPS_ENCODER_SHA256_KEY] == "abc"
        assert extra[PAIR_MODE_KEY] == PAIRS_SYNTHETIC
        assert "total" in extra["val_losses"]


# --------------------------------------------------------------------------- real pairs

def test_real_pairs_take_the_batchs_input_a_s_own_z_lips_and_a_as_the_target(tmp_path):
    trainer = _trainer(tmp_path, pair_mode=PAIRS_REAL)
    batch = _real_batches(1)[0]
    pairs = trainer._real_pairs(batch)

    z_a = trainer.encoder(batch["blendshapes"], batch["target"], batch["mouth_mask"])
    z_source = trainer.encoder(batch["blendshapes"], batch["source"], batch["mouth_mask"])
    assert torch.equal(pairs["source"], batch["source"])
    assert torch.equal(pairs["target"], batch["target"])
    assert torch.allclose(pairs["z_lips"], z_a) and not torch.allclose(pairs["z_lips"], z_source)
    assert torch.equal(pairs["reference"], batch["reference"])
    assert torch.equal(pairs["lips_mask"], batch["lips_mask"])
    assert torch.equal(pairs["edit_mask"][:, 0].bool(), torch.from_numpy(_region()).expand(4, -1, -1))
    assert not pairs["synthetic_target"].any()


def test_a_real_pair_training_step_trains_l_theta_on_a_without_r_phi(tmp_path):
    trainer = _trainer(tmp_path, pair_mode=PAIRS_REAL)
    assert trainer.R_phi is None, "R_φ only initialises L_θ"
    seen = {}

    def loss(pred, target, z_pred, z_target, mouth_mask, lips_mask=None):
        seen["target"], seen["mouth_mask"] = target, mouth_mask
        return {"total": (pred - target).abs().mean() + (z_pred - z_target).abs().mean()}

    trainer.criterion = MagicMock(side_effect=loss)
    batch = _real_batches(1)[0]
    before = trainer.L_theta.unet.weight.detach().clone()
    losses = trainer.train_epoch([batch])

    assert torch.isfinite(torch.tensor(losses["total"]))
    assert not torch.equal(trainer.L_theta.unet.weight, before)
    assert torch.equal(seen["target"], batch["target"])
    assert torch.equal(seen["mouth_mask"][:, 0].bool(), torch.from_numpy(_region()).expand(4, -1, -1))


def test_real_pair_validation_gives_the_same_losses_every_time(tmp_path):
    trainer = _trainer(tmp_path, pair_mode=PAIRS_REAL)
    batches = _real_batches(3)
    assert trainer.val_epoch(batches) == trainer.val_epoch(batches)


def test_real_pairs_refuse_a_landmark_mask_r_phi(tmp_path):
    with pytest.raises(ValueError, match="landmark mask"):
        _trainer(tmp_path, r_phi_mask=LANDMARK_EDITOR_MASK, pair_mode=PAIRS_REAL)


def test_real_pairs_refuse_the_asymmetric_loss(tmp_path):
    with pytest.raises(ValueError, match="real pairs have none"):
        _trainer(tmp_path, pair_mode=PAIRS_REAL, asymmetric_pixel_loss=True)


def test_an_unknown_pair_mode_is_refused(tmp_path):
    with pytest.raises(ValueError, match="pair mode"):
        _trainer(tmp_path, pair_mode="donor")


def test_a_batch_without_a_source_is_refused_by_real_pairs(tmp_path):
    trainer = _trainer(tmp_path, pair_mode=PAIRS_REAL)
    with pytest.raises(ValueError, match="RealPairDataset"):
        trainer._real_pairs(_batches(1)[0])


def test_every_real_pair_checkpoint_records_its_pair_mode(tmp_path, monkeypatch):
    saved = []

    def save(model, optimizer, epoch, checkpoint_dir, filename, extra_state=None):
        saved.append(extra_state)
        return Path(checkpoint_dir) / filename

    monkeypatch.setattr(lipschange_trainer, "save_visual_editor", save)
    trainer = _trainer(tmp_path, pair_mode=PAIRS_REAL, keep_ema_every_n_epochs=1, total_epochs=2)
    trainer.train(_real_batches(2), _real_batches(1, seed=1), epochs=2)
    assert saved and all(extra[PAIR_MODE_KEY] == PAIRS_REAL for extra in saved)


# --------------------------------------------------------------------------- epochs of a fixed length

class _Samples(Dataset):
    """Samples of one seeded batch, one by one, recording which are loaded."""

    def __init__(self, n):
        self.batch = _batches(1, batch_size=n)[0]
        self.seen = []

    def __len__(self):
        return len(self.batch["target"])

    def __getitem__(self, i):
        self.seen.append(i)
        return {key: value[i] for key, value in self.batch.items()}


def test_each_epoch_trains_its_own_draw_of_epoch_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(lipschange_trainer, "save_visual_editor",
                        lambda model, optimizer, epoch, checkpoint_dir, filename, extra_state=None: None)
    samples = _Samples(12)
    sampler = EpochSampler(len(samples), 4, seed=3)
    trainer = _trainer(tmp_path, total_epochs=2)
    trainer.train(DataLoader(samples, batch_size=2, sampler=sampler, drop_last=True), _batches(1, seed=1), epochs=2)
    assert samples.seen == sampler.epoch_draw(0).tolist() + sampler.epoch_draw(1).tolist()
    assert samples.seen[:4] != samples.seen[4:]


# --------------------------------------------------------------------------- pairing (provenance)

def _write(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_a_stage1_editor_goes_with_the_encoder_of_its_own_tag(tmp_path):
    editor = _write(tmp_path / "visual_editor_ema_epoch039.pt", b"editor")
    own = _write(tmp_path / "lips_encoder_ema_epoch039.pt", b"encoder 39")
    other = _write(tmp_path / "lips_encoder_best.pt", b"encoder best")
    copy = _write(tmp_path / "elsewhere" / "lips_encoder_ema_epoch039.pt", b"encoder 39")

    assert paired_lips_encoder(editor) == own
    assert editor_lips_encoder(editor) == own
    check_lips_encoder_pair(editor, own)
    check_lips_encoder_pair(editor, copy)  # the same bytes elsewhere
    with pytest.raises(ValueError, match="not the lips encoder"):
        check_lips_encoder_pair(editor, other)


def test_a_stage1_editor_without_its_encoder_is_refused(tmp_path):
    editor = _write(tmp_path / "visual_editor_best.pt", b"editor")
    with pytest.raises(FileNotFoundError, match="lips_encoder_best.pt"):
        paired_lips_encoder(editor)
    with pytest.raises(ValueError, match="visual_editor_"):
        paired_lips_encoder(_write(tmp_path / "model.pt", b"x"))


def test_a_lipschange_editor_goes_with_the_encoder_it_records(tmp_path):
    encoder = _write(tmp_path / "lips_encoder_ema_epoch039.pt", b"encoder 39")
    other = _write(tmp_path / "lips_encoder_best.pt", b"encoder best")
    editor = tmp_path / "lipschange_ema_best.pt"
    record = lips_encoder_record(encoder)
    assert record == {LIPS_ENCODER_FILE_KEY: encoder.name, LIPS_ENCODER_SHA256_KEY: file_sha256(encoder)}

    assert editor_lips_encoder(editor, record) == encoder
    check_lips_encoder_pair(editor, encoder, record)
    with pytest.raises(ValueError, match="not the lips encoder"):
        check_lips_encoder_pair(editor, other, record)
    with pytest.raises(ValueError, match="does not record"):
        check_lips_encoder_pair(editor, encoder, {})


# --------------------------------------------------------------------------- the run's checks

def _stage1_run(tmp_path):
    run = tmp_path / "run"
    editor = _write(run / "visual_editor_ema_epoch039.pt", b"editor")
    _write(run / "lips_encoder_ema_epoch039.pt", b"encoder 39")
    _write(run / "lips_encoder_best.pt", b"encoder best")
    return editor


def test_a_run_into_a_directory_with_lipschange_checkpoints_is_refused(tmp_path):
    from flash_lips.scripts.training.train_lipschange import train_lipschange

    out = tmp_path / "out"
    _write(out / "lipschange_best.pt", b"x")
    with pytest.raises(FileExistsError, match="new directory"):
        train_lipschange("synth", _stage1_run(tmp_path), tmp_path, out, epochs=1, batch_size=2, lr=1e-4,
                         keep_ema_every_n_epochs=1)


_CROP = Crop.placed(PIPELINE_CONFIG.DEFAULT_FACE_ALIGNMENT, PIPELINE_CONFIG.DEFAULT_FACE_SIZE)


_REAL_PAIRS_RECORD = {"real_pairs": {"donor_min_gap_frames": 25}}


# The datasets of a patched run: _DATASET_SIZE frames, the val split's of two videos
_DATASET_SIZE = 8
_VAL_VIDEOS = np.repeat([0, 1], _DATASET_SIZE // 2)
_RUN_SEED = 5


def _patched_run(tmp_path, monkeypatch, character_mask, editor_mask, editor_crop=_CROP, **run_options):
    """train_lipschange with R_φ recording editor_mask and editor_crop, and a character
    whose mask is character_mask and whose crop is the default; returns what reached
    LipsChangeTrainer.from_reconstruction_checkpoint, with the loaders the trainer trained
    with ("train_loader", "val_loader"), and the dataset class of the run's pair mode
    (run_options: train_lipschange's options)."""
    from flash_lips.scripts.training import train_lipschange as module

    dataset = MagicMock()
    dataset.editor_mask = character_mask
    dataset.crop = _CROP
    dataset.__len__.return_value = _DATASET_SIZE
    dataset.sample_videos = _VAL_VIDEOS
    dataset.record.return_value = _REAL_PAIRS_RECORD
    datasets, real_pair_datasets = MagicMock(return_value=dataset), MagicMock(return_value=dataset)
    monkeypatch.setattr("flash_lips.scripts.data.visual_editor_dataset.VisualEditorDataset", datasets)
    monkeypatch.setattr("flash_lips.scripts.data.real_pairs.RealPairDataset", real_pair_datasets)
    monkeypatch.setattr("flash_lips.scripts.models.visual_editor.read_editor_mask", lambda path: editor_mask)
    monkeypatch.setattr("flash_lips.scripts.models.provenance.read_extra_state", lambda path: crop_record(editor_crop))
    built = {}
    trainer = MagicMock()

    def factory(**kwargs):
        built.update(kwargs)
        return trainer

    monkeypatch.setattr(lipschange_trainer.LipsChangeTrainer, "from_reconstruction_checkpoint", factory)
    module.train_lipschange("synth", _stage1_run(tmp_path), tmp_path, tmp_path / "out", epochs=1, batch_size=2,
                            lr=1e-4, keep_ema_every_n_epochs=1, seed=_RUN_SEED, **run_options)
    built["train_loader"], built["val_loader"] = trainer.train.call_args.args[:2]
    real = run_options.get("pair_mode") == PAIRS_REAL
    if real:
        assert not datasets.called
    else:
        assert not real_pair_datasets.called
    return built, real_pair_datasets if real else datasets


def test_the_run_uses_r_phis_mask_and_encoder_and_records_them(tmp_path, monkeypatch):
    mask = EditorMask.fixed(_region(), name="fixed_rectangle_raised16")
    built, datasets = _patched_run(tmp_path, monkeypatch, character_mask=mask, editor_mask=mask)

    assert {c.kwargs["editor_mask"] for c in datasets.call_args_list} == {"fixed_rectangle_raised16"}
    encoder = tmp_path / "run" / "lips_encoder_ema_epoch039.pt"
    assert built["lips_encoder_checkpoint"] == encoder
    assert (tmp_path / "out" / encoder.name).read_bytes() == encoder.read_bytes()
    provenance = built["provenance"]
    assert provenance[LIPS_ENCODER_FILE_KEY] == encoder.name
    assert provenance[LIPS_ENCODER_SHA256_KEY] == file_sha256(encoder)
    assert provenance["character"] == "synth" and provenance["seed"] == _RUN_SEED
    assert provenance[CROP_KEY] == _CROP.as_record()
    assert built["val_seed"] == _RUN_SEED and built["ema_decay"] is not None
    assert built["pair_mode"] == PAIRS_SYNTHETIC and "real_pairs" not in provenance


def test_by_default_a_run_trains_on_train_txt_in_one_pass_and_validates_on_every_val_frame(tmp_path, monkeypatch):
    mask = EditorMask.fixed(_region(), name="fixed_rectangle")
    for pair_mode in (PAIRS_SYNTHETIC, PAIRS_REAL):
        built, datasets = _patched_run(tmp_path / pair_mode, monkeypatch, character_mask=mask, editor_mask=mask,
                                       pair_mode=pair_mode)
        assert {c.kwargs["train_split"] for c in datasets.call_args_list} == {FILES.TRAIN_SPLIT}
        assert isinstance(built["train_loader"].sampler, RandomSampler)
        # Every val frame, in one fixed random order
        order = torch.randperm(_DATASET_SIZE, generator=torch.Generator().manual_seed(_RUN_SEED)).tolist()
        assert built["val_loader"].dataset.indices == order
        provenance = built["provenance"]
        assert provenance["train_split"] == FILES.TRAIN_SPLIT
        assert provenance["epoch_samples"] is None and provenance["val_samples"] is None


def test_a_run_takes_its_training_split_epoch_length_and_validation_subset(tmp_path, monkeypatch):
    mask = EditorMask.fixed(_region(), name="fixed_rectangle")
    built, datasets = _patched_run(tmp_path, monkeypatch, character_mask=mask, editor_mask=mask, pair_mode=PAIRS_REAL,
                                   train_split="train_2009_2011.txt", epoch_samples=6, val_samples=4)

    assert {c.kwargs["train_split"] for c in datasets.call_args_list} == {"train_2009_2011.txt"}
    sampler = built["train_loader"].sampler
    assert isinstance(sampler, EpochSampler) and len(sampler) == 6 and sampler.seed == _RUN_SEED
    # The subset spread over the val videos, in one fixed random order
    subset = validation_subset(_VAL_VIDEOS, 4, _RUN_SEED)
    order = torch.randperm(len(subset), generator=torch.Generator().manual_seed(_RUN_SEED)).numpy()
    indices = built["val_loader"].dataset.indices
    assert indices == subset[order].tolist() and sorted(indices) == subset.tolist()
    assert np.bincount(_VAL_VIDEOS[indices]).tolist() == [2, 2]
    provenance = built["provenance"]
    assert (provenance["train_split"], provenance["epoch_samples"], provenance["val_samples"]) == (
        "train_2009_2011.txt", 6, 4)


def test_an_epoch_longer_than_the_training_split_is_refused(tmp_path, monkeypatch):
    mask = EditorMask.fixed(_region(), name="fixed_rectangle")
    with pytest.raises(ValueError, match="--epoch-samples"):
        _patched_run(tmp_path, monkeypatch, character_mask=mask, editor_mask=mask, epoch_samples=_DATASET_SIZE + 1)


def test_the_command_line_passes_the_training_split_and_the_budget(monkeypatch):
    from flash_lips.scripts.training import train_lipschange as module

    called = {}
    monkeypatch.setattr(module, "train_lipschange", lambda **kwargs: called.update(kwargs))
    required = ["train_lipschange", "--character", "synth", "--reconstruction-checkpoint", "r.pt", "--output-dir", "out"]
    monkeypatch.setattr(sys, "argv", required)
    module.main()
    assert (called["train_split"], called["epoch_samples"], called["val_samples"]) == (FILES.TRAIN_SPLIT, None, None)
    monkeypatch.setattr(sys, "argv", required + ["--train-split", "train_2009_2011.txt", "--epoch-samples", "5688",
                                                 "--val-samples", "750"])
    module.main()
    assert (called["train_split"], called["epoch_samples"], called["val_samples"]) == ("train_2009_2011.txt", 5688, 750)


def test_a_real_pair_run_builds_real_pair_datasets_and_records_them(tmp_path, monkeypatch):
    mask = EditorMask.fixed(_region(), name="fixed_rectangle")
    built, datasets = _patched_run(tmp_path, monkeypatch, character_mask=mask, editor_mask=mask,
                                   pair_mode=PAIRS_REAL)

    assert {c.kwargs["split"] for c in datasets.call_args_list} == {"train", "val"}
    assert {c.kwargs["editor_mask"] for c in datasets.call_args_list} == {"fixed_rectangle"}
    assert built["pair_mode"] == PAIRS_REAL
    assert built["provenance"]["real_pairs"] == _REAL_PAIRS_RECORD["real_pairs"]


def test_a_real_pair_run_refuses_a_landmark_mask_r_phi(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="landmark mask"):
        _patched_run(tmp_path, monkeypatch, character_mask=LANDMARK_EDITOR_MASK, editor_mask=LANDMARK_EDITOR_MASK,
                     pair_mode=PAIRS_REAL)


def test_a_real_pair_run_refuses_the_asymmetric_loss(tmp_path, monkeypatch):
    mask = EditorMask.fixed(_region(), name="fixed_rectangle")
    with pytest.raises(ValueError, match="real pairs have none"):
        _patched_run(tmp_path, monkeypatch, character_mask=mask, editor_mask=mask,
                     pair_mode=PAIRS_REAL, asymmetric_pixel_loss=True)


def test_an_r_phi_of_another_crop_is_refused(tmp_path, monkeypatch):
    mask = EditorMask.fixed(_region(), name="fixed_rectangle_raised16")
    with pytest.raises(ValueError, match="was trained on frames cut with the crop"):
        _patched_run(tmp_path, monkeypatch, character_mask=mask, editor_mask=mask,
                     editor_crop=Crop.placed(PIPELINE_CONFIG.DEFAULT_FACE_ALIGNMENT, 320))


def test_a_character_with_another_region_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="not those R_φ was trained on"):
        _patched_run(tmp_path, monkeypatch,
                     character_mask=EditorMask.fixed(_region(top=127), name="fixed_rectangle_raised16"),
                     editor_mask=EditorMask.fixed(_region(top=130), name="fixed_rectangle_raised16"))


def test_the_loader_gives_each_editor_its_own_encoder(tmp_path, monkeypatch):
    from flash_lips.scripts.models import character_loader

    loaded = []
    monkeypatch.setattr(character_loader, "load_models", lambda editor, encoder, device=None: loaded.append((editor, encoder)))
    stage1 = tmp_path / "stage1"
    _write(stage1 / "visual_editor_ema_best.pt", b"editor")
    own = _write(stage1 / "lips_encoder_ema_best.pt", b"encoder ema best")
    _write(stage1 / "lips_encoder_best.pt", b"encoder best")
    character_loader.load_character_models(stage1)
    assert loaded[-1] == (stage1 / "visual_editor_ema_best.pt", own)

    lipschange = tmp_path / "lipschange"
    encoder = _write(lipschange / "lips_encoder_ema_epoch039.pt", b"encoder 39")
    lipschange.mkdir(exist_ok=True)
    torch.save({"extra_state": lips_encoder_record(encoder)}, lipschange / "lipschange_ema_best.pt")
    character_loader.load_character_models(lipschange)
    assert loaded[-1] == (lipschange / "lipschange_ema_best.pt", encoder)
