"""
Tests for the latent cache (data/latent_cache.py, training.latent_cache): the VAE latents
a run encodes on first use, kept per character for later steps and runs.

Covers:
- a character with a borrowed fixed region and no pre-computed latents trains with the
  cache: its samples carry the cached latents and their flags, the trainer encodes the
  missing ones and stores them, and once filled the cache gives the samples the latents
  precompute_latents stores, which are the encoded latents rounded to fp16
- a row one process writes is read by another, whose maps were opened before (a separate
  process and a DataLoader worker); processes that open a new cache at once create it once;
  a lock held without a record stops the wait with an error
- the flags: a row counts when written and flagged, an all-zero row as not written, and the
  flipped files are apart from the unflipped ones
- a cache of another region, of other frames, and a landmark mask are refused
- the encodes per step: with the cache, only the missing latents of the keys the step uses,
  never more than without it; with a full cache none but the blurred reference's; the live
  and EMA validations encode once between them
- with the option off, or where pre-computed latents exist, the samples and the trainer's
  inputs are what they are without the cache
"""

import multiprocessing
import pickle
import shutil
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG, FileNames as FILES
from flash_lips.scripts.data.crop import Crop
from flash_lips.scripts.data.editor_mask_files import borrow_region, load_editor_mask, region_files
from flash_lips.scripts.data.latent_cache import (
    BLOCK_VALUES,
    CACHED_SUFFIX,
    FLIPPED_KEY,
    FULL,
    LATENT_KEYS,
    MASKED,
    REFERENCE_KEY,
    LatentCache,
    PartialLatents,
    whole_row,
)
from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG, VISUAL_EDITOR_CONFIG
from flash_lips.scripts.models.editor_mask import (
    EDITOR_MASK_FIXED,
    EDITOR_MASK_LANDMARKS,
    LANDMARK_EDITOR_MASK,
    EditorMask,
)
from flash_lips.scripts.preprocessing.precompute_latents import precompute_latents
from flash_lips.scripts.tests.test_editor_mask import FRAMES, NAME, SIZE, _borrowing_pair, _region, _without
from flash_lips.scripts.tests.test_precompute_latents import _MirrorBlindEncoder
from flash_lips.scripts.tests.test_stage1_trainer import _ColourLipsEncoder, _L1, _Recorder
from flash_lips.scripts.training.stage1_trainer import Stage1Trainer
from flash_lips.scripts.training.training_strategy import (
    ALTERNATING_CROSS_FRACTION,
    CrossReconStrategy,
    MixedStrategy,
    SelfReconStrategy,
    vae_latents,
)

CPU = torch.device("cpu")
M = FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM
BATCH = 4
# The strategy inputs of the latents, by the dataset's keys
INPUT_KEYS = {"z_target": "z_gt", "z_target_masked": "z_gt_masked",
              "z_reference": "z_ref", "z_reference_masked": "z_cross_input"}
# The latents each kind of step uses: self-reconstruction (with a clear or a blurred
# reference, whose latent is encoded from the blurred image) and cross-reconstruction
SELF_KEYS = ("z_target", "z_target_masked", "z_reference")
SELF_BLURRED_KEYS = ("z_target", "z_target_masked")
CROSS_KEYS = ("z_target", "z_reference", "z_reference_masked")


@pytest.fixture
def mirror_blind_vae(monkeypatch):
    monkeypatch.setattr("flash_lips.scripts.models.VisualEditor", _MirrorBlindEncoder)
    return _MirrorBlindEncoder()


def _borrowing(tmp_path, mirror_blind_vae):
    """A synthetic character with the plain fixed region of another and no latents of its
    own, the frames whose mouth leaves the region out of its splits and pool."""
    source, char_dir = _borrowing_pair(tmp_path, mirror_blind_vae)
    _without(char_dir, borrow_region(char_dir, source, EDITOR_MASK_FIXED).tolist())
    return char_dir


def _dataset(root, split="train", latent_cache=True, editor_mask=EDITOR_MASK_FIXED):
    from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

    return VisualEditorDataset(NAME, root, split=split, editor_mask=editor_mask, latent_cache=latent_cache)


def _images(inputs):
    """The images of each latent input: the cross-reconstruction input is the masked reference."""
    return {"z_gt": inputs["gt_frame"], "z_gt_masked": inputs["gt_frame_masked"], "z_ref": inputs["ref_frame"],
            "z_cross_input": inputs["ref_frame"] * (1.0 - inputs["ref_editor_mask"])}


def _complete(inputs, encoder):
    """Every latent input completed, as a strategy that uses all four would."""
    images = _images(inputs)
    return {key: vae_latents(encoder, images[key], inputs[key]) for key in images}


def _host_trainer(latent_cache, device=CPU):
    """A trainer of a device and a latent cache alone: its _batch_to_device and _write_latents."""
    trainer = Stage1Trainer.__new__(Stage1Trainer)
    trainer.device, trainer.latent_cache, trainer._unwritten_latents = device, latent_cache, []
    return trainer


def _crop():
    return Crop.placed(PIPELINE_CONFIG.DEFAULT_FACE_ALIGNMENT, SIZE)


def _cache(tmp_path, region=None, frames=FRAMES):
    mask = EditorMask.fixed(_region() if region is None else region, EDITOR_MASK_FIXED)
    return LatentCache(tmp_path / NAME, mask, _crop(), frames, "2026-12-15T00:00:00")


def _rows(cache, n, value=0.5):
    """(n, 4, S/8, S/8) fp16 rows, each of its own value."""
    return np.stack([np.full(cache.shape[1:], value * (i + 1), dtype=np.float16) for i in range(n)])


class _CountingEditor(nn.Module):
    """The visual editor's call signature, with the mirror-blind stand-in for the VAE's
    encode (4 channels at 1/8 of the side); counts the images it encodes."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 3, padding=1)
        self.lips = nn.Linear(M, 3)
        self.encoded = 0

    def encode(self, images, deterministic=True):
        self.encoded += len(images)
        return _MirrorBlindEncoder().encode(images)

    def forward(self, masked, reference, z_lips, ref_mouth_mask=None, z_masked=None, z_ref=None,
                return_latent=False):
        image = masked + self.conv(reference) + self.lips(z_lips)[:, :, None, None]
        return SimpleNamespace(image=image, z_out=z_masked + z_ref)


class _Losses(_L1):
    """Plain L1 terms, with the key the training loop's progress bar shows."""

    def forward(self, *args):
        losses = super().forward(*args)
        return {**losses, "l1_pixel_masked": losses["total"]}

    def compute_cross_recon_losses(self, **kwargs):
        losses = super().compute_cross_recon_losses(**kwargs)
        return {**losses, "l1_pixel_masked": losses["total"]}


def _trainer(tmp_path, strategy, latent_cache, use_ema=False):
    torch.manual_seed(0)
    lips_encoder, editor = _ColourLipsEncoder(), _CountingEditor()
    trainer = Stage1Trainer(
        lips_encoder, editor, criterion=_Losses(),
        optimizer=torch.optim.AdamW(list(lips_encoder.parameters()) + list(editor.parameters())),
        device=CPU, output_dir=tmp_path / "out", training_strategy=strategy,
        use_amp=False, use_ema=use_ema, total_epochs=1, latent_cache=latent_cache,
    )
    if trainer.writer is not None:
        trainer.writer.close()
    trainer.writer = _Recorder()
    return trainer


# --------------------------------------------------------------------------- a run with the cache

class TestARunWithTheCache:

    def test_the_trainer_fills_the_cache_and_the_samples_then_hold_the_stored_latents(self, tmp_path, mirror_blind_vae):
        char_dir = _borrowing(tmp_path, mirror_blind_vae)
        stored_root = tmp_path / "stored"
        shutil.copytree(char_dir, stored_root / NAME)
        precompute_latents(NAME, stored_root, device=CPU, editor_mask=EDITOR_MASK_FIXED)

        cached = _dataset(tmp_path)
        assert cached.latent_cache is not None and not cached.has_precomputed_latents
        assert set(cached.latent_cache.filled_counts().values()) == {0}
        trainer = _host_trainer(cached.latent_cache)
        for batch in DataLoader(cached, batch_size=BATCH):
            inputs = trainer._batch_to_device(batch)
            assert all(isinstance(inputs[key], PartialLatents) for key in INPUT_KEYS.values())
            images = _images(inputs)
            for key, latents in _complete(inputs, mirror_blind_vae).items():
                encoded = mirror_blind_vae.encode(images[key])
                # The encoded latents, rounded to fp16 as the cache keeps them
                assert torch.equal(latents, encoded.half().float())
                torch.testing.assert_close(latents, encoded, rtol=1e-3, atol=1e-3)
        trainer._write_latents()
        assert all(count > 0 for count in cached.latent_cache.filled_counts().values())

        # The same draws again: every latent is read, and is the one precompute_latents stores
        again, stored = _dataset(tmp_path), _dataset(stored_root)
        assert stored.latent_cache is None and stored.has_precomputed_latents
        for i in range(len(again)):
            item, expected = again[i], stored[i]
            assert torch.equal(item["reference"], expected["reference"])
            for key in LATENT_KEYS:
                assert item[key + CACHED_SUFFIX], (i, key)
                assert torch.equal(item[key], expected[key]), (i, key)

    def test_a_sample_carries_zeros_and_flags_where_the_cache_holds_nothing(self, tmp_path, mirror_blind_vae):
        _borrowing(tmp_path, mirror_blind_vae)
        dataset = _dataset(tmp_path)
        item = dataset[0]
        for key in LATENT_KEYS:
            assert item[key + CACHED_SUFFIX] is False
            assert item[key].shape == dataset.latent_cache.shape[1:] and not item[key].any()
        assert isinstance(item[FLIPPED_KEY], bool) and item[REFERENCE_KEY] in dataset.ref_indices

    def test_the_flipped_samples_read_and_fill_the_flipped_files(self, tmp_path, mirror_blind_vae):
        _borrowing(tmp_path, mirror_blind_vae)
        dataset = _dataset(tmp_path)
        trainer = _host_trainer(dataset.latent_cache)
        batch = next(iter(DataLoader(dataset, batch_size=len(dataset))))
        flipped = batch[FLIPPED_KEY].numpy()
        assert flipped.any() and not flipped.all()
        latents = _complete(trainer._batch_to_device(batch), mirror_blind_vae)
        trainer._write_latents()
        cache = dataset.latent_cache
        for position, frame in enumerate(batch["frame_idx"].tolist()):
            row = cache.lookup(FULL, frame, bool(flipped[position]))
            assert np.array_equal(row, latents["z_gt"][position].half().numpy())
            target = dataset._load_frame(frame)
            image = target.flip(-1) if flipped[position] else target
            assert torch.equal(torch.from_numpy(row).float(), mirror_blind_vae.encode(image[None])[0].half().float())

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_latents_encoded_on_the_gpu_reach_the_cache(self, tmp_path, mirror_blind_vae):
        _borrowing(tmp_path, mirror_blind_vae)
        dataset = _dataset(tmp_path)
        trainer = _host_trainer(dataset.latent_cache, device=torch.device("cuda"))
        batch = next(iter(DataLoader(dataset, batch_size=BATCH)))
        latents = _complete(trainer._batch_to_device(batch), mirror_blind_vae)
        assert len(trainer._unwritten_latents) == len(INPUT_KEYS)
        trainer._write_latents()
        flipped = batch[FLIPPED_KEY].tolist()
        for position, frame in enumerate(batch["frame_idx"].tolist()):
            row = dataset.latent_cache.lookup(FULL, frame, flipped[position])
            assert np.array_equal(row, latents["z_gt"][position].half().cpu().numpy())

    def test_the_trainer_needs_the_cache_to_store_in(self, tmp_path, mirror_blind_vae):
        _borrowing(tmp_path, mirror_blind_vae)
        batch = next(iter(DataLoader(_dataset(tmp_path), batch_size=BATCH)))
        with pytest.raises(ValueError, match="latent_cache"):
            _host_trainer(None)._batch_to_device(batch)

    def test_a_run_trains_and_validates_with_the_cache(self, tmp_path, mirror_blind_vae):
        from flash_lips.scripts.training.train_stage1 import make_datasets
        from omegaconf import OmegaConf

        _borrowing(tmp_path, mirror_blind_vae)
        cfg = OmegaConf.create({"run": {"character": NAME, "data_root": str(tmp_path), "seed": 42},
                                "training": {"editor_mask": EDITOR_MASK_FIXED, "latent_cache": True}})
        train, val = make_datasets(cfg)
        assert train.latent_cache is not None and val.latent_cache is not None
        trainer = _trainer(tmp_path, MixedStrategy(ALTERNATING_CROSS_FRACTION, sigma_max=15.0, corrupt_probability=0.5),
                           train.latent_cache, use_ema=True)
        trainer.train_epoch(DataLoader(train, batch_size=BATCH))
        assert trainer.visual_editor.encoded > 0
        assert all(count > 0 for count in train.latent_cache.filled_counts().values())

        # The live and the EMA validations: the first encodes what the cache lacks, the second nothing
        loader = DataLoader(val, batch_size=BATCH)
        trainer.validate(loader)
        trainer.validate_ema(loader)
        assert trainer.visual_editor.encoded > 0 and trainer.ema_visual_editor.encoded == 0
        trainer.visual_editor.encoded = 0
        trainer.validate(loader)
        assert trainer.visual_editor.encoded == 0


# --------------------------------------------------------------------------- the encodes per step

def _step_encodes(trainer, strategy, inputs, batch_idx, seed, without_cache):
    """The images the editor encodes in one training step of the strategy, with its latent
    inputs as given or (without_cache) None, as a run without the cache has them."""
    if without_cache:
        inputs = {**inputs, **{key: None for key in INPUT_KEYS.values()}}
    editor = trainer.visual_editor
    editor.encoded = 0
    torch.manual_seed(seed)
    strategy.compute_losses(batch_idx=batch_idx, epoch=0, lips_encoder=trainer.lips_encoder, visual_editor=editor,
                            criterion=trainer.criterion, device=CPU, **inputs)
    return editor.encoded


@pytest.mark.parametrize("kind", ["self", "self_blurred", "cross", "mixed"])
def test_a_step_encodes_only_the_missing_latents_it_uses(tmp_path, mirror_blind_vae, kind):
    _borrowing(tmp_path, mirror_blind_vae)
    strategy = {
        "self": SelfReconStrategy(sigma_max=0.0),
        "self_blurred": SelfReconStrategy(sigma_max=15.0, corrupt_probability=1.0),
        "cross": CrossReconStrategy(),
        "mixed": MixedStrategy(ALTERNATING_CROSS_FRACTION, sigma_max=0.0),
    }[kind]

    def used(batch_idx):
        if kind == "mixed":
            return CROSS_KEYS if strategy.is_cross_batch(batch_idx, 0) else SELF_KEYS
        return {"self": SELF_KEYS, "self_blurred": SELF_BLURRED_KEYS, "cross": CROSS_KEYS}[kind]

    blurred = BATCH if kind == "self_blurred" else 0
    for full in (False, True):
        # The same draws on both passes: the second finds every latent the first stored
        dataset = _dataset(tmp_path)
        trainer = _trainer(tmp_path, strategy, dataset.latent_cache)
        for batch_idx, batch in enumerate(DataLoader(dataset, batch_size=BATCH, drop_last=True)):
            inputs = trainer._batch_to_device(batch)
            without = _step_encodes(trainer, strategy, inputs, batch_idx, batch_idx, without_cache=True)
            encodes = _step_encodes(trainer, strategy, inputs, batch_idx, batch_idx, without_cache=False)
            missing = sum(int((~batch[key + CACHED_SUFFIX]).sum()) for key in used(batch_idx))
            assert without == 3 * BATCH
            assert encodes == missing + blurred <= without
            if not full and batch_idx == 0:
                assert encodes == without
            if full:
                assert encodes == blurred
        trainer._write_latents()


# --------------------------------------------------------------------------- processes

def _store_in_another_process(cache, frames, flipped, rows):
    cache.store(MASKED, frames, flipped, rows)


def _open_and_store_at_once(cache, start, frame, value):
    start.wait()
    cache.open()
    cache.store(FULL, [frame], [False], _rows(cache, 1, value))


class TestProcesses:

    def test_another_process_reads_what_one_wrote(self, tmp_path):
        cache = _cache(tmp_path).open()
        assert cache.lookup(MASKED, 4, True) is None  # maps opened before the other process writes
        rows = _rows(cache, 2)
        context = multiprocessing.get_context("spawn")
        process = context.Process(target=_store_in_another_process, args=(cache, [4, 9], [True, False], rows))
        process.start()
        process.join(120)
        assert process.exitcode == 0
        assert np.array_equal(cache.lookup(MASKED, 4, True), rows[0])
        assert np.array_equal(cache.lookup(MASKED, 9, False), rows[1])
        assert cache.lookup(MASKED, 4, False) is None and cache.lookup(FULL, 4, True) is None

    def test_a_dataloader_worker_reads_what_the_trainer_stored(self, tmp_path, mirror_blind_vae):
        _borrowing(tmp_path, mirror_blind_vae)
        dataset = _dataset(tmp_path, split="val")  # the same references and no flips on every pass
        assert len(pickle.loads(pickle.dumps(dataset.latent_cache))._maps) == 0
        loader = DataLoader(dataset, batch_size=BATCH, num_workers=1, persistent_workers=True)
        trainer = _host_trainer(dataset.latent_cache)
        for batch in loader:
            _complete(trainer._batch_to_device(batch), mirror_blind_vae)
        trainer._write_latents()
        for batch in loader:  # the same worker, its maps opened on the first pass
            for key in LATENT_KEYS:
                assert batch[key + CACHED_SUFFIX].all(), key

    def test_processes_that_open_a_new_cache_at_once_create_it_once(self, tmp_path):
        context = multiprocessing.get_context("spawn")
        start = context.Event()
        processes = [context.Process(target=_open_and_store_at_once, args=(_cache(tmp_path), start, frame, value))
                     for frame, value in ((2, 0.25), (6, 0.75))]
        for process in processes:
            process.start()
        start.set()
        for process in processes:
            process.join(120)
            assert process.exitcode == 0
        cache = _cache(tmp_path).open()
        assert np.array_equal(cache.lookup(FULL, 2, False), _rows(cache, 1, 0.25)[0])
        assert np.array_equal(cache.lookup(FULL, 6, False), _rows(cache, 1, 0.75)[0])
        assert not any(cache.lock_file(group).exists() for group in (FULL, MASKED))

    def test_a_process_waits_for_the_one_creating_the_cache(self, tmp_path):
        creator, waiter = _cache(tmp_path), _cache(tmp_path)
        creator.directory.mkdir(parents=True)
        lock = creator.lock_file(FULL)
        lock.write_text("another process\n")
        opened = []
        thread = threading.Thread(target=lambda: opened.append(waiter.open(timeout=60)))
        thread.start()
        thread.join(0.5)
        assert thread.is_alive()  # waiting for the record
        creator._create(FULL)
        creator.store(FULL, [3], [False], _rows(creator, 1))
        lock.unlink()
        thread.join(60)
        assert opened == [waiter]
        assert np.array_equal(waiter.lookup(FULL, 3, False), _rows(creator, 1)[0])

    def test_a_lock_held_without_a_record_stops_the_wait(self, tmp_path):
        cache = _cache(tmp_path)
        cache.directory.mkdir(parents=True)
        cache.lock_file(FULL).write_text("a process that stopped\n")
        with pytest.raises(RuntimeError, match="delete the lock"):
            cache.open(timeout=0.3)


# --------------------------------------------------------------------------- the files

class TestFiles:

    def test_a_row_counts_once_written_and_flagged(self, tmp_path):
        cache = _cache(tmp_path).open()
        side = SIZE // VISUAL_EDITOR_CONFIG.VAE_DOWNSAMPLING
        assert cache.shape == (FRAMES, VISUAL_EDITOR_CONFIG.LATENT_CHANNELS, side, side)
        assert cache.lookup(FULL, 3, False) is None
        rows = _rows(cache, 2)
        cache.store(FULL, [3, 5], [False, True], rows)
        assert np.array_equal(cache.lookup(FULL, 3, False), rows[0]) and cache.lookup(FULL, 3, True) is None
        assert np.array_equal(cache.lookup(FULL, 5, True), rows[1]) and cache.lookup(FULL, 5, False) is None
        assert cache.lookup(MASKED, 3, False) is None
        assert cache.filled_counts() == {cache.data_file(group, flipped).name: int(group == FULL)
                                         for group in (FULL, MASKED) for flipped in (False, True)}
        # A flag whose row never reached the disk, whole or in part: the row is encoded again
        torn = _rows(cache, 1)[0]
        torn.reshape(-1)[-BLOCK_VALUES:] = 0
        data = np.load(cache.data_file(FULL, False), mmap_mode="r+")
        flags = np.load(cache.filled_file(FULL, False), mmap_mode="r+")
        data[8] = torn
        flags[7:9] = 1
        data.flush()
        flags.flush()
        del data, flags
        assert cache.lookup(FULL, 7, False) is None and cache.lookup(FULL, 8, False) is None
        assert whole_row(_rows(cache, 1)[0]) and not whole_row(torn)

    def test_the_rows_are_fp16_and_kept_across_openings(self, tmp_path):
        cache = _cache(tmp_path).open()
        latents = torch.rand(1, *cache.shape[1:])
        cache.store(MASKED, [1], [True], latents.numpy())
        reopened = _cache(tmp_path).open()
        assert reopened.lookup(MASKED, 1, True).dtype == np.float16
        assert np.array_equal(reopened.lookup(MASKED, 1, True), latents[0].half().numpy())
        assert cache.directory == tmp_path / NAME / FILES.LATENTS_DIR / FILES.LATENT_CACHE_DIR
        expected = {(FILES.LATENT_CACHE_FULL, ""), (FILES.LATENT_CACHE_FULL, "_flipped"),
                    (FILES.LATENT_CACHE_MASKED_PATTERN.format(EDITOR_MASK_FIXED), ""),
                    (FILES.LATENT_CACHE_MASKED_PATTERN.format(EDITOR_MASK_FIXED), "_flipped")}
        assert {path.name for path in cache.directory.iterdir()} == (
            {f"{stem}{side}{suffix}" for stem, side in expected for suffix in (".npy", ".filled.npy")}
            | {f"{FILES.LATENT_CACHE_FULL}.json", f"{FILES.LATENT_CACHE_MASKED_PATTERN.format(EDITOR_MASK_FIXED)}.json"})

    def test_another_region_is_refused_and_the_frames_latents_are_kept(self, tmp_path):
        _cache(tmp_path).open().store(FULL, [0], [False], _rows(_cache(tmp_path), 1))
        other = _cache(tmp_path, region=_region(top=140))
        with pytest.raises(ValueError, match="the editor mask region changed"):
            other.open()
        # The frames' latents do not depend on the mask
        other._open_group(FULL, timeout=1.0)
        assert other.lookup(FULL, 0, False) is not None

    def test_a_cache_of_other_frames_is_refused(self, tmp_path):
        _cache(tmp_path).open()
        with pytest.raises(ValueError, match="frames"):
            _cache(tmp_path, frames=FRAMES + 1).open()

    def test_a_landmark_mask_is_refused(self, tmp_path, mirror_blind_vae):
        with pytest.raises(ValueError, match="fixed"):
            LatentCache(tmp_path / NAME, LANDMARK_EDITOR_MASK, _crop(), FRAMES, None)
        _borrowing(tmp_path, mirror_blind_vae)
        with pytest.raises(ValueError, match="fixed"):
            _dataset(tmp_path, editor_mask=EDITOR_MASK_LANDMARKS)


# --------------------------------------------------------------------------- the option off

class TestWithoutTheCache:

    def test_pre_computed_latents_are_read_as_without_the_option(self, tmp_path, mirror_blind_vae):
        _borrowing(tmp_path, mirror_blind_vae)
        precompute_latents(NAME, tmp_path, device=CPU, editor_mask=EDITOR_MASK_FIXED)
        with_option, without = _dataset(tmp_path), _dataset(tmp_path, latent_cache=False)
        assert with_option.latent_cache is None
        for i in range(len(without)):
            item, expected = with_option[i], without[i]
            assert item.keys() == expected.keys()
            for key, value in expected.items():
                assert torch.equal(torch.as_tensor(item[key]), torch.as_tensor(value)), key
        assert not (tmp_path / NAME / FILES.LATENTS_DIR / FILES.LATENT_CACHE_DIR).exists()
        batch = next(iter(DataLoader(with_option, batch_size=BATCH)))
        inputs = _host_trainer(None)._batch_to_device(batch)
        assert all(isinstance(inputs[key], torch.Tensor) for key in INPUT_KEYS.values())

    def test_a_borrowed_region_without_latents_needs_the_option(self, tmp_path, mirror_blind_vae):
        char_dir = _borrowing(tmp_path, mirror_blind_vae)
        with pytest.raises(FileNotFoundError, match="precompute_latents"):
            _dataset(tmp_path, latent_cache=False)
        region = load_editor_mask(char_dir, EDITOR_MASK_FIXED, without_latents=True).region
        region_file, _ = region_files(char_dir / FILES.LATENTS_DIR, EDITOR_MASK_FIXED)
        np.testing.assert_array_equal(region, np.load(region_file).astype(bool))
        assert not (char_dir / FILES.LATENTS_DIR / FILES.LATENT_CACHE_DIR).exists()
