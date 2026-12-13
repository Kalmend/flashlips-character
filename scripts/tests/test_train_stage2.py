"""
Stage 2 training end to end: a run of one epoch on a synthetic character completes,
writes its latest, best and final checkpoints and records its lips encoder in each;
a second run refuses the same directory; validation gives the same loss twice.

The character is make_synthetic_character's (with its audio, source indices and
metadata.json) and two Stage 2 sequences of 60 frames, one for training and one for
validation. The lips encoder is a freshly initialised FlashLipsEncoder. The DataLoaders
run in the test's process: spawning workers on Windows takes longer than the run.
"""

import pytest
import torch
from torch.utils.data import DataLoader

from flash_lips.scripts.data.audio_predictor_dataset import AudioPredictorDataset
from flash_lips.scripts.data.config import CONFIG, FILES
from flash_lips.scripts.models.audio_encoder import AudioEncoder
from flash_lips.scripts.models.audio_predictor import CHUNK_FRAMES_KEY, AudioPipeline
from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG
from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder, save_flashlips_encoder
from flash_lips.scripts.data.crop import CROP_KEY, character_crop
from flash_lips.scripts.models.provenance import LIPS_ENCODER_SHA256_KEY, crop_record, file_sha256
from flash_lips.scripts.tools.make_synthetic_character import make_character
from flash_lips.scripts.training import train_stage2

SEQUENCE = int(CONFIG.DEFAULT_CHUNK_DURATION_SEC * CONFIG.DEFAULT_TARGET_FPS) + 10


def _in_process_loader(dataset, **kwargs):
    kwargs.pop("persistent_workers", None)
    kwargs.pop("prefetch_factor", None)
    return DataLoader(dataset, **{**kwargs, "num_workers": 0})


@pytest.fixture
def character(tmp_path):
    """(data_root, lips encoder path) of a synthetic character with one train and one
    val sequence."""
    data_root = tmp_path / "data"
    char_dir = make_character(data_root, "synth", frames=2 * SEQUENCE)
    splits = char_dir / FILES.STAGE2_DIR / FILES.SPLITS_DIR
    splits.mkdir(parents=True)
    (splits / FILES.TRAIN_SPLIT).write_text(" ".join(str(i) for i in range(SEQUENCE)) + "\n")
    (splits / FILES.VAL_SPLIT).write_text(" ".join(str(i) for i in range(SEQUENCE, 2 * SEQUENCE)) + "\n")
    torch.manual_seed(0)
    encoder_path = save_flashlips_encoder(
        FlashLipsEncoder(), None, 0, tmp_path / "stage1", filename="lips_encoder_best.pt",
        extra_state=crop_record(character_crop(char_dir)),
    )
    return data_root, encoder_path


def _run(data_root, encoder_path, output_dir):
    train_stage2.train_stage2(
        "synth", encoder_path, output_dir, data_root=data_root,
        epochs=1, batch_size=1, device=torch.device("cpu"), val_interval=1, seed=7,
    )


def test_a_one_epoch_run_writes_its_checkpoints_with_their_encoder(character, tmp_path, monkeypatch):
    data_root, encoder_path = character
    output_dir = tmp_path / "checkpoints"
    monkeypatch.setattr(train_stage2, "DataLoader", _in_process_loader)

    _run(data_root, encoder_path, output_dir)

    final = torch.load(output_dir / "audio_pipeline_final.pt", weights_only=True)
    assert final["epoch"] == 0
    assert final["audio_pipeline_state_dict"]
    for name in ("audio_pipeline_final.pt", "audio_pipeline_best.pt", "audio_pipeline_latest_epoch001.pt"):
        extra = torch.load(output_dir / name, weights_only=True)["extra_state"]
        assert extra[LIPS_ENCODER_SHA256_KEY] == file_sha256(encoder_path)
        assert extra["character"] == "synth"
        assert extra["seed"] == 7
        assert extra[CROP_KEY] == character_crop(data_root / "synth").as_record()
        assert extra[CHUNK_FRAMES_KEY] == int(CONFIG.DEFAULT_CHUNK_DURATION_SEC * CONFIG.DEFAULT_TARGET_FPS)

    with pytest.raises(FileExistsError, match="already holds Stage 2 checkpoints"):
        _run(data_root, encoder_path, output_dir)


def test_a_missing_lips_encoder_is_refused(character, tmp_path):
    data_root, encoder_path = character
    with pytest.raises(FileNotFoundError, match="Lips encoder not found"):
        _run(data_root, encoder_path.with_name("lips_encoder_missing.pt"), tmp_path / "checkpoints")


def test_validation_gives_the_same_loss_twice(character):
    data_root, encoder_path = character
    torch.manual_seed(0)
    pipeline = AudioPipeline(AudioEncoder(), z_lips_dim=FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM)
    encoder = FlashLipsEncoder().eval()
    dataset = AudioPredictorDataset("synth", data_root=data_root, split="val", chunk_overlap=0.0)
    loader = DataLoader(dataset, batch_size=1)
    device = torch.device("cpu")

    first = train_stage2.validation_loss(pipeline, encoder, loader, device, seed=3)
    torch.rand(5)  # the global generator moves on; validation must not follow it
    second = train_stage2.validation_loss(pipeline, encoder, loader, device, seed=3)
    other_seed = train_stage2.validation_loss(pipeline, encoder, loader, device, seed=4)

    assert first == second
    assert first != other_seed
