"""
Stage 2 training end to end: a run of one epoch on a synthetic character completes and
writes its latest, best and final checkpoints.

The character is make_synthetic_character's (with its audio, source indices and
metadata.json) and two Stage 2 sequences of 60 frames, one for training and one for
validation. The lips encoder is a freshly initialised FlashLipsEncoder. The DataLoaders
run in the test's process: spawning workers on Windows takes longer than the run.
"""

import torch
from torch.utils.data import DataLoader

from flash_lips.scripts.data.config import CONFIG, FILES
from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder, save_flashlips_encoder
from flash_lips.scripts.tools.make_synthetic_character import make_character
from flash_lips.scripts.training import train_stage2

SEQUENCE = int(CONFIG.DEFAULT_CHUNK_DURATION_SEC * CONFIG.DEFAULT_TARGET_FPS) + 10


def _in_process_loader(dataset, **kwargs):
    kwargs.pop("persistent_workers", None)
    kwargs.pop("prefetch_factor", None)
    return DataLoader(dataset, **{**kwargs, "num_workers": 0})


def test_a_one_epoch_run_writes_its_final_checkpoint(tmp_path, monkeypatch):
    data_root, output_dir = tmp_path / "data", tmp_path / "checkpoints"
    char_dir = make_character(data_root, "synth", frames=2 * SEQUENCE)
    splits = char_dir / FILES.STAGE2_DIR / FILES.SPLITS_DIR
    splits.mkdir(parents=True)
    (splits / FILES.TRAIN_SPLIT).write_text(" ".join(str(i) for i in range(SEQUENCE)) + "\n")
    (splits / FILES.VAL_SPLIT).write_text(" ".join(str(i) for i in range(SEQUENCE, 2 * SEQUENCE)) + "\n")
    torch.manual_seed(0)
    encoder_path = save_flashlips_encoder(
        FlashLipsEncoder(), None, 0, tmp_path / "stage1", filename="lips_encoder_best.pt",
    )
    monkeypatch.setattr(train_stage2, "DataLoader", _in_process_loader)

    train_stage2.train_stage2(
        "synth", data_root=data_root, output_dir=output_dir, lips_encoder_checkpoint=encoder_path,
        epochs=1, batch_size=1, device=torch.device("cpu"), val_interval=1,
    )

    run_dir = output_dir / "synth"
    final = torch.load(run_dir / "audio_pipeline_final.pt", weights_only=True)
    assert final["epoch"] == 0
    assert final["audio_pipeline_state_dict"]
    assert (run_dir / "audio_pipeline_best.pt").exists()
    assert (run_dir / "audio_pipeline_latest_epoch001.pt").exists()
