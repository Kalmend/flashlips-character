"""
The audio-to-video entry point (scripts/inference/audio_to_video.py), end to end with
randomly initialised models.

Covers:
- a two-second clip gives a video of as many frames as the audio has at 25 fps, with the
  audio, from checkpoints written the way the trainers write them
- the .mkv output is lossless: its decoded frames are the frames returned
- the default frame order goes back and forth over a character shorter than the audio, and
  frame_indices of the wrong length raise
- a Stage 2 model trained on another lips encoder than the editor's, or recording none, is
  refused; a LipsChange editor is checked against the encoder it records

The visual editor's VAE is a tiny randomly initialised AutoencoderKL with the SDXL VAE's
latent shape (4 x 32 x 32 for a 256-px crop), so nothing is downloaded.
"""

import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from flash_lips.scripts.data.config import CONFIG
from flash_lips.scripts.inference import audio_to_video as a2v
from flash_lips.scripts.models import visual_editor as visual_editor_module
from flash_lips.scripts.models.audio_encoder import AudioEncoder
from flash_lips.scripts.models.audio_predictor import CHUNK_FRAMES_KEY, TRAINING_CHUNK_FRAMES, AudioPipeline
from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG
from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder, save_flashlips_encoder
from flash_lips.scripts.data.crop import character_crop
from flash_lips.scripts.models.provenance import check_stage2_editor_pair, crop_record, lips_encoder_record
from flash_lips.scripts.tools.make_synthetic_character import make_character

SECONDS = 2
CHARACTER_FRAMES = 30  # fewer than the audio's 50: the frames go back and forth


def _tiny_vae():
    from diffusers import AutoencoderKL

    torch.manual_seed(0)
    return AutoencoderKL(
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        block_out_channels=(8, 8, 8, 8),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=4,
        sample_size=CONFIG.DEFAULT_FACE_SIZE,
    )


def _save_stage2(path: Path, extra_state: dict) -> None:
    """A Stage 2 checkpoint of a random model, written the way train_stage2 writes it."""
    pipeline = AudioPipeline(AudioEncoder(), z_lips_dim=FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM)
    extra_state = {CHUNK_FRAMES_KEY: TRAINING_CHUNK_FRAMES, **extra_state}
    torch.save({"epoch": 0, "audio_pipeline_state_dict": pipeline.state_dict(), "extra_state": extra_state}, path)


def _write_wav(path: Path, seconds: float) -> Path:
    t = np.arange(int(seconds * a2v.SAMPLE_RATE)) / a2v.SAMPLE_RATE
    samples = (0.3 * np.sin(2 * np.pi * 180 * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(a2v.SAMPLE_RATE)
        f.writeframes(samples.tobytes())
    return path


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """A synthetic character, Stage 1 and Stage 2 checkpoints of random models, and a wav."""
    data_root, checkpoint_dir = tmp_path / "data", tmp_path / "checkpoints"
    crop = crop_record(character_crop(make_character(data_root, "synth", frames=CHARACTER_FRAMES)))

    # Loading a visual editor builds the VAE with from_pretrained: the tiny one instead
    monkeypatch.setattr(visual_editor_module.AutoencoderKL, "from_pretrained", lambda *a, **k: _tiny_vae())
    torch.manual_seed(0)
    editor = visual_editor_module.VisualEditor(vae=_tiny_vae())
    visual_editor_module.save_visual_editor(editor, None, 0, checkpoint_dir, filename="visual_editor_best.pt",
                                            extra_state=crop)
    encoder = save_flashlips_encoder(FlashLipsEncoder(), None, 0, checkpoint_dir, filename="lips_encoder_best.pt",
                                     extra_state=crop)
    _save_stage2(checkpoint_dir / a2v.AUDIO_PIPELINE_BEST, {**lips_encoder_record(encoder), **crop})

    return data_root, checkpoint_dir, _write_wav(tmp_path / "speech.wav", SECONDS)


def _read(path: Path):
    import av

    with av.open(str(path)) as container:
        video, audio = container.streams.video[0], container.streams.audio[0]
        rate, sample_rate = video.average_rate, audio.rate
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video)]
    with av.open(str(path)) as container:
        samples = sum(f.samples for f in container.decode(audio=0))
    return np.stack(frames), rate, sample_rate, samples


def test_two_seconds_of_audio_give_fifty_frames_with_the_audio(setup, tmp_path):
    data_root, checkpoint_dir, wav = setup
    frames = a2v.audio_to_video(
        checkpoint_dir, "synth", wav, tmp_path / "out.mp4", data_root=data_root, device=torch.device("cpu"),
    )
    n = SECONDS * a2v.FPS
    size = CONFIG.DEFAULT_FACE_SIZE
    assert frames.shape == (n, size, size, 3) and frames.dtype == np.uint8

    decoded, rate, sample_rate, samples = _read(tmp_path / "out.mp4")
    assert len(decoded) == n and rate == a2v.FPS
    assert sample_rate == a2v.SAMPLE_RATE
    assert abs(samples - SECONDS * a2v.SAMPLE_RATE) <= 1024  # one AAC frame of padding


def test_the_mkv_output_is_lossless(setup, tmp_path):
    data_root, checkpoint_dir, wav = setup
    frames = a2v.audio_to_video(
        checkpoint_dir, "synth", wav, tmp_path / "out.mkv", data_root=data_root, device=torch.device("cpu"),
    )
    decoded, _, _, samples = _read(tmp_path / "out.mkv")
    assert np.array_equal(decoded, frames)
    assert samples == SECONDS * a2v.SAMPLE_RATE


def test_the_default_frames_go_back_and_forth(setup):
    assert a2v.bounce_indices(4, 9) == [0, 1, 2, 3, 2, 1, 0, 1, 2]
    assert a2v.bounce_indices(1, 3) == [0, 0, 0]

    data_root, checkpoint_dir, wav = setup
    models = a2v.load_models(checkpoint_dir, torch.device("cpu"))
    waveform = np.zeros(SECONDS * a2v.SAMPLE_RATE, np.float32)
    with pytest.raises(ValueError, match="frame_indices has 3 entries"):
        a2v.render(models, data_root / "synth", waveform, frame_indices=[0, 1, 2])


def test_a_stage2_model_of_another_lips_encoder_is_refused(setup, tmp_path):
    _, checkpoint_dir, _ = setup
    torch.manual_seed(1)
    other = save_flashlips_encoder(FlashLipsEncoder(), None, 0, tmp_path / "other", filename="lips_encoder_best.pt")
    _save_stage2(tmp_path / "stage2_other.pt", lips_encoder_record(other))
    _save_stage2(tmp_path / "stage2_unrecorded.pt", {})

    with pytest.raises(ValueError, match="predicts the z_lips of"):
        a2v.load_models(checkpoint_dir, torch.device("cpu"), audio_pipeline_file=str(tmp_path / "stage2_other.pt"))
    with pytest.raises(ValueError, match="does not record the lips encoder"):
        a2v.load_models(checkpoint_dir, torch.device("cpu"), audio_pipeline_file=str(tmp_path / "stage2_unrecorded.pt"))


def test_a_lipschange_editor_is_checked_against_the_encoder_it_records(tmp_path):
    torch.manual_seed(0)
    encoder = save_flashlips_encoder(FlashLipsEncoder(), None, 0, tmp_path, filename="lips_encoder_ema_epoch029.pt")
    torch.manual_seed(1)
    other = save_flashlips_encoder(FlashLipsEncoder(), None, 0, tmp_path / "other", filename="lips_encoder_best.pt")
    editor = tmp_path / "lipschange_ema_best.pt"  # the extra_state is passed in: no file is read

    check_stage2_editor_pair("audio_pipeline_best.pt", lips_encoder_record(encoder), editor, lips_encoder_record(encoder))
    with pytest.raises(ValueError, match="predicts the z_lips of"):
        check_stage2_editor_pair("audio_pipeline_best.pt", lips_encoder_record(other), editor, lips_encoder_record(encoder))
