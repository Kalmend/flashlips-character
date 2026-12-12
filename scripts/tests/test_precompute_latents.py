"""
Tests for scripts/preprocessing/precompute_latents.py: the four stored latent files,
and that a flipped sample's stored latent is the latent of the flipped image.
"""

import numpy as np
import pytest
import torch
from PIL import Image

from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG, FileNames as FILES
from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG, VISUAL_EDITOR_CONFIG
from flash_lips.scripts.preprocessing.precompute_latents import precompute_latents
from flash_lips.scripts.tools.make_synthetic_character import make_character
from flash_lips.scripts.training.mask_generator import MaskGenerator

FRAMES = 20  # the fewest make_character writes
NAME = "synth"


def _stored(char_dir):
    """latents, latents_masked, latents_flipped, latents_masked_flipped."""
    files = (FILES.LATENTS_FILE, FILES.LATENTS_MASKED_FILE,
             FILES.LATENTS_FLIPPED_FILE, FILES.LATENTS_MASKED_FLIPPED_FILE)
    return [np.load(char_dir / FILES.LATENTS_DIR / f) for f in files]


def _load_frame(char_dir, stem):
    img = Image.open(char_dir / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(stem)).convert("RGB")
    return torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).permute(2, 0, 1)


class _MirrorBlindEncoder:
    """Stands in for the VAE with a latent that, like the VAE's, is not mirror-equivariant:
    flipping the latent of an image is not the latent of the flipped image."""

    def __init__(self, **kwargs):
        pass

    def to(self, device):
        return self

    def eval(self):
        return self

    def encode(self, images, deterministic=False):
        stride = images.shape[-1] // VISUAL_EDITOR_CONFIG.LATENT_SIZE[1]
        small = images[:, :, ::stride, ::stride]  # columns 0, stride, ...: not symmetric
        ramp = small.mean(1, keepdim=True).cumsum(-1) / small.shape[-1]
        return torch.cat([small, ramp], dim=1)[:, :VISUAL_EDITOR_CONFIG.LATENT_CHANNELS]


@pytest.fixture
def mirror_blind_vae(monkeypatch):
    monkeypatch.setattr("flash_lips.scripts.models.VisualEditor", _MirrorBlindEncoder)
    return _MirrorBlindEncoder()


def test_flipped_files_hold_the_latents_of_the_flipped_images(tmp_path, mirror_blind_vae):
    char_dir = make_character(tmp_path, NAME, frames=FRAMES)
    precompute_latents(NAME, tmp_path, device=torch.device("cpu"))
    full, masked, full_flipped, masked_flipped = _stored(char_dir)

    size = PIPELINE_CONFIG.DEFAULT_FACE_SIZE
    masks = MaskGenerator(
        image_size=(size, size),
        landmarks=np.load(char_dir / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE),
    )
    encode = lambda image: mirror_blind_vae.encode(image[None])[0].numpy().astype(np.float16)
    for stem in range(FRAMES):
        frame = _load_frame(char_dir, stem)
        frame_masked = frame * (1.0 - masks.create_mouth_mask(stem))
        np.testing.assert_array_equal(full[stem], encode(frame))
        np.testing.assert_array_equal(masked[stem], encode(frame_masked))
        np.testing.assert_array_equal(full_flipped[stem], encode(frame.flip(-1)))
        np.testing.assert_array_equal(masked_flipped[stem], encode(frame_masked.flip(-1)))
    # The stored flipped latent is not the flipped stored latent
    assert not np.allclose(full_flipped, full[..., ::-1])


def test_an_incomplete_set_is_completed_without_overwrite(tmp_path, mirror_blind_vae):
    char_dir = make_character(tmp_path, NAME, frames=FRAMES)
    precompute_latents(NAME, tmp_path, device=torch.device("cpu"))
    flipped_file = char_dir / FILES.LATENTS_DIR / FILES.LATENTS_FLIPPED_FILE
    flipped_file.unlink()

    precompute_latents(NAME, tmp_path, device=torch.device("cpu"))
    assert flipped_file.exists()


def test_a_frame_that_cannot_be_read_stops_the_run(tmp_path, mirror_blind_vae):
    char_dir = make_character(tmp_path, NAME, frames=FRAMES)
    broken = char_dir / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(7)
    broken.write_bytes(b"not a png")

    with pytest.raises(ValueError, match=broken.name):
        precompute_latents(NAME, tmp_path, device=torch.device("cpu"))
    assert not (char_dir / FILES.LATENTS_DIR / FILES.LATENTS_FILE).exists()


def _psnr(image, target):
    return float(10 * torch.log10(1.0 / ((image.clamp(0, 1) - target) ** 2).mean()))


@pytest.mark.downloads  # Requires SDXL VAE download (~335MB)
def test_a_flipped_sample_decodes_as_well_as_an_unflipped_one(tmp_path):
    """The stored latent a flipped sample is trained on decodes to its flipped image within
    1 dB of the PSNR of an unflipped sample (the flipped stored latent is ~12 dB worse)."""
    from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset
    from flash_lips.scripts.models import VisualEditor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    make_character(tmp_path, NAME, frames=FRAMES)
    precompute_latents(NAME, tmp_path, device=device)
    dataset = VisualEditorDataset(NAME, tmp_path, split="train")
    vae = VisualEditor(
        z_lips_dim=FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM,
        vae_model_id=VISUAL_EDITOR_CONFIG.VAE_MODEL_ID,
        freeze_vae=True,
    ).to(device).eval()

    psnr = {False: [], True: []}
    for i in range(len(dataset)):
        item = dataset[i]
        flipped = not torch.equal(item["target"], dataset._load_frame(item["frame_idx"]))
        for latent, image in (("z_target", "target"), ("z_target_masked", "target_masked")):
            with torch.no_grad():
                decoded = vae.decode(item[latent][None].to(device)).float().cpu()[0]
            psnr[flipped].append(_psnr(decoded, item[image]))

    assert psnr[True] and psnr[False], "the dataset drew no flipped or no unflipped sample"
    assert abs(np.mean(psnr[True]) - np.mean(psnr[False])) < 1.0, psnr
