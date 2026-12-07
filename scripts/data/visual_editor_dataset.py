"""
PyTorch Dataset for Stage 1 (Visual Editor + Lips Encoder) training.

Reads pre-processed character data from disk:
    data/characters/{name}/frames/         face crops (256×256 PNG)
    data/characters/{name}/landmarks/      landmarks.npy, blendshapes.npy
    data/characters/{name}/stage1/splits/  train.txt / val.txt / test.txt
    data/characters/{name}/stage1/references/

Each sample is one frame: target, masked target, a random reference, masks,
and the per-frame 52-D MediaPipe blendshape vector.

Run data preparation first:
    python -m flash_lips.scripts.data.prepare_character --video ... --name <name>
    python -m flash_lips.scripts.preprocessing.extract_blendshapes --name <name>
"""

import logging
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .config import CONFIG as PIPELINE_CONFIG, FileNames as FILES

_ROOT = Path(__file__).parents[2]  # flash_lips/

logger = logging.getLogger(__name__)

# Seed of the reference and flip draws
DEFAULT_RNG_SEED = 42


class VisualEditorDataset(Dataset):
    """
    Per-frame dataset for Stage 1 training.

    Loads one frame at a time (no temporal context needed — Stage 1 is
    trained per-frame). Each item contains:
        target          full face crop (3, 256, 256) in [0, 1]
        target_masked   same crop with mouth region zeroed
        reference       a random reference frame from the same character
        mouth_mask      lower-face binary mask (1, 256, 256)
        reference_mask  mouth mask for the reference frame
        lips_mask       tight lips mask for L_lips loss; zeros if unavailable
        blendshapes     52-D MediaPipe ARKit coefficients for this frame
        frame_idx       integer index of this frame in the character data

    Random horizontal flip (p=0.5) is applied consistently to all spatial
    tensors per FlashLips Appendix A.1.

    Args:
        character_name: Directory name under data_root.
        data_root:       Root directory containing character subdirectories.
        split:           "train", "val", or "test".
        rng_seed:        Seed for deterministic reference selection per worker.
    """

    def __init__(
        self,
        character_name: str,
        data_root: Path = _ROOT / "data/characters",
        split: str = "train",
        rng_seed: int = DEFAULT_RNG_SEED,
    ):
        super().__init__()
        self.character_name = character_name
        self.data_dir = Path(data_root) / character_name
        self.split = split

        # Deterministic reference selection (per-worker RNG created in __init__,
        # not reset across workers — each worker gets the same seed but advances
        # independently after the first call, which is fine for training diversity).
        self.rng = np.random.RandomState(rng_seed)

        # --- Split indices ---
        split_file = self.data_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")
        with open(split_file) as f:
            self.frame_indices = [int(line.strip()) for line in f]

        # --- Frame integrity check ---
        # If any frame referenced by the split file is missing on disk, the split
        # files are stale (frames were deleted without running sync_character_data).
        frames_dir = self.data_dir / "frames"
        existing_frames = {int(p.stem) for p in frames_dir.glob("*.png")}
        missing = [i for i in self.frame_indices if i not in existing_frames]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} frame(s) in {split}.txt are missing from disk "
                f"(e.g. {missing[:5]}{' ...' if len(missing) > 5 else ''}).  "
                f"Did you delete frames manually?  Run:\n"
                f"    python -m flash_lips.scripts.tools.sync_character_data "
                f"--name {character_name}"
            )

        # --- Blendshapes (fail fast) ---
        self.landmarks_file = self.data_dir / "landmarks" / "landmarks.npy"
        self.blendshapes_file = self.data_dir / "landmarks" / "blendshapes.npy"
        if not self.blendshapes_file.exists():
            raise FileNotFoundError(
                f"Blendshapes not found: {self.blendshapes_file}. "
                "Run: python -m flash_lips.scripts.preprocessing.extract_blendshapes "
                f"--name {character_name}"
            )

        # Lazy-loaded per worker to avoid Windows pickling overhead.
        self._landmarks = None
        self._blendshapes = None
        self.mask_generator = None

        # --- Pre-computed VAE latents (optional, produced by precompute_latents.py) ---
        # When present, they replace the frozen VAE encodes of fixed frames (about a
        # quarter of a Stage 1 step on a T4). Latents are stored un-flipped; see
        # __getitem__ for flipped samples.
        self._latents_full_file   = self.data_dir / "latents" / "latents.npy"
        self._latents_masked_file = self.data_dir / "latents" / "latents_masked.npy"
        self.has_precomputed_latents = (
            self._latents_full_file.exists() and self._latents_masked_file.exists()
        )
        if self.has_precomputed_latents:
            logger.info(
                f"Pre-computed latents found for '{character_name}' — "
                "VAE encode will be skipped during training."
            )
        else:
            logger.info(
                f"No pre-computed latents for '{character_name}'. "
                "Run: python -m flash_lips.scripts.preprocessing.precompute_latents "
                f"--name {character_name}"
            )
        self._latents_full   = None  # lazy-loaded
        self._latents_masked = None  # lazy-loaded

        # --- Reference pool ---
        ref_file = (
            self.data_dir
            / FILES.STAGE1_DIR
            / FILES.REFERENCE_DIR
            / FILES.REFERENCE_INDICES_FILE
        )
        if not ref_file.exists():
            raise FileNotFoundError(
                f"Reference pool not found: {ref_file}. Run data preparation first."
            )
        with open(ref_file) as f:
            self.ref_indices = [int(line.strip()) for line in f]

        logger.info(
            f"VisualEditorDataset: {len(self.frame_indices)} {split} frames, "
            f"{len(self.ref_indices)} reference frames — {character_name}"
        )

    def __len__(self) -> int:
        return len(self.frame_indices)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        """Lazy-load landmarks, blendshapes, latents and build MaskGenerator in worker."""
        if self.mask_generator is not None:
            return
        if not self.landmarks_file.exists():
            raise FileNotFoundError(
                f"Landmarks not found: {self.landmarks_file}. "
                "Run: python -m flash_lips.scripts.data.extract_landmarks "
                f"--name {self.landmarks_file.parents[1].name}"
            )
        self._landmarks = np.load(self.landmarks_file)
        self._blendshapes = np.load(self.blendshapes_file)
        from ..training.mask_generator import MaskGenerator
        self.mask_generator = MaskGenerator(image_size=(256, 256), landmarks=self._landmarks)

        if self.has_precomputed_latents:
            # mmap avoids loading the full array on every worker — OS page cache
            # ensures data is only read from disk once across all workers.
            self._latents_full   = np.load(self._latents_full_file,   mmap_mode='r')
            self._latents_masked = np.load(self._latents_masked_file, mmap_mode='r')

    def _load_frame(self, idx: int) -> torch.Tensor:
        """Load PNG frame and return (3, H, W) tensor in [0, 1]."""
        frame_path = self.data_dir / "frames" / f"{idx:06d}.png"
        img = Image.open(frame_path).convert("RGB")
        arr = np.array(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        self._ensure_loaded()

        frame_idx = self.frame_indices[idx]

        target = self._load_frame(frame_idx)
        mouth_mask = self.mask_generator.create_mouth_mask(frame_idx)
        target_masked = target * (1.0 - mouth_mask)

        ref_idx = self.ref_indices[self.rng.randint(0, len(self.ref_indices))]
        reference = self._load_frame(ref_idx)
        reference_mask = self.mask_generator.create_mouth_mask(ref_idx)

        lips_mask = self.mask_generator.create_lips_mask(frame_idx)

        # Horizontal flip — FlashLips Appendix A.1: p=0.5.
        # All spatial tensors must flip together.
        flipped = self.rng.rand() < 0.5
        if flipped:
            target = torch.flip(target, dims=[-1])
            target_masked = torch.flip(target_masked, dims=[-1])
            reference = torch.flip(reference, dims=[-1])
            mouth_mask = torch.flip(mouth_mask, dims=[-1])
            reference_mask = torch.flip(reference_mask, dims=[-1])
            lips_mask = torch.flip(lips_mask, dims=[-1])

        item = {
            "target": target,
            "target_masked": target_masked,
            "reference": reference,
            "mouth_mask": mouth_mask,
            "reference_mask": reference_mask,
            "lips_mask": lips_mask,
            "blendshapes": torch.from_numpy(self._blendshapes[frame_idx]).float(),
            "frame_idx": frame_idx,
        }

        if self.has_precomputed_latents:
            # Load pre-computed latents (fp16 → fp32 for training stability).
            # Latents are stored un-flipped; when the augmentation fires they are flipped
            # along the width, which only approximates the latent of the flipped image
            # (BUG-03).
            z_target   = torch.from_numpy(self._latents_full[frame_idx].copy()).float()
            z_t_masked = torch.from_numpy(self._latents_masked[frame_idx].copy()).float()
            z_ref_lat  = torch.from_numpy(self._latents_full[ref_idx].copy()).float()
            z_ref_masked = torch.from_numpy(self._latents_masked[ref_idx].copy()).float()
            if flipped:
                z_target   = torch.flip(z_target,   dims=[-1])
                z_t_masked = torch.flip(z_t_masked, dims=[-1])
                z_ref_lat  = torch.flip(z_ref_lat,  dims=[-1])
                z_ref_masked = torch.flip(z_ref_masked, dims=[-1])
            item["z_target"]         = z_target
            item["z_target_masked"]  = z_t_masked
            item["z_reference"]      = z_ref_lat
            # Latent of the reference with its mouth zeroed (reference * (1 - reference_mask)),
            # the editor input of a cross-reconstruction sample. For an unflipped frame the
            # stored row is the latent of exactly that image (same MaskGenerator mask, equal
            # up to fp16 storage); a flipped one is not, so it is marked inexact and the
            # strategy encodes the image instead.
            item["z_reference_masked"] = z_ref_masked
            item["z_reference_masked_exact"] = not flipped

        return item
