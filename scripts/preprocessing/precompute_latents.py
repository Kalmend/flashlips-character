"""
Pre-compute VAE latents for all character frames.

The frozen SDXL VAE encodes three tensors every training batch
(target, masked-target, reference) — 32% of batch time on a typical GPU.
Running them once and storing the results eliminates that cost entirely.

Four files are written per character for the landmark editor mask (the default), S being
the side of the character's crop (data/crop.py: 256 by default) and S/8 its latent's:
    data/characters/{name}/latents/latents.npy
        fp16, shape (max_stem+1, 4, S/8, S/8)
        Row i = VAE latent of frame 000000{i:06d}.png

    data/characters/{name}/latents/latents_masked.npy
        fp16, same shape
        Row i = VAE latent of the same frame with its mouth mask zeroed

    data/characters/{name}/latents/latents_flipped.npy
    data/characters/{name}/latents/latents_masked_flipped.npy
        The same two latents of the horizontally flipped frame: the dataset's
        flip augmentation reads them. The VAE's kernels are not mirror-symmetric,
        so flipping a stored latent is not the latent of the flipped frame.

With --editor-mask <name> of a fixed mask (models/editor_mask.FIXED_REGIONS: fixed,
fixed_raised16, ...), the mask's region is made from the training split's landmark masks
(mask_generator.editor_region), and the frames masked with it are encoded beside the
landmark set and the other fixed masks' files, which stay as they are
(data/editor_mask_files.py):
    editor_mask_<name>.npy                   the region, (S, S) uint8
    latents_masked_<name>.npy                the frames with the region zeroed
    latents_masked_<name>_flipped.npy        the same of the flipped frames
    editor_mask_<name>.json                  the record, written last
latents.npy and latents_flipped.npy are shared with the landmark set; they are encoded
only when missing. A region borrowed from another character (borrow_editor_mask) is not made
again: its latents are encoded from it, and its record names its source.

All files share the same stem-indexed layout as blendshapes.npy.
Rows for deleted frames (gaps in the stem sequence) are filled with zeros;
they are never referenced by the dataset's split files.

Usage:
    python -m flash_lips.scripts.preprocessing.precompute_latents --name <character>
    python -m flash_lips.scripts.preprocessing.precompute_latents --name <character> --overwrite
    python -m flash_lips.scripts.preprocessing.precompute_latents --name <character> --batch-size 16
    python -m flash_lips.scripts.preprocessing.precompute_latents --name <character> --editor-mask fixed
    python -m flash_lips.scripts.preprocessing.precompute_latents --name <character> --editor-mask fixed_raised16
    python -m flash_lips.scripts.preprocessing.precompute_latents --name <character> --batch-size 32 --workers 6
"""

import argparse
import json
import logging
import os
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from flash_lips.scripts.models.editor_mask import EDITOR_MASK_FIXED, EDITOR_MASK_LANDMARKS, EDITOR_MASKS

_ROOT = Path(__file__).parents[2]  # flash_lips/

logger = logging.getLogger(__name__)


class _MaskedFrames(Dataset):
    """Each frame of a character, read and masked: (stem, frame, frame masked with its editor
    mask), (3, S, S) float32 in [0, 1]. Read in DataLoader workers, the PNGs decode while the
    VAE encodes.

    Raises (when an item is read):
        ValueError: the frame cannot be read or masked, or is not of the crop's size; the
            message names it.
    """

    def __init__(self, frames_dir: Path, stems: np.ndarray, crop, mask, landmarks_file: Path):
        self.frames_dir = frames_dir
        self.stems = stems
        self.crop = crop
        self.mask = mask
        self.landmarks_file = landmarks_file
        self._generator = None  # built where the frames are read: the landmarks are memory-mapped there

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, i: int):
        from flash_lips.scripts.data.config import FileNames as FILES
        from flash_lips.scripts.training.mask_generator import MaskGenerator

        if self._generator is None:
            self._generator = MaskGenerator.for_crop(self.crop, np.load(self.landmarks_file, mmap_mode="r"))
        stem = int(self.stems[i])
        path = self.frames_dir / FILES.FRAME_PATTERN.format(stem)
        try:
            img = Image.open(path).convert("RGB")
            if img.size != self.crop.image_size:
                raise ValueError(f"{img.size[0]}x{img.size[1]} px, the character's crop is {self.crop.describe()}")
            frame = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
            masked = frame * (1.0 - self.mask.mask(self._generator, stem))  # (1, H, W) mask
        except Exception as exc:
            raise ValueError(f"Frame {path}: {exc}") from exc
        return stem, frame, masked


def _partial(path: Path) -> Path:
    """Where a latent file is written until it is complete."""
    return path.with_name(path.stem + ".partial.npy")


def precompute_latents(
    character_name: str,
    data_root: Path = _ROOT / "data/characters",
    batch_size: int = 8,
    device: torch.device = None,
    overwrite: bool = False,
    editor_mask: str = EDITOR_MASK_LANDMARKS,
    workers: int = 0,
) -> None:
    """Encode a character's latents for the editor mask of a name, EDITOR_MASKS (see the
    module docstring).

    The files are skipped when they all exist (and, for a fixed mask, its record matches
    its shape, the region and the current training split, or its borrowed source), unless
    overwrite. A fixed region borrowed from another character (editor_mask_files.borrow_region)
    is used as it is; any other is made from the training split.

    Each latent file is written to <file>.partial.npy, memory-mapped, and renamed when every
    frame is in it: the run holds no array of the character's latents in memory, and a run
    that stops leaves no file that looks complete.

    Args:
        workers: DataLoader worker processes that read and mask the frames (0: the main
            process reads them). The latents do not depend on it.

    Raises:
        FileNotFoundError: the frames, the landmarks, metadata.json (the crop) or (fixed
            mask, made from the training split) the training split are missing.
        ValueError: an unknown editor mask, or a frame that cannot be read or masked or is
            not of the crop's size (it is named): its row would otherwise stay zero.
    """
    from flash_lips.scripts.models import VisualEditor
    from flash_lips.scripts.models.config import VISUAL_EDITOR_CONFIG, FLASHLIPS_ENCODER_CONFIG
    from flash_lips.scripts.models.editor_mask import LANDMARK_EDITOR_MASK, EditorMask, kind_of
    from flash_lips.scripts.data.config import FileNames as FILES
    from flash_lips.scripts.data.crop import character_crop
    from flash_lips.scripts.data.editor_mask_files import (
        borrowed_source,
        fixed_mask_record,
        load_editor_mask,
        masked_latent_files,
        region_files,
        train_split_file,
    )
    from flash_lips.scripts.training.mask_generator import editor_region, rectangle_bounds

    fixed = kind_of(editor_mask) == EDITOR_MASK_FIXED
    char_dir = Path(data_root) / character_name
    latents_dir = char_dir / FILES.LATENTS_DIR
    out_full    = latents_dir / FILES.LATENTS_FILE
    out_full_flipped   = latents_dir / FILES.LATENTS_FLIPPED_FILE
    out_masked, out_masked_flipped = masked_latent_files(latents_dir, editor_mask)
    out_files = (out_full, out_masked, out_full_flipped, out_masked_flipped)
    region_file, record_file = region_files(latents_dir, editor_mask) if fixed else (None, None)

    def recorded() -> bool:
        try:
            load_editor_mask(char_dir, editor_mask)
        except (FileNotFoundError, ValueError) as exc:
            logger.info(f"The {editor_mask} editor mask is redone: {exc}")
            return False
        return True

    if all(f.exists() for f in out_files) and not overwrite and (not fixed or recorded()):
        logger.info(
            f"Latent files already exist for '{character_name}' ({editor_mask} editor mask). "
            "Use --overwrite to recompute."
        )
        return

    latents_dir.mkdir(parents=True, exist_ok=True)

    # ---- Validate required inputs -------------------------------------------
    frames_dir = char_dir / "frames"
    if not frames_dir.exists():
        raise FileNotFoundError(
            f"Frames directory not found: {frames_dir}. "
            "Run: python -m flash_lips.scripts.preprocessing.prepare_character "
            f"--name {character_name}"
        )

    landmarks_file = char_dir / "landmarks" / "landmarks.npy"
    if not landmarks_file.exists():
        raise FileNotFoundError(
            f"Landmarks not found: {landmarks_file}. "
            "Run: python -m flash_lips.scripts.preprocessing.prepare_character "
            f"--name {character_name}"
        )

    # ---- Discover all frames ------------------------------------------------
    stems = np.sort(np.fromiter(
        (int(name[:-4]) for name in os.listdir(frames_dir) if name.endswith(".png")), dtype=np.int64))
    if not len(stems):
        raise FileNotFoundError(f"No PNG frames found in {frames_dir}")

    max_stem = int(stems[-1])
    n_total = max_stem + 1

    logger.info(
        f"Found {len(stems)} frames for '{character_name}' "
        f"(stems 0–{max_stem}, array size {n_total})"
    )

    # ---- The editor mask -----------------------------------------------------
    crop = character_crop(char_dir)
    latent_side = crop.face_size // VISUAL_EDITOR_CONFIG.VAE_DOWNSAMPLING
    logger.info(f"Crop: {crop.describe()}; latents {latent_side}x{latent_side}")
    if fixed:
        source = borrowed_source(char_dir, editor_mask)
        if source is not None:
            mask = EditorMask.fixed(np.load(region_file).astype(bool), editor_mask)
            logger.info(f"Fixed editor mask borrowed from {source['character']}: {mask.describe()}")
        else:
            split_file = train_split_file(char_dir)
            if not split_file.exists():
                raise FileNotFoundError(
                    f"Training split not found: {split_file}. The fixed editor mask is made from the "
                    "training frames. Run: python -m flash_lips.scripts.preprocessing.prepare_character "
                    f"--name {character_name}"
                )
            train_frames = [int(line) for line in split_file.read_text().split()]
            landmarks = np.load(landmarks_file, mmap_mode="r")
            mask = EditorMask.fixed(
                editor_region(editor_mask, landmarks, train_frames, crop.image_size, crop.face_scale), editor_mask)
            top, bottom, left, right = rectangle_bounds(mask.region)
            logger.info(
                f"Fixed editor mask from {len(train_frames)} training frames: {mask.describe()}, "
                f"rows {top}-{bottom}, columns {left}-{right}"
            )
        # The record is written last: until then the region has no latents
        record_file.unlink(missing_ok=True)
        if source is None:
            np.save(region_file, mask.region.astype(np.uint8))
    else:
        mask = LANDMARK_EDITOR_MASK
    # The full latents do not depend on the mask: the fixed set reuses the landmark set's,
    # when they are of the crop's latent size
    encode_full = not fixed or overwrite or not all(
        path.exists() and np.load(path, mmap_mode="r").shape[2:] == (latent_side, latent_side)
        for path in (out_full, out_full_flipped)
    )

    # ---- Load VAE -----------------------------------------------------------
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Loading VAE ({VISUAL_EDITOR_CONFIG.VAE_MODEL_ID}) on {device} ...")
    visual_editor = VisualEditor(
        z_lips_dim=FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM,
        vae_model_id=VISUAL_EDITOR_CONFIG.VAE_MODEL_ID,
        freeze_vae=True,
        input_size=crop.face_size,
    ).to(device)
    visual_editor.eval()

    # ---- Output arrays: fp16, memory-mapped .partial files ------------------
    shape = (n_total, VISUAL_EDITOR_CONFIG.LATENT_CHANNELS, latent_side, latent_side)
    saved = [out_masked, out_masked_flipped] + ([out_full, out_full_flipped] if encode_full else [])
    arrays = {path: np.lib.format.open_memmap(_partial(path), mode="w+", dtype=np.float16, shape=shape)
              for path in saved}

    def _encode(images: torch.Tensor) -> np.ndarray:
        """(B, 4, S/8, S/8) fp16 latents of (B, 3, S, S) images."""
        z = visual_editor.encode(images, deterministic=True)
        return z.cpu().float().numpy().astype(np.float16)

    frames = DataLoader(
        _MaskedFrames(frames_dir, stems, crop, mask, landmarks_file),
        batch_size=batch_size, shuffle=False, num_workers=workers,
    )

    try:
        with torch.no_grad():
            for batch_stems, batch_full, batch_masked in tqdm(
                frames, desc=f"Encoding latents — {character_name}", unit="batch",
            ):
                rows = batch_stems.numpy()
                batch_full = batch_full.to(device)      # (B, 3, S, S)
                batch_masked = batch_masked.to(device)  # (B, 3, S, S)

                # The flipped masked image is flip(frame * (1 - mask)), which is what the
                # dataset's flipped target_masked and reference * (1 - reference_editor_mask) are.
                encodes = [
                    (out_masked, batch_masked),
                    (out_masked_flipped, torch.flip(batch_masked, dims=[-1])),
                ]
                if encode_full:
                    encodes += [
                        (out_full, batch_full),
                        (out_full_flipped, torch.flip(batch_full, dims=[-1])),
                    ]
                for path, images in encodes:
                    arrays[path][rows] = _encode(images)
    except BaseException:
        arrays.clear()  # closes the memory maps, so the files can go
        for path in saved:
            _partial(path).unlink(missing_ok=True)
        raise

    # ---- Save: each complete file takes its name ---------------------------------
    for path in saved:
        arrays.pop(path).flush()
    for path in saved:
        os.replace(_partial(path), path)
    if fixed:
        record_file.write_text(json.dumps(fixed_mask_record(mask, char_dir), indent=2))

    size_mb = sum(path.stat().st_size for path in saved) / 1024**2
    logger.info(
        f"Saved latents for '{character_name}' ({editor_mask} editor mask): "
        f"{', '.join(path.name for path in saved)}  ({size_mb:.0f} MB total)"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Pre-compute frozen VAE latents for all character frames."
    )
    parser.add_argument("--name", required=True, help="Character name (data/characters/<name>)")
    parser.add_argument(
        "--data-root",
        default=str(_ROOT / "data/characters"),
        help="Root directory for character data",
    )
    parser.add_argument(
        "--batch-size", type=int, default=8,
        help="Frames to encode per GPU batch (default: 8)",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Re-encode even if latent files already exist",
    )
    parser.add_argument(
        "--editor-mask", choices=EDITOR_MASKS, default=EDITOR_MASK_LANDMARKS,
        help="The Stage 1 editor's input mask the masked latents are made with "
             "(training.editor_mask of train_stage1; default: landmarks)",
    )
    parser.add_argument(
        "--workers", type=int, default=0,
        help="DataLoader worker processes that read and mask the frames while the GPU encodes "
             "(default: 0, the main process reads them). The latents do not depend on it",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    precompute_latents(
        character_name=args.name,
        data_root=Path(args.data_root),
        batch_size=args.batch_size,
        overwrite=args.overwrite,
        editor_mask=args.editor_mask,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
