"""
A character's editor-mask files beside its pre-computed latents
(data/characters/<name>/latents/), as precompute_latents writes them and the Stage 1
dataset reads them.

    latents_masked.npy, latents_masked_flipped.npy
        the frames masked with their own landmark masks (the landmark editor mask)
    editor_mask_fixed.npy
        (H, W) uint8 region of the fixed editor mask: the union of the training frames'
        landmark masks and of their mirror images (mask_generator.fixed_region)
    latents_masked_fixed.npy, latents_masked_fixed_flipped.npy
        the frames masked with that region
    editor_mask_fixed.json
        written last: the editor mask the fixed latents were made with, the region's
        digest and the digest of the training split it was made from. The region is read
        only when the record matches both, so the region, its latents and the split
        cannot drift apart.
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from ..models.editor_mask import (
    EDITOR_MASK_FIXED,
    EDITOR_MASK_LANDMARKS,
    LANDMARK_EDITOR_MASK,
    EditorMask,
    check_editor_mask_kind,
    region_digest,
)
from .config import FileNames as FILES


def precompute_command(character_name: str, kind: str, overwrite: bool = False) -> str:
    """The command that writes a character's latents for an editor mask."""
    command = f"python -m flash_lips.scripts.preprocessing.precompute_latents --name {character_name}"
    if kind != EDITOR_MASK_LANDMARKS:
        command += f" --editor-mask {kind}"
    return command + (" --overwrite" if overwrite else "")


def masked_latent_files(latents_dir: Path, kind: str) -> Tuple[Path, Path]:
    """(masked, masked_flipped): the latents of the frames masked with an editor mask, and
    of the mirrored masked frames."""
    latents_dir = Path(latents_dir)
    if check_editor_mask_kind(kind) == EDITOR_MASK_FIXED:
        return latents_dir / FILES.LATENTS_MASKED_FIXED_FILE, latents_dir / FILES.LATENTS_MASKED_FIXED_FLIPPED_FILE
    return latents_dir / FILES.LATENTS_MASKED_FILE, latents_dir / FILES.LATENTS_MASKED_FLIPPED_FILE


def train_split_file(character_dir: Path) -> Path:
    return Path(character_dir) / FILES.STAGE1_DIR / FILES.SPLITS_DIR / FILES.TRAIN_SPLIT


def split_digest(split_file: Path) -> str:
    """SHA-256 of a split file's frame indices."""
    indices = [int(line) for line in Path(split_file).read_text().split()]
    return hashlib.sha256(json.dumps(indices).encode()).hexdigest()


def fixed_mask_record(region: np.ndarray, character_dir: Path) -> Dict[str, object]:
    """The record of a fixed region made from the character's current training split."""
    split_file = train_split_file(character_dir)
    return {
        "editor_mask": EDITOR_MASK_FIXED,
        "region_sha256": region_digest(region),
        "train_split_sha256": split_digest(split_file),
        "train_frames": len(split_file.read_text().split()),
        "region_fraction": float(np.asarray(region, dtype=bool).mean()),
    }


def load_editor_mask(character_dir: Path, kind: str) -> EditorMask:
    """The editor mask of a kind for a character: the landmark mask, or the fixed region
    precompute_latents wrote beside the latents, checked against its record.

    Raises:
        FileNotFoundError: the fixed region or its record is missing.
        ValueError: an unknown kind; or the record does not name the fixed mask, names
            another region (the latents were made with another mask) or another training
            split (the split changed since the region was made).
    """
    if check_editor_mask_kind(kind) == EDITOR_MASK_LANDMARKS:
        return LANDMARK_EDITOR_MASK
    character_dir = Path(character_dir)
    name = character_dir.name
    latents_dir = character_dir / FILES.LATENTS_DIR
    region_file = latents_dir / FILES.EDITOR_MASK_REGION_FILE
    record_file = latents_dir / FILES.EDITOR_MASK_RECORD_FILE
    for path in (region_file, record_file):
        if not path.exists():
            raise FileNotFoundError(
                f"The fixed editor mask needs {path.name} in {latents_dir}. "
                f"Run: {precompute_command(name, kind)}"
            )
    region = np.load(region_file).astype(bool)
    record = json.loads(record_file.read_text())
    redo = f"Run: {precompute_command(name, kind, overwrite=True)}"
    if record.get("editor_mask") != kind:
        raise ValueError(
            f"{record_file} records the latents of the editor mask {record.get('editor_mask')!r}, "
            f"not {kind!r}. {redo}"
        )
    if record.get("region_sha256") != region_digest(region):
        raise ValueError(
            f"{region_file.name} is not the region the fixed-mask latents were made with "
            f"({record_file.name}). {redo}"
        )
    if record.get("train_split_sha256") != split_digest(train_split_file(character_dir)):
        raise ValueError(
            f"The fixed editor mask of {name} was made from another training split than "
            f"{FILES.TRAIN_SPLIT}: it must be the union of the current training frames' masks. {redo}"
        )
    return EditorMask.fixed(region)
