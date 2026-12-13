"""
A character's editor-mask files beside its pre-computed latents
(data/characters/<name>/latents/), as precompute_latents writes them and the Stage 1
dataset reads them.

    latents_masked.npy, latents_masked_flipped.npy
        the frames masked with their own landmark masks (the landmark editor mask)

and for each fixed editor mask, by its name (models/editor_mask.FIXED_REGIONS; the plain
union's is "fixed"), side by side:

    editor_mask_<name>.npy
        (H, W) uint8 region of the fixed mask: the union of the training frames' landmark
        masks and of their mirror images (mask_generator.fixed_region), shaped by the
        name's FixedRegionShape (mask_generator.editor_region)
    latents_masked_<name>.npy, latents_masked_<name>_flipped.npy
        the frames masked with that region
    editor_mask_<name>.json
        written last: the editor mask the latents were made with, the shape its region was
        made with (the name's, scaled to the crop's face: FixedRegionShape.scaled), the crop
        of the frames it was made from (data/crop.py), the region's digest and the digest of
        the training split it was made from. The region is read only when the record
        matches all of them, so the region, its latents, the frames and the split cannot
        drift apart. A record without a crop was made from frames of the default crop.
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from ..models.editor_mask import (
    EDITOR_MASK_FIXED,
    EDITOR_MASK_LANDMARKS,
    FIXED_REGIONS,
    LANDMARK_EDITOR_MASK,
    EditorMask,
    check_editor_mask_name,
    region_digest,
)
from .config import CONFIG, FileNames as FILES
from .crop import CROP_KEY, Crop, character_crop

# The record's key of the shape a fixed region was made with
RECORD_SHAPE_KEY = "shape"


def region_shape(name: str, crop: Crop):
    """The FixedRegionShape the fixed editor mask of a name takes in a crop: its own, scaled
    to the crop's face (FixedRegionShape.scaled)."""
    return FIXED_REGIONS[name].scaled(crop.face_scale)


def precompute_command(character_name: str, name: str, overwrite: bool = False) -> str:
    """The command that writes a character's latents for the editor mask of a name."""
    command = f"python -m flash_lips.scripts.preprocessing.precompute_latents --name {character_name}"
    if name != EDITOR_MASK_LANDMARKS:
        command += f" --editor-mask {name}"
    return command + (" --overwrite" if overwrite else "")


def masked_latent_files(latents_dir: Path, name: str) -> Tuple[Path, Path]:
    """(masked, masked_flipped): the latents of the frames masked with the editor mask of a
    name, and of the mirrored masked frames.

    Raises:
        ValueError: an unknown name.
    """
    latents_dir = Path(latents_dir)
    if check_editor_mask_name(name) == EDITOR_MASK_LANDMARKS:
        return latents_dir / FILES.LATENTS_MASKED_FILE, latents_dir / FILES.LATENTS_MASKED_FLIPPED_FILE
    return (latents_dir / FILES.LATENTS_MASKED_REGION_PATTERN.format(name),
            latents_dir / FILES.LATENTS_MASKED_REGION_FLIPPED_PATTERN.format(name))


def region_files(latents_dir: Path, name: str) -> Tuple[Path, Path]:
    """(region, record): the files of the fixed editor mask of a name.

    Raises:
        ValueError: the name is not a fixed mask's.
    """
    if name not in FIXED_REGIONS:
        raise ValueError(f"The fixed editor masks are {tuple(FIXED_REGIONS)}, got {name!r}")
    latents_dir = Path(latents_dir)
    return (latents_dir / FILES.EDITOR_MASK_REGION_PATTERN.format(name),
            latents_dir / FILES.EDITOR_MASK_RECORD_PATTERN.format(name))


def train_split_file(character_dir: Path) -> Path:
    return Path(character_dir) / FILES.STAGE1_DIR / FILES.SPLITS_DIR / FILES.TRAIN_SPLIT


def split_digest(split_file: Path) -> str:
    """SHA-256 of a split file's frame indices."""
    indices = [int(line) for line in Path(split_file).read_text().split()]
    return hashlib.sha256(json.dumps(indices).encode()).hexdigest()


def fixed_mask_record(mask: EditorMask, character_dir: Path) -> Dict[str, object]:
    """The record of a fixed mask whose region was made from the character's current
    training split, in its crop."""
    split_file = train_split_file(character_dir)
    crop = character_crop(character_dir)
    return {
        "editor_mask": mask.name,
        RECORD_SHAPE_KEY: region_shape(mask.name, crop).as_record(),
        CROP_KEY: crop.as_record(),
        "region_sha256": region_digest(mask.region),
        "train_split_sha256": split_digest(split_file),
        "train_frames": len(split_file.read_text().split()),
        "region_fraction": float(np.asarray(mask.region, dtype=bool).mean()),
    }


def load_editor_mask(character_dir: Path, name: str) -> EditorMask:
    """The editor mask of a name for a character: the landmark mask, or the fixed region
    precompute_latents wrote beside the latents, checked against its record.

    A record without the shape is of the plain union (the only fixed mask whose records
    were written without one), and a shape without one of FixedRegionShape's fields has the
    field's default (FixedRegionShape.matches_record); a record without a crop was made from
    frames of the default crop (the default placement at DEFAULT_FACE_SIZE).

    Raises:
        FileNotFoundError: the fixed region, its record or the character's metadata.json is
            missing.
        ValueError: an unknown name; or the record does not name the mask, names another
            shape (the mask's shape changed since its region was made), another crop (the
            frames were cut again since), another region (the latents were made with
            another mask) or another training split (the split changed since the region
            was made).
    """
    if check_editor_mask_name(name) == EDITOR_MASK_LANDMARKS:
        return LANDMARK_EDITOR_MASK
    character_dir = Path(character_dir)
    character = character_dir.name
    latents_dir = character_dir / FILES.LATENTS_DIR
    region_file, record_file = region_files(latents_dir, name)
    for path in (region_file, record_file):
        if not path.exists():
            raise FileNotFoundError(
                f"The {name} editor mask needs {path.name} in {latents_dir}. "
                f"Run: {precompute_command(character, name)}"
            )
    region = np.load(region_file).astype(bool)
    record = json.loads(record_file.read_text())
    redo = f"Run: {precompute_command(character, name, overwrite=True)}"
    if record.get("editor_mask") != name:
        raise ValueError(
            f"{record_file} records the latents of the editor mask {record.get('editor_mask')!r}, "
            f"not {name!r}. {redo}"
        )
    crop = character_crop(character_dir)
    if CROP_KEY in record:
        made_in = Crop.from_record(record[CROP_KEY])
    else:
        made_in = Crop.placed(crop.face_alignment, CONFIG.DEFAULT_FACE_SIZE)
    if not made_in.matches(crop):
        raise ValueError(
            f"{record_file} records a region made from frames cut with the crop {made_in.describe()}; "
            f"{character}'s frames are cut with {crop.describe()}. {redo}"
        )
    shape = region_shape(name, crop)
    if not shape.matches_record(record.get(RECORD_SHAPE_KEY, FIXED_REGIONS[EDITOR_MASK_FIXED].as_record())):
        raise ValueError(
            f"{record_file} records the region made with the shape {record.get(RECORD_SHAPE_KEY)}; "
            f"the {name} editor mask's is {shape.as_record()}. {redo}"
        )
    if record.get("region_sha256") != region_digest(region):
        raise ValueError(
            f"{region_file.name} is not the region the {name} latents were made with "
            f"({record_file.name}). {redo}"
        )
    if record.get("train_split_sha256") != split_digest(train_split_file(character_dir)):
        raise ValueError(
            f"The {name} editor mask of {character} was made from another training split than "
            f"{FILES.TRAIN_SPLIT}: it must be made from the current training frames' masks. {redo}"
        )
    return EditorMask.fixed(region, name)
