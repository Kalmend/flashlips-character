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

A region can instead be another prepared character's of the same crop (borrow_region), so
that two characters train with the same hole whatever their frames: the region is copied,
and beside it
    editor_mask_<name>_source.json
        written last by borrow_region: the character it came from, its digest and its
        record there
    editor_mask_<name>_outside.txt
        the character's frames whose mouth-and-jaw hull, or its mirror image, leaves the
        region (mask_generator.frames_outside), one per line: the hole would show their
        mouth, so no split may hold them
The record of a borrowed region's latents holds the source record and the digest of the
outside frames in place of the training split's: the region does not depend on the split.
A run that encodes its latents itself (data/latent_cache.py) reads a borrowed region whose
latents were never made on its source record alone (load_editor_mask's without_latents).
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from ..models.editor_mask import (
    EDITOR_MASK_FIXED,
    EDITOR_MASK_LANDMARKS,
    FIXED_REGIONS,
    LANDMARK_EDITOR_MASK,
    EditorMask,
    check_editor_mask_name,
    kind_of,
    region_digest,
)
from .config import CONFIG, FileNames as FILES
from .crop import CROP_KEY, Crop, character_crop

logger = logging.getLogger(__name__)

# The record's key of the shape a fixed region was made with
RECORD_SHAPE_KEY = "shape"
# The record's key of a borrowed region's source (borrow_region), and of the digest and
# count of the frames outside it
RECORD_SOURCE_KEY = "source"
RECORD_OUTSIDE_DIGEST_KEY = "outside_frames_sha256"
RECORD_OUTSIDE_COUNT_KEY = "outside_frames"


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


def train_split_file(character_dir: Path, file_name: str = FILES.TRAIN_SPLIT) -> Path:
    """The training split file of a character: train.txt, or another file of its splits
    directory that holds a run's training frames (VisualEditorDataset's train_split)."""
    return Path(character_dir) / FILES.STAGE1_DIR / FILES.SPLITS_DIR / file_name


def read_frame_list(path: Path) -> np.ndarray:
    """(K,) int64: the frame numbers of a file of one number per line (a split file)."""
    return np.array([int(line) for line in Path(path).read_text().split()], dtype=np.int64)


def write_frame_list(path: Path, frames: Sequence[int]) -> None:
    """Write frame numbers one per line, as the split files hold them."""
    Path(path).write_text("".join(f"{int(i)}\n" for i in frames))


def split_digest(split_file: Path) -> str:
    """SHA-256 of a split file's frame indices."""
    indices = [int(line) for line in Path(split_file).read_text().split()]
    return hashlib.sha256(json.dumps(indices).encode()).hexdigest()


def borrowed_files(latents_dir: Path, name: str) -> Tuple[Path, Path]:
    """(source, outside): the files of a borrowed fixed region of a name (borrow_region).

    Raises:
        ValueError: the name is not a fixed mask's.
    """
    region_files(latents_dir, name)  # checks the name
    latents_dir = Path(latents_dir)
    return (latents_dir / FILES.EDITOR_MASK_SOURCE_PATTERN.format(name),
            latents_dir / FILES.EDITOR_MASK_OUTSIDE_PATTERN.format(name))


def borrow_command(character_name: str, source: str, name: str) -> str:
    """The command that gives a character another character's fixed region of a name."""
    return (f"python -m flash_lips.scripts.preprocessing.borrow_editor_mask --name {character_name} "
            f"--from {source} --editor-mask {name}")


def borrowed_source(character_dir: Path, name: str) -> Optional[Dict[str, object]]:
    """The source record of a character's fixed region of a name when the region was
    borrowed (borrow_region), checked against the region file; None when the region is
    the character's own (no source record).

    Raises:
        FileNotFoundError: the source record is there but the region or the outside frames
            are not.
        ValueError: the region is not the one the source record names.
    """
    character_dir = Path(character_dir)
    latents_dir = character_dir / FILES.LATENTS_DIR
    source_file, outside_file = borrowed_files(latents_dir, name)
    if not source_file.exists():
        return None
    region_file, _ = region_files(latents_dir, name)
    source = json.loads(source_file.read_text())
    redo = f"Borrow it again: {borrow_command(character_dir.name, source.get('character', '<source>'), name)}"
    for path in (region_file, outside_file):
        if not path.exists():
            raise FileNotFoundError(f"{source_file} records a borrowed {name} region, but {path} is missing. {redo}")
    if source.get("region_sha256") != region_digest(np.load(region_file).astype(bool)):
        raise ValueError(f"{region_file} is not the region {source_file.name} records. {redo}")
    return source


def outside_frames(character_dir: Path, name: str) -> Optional[np.ndarray]:
    """(K,) int64: the frames whose mouth-and-jaw hull leaves a borrowed fixed region of a
    name (borrow_region), which no split may hold; None when the character's region of
    that name is not borrowed, or the name is the landmark mask's.

    Raises:
        FileNotFoundError, ValueError: as borrowed_source.
    """
    if check_editor_mask_name(name) == EDITOR_MASK_LANDMARKS:
        return None
    if borrowed_source(character_dir, name) is None:
        return None
    return read_frame_list(borrowed_files(Path(character_dir) / FILES.LATENTS_DIR, name)[1])


def borrow_region(character_dir: Path, source_dir: Path, name: str) -> np.ndarray:
    """Give a character the fixed region of the editor mask of a name that another prepared
    character of the same crop has (load_editor_mask), so that both train with the same
    hole: the region is copied beside the character's latents, with the frames whose
    mouth-and-jaw hull leaves it and, last, its source record (the module's docstring). The
    record of the latents of an earlier region of that name is removed: precompute_latents
    --editor-mask <name> makes the region's latents next, from the borrowed region.

    Returns:
        The frames outside the region (mask_generator.frames_outside).

    Raises:
        ValueError: the name is not a fixed mask's, the character is the source, or the
            source is cut with another crop; the source's region does not load
            (load_editor_mask).
        FileNotFoundError: either character's metadata.json, the source's region or record,
            or the character's landmarks are missing.
    """
    from ..training.mask_generator import frames_outside

    character_dir, source_dir = Path(character_dir), Path(source_dir)
    if kind_of(name) != EDITOR_MASK_FIXED:
        raise ValueError(f"Only a fixed editor mask has a region to borrow, not {name!r}")
    if character_dir.resolve() == source_dir.resolve():
        raise ValueError(f"{character_dir} cannot borrow its own region")
    crop, source_crop = character_crop(character_dir), character_crop(source_dir)
    if not source_crop.matches(crop):
        raise ValueError(
            f"{source_dir.name} is cut with the crop {source_crop.describe()}, {character_dir.name} with "
            f"{crop.describe()}: a region is a set of pixels of one crop"
        )
    source_mask = load_editor_mask(source_dir, name)
    _, source_record_file = region_files(source_dir / FILES.LATENTS_DIR, name)
    landmarks_file = character_dir / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE
    if not landmarks_file.exists():
        raise FileNotFoundError(f"Landmarks not found: {landmarks_file}. Prepare {character_dir.name} first.")
    outside = frames_outside(np.load(landmarks_file, mmap_mode="r"), source_mask.region)

    latents_dir = character_dir / FILES.LATENTS_DIR
    latents_dir.mkdir(parents=True, exist_ok=True)
    region_file, record_file = region_files(latents_dir, name)
    source_file, outside_file = borrowed_files(latents_dir, name)
    # Until the source record is written last, the character has no borrowed region
    for stale in (source_file, record_file):
        stale.unlink(missing_ok=True)
    np.save(region_file, source_mask.region.astype(np.uint8))
    write_frame_list(outside_file, outside)
    source_file.write_text(json.dumps({
        "character": source_dir.name,
        "editor_mask": name,
        "region_sha256": region_digest(source_mask.region),
        "record": json.loads(source_record_file.read_text()),
    }, indent=2))
    logger.info(
        f"{character_dir.name} has {source_dir.name}'s {source_mask.describe()}; {len(outside)} of its "
        f"{len(np.load(landmarks_file, mmap_mode='r'))} frames have a mouth-and-jaw hull outside it ({outside_file.name})"
    )
    return outside


def fixed_mask_record(mask: EditorMask, character_dir: Path) -> Dict[str, object]:
    """The record of a fixed mask's latents: of a region borrowed from another character
    (borrowed_source), with its source and its outside frames; else of a region made from
    the character's current training split, in its crop."""
    crop = character_crop(character_dir)
    record = {
        "editor_mask": mask.name,
        RECORD_SHAPE_KEY: region_shape(mask.name, crop).as_record(),
        CROP_KEY: crop.as_record(),
        "region_sha256": region_digest(mask.region),
        "region_fraction": float(np.asarray(mask.region, dtype=bool).mean()),
    }
    source = borrowed_source(character_dir, mask.name)
    if source is not None:
        outside_file = borrowed_files(Path(character_dir) / FILES.LATENTS_DIR, mask.name)[1]
        return {
            **record,
            RECORD_SOURCE_KEY: source,
            RECORD_OUTSIDE_DIGEST_KEY: split_digest(outside_file),
            RECORD_OUTSIDE_COUNT_KEY: len(read_frame_list(outside_file)),
        }
    split_file = train_split_file(character_dir)
    return {
        **record,
        "train_split_sha256": split_digest(split_file),
        "train_frames": len(split_file.read_text().split()),
    }


def _unrecorded_borrowed_region(character_dir: Path, name: str) -> Optional[EditorMask]:
    """A borrowed fixed region of a name whose latents were never made (no record of them and
    no masked latent file), checked against its source record: the region, the shape and the
    crop the source made it with. None when the region is not borrowed, has a record, or has
    masked latent files.

    Raises:
        FileNotFoundError, ValueError: as borrowed_source; the source record names another
            mask, a region of another shape or crop.
    """
    character_dir = Path(character_dir)
    latents_dir = character_dir / FILES.LATENTS_DIR
    region_file, record_file = region_files(latents_dir, name)
    if record_file.exists() or any(path.exists() for path in masked_latent_files(latents_dir, name)):
        return None
    source = borrowed_source(character_dir, name)
    if source is None:
        return None
    redo = f"Borrow it again: {borrow_command(character_dir.name, source.get('character', '<source>'), name)}"
    made_with = source.get("record", {})
    crop = character_crop(character_dir)
    if source.get("editor_mask") != name or made_with.get("editor_mask") != name:
        raise ValueError(f"The {name} region of {character_dir.name} was borrowed as another mask's. {redo}")
    # As load_editor_mask reads a record: without a crop, the default crop; without a shape, the plain union's
    if CROP_KEY in made_with:
        made_in = Crop.from_record(made_with[CROP_KEY])
    else:
        made_in = Crop.placed(crop.face_alignment, CONFIG.DEFAULT_FACE_SIZE)
    if not made_in.matches(crop):
        raise ValueError(f"The {name} region of {character_dir.name} was made in another crop than its frames'. {redo}")
    if not region_shape(name, crop).matches_record(
            made_with.get(RECORD_SHAPE_KEY, FIXED_REGIONS[EDITOR_MASK_FIXED].as_record())):
        raise ValueError(f"The {name} region of {character_dir.name} was made with another shape than the mask's. {redo}")
    return EditorMask.fixed(np.load(region_file).astype(bool), name)


def load_editor_mask(
    character_dir: Path, name: str, train_split: str = FILES.TRAIN_SPLIT, without_latents: bool = False,
) -> EditorMask:
    """The editor mask of a name for a character: the landmark mask, or the fixed region
    precompute_latents wrote beside the latents, checked against its record.

    A record without the shape is of the plain union (the only fixed mask whose records
    were written without one), and a shape without one of FixedRegionShape's fields has the
    field's default (FixedRegionShape.matches_record); a record without a crop was made from
    frames of the default crop (the default placement at DEFAULT_FACE_SIZE). A region
    borrowed from another character (borrow_region) is checked against its source record
    and its outside frames instead of the training split.

    Args:
        train_split: the file under stage1/splits/ that holds the run's training frames
            (train_split_file): a region made from the character's own frames must have been
            made from it.
        without_latents: the run encodes the latents itself (data/latent_cache.py): a
            borrowed region whose latents were never made, so that it has no record, is
            checked against its source record alone (_unrecorded_borrowed_region).

    Raises:
        FileNotFoundError: the fixed region, its record or the character's metadata.json is
            missing; a borrowed region's outside frames are missing.
        ValueError: an unknown name; or the record does not name the mask, names another
            shape (the mask's shape changed since its region was made), another crop (the
            frames were cut again since), another region (the latents were made with
            another mask) or another training split (the split changed since the region
            was made); a borrowed region's record names another source or other outside
            frames than its files, or a region of the character's own has a source record.
    """
    if check_editor_mask_name(name) == EDITOR_MASK_LANDMARKS:
        return LANDMARK_EDITOR_MASK
    character_dir = Path(character_dir)
    if without_latents:
        unrecorded = _unrecorded_borrowed_region(character_dir, name)
        if unrecorded is not None:
            return unrecorded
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
    source = borrowed_source(character_dir, name)
    if RECORD_SOURCE_KEY in record or source is not None:
        def described(source_record) -> str:
            return "its own" if source_record is None else f"borrowed from {source_record.get('character')}"

        recorded = record.get(RECORD_SOURCE_KEY)
        if recorded != source:
            raise ValueError(
                f"{record_file} records the latents of a region {described(recorded)}; {character}'s "
                f"{name} region is {described(source)}. {redo}"
            )
        outside_file = borrowed_files(latents_dir, name)[1]
        if record.get(RECORD_OUTSIDE_DIGEST_KEY) != split_digest(outside_file):
            raise ValueError(f"{outside_file.name} is not the list of outside frames {record_file.name} records. {redo}")
        return EditorMask.fixed(region, name)
    split_file = train_split_file(character_dir, train_split)
    if record.get("train_split_sha256") != split_digest(split_file):
        raise ValueError(
            f"The {name} editor mask of {character} was made from another training split than "
            f"{split_file.name}: it must be made from the current training frames' masks. "
            f"precompute_latents makes it from {FILES.TRAIN_SPLIT}; a run on another training split takes a "
            f"region borrowed from another character ({borrow_command(character, '<character>', name)}). {redo}"
        )
    return EditorMask.fixed(region, name)
