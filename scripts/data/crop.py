"""
The crop a character's frames are cut with (preprocessing/face_extraction.py): recorded in
the character's metadata.json under "crop", and in every checkpoint trained on it
(models/provenance.py), so that a model is only ever run on frames cut the way it was
trained on.

A crop is:
    face_alignment  what each frame's similarity transform is fitted on (data/config.py,
                    FACE_ALIGNMENTS)
    placement       a scale and an offset applied to that alignment's template about the
                    crop's centre, in fractions of the crop's side: a template point u is
                    placed at 0.5 + scale * (u - 0.5) + offset. Scale 1 and offset 0 (the
                    default placement) leave the template as data/config.py and
                    CANONICAL_LANDMARKS_5_NORMALIZED give it; a smaller scale makes the face
                    smaller in the crop, and an offset moves it (a negative y moves it up)
    template        the placed template: the positions the alignment's points are fitted
                    onto, as (x, y) fractions of the crop's side (the pixel position is
                    face_size * u)
    face_size       the crop's side in pixels

A metadata.json without "crop" is read as the default placement of its recorded alignment
(character_crop).

face_scale is the size of the face in the crop's pixels relative to its size in the default
crop (the default placement at DEFAULT_FACE_SIZE). The pixel sizes measured on the face (the
mask dilations, the fixed hole's growth and raise, the reference blur) are multiplied by it.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from .config import CONFIG, FACE_ALIGNMENT_FIVE_POINTS, FACE_ALIGNMENT_STABLE_POINTS, FACE_ALIGNMENTS, FILES

# The five_points alignment's template: where InsightFace's five detector points (eye
# centres, nose tip, mouth corners, in its order) go, as (x, y) fractions of the crop's side
CANONICAL_LANDMARKS_5_NORMALIZED = np.array([
    [0.31, 0.35],  # Left eye center
    [0.69, 0.35],  # Right eye center
    [0.50, 0.55],  # Nose tip
    [0.35, 0.75],  # Left mouth corner
    [0.65, 0.75],  # Right mouth corner
], dtype=np.float32)

# The point a placement's scale is about: the crop's centre, in fractions of its side
PLACEMENT_CENTRE = 0.5
DEFAULT_PLACEMENT_SCALE = 1.0
DEFAULT_PLACEMENT_OFFSET: Tuple[float, float] = (0.0, 0.0)

# Two crops are the same when their templates agree within this, in fractions of the side
# (a millionth of a 256 px crop is 0.0003 px)
TEMPLATE_TOLERANCE = 1e-6

# metadata.json's key, and the checkpoints' extra_state key (models/provenance.py)
CROP_KEY = "crop"

# The default crop's face_scale
DEFAULT_FACE_SCALE = 1.0


def scaled_px(px: float, face_scale: float) -> int:
    """A size in the default crop's pixels, measured on the face, in the pixels of a crop
    whose face_scale is given: rounded half up, so that face_scale 1 returns it as it is."""
    return int(np.floor(px * face_scale + 0.5))


@dataclass(frozen=True)
class Placement:
    """A scale and an offset applied to an alignment's template, about the crop's centre
    (the module's docstring)."""
    scale: float = DEFAULT_PLACEMENT_SCALE
    offset: Tuple[float, float] = DEFAULT_PLACEMENT_OFFSET

    def __post_init__(self):
        offset = tuple(float(v) for v in self.offset)
        if len(offset) != 2:
            raise ValueError(f"A placement's offset is (x, y), got {self.offset!r}")
        if not float(self.scale) > 0:
            raise ValueError(f"A placement's scale must be positive, got {self.scale!r}")
        object.__setattr__(self, "scale", float(self.scale))
        object.__setattr__(self, "offset", offset)

    @property
    def is_default(self) -> bool:
        return self.scale == DEFAULT_PLACEMENT_SCALE and self.offset == DEFAULT_PLACEMENT_OFFSET

    def apply(self, points: np.ndarray) -> np.ndarray:
        """(..., 2) points in fractions of the crop's side, placed: scale * u + (1 - scale)
        * 0.5 + offset. A float array keeps its dtype, so the default placement returns
        the points unchanged, bit for bit."""
        points = np.asarray(points)
        dtype = points.dtype if np.issubdtype(points.dtype, np.floating) else np.float64
        shift = (1.0 - self.scale) * PLACEMENT_CENTRE + np.asarray(self.offset, dtype=np.float64)
        return (points * self.scale + shift).astype(dtype)

    def invert(self, points: np.ndarray) -> np.ndarray:
        """(..., 2) float64: where placed points lie at the default placement (apply's
        inverse)."""
        shift = (1.0 - self.scale) * PLACEMENT_CENTRE + np.asarray(self.offset, dtype=np.float64)
        return (np.asarray(points, dtype=np.float64) - shift) / self.scale

    def as_record(self) -> Dict[str, Any]:
        return {"scale": self.scale, "offset": list(self.offset)}

    @classmethod
    def from_record(cls, record: Dict[str, Any]) -> "Placement":
        return cls(scale=record["scale"], offset=tuple(record["offset"]))

    def describe(self) -> str:
        return f"scale {self.scale:.6g}, offset ({self.offset[0]:+.6f}, {self.offset[1]:+.6f})"


def base_template(face_alignment: str) -> np.ndarray:
    """(K, 2) the template of an alignment at the default placement, in fractions of the
    crop's side: CANONICAL_LANDMARKS_5_NORMALIZED (float32) or
    CONFIG.STABLE_LANDMARKS_NORMALIZED (float64).

    Raises:
        ValueError: an unknown alignment.
    """
    if face_alignment == FACE_ALIGNMENT_FIVE_POINTS:
        return CANONICAL_LANDMARKS_5_NORMALIZED
    if face_alignment == FACE_ALIGNMENT_STABLE_POINTS:
        return np.asarray(CONFIG.STABLE_LANDMARKS_NORMALIZED, dtype=np.float64)
    raise ValueError(f"Unknown face alignment {face_alignment!r}: one of {', '.join(FACE_ALIGNMENTS)}")


@dataclass(frozen=True)
class Crop:
    """The crop a character's frames are cut with (the module's docstring)."""
    face_alignment: str
    face_size: int
    placement: Placement
    template: Tuple[Tuple[float, float], ...]

    @classmethod
    def placed(cls, face_alignment: str, face_size: int, placement: Placement = Placement()) -> "Crop":
        """The crop of an alignment's template under a placement, at a size."""
        template = placement.apply(base_template(face_alignment)).astype(np.float64)
        return cls(face_alignment, int(face_size), placement, tuple(tuple(p) for p in template.tolist()))

    @property
    def face_scale(self) -> float:
        """The face's size in this crop's pixels relative to the default crop's."""
        return self.face_size / CONFIG.DEFAULT_FACE_SIZE * self.placement.scale

    @property
    def image_size(self) -> Tuple[int, int]:
        """(H, W) of the crop."""
        return self.face_size, self.face_size

    def template_px(self) -> np.ndarray:
        """(K, 2) float64 the template in this crop's pixels."""
        return np.asarray(self.template, dtype=np.float64) * self.face_size

    def from_default_pixels(self, points) -> np.ndarray:
        """(..., 2) float64: where points given in the default crop's pixels (the default
        placement at DEFAULT_FACE_SIZE) lie in this crop's pixels, for the same face. Exact
        when both crops are fitted on the same alignment, whose least-squares fit commutes
        with the placement's similarity."""
        normalized = np.asarray(points, dtype=np.float64) / CONFIG.DEFAULT_FACE_SIZE
        return self.placement.apply(normalized) * self.face_size

    def matches(self, other: "Crop") -> bool:
        """Whether two crops cut the same pixels from a frame: the same alignment and size,
        and templates within TEMPLATE_TOLERANCE."""
        mine, theirs = np.asarray(self.template), np.asarray(other.template)
        return (self.face_alignment == other.face_alignment and self.face_size == other.face_size
                and mine.shape == theirs.shape and bool(np.allclose(mine, theirs, rtol=0, atol=TEMPLATE_TOLERANCE)))

    def describe(self) -> str:
        return f"{self.face_alignment} at {self.face_size} px, placement {self.placement.describe()}"

    def as_record(self) -> Dict[str, Any]:
        return {
            "face_alignment": self.face_alignment,
            "face_size": self.face_size,
            "placement": self.placement.as_record(),
            "template": [list(p) for p in self.template],
        }

    @classmethod
    def from_record(cls, record: Dict[str, Any]) -> "Crop":
        """Raises:
            ValueError: the record lacks a field.
        """
        missing = [k for k in ("face_alignment", "face_size", "placement", "template") if k not in record]
        if missing:
            raise ValueError(f"A crop record needs {missing}: {record!r}")
        return cls(
            face_alignment=record["face_alignment"],
            face_size=int(record["face_size"]),
            placement=Placement.from_record(record["placement"]),
            template=tuple(tuple(float(v) for v in p) for p in record["template"]),
        )


def crop_of_metadata(metadata: Dict[str, Any], source: str) -> Crop:
    """The crop a prepared character's metadata.json records: its "crop", or without one
    the default placement of its face_alignment (five_points when it records none) at its
    face_size.

    Raises:
        ValueError: neither a crop nor a face_size is recorded, or the crop's size or
            alignment differs from the metadata's own.
    """
    if CROP_KEY in metadata:
        crop = Crop.from_record(metadata[CROP_KEY])
        for key in ("face_size", "face_alignment"):
            if key in metadata and metadata[key] != getattr(crop, key):
                raise ValueError(f"{source} records {key} {metadata[key]!r} but a crop of {getattr(crop, key)!r}")
        return crop
    if "face_size" not in metadata:
        raise ValueError(
            f"{source} records neither the crop nor the face_size its frames were cut at. "
            "Prepare the character again: python -m flash_lips.scripts.preprocessing.prepare_character "
            "--name <character> --clean --video <video>"
        )
    return Crop.placed(metadata.get("face_alignment", FACE_ALIGNMENT_FIVE_POINTS), metadata["face_size"])


def character_crop(character_dir: Path) -> Crop:
    """The crop a prepared character's (or held-out clip's) frames were cut with
    (crop_of_metadata).

    Raises:
        FileNotFoundError: the directory has no metadata.json.
        ValueError: crop_of_metadata's.
    """
    metadata_path = Path(character_dir) / FILES.METADATA_FILE
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"No {FILES.METADATA_FILE} in {character_dir}: the crop its frames were cut with is recorded there. "
            "Prepare it with python -m flash_lips.scripts.preprocessing.prepare_character"
        )
    return crop_of_metadata(json.loads(metadata_path.read_text(encoding="utf-8")), str(metadata_path))
