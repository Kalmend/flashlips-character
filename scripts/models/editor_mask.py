"""
The Stage 1 editor's input mask: the region of the edited frame that is zeroed before the
editor sees it, and that the editor generates.

Kinds:
    landmarks  each frame's own mouth mask (MaskGenerator.create_mouth_mask: the convex
               hull of the frame's mouth, chin and jaw landmarks, dilated). Its outline
               follows the frame's jaw, so it shows the editor how open the frame's own
               mouth is.
    fixed      one region for every frame of a character, made from the union of the
               landmark masks of the character's training frames and of their mirror images
               (mask_generator.fixed_region). Its outline is the same in every frame, so it
               shows nothing of the frame's mouth.

A fixed mask has a name (FIXED_REGIONS) that says how its region is made from the union:
    fixed                           the union itself
    fixed_grown8                    the union dilated by a disc of radius 8
    fixed_raised16                  each of the union's columns with its top edge raised by 16 rows
    fixed_rectangle                 the union's bounding rectangle
    fixed_rectangle_raised16        that rectangle with its top raised by 16 rows
    fixed_oval_outline10_raised16   a flat top at that rectangle's top and, below it, the
                                    smallest half-ellipse centred on the crop's middle column
                                    that holds every training frame's face-outline points
                                    below the top (InsightFace 0-32), each grown by a disc of
                                    radius 10, and their mirror images
    fixed_lower_head10_raised16     below the same flat top, every training frame's face
                                    outline as a polygon, united, grown by a disc of radius 10
                                    and mirrored: the lower head
    fixed_lower_head10_raised16_nose  the lower head with the nose cut out: every training
                                    frame's nose as a polygon (the bridge, the wings and the
                                    base), united and mirrored, except where it meets a frame's
                                    mouth-and-jaw hull or its mirror image, so that the nose
                                    stays the frame's down to its base
The last three take only their top row from the union; they are for a crop with room below the
chin, where they can leave the crop's bottom corners (neck, collar, shoulders) to the frame.
The sizes are the default crop's pixels; a crop that draws the face at another scale
(data/crop.py, face_scale) takes them scaled with it (FixedRegionShape.scaled), as the union's
own landmark masks are (MaskGenerator).
The larger ones hide more of the face around the mouth, which carries the edited frame's
opening into the output (docs/tickets/experiments/tickets/EX-25-a-larger-hole).
training.editor_mask and precompute_latents --editor-mask take a name of EDITOR_MASKS: the
landmark mask's (its kind) or a fixed mask's.

The mask is the editor's input only: the lips encoder always crops the mouth from the
landmark mask, and the lips loss always covers the target's own lips.

An editor carries its mask (VisualEditor.editor_mask) and records it in its checkpoints;
a checkpoint without the record is a landmark-mask editor, and a fixed-mask checkpoint
without the name is the plain union's ("fixed").
"""

import hashlib
from dataclasses import asdict, dataclass, replace
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch

EDITOR_MASK_LANDMARKS = "landmarks"
EDITOR_MASK_FIXED = "fixed"
EDITOR_MASK_KINDS = (EDITOR_MASK_LANDMARKS, EDITOR_MASK_FIXED)


@dataclass(frozen=True)
class FixedRegionShape:
    """How a fixed mask's region is made from the union of the training frames' landmark
    masks (mask_generator.fixed_region), the steps in this order
    (mask_generator.shaped_region):

    Attributes:
        grow_px:   the region dilated by a disc of this radius (0: not dilated).
        raise_px:  each of its columns' top edge raised by this many rows (0: not raised).
        rectangle: the region's bounding rectangle; after raise_px, so its top is raised too.
        half_oval: below the region's top row (after raise_px, so it is raised too), the
                   smallest half-ellipse with that row as its flat top that holds the training
                   frames' face-outline points below it, each grown by outline_margin_px, and
                   their mirror images (mask_generator.outline_half_oval).
        lower_head: below the same row, the training frames' face-outline polygons, united,
                   grown by outline_margin_px and mirrored (mask_generator.lower_head).
        outline_margin_px: the radius of the disc half_oval and lower_head grow the face
                   outline by.
        cut_nose:  the training frames' noses taken out of the shape made from the face outline
                   where they meet no frame's mouth-and-jaw hull (mask_generator.nose_notch).

    Raises:
        ValueError: more than one of rectangle, half_oval and lower_head; outline_margin_px
            negative, or non-zero without half_oval or lower_head; cut_nose without them.
    """
    grow_px: int = 0
    raise_px: int = 0
    rectangle: bool = False
    half_oval: bool = False
    lower_head: bool = False
    outline_margin_px: int = 0
    cut_nose: bool = False

    def __post_init__(self):
        if self.rectangle + self.half_oval + self.lower_head > 1:
            raise ValueError("A fixed region's shape is one of a rectangle, a half-oval and a lower head")
        if self.outline_margin_px < 0:
            raise ValueError(f"outline_margin_px is a radius, got {self.outline_margin_px}")
        if self.outline_margin_px and not self.from_outline:
            raise ValueError("outline_margin_px grows the face outline: the shape is not made from it")
        if self.cut_nose and not self.from_outline:
            raise ValueError("cut_nose cuts the nose out of a shape made from the face outline: the shape is not")

    @property
    def from_outline(self) -> bool:
        """Whether the shape is made from the training frames' face outline (half_oval,
        lower_head), the region giving it only its top row."""
        return self.half_oval or self.lower_head

    def as_record(self) -> Dict[str, Any]:
        return asdict(self)

    def matches_record(self, record: Mapping[str, Any]) -> bool:
        """Whether a record (as_record) is of this shape. A field the record lacks counts as
        the field's default, so a record names the shape whatever fields it was written with."""
        return {**asdict(FixedRegionShape()), **record} == self.as_record()

    def scaled(self, face_scale: float) -> "FixedRegionShape":
        """The shape in the pixels of a crop that draws the face at face_scale
        (data/crop.py): the grow, the raise and the outline's margin scaled and rounded half up."""
        # Imported here: the data package imports this module
        from ..data.crop import scaled_px

        return replace(self, grow_px=scaled_px(self.grow_px, face_scale), raise_px=scaled_px(self.raise_px, face_scale),
                       outline_margin_px=scaled_px(self.outline_margin_px, face_scale))


# The fixed masks by name (the module's docstring describes them)
FIXED_REGIONS: Mapping[str, FixedRegionShape] = MappingProxyType({
    EDITOR_MASK_FIXED: FixedRegionShape(),
    "fixed_grown8": FixedRegionShape(grow_px=8),
    "fixed_raised16": FixedRegionShape(raise_px=16),
    "fixed_rectangle": FixedRegionShape(rectangle=True),
    "fixed_rectangle_raised16": FixedRegionShape(raise_px=16, rectangle=True),
    "fixed_oval_outline10_raised16": FixedRegionShape(raise_px=16, half_oval=True, outline_margin_px=10),
    "fixed_lower_head10_raised16": FixedRegionShape(raise_px=16, lower_head=True, outline_margin_px=10),
    "fixed_lower_head10_raised16_nose": FixedRegionShape(raise_px=16, lower_head=True, outline_margin_px=10,
                                                         cut_nose=True),
})
# The names training.editor_mask takes: the landmark mask, and the fixed masks
EDITOR_MASKS = (EDITOR_MASK_LANDMARKS, *FIXED_REGIONS)

# Checkpoint keys: the kind in the checkpoint's model_config; a fixed mask's region and
# name beside it
CHECKPOINT_KIND_KEY = "editor_mask"
CHECKPOINT_REGION_KEY = "editor_mask_region"
CHECKPOINT_NAME_KEY = "editor_mask_name"


def check_editor_mask_kind(kind: str) -> str:
    """kind, if it is one of EDITOR_MASK_KINDS.

    Raises:
        ValueError: it is not.
    """
    if kind not in EDITOR_MASK_KINDS:
        raise ValueError(f"The editor mask's kind must be one of {EDITOR_MASK_KINDS}, got {kind!r}")
    return kind


def check_editor_mask_name(name: str) -> str:
    """name, if it is one of EDITOR_MASKS.

    Raises:
        ValueError: it is not.
    """
    if name not in EDITOR_MASKS:
        raise ValueError(f"The editor mask must be one of {EDITOR_MASKS}, got {name!r}")
    return name


def kind_of(name: str) -> str:
    """The kind of the editor mask of a name (EDITOR_MASKS).

    Raises:
        ValueError: an unknown name.
    """
    return EDITOR_MASK_LANDMARKS if check_editor_mask_name(name) == EDITOR_MASK_LANDMARKS else EDITOR_MASK_FIXED


def region_digest(region: np.ndarray) -> str:
    """SHA-256 of a region's shape and pixels: names the region in the records of the
    latents made with it."""
    region = np.ascontiguousarray(region, dtype=bool)
    digest = hashlib.sha256(repr(region.shape).encode())
    digest.update(region.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True, eq=False)
class EditorMask:
    """The mask an editor takes: its kind and name, and for a fixed mask its region.

    Attributes:
        kind:   one of EDITOR_MASK_KINDS.
        region: fixed: (H, W) bool, True where the frame is zeroed; landmarks: None.
        name:   one of EDITOR_MASKS: the kind's for a landmark mask, one of FIXED_REGIONS
                for a fixed one; None stands for the kind's own name.

    Raises:
        ValueError: an unknown kind or name, a name of the other kind, a fixed mask
            without a 2-D, non-empty region, or a landmark mask with one.
    """
    kind: str
    region: Optional[np.ndarray] = None
    name: Optional[str] = None

    def __post_init__(self):
        check_editor_mask_kind(self.kind)
        name = self.kind if self.name is None else self.name
        if kind_of(name) != self.kind:
            raise ValueError(f"The editor mask {name!r} is not of the kind {self.kind!r}")
        object.__setattr__(self, "name", name)
        if self.kind == EDITOR_MASK_LANDMARKS:
            if self.region is not None:
                raise ValueError("A landmark editor mask has no region: each frame has its own")
            return
        if self.region is None:
            raise ValueError("A fixed editor mask needs its region")
        region = np.array(self.region, dtype=bool)
        if region.ndim != 2 or not region.any():
            raise ValueError(f"A fixed editor mask's region is a non-empty (H, W) mask, got shape {region.shape}")
        region.flags.writeable = False
        object.__setattr__(self, "region", region)

    @classmethod
    def landmarks(cls) -> "EditorMask":
        return cls(EDITOR_MASK_LANDMARKS)

    @classmethod
    def fixed(cls, region: np.ndarray, name: str = EDITOR_MASK_FIXED) -> "EditorMask":
        """A fixed mask: its region, and the name of the FIXED_REGIONS shape it was made with."""
        return cls(EDITOR_MASK_FIXED, region, name)

    def __eq__(self, other) -> bool:
        if not isinstance(other, EditorMask) or self.kind != other.kind or self.name != other.name:
            return False
        if self.region is None or other.region is None:
            return self.region is other.region
        return self.region.shape == other.region.shape and bool(np.array_equal(self.region, other.region))

    __hash__ = None

    def describe(self) -> str:
        if self.region is None:
            return self.name
        return f"{self.name} ({self.region.mean():.1%} of the {self.region.shape[1]}x{self.region.shape[0]} crop)"

    def _region_tensor(self, shape, like: torch.Tensor) -> torch.Tensor:
        if tuple(shape[-2:]) != self.region.shape:
            raise ValueError(
                f"The fixed editor mask is {self.region.shape}; the frames are {tuple(shape[-2:])}"
            )
        return torch.tensor(self.region, device=like.device, dtype=like.dtype)  # a copy: the region is read-only

    def mask(self, generator, frame_idx: int) -> torch.Tensor:
        """(1, H, W) float32 mask of one frame, 1 where the editor's input is zeroed.

        Args:
            generator: the MaskGenerator of the frames' landmarks; a fixed mask does not
                read it beyond its image size.
            frame_idx: the frame's index in the generator's landmarks.
        """
        if self.region is None:
            return generator.create_mouth_mask(frame_idx)
        return self._region_tensor(tuple(generator.image_size), torch.zeros(()))[None]

    def for_frames(self, mouth_masks: torch.Tensor) -> torch.Tensor:
        """The editor's masks of frames, given the frames' landmark mouth masks: the same
        masks for a landmark mask, the region in each frame's place for a fixed one.

        Args:
            mouth_masks: (..., H, W) landmark masks (MaskGenerator.create_mouth_mask).

        Returns:
            Same shape, dtype and device as mouth_masks.
        """
        if self.region is None:
            return mouth_masks
        return self._region_tensor(mouth_masks.shape, mouth_masks).expand_as(mouth_masks).clone()

    def checkpoint_entries(self) -> Dict[str, Any]:
        """The checkpoint entries beside model_config that record a fixed mask's region and
        name: none for a landmark mask."""
        if self.region is None:
            return {}
        return {CHECKPOINT_REGION_KEY: torch.from_numpy(self.region.astype(np.uint8)), CHECKPOINT_NAME_KEY: self.name}

    @classmethod
    def from_checkpoint(cls, checkpoint: Dict[str, Any]) -> "EditorMask":
        """The mask a visual editor checkpoint records; a checkpoint without the record is
        a landmark-mask editor, and a fixed-mask checkpoint without the name is the plain
        union's (EDITOR_MASK_FIXED).

        Raises:
            ValueError: the record is unknown or inconsistent (a fixed kind without its
                region, a region without the fixed kind, a name of the other kind).
        """
        kind = checkpoint.get("model_config", {}).get(CHECKPOINT_KIND_KEY, EDITOR_MASK_LANDMARKS)
        region = checkpoint.get(CHECKPOINT_REGION_KEY)
        if region is not None:
            region = torch.as_tensor(region).cpu().numpy().astype(bool)
        return cls(kind, region, checkpoint.get(CHECKPOINT_NAME_KEY))


LANDMARK_EDITOR_MASK = EditorMask.landmarks()


def editor_mask_of(editor: torch.nn.Module) -> EditorMask:
    """The input mask a visual editor was trained with (VisualEditor.editor_mask).

    Raises:
        TypeError: the module carries no EditorMask.
    """
    mask = getattr(editor, "editor_mask", None)
    if not isinstance(mask, EditorMask):
        raise TypeError(
            f"{type(editor).__name__} carries no editor mask: pass a VisualEditor (load it with "
            "visual_editor.load_checkpoint, which reads the mask the editor was trained with)"
        )
    return mask
