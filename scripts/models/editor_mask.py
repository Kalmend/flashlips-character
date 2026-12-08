"""
The Stage 1 editor's input mask: the region of the edited frame that is zeroed before the
editor sees it, and that the editor generates.

Kinds:
    landmarks  each frame's own mouth mask (MaskGenerator.create_mouth_mask: the convex
               hull of the frame's mouth, chin and jaw landmarks, dilated). Its outline
               follows the frame's jaw, so it shows the editor how open the frame's own
               mouth is.
    fixed      one region for every frame of a character: the union of the landmark masks
               of the character's training frames and of their mirror images
               (mask_generator.fixed_region). Its outline is the same in every frame, so it
               shows nothing of the frame's mouth.

The mask is the editor's input only: the lips encoder always crops the mouth from the
landmark mask, and the lips loss always covers the target's own lips.

An editor carries its mask (VisualEditor.editor_mask) and records it in its checkpoints;
a checkpoint without the record is a landmark-mask editor.
"""

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch

EDITOR_MASK_LANDMARKS = "landmarks"
EDITOR_MASK_FIXED = "fixed"
EDITOR_MASK_KINDS = (EDITOR_MASK_LANDMARKS, EDITOR_MASK_FIXED)

# Checkpoint keys: the kind in the checkpoint's model_config, the fixed region beside it
CHECKPOINT_KIND_KEY = "editor_mask"
CHECKPOINT_REGION_KEY = "editor_mask_region"


def check_editor_mask_kind(kind: str) -> str:
    """kind, if it is one of EDITOR_MASK_KINDS.

    Raises:
        ValueError: it is not.
    """
    if kind not in EDITOR_MASK_KINDS:
        raise ValueError(f"The editor mask must be one of {EDITOR_MASK_KINDS}, got {kind!r}")
    return kind


def region_digest(region: np.ndarray) -> str:
    """SHA-256 of a region's shape and pixels: names the region in the records of the
    latents made with it."""
    region = np.ascontiguousarray(region, dtype=bool)
    digest = hashlib.sha256(repr(region.shape).encode())
    digest.update(region.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True, eq=False)
class EditorMask:
    """The mask an editor takes: its kind, and for a fixed mask its region.

    Attributes:
        kind:   one of EDITOR_MASK_KINDS.
        region: fixed: (H, W) bool, True where the frame is zeroed; landmarks: None.

    Raises:
        ValueError: an unknown kind, a fixed mask without a 2-D, non-empty region, or a
            landmark mask with one.
    """
    kind: str
    region: Optional[np.ndarray] = None

    def __post_init__(self):
        check_editor_mask_kind(self.kind)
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
    def fixed(cls, region: np.ndarray) -> "EditorMask":
        return cls(EDITOR_MASK_FIXED, region)

    def __eq__(self, other) -> bool:
        if not isinstance(other, EditorMask) or self.kind != other.kind:
            return False
        if self.region is None or other.region is None:
            return self.region is other.region
        return self.region.shape == other.region.shape and bool(np.array_equal(self.region, other.region))

    __hash__ = None

    def describe(self) -> str:
        if self.region is None:
            return self.kind
        return f"{self.kind} ({self.region.mean():.1%} of the {self.region.shape[1]}x{self.region.shape[0]} crop)"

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
        """The checkpoint entries beside model_config that record the region: none for a
        landmark mask."""
        if self.region is None:
            return {}
        return {CHECKPOINT_REGION_KEY: torch.from_numpy(self.region.astype(np.uint8))}

    @classmethod
    def from_checkpoint(cls, checkpoint: Dict[str, Any]) -> "EditorMask":
        """The mask a visual editor checkpoint records; a checkpoint without the record is
        a landmark-mask editor.

        Raises:
            ValueError: the record is unknown or inconsistent (a fixed kind without its
                region, a region without the fixed kind).
        """
        kind = checkpoint.get("model_config", {}).get(CHECKPOINT_KIND_KEY, EDITOR_MASK_LANDMARKS)
        region = checkpoint.get(CHECKPOINT_REGION_KEY)
        if region is not None:
            region = torch.as_tensor(region).cpu().numpy().astype(bool)
        return cls(kind, region)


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
