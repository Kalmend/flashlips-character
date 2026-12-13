"""
Mask generation utilities for training data augmentation.

Generates mouth region masks from InsightFace 106-pt facial landmarks, and the region of
a fixed editor mask: the union of the training frames' masks (fixed_region), shaped by
its FixedRegionShape (shaped_region, editor_region).

The masks' sizes in pixels (the dilations, the vertical offset, the lips mask's minimum
area) are the default crop's, measured on the face: a crop that draws the face at another
scale (data/crop.py, face_scale) takes them scaled with it, so the masks cover the same
part of the face in any crop.
"""

import logging
from typing import Tuple

import cv2
import numpy as np
import torch

from ..data.config import CONFIG as PIPELINE_CONFIG
from ..data.crop import DEFAULT_FACE_SCALE, Crop, scaled_px
from ..models.config import VISUAL_EDITOR_CONFIG
from ..models.editor_mask import EDITOR_MASK_FIXED, FIXED_REGIONS, FixedRegionShape, kind_of

logger = logging.getLogger(__name__)


class MaskGenerator:
    """
    Generates mouth region masks for training from InsightFace 106-pt landmarks.
    
    Args:
        image_size: Size of the output mask (height, width)
        landmarks: Array of facial landmarks (N, 106, 2) in InsightFace format
        face_scale: the crop's face_scale (data/crop.py): the masks' pixel sizes are scaled
            by it. MaskGenerator.for_crop takes both from a crop.
    
    Example:
        >>> generator = MaskGenerator(image_size=(256, 256), landmarks=landmarks_106, face_scale=1.0)
        >>> mask = generator.create_mouth_mask(frame_idx=0)
        >>> mask.shape
        torch.Size([1, 256, 256])
    """
    
    def __init__(
        self,
        image_size: tuple[int, int] = (PIPELINE_CONFIG.DEFAULT_FACE_SIZE, PIPELINE_CONFIG.DEFAULT_FACE_SIZE),
        landmarks: np.ndarray = None,
        face_scale: float = DEFAULT_FACE_SCALE,
    ):
        if landmarks is None:
            raise ValueError(
                "MaskGenerator requires landmarks (N, 106, 2). "
                "Run: python -m flash_lips.scripts.data.extract_landmarks --name <character>"
            )
        self.image_size = tuple(image_size)
        self.landmarks = landmarks
        self.height, self.width = image_size
        self.face_scale = float(face_scale)
        # A square kernel dilated n times is one square kernel n times as wide: the radius
        # in the default crop's pixels, scaled with the face
        self.mouth_dilation_px = scaled_px(
            PIPELINE_CONFIG.MASK_DILATION_ITERATIONS * (PIPELINE_CONFIG.MASK_DILATION_KERNEL_SIZE // 2), face_scale)
        self.lips_dilation_px = scaled_px(
            PIPELINE_CONFIG.LIPS_MASK_DILATION_ITERATIONS * (PIPELINE_CONFIG.LIPS_MASK_DILATION_KERNEL_SIZE // 2),
            face_scale)
        self.vertical_offset_px = (1 if PIPELINE_CONFIG.MASK_VERTICAL_OFFSET >= 0 else -1) * scaled_px(
            abs(PIPELINE_CONFIG.MASK_VERTICAL_OFFSET), face_scale)
        # An area: scaled by the square of the face's scale
        self.lips_mask_threshold = VISUAL_EDITOR_CONFIG.LIPS_MASK_THRESHOLD * face_scale ** 2

    @classmethod
    def for_crop(cls, crop: Crop, landmarks: np.ndarray) -> "MaskGenerator":
        """The generator of a crop's masks: its size and its face's scale."""
        return cls(image_size=crop.image_size, landmarks=landmarks, face_scale=crop.face_scale)
    
    def create_mouth_mask(self, frame_idx: int) -> torch.Tensor:
        """
        Create mouth region mask for a specific frame.
        
        Args:
            frame_idx: Index of the frame
        
        Returns:
            mask: Binary mask (1, H, W) where 1=mouth region
        """
        if frame_idx >= len(self.landmarks):
            raise ValueError(
                f"frame_idx {frame_idx} out of range for landmarks array of length {len(self.landmarks)}"
            )
        return self._create_landmark_mask(frame_idx)
    
    def _create_landmark_mask(self, frame_idx: int) -> torch.Tensor:
        """
        Create mask from facial landmarks.
        
        Uses mouth landmarks from InsightFace 106-point format (indices 52-71)
        to create a precise mask with dilation for coverage.
        
        Args:
            frame_idx: Index of the frame
        
        Returns:
            mask: Binary mask (1, H, W)
        """
        landmarks = self.landmarks[frame_idx]  # (106, 2)
        
        # Extract mouth landmarks
        mouth_landmarks = landmarks[
            PIPELINE_CONFIG.MOUTH_ALL_START:PIPELINE_CONFIG.MOUTH_ALL_END
        ]
        
        # Optionally include chin and right face landmarks for larger mouth region coverage
        if PIPELINE_CONFIG.INCLUDE_CHIN_IN_MOUTH_MASK:
            # Bottom center chin point (index 0)
            bottom_chin = landmarks[PIPELINE_CONFIG.BOTTOM_CHIN_INDEX:PIPELINE_CONFIG.BOTTOM_CHIN_INDEX+1]
            # Left side chin (indices 4-8)
            chin_landmarks = landmarks[
                PIPELINE_CONFIG.CHIN_LANDMARKS_START:PIPELINE_CONFIG.CHIN_LANDMARKS_END
            ]
            # Right side face (indices 20-24)
            right_face_landmarks = landmarks[
                PIPELINE_CONFIG.RIGHT_FACE_START:PIPELINE_CONFIG.RIGHT_FACE_END
            ]
            # Combine mouth, bottom chin, left chin, and right face landmarks
            mouth_landmarks = np.vstack([mouth_landmarks, bottom_chin, chin_landmarks, right_face_landmarks])
        
        # Create mask
        mask = np.zeros(self.image_size, dtype=np.float32)
        
        # Draw filled convex hull
        hull = cv2.convexHull(mouth_landmarks.astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1.0)
        
        # Dilate to ensure coverage
        mask = _dilate_square(mask, self.mouth_dilation_px)
        
        # Apply vertical offset if configured (shift down for conservative landmarks)
        vertical_offset = self.vertical_offset_px
        if vertical_offset > 0:
            # Shift mask down by translating
            M = np.float32([[1, 0, 0], [0, 1, vertical_offset]])
            mask = cv2.warpAffine(mask, M, (self.width, self.height), borderValue=0)
        elif vertical_offset < 0:
            # Shift mask up
            M = np.float32([[1, 0, 0], [0, 1, vertical_offset]])
            mask = cv2.warpAffine(mask, M, (self.width, self.height), borderValue=0)
        
        return torch.from_numpy(mask).unsqueeze(0)  # (1, H, W)
    
    def create_lips_mask(self, frame_idx: int) -> torch.Tensor:
        """
        Create tight lips mask for L_lips loss (FlashLips paper).
        
        Uses same mouth landmarks but with minimal dilation for precise
        lip coverage. Returns zero mask if landmarks unavailable or mask too small
        (τ_lips threshold), which signals the loss function to skip lips loss.
        
        Args:
            frame_idx: Index of the frame
        
        Returns:
            mask: Binary mask (1, H, W) where 1=lips region (zeros if invalid)
        """
        if frame_idx >= len(self.landmarks):
            raise ValueError(
                f"frame_idx {frame_idx} out of range for landmarks array of length {len(self.landmarks)}"
            )

        landmarks = self.landmarks[frame_idx]  # (106, 2)
        
        # Extract mouth landmarks (same as mouth mask)
        mouth_landmarks = landmarks[
            PIPELINE_CONFIG.MOUTH_ALL_START:PIPELINE_CONFIG.MOUTH_ALL_END
        ]
        
        # Create mask
        mask = np.zeros(self.image_size, dtype=np.float32)
        
        # Draw filled convex hull
        hull = cv2.convexHull(mouth_landmarks.astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1.0)
        
        # Minimal dilation (tighter than mouth mask)
        mask = _dilate_square(mask, self.lips_dilation_px)
        
        # Check minimum area threshold (τ_lips from FlashLips)
        # Return zeros if below threshold - loss function handles this
        mask_area = mask.sum()
        if mask_area < self.lips_mask_threshold:
            return torch.zeros((1, self.height, self.width), dtype=torch.float32)
        
        return torch.from_numpy(mask).unsqueeze(0)  # (1, H, W)


def _dilate_square(mask: np.ndarray, radius: int) -> np.ndarray:
    """The mask dilated by a square of side 2 * radius + 1."""
    if radius <= 0:
        return mask
    return cv2.dilate(mask, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))


def fixed_region(
    landmarks: np.ndarray,
    frame_indices,
    image_size: tuple[int, int] = (PIPELINE_CONFIG.DEFAULT_FACE_SIZE, PIPELINE_CONFIG.DEFAULT_FACE_SIZE),
    face_scale: float = DEFAULT_FACE_SCALE,
) -> np.ndarray:
    """The region of a fixed editor mask (models/editor_mask.py): the union of the mouth
    masks (create_mouth_mask) of the given frames and of their mirror images.

    The flip augmentation trains on mirrored frames, whose mouth masks are the mirrored
    masks; with them the region is left-right symmetric, so a flipped sample is masked
    with the same region as any other.

    Args:
        landmarks: (N, 106, 2) InsightFace landmarks of the character's frames.
        frame_indices: the frames whose masks make the region: the training frames.
        image_size: (H, W) of the aligned crops.
        face_scale: the crops' face_scale (data/crop.py).

    Returns:
        (H, W) bool.

    Raises:
        ValueError: no frame is given.
    """
    frame_indices = [int(i) for i in frame_indices]
    if not frame_indices:
        raise ValueError("The fixed region is the union of the training frames' masks: no frame given")
    generator = MaskGenerator(image_size=image_size, landmarks=landmarks, face_scale=face_scale)
    union = np.zeros(image_size, dtype=bool)
    for frame_idx in frame_indices:
        union |= generator.create_mouth_mask(frame_idx)[0].numpy() > 0.5
    return union | union[:, ::-1]


def as_region(region: np.ndarray) -> np.ndarray:
    """(H, W) bool of a region.

    Raises:
        ValueError: the region is not a non-empty 2-D mask.
    """
    region = np.asarray(region, dtype=bool)
    if region.ndim != 2 or not region.any():
        raise ValueError(f"A region is a non-empty (H, W) mask, got shape {region.shape}")
    return region


def rectangle_bounds(region: np.ndarray) -> Tuple[int, int, int, int]:
    """(top, bottom, left, right), inclusive: the region's bounding rectangle."""
    rows, cols = np.nonzero(as_region(region))
    return int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())


def bounding_rectangle(region: np.ndarray, raise_px: int = 0) -> np.ndarray:
    """(H, W) bool: the region's bounding rectangle, its top raised by raise_px rows."""
    top, bottom, left, right = rectangle_bounds(region)
    out = np.zeros(region.shape, dtype=bool)
    out[max(top - raise_px, 0):bottom + 1, left:right + 1] = True
    return out


def grown(region: np.ndarray, radius: int) -> np.ndarray:
    """(H, W) bool: the region dilated by a disc of the radius."""
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(as_region(region).astype(np.uint8), disc).astype(bool)


def raised(region: np.ndarray, height: int) -> np.ndarray:
    """(H, W) bool: the region with each of its columns' top edge raised by `height` rows."""
    region = as_region(region)
    out = region.copy()
    for col in np.nonzero(region.any(0))[0]:
        top = int(np.argmax(region[:, col]))
        out[max(top - height, 0):top, col] = True
    return out


def shaped_region(region: np.ndarray, shape: FixedRegionShape) -> np.ndarray:
    """(H, W) bool: a region (fixed_region's union) shaped by a FixedRegionShape's steps, in
    its order: grown, raised, then its bounding rectangle."""
    region = as_region(region)
    if shape.grow_px:
        region = grown(region, shape.grow_px)
    if shape.raise_px:
        region = raised(region, shape.raise_px)
    if shape.rectangle:
        region = bounding_rectangle(region)
    return region


def editor_region(
    name: str,
    landmarks: np.ndarray,
    frame_indices,
    image_size: tuple[int, int] = (PIPELINE_CONFIG.DEFAULT_FACE_SIZE, PIPELINE_CONFIG.DEFAULT_FACE_SIZE),
    face_scale: float = DEFAULT_FACE_SCALE,
) -> np.ndarray:
    """(H, W) bool: the region of the fixed editor mask of a name (models/editor_mask.py
    FIXED_REGIONS), made from the given frames: fixed_region, then shaped_region with the
    name's shape scaled to the crop's face_scale (FixedRegionShape.scaled).

    Raises:
        ValueError: the name is not a fixed mask's, or no frame is given.
    """
    if kind_of(name) != EDITOR_MASK_FIXED:
        raise ValueError(f"The editor mask {name!r} has no fixed region: each frame has its own")
    return shaped_region(fixed_region(landmarks, frame_indices, image_size, face_scale),
                         FIXED_REGIONS[name].scaled(face_scale))
