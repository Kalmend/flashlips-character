"""
Mask generation utilities for training data augmentation.

Generates mouth region masks from InsightFace 106-pt facial landmarks, and the region of
a fixed editor mask: the union of the training frames' masks (fixed_region), shaped by
its FixedRegionShape (shaped_region, editor_region), and the shapes made from the training
frames' face outline instead (outline_half_oval, fitted by fit_half_oval; lower_head), with
the nose cut out of them (nose_notch).

The masks' sizes in pixels (the dilations, the vertical offset, the lips mask's minimum
area) are the default crop's, measured on the face: a crop that draws the face at another
scale (data/crop.py, face_scale) takes them scaled with it, so the masks cover the same
part of the face in any crop.
"""

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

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
        mouth_landmarks = mouth_hull_points(self.landmarks[frame_idx])

        # Create mask
        mask = np.zeros(self.image_size, dtype=np.float32)
        
        # Draw filled convex hull
        hull = cv2.convexHull(mouth_landmarks.astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1.0)

        return torch.from_numpy(self.dilated_and_shifted(mask)).unsqueeze(0)  # (1, H, W)

    def dilated_and_shifted(self, mask: np.ndarray) -> np.ndarray:
        """(H, W) float32: a filled hull's mask dilated to ensure coverage, then shifted by
        the vertical offset (down when positive, for conservative landmarks): the steps of
        create_mouth_mask after the fill."""
        mask = _dilate_square(mask, self.mouth_dilation_px)
        if self.vertical_offset_px:
            M = np.float32([[1, 0, 0], [0, 1, self.vertical_offset_px]])
            mask = cv2.warpAffine(mask, M, (self.width, self.height), borderValue=0)
        return mask
    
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


def mouth_hull_points(landmarks: np.ndarray) -> np.ndarray:
    """(K, 2) the points of one frame's (106, 2) landmarks whose convex hull, dilated, is its
    mouth mask (MaskGenerator.create_mouth_mask): the mouth's (52-71) and, with
    INCLUDE_CHIN_IN_MOUTH_MASK, the chin's bottom (0) and the jaw on both sides (4-8, 20-24)."""
    points = landmarks[PIPELINE_CONFIG.MOUTH_ALL_START:PIPELINE_CONFIG.MOUTH_ALL_END]
    if PIPELINE_CONFIG.INCLUDE_CHIN_IN_MOUTH_MASK:
        points = np.vstack([
            points,
            landmarks[PIPELINE_CONFIG.BOTTOM_CHIN_INDEX:PIPELINE_CONFIG.BOTTOM_CHIN_INDEX + 1],
            landmarks[PIPELINE_CONFIG.CHIN_LANDMARKS_START:PIPELINE_CONFIG.CHIN_LANDMARKS_END],
            landmarks[PIPELINE_CONFIG.RIGHT_FACE_START:PIPELINE_CONFIG.RIGHT_FACE_END],
        ])
    return points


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
    # A dilation, and the vertical shift after it, of a union is the union of the frames'
    # dilations and shifts: the hulls are filled on one canvas and the canvas is dilated
    # and shifted once, which gives create_mouth_mask's union pixel for pixel
    hulls = np.zeros(image_size, dtype=np.float32)
    for frame_idx in frame_indices:
        if frame_idx >= len(landmarks):
            raise ValueError(
                f"frame_idx {frame_idx} out of range for landmarks array of length {len(landmarks)}"
            )
        hull = cv2.convexHull(mouth_hull_points(landmarks[frame_idx]).astype(np.int32))
        cv2.fillConvexPoly(hulls, hull, 1.0)
    union = generator.dilated_and_shifted(hulls) > 0.5
    return union | union[:, ::-1]


def frames_outside(landmarks: np.ndarray, region: np.ndarray) -> np.ndarray:
    """(K,) int64, ascending: the frames whose mouth-and-jaw hull (mouth_hull_points, filled
    and not dilated, as mouth_hulls draws it), or its mirror image, has a pixel outside the
    region. A hole of that region would leave such a frame's mouth or jaw visible to the
    editor, as it is or flipped.

    Args:
        landmarks: (N, 106, 2) the frames' landmarks, in crop pixels.
        region:    (H, W) the hole.

    Raises:
        ValueError: the region is not a non-empty 2-D mask.
    """
    region = as_region(region)
    height, width = region.shape
    # A flipped frame's hull is the mirror image of its own: both must lie in the region
    allowed = region & region[:, ::-1]
    outside = []
    for frame, landmarks_of_frame in enumerate(landmarks):
        hull = cv2.convexHull(mouth_hull_points(np.asarray(landmarks_of_frame)).astype(np.int32))
        # The hull filled on a canvas of its bounding box clipped to the crop: the pixels of
        # the crop it covers, as a fill of the whole crop gives them
        left, top = max(int(hull[..., 0].min()), 0), max(int(hull[..., 1].min()), 0)
        right, bottom = min(int(hull[..., 0].max()), width - 1), min(int(hull[..., 1].max()), height - 1)
        if right < left or bottom < top:
            continue
        canvas = np.zeros((bottom - top + 1, right - left + 1), dtype=np.uint8)
        cv2.fillConvexPoly(canvas, hull - np.array([left, top], dtype=np.int32), 1)
        if (canvas.astype(bool) & ~allowed[top:bottom + 1, left:right + 1]).any():
            outside.append(frame)
    return np.asarray(outside, dtype=np.int64)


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


def _disc(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def grown(region: np.ndarray, radius: int) -> np.ndarray:
    """(H, W) bool: the region dilated by a disc of the radius."""
    return cv2.dilate(as_region(region).astype(np.uint8), _disc(radius)).astype(bool)


def raised(region: np.ndarray, height: int) -> np.ndarray:
    """(H, W) bool: the region with each of its columns' top edge raised by `height` rows."""
    region = as_region(region)
    out = region.copy()
    for col in np.nonzero(region.any(0))[0]:
        top = int(np.argmax(region[:, col]))
        out[max(top - height, 0):top, col] = True
    return out


# The fitted half-ellipse passes through the pixels that bound it: they count as inside
# whatever the rounding of the fit
_HALF_OVAL_TOLERANCE = 1e-9
# The search for the half-oval's half-width stops at a bracket this narrow, in columns
_HALF_OVAL_SEARCH_COLUMNS = 1e-9


@dataclass(frozen=True)
class HalfOval:
    """A flat top row and the half-ellipse below it: the lower half of an ellipse centred on
    (centre, top), in pixel centres (pixel (row, col) is the point (col, row)).

    Attributes:
        top:        the flat top's row.
        centre:     the centre column; (W - 1) / 2 is the crop's middle.
        half_width: a, in columns: the half-oval is 2a wide at its top row.
        height:     b, in rows: its lowest point is at row top + b.
    """
    top: int
    centre: float
    half_width: float
    height: float

    def mask(self, image_size: Tuple[int, int]) -> np.ndarray:
        """(H, W) bool: the pixels whose centres lie on or inside the half-oval; the crop
        clips it."""
        rows, cols = np.ogrid[:image_size[0], :image_size[1]]
        below = rows - self.top
        level = ((cols - self.centre) / self.half_width) ** 2 + (below / self.height) ** 2
        return (below >= 0) & (level <= 1.0 + _HALF_OVAL_TOLERANCE)


def _golden_section_minimum(f, lo: float, hi: float, tolerance: float) -> float:
    """The minimum's abscissa of a function with one minimum in [lo, hi] (falling before it,
    rising after it), to within tolerance; f is evaluated inside (lo, hi) only."""
    inverse_phi = (np.sqrt(5.0) - 1.0) / 2.0
    x1, x2 = hi - inverse_phi * (hi - lo), lo + inverse_phi * (hi - lo)
    f1, f2 = f(x1), f(x2)
    while hi - lo > tolerance:
        if f1 <= f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - inverse_phi * (hi - lo)
            f1 = f(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + inverse_phi * (hi - lo)
            f2 = f(x2)
    return (lo + hi) / 2.0


def fit_half_oval(region: np.ndarray, top: int) -> HalfOval:
    """The smallest half-oval that holds a region: its flat top on the given row, its centre
    on the crop's middle column ((W - 1) / 2, the axis the fixed regions are mirrored about),
    and the half-ellipse below the top of least area (pi * a * b / 2) that holds the centre of
    every pixel of the region. The crop does not clip the fit: the area is the whole
    half-ellipse's.

    The method: a pixel dx columns from the centre and dy rows below the top lies inside a
    half-ellipse of half-width a > dx if its height is at least dy / sqrt(1 - dx^2 / a^2).
    So the least height for a half-width, b(a), is the largest of these over the region's
    pixels (in each column its lowest pixel's), and the area to minimise is a * b(a): the
    largest over the pixels of dy * a^2 / sqrt(a^2 - dx^2). Each of these falls until
    a = sqrt(2) * dx and rises after it, so their maximum has a single minimum, between the
    region's widest pixel below the top, max dx, and sqrt(2) * max dx. A golden-section
    search over a finds it; b is b(a). The top row's pixels need only a >= dx. a is at
    least half a column, a pixel's own half-width.

    Raises:
        ValueError: the region is not a non-empty 2-D mask, it reaches above the top row, or
            it lies on the top row only.
    """
    region = as_region(region)
    rows, cols = np.nonzero(region)
    if rows.min() < top:
        raise ValueError(f"The region reaches row {rows.min()}, above the half-oval's top row {top}")
    centre = (region.shape[1] - 1) / 2.0
    lowest = np.full(region.shape[1], -1)
    np.maximum.at(lowest, cols, rows)
    occupied = np.nonzero(lowest >= 0)[0]
    dx = np.abs(occupied - centre)
    dy = (lowest[occupied] - top).astype(np.float64)
    deep = dy > 0
    if not deep.any():
        raise ValueError("A half-oval holds a region below its top row: the region lies on the top row only")
    dx_deep, dy_deep = dx[deep], dy[deep]
    widest = float(dx_deep.max())

    def height(a: float) -> float:
        return float(np.max(dy_deep / np.sqrt(1.0 - (dx_deep / a) ** 2)))

    lo = max(widest, float(dx[~deep].max(initial=0.0)), 0.5)
    hi = max(np.sqrt(2.0) * widest, lo)
    if hi - lo <= _HALF_OVAL_SEARCH_COLUMNS:
        a = hi
    else:
        a = _golden_section_minimum(lambda a: a * height(a), lo, hi, _HALF_OVAL_SEARCH_COLUMNS)
    return HalfOval(top=top, centre=centre, half_width=a, height=height(a))


def half_oval(region: np.ndarray, top: int) -> np.ndarray:
    """(H, W) bool: the region's smallest half-oval (fit_half_oval, its top on the given row),
    clipped to the crop.

    Raises:
        ValueError: as fit_half_oval.
        RuntimeError: a pixel of the region lies outside the half-oval.
    """
    region = as_region(region)
    out = fit_half_oval(region, top).mask(region.shape)
    outside = int((region & ~out).sum())
    if outside:
        raise RuntimeError(f"The half-oval leaves {outside} pixel(s) of the region outside it")
    return out


def _grown_drawing(draw, image_size: Tuple[int, int], margin_px: int, top: int) -> np.ndarray:
    """(H, W) bool: what draw(canvas, pad) draws on a canvas padded by margin_px + 1 on every
    side (shapes off the crop reach into it as far as the margin carries them), dilated by a
    disc of radius margin_px, cropped, united with its mirror image, at or below the row top."""
    height, width = image_size
    pad = margin_px + 1
    canvas = np.zeros((height + 2 * pad, width + 2 * pad), dtype=np.uint8)
    draw(canvas, pad)
    if margin_px:
        canvas = cv2.dilate(canvas, _disc(margin_px))
    area = canvas[pad:pad + height, pad:pad + width].astype(bool)
    area |= area[:, ::-1]
    area[:max(top, 0)] = False
    return area


def outline_half_oval(landmarks: np.ndarray, image_size: Tuple[int, int], margin_px: int, top: int) -> np.ndarray:
    """(H, W) bool: the smallest half-oval with its flat top on the row top (half_oval) that
    holds the frames' face-outline points (FACE_OUTLINE_START to FACE_OUTLINE_END) below the
    row, each at its nearest pixel grown by a disc of radius margin_px, and their mirror images.

    Args:
        landmarks: (N, 106, 2) the frames' landmarks, in crop pixels.

    Raises:
        ValueError: no outline point lies below the row.
        RuntimeError: as half_oval.
    """
    points = np.asarray(landmarks)[:, PIPELINE_CONFIG.FACE_OUTLINE_START:PIPELINE_CONFIG.FACE_OUTLINE_END].reshape(-1, 2)

    def draw(canvas, pad):
        cols, rows = np.rint(points[:, 0]).astype(int) + pad, np.rint(points[:, 1]).astype(int) + pad
        on_canvas = (rows >= 0) & (rows < canvas.shape[0]) & (cols >= 0) & (cols < canvas.shape[1])
        canvas[rows[on_canvas], cols[on_canvas]] = 1

    held = _grown_drawing(draw, image_size, margin_px, top)
    if not held.any():
        raise ValueError(f"No face-outline point lies below the half-oval's top row {top}")
    return half_oval(held, top)


def lower_head(landmarks: np.ndarray, image_size: Tuple[int, int], margin_px: int, top: int) -> np.ndarray:
    """(H, W) bool: below the row top, the union of the frames' face-outline polygons
    (FACE_OUTLINE_POLYGON, closed across their top at about eye level), grown by a disc of
    radius margin_px, and its mirror image, clipped to the crop.

    Args:
        landmarks: (N, 106, 2) the frames' landmarks, in crop pixels.

    Raises:
        ValueError: no outline lies below the row.
    """
    polygons = np.rint(np.asarray(landmarks)[:, list(PIPELINE_CONFIG.FACE_OUTLINE_POLYGON)]).astype(np.int32)

    def draw(canvas, pad):
        # One polygon at a time: fillPoly fills several polygons by the even-odd rule
        for polygon in polygons:
            cv2.fillPoly(canvas, [polygon + pad], 1)

    area = _grown_drawing(draw, image_size, margin_px, top)
    if not area.any():
        raise ValueError(f"No face outline lies below the lower head's top row {top}")
    return area


def nose_notch(landmarks: np.ndarray, image_size: Tuple[int, int]) -> np.ndarray:
    """(H, W) bool: the union of the frames' nose polygons (NOSE_POLYGON) and its mirror image,
    less the union of the frames' mouth-and-jaw hulls (mouth_hulls) and its mirror image: what
    a hole cut around it leaves of every frame's nose, down to its base, without showing any
    frame's mouth, also flipped.

    Args:
        landmarks: (N, 106, 2) the frames' landmarks, in crop pixels.
    """
    polygons = np.rint(np.asarray(landmarks)[:, list(PIPELINE_CONFIG.NOSE_POLYGON)]).astype(np.int32)

    def draw(canvas, pad):
        # One polygon at a time: fillPoly fills several polygons by the even-odd rule
        for polygon in polygons:
            cv2.fillPoly(canvas, [polygon + pad], 1)

    hulls = mouth_hulls(landmarks, image_size)
    return _grown_drawing(draw, image_size, 0, 0) & ~(hulls | hulls[:, ::-1])


def mouth_hulls(landmarks: np.ndarray, image_size: Tuple[int, int]) -> np.ndarray:
    """(H, W) bool: the union of the frames' mouth-and-jaw hulls (mouth_hull_points), filled
    and not dilated.

    Args:
        landmarks: (N, 106, 2) the frames' landmarks, in crop pixels.
    """
    union = np.zeros(image_size, dtype=np.uint8)
    for frame in np.asarray(landmarks):
        cv2.fillConvexPoly(union, cv2.convexHull(mouth_hull_points(frame).astype(np.int32)), 1)
    return union.astype(bool)


def shaped_region(region: np.ndarray, shape: FixedRegionShape, landmarks: Optional[np.ndarray] = None) -> np.ndarray:
    """(H, W) bool: a region (fixed_region's union) shaped by a FixedRegionShape's steps, in
    its order: grown, raised, then its bounding rectangle, or a shape made from the face
    outline (outline_half_oval, lower_head) whose top row is the raised region's, with the
    frames' noses cut out of it (nose_notch) if the shape says so.

    A shape made from the face outline must hide every training frame's mouth and jaw: the
    frames' mouth-and-jaw hulls (mouth_hulls) lie inside it.

    Args:
        landmarks: (N, 106, 2) the training frames' landmarks; read by the shapes made from
            the face outline only.

    Raises:
        ValueError: a shape made from the face outline without the landmarks, or with no
            outline below its top row.
        RuntimeError: a shape made from the face outline leaves out a pixel of the outline it
            must hold, or of the frames' mouth-and-jaw hulls.
    """
    region = as_region(region)
    if shape.grow_px:
        region = grown(region, shape.grow_px)
    if shape.raise_px:
        region = raised(region, shape.raise_px)
    if shape.rectangle:
        region = bounding_rectangle(region)
    if shape.from_outline:
        if landmarks is None:
            raise ValueError("A hole made from the face outline needs the training frames' landmarks")
        top = rectangle_bounds(region)[0]
        make = outline_half_oval if shape.half_oval else lower_head
        region = make(landmarks, region.shape, shape.outline_margin_px, top)
        if shape.cut_nose:
            region = region & ~nose_notch(landmarks, region.shape)
        outside = int((mouth_hulls(landmarks, region.shape) & ~region).sum())
        if outside:
            raise RuntimeError(
                f"The hole made from the face outline leaves {outside} pixel(s) of the training frames' "
                "mouth-and-jaw hulls outside it"
            )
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
    name's shape scaled to the crop's face_scale (FixedRegionShape.scaled) and the frames'
    landmarks.

    Raises:
        ValueError: the name is not a fixed mask's, or no frame is given.
    """
    if kind_of(name) != EDITOR_MASK_FIXED:
        raise ValueError(f"The editor mask {name!r} has no fixed region: each frame has its own")
    return shaped_region(fixed_region(landmarks, frame_indices, image_size, face_scale),
                         FIXED_REGIONS[name].scaled(face_scale), np.asarray(landmarks)[[int(i) for i in frame_indices]])
