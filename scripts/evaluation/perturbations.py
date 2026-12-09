"""
Known changes to a held-out clip (EX-21). Each changes one property of the frames or the
audio by a known amount, so that a metric can be checked against it.

Frames are (T, H, W, 3) RGB uint8, landmarks (T, 106, 2) InsightFace points in crop pixels,
mouth masks (T, H, W) float in [0, 1] (the editor's masks, metrics.masks_of), and audio
mono int16 at 16 kHz with 640 samples per frame.

- lip_warp: the lips' vertical extent scaled about the mouth centre, confined to the mouth
  mask with a smooth falloff. It moves pixels and nothing else: it cannot draw the teeth or
  tongue a wider mouth would show, nor hide them in a narrower one. It tests geometry, not
  appearance.
- colour_shift: a known ΔE76, added in L*a*b* inside the mouth mask, hard-edged at the mask.
- delay_audio, replace_audio: the audio k frames late; other speech in random 1-s blocks.
- blur_mouth: a Gaussian blur feathered into the mouth mask. jpeg: JPEG of the whole crop.
- freeze_mouth: the mouth region of every n-th frame held for n frames.
- lag_mouth: the mouth region of frame t taken from frame t - k (EX-23).
- dither: ±1 grey level of noise on every channel, the noise floor's second capture of the
  same frames.
"""

import math
import warnings
from typing import Optional, Tuple

import cv2
import numpy as np

from ..data.config import CONFIG as PIPELINE_CONFIG
from .config import SYNC_CONFIG, VALIDITY_CONFIG

SAMPLES_PER_FRAME = SYNC_CONFIG.SAMPLE_RATE // SYNC_CONFIG.FPS


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mouth_centres(landmarks: np.ndarray) -> np.ndarray:
    """(T, 2) mouth centres (x, y): the midpoint of the inner edges of the upper and lower
    lip's centres."""
    return (landmarks[:, PIPELINE_CONFIG.UPPER_LIP_CENTER_IDX] + landmarks[:, PIPELINE_CONFIG.LOWER_LIP_CENTER_IDX]) / 2.0


def feather_weight(mouth_mask: np.ndarray, feather_px: int = VALIDITY_CONFIG.FEATHER_PX) -> np.ndarray:
    """(H, W) weight of a change confined to a mask: 0 outside it, rising smoothly to 1 at
    feather_px inside its edge."""
    inside = (mouth_mask > 0.5).astype(np.uint8)
    distance = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    return _smoothstep(distance / float(feather_px)).astype(np.float32)


def _blend(changed: np.ndarray, original: np.ndarray, weight: np.ndarray) -> np.ndarray:
    w = weight[..., None]
    mixed = w * changed.astype(np.float32) + (1.0 - w) * original.astype(np.float32)
    return np.clip(np.round(mixed), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- lip warp

def lip_warp_frame(frame: np.ndarray, landmarks: np.ndarray, mouth_mask: np.ndarray,
                   factor: float) -> Tuple[np.ndarray, np.ndarray]:
    """One frame with its lips' vertical extent scaled by *factor* about the mouth centre.

    An ellipse around the lips as they will be after scaling (through their InsightFace
    mouth points' extremes, scaled, plus WARP_CORE_MARGIN_PX) is scaled exactly: output row
    y shows source row c + (y - c) / factor. Outside it each pixel takes the displacement of
    the nearest pixel of the ellipse, falling off smoothly (smoothstep of the relative
    distance between the ellipse and the mask's edge) to nothing at the edge of the mouth
    mask or of the frame; pixels outside the mask are the frame's own.

    Returns:
        (warped frame, region): the region is the mouth mask, the only pixels that can change.

    Raises:
        ValueError: factor is not positive, the mask is empty, or the displacement would
            fold the image (a row shown above the row above it).
    """
    if factor == 1.0:
        _check_warp(mouth_mask, factor)
        return frame.copy(), mouth_mask > 0.5
    source_y, region = _warp_source_rows(landmarks, mouth_mask, factor)
    height, width = region.shape
    _, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    warped = cv2.remap(frame, xx, source_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    warped[~region] = frame[~region]
    return warped, region


def _check_warp(mouth_mask: np.ndarray, factor: float) -> None:
    if factor <= 0:
        raise ValueError(f"The warp factor must be positive, got {factor}")
    if not (mouth_mask > 0.5).any():
        raise ValueError("Empty mouth mask: the warp has no region to act in")


def _warp_source_rows(landmarks: np.ndarray, mouth_mask: np.ndarray, factor: float) -> Tuple[np.ndarray, np.ndarray]:
    """(source_y, region) of lip_warp_frame: output pixel (y, x) shows source pixel
    (source_y[y, x], x); source_y rises strictly down every column.

    Raises:
        ValueError: as lip_warp_frame.
    """
    _check_warp(mouth_mask, factor)
    region = mouth_mask > 0.5
    height, width = region.shape
    mouth = landmarks[PIPELINE_CONFIG.MOUTH_ALL_START:PIPELINE_CONFIG.MOUTH_ALL_END]
    cx, cy = mouth_centres(landmarks[None])[0]
    margin = VALIDITY_CONFIG.WARP_CORE_MARGIN_PX
    reach_up = factor * (cy - mouth[:, 1].min()) + margin
    reach_down = factor * (mouth[:, 1].max() - cy) + margin

    half_width = max(cx - mouth[:, 0].min(), mouth[:, 0].max() - cx) + margin

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    reach = np.where(yy < cy, reach_up, reach_down)
    core = (((xx - cx) / half_width) ** 2 + ((yy - cy) / reach) ** 2 <= 1.0) & region
    if not core.any():
        raise ValueError("The lips' ellipse lies outside the mouth mask")
    to_core, nearest = cv2.distanceTransformWithLabels(
        (~core).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    # DIST_LABEL_PIXEL numbers the zero pixels (the ellipse) from 1 in row-major order
    core_rows = np.nonzero((~core).astype(np.uint8) == 0)[0].astype(np.float32)
    nearest_row = core_rows[nearest - 1]
    # The mask may run off the crop (the chin at the bottom): the crop's border is an edge
    # too, so the displacement is nothing there and no row is drawn from outside the frame
    inside = region.astype(np.uint8)
    inside[[0, -1], :] = 0
    inside[:, [0, -1]] = 0
    to_edge = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(core, 0.0, to_core / (to_core + to_edge))
    weight = np.where(region, 1.0 - _smoothstep(t), 0.0).astype(np.float32)

    displacement = (1.0 / factor - 1.0) * (nearest_row - cy) * weight
    source_y = (yy + displacement).astype(np.float32)
    step = np.diff(source_y, axis=0)
    if step.min() <= 0:
        raise ValueError(
            f"A warp by {factor} folds the image (smallest row step {step.min():.3f}): the mouth "
            "mask leaves too little room around the lips for the falloff"
        )
    return source_y, region


def warp_points(points: np.ndarray, landmarks: np.ndarray, mouth_mask: np.ndarray, factor: float) -> np.ndarray:
    """Where lip_warp_frame moves (N, 2) points (x, y) of the source frame: each keeps its
    column and goes to the output row that shows its source row (linear between rows).
    Points of the clean frame's own landmarks moved this way are what a landmarker that
    followed the pixels exactly would read on the warped frame."""
    points = np.asarray(points, dtype=np.float64)
    if factor == 1.0:
        _check_warp(mouth_mask, factor)
        return points.copy()
    source_y, _ = _warp_source_rows(landmarks, mouth_mask, factor)
    height, width = source_y.shape
    rows = np.arange(height, dtype=np.float64)
    moved = points.copy()
    for i, (x, y) in enumerate(points):
        column = source_y[:, int(np.clip(round(x), 0, width - 1))].astype(np.float64)
        moved[i, 1] = np.interp(y, column, rows)
    return moved


def lip_warp(frames: np.ndarray, landmarks: np.ndarray, mouth_masks: np.ndarray, factor: float) -> np.ndarray:
    """lip_warp_frame of every frame."""
    return np.stack([lip_warp_frame(f, lm, m, factor)[0] for f, lm, m in zip(frames, landmarks, mouth_masks)])


# --------------------------------------------------------------------------- colour

def colour_shift(frames: np.ndarray, mouth_masks: np.ndarray, delta_e: float,
                 direction: Tuple[float, float, float] = VALIDITY_CONFIG.COLOUR_DIRECTION) -> np.ndarray:
    """The pixels inside each mouth mask moved by delta_e along *direction* in CIE L*a*b*
    (D65), hard-edged at the mask; the rest unchanged. Colours pushed out of the sRGB gamut
    are clipped, and the result is rounded to 8 bits, so the realised shift of a pixel
    differs from delta_e by up to about half a grey level.

    Raises:
        ValueError: direction is not of unit length, or delta_e is negative.
    """
    from skimage.color import lab2rgb, rgb2lab

    direction = np.asarray(direction, dtype=np.float64)
    if abs(np.linalg.norm(direction) - 1.0) > 1e-9:
        raise ValueError(f"The colour direction must have unit length, got {direction}")
    if delta_e < 0:
        raise ValueError(f"The colour shift must not be negative, got {delta_e}")
    out = frames.copy()
    if delta_e == 0:
        return out
    for t in range(len(frames)):
        inside = mouth_masks[t] > 0.5
        lab = rgb2lab(frames[t][inside][:, None].astype(np.float64) / 255.0) + delta_e * direction
        with warnings.catch_warnings():
            # lab2rgb warns when it clips colours outside the gamut; clipping is part of the
            # definition above and the realised shift is measured on the pixels
            warnings.simplefilter("ignore", UserWarning)
            rgb = lab2rgb(lab)[:, 0]
        out[t][inside] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    return out


# --------------------------------------------------------------------------- audio

def delay_audio(audio: np.ndarray, frames: int) -> np.ndarray:
    """The audio *frames* frames late: every sample moved by frames × 640, silence in front,
    the same length.

    Raises:
        ValueError: frames is negative or not shorter than the audio.
    """
    shift = frames * SAMPLES_PER_FRAME
    if frames < 0 or shift >= len(audio):
        raise ValueError(f"Cannot delay {len(audio)} samples by {frames} frames")
    out = np.zeros_like(audio)
    out[shift:] = audio[:len(audio) - shift]
    return out


def replace_audio(audio: np.ndarray, other: np.ndarray, fraction: float,
                  seed: int = VALIDITY_CONFIG.SEED,
                  block_frames: int = VALIDITY_CONFIG.REPLACEMENT_BLOCK_FRAMES) -> Tuple[np.ndarray, np.ndarray]:
    """The audio with whole blocks of block_frames frames replaced by the same stretch of
    *other*, the blocks drawn at random: round(fraction × blocks) of them. One seed draws
    one order of the blocks, so a larger fraction replaces the blocks of every smaller one.

    Returns:
        (audio, replaced): the new audio and a (T,) bool array of the replaced frames.

    Raises:
        ValueError: fraction is outside [0, 1], or *other* is shorter than the audio.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"The replaced fraction must be within [0, 1], got {fraction}")
    if len(other) < len(audio):
        raise ValueError(f"The other speech has {len(other)} samples; the audio needs {len(audio)}")
    n_frames = len(audio) // SAMPLES_PER_FRAME
    n_blocks = math.ceil(n_frames / block_frames)
    order = np.random.default_rng(seed).permutation(n_blocks)
    replaced = np.zeros(n_frames, dtype=bool)
    for block in order[:int(round(fraction * n_blocks))]:
        replaced[block * block_frames:(block + 1) * block_frames] = True
    samples = np.zeros(len(audio), dtype=bool)
    samples[:n_frames * SAMPLES_PER_FRAME] = np.repeat(replaced, SAMPLES_PER_FRAME)
    out = audio.copy()
    out[samples] = other[:len(audio)][samples]
    return out, replaced


# --------------------------------------------------------------------------- sharpness

def blur_mouth(frames: np.ndarray, mouth_masks: np.ndarray, sigma: float,
               feather_px: int = VALIDITY_CONFIG.FEATHER_PX) -> np.ndarray:
    """A Gaussian blur of standard deviation sigma pixels inside each mouth mask, blended in
    over feather_px inside the mask's edge (feather_weight); pixels outside are unchanged."""
    if sigma < 0:
        raise ValueError(f"The blur sigma must not be negative, got {sigma}")
    if sigma == 0:
        return frames.copy()
    return np.stack([
        _blend(cv2.GaussianBlur(f, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT),
               f, feather_weight(m, feather_px))
        for f, m in zip(frames, mouth_masks)
    ])


def jpeg(frames: np.ndarray, quality: int) -> np.ndarray:
    """Every frame encoded as JPEG at *quality* (OpenCV's libjpeg, 4:2:0 chroma) and decoded."""
    out = []
    for frame in frames:
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            raise RuntimeError(f"OpenCV could not encode a frame as JPEG at quality {quality}")
        out.append(cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
    return np.stack(out)


# --------------------------------------------------------------------------- time

def _translate(frame: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """The frame moved by whole pixels, its edge rows and columns repeated."""
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame, matrix, (frame.shape[1], frame.shape[0]),
                          flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)


def _mouths_from(frames: np.ndarray, landmarks: np.ndarray, mouth_masks: np.ndarray, sources: np.ndarray,
                 feather_px: int) -> np.ndarray:
    """Frame t shows, inside its own mouth mask (feathered, feather_weight), frame
    sources[t], moved by whole pixels so that the two mouth centres coincide; a frame that
    is its own source is left as it is."""
    out = frames.copy()
    centres = mouth_centres(landmarks)
    for t, source in enumerate(sources):
        if source == t:
            continue
        dx, dy = np.round(centres[t] - centres[source]).astype(int)
        out[t] = _blend(_translate(frames[source], int(dx), int(dy)), frames[t], feather_weight(mouth_masks[t], feather_px))
    return out


def freeze_mouth(frames: np.ndarray, landmarks: np.ndarray, mouth_masks: np.ndarray, period: int,
                 feather_px: int = VALIDITY_CONFIG.FEATHER_PX) -> np.ndarray:
    """The mouth region of every period-th frame held for period frames: frame t shows,
    inside its own mouth mask (feathered, feather_weight), frame period × (t // period),
    moved by whole pixels so that the two mouth centres coincide."""
    if period < 1:
        raise ValueError(f"The freeze period must be at least 1, got {period}")
    t = np.arange(len(frames))
    return _mouths_from(frames, landmarks, mouth_masks, (t // period) * period, feather_px)


def lag_mouth(frames: np.ndarray, landmarks: np.ndarray, mouth_masks: np.ndarray, lag: int,
              feather_px: int = VALIDITY_CONFIG.FEATHER_PX) -> np.ndarray:
    """The mouth lagging by *lag* frames: frame t shows, inside its own mouth mask
    (feathered, feather_weight), frame t - lag, moved by whole pixels so that the two mouth
    centres coincide, as the freeze places its held mouth. The first *lag* frames, which
    have no frame that far back, show frame 0's mouth.

    Raises:
        ValueError: lag is negative or not shorter than the clip.
    """
    if not 0 <= lag < len(frames):
        raise ValueError(f"Cannot lag {len(frames)} frames by {lag}")
    return _mouths_from(frames, landmarks, mouth_masks, np.maximum(np.arange(len(frames)) - lag, 0), feather_px)


# --------------------------------------------------------------------------- noise floor

def dither(frames: np.ndarray, seed: int = VALIDITY_CONFIG.SEED,
           levels: int = VALIDITY_CONFIG.DITHER_LEVELS, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """The frames with every channel of every pixel moved by a random -levels..+levels grey
    levels (uniform), clipped to 0-255."""
    rng = rng or np.random.default_rng(seed)
    out = np.empty_like(frames)
    for t, frame in enumerate(frames):
        noise = rng.integers(-levels, levels + 1, size=frame.shape, dtype=np.int16)
        out[t] = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return out
