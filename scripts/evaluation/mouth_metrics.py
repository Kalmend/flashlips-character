"""
The mouth against its target by more than its opening: shape, motion, appearance inside the
mouth, and SyncNet's view of it
(docs/tickets/experiments/tickets/EX-23-the-mouth-against-the-drivers-by-more-than-its-opening).

The opening's ratio, spread and correlation (metrics.opening_summary) miss most of what
makes a mouth look right: rounding and stretching, how fast it moves, whether it reaches the
target's peaks and closures, whether the teeth show when the target's do. Cross-driven the
output has no exact target, the driver's mouth being wanted on another frame's face, so the
metrics here compare shape and motion, which do not depend on head pose, or colours of
regions each frame's own landmarks outline; none compares pixels at the same place on two
faces.

Each set of frames is read once into per-frame series (frame_series), each pair of sets
into per-frame values (pair_values, edited_values), and summarise() turns them into the
metrics over any choice of frames, so that EX-21's bootstrap resamples the very values the
scorer reports.

Shape, read by FAN and by MediaPipe (keys prefixed mp_), on the points of FAN_MOUTH_POINTS
and MEDIAPIPE_MOUTH_POINTS:
- width: the outer mouth corners' distance over the outer eye corners'; correlation with
  the target's and spread ratio.
- aspect: that width over the outer lip's height (its top to bottom midpoint), which never
  closes: low for a round mouth (pucker, funnel), high for a stretched one; correlation and
  spread ratio.
- area: the inner-lip polygon's area over the eye distance squared; ratio of the means,
  spread ratio, correlation.
- contour: the mean distance of the lip contour's points (outer and inner) from the
  target's, in the target's pixels, after the similarity transform fitted on the eye corners
  and the nose bridge carries the output's face onto the target's: head pose drops out.
  LMD centres each mouth on itself and keeps the head's rotation and scale in it.
- blendshapes (MediaPipe): each mouth coefficient's correlation with the target's and
  spread ratio, and their means over the coefficients the target moves (a standard deviation
  over all its frames of at least BLENDSHAPE_MIN_STD).

Motion, on the inner-lip opening (metrics.mouth_opening, metrics.mediapipe_mouth_opening):
- velocity: the opening's change from the frame before; spread ratio and correlation.
- lag: the shift in frames, within ±LAG_MAX_FRAMES, at which the output's opening
  correlates best with the target's; positive when the output follows late. Of equal
  correlations the smallest shift wins.
- peaks: the output's PEAK_PERCENTILE-th percentile opening over the target's.
- closures: of the target's frames with the lips sealed (an opening under CLOSURE_FRACTION
  of the clip's own PEAK_PERCENTILE-th percentile opening, by the same landmarker), the
  share in which the output's lips are sealed too.
- flicker: the mean absolute change from the frame before of the pixels inside each frame's
  mouth mask (all channels, 0-255), output over target.

Appearance, inside each frame's own MediaPipe lip contours:
- teeth: the share of the pixels inside the inner-lip contour with L* at least TEETH_L_MIN
  and chroma at most TEETH_CHROMA_MAX (bright, unsaturated); per-frame correlation with the
  target's and the ratio of the means. A frame with the lips sealed (MediaPipe's opening
  under the clip's closure threshold, the rule of the closures below) shows none.
- cavity: the same share with L* at most CAVITY_L_MAX (dark).
- lip colour: ΔE76 between the mean L*a*b* of the output's lips (between the outer and the
  inner contour) and that of the clip frame it edits, per frame, averaged.
- SSIM inside the mouth mask: metrics.ssim's map averaged over the clip frame's landmark
  mouth mask; self-driven only, against the ground truth.

SyncNet's visual distance: the mean Euclidean distance between the output's and the
target's SyncNet visual embeddings of each 5-frame window (SyncNetScorer.visual_features):
how far apart SyncNet sees the two mouths move, without the audio.
"""

from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np

from .config import FAN_MOUTH_POINTS, IMAGE_CONFIG, MEDIAPIPE_MOUTH_POINTS, MOUTH_DETAIL_CONFIG, MouthPoints
from .metrics import mediapipe_mouth_opening, mouth_opening, rgb_to_lab

CFG = MOUTH_DETAIL_CONFIG

# The two landmark readers: (series key prefix, metric key prefix, their points, the opening)
LANDMARKERS = (
    ("fan_", "", FAN_MOUTH_POINTS, mouth_opening),
    ("mp_", "mp_", MEDIAPIPE_MOUTH_POINTS, mediapipe_mouth_opening),
)


# --------------------------------------------------------------------------- shape

def eye_distance(points: np.ndarray, mp: MouthPoints) -> np.ndarray:
    """(T,) the outer eye corners' distance of (T, N, 2) points."""
    return np.linalg.norm(points[:, mp.EYE_OUTER_LEFT] - points[:, mp.EYE_OUTER_RIGHT], axis=-1)


def _corner_distance(points: np.ndarray, mp: MouthPoints) -> np.ndarray:
    left, right = mp.CORNERS
    return np.linalg.norm(points[:, left] - points[:, right], axis=-1)


def mouth_width(points: np.ndarray, mp: MouthPoints) -> np.ndarray:
    """(T,) the outer mouth corners' distance over the outer eye corners'."""
    return _corner_distance(points, mp) / eye_distance(points, mp)


def mouth_aspect(points: np.ndarray, mp: MouthPoints) -> np.ndarray:
    """(T,) the outer mouth corners' distance over the outer lip's height.

    Raises:
        ValueError: the outer lip has no height in some frames (no face reads so).
    """
    top, bottom = mp.OUTER_TOP_BOTTOM
    height = np.linalg.norm(points[:, top] - points[:, bottom], axis=-1)
    if np.any(height <= 0):
        raise ValueError(f"The outer lip has no height in frames {np.nonzero(height <= 0)[0][:20].tolist()}")
    return _corner_distance(points, mp) / height


def polygon_area(polygons: np.ndarray) -> np.ndarray:
    """(T,) the area of (T, N, 2) polygons, their vertices in order (the shoelace formula)."""
    x, y = polygons[..., 0], polygons[..., 1]
    return 0.5 * np.abs((x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y).sum(1))


def inner_area(points: np.ndarray, mp: MouthPoints) -> np.ndarray:
    """(T,) the area inside the inner-lip contour over the eye distance squared."""
    return polygon_area(points[:, list(mp.INNER_CONTOUR)]) / eye_distance(points, mp) ** 2


def similarity_transform(source: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The least-squares similarity transform (no reflection) carrying each frame's (T, N, 2)
    source points onto its target points (Umeyama 1991).

    Returns:
        (scale (T,), rotation (T, 2, 2), translation (T, 2)): target ≈ scale R source + t.
    """
    n = source.shape[1]
    source_mean, target_mean = source.mean(1), target.mean(1)
    s, t = source - source_mean[:, None], target - target_mean[:, None]
    u, d, vt = np.linalg.svd(np.einsum("tni,tnj->tij", t, s) / n)
    sign = np.ones((len(source), 2))
    sign[:, 1] = np.sign(np.linalg.det(u) * np.linalg.det(vt))
    rotation = (u * sign[:, None, :]) @ vt
    scale = (d * sign).sum(1) / ((s ** 2).sum((1, 2)) / n)
    translation = target_mean - scale[:, None] * np.einsum("tij,tj->ti", rotation, source_mean)
    return scale, rotation, translation


def contour_distance(points: np.ndarray, target: np.ndarray, mp: MouthPoints) -> np.ndarray:
    """(T,) the mean distance of the lip contour's points (outer and inner) from the
    target's, in the target's pixels, after the similarity transform fitted on the STABLE
    points carries each output frame's face onto its target frame's."""
    stable, contour = list(mp.STABLE), list(mp.OUTER_CONTOUR + mp.INNER_CONTOUR)
    scale, rotation, translation = similarity_transform(points[:, stable], target[:, stable])
    moved = scale[:, None, None] * np.einsum("tij,tnj->tni", rotation, points[:, contour]) + translation[:, None]
    return np.linalg.norm(moved - target[:, contour], axis=-1).mean(1)


# --------------------------------------------------------------------------- appearance

def _polygon_mask(shape: Tuple[int, int], polygon: np.ndarray) -> np.ndarray:
    """(H, W) bool: the inside of a polygon with sub-pixel vertices (x, y)."""
    shift = CFG.POLYGON_SHIFT_BITS
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(polygon * (1 << shift)).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=shift)
    return mask.astype(bool)


def inner_mouth_colours(frames: np.ndarray, mediapipe: np.ndarray, sealed: float) -> Dict[str, np.ndarray]:
    """Per frame, inside its own MediaPipe lip contours: the teeth's and the cavity's share of
    the inner-mouth pixels, and the lips' mean colour.

    Args:
        frames: (T, H, W, 3) RGB uint8; mediapipe: (T, 478, 2) their MediaPipe landmarks.
        sealed: the clip's MediaPipe closure threshold (sealed_below's "mp_"). A frame whose
            MediaPipe opening is under it has its lips sealed and shows no teeth and no
            cavity: the inner contour of a sealed mouth still encloses the lip seam.

    Returns:
        {"teeth": (T,), "cavity": (T,), "lip_lab": (T, 3) mean L*a*b* of the lips}.

    Raises:
        ValueError: the lip contours of some frame hold no lip pixel, or the inner contour
            of a frame with the lips apart holds no pixel.
    """
    height, width = frames.shape[1:3]
    outer_ids, inner_ids = list(MEDIAPIPE_MOUTH_POINTS.OUTER_CONTOUR), list(MEDIAPIPE_MOUTH_POINTS.INNER_CONTOUR)
    mediapipe = np.asarray(mediapipe, dtype=np.float64)
    apart = mediapipe_mouth_opening(mediapipe) >= sealed
    teeth, cavity = np.zeros(len(frames)), np.zeros(len(frames))
    lip_lab = np.zeros((len(frames), 3))
    for t, (frame, points) in enumerate(zip(frames, mediapipe)):
        outer, inner = points[outer_ids], points[inner_ids]
        x0, y0 = np.maximum(np.floor(outer.min(0)).astype(int) - 2, 0)
        x1, y1 = np.minimum(np.ceil(outer.max(0)).astype(int) + 3, (width, height))
        lab = rgb_to_lab(frame[y0:y1, x0:x1])
        corner = np.array([x0, y0], dtype=np.float64)
        inside_outer = _polygon_mask(lab.shape[:2], outer - corner)
        inside_inner = _polygon_mask(lab.shape[:2], inner - corner)
        lips = inside_outer & ~inside_inner
        if not lips.any():
            raise ValueError(f"MediaPipe's lip contours hold no lip pixel in frame {t}")
        lip_lab[t] = lab[lips].mean(0)
        if apart[t]:
            if not inside_inner.any():
                raise ValueError(f"MediaPipe's inner lip contour holds no pixel in frame {t}, whose lips are apart")
            inner_lab = lab[inside_inner]
            chroma = np.hypot(inner_lab[:, 1], inner_lab[:, 2])
            teeth[t] = np.mean((inner_lab[:, 0] >= CFG.TEETH_L_MIN) & (chroma <= CFG.TEETH_CHROMA_MAX))
            cavity[t] = np.mean(inner_lab[:, 0] <= CFG.CAVITY_L_MAX)
    return {"teeth": teeth, "cavity": cavity, "lip_lab": lip_lab}


def flicker(frames: np.ndarray, mouth_masks: np.ndarray) -> np.ndarray:
    """(T,) the mean absolute change from the frame before of the pixels inside each frame's
    mouth mask (all channels, 0-255); NaN for the first frame, which has none before it.

    Raises:
        ValueError: a mouth mask holds no pixel.
    """
    out = np.full(len(frames), np.nan)
    for t in range(1, len(frames)):
        inside = mouth_masks[t] > 0.5
        if not inside.any():
            raise ValueError(f"The mouth mask of frame {t} holds no pixel")
        out[t] = np.abs(frames[t].astype(np.int16) - frames[t - 1].astype(np.int16))[inside].mean()
    return out


def ssim_in_masks(output: np.ndarray, target: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """(T,) SSIM (metrics.ssim's settings) averaged over the pixels inside each mask: the
    map of the mask's bounding box grown by SSIM_BOX_MARGIN_PX, which reads every pixel
    inside the mask as the whole frame's map does.

    Raises:
        ValueError: a mask holds no pixel.
    """
    from skimage.metrics import structural_similarity

    height, width = output.shape[1:3]
    margin = CFG.SSIM_BOX_MARGIN_PX
    out = np.empty(len(output))
    for t in range(len(output)):
        inside = masks[t] > 0.5
        if not inside.any():
            raise ValueError(f"The mask of frame {t} holds no pixel")
        rows, columns = np.nonzero(inside)
        y0, y1 = max(rows.min() - margin, 0), min(rows.max() + margin + 1, height)
        x0, x1 = max(columns.min() - margin, 0), min(columns.max() + margin + 1, width)
        _, ssim_map = structural_similarity(
            output[t, y0:y1, x0:x1].astype(np.float64) / 255.0, target[t, y0:y1, x0:x1].astype(np.float64) / 255.0,
            channel_axis=-1, data_range=1.0, gaussian_weights=True, sigma=IMAGE_CONFIG.SSIM_SIGMA,
            use_sample_covariance=False, full=True,
        )
        out[t] = ssim_map.mean(-1)[inside[y0:y1, x0:x1]].mean()
    return out


# --------------------------------------------------------------------------- series

def openings(fan: np.ndarray, mediapipe: np.ndarray) -> Dict[str, np.ndarray]:
    """The opening of each frame by each landmarker, keyed as frame_series keys it
    (fan_opening, mp_opening)."""
    return {series + "opening": opening(np.asarray(fan if series == "fan_" else mediapipe, dtype=np.float64))
            for series, _, _, opening in LANDMARKERS}


def frame_series(frames: np.ndarray, fan: np.ndarray, mediapipe: np.ndarray, blendshapes: np.ndarray,
                 mouth_masks: np.ndarray, sealed: Dict[str, float]) -> Dict[str, np.ndarray]:
    """The per-frame readings of a set of T frames that summarise() compares.

    Args:
        frames: (T, H, W, 3) RGB uint8.
        fan: (T, 68, 2) FAN landmarks; mediapipe: (T, 478, 2) MediaPipe landmarks.
        blendshapes: (T, len(BLENDSHAPES)) MediaPipe's mouth blendshapes, in BLENDSHAPES order.
        mouth_masks: (T, H, W) the landmark mouth masks the flicker is read in.
        sealed: the clip's closure thresholds (sealed_below of the clip whose frames are
            edited, whatever frames are read): MediaPipe's gates the teeth and the cavity.

    Returns:
        fan_ and mp_ opening, width, aspect and area (T,); blendshapes (T, B); teeth, cavity
        (T,) and lip_lab (T, 3) (inner_mouth_colours); flicker (T,), NaN at frame 0.

    Raises:
        ValueError: sealed holds no finite MediaPipe threshold.
    """
    if not np.isfinite(sealed.get("mp_", np.nan)):
        raise ValueError(f"The clip's MediaPipe closure threshold is needed to gate the teeth and the cavity "
                         f"(sealed_below of the clip's openings); got {sealed}")
    out: Dict[str, np.ndarray] = openings(fan, mediapipe)
    for series, _, mp, _ in LANDMARKERS:
        points = np.asarray(fan if series == "fan_" else mediapipe, dtype=np.float64)
        out[series + "width"] = mouth_width(points, mp)
        out[series + "aspect"] = mouth_aspect(points, mp)
        out[series + "area"] = inner_area(points, mp)
    out["blendshapes"] = np.asarray(blendshapes, dtype=np.float64)
    out.update(inner_mouth_colours(frames, mediapipe, sealed["mp_"]))
    out["flicker"] = flicker(frames, mouth_masks)
    return out


def pair_values(output_fan: np.ndarray, output_mediapipe: np.ndarray, output_visual: np.ndarray,
                target_fan: np.ndarray, target_mediapipe: np.ndarray, target_visual: np.ndarray) -> Dict[str, np.ndarray]:
    """The per-frame values of an output against a target frame by frame: the lip contour's
    distance by FAN (contour) and by MediaPipe (mp_contour), (T,), and SyncNet's visual
    distance of each window (sync_visual), (W,).

    Raises:
        ValueError: the two have different numbers of SyncNet windows.
    """
    if output_visual.shape != target_visual.shape:
        raise ValueError(f"SyncNet embeddings of {output_visual.shape} and {target_visual.shape}: one per window of each")
    return {
        "contour": contour_distance(np.asarray(output_fan, np.float64), np.asarray(target_fan, np.float64),
                                    FAN_MOUTH_POINTS),
        "mp_contour": contour_distance(np.asarray(output_mediapipe, np.float64),
                                       np.asarray(target_mediapipe, np.float64), MEDIAPIPE_MOUTH_POINTS),
        "sync_visual": np.linalg.norm(np.asarray(output_visual, np.float64) - np.asarray(target_visual, np.float64),
                                      axis=1),
    }


def edited_values(output: np.ndarray, output_series: Dict[str, np.ndarray], clip_frames: np.ndarray,
                  clip_series: Dict[str, np.ndarray], mouth_masks: np.ndarray, self_driven: bool) -> Dict[str, np.ndarray]:
    """The per-frame values of an output against the clip frames it edits: the lips' ΔE76
    (lip_de) and signed L*a*b* shift (lip_shift, (T, 3)), and self-driven, where the clip is
    the ground truth, SSIM inside the clip's mouth masks (ssim_mask)."""
    shift = output_series["lip_lab"] - clip_series["lip_lab"]
    out = {"lip_de": np.linalg.norm(shift, axis=1), "lip_shift": shift}
    if self_driven:
        out["ssim_mask"] = ssim_in_masks(output, clip_frames, mouth_masks)
    return out


def sealed_below(clip_openings: Dict[str, np.ndarray]) -> Dict[str, float]:
    """The opening under which lips count as sealed, for each landmarker (by series prefix):
    CLOSURE_FRACTION of the clip's own PEAK_PERCENTILE-th percentile opening. clip_openings:
    the clip's openings() (or its frame_series, which holds them)."""
    return {series: float(CFG.CLOSURE_FRACTION * np.percentile(clip_openings[series + "opening"],
                                                               CFG.PEAK_PERCENTILE))
            for series, *_ in LANDMARKERS}


def kept_blendshapes(target_blendshapes: np.ndarray) -> np.ndarray:
    """Indices of the blendshapes the target moves: a standard deviation over all its frames
    of at least BLENDSHAPE_MIN_STD."""
    return np.nonzero(np.asarray(target_blendshapes).std(0) >= CFG.BLENDSHAPE_MIN_STD)[0]


# --------------------------------------------------------------------------- summaries

def _corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation; NaN when either does not vary (its every value the same: a
    float standard deviation may read a constant as varying by its rounding)."""
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _ratio(a: float, b: float) -> float:
    return float(a / b) if b != 0 else float("nan")


def _mean(values) -> float:
    """The mean; NaN of none (a target that moves none of the blendshapes)."""
    return float(np.mean(values)) if len(values) else float("nan")


def best_lag(output: np.ndarray, target: np.ndarray, frames: np.ndarray,
             max_lag: int = CFG.LAG_MAX_FRAMES) -> Tuple[float, float]:
    """(lag, correlation): the shift k within ±max_lag at which output[f + k] correlates best
    with target[f] over the given frames f (those with f + k inside the clip); positive when
    the output follows late. Of equal correlations the smallest shift wins; (NaN, NaN) when
    no shift gives a correlation."""
    best_k, best_r = float("nan"), -np.inf
    for k in sorted(range(-max_lag, max_lag + 1), key=abs):
        f = frames[(frames + k >= 0) & (frames + k < len(output))]
        r = _corr(output[f + k], target[f]) if len(f) > 1 else float("nan")
        if r > best_r:
            best_k, best_r = float(k), r
    return (best_k, float(best_r)) if np.isfinite(best_r) else (float("nan"), float("nan"))


def summarise(output: Dict[str, np.ndarray], target: Dict[str, np.ndarray], pairs: Dict[str, np.ndarray],
              sealed: Dict[str, float], paired: bool, frames: Optional[np.ndarray] = None,
              windows: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Every metric of an output's series against a target's, over the given frames and
    SyncNet windows (all by default; a bootstrap resample otherwise).

    Args:
        output, target: frame_series of the output and of what it is compared with.
        pairs: pair_values of the two (paired only) and edited_values against the clip.
        sealed: sealed_below of the clip.
        paired: the frames are paired (self-driven, or driven by the target's frames):
            the correlations, the contour distance, the lag, the closures and SyncNet's
            distance; otherwise the target's statistics only.

    Returns:
        The metrics by key (REPORTED names their places in the report). The blendshape
        means take the coefficients the target moves over all its frames (kept_blendshapes),
        whatever frames are summarised.
    """
    n = len(output["fan_opening"])
    frames = np.arange(n) if frames is None else np.asarray(frames)
    moved = frames[frames >= 1]  # frame-to-frame changes, from the frame before
    out: Dict[str, float] = {}
    for series, key, _, _ in LANDMARKERS:
        o = {k: output[series + k] for k in ("opening", "width", "aspect", "area")}
        g = {k: target[series + k] for k in ("opening", "width", "aspect", "area")}
        out[key + "width_std_ratio"] = _ratio(o["width"][frames].std(), g["width"][frames].std())
        out[key + "aspect_std_ratio"] = _ratio(o["aspect"][frames].std(), g["aspect"][frames].std())
        out[key + "area_ratio"] = _ratio(o["area"][frames].mean(), g["area"][frames].mean())
        out[key + "area_std_ratio"] = _ratio(o["area"][frames].std(), g["area"][frames].std())
        velocity_o = o["opening"][moved] - o["opening"][moved - 1]
        velocity_g = g["opening"][moved] - g["opening"][moved - 1]
        out[key + "velocity_std_ratio"] = _ratio(velocity_o.std(), velocity_g.std())
        out[key + "peak_ratio"] = _ratio(np.percentile(o["opening"][frames], CFG.PEAK_PERCENTILE),
                                         np.percentile(g["opening"][frames], CFG.PEAK_PERCENTILE))
        if paired:
            for name in ("width", "aspect", "area"):
                out[f"{key}{name}_corr"] = _corr(o[name][frames], g[name][frames])
            out[key + "velocity_corr"] = _corr(velocity_o, velocity_g)
            out[key + "contour"] = float(pairs[key + "contour"][frames].mean())
            out[key + "lag"], out[key + "lag_corr"] = best_lag(o["opening"], g["opening"], frames)
            sealed_target = g["opening"][frames] < sealed[series]
            out[key + "closure_recall"] = (float(np.mean(o["opening"][frames][sealed_target] < sealed[series]))
                                           if sealed_target.any() else float("nan"))

    kept = kept_blendshapes(target["blendshapes"])
    bs_o, bs_g = output["blendshapes"][frames][:, kept], target["blendshapes"][frames][:, kept]
    out["bs_std_ratio"] = _mean([_ratio(a.std(), b.std()) for a, b in zip(bs_o.T, bs_g.T)])
    if paired:
        out["bs_corr"] = _mean([_corr(a, b) for a, b in zip(bs_o.T, bs_g.T)])

    out["flicker_ratio"] = _ratio(output["flicker"][moved].mean(), target["flicker"][moved].mean())
    for name in ("teeth", "cavity"):
        out[name + "_ratio"] = _ratio(output[name][frames].mean(), target[name][frames].mean())
        if paired:
            out[name + "_corr"] = _corr(output[name][frames], target[name][frames])
    out["lip_de"] = float(pairs["lip_de"][frames].mean())
    if "ssim_mask" in pairs:
        out["ssim_mask"] = float(pairs["ssim_mask"][frames].mean())
    if paired:
        windows = np.arange(len(pairs["sync_visual"])) if windows is None else np.asarray(windows)
        out["sync_visual"] = float(pairs["sync_visual"][windows].mean())
    return out


# --------------------------------------------------------------------------- the report

_SHAPE = ("width_corr", "width_std_ratio", "aspect_corr", "aspect_std_ratio",
          "area_ratio", "area_std_ratio", "area_corr", "contour")
_MOTION = ("velocity_std_ratio", "velocity_corr", "lag", "lag_corr", "peak_ratio", "closure_recall")

_LANDMARK_LABELS = {
    "width_corr": "width r", "width_std_ratio": "width spread", "aspect_corr": "w/h r",
    "aspect_std_ratio": "w/h spread", "area_ratio": "area ratio", "area_std_ratio": "area spread",
    "area_corr": "area r", "contour": "contour dist", "velocity_std_ratio": "velocity spread",
    "velocity_corr": "velocity r", "lag": "lag", "lag_corr": "lag r", "peak_ratio": "peak ratio",
    "closure_recall": "closures",
}
# Every metric of summarise(): (key, short label, the family EX-23's pick ranks it in; none
# for the lag's best correlation, which only qualifies the lag)
METRICS: Tuple[Tuple[str, str, str], ...] = (
    *((prefix + key, reader + label, "" if key == "lag_corr" else "shape" if key in _SHAPE else "motion")
      for prefix, reader in (("", ""), ("mp_", "MP ")) for key, label in _LANDMARK_LABELS.items()),
    ("bs_corr", "blendshape r", "shape"),
    ("bs_std_ratio", "blendshape spread", "shape"),
    ("flicker_ratio", "flicker ratio", "motion"),
    ("teeth_corr", "teeth r", "appearance"),
    ("teeth_ratio", "teeth ratio", "appearance"),
    ("cavity_corr", "cavity r", "appearance"),
    ("cavity_ratio", "cavity ratio", "appearance"),
    ("lip_de", "lip dE", "appearance"),
    ("ssim_mask", "SSIM mask", "appearance"),
    ("sync_visual", "SyncNet visual dist", "motion"),
)

# Where each metric of summarise() goes in score_output's report: (key, block, key in block)
REPORTED: Tuple[Tuple[str, str, str], ...] = (
    *((k, "mouth_shape", k) for k in _SHAPE),
    *(("mp_" + k, "mouth_shape_mediapipe", k) for k in _SHAPE),
    ("bs_corr", "mouth_blendshapes", "corr_mean"),
    ("bs_std_ratio", "mouth_blendshapes", "std_ratio_mean"),
    *((k, "mouth_motion", k) for k in _MOTION),
    ("flicker_ratio", "mouth_motion", "flicker_ratio"),
    *(("mp_" + k, "mouth_motion_mediapipe", k) for k in _MOTION),
    *((k, "mouth_appearance", k) for k in ("teeth_corr", "teeth_ratio", "cavity_corr", "cavity_ratio",
                                            "lip_de", "ssim_mask")),
    ("sync_visual", "sync_visual", "distance"),
)
BLOCKS: Tuple[str, ...] = tuple(dict.fromkeys(block for _, block, _ in REPORTED))

# The readings that compare frame with frame, reported cross-driven against the edited frame
# too (key_edited): they rise when the mouth comes from what the mask leaves of the edited
# frame rather than from the driver. With driving frames, key_driver_edited is the driver's
# own reading against the edited frame, the level the output's is read against.
LEAK: Tuple[str, ...] = (
    "width_corr", "aspect_corr", "area_corr", "contour", "velocity_corr",
    "mp_width_corr", "mp_aspect_corr", "mp_area_corr", "mp_contour", "mp_velocity_corr",
    "bs_corr", "teeth_corr", "cavity_corr", "sync_visual",
)


def reported(report: Dict[str, object], key: str) -> float:
    """The value of summarise()'s *key* in score_output's report."""
    for k, block, name in REPORTED:
        if k == key:
            return report[block][name]
    raise KeyError(f"{key} is not one of the reported metrics")


def blendshape_table(output: np.ndarray, target: np.ndarray, paired: bool,
                     names: Iterable[str] = CFG.BLENDSHAPES) -> Dict[str, Dict[str, float]]:
    """Each mouth blendshape's spread ratio, correlation (paired) and the target's spread, by
    name, over all frames."""
    table = {}
    for i, name in enumerate(names):
        row = {"std_ratio": _ratio(output[:, i].std(), target[:, i].std()), "target_std": float(target[:, i].std())}
        if paired:
            row["corr"] = _corr(output[:, i], target[:, i])
        table[name] = row
    return table


def report_blocks(values: Dict[str, float], output: Dict[str, np.ndarray], target: Dict[str, np.ndarray],
                  pairs: Dict[str, np.ndarray], sealed: Dict[str, float], paired: bool,
                  edited: Optional[Dict[str, float]] = None,
                  driver_edited: Optional[Dict[str, float]] = None) -> Dict[str, Dict[str, object]]:
    """score_output's blocks of these metrics: summarise()'s values in their places
    (REPORTED), with the readings behind them, and cross-driven the LEAK readings against
    the edited frame (edited) and the driver's own (driver_edited), suffixed so."""
    blocks: Dict[str, Dict[str, object]] = {block: {} for block in BLOCKS}
    for key, block, name in REPORTED:
        if key in values:
            blocks[block][name] = values[key]
        for suffix, readings in (("_edited", edited), ("_driver_edited", driver_edited)):
            if readings is not None and key in LEAK and key in readings:
                blocks[block][name + suffix] = readings[key]
    for series, key, _, _ in LANDMARKERS:
        motion = blocks["mouth_motion" if key == "" else "mouth_motion_mediapipe"]
        motion["closure_threshold"] = sealed[series]
        if paired:
            motion["closure_frames"] = int(np.sum(target[series + "opening"] < sealed[series]))
    blocks["mouth_motion"]["flicker_mean"] = float(np.nanmean(output["flicker"]))
    blocks["mouth_motion"]["flicker_mean_target"] = float(np.nanmean(target["flicker"]))
    kept = kept_blendshapes(target["blendshapes"])
    blocks["mouth_blendshapes"]["coefficients"] = blendshape_table(output["blendshapes"], target["blendshapes"], paired)
    blocks["mouth_blendshapes"]["left_out"] = [n for i, n in enumerate(CFG.BLENDSHAPES) if i not in set(kept)]
    appearance = blocks["mouth_appearance"]
    for name in ("teeth", "cavity"):
        appearance[name + "_mean"] = float(output[name].mean())
        appearance[name + "_mean_target"] = float(target[name].mean())
    appearance["lip_shift_lab"] = [float(v) for v in pairs["lip_shift"].mean(0)]
    return {block: entries for block, entries in blocks.items() if entries}


# --------------------------------------------------------------------------- one landmarker alone
# The shape and motion metrics of one landmarker's reading, without the other landmarker or
# the frames: the trainer's sync check (evaluation/validation.py) reads FAN's on every
# validation epoch from the landmarks it already takes. Same definitions and keys as
# summarise() and pair_values().

def _landmarker(series: str):
    """The LANDMARKERS entry of a series prefix ("fan_" or "mp_")."""
    for entry in LANDMARKERS:
        if entry[0] == series:
            return entry
    raise ValueError(f"No landmarker has the series prefix {series!r}; they are {[e[0] for e in LANDMARKERS]}")


def landmark_series(points: np.ndarray, series: str) -> Dict[str, np.ndarray]:
    """frame_series' readings of one landmarker's (T, N, 2) points alone: opening, width,
    aspect and area (T,), keyed as frame_series keys them (series "fan_": fan_opening, ...).

    Raises:
        ValueError: an unknown series prefix, or as mouth_aspect.
    """
    _, _, mp, opening = _landmarker(series)
    points = np.asarray(points, dtype=np.float64)
    return {series + "opening": opening(points), series + "width": mouth_width(points, mp),
            series + "aspect": mouth_aspect(points, mp), series + "area": inner_area(points, mp)}


def closure_threshold(opening: np.ndarray) -> float:
    """sealed_below's threshold for one landmarker: CLOSURE_FRACTION of the clip's own
    PEAK_PERCENTILE-th percentile opening by that landmarker."""
    return float(CFG.CLOSURE_FRACTION * np.percentile(opening, CFG.PEAK_PERCENTILE))


def visual_distance(output_visual: np.ndarray, target_visual: np.ndarray) -> np.ndarray:
    """pair_values' sync_visual alone: (W,) the Euclidean distance between the output's and
    the target's SyncNet visual embeddings of each window.

    Raises:
        ValueError: the two have different numbers of windows.
    """
    if output_visual.shape != target_visual.shape:
        raise ValueError(f"SyncNet embeddings of {output_visual.shape} and {target_visual.shape}: one per window of each")
    return np.linalg.norm(np.asarray(output_visual, np.float64) - np.asarray(target_visual, np.float64), axis=1)


def landmark_summary(output: Dict[str, np.ndarray], target: Dict[str, np.ndarray], contour: Optional[np.ndarray],
                     sealed: float, series: str, paired: bool,
                     frames: Optional[np.ndarray] = None) -> Dict[str, float]:
    """summarise()'s shape and motion metrics of one landmarker alone, under summarise()'s
    keys (width_std_ratio, ..., closure_recall; mp_-prefixed for MediaPipe).

    Args:
        output, target: landmark_series (or frame_series) of the output and of the target.
        contour: (T,) contour_distance of the output against the target; paired only.
        sealed: the clip's closure threshold by this landmarker (closure_threshold).
        series: the landmarker's series prefix, "fan_" or "mp_".
        paired: as summarise(): the correlations, the contour distance, the lag and the
            closures; otherwise the target's statistics only.
        frames: the frames to summarise (all by default).

    Raises:
        ValueError: an unknown series prefix, or paired without a contour.
    """
    _, key, _, _ = _landmarker(series)
    if paired and contour is None:
        raise ValueError("A paired summary needs the contour distance of the output against the target")
    n = len(output[series + "opening"])
    frames = np.arange(n) if frames is None else np.asarray(frames)
    moved = frames[frames >= 1]  # frame-to-frame changes, from the frame before
    o = {k: output[series + k] for k in ("opening", "width", "aspect", "area")}
    g = {k: target[series + k] for k in ("opening", "width", "aspect", "area")}
    out: Dict[str, float] = {}
    out[key + "width_std_ratio"] = _ratio(o["width"][frames].std(), g["width"][frames].std())
    out[key + "aspect_std_ratio"] = _ratio(o["aspect"][frames].std(), g["aspect"][frames].std())
    out[key + "area_ratio"] = _ratio(o["area"][frames].mean(), g["area"][frames].mean())
    out[key + "area_std_ratio"] = _ratio(o["area"][frames].std(), g["area"][frames].std())
    velocity_o = o["opening"][moved] - o["opening"][moved - 1]
    velocity_g = g["opening"][moved] - g["opening"][moved - 1]
    out[key + "velocity_std_ratio"] = _ratio(velocity_o.std(), velocity_g.std())
    out[key + "peak_ratio"] = _ratio(np.percentile(o["opening"][frames], CFG.PEAK_PERCENTILE),
                                     np.percentile(g["opening"][frames], CFG.PEAK_PERCENTILE))
    if paired:
        for name in ("width", "aspect", "area"):
            out[f"{key}{name}_corr"] = _corr(o[name][frames], g[name][frames])
        out[key + "velocity_corr"] = _corr(velocity_o, velocity_g)
        out[key + "contour"] = float(np.asarray(contour)[frames].mean())
        out[key + "lag"], out[key + "lag_corr"] = best_lag(o["opening"], g["opening"], frames)
        sealed_target = g["opening"][frames] < sealed
        out[key + "closure_recall"] = (float(np.mean(o["opening"][frames][sealed_target] < sealed))
                                       if sealed_target.any() else float("nan"))
    return out
