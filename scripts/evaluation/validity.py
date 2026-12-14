"""
EX-21: does each metric of the harness measure what it claims, on real footage?

The held-out clip is changed in known ways (perturbations.py), each change at five levels,
and every version is scored with the harness's own score_output. For each version the
runner also keeps the per-frame values behind the report, taken from the same harness
functions (SyncNet's per-window distances, FAN landmarks, the seam colour and image quality
of each frame), and checks that they reproduce the report exactly. From them:

- a moving-block bootstrap over frames (2-s blocks) gives every reading a 95% interval, and
  every movement from the unchanged clip a paired interval (the same frames resampled for
  both);
- MediaPipe's FaceLandmarker reads the mouth opening of every version, an independent judge
  of the warp, which is this module's own code; and the unchanged frames' own landmarks,
  moved with the pixels, give the opening the warp makes geometrically;
- the noise floor: the unchanged clip scored twice, and a second capture of it (every
  channel of every pixel moved by ±1 grey level), on the full clip and on the first frames
  the trainer's sync validation scores.

Then the ticket's pass criteria are checked and each metric gets a verdict:

1. it moves monotonically with its own change (a reversal no larger than its noise floor is
   allowed, and the whole movement must exceed the floor);
2. a calibrated metric lands within tolerance of the injected value: the opening ratio of
   MediaPipe's realised factor (±0.05), the inside seam ΔE of the injected shift (±15%, or
   ±0.3 at the small levels), the offset of -k (±1 frame);
3. its movement under every change it should ignore stays within its noise floor.

The mouth's other metrics (mouth_metrics.py) are judged the same way, with EX-21's criteria
and one more change, the mouth lagging by k frames (perturbations.lag_mouth), under which EX-21's
own metrics have no expectation. Their expectations were written in EX-23 before the matrix
ran (docs/tickets/experiments/tickets/EX-23-the-mouth-against-the-drivers-by-more-than-its-opening):
the lag metric within ±1 frame of k and the lips' ΔE within the seam's tolerances of the
injected colour shift are their calibrations.

A metric that fails 1 or 2 fails; one that passes them but moves beyond its noise floor
under a change it should ignore passes with a stated bias; otherwise it passes.

The lips' sharpness ratio (score.blur_matched's sharpness_ratio: the output's mouth
sharpness over the clip's, in the clip's sharpness masks) is judged too, with the
expectations of a reading of sharpness alone (DA-03, 2026-12-14): it falls with the mouth
blur and stays put under every other change of the frames but JPEG, whose blocks add edges as
its loss removes texture. The lips' geometry in the fixed masks moves it (the warp), as does
their contrast (the colour shift darkens them); the matrix states those as biases.

The noise floor of a metric is the half-width of its paired no-change interval: the largest
of the repeat scoring's difference, the second capture's difference, and the 2.5 and 97.5
percentiles of the second capture's paired bootstrap differences. Every metric that compares
an output with the clip reads exactly its identity value on the clip itself, so the second
capture is what gives those metrics a floor at all. The offset is an integer, so its floor
is at least one frame.
"""

import hashlib
import json
import logging
import math
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import mouth_metrics as MM
from . import perturbations as P
from .clip import HeldOutClip
from .config import MEDIAPIPE_MOUTH_CONFIG, MOUTH_CONFIG, SYNC_CONFIG, VALIDITY_CONFIG
from .landmarks import MediaPipeLandmarks
from .metrics import (image_quality_per_frame, lmd, mediapipe_mouth_opening, mouth_opening, opening_summary,
                      pooled_sharpness, seam_colour, sharpness_energy)
from .score import ClipReference, Scorers, clip_reference, score_output
from .syncnet.scorer import confidence_from_distances

logger = logging.getLogger(__name__)

CFG = VALIDITY_CONFIG
_REPO_ROOT = Path(__file__).parents[2]


# --------------------------------------------------------------------------- metrics

@dataclass(frozen=True)
class Metric:
    """A reading of the matrix. judged: a harness metric that gets a verdict; the others are
    MediaPipe's independent reading, the absolute opening levels and the lag's best
    correlation, reported alongside. family: for the mouth's other metrics (mouth_metrics.py),
    the family EX-23's pick ranks it in (shape, motion, appearance)."""
    key: str
    label: str
    judged: bool = True
    family: str = ""


METRICS: Tuple[Metric, ...] = (
    Metric("sync_c", "Sync-C"),
    Metric("sync_d", "Sync-D"),
    Metric("offset", "offset"),
    Metric("opening_ratio", "opening ratio"),
    Metric("opening_std_ratio", "spread ratio"),
    Metric("opening_corr", "opening r"),
    Metric("lmd", "LMD"),
    Metric("de_inside", "seam dE in"),
    Metric("de_outside", "seam dE out"),
    Metric("sharpness_ratio", "lips sharpness ratio"),
    Metric("psnr", "PSNR"),
    Metric("ssim", "SSIM"),
    Metric("lpips", "LPIPS"),
    Metric("psnr_mouth", "PSNR mouth"),
    Metric("ssim_mouth", "SSIM mouth"),
    Metric("lpips_mouth", "LPIPS mouth"),
    Metric("opening_mean", "opening (FAN)", judged=False),
    Metric("mp_opening_ratio", "MP opening ratio", judged=False),
    Metric("mp_opening_std_ratio", "MP spread ratio", judged=False),
    Metric("mp_opening_corr", "MP opening r", judged=False),
    Metric("mp_opening_mean", "opening (MP)", judged=False),
    # The mouth's other metrics (mouth_metrics.py); the lag's best correlation is unjudged
    *(Metric(key, label, judged=bool(family), family=family) for key, label, family in MM.METRICS),
)
KEYS: Tuple[str, ...] = tuple(m.key for m in METRICS)
LABELS: Dict[str, str] = {m.key: m.label for m in METRICS}
JUDGED: Tuple[str, ...] = tuple(m.key for m in METRICS if m.judged)
FAMILY: Dict[str, str] = {m.key: m.family for m in METRICS}
_IMAGE = ("psnr", "ssim", "lpips", "psnr_mouth", "ssim_mouth", "lpips_mouth")
_PER_FRAME_MEANS = ("lmd", "de_inside", "de_outside") + _IMAGE
# The mouth's other metrics, summarised by mouth_metrics.summarise
DETAIL: Tuple[str, ...] = tuple(k for k, _, _ in MM.REPORTED)
# Integer readings: a noise floor narrower than one frame is read as one frame
_INTEGER = ("offset", "lag", "mp_lag")
# Higher is better for these image metrics; lower for LPIPS
_IMAGE_UP = {"psnr": 1, "ssim": 1, "psnr_mouth": 1, "ssim_mouth": 1, "lpips": -1, "lpips_mouth": -1}


def diff(a, b):
    """a - b, with equal values (inf included) giving 0."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return np.where(a == b, 0.0, a - b)


def interval(values: np.ndarray) -> Tuple[float, float]:
    """The 95% interval (CFG.INTERVAL percentiles) of bootstrap values; nearest-rank when
    some are infinite, where interpolation is undefined."""
    values = np.asarray(values, dtype=np.float64)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    method = "linear" if np.all(np.isfinite(values)) else "nearest"
    lo, hi = np.percentile(values, CFG.INTERVAL, method=method)
    return float(lo), float(hi)


# --------------------------------------------------------------------------- readings

@dataclass
class Reading:
    """One version of the clip, scored.

    report: score_output's report.
    distances: (windows, 2 VSHIFT + 1) SyncNet distances (SyncNetScorer.window_distances).
    fan: (T, 68, 2) FAN landmarks.
    mp_points: (T, 8, 2) MediaPipe's inner-lip points (INNER_UPPER, then INNER_LOWER) and
        outer eye corners.
    per_frame: (T,) values: FAN and MediaPipe opening, LMD, seam ΔE, image quality, and the
        lips' sharpness energy and pixel count (metrics.sharpness_energy in the clip's
        sharpness masks); and the per-frame values the mouth's other metrics are summarised
        from, as score_output gives them (its details): out/<key> the output's
        mouth_metrics.frame_series, pair/<key> its pair_values and edited_values against the
        clip.
    seconds: how long the scoring took.
    """
    report: Dict[str, object]
    distances: np.ndarray
    fan: np.ndarray
    mp_points: np.ndarray
    per_frame: Dict[str, np.ndarray]
    seconds: float

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, report=np.array(json.dumps(self.report)), distances=self.distances, fan=self.fan,
            mp_points=self.mp_points, seconds=np.array(self.seconds),
            **{f"pf_{k}": v for k, v in self.per_frame.items()},
        )

    @classmethod
    def load(cls, path: Path) -> "Reading":
        with np.load(path) as data:
            return cls(
                report=json.loads(str(data["report"])), distances=data["distances"], fan=data["fan"],
                mp_points=data["mp_points"], seconds=float(data["seconds"]),
                per_frame={k[3:]: data[k] for k in data.files if k.startswith("pf_")},
            )


_MP_POINTS = (MEDIAPIPE_MOUTH_CONFIG.INNER_UPPER + MEDIAPIPE_MOUTH_CONFIG.INNER_LOWER
              + (MEDIAPIPE_MOUTH_CONFIG.EYE_OUTER_LEFT, MEDIAPIPE_MOUTH_CONFIG.EYE_OUTER_RIGHT))


def _mp_opening(points_8: np.ndarray) -> np.ndarray:
    """mediapipe_mouth_opening of the 8 kept points, placed back at their mesh indices."""
    full = np.zeros((len(points_8), max(_MP_POINTS) + 1, 2), dtype=np.float32)
    full[:, list(_MP_POINTS)] = points_8
    return mediapipe_mouth_opening(full)


class Reader:
    """Scores versions of one clip with the harness's report and its per-frame values.

    Args:
        clip: the held-out clip; every version is self-driven by its frames.
        scorers: the harness's models, shared by every reading.
        mediapipe: MediaPipe's landmarker, the independent reader of the opening.
    """

    def __init__(self, clip: HeldOutClip, scorers: Scorers, mediapipe: MediaPipeLandmarks):
        self.clip = clip
        self.scorers = scorers
        self.mediapipe = mediapipe
        self.reference: ClipReference = clip_reference(clip, scorers)
        self.truth_fan_opening = mouth_opening(self.reference.fan)
        self.truth_mp_points = mediapipe(clip.frames)[:, list(_MP_POINTS)]
        self.truth_mp_opening = _mp_opening(self.truth_mp_points)
        self.truth_series = self.reference.series
        self.sealed = self.reference.sealed
        self.truth_sharpness = sharpness_energy(clip.frames, self.reference.sharpness_masks)

    def read(self, frames: np.ndarray, audio: np.ndarray) -> Reading:
        """Score a version of the clip (frames and audio of the clip's length).

        Raises:
            RuntimeError: the per-frame values do not reproduce score_output's report.
        """
        start = time.time()
        clip, reference, scorers = self.clip, self.reference, self.scorers
        details: Dict[str, Dict[str, np.ndarray]] = {}
        report = score_output(frames, audio, clip, reference, scorers, self_driven=True, details=details)
        distances = scorers.sync.window_distances(scorers.sync.face_crops(frames), audio).numpy()
        fan = scorers.fan(frames)
        mp_points = self.mediapipe(frames)[:, list(_MP_POINTS)]
        seams = [seam_colour(frames[t:t + 1], clip.frames[t:t + 1], reference.mouth_masks[t:t + 1],
                             reference.lips_masks[t:t + 1], clip.landmarks[t:t + 1]) for t in range(len(frames))]
        values = {k: np.array([s[k] for s in seams], dtype=np.float64) for k in ("de_inside", "de_outside")}
        # One call over the whole clip, batched as score_output batches it (LPIPS per frame
        # depends on its batch on the GPU)
        image = image_quality_per_frame(frames, clip.frames, reference.lips_masks, scorers.lpips)
        values.update({k: np.asarray(image[k], dtype=np.float64) for k in _IMAGE})
        values["lmd"] = lmd(fan, reference.fan).astype(np.float64)
        values["sharpness_energy"], values["sharpness_pixels"] = sharpness_energy(frames, reference.sharpness_masks)
        values["fan_opening"] = mouth_opening(fan).astype(np.float64)
        values["mp_opening"] = _mp_opening(mp_points).astype(np.float64)
        values.update({f"out/{k}": v for k, v in details["series"].items()})
        values.update({f"pair/{k}": v for k, v in details["pairs"].items()})
        reading = Reading(report, distances, fan, mp_points, values, time.time() - start)
        self.check(reading)
        return reading

    def summarise(self, reading: Reading, frames: Optional[np.ndarray] = None,
                  windows: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Every metric of a reading over the given frames and SyncNet windows (all by
        default; a bootstrap resample otherwise), summarised by the harness's functions."""
        if frames is None:
            frames = np.arange(len(reading.fan))
        if windows is None:
            windows = np.arange(len(reading.distances))
        sync = confidence_from_distances(torch.from_numpy(reading.distances[windows]), SYNC_CONFIG.VSHIFT)
        pf = reading.per_frame
        fan = opening_summary(pf["fan_opening"][frames], self.truth_fan_opening[frames], paired=True)
        mp = opening_summary(pf["mp_opening"][frames], self.truth_mp_opening[frames], paired=True)
        out = {
            "sync_c": sync.lse_c, "sync_d": sync.lse_d, "offset": float(sync.offset),
            "opening_ratio": fan["opening_ratio"], "opening_std_ratio": fan["opening_std_ratio"],
            "opening_corr": fan["opening_corr"], "opening_mean": fan["opening_mean"],
            "mp_opening_ratio": mp["opening_ratio"], "mp_opening_std_ratio": mp["opening_std_ratio"],
            "mp_opening_corr": mp["opening_corr"], "mp_opening_mean": mp["opening_mean"],
        }
        for key in _PER_FRAME_MEANS:
            out[key] = float(np.mean(pf[key][frames]))
        # The output's sharpness over the clip's on the same frames, as score.blur_matched
        # divides the whole clip's
        truth_energy, truth_pixels = self.truth_sharpness
        out["sharpness_ratio"] = (pooled_sharpness(pf["sharpness_energy"][frames], pf["sharpness_pixels"][frames])
                                  / pooled_sharpness(truth_energy[frames], truth_pixels[frames]))
        series = {k[len("out/"):]: v for k, v in pf.items() if k.startswith("out/")}
        pairs = {k[len("pair/"):]: v for k, v in pf.items() if k.startswith("pair/")}
        out.update(MM.summarise(series, self.truth_series, pairs, self.sealed, paired=True, frames=frames,
                                windows=windows))
        return out

    def check(self, reading: Reading) -> None:
        """The per-frame values must give score_output's numbers, to float rounding (the
        report averages LPIPS in float32, the summaries in float64).

        Raises:
            RuntimeError: they do not, or the reading has no per-frame values of the mouth's
                other metrics or of the lips' sharpness (a reading cached before they
                existed: score again, --fresh).
        """
        if not any(k.startswith("out/") for k in reading.per_frame):
            raise RuntimeError("The reading has no per-frame values of the mouth's other metrics (mouth_metrics.py): "
                               "it was cached before they existed. Score again with --fresh.")
        if "sharpness_energy" not in reading.per_frame:
            raise RuntimeError("The reading has no per-frame values of the lips' sharpness: it was cached before "
                               "they existed. Score again with --fresh.")
        mine = self.summarise(reading)
        report = reading.report
        theirs = {
            "sync_c": report["sync"]["lse_c"], "sync_d": report["sync"]["lse_d"],
            "offset": report["sync"]["offset"],
            **{k: report["mouth"][k] for k in ("opening_ratio", "opening_std_ratio", "opening_corr", "lmd")},
            "de_inside": report["seam"]["de_inside"], "de_outside": report["seam"]["de_outside"],
            "sharpness_ratio": report["mouth_blur_matched"]["sharpness_ratio"],
            **{k: report["image"][k] for k in _IMAGE},
            **{k: MM.reported(report, k) for k in DETAIL},
        }
        wrong = {k: (mine[k], v) for k, v in theirs.items()
                 if not (mine[k] == v or np.isclose(mine[k], v, rtol=1e-5, atol=1e-7, equal_nan=True))}
        if wrong:
            raise RuntimeError(f"The per-frame values do not reproduce score_output's report: {wrong}. If only "
                               "FAN's values differ, the reading was made by another process on a GPU (MatrixRun): "
                               "score again with --fresh.")


# --------------------------------------------------------------------------- bootstrap

@dataclass(frozen=True)
class Resamples:
    """Moving-block bootstrap resamples: (B, T) frame indices and (B, W) SyncNet window
    indices drawn from the same blocks (window i starts at frame i)."""
    frames: np.ndarray
    windows: np.ndarray


def block_resamples(n_frames: int, n_windows: int, block: int = CFG.BOOTSTRAP_BLOCK_FRAMES,
                    resamples: int = CFG.BOOTSTRAP_RESAMPLES, seed: int = CFG.SEED) -> Resamples:
    """ceil(n / block) blocks of `block` consecutive frames, their starts uniform over the
    clip, concatenated and cut to the clip's length; the windows use the same starts.

    Raises:
        ValueError: the clip is shorter than one block.
    """
    if n_windows < block or n_frames < n_windows:
        raise ValueError(f"{n_frames} frames ({n_windows} windows) cannot hold a block of {block}")
    starts = np.random.default_rng(seed).integers(0, n_frames - block + 1, size=(resamples, math.ceil(n_frames / block)))
    offsets = np.arange(block)
    frames = (starts[..., None] + offsets).reshape(resamples, -1)[:, :n_frames]
    window_starts = np.minimum(starts, n_windows - block)
    windows = (window_starts[..., None] + offsets).reshape(resamples, -1)[:, :n_windows]
    return Resamples(frames, windows)


def bootstrap(reader: Reader, reading: Reading, resamples: Resamples) -> np.ndarray:
    """(B, len(KEYS)) every metric of the reading over each resample."""
    rows = []
    for frames, windows in zip(resamples.frames, resamples.windows):
        values = reader.summarise(reading, frames, windows)
        rows.append([values[k] for k in KEYS])
    return np.asarray(rows, dtype=np.float64)


# --------------------------------------------------------------------------- the changes

@dataclass(frozen=True)
class Change:
    key: str
    label: str
    unit: str
    levels: Tuple[float, ...]
    identity: Optional[float]  # the level that leaves the clip as it is (None: no level does)
    on_frames: bool  # changes the frames (else the audio)


CHANGES: Tuple[Change, ...] = (
    Change("warp", "Lip-opening warp", "factor", CFG.WARP_FACTORS, 1.0, True),
    Change("colour", "Colour shift in the mouth mask", "dE76", CFG.COLOUR_SHIFTS, 0.0, True),
    Change("delay", "Audio delayed", "frames", tuple(float(k) for k in CFG.AUDIO_DELAYS), 0.0, False),
    Change("replace", "Audio replaced by other speech", "fraction", CFG.REPLACED_FRACTIONS, 0.0, False),
    Change("blur", "Gaussian blur in the mouth mask", "sigma px", CFG.BLUR_SIGMAS, 0.0, True),
    Change("jpeg", "JPEG of the whole crop", "quality", tuple(float(q) for q in CFG.JPEG_QUALITIES), None, True),
    Change("freeze", "Mouth frozen", "period", tuple(float(n) for n in CFG.FREEZE_PERIODS), 1.0, True),
    Change("lag", "Mouth lagging", "frames", tuple(float(k) for k in CFG.LAG_FRAMES), 0.0, True),
)
CHANGE_BY_KEY = {c.key: c for c in CHANGES}

# The delays SyncNet's ±VSHIFT search can find
WITHIN_SEARCH = tuple(float(k) for k in CFG.AUDIO_DELAYS if k <= SYNC_CONFIG.VSHIFT)
BEYOND_SEARCH = tuple(float(k) for k in CFG.AUDIO_DELAYS if k > SYNC_CONFIG.VSHIFT)

_MOUTH = ("opening_ratio", "opening_std_ratio", "opening_corr", "lmd")
_SEAM = ("de_inside", "de_outside")
# The output's lips sharpness over the clip's, in the clip's sharpness masks (score.blur_matched)
_SHARPNESS = ("sharpness_ratio",)
_SYNC = ("sync_c", "sync_d", "offset")


def _both(*keys: str) -> Tuple[str, ...]:
    """FAN's readings of the mouth's other metrics and MediaPipe's (mp_)."""
    return keys + tuple("mp_" + k for k in keys)


# The mouth's other metrics (EX-23), grouped as their expectations treat them
_SHAPE_LANDMARKS = _both("width_corr", "width_std_ratio", "aspect_corr", "aspect_std_ratio",
                         "area_ratio", "area_std_ratio", "area_corr", "contour")
_MOTION_LANDMARKS = _both("velocity_std_ratio", "velocity_corr", "lag", "peak_ratio", "closure_recall")
_GEOMETRY = _SHAPE_LANDMARKS + ("bs_corr", "bs_std_ratio") + _MOTION_LANDMARKS
_DETAIL_JUDGED = _GEOMETRY + ("flicker_ratio", "teeth_corr", "teeth_ratio", "cavity_corr", "cavity_ratio",
                              "lip_de", "ssim_mask", "sync_visual")

# Which metrics each change should move and which it should leave flat: EX-21's matrix as
# its ticket states it, then EX-23's expectations for the mouth's other metrics, written
# before their matrix ran. Any other judged metric is free (no expectation); EX-21's own
# metrics are free under the lag.
SHOULD_MOVE: Dict[str, Tuple[str, ...]] = {
    "warp": ("opening_ratio", "opening_std_ratio", "lmd") + _IMAGE
            + _both("aspect_std_ratio", "area_ratio", "area_std_ratio", "contour", "velocity_std_ratio", "peak_ratio")
            + ("bs_std_ratio", "ssim_mask", "sync_visual"),
    "colour": ("de_inside",) + _IMAGE + ("lip_de", "ssim_mask"),
    "delay": ("offset",),
    "replace": ("sync_c", "sync_d"),
    "blur": _IMAGE + ("flicker_ratio", "teeth_ratio", "ssim_mask") + _SHARPNESS,
    "jpeg": _IMAGE + ("ssim_mask",),
    "freeze": ("opening_corr", "opening_std_ratio", "sync_c")
              + _both("width_corr", "aspect_corr", "area_corr", "contour", "velocity_corr", "closure_recall")
              + ("bs_corr", "flicker_ratio", "teeth_corr", "cavity_corr", "sync_visual"),
    "lag": _both("width_corr", "aspect_corr", "area_corr", "contour", "lag", "closure_recall")
           + ("bs_corr", "teeth_corr", "cavity_corr", "sync_visual"),
}
SHOULD_STAY_FLAT: Dict[str, Tuple[str, ...]] = {
    "warp": _SEAM + ("offset",)
            + _both("width_corr", "width_std_ratio", "lag")
            + ("teeth_corr", "teeth_ratio", "cavity_corr", "cavity_ratio", "lip_de") + _SHARPNESS,
    "colour": _MOUTH + _SYNC + ("de_outside",) + _GEOMETRY + ("flicker_ratio", "sync_visual") + _SHARPNESS,
    # Sync-C and Sync-D only at the delays within the search (WITHIN_SEARCH)
    "delay": _MOUTH + _SEAM + _IMAGE + ("sync_c", "sync_d") + _DETAIL_JUDGED + _SHARPNESS,
    "replace": _MOUTH + _SEAM + _IMAGE + _DETAIL_JUDGED + _SHARPNESS,
    "blur": _MOUTH + _SYNC + _SEAM + _GEOMETRY + ("lip_de", "sync_visual"),
    "jpeg": _MOUTH + _SYNC + _GEOMETRY + ("sync_visual",),
    "freeze": _SEAM + ("lip_de",) + _SHARPNESS,
    "lag": _both("width_std_ratio", "aspect_std_ratio", "area_ratio", "area_std_ratio", "velocity_std_ratio",
                 "peak_ratio")
           + ("bs_std_ratio", "teeth_ratio", "cavity_ratio", "lip_de") + _SHARPNESS,
}


def role(change: str, metric: str) -> str:
    """'move', 'flat' or 'free'."""
    if metric in SHOULD_MOVE[change]:
        return "move"
    if metric in SHOULD_STAY_FLAT[change]:
        return "flat"
    return "free"


def flat_levels(change: Change, metric: str) -> Tuple[float, ...]:
    """The levels at which a metric should stay flat under a change."""
    if change.key == "delay" and metric in ("sync_c", "sync_d"):
        return WITHIN_SEARCH
    return change.levels


@dataclass(frozen=True)
class Monotone:
    """Criterion 1: over these levels, in order, the metric moves in this direction."""
    change: str
    metric: str
    levels: Tuple[float, ...]
    direction: int


def _v_shape(change: Change, metric: str, up_to_identity: int) -> List[Monotone]:
    below = tuple(l for l in change.levels if l <= change.identity)
    above = tuple(l for l in change.levels if l >= change.identity)
    return [Monotone(change.key, metric, below, up_to_identity), Monotone(change.key, metric, above, -up_to_identity)]


def monotone_checks() -> List[Monotone]:
    """Criterion 1 of every (change, metric) the tickets expect to move."""
    warp, colour, delay = CHANGE_BY_KEY["warp"], CHANGE_BY_KEY["colour"], CHANGE_BY_KEY["delay"]
    freeze, lag = CHANGE_BY_KEY["freeze"], CHANGE_BY_KEY["lag"]
    checks = [
        Monotone("warp", "opening_ratio", warp.levels, 1),
        Monotone("warp", "opening_std_ratio", warp.levels, 1),
        *_v_shape(warp, "lmd", -1),
        *[c for m in _IMAGE for c in _v_shape(warp, m, _IMAGE_UP[m])],
        Monotone("colour", "de_inside", colour.levels, 1),
        *[Monotone("colour", m, colour.levels, -_IMAGE_UP[m]) for m in _IMAGE],
        Monotone("delay", "offset", WITHIN_SEARCH, -1),
        Monotone("replace", "sync_c", CHANGE_BY_KEY["replace"].levels, -1),
        Monotone("replace", "sync_d", CHANGE_BY_KEY["replace"].levels, 1),
        *[Monotone(k, m, CHANGE_BY_KEY[k].levels, -_IMAGE_UP[m]) for k in ("blur", "jpeg") for m in _IMAGE],
        Monotone("blur", "sharpness_ratio", CHANGE_BY_KEY["blur"].levels, -1),
        Monotone("freeze", "opening_corr", CHANGE_BY_KEY["freeze"].levels, -1),
        Monotone("freeze", "opening_std_ratio", CHANGE_BY_KEY["freeze"].levels, -1),
        Monotone("freeze", "sync_c", CHANGE_BY_KEY["freeze"].levels, -1),
        # The mouth's other metrics (EX-23)
        *[Monotone("warp", m, warp.levels, 1)
          for m in _both("area_ratio", "area_std_ratio", "velocity_std_ratio", "peak_ratio") + ("bs_std_ratio",)],
        *[Monotone("warp", m, warp.levels, -1) for m in _both("aspect_std_ratio")],
        *[c for m in _both("contour") + ("sync_visual",) for c in _v_shape(warp, m, -1)],
        *_v_shape(warp, "ssim_mask", 1),
        Monotone("colour", "lip_de", colour.levels, 1),
        Monotone("colour", "ssim_mask", colour.levels, -1),
        *[Monotone(k, m, CHANGE_BY_KEY[k].levels, -1)
          for k, metrics in (("blur", ("flicker_ratio", "teeth_ratio", "ssim_mask")), ("jpeg", ("ssim_mask",)))
          for m in metrics],
        *[Monotone("freeze", m, freeze.levels, -1)
          for m in _both("width_corr", "aspect_corr", "area_corr", "velocity_corr", "closure_recall")
          + ("bs_corr", "flicker_ratio", "teeth_corr", "cavity_corr")],
        *[Monotone("freeze", m, freeze.levels, 1) for m in _both("contour") + ("sync_visual",)],
        *[Monotone("lag", m, lag.levels, -1)
          for m in _both("width_corr", "aspect_corr", "area_corr", "closure_recall")
          + ("bs_corr", "teeth_corr", "cavity_corr")],
        *[Monotone("lag", m, lag.levels, 1) for m in _both("contour", "lag") + ("sync_visual",)],
    ]
    assert all(c.levels for c in checks) and delay.identity == 0.0
    return checks


def apply_change(change: Change, level: float, clip: HeldOutClip, mouth_masks: np.ndarray,
                 other_speech: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """(frames, audio, realised) of the clip changed by one level; realised holds what the
    change measurably did (the replaced fraction, the colour shift on the pixels)."""
    frames, audio, realised = clip.frames, clip.audio, {}
    if change.key == "warp":
        frames = P.lip_warp(clip.frames, clip.landmarks, mouth_masks, level)
    elif change.key == "colour":
        frames = P.colour_shift(clip.frames, mouth_masks, level)
        realised = realised_colour_shift(frames, clip.frames, mouth_masks)
    elif change.key == "delay":
        audio = P.delay_audio(clip.audio, int(level))
        realised = {"samples": int(level) * P.SAMPLES_PER_FRAME}
    elif change.key == "replace":
        audio, replaced = P.replace_audio(clip.audio, other_speech, level)
        realised = {"fraction_of_frames": float(replaced.mean())}
    elif change.key == "blur":
        frames = P.blur_mouth(clip.frames, mouth_masks, level)
    elif change.key == "jpeg":
        frames = P.jpeg(clip.frames, int(level))
    elif change.key == "freeze":
        frames = P.freeze_mouth(clip.frames, clip.landmarks, mouth_masks, int(level))
    elif change.key == "lag":
        frames = P.lag_mouth(clip.frames, clip.landmarks, mouth_masks, int(level))
    else:
        raise ValueError(f"Unknown change {change.key}")
    return frames, audio, realised


def realised_colour_shift(changed: np.ndarray, original: np.ndarray, masks: np.ndarray) -> Dict[str, float]:
    """The colour shift on the pixels inside the masks: the ΔE76 of the mean L*a*b*
    difference, and the mean of the per-pixel ΔE76."""
    from skimage.color import rgb2lab

    inside = masks > 0.5
    a = rgb2lab(changed[inside][:, None].astype(np.float64) / 255.0)[:, 0]
    b = rgb2lab(original[inside][:, None].astype(np.float64) / 255.0)[:, 0]
    return {
        "delta_e_of_mean": float(np.linalg.norm((a - b).mean(0))),
        "mean_pixel_delta_e": float(np.linalg.norm(a - b, axis=1).mean()),
        "shift_lab": [float(v) for v in (a - b).mean(0)],
    }


def geometric_opening(fan: np.ndarray, mp_points: np.ndarray, landmarks: np.ndarray,
                      mouth_masks: np.ndarray, factor: float) -> Dict[str, float]:
    """The opening ratios a warp by *factor* gives the unchanged frames' own landmarks: FAN's
    (T, 68, 2) and MediaPipe's (T, 8, 2) points moved with the pixels
    (perturbations.warp_points). They are what a landmarker that followed the pixels
    exactly would read on the warped frames, against which FAN's and MediaPipe's actual
    readings are compared."""
    moved_fan, moved_mp = np.empty(fan.shape), np.empty(mp_points.shape)
    for t in range(len(fan)):
        moved = P.warp_points(np.concatenate([fan[t], mp_points[t]]), landmarks[t], mouth_masks[t], factor)
        moved_fan[t], moved_mp[t] = moved[:len(fan[t])], moved[len(fan[t]):]
    return {
        "geometric_opening_ratio": float(mouth_opening(moved_fan).mean() / mouth_opening(fan).mean()),
        "geometric_mp_opening_ratio": float(_mp_opening(moved_mp).mean() / _mp_opening(mp_points).mean()),
    }


# --------------------------------------------------------------------------- noise floor

def noise_floor(reader: Reader, clean: Reading, repeat: Reading, second: Reading,
                resamples: Resamples) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray]]:
    """Each metric's no-change readings and intervals, and the bootstrap arrays.

    Returns:
        (floor, arrays): floor[metric] holds value (the clip scored), repeat_delta (the
        second scoring's difference), second_value and second_delta (the ±1-grey-level
        capture), clean_lo/hi (the clip's own reading over frame resamples), second_lo/hi,
        delta_lo/hi (the capture's paired differences), and half_width, the noise floor.
        arrays holds the (B, len(KEYS)) bootstrap values of clean and second.
    """
    values = reader.summarise(clean)
    repeated = reader.summarise(repeat)
    captured = reader.summarise(second)
    boot_clean = bootstrap(reader, clean, resamples)
    boot_second = bootstrap(reader, second, resamples)
    deltas = diff(boot_second, boot_clean)
    floor = {}
    for j, key in enumerate(KEYS):
        repeat_delta = float(diff(repeated[key], values[key]))
        second_delta = float(diff(captured[key], values[key]))
        lo, hi = interval(deltas[:, j])
        half = max(abs(lo), abs(hi), abs(repeat_delta), abs(second_delta))
        if key in _INTEGER:
            half = max(half, float(CFG.OFFSET_RESOLUTION_FRAMES))
        clean_lo, clean_hi = interval(boot_clean[:, j])
        second_lo, second_hi = interval(boot_second[:, j])
        floor[key] = {
            "value": values[key], "repeat_delta": repeat_delta,
            "second_value": captured[key], "second_delta": second_delta,
            "clean_lo": clean_lo, "clean_hi": clean_hi, "second_lo": second_lo, "second_hi": second_hi,
            "delta_lo": lo, "delta_hi": hi, "half_width": half,
        }
    return floor, {"clean": boot_clean, "second": boot_second}


# --------------------------------------------------------------------------- criteria

@dataclass
class Check:
    criterion: int
    change: str
    metric: str
    passed: bool
    detail: str
    levels: List[float] = field(default_factory=list)
    size: float = float("nan")
    limit: float = float("nan")

    def as_dict(self) -> Dict[str, object]:
        return {"criterion": self.criterion, "change": self.change, "metric": self.metric,
                "passed": self.passed, "levels": self.levels, "size": self.size, "limit": self.limit,
                "detail": self.detail}


def _finite_or_zero(x: float) -> float:
    return x if np.isfinite(x) else 0.0


def check_monotone(spec: Monotone, values: Sequence[float], floor: float) -> Check:
    """Every step in the expected direction, or back by no more than the noise floor, and
    the whole movement beyond the floor. An infinite floor (PSNR, whose unchanged reading
    is infinite) counts as none."""
    tolerance = _finite_or_zero(floor)
    steps = [float(diff(b, a)) * spec.direction for a, b in zip(values[:-1], values[1:])]
    total = float(diff(values[-1], values[0])) * spec.direction
    worst = min(steps)
    passed = worst >= -tolerance and total > tolerance
    return Check(1, spec.change, spec.metric, passed,
                 f"{'up' if spec.direction > 0 else 'down'} over {list(spec.levels)}: "
                 f"values {[round(float(v), 4) for v in values]}, worst step {worst:+.4g}, "
                 f"total {total:+.4g}, floor {tolerance:.4g}",
                 list(spec.levels), worst, tolerance)


def criteria(cells: Dict[Tuple[str, float], Dict[str, float]], clean: Dict[str, float],
             floor: Dict[str, Dict[str, float]]) -> List[Check]:
    """Every check of the ticket's three pass criteria. cells[(change, level)] and clean
    hold each version's metrics and the unchanged clip's."""
    checks: List[Check] = []
    h = {k: floor[k]["half_width"] for k in KEYS}

    for spec in monotone_checks():
        values = [cells[(spec.change, l)][spec.metric] for l in spec.levels]
        checks.append(check_monotone(spec, values, h[spec.metric]))
    for level in BEYOND_SEARCH:
        far = cells[("delay", level)]
        drop = clean["sync_c"] - far["sync_c"]
        checks.append(Check(1, "delay", "sync_c", drop > h["sync_c"],
                            f"falls beyond the ±{SYNC_CONFIG.VSHIFT}-frame search: {clean['sync_c']:.3f} -> "
                            f"{far['sync_c']:.3f} at {level:g} frames", [0.0, level], drop, h["sync_c"]))
        rise = far["sync_d"] - clean["sync_d"]
        checks.append(Check(1, "delay", "sync_d", rise > h["sync_d"],
                            f"rises beyond the search: {clean['sync_d']:.3f} -> {far['sync_d']:.3f}",
                            [0.0, level], rise, h["sync_d"]))

    for level in CHANGE_BY_KEY["warp"].levels:
        cell = cells[("warp", level)]
        error = cell["opening_ratio"] - cell["mp_opening_ratio"]
        checks.append(Check(2, "warp", "opening_ratio", abs(error) <= CFG.OPENING_TOLERANCE,
                            f"factor {level:g}: FAN {cell['opening_ratio']:.3f}, MediaPipe "
                            f"{cell['mp_opening_ratio']:.3f}", [level], error, CFG.OPENING_TOLERANCE))
    for level in CHANGE_BY_KEY["colour"].levels:
        cell = cells[("colour", level)]
        tolerance = max(CFG.SEAM_RELATIVE_TOLERANCE * level, CFG.SEAM_ABSOLUTE_TOLERANCE)
        error = cell["de_inside"] - level
        checks.append(Check(2, "colour", "de_inside", abs(error) <= tolerance,
                            f"shift {level:g}: seam dE inside {cell['de_inside']:.3f}", [level], error, tolerance))
    for level in WITHIN_SEARCH:
        cell = cells[("delay", level)]
        error = cell["offset"] - (-level)
        checks.append(Check(2, "delay", "offset", abs(error) <= CFG.OFFSET_TOLERANCE_FRAMES,
                            f"delay {level:g}: offset {cell['offset']:g}", [level], error, CFG.OFFSET_TOLERANCE_FRAMES))
    # The mouth's other metrics (EX-23): the lag found, and the lips' colour shift
    for level in CHANGE_BY_KEY["lag"].levels:
        cell = cells[("lag", level)]
        for metric in _both("lag"):
            error = cell[metric] - level
            checks.append(Check(2, "lag", metric, abs(error) <= CFG.LAG_TOLERANCE_FRAMES,
                                f"lag {level:g}: {LABELS[metric]} {cell[metric]:g}", [level], error,
                                CFG.LAG_TOLERANCE_FRAMES))
    for level in CHANGE_BY_KEY["colour"].levels:
        cell = cells[("colour", level)]
        tolerance = max(CFG.SEAM_RELATIVE_TOLERANCE * level, CFG.SEAM_ABSOLUTE_TOLERANCE)
        error = cell["lip_de"] - level
        checks.append(Check(2, "colour", "lip_de", abs(error) <= tolerance,
                            f"shift {level:g}: lip dE {cell['lip_de']:.3f}", [level], error, tolerance))

    for change in CHANGES:
        for metric in SHOULD_STAY_FLAT[change.key]:
            levels = flat_levels(change, metric)
            moves = [abs(float(diff(cells[(change.key, l)][metric], clean[metric]))) for l in levels]
            worst = int(np.argmax(moves))
            checks.append(Check(3, change.key, metric, moves[worst] <= h[metric],
                                f"largest movement {moves[worst]:.4g} at {levels[worst]:g} "
                                f"({moves[worst] / h[metric] if h[metric] > 0 else float('inf'):.2f} x the floor {h[metric]:.4g})",
                                [levels[worst]], moves[worst], h[metric]))
    return checks


def verdicts(checks: List[Check]) -> Dict[str, Dict[str, object]]:
    """passes / passes with a stated bias / fails, for each judged metric."""
    out = {}
    for metric in JUDGED:
        mine = [c for c in checks if c.metric == metric]
        failed_12 = [c for c in mine if c.criterion in (1, 2) and not c.passed]
        failed_3 = [c for c in mine if c.criterion == 3 and not c.passed]
        tested_12 = any(c.criterion in (1, 2) for c in mine)
        if failed_12:
            verdict = "fails"
        elif failed_3:
            verdict = "passes with a stated bias"
        else:
            verdict = "passes"
        out[metric] = {
            "verdict": verdict,
            "calibration_tested": tested_12,
            "failures": [c.as_dict() for c in failed_12],
            "biases": [c.as_dict() for c in failed_3],
        }
    return out


def cross_sensitivity(cells: Dict[Tuple[str, float], Dict[str, float]], clean: Dict[str, float],
                      floor: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, Dict[str, object]]]:
    """For every change and judged metric: the largest movement from the unchanged clip
    over the levels (over the flat levels for a metric that should stay flat) divided by the
    metric's noise floor, and the metric's role."""
    out: Dict[str, Dict[str, Dict[str, object]]] = {}
    for change in CHANGES:
        row = {}
        for metric in JUDGED:
            r = role(change.key, metric)
            levels = flat_levels(change, metric) if r == "flat" else change.levels
            moves = [abs(float(diff(cells[(change.key, l)][metric], clean[metric]))) for l in levels]
            h = floor[metric]["half_width"]
            biggest = max(moves)
            ratio = 0.0 if biggest == 0 else (biggest / h if 0 < h < float("inf") else float("inf"))
            row[metric] = {"role": r, "movement": biggest, "level": levels[int(np.argmax(moves))],
                           "floor": h, "ratio": ratio}
        out[change.key] = row
    return out


# --------------------------------------------------------------------------- the run

def _revision() -> Dict[str, object]:
    """The commit the code is from, whether the evaluation code differs from it, and the
    SHA-256 of each evaluation source file, so the numbers can be traced to the code.

    In a trainer job the code is a snapshot without .git: the host's launcher sets
    FLASH_LIPS_RUN_DIR, and the commit comes from the job's run.json, written at launch
    (there, "evaluation_code_changed" says whether the snapshot held uncommitted changes
    anywhere). Elsewhere git says. Raises if neither can tell.
    """
    files = sorted((_REPO_ROOT / "scripts" / "evaluation").rglob("*.py"))
    sha256 = {str(p.relative_to(_REPO_ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in files}
    job = os.environ.get("FLASH_LIPS_RUN_DIR")
    if job:
        meta = json.loads((Path(job) / "run.json").read_text(encoding="utf-8"))
        return {"commit": meta["base_commit"], "evaluation_code_changed": bool(meta["working_tree_changes"]),
                "job": meta["run"], "sha256": sha256}

    def git(*args):
        return subprocess.run(["git", *args], cwd=_REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"),
            "evaluation_code_changed": bool(git("status", "--porcelain", "--", "scripts/evaluation")),
            "sha256": sha256}


def contact_frames(opening: np.ndarray) -> List[int]:
    """Frames at CONTACT_PERCENTILES of the clip's FAN opening: closed, half open, wide open."""
    order = np.argsort(opening, kind="stable")
    return [int(order[int(round(p / 100.0 * (len(order) - 1)))]) for p in CFG.CONTACT_PERCENTILES]


def _crop(frames: np.ndarray) -> np.ndarray:
    (r0, r1), (c0, c1) = CFG.CONTACT_ROWS, CFG.CONTACT_COLUMNS
    return frames[:, r0:r1, c0:c1]


@dataclass
class MatrixRun:
    """Everything the matrix needs, loaded once.

    Args:
        clip: the held-out clip, its full length.
        scorers: the harness's models.
        mediapipe: MediaPipe's landmarker.
        other_speech: other speech of the same speaker, at least as long as the clip's audio.
        other_speech_source: where it came from, for the report.
        validation_frames: the trainer's sync-validation length (training.sync_val_frames).
        out_dir: the report, the arrays and the per-reading cache go here.
        fresh: score every version again instead of reusing cached readings.

    A cached reading holds up only against the reference it was read against, which the
    cache does not keep. On a GPU, FAN's landmarks differ slightly between processes, even
    with cuDNN's benchmark mode held off (DA-04), so Reader.check refuses a reading another
    process made there.
    """
    clip: HeldOutClip
    scorers: Scorers
    mediapipe: MediaPipeLandmarks
    other_speech: np.ndarray
    other_speech_source: Dict[str, object]
    validation_frames: int
    out_dir: Path
    fresh: bool = False

    def _read(self, reader: Reader, name: str, make: Callable[[], Tuple[np.ndarray, np.ndarray]]) -> Reading:
        path = self.out_dir / "readings" / f"{name}.npz"
        if path.is_file() and not self.fresh:
            logger.info(f"{name}: cached reading {path}")
            reading = Reading.load(path)
            reader.check(reading)
            return reading
        frames, audio = make()
        reading = reader.read(frames, audio)
        reading.save(path)
        report = reading.report
        logger.info(f"{name}: {reading.seconds:.0f} s; Sync-C {report['sync']['lse_c']:.3f}, offset "
                    f"{report['sync']['offset']}, opening {report['mouth']['opening_ratio']:.3f}, "
                    f"seam dE {report['seam']['de_inside']:.3f}/{report['seam']['de_outside']:.3f}")
        return reading

    def run(self) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
        """Score the noise floor and the matrix; return the report and the arrays."""
        started = time.time()
        revision = _revision()  # before the hours of scoring, so that a run that cannot record it fails at once
        clip = self.clip
        reader = Reader(clip, self.scorers, self.mediapipe)
        masks = reader.reference.mouth_masks
        logger.info(f"Clip {clip.name}: {len(clip)} frames; reference scored in {time.time() - started:.0f} s")
        n_windows = len(clip) - SYNC_CONFIG.WINDOW_FRAMES
        resamples = block_resamples(len(clip), n_windows)
        arrays: Dict[str, np.ndarray] = {"keys": np.array(KEYS)}

        clean = self._read(reader, "clean", lambda: (clip.frames, clip.audio))
        repeat = self._read(reader, "clean_repeat", lambda: (clip.frames, clip.audio))
        second = self._read(reader, "second_capture", lambda: (P.dither(clip.frames), clip.audio))
        floor, boot = noise_floor(reader, clean, repeat, second, resamples)
        arrays.update({f"noise/full/{k}": v for k, v in boot.items()})

        head = clip.head(self.validation_frames)
        head_reader = Reader(head, self.scorers, self.mediapipe)
        head_resamples = block_resamples(len(head), len(head) - SYNC_CONFIG.WINDOW_FRAMES)
        head_clean = self._read(head_reader, "head_clean", lambda: (head.frames, head.audio))
        head_repeat = self._read(head_reader, "head_clean_repeat", lambda: (head.frames, head.audio))
        head_second = self._read(head_reader, "head_second_capture", lambda: (P.dither(head.frames), head.audio))
        head_floor, head_boot = noise_floor(head_reader, head_clean, head_repeat, head_second, head_resamples)
        arrays.update({f"noise/head/{k}": v for k, v in head_boot.items()})

        picks = contact_frames(reader.truth_fan_opening)
        arrays["contact/frames"] = np.array(picks)
        arrays["contact/clean"] = _crop(clip.frames[picks])
        boot_clean = arrays["noise/full/clean"]
        clean_values = reader.summarise(clean)

        cells: Dict[Tuple[str, float], Dict[str, float]] = {}
        cell_reports = []
        for change in CHANGES:
            for level in change.levels:
                name = f"{change.key}_{level:g}"
                frames, audio, realised = apply_change(change, level, clip, masks, self.other_speech)
                if level == change.identity:
                    if not (np.array_equal(frames, clip.frames) and np.array_equal(audio, clip.audio)):
                        raise RuntimeError(f"{name} should leave the clip as it is, and does not")
                    reading = clean
                else:
                    reading = self._read(reader, name, lambda: (frames, audio))
                values = reader.summarise(reading)
                cells[(change.key, level)] = values
                boot = bootstrap(reader, reading, resamples)
                deltas = diff(boot, boot_clean)
                if change.on_frames:
                    realised = dict(realised)
                    realised["mediapipe_opening_ratio"] = values["mp_opening_ratio"]
                    if change.key == "warp":
                        realised.update(geometric_opening(clean.fan, clean.mp_points, clip.landmarks, masks, level))
                    arrays[f"contact/{name}"] = _crop(frames[picks])
                    arrays[f"contact/{name}/fan"] = reading.fan[picks]
                    arrays[f"contact/{name}/mp"] = reading.mp_points[picks]
                cell_reports.append({
                    "change": change.key, "level": level, "name": name, "realised": realised,
                    "values": values,
                    "interval": {k: interval(boot[:, j]) for j, k in enumerate(KEYS)},
                    "delta": {k: float(diff(values[k], clean_values[k])) for k in KEYS},
                    "delta_interval": {k: interval(deltas[:, j]) for j, k in enumerate(KEYS)},
                    "seconds": reading.seconds if reading is not clean else 0.0,
                    "report": reading.report,
                })
        arrays["contact/clean/fan"] = clean.fan[picks]
        arrays["contact/clean/mp"] = clean.mp_points[picks]

        checks = criteria(cells, clean_values, floor)
        report = {
            "ticket": "EX-21, EX-23",
            "revision": revision,
            "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
            "minutes": (time.time() - started) / 60.0,
            "clip": {"directory": str(clip.directory), "frames": len(clip), "gaps": clip.gaps(),
                     "source_video": str(clip.source_video)},
            "other_speech": self.other_speech_source,
            "settings": {
                "levels": {c.key: list(c.levels) for c in CHANGES},
                "colour_direction_lab": list(CFG.COLOUR_DIRECTION),
                "feather_px": CFG.FEATHER_PX, "warp_core_margin_px": CFG.WARP_CORE_MARGIN_PX,
                "replacement_block_frames": CFG.REPLACEMENT_BLOCK_FRAMES,
                "bootstrap": {"block_frames": CFG.BOOTSTRAP_BLOCK_FRAMES, "resamples": CFG.BOOTSTRAP_RESAMPLES,
                              "interval": list(CFG.INTERVAL), "seed": CFG.SEED},
                "validation_frames": self.validation_frames,
                "tolerances": {"opening": CFG.OPENING_TOLERANCE, "seam_relative": CFG.SEAM_RELATIVE_TOLERANCE,
                               "seam_absolute": CFG.SEAM_ABSOLUTE_TOLERANCE, "offset_frames": CFG.OFFSET_TOLERANCE_FRAMES,
                               "lag_frames": CFG.LAG_TOLERANCE_FRAMES},
                "contact_frames": picks,
            },
            "metrics": {m.key: {"label": m.label, "judged": m.judged, "family": m.family} for m in METRICS},
            "noise_floor": {"full": {"frames": len(clip), "metrics": floor},
                            "head": {"frames": len(head), "metrics": head_floor}},
            "cells": cell_reports,
            "checks": [c.as_dict() for c in checks],
            "cross_sensitivity": cross_sensitivity(cells, clean_values, floor),
            "verdicts": verdicts(checks),
        }
        return report, arrays


def write_outputs(report: Dict[str, object], arrays: Dict[str, np.ndarray], out_dir: Path) -> Dict[str, Path]:
    """matrix.json, arrays.npz and summary.md in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"json": out_dir / "matrix.json", "arrays": out_dir / "arrays.npz", "summary": out_dir / "summary.md"}
    paths["json"].write_text(json.dumps(report, indent=1, default=_json_default), encoding="utf-8")
    np.savez_compressed(paths["arrays"], **arrays)
    paths["summary"].write_text(summary(report), encoding="utf-8")
    return paths


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not JSON serialisable: {type(value)}")


# --------------------------------------------------------------------------- summary

def _f(value: float, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if isinstance(value, float) and math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.{digits}f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


# Columns of one table in the summary: a table per this many metrics
_COLUMNS = 12


def _chunks(keys: Sequence[str]) -> List[List[str]]:
    return [list(keys[i:i + _COLUMNS]) for i in range(0, len(keys), _COLUMNS)]


def summary(report: Dict[str, object]) -> str:
    """The report as Markdown tables: noise floors, the matrix, the checks and the verdicts."""
    out = [f"# {report['ticket']} perturbation matrix: {report['clip']['directory']}", "",
           f"{report['clip']['frames']} frames; commit {report['revision']['commit'][:7]}"
           f"{' (evaluation code changed)' if report['revision']['evaluation_code_changed'] else ''}; "
           f"{report['minutes']:.0f} min; other speech: {report['other_speech']['description']}.", ""]

    out += ["## Noise floor", "",
            "Clean: the clip's own reading and its 95% block-bootstrap interval. Second capture: "
            "the clip with ±1 grey level of noise, its reading and paired interval of the "
            "difference. Floor: the half-width used by criterion 3.", ""]
    rows = []
    for key in KEYS:
        full = report["noise_floor"]["full"]["metrics"][key]
        head = report["noise_floor"]["head"]["metrics"][key]
        rows.append([LABELS[key],
                     f"{_f(full['value'])} [{_f(full['clean_lo'])}, {_f(full['clean_hi'])}]",
                     _f(full["repeat_delta"], 4), _f(full["second_delta"], 4),
                     f"[{_f(full['delta_lo'], 4)}, {_f(full['delta_hi'], 4)}]", _f(full["half_width"], 4),
                     f"{_f(head['value'])} [{_f(head['clean_lo'])}, {_f(head['clean_hi'])}]",
                     _f(head["half_width"], 4)])
    out += [_table(["metric", "clean (full)", "repeat diff", "capture diff", "capture paired 95%",
                    "floor (full)", f"clean (first {report['noise_floor']['head']['frames']})",
                    f"floor (first {report['noise_floor']['head']['frames']})"], rows), ""]

    shown = [k for k in KEYS if k not in ("ssim_mouth", "lpips_mouth", "psnr_mouth")]
    out += ["## The matrix", "", "Each metric's reading at each level (all judged metrics and "
            "MediaPipe's opening ratio; the mouth-box image metrics are in matrix.json).", ""]
    for change in CHANGES:
        cells = [c for c in report["cells"] if c["change"] == change.key]
        out += [f"### {change.label} ({change.unit})", ""]
        for keys in _chunks(shown):
            rows = [[f"{c['level']:g}"] + [_f(c["values"][k]) for k in keys] for c in cells]
            out += [_table(["level"] + [LABELS[k] for k in keys], rows), ""]
        extra = [c for c in cells if c["realised"]]
        if extra:
            out += ["Realised: " + "; ".join(f"{c['level']:g}: " + ", ".join(
                f"{k} {_f(v) if isinstance(v, float) else v}" for k, v in c["realised"].items()) for c in extra), ""]

    out += ["## Checks", ""]
    rows = [[str(c["criterion"]), c["change"], LABELS[c["metric"]], "pass" if c["passed"] else "**FAIL**",
             c["detail"]] for c in report["checks"]]
    out += [_table(["criterion", "change", "metric", "result", "detail"], rows), ""]

    out += ["## Cross-sensitivity", "", "Largest movement over the levels / noise floor; "
            "M = should move, F = should stay flat, - = no expectation.", ""]
    judged = list(report["verdicts"])
    for keys in _chunks(judged):
        rows = []
        for change in CHANGES:
            row = report["cross_sensitivity"][change.key]
            rows.append([change.key] + [
                f"{_f(row[k]['ratio'], 1)} {dict(move='M', flat='F', free='-')[row[k]['role']]}" for k in keys])
        out += [_table(["change"] + [LABELS[k] for k in keys], rows), ""]

    out += ["## Verdicts", ""]
    rows = []
    for key, v in report["verdicts"].items():
        notes = [f"C{c['criterion']} {c['change']}: {c['detail']}" for c in v["failures"]]
        notes += [f"bias under {c['change']}: {c['detail']}" for c in v["biases"]]
        rows.append([LABELS[key], v["verdict"], "<br>".join(notes) or "-"])
    out += [_table(["metric", "verdict", "failures and biases"], rows), ""]
    return "\n".join(out)
