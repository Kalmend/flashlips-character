"""
The core of the harness: scores output frames against a held-out clip, whatever made them
(this repo's editor, the audio-driven pipeline, or another editor).

The output is one 256-px aligned crop per clip frame, in clip order, edited from that
frame. Two modes:

- self-driven: the output was driven by the clip's own mouth or audio, so the clip's
  frames are the ground truth. Every metric applies.
- cross-driven: the output was driven by other audio (or another clip's mouth). Sync is
  scored against the driving audio; the mouth is compared with the driving frames when
  they exist (paired), else with the clip's own opening statistics; the seam is compared
  with the clip frames that were edited. Image quality needs a ground truth: left out.

The mouth opening is read three ways (EX-21 checked FAN's reading on known changes of the
clip: docs/tickets/experiments/tickets/EX-21-do-the-metrics-measure-what-they-claim):

- `mouth`: FAN against the target, the headline, comparable with every earlier report.
- `mouth_blur_matched`: FAN against the target blurred to the output's mouth sharpness
  (EX-21's proposal (a)). FAN reads a blurred mouth as a closing one (opening ratio 0.96 at
  a Gaussian blur of σ 2 px inside the mouth mask, 0.81 at 4 px), so a soft output reads
  muted for its softness alone; against a target as soft as the output that part cancels.
  The output's equivalent blur is measured in the lips against the clip it edits, whose
  frames it is made from (BLUR_MATCH_CONFIG), and is reported with the numbers.
- `mouth_mediapipe`: MediaPipe FaceLandmarker's reading of the same measure (EX-21's
  proposal (b)), flat under blur up to σ 2 px. It is secondary: the editor's expression
  input, the blendshapes, is MediaPipe's reading of the driver, so MediaPipe judging the
  output is not independent of what the model was given (a misreading shared by both
  cancels); and MediaPipe fits a whole-face mesh, so it may read the edited frame's jaw
  into the mouth.

Cross-driven, the FAN and MediaPipe blocks also hold opening_corr_edited: the correlation
of the output's opening with the edited frame's own, which rises when the mouth comes from
what the mask leaves of the edited frame rather than from the driver. It separates the two
only when the edited frame and its driver are different moments; with driving frames,
opening_corr_driver_edited (the driver's opening against the edited frame's) shows whether
they are.

Beyond the opening, the mouth's shape, motion and appearance and SyncNet's view of it
(mouth_metrics.py; EX-23) fill the blocks mouth_shape, mouth_shape_mediapipe,
mouth_blendshapes, mouth_motion, mouth_motion_mediapipe, mouth_appearance and sync_visual,
cross-driven with the same readings against the edited frame.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from ..data.crop import DEFAULT_FACE_SCALE
from ..models.editor_mask import LANDMARK_EDITOR_MASK, EditorMask
from .clip import HeldOutClip
from .config import MOUTH_DETAIL_CONFIG
from .landmarks import FanLandmarks, MediaPipeLandmarks, face_landmarker_path
from .media import read_audio, read_video
from .metrics import (BlurCalibration, Lpips, blur_calibration, eye_corner_distance, full_blur_region, image_quality,
                      lmd, masks_of, mediapipe_mouth_opening, mouth_opening, mouth_sharpness, opening_summary,
                      seam_colour)
from .mouth_metrics import (LANDMARKERS, edited_values, frame_series, kept_blendshapes, openings, pair_values,
                            report_blocks, sealed_below, summarise)
from .perturbations import blur_mouth
from .syncnet import SyncNetScorer, SyncScore

logger = logging.getLogger(__name__)


class Scorers:
    """The evaluation models, loaded on first use and shared between calls.

    Args:
        face_landmarker: MediaPipe's face_landmarker.task (default: preprocessing's,
            landmarks.face_landmarker_path); checked here, before anything is scored.

    Raises:
        FileNotFoundError: MediaPipe's model file does not exist.
    """

    def __init__(self, device: Optional[torch.device] = None, sync_codec_round_trip: bool = True,
                 face_landmarker: Optional[Path] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sync_codec_round_trip = sync_codec_round_trip
        self.face_landmarker = face_landmarker_path(face_landmarker)
        self._sync: Optional[SyncNetScorer] = None
        self._fan: Optional[FanLandmarks] = None
        self._mediapipe: Optional[MediaPipeLandmarks] = None
        self._lpips: Optional[Lpips] = None

    @property
    def sync(self) -> SyncNetScorer:
        if self._sync is None:
            self._sync = SyncNetScorer(self.device, codec_round_trip=self.sync_codec_round_trip)
        return self._sync

    @property
    def fan(self) -> FanLandmarks:
        if self._fan is None:
            self._fan = FanLandmarks(self.device)
        return self._fan

    @property
    def mediapipe(self) -> MediaPipeLandmarks:
        if self._mediapipe is None:
            self._mediapipe = MediaPipeLandmarks(self.face_landmarker)
        return self._mediapipe

    @property
    def lpips(self) -> Lpips:
        if self._lpips is None:
            self._lpips = Lpips(self.device)
        return self._lpips


@dataclass
class MouthTarget:
    """Frames an output's mouth is compared with, and their readings.

    frames: (T, H, W, 3) RGB uint8.
    mouth_masks: (T, H, W) the landmark mouth masks of these frames
        (MaskGenerator.create_mouth_mask), where a blur-matched target is blurred.
    fan: (T, 68, 2) FAN landmarks.
    mediapipe: (T, 478, 2) MediaPipe FaceLandmarker landmarks.
    visual: (T - 5, 1024) SyncNet's visual embedding of each 5-frame window of the frames'
        own face track (SyncNetScorer.visual_features).
    series: the per-frame readings the mouth's other metrics compare
        (mouth_metrics.frame_series).
    """
    frames: np.ndarray
    mouth_masks: np.ndarray
    fan: np.ndarray
    mediapipe: np.ndarray
    visual: np.ndarray
    series: Dict[str, np.ndarray]


def mouth_target(frames: np.ndarray, landmarks_106: np.ndarray, scorers: Scorers,
                 sealed: Dict[str, float], face_scale: float = DEFAULT_FACE_SCALE) -> MouthTarget:
    """The MouthTarget of driving frames, with their (T, 106, 2) InsightFace landmarks.
    sealed: the edited clip's closure thresholds (ClipReference.sealed), which gate the
    driver's teeth and cavity as they gate the output's. face_scale: the frames' crop's
    (data/crop.py), which the mouth masks follow.

    Raises:
        ValueError: FAN, MediaPipe or SyncNet's face tracking finds no face in some frames,
            or sealed holds no MediaPipe threshold.
    """
    mouth, _ = masks_of(landmarks_106, frames.shape[1:3], face_scale=face_scale)
    fan, mediapipe = scorers.fan(frames), scorers.mediapipe.read(frames)
    series = frame_series(frames, fan, mediapipe.points, mediapipe.select(MOUTH_DETAIL_CONFIG.BLENDSHAPES), mouth,
                          sealed)
    return MouthTarget(frames, mouth, fan, mediapipe.points, scorers.sync.visual_features(frames), series)


@dataclass
class ClipReference:
    """What the scorer needs of a clip, computed once per clip.

    fan: (T, 68, 2) FAN landmarks of the clip frames.
    mediapipe: (T, 478, 2) MediaPipe FaceLandmarker landmarks of the clip frames.
    mouth_masks, lips_masks: (T, H, W) the landmark mouth masks and the tight lips masks of
        the clip frames (MaskGenerator).
    editor_masks: (T, H, W) the input mask of the scored editor in each clip frame, the
        region it generates (EditorMask.mask): the seam is its edge.
    sharpness_masks: (T, H, W) bool, where the mouth's sharpness is measured: the lips
        masks' pixels that the calibration's blur reaches in full (metrics.full_blur_region
        of the mouth masks; BLUR_MATCH_CONFIG says why the lips).
    blur: the clip's mouth sharpness under blur, which places an output's sharpness.
    sync: the clip's own Sync scores (its frames with its audio): the ground-truth row.
    visual: (T - 5, 1024) SyncNet's visual embedding of each 5-frame window of the clip.
    series: the clip's per-frame readings for the mouth's other metrics
        (mouth_metrics.frame_series).
    sealed: the opening under which lips count as sealed, by series prefix of each
        landmarker (mouth_metrics.sealed_below), set on the clip: the closures' threshold,
        and MediaPipe's gates the teeth and the cavity of every set of frames scored
        against the clip.
    """
    fan: np.ndarray
    mediapipe: np.ndarray
    mouth_masks: np.ndarray
    editor_masks: np.ndarray
    lips_masks: np.ndarray
    sharpness_masks: np.ndarray
    blur: BlurCalibration
    sync: SyncScore
    visual: np.ndarray
    series: Dict[str, np.ndarray]
    sealed: Dict[str, float]

    @property
    def opening(self) -> np.ndarray:
        return mouth_opening(self.fan)

    @property
    def mediapipe_opening(self) -> np.ndarray:
        return mediapipe_mouth_opening(self.mediapipe)

    def target(self, clip: HeldOutClip) -> MouthTarget:
        """The clip's own frames as a MouthTarget."""
        return MouthTarget(clip.frames, self.mouth_masks, self.fan, self.mediapipe, self.visual, self.series)


def clip_reference(clip: HeldOutClip, scorers: Scorers,
                   editor_mask: EditorMask = LANDMARK_EDITOR_MASK) -> ClipReference:
    """editor_mask: the input mask of the editor whose output is scored
    (editor_mask_of(editor)): the seam is the edge of that mask. The blur matching takes
    the frames' landmark mouth masks whichever it is, so that its readings compare across
    editors.

    Raises:
        ValueError: FAN or MediaPipe finds no face in some clip frames, or the clip's
            mouth sharpness cannot be calibrated (metrics.blur_calibration).
    """
    mouth, lips = masks_of(clip.landmarks, clip.frames.shape[1:3], face_scale=clip.crop.face_scale)
    editor_masks, _ = masks_of(clip.landmarks, clip.frames.shape[1:3], editor_mask, face_scale=clip.crop.face_scale)
    sharpness_masks = (lips > 0.5) & full_blur_region(mouth)
    fan, mediapipe = scorers.fan(clip.frames), scorers.mediapipe.read(clip.frames)
    sealed = sealed_below(openings(fan, mediapipe.points))
    series = frame_series(clip.frames, fan, mediapipe.points, mediapipe.select(MOUTH_DETAIL_CONFIG.BLENDSHAPES), mouth,
                          sealed)
    crops = scorers.sync.face_crops(clip.frames)
    return ClipReference(
        fan=fan,
        mediapipe=mediapipe.points,
        mouth_masks=mouth,
        editor_masks=editor_masks,
        lips_masks=lips,
        sharpness_masks=sharpness_masks,
        blur=blur_calibration(clip.frames, mouth, sharpness_masks),
        sync=scorers.sync.score_crops(crops, clip.audio),
        visual=scorers.sync.lip_features(crops),
        series=series,
        sealed=sealed,
    )


def ground_truth_report(clip: HeldOutClip, reference: ClipReference) -> Dict[str, object]:
    """The clip's own numbers: the bar a self-driven output is compared with, the
    calibration that places an output's mouth sharpness, and the face's scale in the crop
    (FAN's outer-eye-corner distance in pixels, which tells clips cropped at different
    scales apart)."""
    opening, mp_opening = reference.opening, reference.mediapipe_opening
    eyes = eye_corner_distance(reference.fan)
    return {
        "frames": len(clip),
        "gaps": len(clip.gaps()),
        "sync": reference.sync.as_dict(),
        "mouth": {"opening_mean": float(opening.mean()), "opening_std": float(opening.std())},
        "mouth_mediapipe": {"opening_mean": float(mp_opening.mean()), "opening_std": float(mp_opening.std())},
        "face_scale": {
            "eye_corner_distance_median": float(np.median(eyes)),
            "eye_corner_distance_p5": float(np.percentile(eyes, 5)),
            "eye_corner_distance_p95": float(np.percentile(eyes, 95)),
        },
        "blur_calibration": {
            "sharpness": reference.blur.sharpness,
            "sigmas": list(reference.blur.sigmas),
            "sharpness_ratios": list(reference.blur.ratios),
        },
        "mouth_detail": mouth_detail_report(reference),
    }


def mouth_detail_report(reference: ClipReference) -> Dict[str, object]:
    """The clip's own readings behind the mouth's other metrics: where lips count as sealed,
    the blendshapes it barely moves, and the means of its teeth, cavity (0 on its sealed
    frames), lip colour and flicker."""
    series = reference.series
    kept = set(kept_blendshapes(series["blendshapes"]).tolist())
    readers = {"fan_": "fan", "mp_": "mediapipe"}
    return {
        "closure_threshold": {readers[prefix]: reference.sealed[prefix] for prefix, *_ in LANDMARKERS},
        "closure_frames": {readers[prefix]: int(np.sum(series[prefix + "opening"] < reference.sealed[prefix]))
                           for prefix, *_ in LANDMARKERS},
        "blendshapes_left_out": [n for i, n in enumerate(MOUTH_DETAIL_CONFIG.BLENDSHAPES) if i not in kept],
        "teeth_mean": float(series["teeth"].mean()),
        "cavity_mean": float(series["cavity"].mean()),
        "lip_lab_mean": [float(v) for v in series["lip_lab"].mean(0)],
        "flicker_mean": float(np.nanmean(series["flicker"])),
    }


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def _edited(opening: np.ndarray, edited: np.ndarray, driver: Optional[np.ndarray]) -> Dict[str, float]:
    """A cross-driven output's opening against the edited frames' own, and, with driving
    frames, the driver's opening against the edited frames' (near 0 when the two are
    different moments)."""
    out = {"opening_corr_edited": _correlation(opening, edited)}
    if driver is not None:
        out["opening_corr_driver_edited"] = _correlation(driver, edited)
    return out


def blur_matched(output: np.ndarray, fan: np.ndarray, target: MouthTarget, paired: bool,
                 reference: ClipReference, scorers: Scorers) -> Dict[str, object]:
    """FAN's mouth opening of an output against its target blurred to the output's mouth
    sharpness.

    The sharpness is the output's against the clip's own frames (the frames it edits), in
    the clip's sharpness masks, placed on the clip's BlurCalibration; the target is blurred
    in its own mouth masks (perturbations.blur_mouth). Beyond the calibration's largest
    level there is no blur to match: blur_sigma is None, softer_than_sigma names that level
    and the opening numbers are left out.

    Args:
        fan: (T, 68, 2) FAN landmarks of the output.
        target: what the output's mouth is compared with.
        paired: compare frame by frame (opening_corr and LMD too), else the statistics.
    """
    ratio = mouth_sharpness(output, reference.sharpness_masks) / reference.blur.sharpness
    sigma = reference.blur.sigma(ratio)
    out: Dict[str, object] = {"sharpness_ratio": ratio, "blur_sigma": sigma}
    if sigma is None:
        out["softer_than_sigma"] = reference.blur.sigmas[-1]
        logger.warning(
            f"The output's mouth is {ratio:.3f} times as sharp as the clip's, softer than the clip "
            f"blurred by {reference.blur.sigmas[-1]:g} px (ratio {reference.blur.ratios[-1]:.3f}), the "
            "calibration's largest level: no blur-matched numbers"
        )
        return out
    blurred = target.fan if sigma == 0.0 else scorers.fan(blur_mouth(target.frames, target.mouth_masks, sigma))
    out.update(opening_summary(mouth_opening(fan), mouth_opening(blurred), paired=paired))
    if paired:
        out["lmd"] = float(lmd(fan, blurred).mean())
    return out


def score_output(
    output: np.ndarray,
    audio: np.ndarray,
    clip: HeldOutClip,
    reference: ClipReference,
    scorers: Scorers,
    self_driven: bool,
    driver: Optional[MouthTarget] = None,
    details: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> Dict[str, object]:
    """Every metric of one output.

    Args:
        output: (T, H, W, 3) RGB uint8, one edited frame per clip frame.
        audio: the driving audio, mono int16 at 16 kHz, 640 samples per frame.
        clip: the held-out clip whose frames were edited.
        reference: clip_reference(clip).
        self_driven: the output was driven by the clip's own mouth or audio.
        driver: cross-driven by another video's mouth (or the clip's own at other
            moments): those frames, one per clip frame (mouth_target), for the paired
            mouth metrics.
        details: given, it receives the per-frame values the mouth's other metrics are
            summarised from: "series" (the output's mouth_metrics.frame_series) and
            "pairs" (its pair_values against the target and edited_values against the clip).

    Raises:
        ValueError: the output does not match the clip frame for frame, or a metric
            cannot be computed (no face found by FAN or MediaPipe, empty seam band).
    """
    if output.shape != clip.frames.shape:
        raise ValueError(
            f"The output has frames {output.shape}, the clip {clip.frames.shape}: one edited "
            "frame per clip frame, same size"
        )
    if self_driven and driver is not None:
        raise ValueError("A self-driven output follows the clip's own mouth: no driver frames")

    crops = scorers.sync.face_crops(output)
    report: Dict[str, object] = {
        "mode": "self" if self_driven else "cross",
        "frames": len(output),
        "sync": scorers.sync.score_crops(crops, audio).as_dict(),
    }

    fan = scorers.fan(output)
    mp_reading = scorers.mediapipe.read(output)
    opening = mouth_opening(fan)
    mp_opening = mediapipe_mouth_opening(mp_reading.points)
    target = reference.target(clip) if self_driven else driver
    paired = target is not None
    if target is None:
        target = reference.target(clip)
    target_opening = mouth_opening(target.fan)
    target_mp_opening = mediapipe_mouth_opening(target.mediapipe)

    mouth = opening_summary(opening, target_opening, paired=paired)
    if paired:
        mouth["lmd"] = float(lmd(fan, target.fan).mean())
    mediapipe = opening_summary(mp_opening, target_mp_opening, paired=paired)
    if not self_driven:
        mouth.update(_edited(opening, reference.opening, target_opening if paired else None))
        mediapipe.update(_edited(mp_opening, reference.mediapipe_opening, target_mp_opening if paired else None))
    report["mouth"] = mouth
    report["mouth_blur_matched"] = blur_matched(output, fan, target, paired, reference, scorers)
    report["mouth_mediapipe"] = mediapipe
    report.update(_mouth_detail(output, fan, mp_reading.points, mp_reading.select(MOUTH_DETAIL_CONFIG.BLENDSHAPES),
                                scorers.sync.lip_features(crops), clip, reference, target, paired, self_driven,
                                driver, details))

    report["seam"] = seam_colour(output, clip.frames, reference.editor_masks, reference.lips_masks, clip.landmarks)
    if self_driven:
        report["image"] = image_quality(output, clip.frames, reference.lips_masks, scorers.lpips)
    return report


def _mouth_detail(output: np.ndarray, fan: np.ndarray, mediapipe: np.ndarray, blendshapes: np.ndarray,
                  visual: np.ndarray, clip: HeldOutClip, reference: ClipReference, target: MouthTarget,
                  paired: bool, self_driven: bool, driver: Optional[MouthTarget],
                  details: Optional[Dict[str, Dict[str, np.ndarray]]]) -> Dict[str, Dict[str, object]]:
    """The blocks of the mouth's other metrics (mouth_metrics.py): the output against its
    target, and cross-driven against the edited frame (and the driver against it)."""
    series = frame_series(output, fan, mediapipe, blendshapes, reference.mouth_masks, reference.sealed)
    pairs = edited_values(output, series, clip.frames, reference.series, reference.mouth_masks, self_driven)
    if paired:
        pairs.update(pair_values(fan, mediapipe, visual, target.fan, target.mediapipe, target.visual))
    values = summarise(series, target.series, pairs, reference.sealed, paired)
    edited = driver_edited = None
    if not self_driven:
        against_clip = {**pairs, **pair_values(fan, mediapipe, visual, reference.fan, reference.mediapipe,
                                               reference.visual)}
        edited = summarise(series, reference.series, against_clip, reference.sealed, paired=True)
        if driver is not None:
            driver_pairs = edited_values(driver.frames, driver.series, clip.frames, reference.series,
                                         reference.mouth_masks, self_driven=False)
            driver_pairs.update(pair_values(driver.fan, driver.mediapipe, driver.visual, reference.fan,
                                            reference.mediapipe, reference.visual))
            driver_edited = summarise(driver.series, reference.series, driver_pairs, reference.sealed, paired=True)
    if details is not None:
        details.update(series=series, pairs=pairs)
    return report_blocks(values, series, target.series, pairs, reference.sealed, paired, edited, driver_edited)


def score_video_file(
    video: Path,
    clip: HeldOutClip,
    reference: ClipReference,
    scorers: Scorers,
    self_driven: bool,
    driving_audio: Optional[Path] = None,
    driver: Optional[MouthTarget] = None,
) -> Dict[str, object]:
    """score_output of a video file of aligned crops. Its own audio track is the driving
    audio unless driving_audio names another file.

    Raises:
        ValueError: the video is not at 25 fps, or has no audio and none is given.
    """
    frames, fps = read_video(video)
    if abs(fps - 25.0) > 1e-3:
        raise ValueError(f"{video} runs at {fps} fps; the evaluation needs 25 fps")
    audio = read_audio(driving_audio if driving_audio is not None else video)
    report = score_output(frames, audio, clip, reference, scorers, self_driven, driver)
    report["video"] = str(video)
    return report
