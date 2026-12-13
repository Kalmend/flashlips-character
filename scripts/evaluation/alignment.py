"""
EX-24: where the face sits in the aligned crop, against the mouth's opening, and crops
aligned without the mouth (docs/tickets/experiments/tickets/EX-24-an-alignment-that-ignores-the-mouth).

Preprocessing fits each frame's crop on InsightFace's five detector points, two of them the
mouth corners (preprocessing/face_extraction.py), so the face's scale in the crop can follow
the mouth's opening. Here:

- realignment: each frame's similarity transform (least squares, no reflection) that puts
  its stable points (LEAK_CONFIG.STABLE_POINTS: the eye corners and the top of the nose
  bridge) on fixed positions, their mean over the trained character's training frames
  (training_target). The saved 106-point landmarks were moved into the crop by the
  transform that cut it, so the re-alignment of a stored crop is exact, and warping the
  crop with it is exact but for a second interpolation. Preprocessing's stable_points
  alignment (face_extraction.FaceExtractor) cuts crops this way from the source frames, onto
  the positions `target` prints.
- coupling (Step 1.1-1.2): the re-alignment's four parameters (scale, rotation, the shift of
  the crop's centre) and each stable point after it, against the frame's jawOpen and lip
  gap, from the saved landmarks and blendshapes alone; and jawOpen of held-out frames
  predicted from the parameters.
- The edited frames of Step 2's arms: aligned_clip (arm 1), other_alignment_clip (arm 2),
  resampled_clip (arm 3).
- recut (Step 1.3 and arm 4): every stored frame cut again from its source video, which
  gives what preprocessing does not keep (the five points, the transform, the fit's
  residuals), and crops cut with the transform smoothed over time by a causal exponential
  moving average of its parameters (LEAK_CONFIG.SMOOTHING_ALPHA).
- placement (EX-29): the placement of a crop (data/crop.py) of the character's alignment,
  at a size and a face scale, fitted on its training frames' landmarks: the face's outline
  centred on average, and the chin at its lowest a margin above the crop's last row. The
  crop's fit is a similarity onto the placed template, so a frame's landmarks in the new
  crop are its saved landmarks moved by the similarity between the two placements: the
  fit needs no frame cut again (exact for the stable_points least squares; for the
  five_points least-median fit, up to its solver).

    # Step 1.1-1.2 (CPU, seconds)
    python -m flash_lips.scripts.evaluation.alignment coupling --train data/characters/obama_bench_train \\
        --clips data/characters/obama_bench_test data/characters/obama_bench_select --out <dir>/coupling.json
    # The stable_points alignment's fixed positions (data/config.py, STABLE_LANDMARKS_NORMALIZED)
    python -m flash_lips.scripts.evaluation.alignment target --train data/characters/obama_bench_train
    # The placement of a 256 px crop with the face at 0.8 of its size in the default crop,
    # the chin at its lowest 10 rows above the crop's last row (prepare_character's flags)
    python -m flash_lips.scripts.evaluation.alignment placement --train data/characters/obama_bench_train_stable \\
        --crop-size 256 --face-scale 0.8 --chin-margin 10
    # Step 1.3 (InsightFace on every frame; a GPU when one is visible)
    python -m flash_lips.scripts.evaluation.alignment transforms --train data/characters/obama_bench_train \\
        --clip data/characters/obama_bench_test --video <Obama_test.mp4> --out-dir <dir>
"""

import argparse
import dataclasses
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from ..data.character_metadata import source_videos
from ..data.config import CONFIG as PIPELINE_CONFIG
from ..data.config import FILES
from ..data.crop import Crop, Placement, character_crop
from ..utils.geometry import similarity_matrix
from .clip import HeldOutClip
from .config import LEAK_CONFIG
from .crop_margin import inner_lip_gap
from .gain import blendshape_names

logger = logging.getLogger(__name__)

JAW_OPEN = "jawOpen"
# The re-alignment's parameters, in the order parameters() returns them
PARAMETERS = ("scale", "angle", "shift_x", "shift_y")
# The five detector points, in InsightFace's order (face_extraction.CANONICAL_LANDMARKS_5_NORMALIZED)
FIVE_POINTS = ("left_eye", "right_eye", "nose_tip", "left_mouth_corner", "right_mouth_corner")


# --------------------------------------------------------------------------- transforms

def _homogeneous(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    bottom = np.zeros(m.shape[:-2] + (1, 3))
    bottom[..., 0, 2] = 1.0
    return np.concatenate([m, bottom], axis=-2)


def invert(m: np.ndarray) -> np.ndarray:
    """(..., 2, 3) the inverse of (..., 2, 3) affine transforms."""
    return np.linalg.inv(_homogeneous(m))[..., :2, :]


def compose(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """(..., 2, 3) the transform that applies `inner`, then `outer`."""
    return (_homogeneous(outer) @ _homogeneous(inner))[..., :2, :]


def apply(m: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(T, N, 2) each frame's points moved by its (T, 2, 3) transform."""
    m = np.asarray(m, dtype=np.float64)
    return np.einsum("tij,tnj->tni", m[:, :, :2], np.asarray(points, dtype=np.float64)) + m[:, None, :, 2]


def warp(frames: np.ndarray, m: np.ndarray) -> np.ndarray:
    """(T, H, W, 3) each frame warped by its (T, 2, 3) transform (crop pixels to crop
    pixels), as preprocessing warps a crop: bilinear, the border replicated."""
    height, width = frames.shape[1:3]
    return np.stack([
        cv2.warpAffine(frame, np.asarray(t, dtype=np.float64), (width, height),
                       flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        for frame, t in zip(frames, m)
    ])


def realignment(landmarks: np.ndarray, target: np.ndarray,
                points: Sequence[int] = LEAK_CONFIG.STABLE_POINTS) -> np.ndarray:
    """(T, 2, 3) each frame's similarity transform that puts its points on the target.

    Args:
        landmarks: (T, 106, 2) landmarks in crop pixels.
        target: (len(points), 2) where the points go (training_target).
        points: the 106-point indices fitted on.
    """
    return similarity_matrix(np.asarray(landmarks, dtype=np.float64)[:, list(points)], target)


def crop_centre(crop_size: int) -> np.ndarray:
    """The centre of a square crop, in pixel coordinates (pixel centres at integers)."""
    return np.full(2, (crop_size - 1) / 2.0)


def parameters(m: np.ndarray, crop_size: int) -> Dict[str, np.ndarray]:
    """The four parameters of (T, 2, 3) similarity transforms: scale (the factor the face
    is drawn larger by), angle (the rotation in degrees, clockwise on the image as y grows
    downwards) and shift_x, shift_y (where the crop's centre moves to, in pixels)."""
    m = np.asarray(m, dtype=np.float64)
    centre = crop_centre(crop_size)
    moved = apply(m, np.broadcast_to(centre, (len(m), 1, 2)))[:, 0]
    return {
        "scale": np.sqrt(np.abs(np.linalg.det(m[:, :, :2]))),
        "angle": np.degrees(np.arctan2(m[:, 1, 0], m[:, 0, 0])),
        "shift_x": moved[:, 0] - centre[0],
        "shift_y": moved[:, 1] - centre[1],
    }


def parameter_matrix(m: np.ndarray, crop_size: int) -> np.ndarray:
    """(T, 4) parameters() as columns, in PARAMETERS order."""
    values = parameters(m, crop_size)
    return np.stack([values[name] for name in PARAMETERS], axis=1)


# --------------------------------------------------------------------------- a character's saved frames

@dataclass
class SavedFrames:
    """What preprocessing saved of some of a character's frames, in frame order.

    stems: (T,) frame numbers (file stems in frames/, rows of the landmark arrays).
    landmarks: (T, 106, 2) InsightFace landmarks in crop pixels.
    jaw_open: (T,) MediaPipe's jawOpen blendshape.
    crop_size: the crops' size in pixels.
    """
    directory: Path
    stems: np.ndarray
    landmarks: np.ndarray
    jaw_open: np.ndarray
    crop_size: int

    @property
    def lip_gap(self) -> np.ndarray:
        return lip_gap(self.landmarks)


def split_stems(directory: Path, split: str) -> np.ndarray:
    """The frame numbers of a Stage 1 split (stage1/splits/<split>.txt).

    Raises:
        FileNotFoundError: the split file is missing.
    """
    path = Path(directory) / FILES.STAGE1_DIR / FILES.SPLITS_DIR / f"{split}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Split not found: {path}. Prepare the character first.")
    return np.array(sorted(int(line) for line in path.read_text().split()))


def frame_stems(directory: Path) -> np.ndarray:
    """The frame numbers of every frame in frames/.

    Raises:
        FileNotFoundError: no frames.
    """
    stems = np.array(sorted(int(p.stem) for p in (Path(directory) / FILES.FRAMES_DIR).glob("*.png")))
    if len(stems) == 0:
        raise FileNotFoundError(f"No frames in {Path(directory) / FILES.FRAMES_DIR}")
    return stems


def saved_frames(directory: Path, stems: Optional[np.ndarray] = None) -> SavedFrames:
    """The saved landmarks and jawOpen of a character's frames (default: every frame in
    frames/).

    Raises:
        FileNotFoundError: the landmarks, blendshapes or their names are missing.
        ValueError: a frame beyond the landmarks' or blendshapes' rows; no jawOpen column.
    """
    directory = Path(directory)
    stems = frame_stems(directory) if stems is None else np.asarray(stems)
    landmarks_dir = directory / FILES.LANDMARKS_DIR
    path = landmarks_dir / FILES.LANDMARKS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Landmarks not found: {path}. Prepare the character first.")
    blendshapes_path = landmarks_dir / "blendshapes.npy"
    if not blendshapes_path.is_file():
        raise FileNotFoundError(
            f"Blendshapes not found: {blendshapes_path}. Run: python -m "
            f"flash_lips.scripts.preprocessing.extract_blendshapes --name {directory.name}"
        )
    names = blendshape_names(directory)
    if JAW_OPEN not in names:
        raise ValueError(f"{directory}: no {JAW_OPEN} among the blendshapes {names}")
    landmarks, blendshapes = np.load(path), np.load(blendshapes_path)
    if stems.max() >= min(len(landmarks), len(blendshapes)):
        raise ValueError(f"{directory}: frames up to {stems.max()}, but {len(landmarks)} landmark rows and "
                         f"{len(blendshapes)} blendshape rows")
    with Image.open(directory / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(int(frame_stems(directory)[0]))) as f:
        crop_size = f.size[1]
    return SavedFrames(directory, stems, landmarks[stems].astype(np.float64),
                       blendshapes[stems, names.index(JAW_OPEN)].astype(np.float64), crop_size)


def training_target(character_dir: Path, points: Sequence[int] = LEAK_CONFIG.STABLE_POINTS) -> np.ndarray:
    """(len(points), 2) the points' mean position over the character's training split: where
    the alignment without the mouth puts them, so that the face sits where it sits now on
    average and the fixed region keeps its place.

    Raises:
        FileNotFoundError: the split or landmarks are missing.
    """
    character_dir = Path(character_dir)
    path = character_dir / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Landmarks not found: {path}. Prepare the character first.")
    landmarks = np.load(path)[split_stems(character_dir, "train")]
    return landmarks[:, list(points)].astype(np.float64).mean(0)


def eye_centres(landmarks: np.ndarray) -> np.ndarray:
    """(T, 2, 2) the centres of the points around each eye (the image's left eye first)."""
    landmarks = np.asarray(landmarks, dtype=np.float64)
    return np.stack([landmarks[:, list(PIPELINE_CONFIG.LEFT_EYE_IDX)].mean(1),
                     landmarks[:, list(PIPELINE_CONFIG.RIGHT_EYE_IDX)].mean(1)], axis=1)


def lip_gap(landmarks: np.ndarray) -> np.ndarray:
    """(T,) the 106-point inner-lip gap over the outer-eye-corner distance: the opening,
    whatever the face's scale in the crop."""
    landmarks = np.asarray(landmarks, dtype=np.float64)
    eyes = np.linalg.norm(landmarks[:, PIPELINE_CONFIG.LEFT_EYE_OUTER_IDX]
                          - landmarks[:, PIPELINE_CONFIG.RIGHT_EYE_OUTER_IDX], axis=-1)
    return inner_lip_gap(landmarks) / eyes


# --------------------------------------------------------------------------- Step 1.1-1.2: the coupling

def correlation(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """Pearson's r, None when either is constant."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def line_change(values: np.ndarray, jaw_open: np.ndarray) -> float:
    """How much the least-squares line of values on jawOpen changes from jawOpen's 5th
    percentile to its 95th, in the values' units."""
    low, high = np.percentile(jaw_open, [5, 95])
    return float(np.polyfit(jaw_open, values, 1)[0] * (high - low))


def _reading(values: np.ndarray, frames: SavedFrames, percent: bool = False) -> Dict[str, Optional[float]]:
    out = {"mean": float(values.mean()), "sd": float(values.std()),
           "r_jaw_open": correlation(values, frames.jaw_open), "r_lip_gap": correlation(values, frames.lip_gap),
           "change_p5_p95_jaw_open": line_change(values, frames.jaw_open)}
    if percent:
        out["sd_percent"] = float(100.0 * values.std() / values.mean())
    return out


def coupling(frames: SavedFrames, target: np.ndarray, points: Sequence[int] = LEAK_CONFIG.STABLE_POINTS,
             read_points: Optional[Sequence[int]] = None) -> Dict[str, object]:
    """The re-alignment on `points` against the opening.

    Returns:
        frames; parameters: each of PARAMETERS (mean, sd, r with jawOpen and with the lip
        gap, the change of its line on jawOpen from jawOpen's 5th percentile to its 95th;
        the scale also as sd_percent); points: each of read_points (default: points) after
        the re-alignment, its row and column the same way.
    """
    m = realignment(frames.landmarks, target, points)
    params = parameters(m, frames.crop_size)
    moved = apply(m, frames.landmarks)
    return {
        "frames": int(len(frames.stems)),
        "parameters": {name: _reading(params[name], frames, percent=name == "scale") for name in PARAMETERS},
        "points": {str(i): {"row": _reading(moved[:, i, 1], frames), "column": _reading(moved[:, i, 0], frames)}
                   for i in (points if read_points is None else read_points)},
    }


def eye_spacing(frames: SavedFrames) -> Dict[str, Optional[float]]:
    """The distance between the eye centres in the stored crops (eye_centres)."""
    centres = eye_centres(frames.landmarks)
    return _reading(np.linalg.norm(centres[:, 0] - centres[:, 1], axis=-1), frames, percent=True)


def heldout_r2(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray) -> float:
    """R² on the test frames of a least-squares line (with intercept) fitted on the
    training frames: 1 - SSE / SST, SST about the test frames' own mean."""
    def design(x):
        x = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
        return np.concatenate([x, np.ones((len(x), 1))], axis=1)

    coef, *_ = np.linalg.lstsq(design(train_x), train_y, rcond=None)
    residual = test_y - design(test_x) @ coef
    return float(1.0 - (residual ** 2).sum() / ((test_y - test_y.mean()) ** 2).sum())


def coupling_report(train: SavedFrames, clips: Sequence[SavedFrames],
                    points: Sequence[int] = LEAK_CONFIG.STABLE_POINTS) -> Dict[str, object]:
    """EX-24's Step 1.1-1.2 over the training frames and each held-out clip: the eyes'
    spacing in the stored crops; the re-alignment on the eye contours (the ticket's first
    reading) and on `points`, each fitted onto the training frames' mean; jawOpen of each
    clip's frames predicted from the training frames' parameters (all four, and the scale
    alone)."""
    eyes = tuple(PIPELINE_CONFIG.LEFT_EYE_IDX) + tuple(PIPELINE_CONFIG.RIGHT_EYE_IDX)
    alignments = {"eye_contours": eyes, "stable_points": tuple(points)}
    targets = {name: train.landmarks[:, list(p)].mean(0) for name, p in alignments.items()}
    sets = {"train": train, **{c.directory.name: c for c in clips}}
    report: Dict[str, object] = {"stable_points": list(points), "sets": {}}
    for set_name, frames in sets.items():
        entry: Dict[str, object] = {"directory": str(frames.directory), "frames": int(len(frames.stems)),
                                    "eye_spacing": eye_spacing(frames)}
        for name, p in alignments.items():
            entry[name] = coupling(frames, targets[name], p, read_points=points)
        report["sets"][set_name] = entry
    for name, p in alignments.items():
        train_params = parameter_matrix(realignment(train.landmarks, targets[name], p), train.crop_size)
        for clip in clips:
            params = parameter_matrix(realignment(clip.landmarks, targets[name], p), clip.crop_size)
            report["sets"][clip.directory.name][name]["heldout_r2_jaw_open"] = {
                "parameters": heldout_r2(train_params, train.jaw_open, params, clip.jaw_open),
                "scale": heldout_r2(train_params[:, :1], train.jaw_open, params[:, :1], clip.jaw_open),
            }
    return report


# --------------------------------------------------------------------------- Step 2's edited frames

def aligned_clip(clip: HeldOutClip, target: np.ndarray) -> Tuple[HeldOutClip, np.ndarray]:
    """Arm 1: each crop warped by its re-alignment, its landmarks moved with it; and the
    (T, 2, 3) warps."""
    m = realignment(clip.landmarks, target)
    return dataclasses.replace(clip, frames=warp(clip.frames, m),
                               landmarks=apply(m, clip.landmarks).astype(np.float32)), m


def other_alignment_clip(clip: HeldOutClip, target: np.ndarray, shift: int) -> Tuple[HeldOutClip, np.ndarray]:
    """Arm 2: each crop warped to sit as the frame `shift` later sits (wrapping round, as
    stage1.shifted_driver does): its re-alignment, then the inverse of that frame's; and
    the (T, 2, 3) warps."""
    m = realignment(clip.landmarks, target)
    w = compose(invert(np.roll(m, -shift, axis=0)), m)
    return dataclasses.replace(clip, frames=warp(clip.frames, w),
                               landmarks=apply(w, clip.landmarks).astype(np.float32)), w


def resampled_clip(clip: HeldOutClip, target: np.ndarray) -> Tuple[HeldOutClip, np.ndarray]:
    """Arm 3: each crop warped by its re-alignment and back (its own geometry, resampled
    twice); the landmarks stay; and the (T, 2, 3) re-alignments."""
    m = realignment(clip.landmarks, target)
    return dataclasses.replace(clip, frames=warp(warp(clip.frames, m), invert(m))), m


# --------------------------------------------------------------------------- Step 1.3 and arm 4: cut again

def similarity_vector(m: np.ndarray, crop_size: int) -> np.ndarray:
    """(T, 4) a source-to-crop similarity's parameters that a moving average can smooth:
    the log of its scale, its angle in radians (unwrapped over the frames), and where the
    crop's centre lies in the source frame."""
    m = np.asarray(m, dtype=np.float64)
    centre = np.broadcast_to(crop_centre(crop_size), (len(m), 1, 2))
    source_centre = apply(invert(m), centre)[:, 0]
    scale = np.sqrt(np.abs(np.linalg.det(m[:, :, :2])))
    angle = np.unwrap(np.arctan2(m[:, 1, 0], m[:, 0, 0]))
    return np.stack([np.log(scale), angle, source_centre[:, 0], source_centre[:, 1]], axis=1)


def similarity_from_vector(v: np.ndarray, crop_size: int) -> np.ndarray:
    """(T, 2, 3) the similarities of similarity_vector's parameters."""
    v = np.asarray(v, dtype=np.float64)
    scale, angle = np.exp(v[:, 0]), v[:, 1]
    a, b = scale * np.cos(angle), scale * np.sin(angle)
    linear = np.stack([np.stack([a, -b], 1), np.stack([b, a], 1)], 1)
    translation = crop_centre(crop_size)[None] - np.einsum("tij,tj->ti", linear, v[:, 2:])
    return np.concatenate([linear, translation[:, :, None]], axis=2)


def exponential_average(values: np.ndarray, alpha: float) -> np.ndarray:
    """(T, ...) the causal exponential moving average of values over their first axis: each
    output is alpha times the value plus 1 - alpha times the output before; the first is
    the first value.

    Raises:
        ValueError: alpha outside (0, 1].
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"The moving average's weight must be in (0, 1], got {alpha}")
    values = np.asarray(values, dtype=np.float64)
    out = np.empty_like(values)
    out[0] = values[0]
    for t in range(1, len(values)):
        out[t] = alpha * values[t] + (1.0 - alpha) * out[t - 1]
    return out


def smooth_transforms(m: np.ndarray, crop_size: int, alpha: float = LEAK_CONFIG.SMOOTHING_ALPHA) -> np.ndarray:
    """(T, 2, 3) source-to-crop similarities smoothed over the frames, in order, by
    exponential_average of their similarity_vector."""
    return similarity_from_vector(exponential_average(similarity_vector(m, crop_size), alpha), crop_size)


def fit_residuals(transforms: np.ndarray, keypoints: np.ndarray, canonical: np.ndarray) -> np.ndarray:
    """(T, 5) each detector point's distance in crop pixels from its template position
    after the frame's fit."""
    return np.linalg.norm(apply(transforms, keypoints) - np.asarray(canonical, dtype=np.float64)[None], axis=-1)


@dataclass
class Recut:
    """A character's stored frames cut again from their source video (recut).

    stems, source_indices: (T,) the stored frames and their kept-frame indices in the video.
    transforms: (T, 2, 3) the five-point fit, source pixels to crop pixels, as preprocessing
        computes it; smoothed: the same smoothed by smooth_transforms.
    keypoints: (T, 5, 2) the detector's five points in source pixels.
    landmarks: (T, 106, 2) the 106-point landmarks in the crop of `transforms`;
        smoothed_landmarks: in the crop of `smoothed`.
    smoothed_frames: (T, H, W, 3) RGB uint8 crops cut with `smoothed`.
    crop_difference: (T,) the mean absolute difference (0-255) of the crop cut with
        `transforms` from the stored crop.
    canonical: (5, 2) the template positions of the five points in crop pixels.
    """
    stems: np.ndarray
    source_indices: np.ndarray
    transforms: np.ndarray
    keypoints: np.ndarray
    landmarks: np.ndarray
    confidences: np.ndarray
    smoothed: np.ndarray
    smoothed_landmarks: np.ndarray
    smoothed_frames: np.ndarray
    crop_difference: np.ndarray
    canonical: np.ndarray

    def rows(self, stems: np.ndarray) -> np.ndarray:
        """The rows of these frame numbers.

        Raises:
            ValueError: a frame was not cut.
        """
        position = {int(s): i for i, s in enumerate(self.stems)}
        missing = [int(s) for s in stems if int(s) not in position]
        if missing:
            raise ValueError(f"Frames {missing[:10]} were not cut again")
        return np.array([position[int(s)] for s in stems])


def _video_frames(video: Path, frame_skip: int):
    """(kept-frame index, BGR frame) of a video, every frame_skip-th frame, as preprocessing
    reads it (cv2.VideoCapture)."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {video}")
    try:
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            if index % frame_skip == 0:
                yield index // frame_skip, frame
            index += 1
    finally:
        cap.release()


def recut(directory: Path, video: Path, extractor, alpha: float = LEAK_CONFIG.SMOOTHING_ALPHA) -> Recut:
    """Every frame in a prepared one-video character's frames/ cut again from its source
    video with FaceExtractor (preprocessing's detection, five-point fit and crop), with the
    fit kept, and with the fit smoothed over the frames in order (smooth_transforms; the
    few frames without a face are skipped, not bridged).

    Args:
        extractor: a FaceExtractor; its target_size must be the stored crops' size.

    Raises:
        FileNotFoundError: the video or the saved data are missing.
        ValueError: the character has several videos; the video's rate is not a whole
            multiple of the kept frames'; a stored frame is missing from the video, or
            InsightFace finds no face in it.
    """
    from ..preprocessing.face_extraction import CANONICAL_LANDMARKS_5_NORMALIZED

    directory = Path(directory)
    videos = source_videos(directory)
    if len(videos) != 1:
        raise ValueError(f"{directory} was prepared from {len(videos)} videos; recut takes a one-video clip")
    stems = frame_stems(directory)
    source_indices = np.load(directory / FILES.LANDMARKS_DIR / FILES.SOURCE_INDICES_FILE)[stems] - videos[0].source_index_offset
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    frame_skip = int(round(fps / videos[0].effective_fps))
    if frame_skip < 1 or abs(fps / frame_skip - videos[0].effective_fps) > 1e-3:
        raise ValueError(f"{video} runs at {fps} fps; the clip's frames are kept at {videos[0].effective_fps}")
    size = extractor.target_size
    canonical = CANONICAL_LANDMARKS_5_NORMALIZED.astype(np.float64) * size
    wanted = {int(s): t for t, s in enumerate(source_indices)}
    n = len(stems)
    transforms, keypoints = np.zeros((n, 2, 3)), np.zeros((n, 5, 2))
    landmarks, confidences = np.zeros((n, PIPELINE_CONFIG.N_LANDMARKS, 2)), np.zeros(n)
    difference = np.zeros(n)
    found = np.zeros(n, dtype=bool)
    for index, frame in _video_frames(video, frame_skip):
        t = wanted.get(index)
        if t is None:
            continue
        result = extractor.extract(frame)
        if not result.success or result.landmarks is None or result.keypoints is None:
            raise ValueError(f"{video}: InsightFace finds no face in kept frame {index} (stored frame "
                             f"{stems[t]}), where preprocessing found one")
        transforms[t], keypoints[t], landmarks[t] = result.transform, result.keypoints, result.landmarks
        confidences[t] = result.confidence
        with Image.open(directory / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(int(stems[t]))) as stored:
            stored_rgb = np.asarray(stored.convert("RGB"), dtype=np.float64)
        difference[t] = np.abs(cv2.cvtColor(result.face_crop, cv2.COLOR_BGR2RGB) - stored_rgb).mean()
        found[t] = True
    if not found.all():
        raise ValueError(f"{video} ends before the stored frames {stems[~found][:10].tolist()}")
    smoothed = smooth_transforms(transforms, size, alpha)
    # A second pass cuts the smoothed crops: a long video's frames do not fit in memory
    smoothed_frames = np.zeros((n, size, size, 3), dtype=np.uint8)
    for index, frame in _video_frames(video, frame_skip):
        t = wanted.get(index)
        if t is not None:
            smoothed_frames[t] = cv2.cvtColor(cv2.warpAffine(frame, smoothed[t], (size, size), flags=cv2.INTER_LINEAR,
                                                             borderMode=cv2.BORDER_REPLICATE), cv2.COLOR_BGR2RGB)
    to_smoothed = compose(smoothed, invert(transforms))
    return Recut(stems=stems, source_indices=source_indices, transforms=transforms, keypoints=keypoints,
                 landmarks=landmarks, confidences=confidences, smoothed=smoothed,
                 smoothed_landmarks=apply(to_smoothed, landmarks), smoothed_frames=smoothed_frames,
                 crop_difference=difference, canonical=canonical)


def _jitter(m: np.ndarray, crop_size: int, consecutive: np.ndarray) -> Dict[str, float]:
    """The sd of the frame-to-frame change of a source-to-crop transform's parameters over
    consecutive source frames: scale in percent, angle in degrees, the crop's centre in
    source pixels."""
    v = similarity_vector(m, crop_size)
    step = np.diff(v, axis=0)[consecutive]
    return {"scale_percent": float(100.0 * step[:, 0].std()), "angle": float(np.degrees(step[:, 1]).std()),
            "centre_x": float(step[:, 2].std()), "centre_y": float(step[:, 3].std())}


def recut_report(cut: Recut, frames: SavedFrames, target: np.ndarray, crop_size: int) -> Dict[str, object]:
    """EX-24's Step 1.3 from a Recut and the stored frames' saved data (the same frames):
    whether the 106-point landmarks and the crops are reproduced; the five points'
    residuals after the fit, which three the least-median fit rests on, and how that goes
    with the opening; the re-alignment's scale against jawOpen in the stored, the re-cut
    and the smoothed crops; the frame-to-frame jitter of the fit, raw and smoothed (EX-16).

    Raises:
        ValueError: the Recut and the saved frames are not the same frames.
    """
    if not np.array_equal(cut.stems, frames.stems):
        raise ValueError("The re-cut and the saved frames are not the same frames")
    error = np.linalg.norm(cut.landmarks - frames.landmarks, axis=-1)
    worst = error.max(1)
    residuals = fit_residuals(cut.transforms, cut.keypoints, cut.canonical)
    # The least-median fit scores each candidate by the 3rd smallest of the five residuals:
    # it rests on the three smallest
    rank = np.argsort(np.argsort(residuals, axis=1), axis=1)
    rests = rank < 3
    quartile = np.digitize(frames.jaw_open, np.quantile(frames.jaw_open, [0.25, 0.5, 0.75]))
    points = {}
    for i, name in enumerate(FIVE_POINTS):
        points[name] = {
            "residual_mean": float(residuals[:, i].mean()),
            "residual_sd": float(residuals[:, i].std()),
            "residual_r_jaw_open": correlation(residuals[:, i], frames.jaw_open),
            "rests_on": float(rests[:, i].mean()),
            "rests_on_by_jaw_open_quartile": [float(rests[quartile == q, i].mean()) for q in range(4)],
        }
    consecutive = np.diff(cut.source_indices) == 1
    scale_r = {}
    for name, landmarks in (("stored", frames.landmarks), ("recut", cut.landmarks),
                            ("smoothed", cut.smoothed_landmarks)):
        scale = parameters(realignment(landmarks, target), crop_size)["scale"]
        scale_r[name] = {"sd_percent": float(100.0 * scale.std() / scale.mean()),
                         "r_jaw_open": correlation(scale, frames.jaw_open)}
    fit_scale = np.exp(similarity_vector(cut.transforms, crop_size)[:, 0])
    smoothed_scale = np.exp(similarity_vector(cut.smoothed, crop_size)[:, 0])
    return {
        "frames": int(len(cut.stems)),
        "landmarks_check": {
            "max_error_px": float(worst.max()),
            "mean_error_px": float(error.mean()),
            "frames_over_half_px": int((worst > 0.5).sum()),
        },
        "crop_check": {"mean_abs_difference": float(cut.crop_difference.mean()),
                       "max_abs_difference": float(cut.crop_difference.max())},
        "detection_confidence_mean": float(cut.confidences.mean()),
        "five_points": points,
        "fit_scale_r_jaw_open": {"five_point_fit": correlation(fit_scale, frames.jaw_open),
                                 "smoothed": correlation(smoothed_scale, frames.jaw_open)},
        "realignment_scale": scale_r,
        "jitter": {"five_point_fit": _jitter(cut.transforms, crop_size, consecutive),
                   "smoothed": _jitter(cut.smoothed, crop_size, consecutive),
                   "consecutive_pairs": int(consecutive.sum())},
        "smoothing_alpha": LEAK_CONFIG.SMOOTHING_ALPHA,
    }


def save_recut(cut: Recut, out_dir: Path) -> Path:
    """The Recut's arrays, but the crops, as <out_dir>/source_alignment.npz."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "source_alignment.npz"
    np.savez_compressed(path, stems=cut.stems, source_indices=cut.source_indices, transforms=cut.transforms,
                        keypoints=cut.keypoints, landmarks=cut.landmarks, confidences=cut.confidences,
                        smoothed=cut.smoothed, smoothed_landmarks=cut.smoothed_landmarks,
                        crop_difference=cut.crop_difference, canonical=cut.canonical)
    return path


# --------------------------------------------------------------------------- command line

def _write(report: Dict[str, object], out: Optional[Path]) -> None:
    text = json.dumps(report, indent=2)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text)


def cmd_coupling(args) -> None:
    train = saved_frames(args.train, split_stems(args.train, "train"))
    _write(coupling_report(train, [saved_frames(c) for c in args.clips]), args.out)


def cmd_target(args) -> None:
    """The stable points' mean positions over the training split, as fractions of the crop
    (PipelineConfig.STABLE_LANDMARKS_NORMALIZED's form), and how far the recorded ones lie
    from them in pixels."""
    size = saved_frames(args.train, split_stems(args.train, "train")).crop_size
    target = training_target(args.train) / size
    recorded = np.asarray(PIPELINE_CONFIG.STABLE_LANDMARKS_NORMALIZED, dtype=np.float64)
    print(f"# {len(split_stems(args.train, 'train'))} training frames of {args.train}, points "
          f"{list(LEAK_CONFIG.STABLE_POINTS)}, {size} px crops")
    for x, y in target:
        print(f"        ({x:.6f}, {y:.6f}),")
    print(f"# the recorded positions lie up to {size * np.abs(recorded - target).max():.4f} px from these")


# --------------------------------------------------------------------------- a crop's placement

OUTLINE_POINTS = tuple(range(PIPELINE_CONFIG.FACE_OUTLINE_START, PIPELINE_CONFIG.FACE_OUTLINE_END))
MOUTH_POINTS = tuple(range(PIPELINE_CONFIG.MOUTH_ALL_START, PIPELINE_CONFIG.MOUTH_ALL_END))
# Decimals of the fitted scale and offset: prepare_character takes them as printed
PLACEMENT_DECIMALS = 6


def moved_to_crop(landmarks: np.ndarray, source: Crop, target: Crop) -> np.ndarray:
    """(..., 2) float64 points in one crop's pixels moved to another crop's of the same
    alignment: the similarity between their placements and sizes.

    Raises:
        ValueError: the crops are fitted on different alignments.
    """
    if source.face_alignment != target.face_alignment:
        raise ValueError(f"Points move between crops of one alignment, not {source.face_alignment} "
                         f"and {target.face_alignment}")
    base = source.placement.invert(np.asarray(landmarks, dtype=np.float64) / source.face_size)
    return target.placement.apply(base) * target.face_size


def outline_centre(landmarks: np.ndarray) -> np.ndarray:
    """(T,) the column halfway between the outline's leftmost and rightmost points."""
    outline = np.asarray(landmarks, dtype=np.float64)[:, list(OUTLINE_POINTS), 0]
    return (outline.min(1) + outline.max(1)) / 2


def lowest_outline_row(landmarks: np.ndarray) -> np.ndarray:
    """(T,) the outline's largest row (its lowest point: the chin, nearly always)."""
    return np.asarray(landmarks, dtype=np.float64)[:, list(OUTLINE_POINTS), 1].max(1)


def fit_placement(landmarks: np.ndarray, source: Crop, crop_size: int, face_scale: float,
                  chin_margin: float, chin_quantile: float = 1.0) -> Crop:
    """The crop of the source's alignment at crop_size whose face is drawn at face_scale
    (Crop.face_scale: its size relative to the default crop's), placed so that over the
    frames the outline's centre (outline_centre) lies on the crop's centre column on
    average, and the chin_quantile of the outline's lowest row (1: the lowest frame) lies
    chin_margin rows above the crop's last row (pixel centres at integers: the last row is
    crop_size - 1). The scale and offset are rounded to PLACEMENT_DECIMALS.

    Args:
        landmarks: (T, 106, 2) the frames' landmarks in the source crop's pixels.
        source: the crop they were cut with.
    """
    scale = round(face_scale * PIPELINE_CONFIG.DEFAULT_FACE_SIZE / crop_size, PLACEMENT_DECIMALS)
    unmoved = Crop.placed(source.face_alignment, crop_size, Placement(scale=scale))
    moved = moved_to_crop(landmarks, source, unmoved)
    centre_x = outline_centre(moved).mean()
    lowest = float(np.quantile(lowest_outline_row(moved), chin_quantile))
    offset = (((crop_size - 1) / 2 - centre_x) / crop_size, (crop_size - 1 - chin_margin - lowest) / crop_size)
    placement = Placement(scale=scale, offset=tuple(round(v, PLACEMENT_DECIMALS) for v in offset))
    return Crop.placed(source.face_alignment, crop_size, placement)


def placement_report(landmarks: np.ndarray, source: Crop, crop: Crop) -> Dict[str, object]:
    """Where the frames' face lies in a crop: the outline's centre and its sides, the
    chin's lowest rows and the highest landmark, the mouth's width, in the crop's pixels,
    and where the source crop's edges land in it."""
    moved = moved_to_crop(landmarks, source, crop)
    size = crop.face_size
    last = size - 1
    centre, lowest = outline_centre(moved), lowest_outline_row(moved)
    outline_x = moved[:, list(OUTLINE_POINTS), 0]
    mouth_x = moved[:, list(MOUTH_POINTS), 0]
    source_edges = moved_to_crop(np.array([[0.0, 0.0], [source.face_size - 1.0] * 2]), source, crop)

    def percentiles(values):
        return {f"p{p:g}": float(np.percentile(values, p)) for p in (0.1, 1, 50, 99, 99.9)} | {
            "min": float(values.min()), "max": float(values.max())}

    return {
        "frames": int(len(moved)),
        "crop": crop.as_record(),
        "face_scale": crop.face_scale,
        "relative_to_source": crop.face_scale / source.face_scale,
        "outline_centre": {"mean": float(centre.mean()), "median": float(np.median(centre)),
                           "sd": float(centre.std()), "crop_centre": last / 2},
        "outline_lowest_row": percentiles(lowest),
        "chin_margin_rows": {"at_lowest": float(last - lowest.max()), "at_p99.9": float(last - np.percentile(lowest, 99.9)),
                             "frames_below_last_row": int((lowest > last).sum())},
        "outline_sides": {"leftmost": float(outline_x.min()), "rightmost": float(outline_x.max()),
                          "frames_past_an_edge": int(((outline_x.min(1) < 0) | (outline_x.max(1) > last)).sum())},
        "highest_landmark_row": float(moved[..., 1].min()),
        "mouth_width_px_median": float(np.median(mouth_x.max(1) - mouth_x.min(1))),
        "source_crop_edges": {"top_row": float(source_edges[0, 1]), "bottom_row": float(source_edges[1, 1]),
                              "left_column": float(source_edges[0, 0]), "right_column": float(source_edges[1, 0])},
    }


def cmd_placement(args) -> None:
    """Fit and print the placement of a crop on a character's training frames
    (fit_placement), with prepare_character's flags and the placed template."""
    source = character_crop(args.train)
    if not source.matches(Crop.placed(source.face_alignment, source.face_size, source.placement)):
        raise SystemExit(f"{args.train}'s recorded template is not its placement of the {source.face_alignment} "
                         "template in data/crop.py: the fit would place another template than the one recorded")
    frames = saved_frames(args.train, split_stems(args.train, "train"))
    if frames.crop_size != source.face_size:
        raise SystemExit(f"{args.train}'s frames are {frames.crop_size} px; its metadata.json records {source.face_size}")
    crop = fit_placement(frames.landmarks, source, args.crop_size, args.face_scale, args.chin_margin, args.chin_quantile)
    report = placement_report(frames.landmarks, source, crop)
    report["source"] = {"directory": str(args.train), "crop": source.as_record()}
    report["fit"] = {"crop_size": args.crop_size, "face_scale": args.face_scale, "chin_margin": args.chin_margin,
                     "chin_quantile": args.chin_quantile}
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    offset_x, offset_y = crop.placement.offset
    print(f"# {report['frames']} training frames of {args.train} ({source.describe()})")
    print(f"# a {crop.face_size} px crop, the face at {crop.face_scale:.4f} of the default crop's size "
          f"({report['relative_to_source']:.4f} of {args.train.name}'s)")
    print(f"--alignment {crop.face_alignment} --face-size {crop.face_size} "
          f"--placement-scale {crop.placement.scale:.{PLACEMENT_DECIMALS}f} "
          f"--placement-offset {offset_x:.{PLACEMENT_DECIMALS}f} {offset_y:.{PLACEMENT_DECIMALS}f}")
    print("# the placed template, (x, y) fractions of the crop:")
    for x, y in crop.template:
        print(f"        ({x:.6f}, {y:.6f}),")
    centre, lowest = report["outline_centre"], report["outline_lowest_row"]
    print(f"# outline centre: mean {centre['mean']:.2f}, median {centre['median']:.2f}, sd {centre['sd']:.2f} "
          f"(crop centre {centre['crop_centre']:.1f})")
    print(f"# outline's lowest row: max {lowest['max']:.1f}, p99.9 {lowest['p99.9']:.1f}, p99 {lowest['p99']:.1f}, "
          f"median {lowest['p50']:.1f} (last row {crop.face_size - 1}); "
          f"{report['chin_margin_rows']['frames_below_last_row']} frames below the last row")
    sides = report["outline_sides"]
    print(f"# outline columns {sides['leftmost']:.1f} to {sides['rightmost']:.1f}; "
          f"{sides['frames_past_an_edge']} frames past a side; highest landmark row {report['highest_landmark_row']:.1f}")
    edges = report["source_crop_edges"]
    print(f"# mouth width (median) {report['mouth_width_px_median']:.1f} px; {args.train.name}'s crop spans rows "
          f"{edges['top_row']:.1f} to {edges['bottom_row']:.1f}, columns {edges['left_column']:.1f} to "
          f"{edges['right_column']:.1f} of this one")


def cmd_transforms(args) -> None:
    from ..preprocessing.face_extraction import FaceExtractor

    frames = saved_frames(args.clip)
    cut = recut(args.clip, args.video, FaceExtractor(target_size=frames.crop_size))
    report = recut_report(cut, frames, training_target(args.train), frames.crop_size)
    report["npz"] = str(save_recut(cut, args.out_dir))
    _write(report, args.out_dir / "source_alignment.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m flash_lips.scripts.evaluation.alignment", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("coupling", help="Step 1.1-1.2: the re-alignment against the opening, from the saved data")
    p.add_argument("--train", type=Path, required=True, help="The trained character (its training split)")
    p.add_argument("--clips", type=Path, nargs="+", required=True, help="Held-out clips (all their frames)")
    p.add_argument("--out", type=Path, help="Write the JSON report here")
    p.set_defaults(run=cmd_coupling)
    p = sub.add_parser("target", help="The fixed positions of the stable_points alignment: the stable points' "
                                      "mean over the training split")
    p.add_argument("--train", type=Path, required=True, help="The trained character (its training split)")
    p.set_defaults(run=cmd_target)
    p = sub.add_parser("placement", help="The placement of a crop of the character's alignment, fitted on its "
                                         "training frames: the outline centred, the chin a margin above the bottom")
    p.add_argument("--train", type=Path, required=True, help="The trained character (its training split)")
    p.add_argument("--crop-size", type=int, required=True, help="The crop's side in pixels")
    p.add_argument("--face-scale", type=float, required=True,
                   help="The face's size in the crop relative to the default crop's (data/crop.py, face_scale): "
                        "0.8 draws it at 0.8 of its size in the default 256 px crop")
    p.add_argument("--chin-margin", type=float, required=True,
                   help="Rows between the chin at its lowest (--chin-quantile) and the crop's last row")
    p.add_argument("--chin-quantile", type=float, default=1.0,
                   help="The quantile over the frames of the outline's lowest row that the margin is kept from "
                        "(default 1: the lowest frame)")
    p.add_argument("--out", type=Path, help="Write the JSON report here")
    p.set_defaults(run=cmd_placement)
    p = sub.add_parser("transforms", help="Step 1.3: every stored frame cut again from its source video")
    p.add_argument("--train", type=Path, required=True, help="The trained character (the stable points' target)")
    p.add_argument("--clip", type=Path, required=True, help="A prepared one-video clip")
    p.add_argument("--video", type=Path, required=True, help="The video the clip was prepared from")
    p.add_argument("--out-dir", type=Path, required=True, help="source_alignment.json and .npz go here")
    p.set_defaults(run=cmd_transforms)
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
