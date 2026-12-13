"""
Face landmarks of the evaluation.

- FanLandmarks: 68-point 2D landmarks from FAN (Bulat & Tzimiropoulos 2017, the
  `face_alignment` package), the landmark model of the LMD in RAD-NeRF, ER-NeRF and
  TalkingGaussian (`LMDMeter(backend='fan')`). Its S3FD detector finds the face; the
  weights download into torch's hub cache on first use.
- MediaPipeLandmarks: MediaPipe FaceLandmarker's 478-point mesh and its 52 blendshapes,
  the landmarker preprocessing runs for the blendshapes: the second reader of the mouth
  opening (EX-21's matrix, and the scorer's secondary reading), and the reader of the
  mouth's blendshapes (EX-23).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from .config import MOUTH_CONFIG


class HeldFlags:
    """A network called with cuDNN's benchmark and deterministic flags set just before each
    call; `seen` holds the flags the calls ran with, as (benchmark, deterministic).

    Setting the flags once does not hold for FAN: face_alignment turns the benchmark mode on
    when it loads and again before every face detection (its S3FD's batch_detect).
    """

    def __init__(self, net, benchmark: bool, deterministic: bool):
        self.net, self.benchmark, self.deterministic = net, benchmark, deterministic
        self.seen = set()

    def __call__(self, *args, **kwargs):
        torch.backends.cudnn.benchmark = self.benchmark
        torch.backends.cudnn.deterministic = self.deterministic
        self.seen.add((bool(torch.backends.cudnn.benchmark), bool(torch.backends.cudnn.deterministic)))
        return self.net(*args, **kwargs)


class FanLandmarks:
    """FAN 2D landmarks of every frame of a video.

    Both of FAN's networks, the S3FD face detector and the landmark fitter, run with cuDNN's
    flags held at the given values on every call (HeldFlags); `detector` and `fitter` record
    the flags their calls ran with. The flags stay set after a call.

    Args:
        device: where FAN runs (CUDA when available).
        cudnn_benchmark, cudnn_deterministic: the flags (MouthConfig.CUDNN_BENCHMARK and
            CUDNN_DETERMINISTIC by default).
    """

    def __init__(self, device: Optional[torch.device] = None,
                 cudnn_benchmark: bool = MOUTH_CONFIG.CUDNN_BENCHMARK,
                 cudnn_deterministic: bool = MOUTH_CONFIG.CUDNN_DETERMINISTIC):
        import face_alignment

        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = face_alignment.FaceAlignment(
            face_alignment.LandmarksType.TWO_D, device=str(device), flip_input=False
        )
        self.detector = HeldFlags(self.model.face_detector.face_detector, cudnn_benchmark, cudnn_deterministic)
        self.fitter = HeldFlags(self.model.face_alignment_net, cudnn_benchmark, cudnn_deterministic)
        self.model.face_detector.face_detector = self.detector
        self.model.face_alignment_net = self.fitter

    def faces(self, frames_rgb: np.ndarray) -> np.ndarray:
        """(T, 5) the most confident S3FD face box [x1, y1, x2, y2, score] of each frame.

        Raises:
            ValueError: frames in which the detector finds no face; their indices are listed.
        """
        # float64: face_alignment assigns the box's scale into a torch tensor, which takes
        # a Python float (np.float64) but not an np.float32
        out = np.empty((len(frames_rgb), 5), dtype=np.float64)
        missing = []
        for t, frame in enumerate(frames_rgb):
            found = self.model.face_detector.detect_from_image(frame.copy())
            if len(found) == 0:
                missing.append(t)
                continue
            out[t] = max(found, key=lambda f: f[-1])[:5]
        if missing:
            raise ValueError(
                f"FAN finds no face in {len(missing)} of {len(frames_rgb)} frames "
                f"({missing[:20]}{' ...' if len(missing) > 20 else ''}): the mouth metrics "
                "need a face in every frame"
            )
        return out

    def __call__(self, frames_rgb: np.ndarray, faces: Optional[np.ndarray] = None) -> np.ndarray:
        """(T, 68, 2) landmarks in pixels of (T, H, W, 3) RGB uint8 frames.

        Args:
            faces: (T, 5) face boxes to fit the landmarks in; by default each frame's own
                most confident face (faces()).

        Raises:
            ValueError: no face is given or found in some frames.
        """
        if faces is None:
            faces = self.faces(frames_rgb)
        if len(faces) != len(frames_rgb):
            raise ValueError(f"{len(faces)} face boxes for {len(frames_rgb)} frames")
        faces = np.asarray(faces, dtype=np.float64)
        return np.stack([
            self.model.get_landmarks_from_image(frame, detected_faces=[box])[0][:, :2]
            for frame, box in zip(frames_rgb, faces)
        ]).astype(np.float32)


def face_landmarker_path(path: Optional[Path] = None) -> Path:
    """MediaPipe's face_landmarker.task: `path` when given, else preprocessing's
    (preprocessing.extract_blendshapes.face_landmarker_model_path: MEDIAPIPE_FACE_LANDMARKER_PATH,
    or data/models/face_landmarker.task).

    Raises:
        FileNotFoundError: the file does not exist.
    """
    from ..preprocessing.extract_blendshapes import face_landmarker_model_path

    path = Path(path) if path is not None else face_landmarker_model_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"MediaPipe's FaceLandmarker model not found: {path}. Pass --face-landmarker "
            "<face_landmarker.task> or set MEDIAPIPE_FACE_LANDMARKER_PATH to it (the model "
            "preprocessing extracts the blendshapes with)."
        )
    return path


@dataclass(frozen=True)
class MediaPipeReading:
    """MediaPipe FaceLandmarker's reading of T frames.

    points: (T, 478, 2) landmarks in pixels.
    blendshapes: (T, 52) blendshape scores in the model's order.
    names: the blendshapes' names in that order (the model's category_name).
    """
    points: np.ndarray
    blendshapes: np.ndarray
    names: Tuple[str, ...]

    def select(self, names: Tuple[str, ...]) -> np.ndarray:
        """(T, len(names)) the named blendshapes' scores, in the order given.

        Raises:
            ValueError: the model reports no blendshape of some name.
        """
        missing = [n for n in names if n not in self.names]
        if missing:
            raise ValueError(f"MediaPipe reports no blendshapes named {missing}; it reports {list(self.names)}")
        return self.blendshapes[:, [self.names.index(n) for n in names]]


class MediaPipeLandmarks:
    """MediaPipe FaceLandmarker landmarks and blendshapes of every frame, each frame on its
    own (IMAGE mode, preprocessing's options, the blendshapes on, which leaves the landmarks
    as they are), on the CPU.

    Args:
        model_path: face_landmarker.task; by default preprocessing's (face_landmarker_path).

    Raises:
        FileNotFoundError: the model file does not exist.
    """

    def __init__(self, model_path: Optional[Path] = None):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        from ..preprocessing.extract_blendshapes import face_landmarker_options

        self.model_path = face_landmarker_path(model_path)
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(
            face_landmarker_options(mp_python, mp_vision, self.model_path, output_face_blendshapes=True)
        )

    def __call__(self, frames_rgb: np.ndarray) -> np.ndarray:
        """(T, 478, 2) landmarks in pixels of (T, H, W, 3) RGB uint8 frames (read's points).

        Raises:
            ValueError: as read.
        """
        return self.read(frames_rgb).points

    def read(self, frames_rgb: np.ndarray) -> MediaPipeReading:
        """The landmarks and blendshapes of (T, H, W, 3) RGB uint8 frames.

        Raises:
            ValueError: MediaPipe finds no face in some frames; their indices are listed. No
                frame is dropped or filled in, so the readings stay paired with the frames.
        """
        import mediapipe as mp

        height, width = frames_rgb.shape[1:3]
        points, scores, names, missing = [], [], None, []
        for t, frame in enumerate(frames_rgb):
            found = self._landmarker.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
            )
            if not found.face_landmarks:
                missing.append(t)
                continue
            if not found.face_blendshapes:
                raise ValueError(f"MediaPipe finds a face in frame {t} but gives no blendshapes for it")
            points.append(np.array([[p.x * width, p.y * height] for p in found.face_landmarks[0]], dtype=np.float32))
            scores.append(np.array([c.score for c in found.face_blendshapes[0]], dtype=np.float32))
            names = names or tuple(c.category_name for c in found.face_blendshapes[0])
        if missing:
            raise ValueError(
                f"MediaPipe finds no face in {len(missing)} of {len(frames_rgb)} frames "
                f"({missing[:20]}{' ...' if len(missing) > 20 else ''})"
            )
        return MediaPipeReading(np.stack(points), np.stack(scores), names)

    def close(self) -> None:
        self._landmarker.close()
