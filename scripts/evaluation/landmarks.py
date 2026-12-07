"""
68-point 2D face landmarks from FAN (Bulat & Tzimiropoulos 2017, the `face_alignment`
package): the landmark model of the LMD in RAD-NeRF, ER-NeRF and TalkingGaussian
(`LMDMeter(backend='fan')`). Its S3FD detector finds the face; the weights download into
torch's hub cache on first use.
"""

from typing import Optional

import numpy as np
import torch


class FanLandmarks:
    """FAN 2D landmarks of every frame of a video.

    Args:
        device: where FAN runs (CUDA when available).
    """

    def __init__(self, device: Optional[torch.device] = None):
        import face_alignment

        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = face_alignment.FaceAlignment(
            face_alignment.LandmarksType.TWO_D, device=str(device), flip_input=False
        )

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
