#!/usr/bin/env python3
"""
Extract MediaPipe ARKit blendshape coefficients from pre-aligned face frames.

Reads each frame from  data/characters/{character}/frames/{idx:06d}.png
and runs MediaPipe FaceMesh (refine_landmarks=True) to obtain 52 blendshape
coefficients per frame.

Output:
    data/characters/{character}/landmarks/blendshapes.npy   shape (N_frames, 52)

Detection failures are handled by interpolation from the nearest valid neighbours
(one pass forward, one pass backward).  Any frames that cannot be recovered (all
neighbours also failed) fall back to zeros.

Usage:
    python -m flash_lips.scripts.preprocessing.extract_blendshapes --name long_character
    python -m flash_lips.scripts.preprocessing.extract_blendshapes --name long_character --overwrite
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

_ROOT = Path(__file__).parents[2]  # flash_lips/

logger = logging.getLogger(__name__)

# 52 ARKit blendshape names in MediaPipe output order
BLENDSHAPE_NAMES: List[str] = [
    "browDownLeft", "browDownRight", "browInnerUp",
    "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose",
    "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
]

N_BLENDSHAPES = len(BLENDSHAPE_NAMES)  # 52


def _extract_frame(face_mesh, image_rgb: np.ndarray) -> Optional[np.ndarray]:
    """
    Run FaceMesh on one RGB frame and return (52,) float32 blendshape array,
    or None on detection failure.
    """
    results = face_mesh.process(image_rgb)
    if not results.multi_face_landmarks:
        return None

    # multi_face_blendshapes is available when we pass enable_face_geometry=False
    # but blendshapes require the task API.  Use the solution-API path instead.
    if not results.multi_face_blendshapes:
        return None

    # Take the first (and typically only) detected face
    blendshapes = results.multi_face_blendshapes[0]

    # Build ordered array matching BLENDSHAPE_NAMES
    name_to_score = {bs.category_name: bs.score for bs in blendshapes}
    vec = np.array(
        [name_to_score.get(name, 0.0) for name in BLENDSHAPE_NAMES],
        dtype=np.float32,
    )
    return vec


def _interpolate_failures(
    arr: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """
    Fill invalid rows (valid_mask == False) via nearest-neighbour interpolation.

    Forward pass copies the last valid value; backward pass fills any leading
    failures from the first valid value ahead.  Rows where no valid neighbour
    exists remain zero.
    """
    result = arr.copy()
    N = len(result)

    # Forward pass
    last_valid = None
    for i in range(N):
        if valid_mask[i]:
            last_valid = result[i].copy()
        elif last_valid is not None:
            result[i] = last_valid

    # Backward pass (fix leading failures)
    first_valid = None
    for i in range(N - 1, -1, -1):
        if valid_mask[i]:
            first_valid = result[i].copy()
        elif first_valid is not None and not valid_mask[i]:
            # Only fill if still zero (forward pass didn't reach it)
            if np.all(result[i] == 0.0):
                result[i] = first_valid

    return result


def extract_blendshapes(
    character_name: str,
    data_root: Path = _ROOT / "data" / "characters",
    overwrite: bool = False,
) -> Path:
    """
    Extract blendshapes for one character and save to blendshapes.npy.

    Args:
        character_name: Name of the character (subdirectory of data_root).
        data_root:      Root data directory.
        overwrite:      If True, re-extract even if blendshapes.npy already exists.

    Returns:
        Path to the saved blendshapes.npy file.
    """
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
    except ImportError:
        raise ImportError(
            "mediapipe is required for blendshape extraction. "
            "Install it with:  pip install mediapipe"
        )

    char_dir = Path(data_root) / character_name
    frames_dir = char_dir / "frames"
    landmarks_dir = char_dir / "landmarks"
    output_path = landmarks_dir / "blendshapes.npy"

    if output_path.exists() and not overwrite:
        logger.info(f"Blendshapes already exist: {output_path} (use --overwrite to re-extract)")
        return output_path

    if not frames_dir.exists():
        raise FileNotFoundError(f"Frames directory not found: {frames_dir}")

    landmarks_dir.mkdir(parents=True, exist_ok=True)

    # Collect all frame paths sorted by index
    frame_paths = sorted(frames_dir.glob("*.png"), key=lambda p: int(p.stem))
    if not frame_paths:
        raise FileNotFoundError(f"No PNG frames found in {frames_dir}")

    N = len(frame_paths)
    logger.info(f"Extracting blendshapes for {character_name}: {N} frames")

    # Task API (mediapipe >= 0.10) required for blendshape extraction via FaceLandmarker
    use_task_api = hasattr(mp, "tasks")

    # ------------------------------------------------------------------
    # Task API path (FaceLandmarker) — supports blendshapes natively
    # ------------------------------------------------------------------
    if use_task_api:
        try:
            return _extract_with_task_api(
                mp, mp_python, mp_vision,
                frame_paths, N, output_path, character_name
            )
        except Exception as exc:
            logger.warning(
                f"Task API extraction failed ({exc}); "
                "blendshape extraction requires mediapipe >= 0.10 with Task API"
            )

    # ------------------------------------------------------------------
    # Task API unavailable or failed: blendshape extraction is not possible
    # with solutions.face_mesh (it does not expose blendshape coefficients)
    # ------------------------------------------------------------------
    raise RuntimeError(
        "MediaPipe blendshape extraction requires mediapipe >= 0.10 with the "
        "Task API and a face_landmarker model file.  "
        "Install: pip install mediapipe>=0.10\n"
        "Download model: "
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task\n"
        "Then re-run with MEDIAPIPE_FACE_LANDMARKER_PATH pointing to that file."
    )


def _extract_with_task_api(mp, mp_python, mp_vision, frame_paths, N, output_path, character_name):
    """Use the MediaPipe Task API (>= 0.10) for blendshape extraction."""
    import os

    model_path_env = os.environ.get("MEDIAPIPE_FACE_LANDMARKER_PATH")
    if model_path_env:
        model_path = Path(model_path_env)
    else:
        # Common default download location
        default_model = _ROOT / "data" / "models" / "face_landmarker.task"
        if default_model.exists():
            model_path = default_model
        else:
            raise FileNotFoundError(
                "Face Landmarker model not found.  Download from:\n"
                "  https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                "face_landmarker/float16/latest/face_landmarker.task\n"
                f"and place it at {default_model} "
                "or set MEDIAPIPE_FACE_LANDMARKER_PATH."
            )

    logger.info(f"Using Face Landmarker model: {model_path}")

    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True,
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )

    import cv2

    arr = np.zeros((N, N_BLENDSHAPES), dtype=np.float32)
    valid_mask = np.zeros(N, dtype=bool)
    failed_indices = []

    with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
        for i, frame_path in enumerate(frame_paths):
            img_bgr = cv2.imread(str(frame_path))
            if img_bgr is None:
                failed_indices.append(i)
                continue

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=img_rgb,
            )
            result = landmarker.detect(mp_image)

            if result.face_blendshapes:
                bs_list = result.face_blendshapes[0]
                name_to_score = {c.category_name: c.score for c in bs_list}
                vec = np.array(
                    [name_to_score.get(name, 0.0) for name in BLENDSHAPE_NAMES],
                    dtype=np.float32,
                )
                arr[i] = vec
                valid_mask[i] = True
            else:
                failed_indices.append(i)

            if (i + 1) % 500 == 0 or i == N - 1:
                n_valid = valid_mask[:i+1].sum()
                logger.info(
                    f"  [{i+1}/{N}] valid={n_valid} ({100*n_valid/(i+1):.1f}%)"
                )

    n_failed = len(failed_indices)
    logger.info(
        f"Extraction complete: {N - n_failed}/{N} frames detected "
        f"({100*(N-n_failed)/N:.1f}%)"
    )

    if n_failed > 0:
        logger.info(f"Interpolating {n_failed} failed frames...")
        arr = _interpolate_failures(arr, valid_mask)
        remaining_zero = (~valid_mask).sum()
        if remaining_zero > 0:
            logger.warning(
                f"{remaining_zero} frames could not be recovered (isolated failures) "
                "— left as zeros"
            )

    np.save(output_path, arr)
    logger.info(f"Saved blendshapes: {output_path}  shape={arr.shape}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Extract MediaPipe blendshapes from character frames"
    )
    parser.add_argument(
        "--name", required=True,
        help="Character name (subdirectory under data/characters/)"
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=_ROOT / "data" / "characters",
        help="Root data directory (default: flash_lips/data/characters)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract even if blendshapes.npy already exists",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        out = extract_blendshapes(
            character_name=args.name,
            data_root=args.data_root,
            overwrite=args.overwrite,
        )
        print(f"Done: {out}")
    except Exception as exc:
        logger.error(str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
