#!/usr/bin/env python3
"""
Extract MediaPipe ARKit blendshape coefficients from pre-aligned face frames.

Reads each frame from  data/characters/{character}/frames/{idx:06d}.png
and runs MediaPipe's FaceLandmarker (Task API) to obtain 52 blendshape
coefficients per frame.

Output:
    data/characters/{character}/landmarks/blendshapes.npy   shape (max_stem+1, 52)
    Rows are indexed by the integer stem of the frame filename (e.g. frame
    000019809.png → row 19809).  Rows for deleted frames are filled by
    interpolation from neighbours; they are never referenced by the dataset.

Detection failures are handled by interpolation from the nearest valid neighbours
(one pass forward, one pass backward).  If any frame cannot be recovered (all
neighbours also failed), extraction raises ValueError.

Errors from MediaPipe (import, model loading, a missing system library such as
libGLESv2.so.2 on a headless Linux host) reach the caller unchanged.

Usage:
    python -m flash_lips.scripts.preprocessing.extract_blendshapes --name long_character
    python -m flash_lips.scripts.preprocessing.extract_blendshapes --name long_character --overwrite
"""

import argparse
import json
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

_ROOT = Path(__file__).parents[2]  # flash_lips/

logger = logging.getLogger(__name__)

# Expected ARKit blendshape count from MediaPipe FaceLandmarker.
# We do NOT hardcode names here: the actual category names and their order are
# read from the first successful detection so that a model update is caught
# immediately (count mismatch → ValueError) rather than silently producing
# wrong values.  The names are saved alongside blendshapes.npy as
# blendshapes_names.json for downstream reference.
N_BLENDSHAPES = 52  # must match config.BLENDSHAPE_DIM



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
    mp, mp_python, mp_vision = _mediapipe()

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
    max_stem = max(int(p.stem) for p in frame_paths)
    logger.info(f"Extracting blendshapes for {character_name}: {N} frames (max stem={max_stem})")

    return _extract_with_task_api(
        mp, mp_python, mp_vision,
        frame_paths, N, max_stem, output_path, character_name
    )


def _mediapipe():
    """(mediapipe, its Task API's python module, its vision module)."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    return mp, mp_python, mp_vision


def _frame_blendshapes(mp, landmarker, frame_path: Path):
    """MediaPipe's blendshape categories (name and score, in the model's order) of one frame
    file, None when the file cannot be read or no face is found: a failed frame, which
    extraction fills from its neighbours (_interpolate_failures)."""
    import cv2

    img_bgr = cv2.imread(str(frame_path))
    if img_bgr is None:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb))
    return result.face_blendshapes[0] if result.face_blendshapes else None


def first_detected(frame_paths: List[Path]) -> Optional[int]:
    """The position in frame_paths of the first frame in which extraction finds a face (the
    frames before it are failed frames), None when it finds none: detected as
    extract_blendshapes detects, with its model and options.

    Raises:
        FileNotFoundError: the Face Landmarker model is missing (face_landmarker_model_path).
    """
    mp, mp_python, mp_vision = _mediapipe()
    options = face_landmarker_options(mp_python, mp_vision, face_landmarker_model_path(), output_face_blendshapes=True)
    with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
        for position, path in enumerate(frame_paths):
            if _frame_blendshapes(mp, landmarker, path) is not None:
                return position
    return None


def face_landmarker_model_path() -> Path:
    """MediaPipe's face_landmarker.task: MEDIAPIPE_FACE_LANDMARKER_PATH when set, else
    data/models/face_landmarker.task.

    Raises:
        FileNotFoundError: the variable is not set and the default file does not exist.
    """
    import os

    model_path_env = os.environ.get("MEDIAPIPE_FACE_LANDMARKER_PATH")
    if model_path_env:
        return Path(model_path_env)
    default_model = _ROOT / "data" / "models" / "face_landmarker.task"
    if not default_model.exists():
        raise FileNotFoundError(
            "Face Landmarker model not found.  Download from:\n"
            "  https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/latest/face_landmarker.task\n"
            f"and place it at {default_model} "
            "or set MEDIAPIPE_FACE_LANDMARKER_PATH."
        )
    return default_model


def face_landmarker_options(mp_python, mp_vision, model_path: Path, output_face_blendshapes: bool):
    """FaceLandmarkerOptions of preprocessing: one face, detection, presence and tracking
    confidence 0.3, IMAGE mode (each frame on its own)."""
    return mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        output_face_blendshapes=output_face_blendshapes,
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )


def _extract_with_task_api(mp, mp_python, mp_vision, frame_paths, N, max_stem, output_path, character_name):
    """Use the MediaPipe Task API (>= 0.10) for blendshape extraction."""
    model_path = face_landmarker_model_path()
    logger.info(f"Using Face Landmarker model: {model_path}")
    options = face_landmarker_options(mp_python, mp_vision, model_path, output_face_blendshapes=True)

    # Array indexed by frame stem, not by loop position, so that
    # blendshapes[stem_idx] always corresponds to frame {stem_idx:06d}.png.
    # Rows for deleted frames are filled by interpolation; they are never
    # accessed by the dataset.
    arr = np.zeros((max_stem + 1, N_BLENDSHAPES), dtype=np.float32)
    valid_mask = np.zeros(max_stem + 1, dtype=bool)
    failed_indices = []
    blendshape_names: Optional[List[str]] = None  # derived from first successful detection
    n_valid_count = 0

    with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
        for i, frame_path in enumerate(frame_paths):
            stem_idx = int(frame_path.stem)
            bs_list = _frame_blendshapes(mp, landmarker, frame_path)

            if bs_list is not None:
                # Capture name order from the model on first success.
                if blendshape_names is None:
                    blendshape_names = [c.category_name for c in bs_list]
                    if len(blendshape_names) != N_BLENDSHAPES:
                        raise ValueError(
                            f"MediaPipe returned {len(blendshape_names)} blendshapes, "
                            f"expected {N_BLENDSHAPES}.  Update N_BLENDSHAPES in "
                            "extract_blendshapes.py and config.BLENDSHAPE_DIM."
                        )
                    logger.info(
                        f"Blendshape names read from model ({len(blendshape_names)} total): "
                        + ", ".join(blendshape_names[:5]) + ", ..."
                    )

                arr[stem_idx] = np.array([c.score for c in bs_list], dtype=np.float32)
                valid_mask[stem_idx] = True
                n_valid_count += 1
            else:
                failed_indices.append(stem_idx)

            if (i + 1) % 500 == 0 or i == N - 1:
                logger.info(
                    f"  [{i+1}/{N}] valid={n_valid_count} ({100*n_valid_count/(i+1):.1f}%)"
                )

    n_failed = len(failed_indices)
    logger.info(
        f"Extraction complete: {N - n_failed}/{N} frames detected "
        f"({100*(N-n_failed)/N:.1f}%)"
    )

    if n_failed > 0:
        logger.info(f"Interpolating {n_failed} failed frames...")
        arr = _interpolate_failures(arr, valid_mask)
        # Count frames still all-zero after interpolation (truly unrecoverable).
        failed_idx_arr = np.array(failed_indices)
        truly_zero = int(np.all(arr[failed_idx_arr] == 0.0, axis=1).sum())
        if truly_zero > 0:
            raise ValueError(
                f"{truly_zero} frame(s) could not be recovered by interpolation and "
                "would be left as zero vectors, which will corrupt model training.  "
                "Re-examine the source video."
            )
        logger.info(f"All {n_failed} failed frames recovered by interpolation.")

    landmarks_dir = output_path.parent
    np.save(output_path, arr)
    logger.info(f"Saved blendshapes: {output_path}  shape={arr.shape}")

    # Save the name→index mapping so downstream code can verify the column order.
    if blendshape_names is not None:
        names_path = landmarks_dir / "blendshapes_names.json"
        names_path.write_text(json.dumps(blendshape_names, indent=2))
        logger.info(f"Saved blendshape names → {names_path}")

    # Save failed frame indices to the debug output directory.
    debug_dir = _ROOT / "output" / "debug" / "extract_blendshapes"
    debug_dir.mkdir(parents=True, exist_ok=True)
    failed_path = debug_dir / f"{character_name}_failed_frames.npy"
    np.save(failed_path, np.array(failed_indices, dtype=np.int32))
    if failed_indices:
        logger.info(f"Saved {len(failed_indices)} failed frame indices → {failed_path}")

    return output_path


def _failure_summary(
    failed_indices: np.ndarray,
    character_name: str,
    failed_path: Path,
) -> str:
    """
    Build a human-readable run-length summary of failed frame indices.
    Returns the summary as a string (caller decides whether to print/save).
    """
    if len(failed_indices) == 0:
        return "No failed frames."

    runs: list[tuple[int, int]] = []
    start = prev = int(failed_indices[0])
    for idx in failed_indices[1:]:
        idx = int(idx)
        if idx == prev + 1:
            prev = idx
        else:
            runs.append((start, prev))
            start = prev = idx
    runs.append((start, prev))

    lines = [f"{len(failed_indices)} failed frames in {len(runs)} run(s):"]
    for s, e in runs:
        span = f"frame {s}" if s == e else f"frames {s}\u2013{e}  ({e - s + 1} consecutive)"
        lines.append(f"  {span}")
    lines.append(
        f"\nTo browse: python -m flash_lips.scripts.tools.frame_viewer "
        f"--frames data/characters/{character_name}/frames "
        f"--indices output/debug/extract_blendshapes/{character_name}_failed_frames.npy"
    )
    return "\n".join(lines)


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

    # Any error propagates with its traceback (exit status 1).
    out = extract_blendshapes(
        character_name=args.name,
        data_root=args.data_root,
        overwrite=args.overwrite,
    )
    print(f"Done: {out}")

    debug_dir = _ROOT / "output" / "debug" / "extract_blendshapes"
    failed_path = debug_dir / f"{args.name}_failed_frames.npy"
    failed_indices = np.load(failed_path) if failed_path.exists() else np.array([], dtype=np.int32)
    summary = _failure_summary(failed_indices, args.name, failed_path)
    if failed_indices.size > 0:
        print(f"\n{summary}")
        report_path = debug_dir / f"{args.name}_failures.txt"
        report_path.write_text(summary)
        logger.info(f"Failure report saved → {report_path}")


if __name__ == "__main__":
    main()
