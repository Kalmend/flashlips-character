"""
Similarity transforms between point sets: the face alignment of preprocessing
(preprocessing/face_extraction.py) and the evaluation's comparisons of faces
(evaluation/mouth_metrics.py, evaluation/alignment.py) fit them the same way.
"""

from typing import Tuple

import numpy as np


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


def similarity_matrix(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """(T, 2, 3) similarity_transform as affine matrices [scale R | t], the form
    cv2.warpAffine takes: each frame's source points go to target ≈ M @ [x, y, 1]."""
    source = np.asarray(source, dtype=np.float64)
    target = np.broadcast_to(np.asarray(target, dtype=np.float64), source.shape)
    scale, rotation, translation = similarity_transform(source, target)
    return np.concatenate([scale[:, None, None] * rotation, translation[:, :, None]], axis=2)
