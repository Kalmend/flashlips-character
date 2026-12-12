import numpy as np
import pytest
from flash_lips.scripts.evaluation.fan_repeat import difference


def _run(landmarks: np.ndarray) -> dict:
    faces = np.tile([10.0, 20.0, 200.0, 220.0, 0.99], (len(landmarks), 1))
    return {"faces": faces, "landmarks": landmarks}


def test_a_repeated_run_differs_by_nothing():
    landmarks = np.random.default_rng(0).uniform(50, 200, (5, 68, 2)).astype(np.float32)
    same = difference(_run(landmarks), _run(landmarks.copy()), opening_range=0.3)
    assert same["landmarks_px_max"] == 0 and same["boxes_px_max"] == 0
    assert same["frames_differing"] == 0 and same["opening_max"] == 0


def test_a_moved_frame_is_counted_and_a_shift_keeps_the_opening():
    landmarks = np.random.default_rng(0).uniform(50, 200, (5, 68, 2)).astype(np.float32)
    moved = landmarks.copy()
    moved[2] += 0.5
    d = difference(_run(landmarks), _run(moved), opening_range=0.3)
    assert d["landmarks_px_max"] == pytest.approx(0.5)
    assert d["frames_differing"] == 1
    # the opening is a ratio of distances, so a shift of every point leaves it as it was
    assert d["opening_max"] == pytest.approx(0, abs=1e-6)
