"""
Tests of the Stage 1 manual runner's helpers (scripts/tests/manual_test_runner_stage1.py)
and of character_loader's checkpoint names. Synthetic inputs; no model.

    .venv\\Scripts\\python.exe -m pytest scripts/tests/test_manual_runner_stage1.py -q --tb=short
"""

from pathlib import Path

import numpy as np
import pytest

from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG
from flash_lips.scripts.evaluation import metrics as M
from flash_lips.scripts.models.character_loader import editor_type_of, pick_visual_editor
from flash_lips.scripts.tests.manual_test_runner_stage1 import mouth_psnr, select_diverse_mouths
from flash_lips.scripts.tests.test_evaluation import _face_landmarks

MOUTH = slice(PIPELINE_CONFIG.MOUTH_ALL_START, PIPELINE_CONFIG.MOUTH_ALL_END)


def _base_mouth() -> np.ndarray:
    return _face_landmarks()[MOUTH].astype(np.float64)


def _reshaped(mouth: np.ndarray, matrix) -> np.ndarray:
    centre = mouth.mean(axis=0)
    return (mouth - centre) @ np.asarray(matrix, dtype=np.float64) + centre


def _faces(n_same: int, mouths, seed: int = 0) -> np.ndarray:
    """n_same faces with the real face's mouth and every other point moved at random,
    then one face per given mouth."""
    rng = np.random.RandomState(seed)
    base = _face_landmarks().astype(np.float64)
    others = np.ones(len(base), bool)
    others[MOUTH] = False
    faces = []
    for _ in range(n_same):
        face = base.copy()
        face[others] += rng.normal(0, 20, (others.sum(), 2))
        faces.append(face)
    for mouth in mouths:
        face = base.copy()
        face[MOUTH] = mouth
        faces.append(face)
    return np.stack(faces)


def test_diverse_mouths_are_chosen_by_the_mouth_points_alone():
    mouth = _base_mouth()
    distinct = [_reshaped(mouth, [[1.6, 0], [0, 0.6]]),
                _reshaped(mouth, [[0.7, 0], [0, 1.8]]),
                _reshaped(mouth, [[1, 0.5], [0, 1]])]
    landmarks = _faces(10, distinct)
    for seed in range(5):
        chosen = select_diverse_mouths(landmarks, range(len(landmarks)), 4, seed=seed)
        assert {10, 11, 12} <= set(chosen)
        assert len(set(chosen) & set(range(10))) == 1


def test_a_moved_and_larger_mouth_is_the_same_shape():
    mouth = _base_mouth()
    landmarks = _faces(0, [mouth, mouth * 1.5 + [30.0, -12.0], _reshaped(mouth, [[1.6, 0], [0, 0.6]])])
    for seed in range(5):
        chosen = select_diverse_mouths(landmarks, [0, 1, 2], 2, seed=seed)
        assert 2 in chosen and not {0, 1} <= set(chosen)


def test_more_mouths_than_candidates_is_refused():
    with pytest.raises(ValueError):
        select_diverse_mouths(_faces(3, []), [0, 1], 3, seed=0)


def test_mouth_psnr_counts_only_the_box_around_the_lips():
    _, lips = M.masks_of(_face_landmarks()[None], (256, 256))
    y0, y1, x0, x1 = M.mouth_boxes(lips)[0]
    assert y0 > 10
    target = np.random.RandomState(0).randint(0, 256, (256, 256, 3)).astype(np.uint8)

    outside = target.copy()
    outside[:10] = 255 - outside[:10]
    assert mouth_psnr(outside, target, lips[0]) == np.inf

    inside = target.copy()
    inside[y0:y1 + 1, x0:x1 + 1] //= 2
    expected = M.psnr(inside[None, y0:y1 + 1, x0:x1 + 1], target[None, y0:y1 + 1, x0:x1 + 1])[0]
    assert mouth_psnr(inside, target, lips[0]) == pytest.approx(expected)


@pytest.mark.parametrize("name, kind", [
    ("lipschange_ema_best.pt", "lipschange"),
    ("lipschange_latest_epoch003.pt", "lipschange"),
    ("visual_editor_best.pt", "stage1"),
    ("visual_editor_best_sync.pt", "stage1"),
])
def test_the_editor_kind_follows_the_file_name(name, kind):
    assert editor_type_of(Path("checkpoints") / name) == kind


def test_an_editor_file_of_another_name_is_refused():
    with pytest.raises(ValueError):
        editor_type_of(Path("model.pt"))


def test_pick_visual_editor_gives_the_kind_of_the_file_it_picks(tmp_path):
    (tmp_path / "lipschange_latest_epoch003.pt").touch()
    (tmp_path / "visual_editor_best.pt").touch()
    assert pick_visual_editor(tmp_path) == (tmp_path / "visual_editor_best.pt", "stage1")
    (tmp_path / "visual_editor_best.pt").unlink()
    assert pick_visual_editor(tmp_path) == (tmp_path / "lipschange_latest_epoch003.pt", "lipschange")
