"""
Tests of EX-21's preview (scripts/evaluation/tools/validity_preview/): the checks that tie the
page to the run, the per-frame traces and the files it writes. Synthetic inputs; no model download.

    .venv\\Scripts\\python.exe -m pytest scripts/tests/test_validity_preview.py -q --tb=short
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG
from flash_lips.scripts.data.crop import Crop
from flash_lips.scripts.evaluation import metrics as M
from flash_lips.scripts.evaluation import validity as V
from flash_lips.scripts.evaluation.tools.validity_preview import build as VP
from flash_lips.scripts.evaluation.clip import HeldOutClip
from flash_lips.scripts.evaluation.config import SYNC_CONFIG, VALIDITY_CONFIG
from flash_lips.scripts.tests.test_evaluation import SKIN_LAB, _face_landmarks, _lab_to_rgb8

SPF = SYNC_CONFIG.SAMPLE_RATE // SYNC_CONFIG.FPS
S = VP.SETTINGS


def _clip(n: int = 4, open_px: float = 6.0) -> HeldOutClip:
    """A real face's landmarks on flat skin, the inner lips opened by open_px, with a tone."""
    lm = np.tile(_face_landmarks(), (n, 1, 1))
    lm[:, PIPELINE_CONFIG.LOWER_LIP_CENTER_IDX, 1] = lm[:, PIPELINE_CONFIG.UPPER_LIP_CENTER_IDX, 1] + open_px
    frames = np.tile(_lab_to_rgb8(SKIN_LAB), (n, 256, 256, 1))
    frames[:, 150:230, 90:170] = np.random.default_rng(0).integers(0, 256, (n, 80, 80, 3), dtype=np.uint8)
    t = np.arange(n * SPF) / SYNC_CONFIG.SAMPLE_RATE
    audio = (8000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
    return HeldOutClip(Path("clip"), np.arange(n), frames, lm.astype(np.float32), np.arange(n), audio, None, Path("clip.mp4"),
                       Crop.placed(PIPELINE_CONFIG.DEFAULT_FACE_ALIGNMENT, PIPELINE_CONFIG.DEFAULT_FACE_SIZE))


def _inputs(clip: HeldOutClip, change: V.Change, level: float, other: np.ndarray) -> VP.RunInputs:
    """A run that scored one version of the clip, as validity.MatrixRun records it."""
    masks = M.masks_of(clip.landmarks, clip.frames.shape[1:3])[0]
    picks = np.array([0, len(clip) - 1])
    frames, _, realised = V.apply_change(change, level, clip, masks, other)
    name = f"{change.key}_{level:g}"
    arrays = {"contact/frames": picks}
    if change.on_frames:
        arrays[f"contact/{name}"] = VP.contact_crop(frames[picks])
    report = {"cells": [{"name": name, "realised": json.loads(json.dumps(realised))}]}
    return VP.RunInputs(Path("run"), report, arrays, clip, masks, other)


# --------------------------------------------------------------------------- the checks

class TestCheckVersion:
    def test_a_version_made_as_the_run_made_it_passes(self):
        clip = _clip()
        change = V.CHANGE_BY_KEY["colour"]
        inputs = _inputs(clip, change, 4.0, clip.audio)
        frames, audio, realised = V.apply_change(change, 4.0, clip, inputs.masks, clip.audio)
        done = VP.check_version(inputs, change, 4.0, frames, audio, realised)
        assert any("contact frames identical" in d for d in done)
        assert any(d.startswith("realised delta_e_of_mean") for d in done)

    def test_one_pixel_off_in_a_contact_frame_raises(self):
        clip = _clip()
        change = V.CHANGE_BY_KEY["warp"]
        inputs = _inputs(clip, change, 0.7, clip.audio)
        frames, audio, realised = V.apply_change(change, 0.7, clip, inputs.masks, clip.audio)
        frames[0, VALIDITY_CONFIG.CONTACT_ROWS[0], VALIDITY_CONFIG.CONTACT_COLUMNS[0]] ^= 1
        with pytest.raises(RuntimeError, match="1 pixels"):
            VP.check_version(inputs, change, 0.7, frames, audio, realised)

    def test_a_realised_amount_unlike_the_runs_raises(self):
        clip = _clip()
        change = V.CHANGE_BY_KEY["delay"]
        inputs = _inputs(clip, change, 2.0, clip.audio)
        frames, audio, _ = V.apply_change(change, 2.0, clip, inputs.masks, clip.audio)
        with pytest.raises(RuntimeError, match="samples"):
            VP.check_version(inputs, change, 2.0, frames, audio, {"samples": 3 * SPF})

    def test_an_identity_level_that_changes_the_clip_raises(self):
        clip = _clip()
        change = V.CHANGE_BY_KEY["blur"]
        inputs = _inputs(clip, change, 0.0, clip.audio)
        frames = clip.frames.copy()
        frames[1, 0, 0] ^= 1
        with pytest.raises(RuntimeError, match="should leave the clip"):
            VP.check_version(inputs, change, 0.0, frames, clip.audio, {})


def test_source_status_names_a_file_changed_since_the_run():
    files = VP.VERSION_SOURCES
    recorded = {f: hashlib.sha256((VP._REPO_ROOT / f).read_bytes()).hexdigest() for f in files}
    recorded[files[0]] = "0" * 64
    status = {row["file"]: row["same"] for row in VP.source_status({"revision": {"sha256": recorded}})}
    assert status[files[0]] is False
    assert all(status[f] for f in files[1:])


def test_a_missing_run_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="matrix.json"):
        VP.load_run(tmp_path)


# --------------------------------------------------------------------------- traces

class TestLipGap:
    def test_the_warp_scales_the_gap_by_its_factor(self):
        clip = _clip(n=2, open_px=6.0)
        masks = M.masks_of(clip.landmarks, clip.frames.shape[1:3])[0]
        for factor in (0.5, 1.15):
            gap = VP.version_lip_gap(V.CHANGE_BY_KEY["warp"], factor, clip, masks)
            np.testing.assert_allclose(gap, factor * VP.lip_gap(clip.landmarks), atol=0.02)

    def test_the_freeze_holds_the_gap_of_every_period_th_frame(self):
        clip = _clip(n=7)
        clip.landmarks[:, PIPELINE_CONFIG.LOWER_LIP_CENTER_IDX, 1] += np.arange(7, dtype=np.float32)
        gap = VP.version_lip_gap(V.CHANGE_BY_KEY["freeze"], 3.0, clip, None)
        base = VP.lip_gap(clip.landmarks)
        np.testing.assert_array_equal(gap, base[[0, 0, 0, 3, 3, 3, 6]])

    def test_the_lag_shows_the_gap_of_k_frames_before(self):
        clip = _clip(n=7)
        clip.landmarks[:, PIPELINE_CONFIG.LOWER_LIP_CENTER_IDX, 1] += np.arange(7, dtype=np.float32)
        gap = VP.version_lip_gap(V.CHANGE_BY_KEY["lag"], 2.0, clip, None)
        base = VP.lip_gap(clip.landmarks)
        np.testing.assert_array_equal(gap, base[[0, 0, 0, 1, 2, 3, 4]])
        np.testing.assert_array_equal(VP.version_lip_gap(V.CHANGE_BY_KEY["lag"], 0.0, clip, None), base)


def test_a_run_from_before_a_change_existed_shows_the_changes_it_made():
    levels = {c.key: list(c.levels) for c in V.CHANGES if c.key != "lag"}
    assert [c.key for c in VP.run_changes({"settings": {"levels": levels}})] == list(levels)


def test_frame_level_of_a_full_scale_sine_and_of_silence():
    t = np.arange(4 * SPF) / SYNC_CONFIG.SAMPLE_RATE
    sine = (32767 * np.sin(2 * np.pi * 500 * t)).astype(np.int16)
    np.testing.assert_allclose(VP.frame_level_db(sine), 20 * np.log10(np.sqrt(0.5)), atol=0.05)
    np.testing.assert_array_equal(VP.frame_level_db(np.zeros(2 * SPF, np.int16)), S.LEVEL_FLOOR_DB)


def test_a_tone_lights_its_row_of_the_spectrogram():
    t = np.arange(SYNC_CONFIG.SAMPLE_RATE) / SYNC_CONFIG.SAMPLE_RATE
    tone = (16000 * np.sin(2 * np.pi * 2000 * t)).astype(np.int16)
    db = VP.spectrogram_db(tone)
    image = VP.spectrogram_image(db, float(db.max()))
    assert image.shape == (S.SPECTROGRAM_ROWS, db.shape[0], 3)
    brightest = int(image.sum(axis=2).mean(axis=1).argmax())
    expected = S.SPECTROGRAM_ROWS - 1 - 2000 / (SYNC_CONFIG.SAMPLE_RATE / 2) * S.SPECTROGRAM_ROWS
    assert abs(brightest - expected) <= 2


# --------------------------------------------------------------------------- video and page

def test_the_difference_panel_shows_changes_and_the_mask_edge():
    import cv2

    clip = _clip(n=1)
    mask = M.masks_of(clip.landmarks, clip.frames.shape[1:3])[0][0]
    inside = (mask > 0.5).astype(np.uint8)
    y, x = np.argwhere(cv2.erode(inside, np.ones((7, 7), np.uint8)) > 0)[0]
    base = clip.frames[0].copy()
    base[y, x] = 100
    version = base.copy()
    version[y, x, 1] = 110
    panel = VP.difference_panel(version, base, mask)
    assert panel[y, x].tolist() == [10 * S.DIFF_GAIN] * 3
    edge = cv2.morphologyEx(inside, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    assert edge.any() and np.all(panel[edge] == np.array(S.MASK_EDGE_RGB))
    rest = ~edge
    rest[y, x] = False
    assert not panel[rest].any()


def test_compose_lays_out_three_panels_and_even_sizes():
    clip = _clip(n=1)
    diff = np.zeros_like(clip.frames[0])
    out = VP.compose(clip.frames[0], clip.frames[0], diff)
    size, gap = 256, S.PANEL_GAP_PX
    assert out.shape == (size + gap + VP.zoom_height(size), 3 * size + 2 * gap, 3)
    assert out.shape[0] % 2 == 0 and out.shape[1] % 2 == 0
    np.testing.assert_array_equal(out[:size, :size], clip.frames[0])
    np.testing.assert_array_equal(out[:size, size + gap:2 * size + gap], clip.frames[0])


def test_write_mp4_holds_every_frame_and_the_audio(tmp_path):
    import av

    n = 10
    frames = np.random.default_rng(1).integers(0, 256, (n, 64, 96, 3), dtype=np.uint8)
    audio = np.zeros(n * SPF, dtype=np.int16)
    path = VP.write_mp4(tmp_path / "v.mp4", iter(frames), audio)
    with av.open(str(path)) as c:
        kinds = sorted(s.type for s in c.streams)
        decoded = sum(1 for _ in c.decode(video=0))
    assert kinds == ["audio", "video"]
    assert decoded == n


def test_the_page_carries_the_manifest_as_strict_json(tmp_path):
    manifest = {"values": {"psnr": float("inf"), "delta": float("-inf"), "x": 1.5}, "text": "</script>"}
    page = VP.render_page(manifest, tmp_path / "index.html").read_text(encoding="utf-8")
    assert "__MANIFEST__" not in page
    start = page.index('id="manifest">') + len('id="manifest">')
    data = json.loads(page[start:page.index("</script>", start)].replace("<\\/", "</"))
    assert data == {"values": {"psnr": None, "delta": None, "x": 1.5}, "text": "</script>"}
