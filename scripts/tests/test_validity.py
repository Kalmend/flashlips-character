"""
Tests of EX-21's perturbations and matrix logic (scripts/evaluation/perturbations.py,
validity.py). Synthetic inputs with known answers; no model download.

    .venv\\Scripts\\python.exe -m pytest scripts/tests/test_validity.py -q --tb=short
"""

import json
import subprocess

import numpy as np
import pytest
import torch

from flash_lips.scripts.evaluation import metrics as M
from flash_lips.scripts.evaluation import mouth_metrics as MM
from flash_lips.scripts.evaluation import perturbations as P
from flash_lips.scripts.evaluation import validity as V
from flash_lips.scripts.evaluation.config import (MEDIAPIPE_MOUTH_CONFIG, MOUTH_CONFIG, SYNC_CONFIG,
                                                  VALIDITY_CONFIG as CFG)
from flash_lips.scripts.tests.test_evaluation import SKIN_LAB, _face_landmarks, _lab_to_rgb8

SPF = P.SAMPLES_PER_FRAME


@pytest.fixture
def face():
    """A real face's InsightFace landmarks with the editor's masks, on two flat skin frames."""
    lm = np.tile(_face_landmarks(), (2, 1, 1))
    mouth, lips = M.masks_of(lm, (256, 256))
    frames = np.tile(_lab_to_rgb8(SKIN_LAB), (2, 256, 256, 1))
    return frames, lm, mouth, lips


def _ramp(n: int = 1) -> np.ndarray:
    """Frames whose grey level is the row number: a row's value says where it came from."""
    rows = np.arange(256, dtype=np.uint8)[:, None, None]
    return np.tile(np.broadcast_to(rows, (256, 256, 3)), (n, 1, 1, 1)).copy()


# --------------------------------------------------------------------------- colour

class TestColourShift:
    def test_the_pixels_move_by_the_intended_delta_e(self, face):
        frames, _, mouth, _ = face
        out = P.colour_shift(frames, mouth, 4.0)
        inside = mouth > 0.5
        before = M.rgb_to_lab(frames[0])[inside[0]]
        after = M.rgb_to_lab(out[0])[inside[0]]
        shift = (after - before).mean(0)
        np.testing.assert_allclose(shift, 4.0 * np.asarray(CFG.COLOUR_DIRECTION), atol=0.3)
        assert np.linalg.norm(shift) == pytest.approx(4.0, abs=0.3)
        per_pixel = np.linalg.norm(after - before, axis=1)
        assert np.all(np.abs(per_pixel - 4.0) < 0.6)  # 8-bit rounding only
        realised = V.realised_colour_shift(out, frames, mouth)
        assert realised["delta_e_of_mean"] == pytest.approx(4.0, abs=0.3)

    def test_outside_the_mask_nothing_changes(self, face):
        frames, _, mouth, _ = face
        out = P.colour_shift(frames, mouth, 8.0)
        np.testing.assert_array_equal(out[mouth <= 0.5], frames[mouth <= 0.5])

    def test_the_seam_metric_reads_the_shift_inside_only(self, face):
        frames, lm, mouth, lips = face
        out = P.colour_shift(frames, mouth, 2.0)
        seam = M.seam_colour(out, frames, mouth, lips, lm)
        assert seam["de_inside"] == pytest.approx(2.0, abs=0.3)
        assert seam["de_outside"] == 0.0

    def test_zero_is_the_identity_and_bad_arguments_raise(self, face):
        frames, _, mouth, _ = face
        np.testing.assert_array_equal(P.colour_shift(frames, mouth, 0.0), frames)
        with pytest.raises(ValueError, match="negative"):
            P.colour_shift(frames, mouth, -1.0)
        with pytest.raises(ValueError, match="unit length"):
            P.colour_shift(frames, mouth, 1.0, direction=(1.0, 1.0, 0.0))


# --------------------------------------------------------------------------- audio

class TestAudio:
    def test_the_delay_moves_samples_by_k_frames(self):
        audio = (np.arange(30 * SPF) % 30000).astype(np.int16) + 1
        for k in (1, 4, 20):
            out = P.delay_audio(audio, k)
            assert out.shape == audio.shape and out.dtype == np.int16
            np.testing.assert_array_equal(out[k * SPF:], audio[:-k * SPF])
            assert not out[:k * SPF].any()
        np.testing.assert_array_equal(P.delay_audio(audio, 0), audio)
        with pytest.raises(ValueError):
            P.delay_audio(audio, -1)
        with pytest.raises(ValueError):
            P.delay_audio(audio, 30)

    def test_replacement_takes_whole_blocks_and_nests(self):
        n = 260  # 11 blocks of 25 frames, the last one short
        audio = np.ones(n * SPF, dtype=np.int16)
        other = np.full(n * SPF + 100, 7, dtype=np.int16)
        masks = {}
        for p in CFG.REPLACED_FRACTIONS:
            out, replaced = P.replace_audio(audio, other, p)
            masks[p] = replaced
            np.testing.assert_array_equal(out == 7, np.repeat(replaced, SPF))
            blocks = replaced[:250].reshape(-1, CFG.REPLACEMENT_BLOCK_FRAMES)
            assert np.all(blocks.all(1) | ~blocks.any(1))  # whole blocks
        assert not masks[0.0].any() and masks[1.0].all()
        for small, large in zip(CFG.REPLACED_FRACTIONS[:-1], CFG.REPLACED_FRACTIONS[1:]):
            assert np.all(masks[large] | ~masks[small])
        assert masks[0.5].mean() == pytest.approx(0.5, abs=1.0 / 11)
        with pytest.raises(ValueError, match="needs"):
            P.replace_audio(audio, other[:100], 0.5)
        with pytest.raises(ValueError):
            P.replace_audio(audio, other, 1.5)


# --------------------------------------------------------------------------- warp

class TestLipWarp:
    @pytest.mark.parametrize("factor", CFG.WARP_FACTORS)
    def test_pixels_outside_the_region_are_unchanged(self, face, factor):
        _, lm, mouth, _ = face
        frame = np.random.RandomState(0).randint(0, 256, (256, 256, 3)).astype(np.uint8)
        out, region = P.lip_warp_frame(frame, lm[0], mouth[0], factor)
        np.testing.assert_array_equal(region, mouth[0] > 0.5)
        np.testing.assert_array_equal(out[~region], frame[~region])
        if factor == 1.0:
            np.testing.assert_array_equal(out, frame)

    @pytest.mark.parametrize("factor", [0.5, 0.7, 1.15])
    def test_rows_near_the_lips_are_scaled_about_the_mouth_centre(self, face, factor):
        _, lm, mouth, _ = face
        frame = _ramp()[0]
        out, _ = P.lip_warp_frame(frame, lm[0], mouth[0], factor)
        cx, cy = P.mouth_centres(lm[:1])[0]
        column = out[:, int(round(cx)), 0].astype(float)
        for dy in (-8, -4, 4, 8):
            y = int(round(cy + dy))
            assert column[y] == pytest.approx(cy + (y - cy) / factor, abs=0.6)

    def test_rows_keep_their_order(self, face):
        _, lm, mouth, _ = face
        out = P.lip_warp(_ramp(1), lm[:1], mouth[:1], 0.5)[0]
        assert np.all(np.diff(out[:, :, 0].astype(int), axis=0) >= 0)

    @pytest.mark.parametrize("factor", [0.5, 0.85, 1.15])
    def test_points_move_with_the_pixels(self, face, factor):
        _, lm, mouth, _ = face
        cx, cy = P.mouth_centres(lm[:1])[0]
        near = np.array([[cx, cy - 4.0], [cx + 3.0, cy + 6.0]])
        far = np.array([[5.0, 5.0], [250.0, 30.0]])  # outside the mouth mask
        moved = P.warp_points(np.vstack([near, far]), lm[0], mouth[0], factor)
        np.testing.assert_allclose(moved[:2, 1], cy + factor * (near[:, 1] - cy), atol=1e-3)
        np.testing.assert_array_equal(moved[:2, 0], near[:, 0])
        np.testing.assert_allclose(moved[2:], far, atol=1e-6)
        # the warped ramp shows each point's source row at its new row
        out, _ = P.lip_warp_frame(_ramp()[0], lm[0], mouth[0], factor)
        for (x, y), (_, y_out) in zip(near, moved[:2]):
            assert out[int(round(y_out)), int(round(x)), 0] == pytest.approx(y, abs=0.5 / factor + 0.6)
        np.testing.assert_array_equal(P.warp_points(near, lm[0], mouth[0], 1.0), near)

    def test_the_geometric_opening_ratio_is_the_factor(self, face):
        _, lm, mouth, _ = face
        cx, cy = P.mouth_centres(lm[:1])[0]
        fan = np.zeros((2, 68, 2))
        fan[:, MOUTH_CONFIG.EYE_OUTER_LEFT] = (40.0, 5.0)
        fan[:, MOUTH_CONFIG.EYE_OUTER_RIGHT] = (216.0, 5.0)
        mp = np.zeros((2, 8, 2))
        mp[:, 6], mp[:, 7] = (40.0, 5.0), (216.0, 5.0)
        for i, (upper, lower) in enumerate(zip(MOUTH_CONFIG.INNER_UPPER, MOUTH_CONFIG.INNER_LOWER)):
            fan[:, upper], fan[:, lower] = (cx - 6 + 6 * i, cy - 3.0), (cx - 6 + 6 * i, cy + 4.0)
            mp[:, i], mp[:, 3 + i] = (cx - 6 + 6 * i, cy - 2.0), (cx - 6 + 6 * i, cy + 5.0)
        for factor in (0.5, 1.0, 1.15):
            ratios = V.geometric_opening(fan, mp, lm, mouth, factor)
            assert ratios["geometric_opening_ratio"] == pytest.approx(factor, abs=1e-3)
            assert ratios["geometric_mp_opening_ratio"] == pytest.approx(factor, abs=1e-3)

    def test_a_region_without_room_to_fall_off_raises(self, face):
        _, lm, _, _ = face
        cy = int(P.mouth_centres(lm[:1])[0, 1])
        band = np.zeros((256, 256), dtype=np.float32)
        band[cy - 3:cy + 4] = 1.0
        with pytest.raises(ValueError, match="folds"):
            P.lip_warp_frame(_ramp()[0], lm[0], band, 0.5)
        with pytest.raises(ValueError, match="positive"):
            P.lip_warp_frame(_ramp()[0], lm[0], band, 0.0)


# --------------------------------------------------------------------------- sharpness and time

class TestBlurJpegFreeze:
    def test_blur_changes_only_the_mask_and_softens_it(self, face):
        _, _, mouth, _ = face
        noise = np.random.RandomState(1).randint(60, 200, (2, 256, 256, 3)).astype(np.uint8)
        np.testing.assert_array_equal(P.blur_mouth(noise, mouth, 0.0), noise)
        out = P.blur_mouth(noise, mouth, 2.0)
        np.testing.assert_array_equal(out[mouth <= 0.5], noise[mouth <= 0.5])
        deep = P.feather_weight(mouth[0]) >= 1.0
        assert out[0][deep].std() < 0.5 * noise[0][deep].std()

    def test_the_feather_rises_from_the_edge(self, face):
        _, _, mouth, _ = face
        w = P.feather_weight(mouth[0])
        assert np.all(w[mouth[0] <= 0.5] == 0) and w.max() == 1.0
        assert 0 < w[mouth[0] > 0.5].min() < 0.1

    def test_jpeg_loses_more_at_lower_quality(self):
        frames = np.random.RandomState(2).randint(0, 256, (2, 64, 64, 3)).astype(np.uint8)
        q95, q15 = P.jpeg(frames, 95), P.jpeg(frames, 15)
        assert q95.shape == frames.shape and q95.dtype == np.uint8
        assert M.psnr(q95, frames).mean() > M.psnr(q15, frames).mean()

    def test_the_freeze_holds_the_mouth_of_every_nth_frame(self, face):
        _, lm, mouth, _ = face
        frames = np.stack([np.full((256, 256, 3), 10 * t, dtype=np.uint8) for t in range(7)])
        lms, masks = np.tile(lm[:1], (7, 1, 1)), np.tile(mouth[:1], (7, 1, 1))
        np.testing.assert_array_equal(P.freeze_mouth(frames, lms, masks, 1), frames)
        out = P.freeze_mouth(frames, lms, masks, 3)
        deep = P.feather_weight(masks[0]) >= 1.0
        outside = masks[0] <= 0.5
        for t in range(7):
            held = 3 * (t // 3)
            assert np.all(out[t][deep] == 10 * held)
            assert np.all(out[t][outside] == 10 * t)

    def test_the_lag_shows_the_mouth_of_k_frames_before(self, face):
        _, lm, mouth, _ = face
        frames = np.stack([np.full((256, 256, 3), 10 * t, dtype=np.uint8) for t in range(7)])
        lms, masks = np.tile(lm[:1], (7, 1, 1)), np.tile(mouth[:1], (7, 1, 1))
        np.testing.assert_array_equal(P.lag_mouth(frames, lms, masks, 0), frames)
        deep = P.feather_weight(masks[0]) >= 1.0
        outside = masks[0] <= 0.5
        for k in CFG.LAG_FRAMES[1:]:
            out = P.lag_mouth(frames, lms, masks, k)
            for t in range(7):
                assert np.all(out[t][deep] == 10 * max(t - k, 0))  # the first k frames show frame 0's
                assert np.all(out[t][outside] == 10 * t)

    def test_the_lagged_mouth_is_placed_on_the_frames_own(self, face):
        """A head that moves: the mouth taken from the frame before is moved so that its
        centre lies on this frame's mouth centre, as the freeze places it."""
        _, lm, mouth, _ = face
        lms = np.stack([lm[0], lm[0] + np.float32([4.0, 2.0])])
        masks = M.masks_of(lms, (256, 256))[0]
        frames = _ramp(2)
        frames[1] = 0
        out = P.lag_mouth(frames, lms, masks, 1)
        np.testing.assert_array_equal(out, P.freeze_mouth(frames, lms, masks, 2))
        deep = P.feather_weight(masks[1]) >= 1.0
        rows = np.nonzero(deep)[0]
        np.testing.assert_array_equal(out[1][deep][:, 0], rows - 2)  # the ramp's rows, moved down 2 px

    def test_a_lag_outside_the_clip_raises(self, face):
        _, lm, mouth, _ = face
        frames = np.zeros((3, 256, 256, 3), dtype=np.uint8)
        lms, masks = np.tile(lm[:1], (3, 1, 1)), np.tile(mouth[:1], (3, 1, 1))
        for lag in (-1, 3):
            with pytest.raises(ValueError, match="lag"):
                P.lag_mouth(frames, lms, masks, lag)

    def test_dither_moves_each_value_by_at_most_one_level(self):
        frames = np.random.RandomState(3).randint(0, 256, (2, 32, 32, 3)).astype(np.uint8)
        frames[0, 0, 0] = (0, 255, 0)
        out = P.dither(frames)
        change = out.astype(int) - frames.astype(int)
        assert np.abs(change).max() == 1 and (change != 0).mean() > 0.5
        assert out.dtype == np.uint8


# --------------------------------------------------------------------------- MediaPipe opening

def test_the_lips_energy_pools_to_the_mouth_sharpness(face):
    """sharpness_energy's per-frame sums, pooled, are mouth_sharpness exactly; an empty mask
    is refused."""
    frames, _, _, lips = face
    textured = np.random.RandomState(0).randint(0, 256, frames.shape).astype(np.uint8)
    energy, pixels = M.sharpness_energy(textured, lips)
    assert energy.shape == pixels.shape == (2,)
    np.testing.assert_array_equal(pixels, (lips > 0.5).sum((1, 2)))
    assert M.pooled_sharpness(energy, pixels) == M.mouth_sharpness(textured, lips)
    with pytest.raises(ValueError, match="no pixel"):
        M.pooled_sharpness(energy, np.zeros(2, dtype=np.int64))


def test_mediapipe_opening_is_the_gap_over_the_eye_distance():
    points = np.zeros((1, 478, 2), dtype=np.float32)
    points[0, MEDIAPIPE_MOUTH_CONFIG.EYE_OUTER_LEFT] = (60, 100)
    points[0, MEDIAPIPE_MOUTH_CONFIG.EYE_OUTER_RIGHT] = (180, 100)
    for k, (up, low) in enumerate(zip(MEDIAPIPE_MOUTH_CONFIG.INNER_UPPER, MEDIAPIPE_MOUTH_CONFIG.INNER_LOWER)):
        points[0, up] = (110 + 10 * k, 190)
        points[0, low] = (110 + 10 * k, 202)
    np.testing.assert_allclose(M.mediapipe_mouth_opening(points), [12.0 / 120.0], rtol=1e-6)


# --------------------------------------------------------------------------- bootstrap and summaries

class TestBootstrap:
    def test_blocks_are_consecutive_and_cover_the_clip_length(self):
        r = V.block_resamples(230, 225, block=50, resamples=20, seed=4)
        assert r.frames.shape == (20, 230) and r.windows.shape == (20, 225)
        assert r.frames.min() >= 0 and r.frames.max() < 230 and r.windows.max() < 225
        assert np.all(np.diff(r.frames[:, :50], axis=1) == 1)
        again = V.block_resamples(230, 225, block=50, resamples=20, seed=4)
        np.testing.assert_array_equal(again.frames, r.frames)
        with pytest.raises(ValueError):
            V.block_resamples(40, 35, block=50)

    def test_diff_and_interval_handle_infinity(self):
        assert V.diff(np.inf, np.inf) == 0.0 and V.diff(3.0, 1.0) == 2.0
        assert V.diff(np.inf, 1.0) == np.inf
        assert V.interval(np.full(10, np.inf)) == (np.inf, np.inf)
        lo, hi = V.interval(np.arange(1001, dtype=float))
        assert lo == pytest.approx(25.0) and hi == pytest.approx(975.0)


def _series(opening: np.ndarray) -> dict:
    """mouth_metrics.frame_series of a mouth whose every reading follows its opening."""
    n = len(opening)
    series = {}
    for prefix in ("fan_", "mp_"):
        series.update({prefix + "opening": opening, prefix + "width": 0.7 + 0.3 * opening,
                       prefix + "aspect": 3.0 - 6.0 * opening, prefix + "area": 0.5 * opening})
    series["blendshapes"] = np.stack([2 * opening, 0.6 - opening] + [np.full(n, 0.1)] * 18, 1)
    series["teeth"], series["cavity"] = 2 * opening, opening
    series["lip_lab"] = np.tile([50.0, 20.0, 10.0], (n, 1))
    series["flicker"] = np.concatenate([[np.nan], 10 * np.abs(np.diff(opening))])
    return series


def _reader(truth_fan_opening, truth_mp_opening):
    reader = V.Reader.__new__(V.Reader)
    reader.truth_fan_opening = np.asarray(truth_fan_opening, dtype=np.float64)
    reader.truth_mp_opening = np.asarray(truth_mp_opening, dtype=np.float64)
    reader.truth_series = _series(reader.truth_fan_opening)
    reader.sealed = MM.sealed_below(reader.truth_series)
    n = len(reader.truth_fan_opening)
    reader.truth_sharpness = (np.linspace(1000.0, 2000.0, n), np.full(n, 400, dtype=np.int64))
    return reader


def _reading(n=60, scale=1.0, seed=0):
    rng = np.random.RandomState(seed)
    opening = rng.uniform(0.02, 0.2, n)
    windows = n - SYNC_CONFIG.WINDOW_FRAMES
    distances = rng.uniform(9, 11, (windows, 2 * SYNC_CONFIG.VSHIFT + 1))
    distances[:, SYNC_CONFIG.VSHIFT] -= 3  # in sync at offset 0
    per_frame = {k: rng.uniform(0, 1, n) for k in ("lmd", "de_inside", "de_outside") + V._IMAGE}
    per_frame["fan_opening"] = scale * opening
    per_frame["mp_opening"] = scale * opening
    # The lips as sharp as _reader's clip, times scale
    per_frame["sharpness_energy"] = scale * np.linspace(1000.0, 2000.0, n)
    per_frame["sharpness_pixels"] = np.full(n, 400, dtype=np.int64)
    per_frame.update({f"out/{k}": v for k, v in _series(scale * opening).items()})
    per_frame.update({"pair/contour": rng.uniform(0, 2, n), "pair/mp_contour": rng.uniform(0, 2, n),
                      "pair/sync_visual": rng.uniform(0, 5, windows), "pair/lip_de": rng.uniform(0, 1, n),
                      "pair/lip_shift": rng.uniform(-1, 1, (n, 3)), "pair/ssim_mask": rng.uniform(0.9, 1, n)})
    return V.Reading({}, distances, np.zeros((n, 68, 2), np.float32), np.zeros((n, 8, 2), np.float32),
                     per_frame, 0.0), opening


class TestReader:
    def test_summaries_follow_the_harness_and_the_check_catches_a_mismatch(self):
        reading, opening = _reading(scale=0.8)
        reader = _reader(opening, opening)
        values = reader.summarise(reading)
        assert values["opening_ratio"] == pytest.approx(0.8)
        assert values["mp_opening_ratio"] == pytest.approx(0.8)
        assert values["opening_corr"] == pytest.approx(1.0)
        assert values["offset"] == 0.0 and values["sync_c"] > 2.0
        # The mouth's other metrics: every reading follows the opening, scaled by 0.8
        assert values["area_ratio"] == pytest.approx(0.8) and values["mp_peak_ratio"] == pytest.approx(0.8)
        assert values["velocity_std_ratio"] == pytest.approx(0.8) and values["bs_std_ratio"] == pytest.approx(0.8)
        assert values["width_corr"] == pytest.approx(1.0) and values["lag"] == 0.0
        assert values["teeth_ratio"] == pytest.approx(0.8) and values["flicker_ratio"] == pytest.approx(0.8)
        assert values["sharpness_ratio"] == pytest.approx(0.8)
        reading.report = {
            "sync": {"lse_c": values["sync_c"], "lse_d": values["sync_d"], "offset": 0},
            "mouth": {k: values[k] for k in ("opening_ratio", "opening_std_ratio", "opening_corr", "lmd")},
            "seam": {"de_inside": values["de_inside"], "de_outside": values["de_outside"]},
            "mouth_blur_matched": {"sharpness_ratio": values["sharpness_ratio"]},
            "image": {k: values[k] for k in V._IMAGE},
        }
        for key, block, name in MM.REPORTED:
            reading.report.setdefault(block, {})[name] = values[key]
        reader.check(reading)
        reading.report["mouth"]["opening_ratio"] = 0.9
        with pytest.raises(RuntimeError, match="reproduce"):
            reader.check(reading)
        reading.report["mouth"]["opening_ratio"] = values["opening_ratio"]
        reading.report["mouth_motion_mediapipe"]["lag"] = 1.0
        with pytest.raises(RuntimeError, match="mp_lag"):
            reader.check(reading)
        reading.report["mouth_motion_mediapipe"]["lag"] = values["mp_lag"]
        reading.report["mouth_blur_matched"]["sharpness_ratio"] = 0.7
        with pytest.raises(RuntimeError, match="sharpness_ratio"):
            reader.check(reading)

    def test_the_sharpness_ratio_of_a_resample_pools_its_own_frames(self):
        """Over a resample, the output's lips energy over the clip's on the same frames, each
        pooled over its pixels, as score.blur_matched divides the whole clip's."""
        reading, opening = _reading()
        reader = _reader(opening, opening)
        reading.per_frame["sharpness_energy"] = np.where(np.arange(60) < 30, 500.0, 3000.0)
        truth, pixels = reader.truth_sharpness
        frames = np.array([0, 1, 2, 40, 41, 41])
        expected = reading.per_frame["sharpness_energy"][frames].sum() / truth[frames].sum()
        got = reader.summarise(reading, frames, np.arange(len(reading.distances)))["sharpness_ratio"]
        assert got == pytest.approx(expected, rel=1e-12)
        whole = M.pooled_sharpness(reading.per_frame["sharpness_energy"], pixels) / M.pooled_sharpness(truth, pixels)
        assert reader.summarise(reading)["sharpness_ratio"] == whole

    def test_a_reading_cached_before_the_lips_sharpness_is_refused(self):
        reading, opening = _reading()
        del reading.per_frame["sharpness_energy"]
        with pytest.raises(RuntimeError, match="sharpness.*--fresh"):
            _reader(opening, opening).check(reading)

    def test_a_reading_cached_before_the_mouths_other_metrics_is_refused(self):
        reading, opening = _reading()
        reading.per_frame = {k: v for k, v in reading.per_frame.items() if "/" not in k}
        with pytest.raises(RuntimeError, match="--fresh"):
            _reader(opening, opening).check(reading)

    def test_a_resample_reads_frame_to_frame_changes_at_its_own_frames(self):
        """A resampled frame f is compared with f - 1, as in the clip, wherever the block
        lands: a resample of the clip in order reads as the clip."""
        reading, opening = _reading(scale=0.8)
        reader = _reader(opening, opening)
        whole = reader.summarise(reading)
        frames = np.concatenate([np.arange(30, 60), np.arange(0, 30)])
        again = reader.summarise(reading, frames, np.arange(len(reading.distances)))
        for key in ("velocity_std_ratio", "mp_velocity_corr", "flicker_ratio", "area_ratio", "lag"):
            assert again[key] == pytest.approx(whole[key], rel=1e-6), key

    def test_a_reading_survives_the_cache(self, tmp_path):
        reading, _ = _reading()
        reading.report = {"sync": {"lse_c": 1.5}}
        reading.save(tmp_path / "r.npz")
        back = V.Reading.load(tmp_path / "r.npz")
        assert back.report == reading.report
        np.testing.assert_array_equal(back.distances, reading.distances)
        assert set(back.per_frame) == set(reading.per_frame)
        np.testing.assert_array_equal(back.per_frame["out/blendshapes"], reading.per_frame["out/blendshapes"])

    def test_the_noise_floor_is_at_least_one_frame_for_the_offset(self):
        reading, opening = _reading()
        second, _ = _reading(seed=0)
        second.per_frame["fan_opening"] = second.per_frame["fan_opening"] * 1.01
        reader = _reader(opening, opening)
        floor, arrays = V.noise_floor(reader, reading, reading, second, V.block_resamples(60, 55, resamples=50))
        assert floor["offset"]["half_width"] == 1.0
        assert floor["opening_ratio"]["second_delta"] == pytest.approx(0.01)
        assert floor["opening_ratio"]["half_width"] >= 0.01
        assert arrays["clean"].shape == (50, len(V.KEYS))
        assert floor["lag"]["half_width"] == floor["mp_lag"]["half_width"] == 1.0


# --------------------------------------------------------------------------- criteria

# The mouth's other metrics that read 1 on the unchanged clip (correlations, ratios, SSIM)
_DETAIL_AT_ONE = tuple(k for k, _, _ in MM.METRICS if k.endswith(("_corr", "_ratio", "closure_recall", "ssim_mask")))


def _ideal_cells():
    """Readings that pass every criterion: each metric moves as the tickets expect and
    stays put otherwise."""
    clean = {k: 0.0 for k in V.KEYS}
    clean.update(sync_c=8.0, sync_d=6.6, opening_ratio=1.0, opening_std_ratio=1.0, opening_corr=1.0,
                 mp_opening_ratio=1.0, mp_opening_std_ratio=1.0, mp_opening_corr=1.0,
                 psnr=np.inf, ssim=1.0, lpips=0.0, psnr_mouth=np.inf, ssim_mouth=1.0, lpips_mouth=0.0)
    clean.update({k: 1.0 for k in _DETAIL_AT_ONE})
    clean.update(sharpness_ratio=1.0)
    cells = {}
    for change in V.CHANGES:
        for i, level in enumerate(change.levels):
            v = dict(clean)
            away = 0.0
            if level != change.identity:
                away = (i + 1) / len(change.levels) if change.identity is None else abs(level - change.identity) + 0.1
                if change.on_frames:
                    v.update(psnr=40 - 5 * away, psnr_mouth=40 - 5 * away, ssim=1 - 0.05 * away,
                             ssim_mouth=1 - 0.05 * away, lpips=0.05 * away, lpips_mouth=0.05 * away)
                    if change.key in ("warp", "colour", "blur", "jpeg"):
                        v.update(ssim_mask=1 - 0.05 * away)
                if change.key in ("warp", "freeze", "lag"):
                    v.update({k: 0.5 * away for k in ("contour", "mp_contour", "sync_visual")})
            if change.key == "warp":
                v.update(opening_ratio=level, mp_opening_ratio=level, opening_std_ratio=level, lmd=3 * abs(level - 1))
            elif change.key == "colour":
                v.update(de_inside=level)
            elif change.key == "delay":
                v.update(offset=-level if level <= SYNC_CONFIG.VSHIFT else 3.0)
                if level > SYNC_CONFIG.VSHIFT:
                    v.update(sync_c=2.0, sync_d=9.0)
            elif change.key == "replace":
                v.update(sync_c=8.0 - 6 * level, sync_d=6.6 + 2 * level)
            elif change.key == "freeze":
                v.update(opening_corr=1.0 - 0.05 * (level - 1), opening_std_ratio=1.0 - 0.02 * (level - 1),
                         sync_c=8.0 - 0.4 * (level - 1))
            # The mouth's other metrics (EX-23)
            if change.key == "warp":
                v.update({k: level for k in V._both("area_ratio", "area_std_ratio", "velocity_std_ratio", "peak_ratio")
                          + ("bs_std_ratio",)})
                v.update({k: 2.0 - level for k in V._both("aspect_std_ratio")})
            elif change.key == "colour":
                v.update(lip_de=level)
            elif change.key == "blur":
                v.update(flicker_ratio=1 - 0.05 * away, teeth_ratio=1 - 0.05 * away, sharpness_ratio=1 - 0.2 * away)
            elif change.key == "freeze":
                v.update({k: 1 - 0.05 * away for k in V._both("width_corr", "aspect_corr", "area_corr",
                                                              "velocity_corr", "closure_recall")
                          + ("bs_corr", "flicker_ratio", "teeth_corr", "cavity_corr")})
            elif change.key == "lag":
                v.update({k: 1 - 0.05 * away for k in V._both("width_corr", "aspect_corr", "area_corr",
                                                              "closure_recall")
                          + ("bs_corr", "teeth_corr", "cavity_corr")})
                v.update(lag=level, mp_lag=level)
            cells[(change.key, level)] = v
    floor = {k: {"half_width": 0.01} for k in V.KEYS}
    floor["offset"]["half_width"] = 1.0
    floor["psnr"]["half_width"] = floor["psnr_mouth"]["half_width"] = np.inf
    return cells, clean, floor


class TestCriteria:
    def test_ideal_readings_pass_everything(self):
        cells, clean, floor = _ideal_cells()
        checks = V.criteria(cells, clean, floor)
        failed = [c.detail for c in checks if not c.passed]
        assert not failed, failed
        verdicts = V.verdicts(checks)
        assert {v["verdict"] for v in verdicts.values()} == {"passes"}
        assert not verdicts["de_outside"]["calibration_tested"]
        heat = V.cross_sensitivity(cells, clean, floor)
        assert heat["blur"]["opening_ratio"]["role"] == "flat" and heat["blur"]["opening_ratio"]["ratio"] == 0
        assert heat["warp"]["opening_ratio"]["role"] == "move"
        assert heat["lag"]["opening_ratio"]["role"] == "free"
        assert verdicts["lag"]["calibration_tested"] and verdicts["lip_de"]["calibration_tested"]

    def test_every_metric_a_change_should_move_has_a_direction(self):
        moves = {(change, metric) for change, metrics in V.SHOULD_MOVE.items() for metric in metrics}
        assert {(spec.change, spec.metric) for spec in V.monotone_checks()} == moves
        for change in V.CHANGES:
            assert not set(V.SHOULD_MOVE[change.key]) & set(V.SHOULD_STAY_FLAT[change.key]), change.key
            assert set(V.SHOULD_MOVE[change.key]) | set(V.SHOULD_STAY_FLAT[change.key]) <= set(V.JUDGED)

    def test_every_judged_metric_of_the_mouth_is_expected_somewhere(self):
        for key, _, family in MM.METRICS:
            roles = {V.role(change.key, key) for change in V.CHANGES}
            assert (family != "") == (key in V.JUDGED), key
            if family:
                assert "flat" in roles, key  # criterion 3 at least

    def test_a_lag_read_off_by_more_than_a_frame_fails(self):
        cells, clean, floor = _ideal_cells()
        cells[("lag", 4.0)]["mp_lag"] = 2.0
        verdicts = V.verdicts(V.criteria(cells, clean, floor))
        assert verdicts["mp_lag"]["verdict"] == "fails" and verdicts["lag"]["verdict"] == "passes"
        (failure,) = verdicts["mp_lag"]["failures"]
        assert failure["criterion"] == 2

    def test_lip_colour_must_read_the_injected_shift(self):
        cells, clean, floor = _ideal_cells()
        for level in V.CHANGE_BY_KEY["colour"].levels:
            cells[("colour", level)]["lip_de"] = 0.5 * level  # moves, but half as far
        verdicts = V.verdicts(V.criteria(cells, clean, floor))
        assert verdicts["lip_de"]["verdict"] == "fails"

    def test_a_shape_metric_the_colour_moves_carries_a_stated_bias(self):
        cells, clean, floor = _ideal_cells()
        for level in V.CHANGE_BY_KEY["colour"].levels:
            cells[("colour", level)]["mp_area_ratio"] = 1.0 + 0.01 * level
        verdicts = V.verdicts(V.criteria(cells, clean, floor))
        assert verdicts["mp_area_ratio"]["verdict"] == "passes with a stated bias"

    def test_a_blur_bias_is_stated_not_failed(self):
        cells, clean, floor = _ideal_cells()
        for level in V.CHANGE_BY_KEY["blur"].levels:
            cells[("blur", level)]["opening_ratio"] = 1.0 - 0.02 * level
        verdicts = V.verdicts(V.criteria(cells, clean, floor))
        assert verdicts["opening_ratio"]["verdict"] == "passes with a stated bias"
        (bias,) = verdicts["opening_ratio"]["biases"]
        assert bias["change"] == "blur" and bias["size"] == pytest.approx(0.08)
        heat = V.cross_sensitivity(cells, clean, floor)
        assert heat["blur"]["opening_ratio"]["ratio"] == pytest.approx(8.0)

    def test_the_lips_sharpness_must_fall_with_the_blur_and_states_the_warps_bias(self):
        cells, clean, floor = _ideal_cells()
        verdicts = V.verdicts(V.criteria(cells, clean, floor))
        assert verdicts["sharpness_ratio"]["verdict"] == "passes"
        assert V.role("jpeg", "sharpness_ratio") == "free" and V.role("blur", "sharpness_ratio") == "move"
        for level in V.CHANGE_BY_KEY["warp"].levels:
            cells[("warp", level)]["sharpness_ratio"] = 1.0 / level
        verdicts = V.verdicts(V.criteria(cells, clean, floor))
        assert verdicts["sharpness_ratio"]["verdict"] == "passes with a stated bias"
        cells[("blur", 2.0)]["sharpness_ratio"] = 1.0
        assert V.verdicts(V.criteria(cells, clean, floor))["sharpness_ratio"]["verdict"] == "fails"

    def test_a_miscalibrated_opening_fails(self):
        cells, clean, floor = _ideal_cells()
        cells[("warp", 0.5)]["opening_ratio"] = 0.6  # MediaPipe reads 0.5
        verdicts = V.verdicts(V.criteria(cells, clean, floor))
        assert verdicts["opening_ratio"]["verdict"] == "fails"

    def test_sync_c_must_fall_beyond_the_search(self):
        cells, clean, floor = _ideal_cells()
        cells[("delay", 20.0)]["sync_c"] = 8.0
        verdicts = V.verdicts(V.criteria(cells, clean, floor))
        assert verdicts["sync_c"]["verdict"] == "fails"

    def test_monotone_allows_a_reversal_within_the_floor(self):
        spec = V.Monotone("replace", "sync_c", (0.0, 0.25, 0.5), -1)
        assert V.check_monotone(spec, [8.0, 8.005, 6.0], 0.01).passed
        assert not V.check_monotone(spec, [8.0, 8.5, 6.0], 0.01).passed
        assert not V.check_monotone(spec, [8.0, 7.995, 7.995], 0.01).passed  # moves less than the floor
        up = V.Monotone("warp", "psnr", (0.5, 1.0), 1)
        assert V.check_monotone(up, [30.0, np.inf], np.inf).passed


# --------------------------------------------------------------------------- revision

class TestRevision:
    def test_a_trainer_job_takes_its_commit_from_run_json(self, tmp_path, monkeypatch):
        meta = {"run": "a-job", "commit": "b" * 40, "base_commit": "a" * 40, "working_tree_changes": True}
        (tmp_path / "run.json").write_text(json.dumps(meta), encoding="utf-8")
        monkeypatch.setenv("FLASH_LIPS_RUN_DIR", str(tmp_path))
        revision = V._revision()
        assert revision["commit"] == "a" * 40
        assert revision["evaluation_code_changed"] is True
        assert revision["job"] == "a-job"
        assert "scripts/evaluation/validity.py" in revision["sha256"]

    def test_a_trainer_job_without_its_run_json_fails(self, tmp_path, monkeypatch):
        monkeypatch.setenv("FLASH_LIPS_RUN_DIR", str(tmp_path))
        with pytest.raises(FileNotFoundError):
            V._revision()

    def test_a_checkout_takes_its_commit_from_git(self, monkeypatch):
        monkeypatch.delenv("FLASH_LIPS_RUN_DIR", raising=False)
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=V._REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
        assert V._revision()["commit"] == head
