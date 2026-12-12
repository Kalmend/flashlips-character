"""
Tests of the mouth's metrics beyond its opening (scripts/evaluation/mouth_metrics.py): each
reads its identity value on identical inputs and moves the expected way under a known
change. Synthetic inputs; no model download.

    .venv\\Scripts\\python.exe -m pytest scripts/tests/test_mouth_metrics.py -q --tb=short
"""

import numpy as np
import pytest
import torch

from flash_lips.scripts.evaluation import metrics as M
from flash_lips.scripts.evaluation import mouth_metrics as MM
from flash_lips.scripts.evaluation.config import (FAN_MOUTH_POINTS, MEDIAPIPE_MOUTH_POINTS, MOUTH_DETAIL_CONFIG as CFG,
                                                  SYNC_CONFIG)
from flash_lips.scripts.tests.test_evaluation import SKIN_LAB, _fan_face, _lab_to_rgb8, _mp_face

LIP_LAB = (45.0, 40.0, 20.0)
# A clip's MediaPipe closure threshold: _mp_face's opening is its gap over the 60-px eye
# distance, so a gap under 3 px reads as sealed lips
SEALED_MP = 0.05
TEETH_RGB = (250, 250, 248)
CAVITY_RGB = (6, 4, 4)


def _rotate(points: np.ndarray, angle: float, scale: float, shift) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return scale * points @ np.array([[c, s], [-s, c]]) + np.asarray(shift)


# --------------------------------------------------------------------------- shape

class TestShape:
    def test_width_is_the_corner_distance_over_the_eyes(self):
        # _fan_face's outer lip: 40 px wide at rest, a quarter of the gap and `width` wider
        for gap, width in ((0.0, 0.0), (10.0, 6.0)):
            face = _fan_face(gap, width=width)[None].astype(np.float64)
            np.testing.assert_allclose(MM.mouth_width(face, FAN_MOUTH_POINTS), [(40 + gap / 2 + width) / 60])

    def test_aspect_falls_for_a_rounder_mouth_and_ignores_scale(self):
        faces = np.stack([_mp_face(8.0), _mp_face(8.0, width=-10.0), _mp_face(8.0, mouth_scale=1.5)])
        aspect = MM.mouth_aspect(faces.astype(np.float64), MEDIAPIPE_MOUTH_POINTS)
        assert aspect[0] == pytest.approx(44.0 / 24.0)  # 44 px wide, 24 px high
        assert aspect[1] < aspect[0]
        assert aspect[2] == pytest.approx(aspect[0])

    def test_a_flat_outer_lip_has_no_aspect(self):
        """A collapsed generated mouth (an early EMA model's) reads NaN in that frame, and its
        aspect readings NaN, rather than stopping the trainer's sync check."""
        faces = np.stack([_fan_face(5.0), _fan_face(5.0), _fan_face(8.0)]).astype(np.float64)
        top, bottom = FAN_MOUTH_POINTS.OUTER_TOP_BOTTOM
        faces[1, bottom] = faces[1, top]
        aspect = MM.mouth_aspect(faces, FAN_MOUTH_POINTS)
        assert np.isnan(aspect[1]) and np.isfinite(aspect[[0, 2]]).all()
        series = MM.landmark_series(faces, "fan_")
        assert np.isfinite(series["fan_opening"]).all() and np.isnan(series["fan_aspect"][1])

    def test_polygon_area(self):
        square = np.array([[[0, 0], [2, 0], [2, 2], [0, 2]]], dtype=np.float64)
        np.testing.assert_allclose(MM.polygon_area(square), [4.0])
        np.testing.assert_allclose(MM.polygon_area(square[:, ::-1]), [4.0])  # either winding
        np.testing.assert_allclose(MM.polygon_area(square[:, :3]), [2.0])

    def test_inner_area_is_zero_shut_grows_with_the_gap_and_ignores_the_head(self):
        for points, face in ((FAN_MOUTH_POINTS, _fan_face), (MEDIAPIPE_MOUTH_POINTS, _mp_face)):
            faces = np.stack([face(g) for g in (0.0, 5.0, 10.0)]).astype(np.float64)
            area = MM.inner_area(faces, points)
            assert area[0] == 0.0 and 0 < area[1] < area[2]
            moved = _rotate(faces[2], 0.3, 1.7, (20.0, -10.0))[None]
            assert MM.inner_area(moved, points)[0] == pytest.approx(area[2])

    def test_the_similarity_transform_is_recovered(self):
        rng = np.random.RandomState(0)
        source = rng.uniform(0, 100, (2, 7, 2))
        target = np.stack([_rotate(source[0], 0.4, 1.3, (5.0, -7.0)), _rotate(source[1], -1.2, 0.8, (0.0, 3.0))])
        scale, rotation, translation = MM.similarity_transform(source, target)
        np.testing.assert_allclose(scale, [1.3, 0.8])
        moved = scale[:, None, None] * np.einsum("tij,tnj->tni", rotation, source) + translation[:, None]
        np.testing.assert_allclose(moved, target, atol=1e-9)
        assert np.allclose(np.linalg.det(rotation), 1.0)

    def test_the_transform_never_reflects(self):
        source = np.random.RandomState(1).uniform(0, 100, (1, 7, 2))
        mirrored = source * np.array([-1.0, 1.0])
        _, rotation, _ = MM.similarity_transform(source, mirrored)
        assert np.linalg.det(rotation[0]) == pytest.approx(1.0)

    @pytest.mark.parametrize("points, face", [(FAN_MOUTH_POINTS, _fan_face), (MEDIAPIPE_MOUTH_POINTS, _mp_face)])
    def test_the_contour_distance_reads_the_mouth_not_the_head(self, points, face):
        target = face(8.0)[None].astype(np.float64)
        assert MM.contour_distance(target, target, points)[0] == pytest.approx(0.0, abs=1e-9)
        moved = _rotate(target[0], 0.25, 1.4, (12.0, -6.0))[None]
        assert MM.contour_distance(moved, target, points)[0] == pytest.approx(0.0, abs=1e-9)
        wider = face(8.0, width=6.0)[None].astype(np.float64)
        widest = face(8.0, width=12.0)[None].astype(np.float64)
        alone = MM.contour_distance(wider, target, points)[0]
        assert 0 < alone < MM.contour_distance(widest, target, points)[0]
        # The same mouth on a turned, nearer head reads the same, in the target's pixels
        turned = _rotate(wider[0], -0.3, 1.25, (4.0, 9.0))[None]
        assert MM.contour_distance(turned, target, points)[0] == pytest.approx(alone)


# --------------------------------------------------------------------------- appearance

def _painted(gap: float, inside_rgb=None, lip_lab=LIP_LAB, size: int = 256):
    """A skin frame with MediaPipe's lips of a `gap` px open mouth painted in lip_lab and the
    inside of the inner contour in inside_rgb (left as lips if None); and its points."""
    points = _mp_face(gap).astype(np.float64)
    frame = np.tile(_lab_to_rgb8(SKIN_LAB), (size, size, 1))
    frame[MM._polygon_mask((size, size), points[list(MEDIAPIPE_MOUTH_POINTS.OUTER_CONTOUR)])] = _lab_to_rgb8(lip_lab)
    if inside_rgb is not None:
        frame[MM._polygon_mask((size, size), points[list(MEDIAPIPE_MOUTH_POINTS.INNER_CONTOUR)])] = inside_rgb
    return frame, points


class TestInnerMouth:
    def test_teeth_and_cavity_shares(self):
        teeth, points = _painted(16.0, TEETH_RGB)
        dark, _ = _painted(16.0, CAVITY_RGB)
        read = MM.inner_mouth_colours(np.stack([teeth, dark]), np.stack([points, points]), SEALED_MP)
        np.testing.assert_allclose(read["teeth"], [1.0, 0.0])
        np.testing.assert_allclose(read["cavity"], [0.0, 1.0])

    def test_half_teeth_half_dark(self):
        frame, points = _painted(16.0, TEETH_RGB)
        inner = MM._polygon_mask(frame.shape[:2], points[list(MEDIAPIPE_MOUTH_POINTS.INNER_CONTOUR)])
        frame[(np.arange(frame.shape[0]) >= 180)[:, None] & inner] = CAVITY_RGB  # the lower half
        read = MM.inner_mouth_colours(frame[None], points[None], SEALED_MP)
        assert read["teeth"][0] == pytest.approx(0.5, abs=0.06)
        assert read["teeth"][0] + read["cavity"][0] == pytest.approx(1.0)

    def test_bright_saturated_colour_is_not_teeth(self):
        frame, points = _painted(16.0, _lab_to_rgb8((70.0, 10.0, 40.0)))  # chroma 41
        assert MM.inner_mouth_colours(frame[None], points[None], SEALED_MP)["teeth"][0] == 0.0

    def test_a_closed_mouth_shows_neither(self):
        frame, points = _painted(0.0, TEETH_RGB)
        read = MM.inner_mouth_colours(frame[None], points[None], SEALED_MP)
        assert read["teeth"][0] == 0.0 and read["cavity"][0] == 0.0

    def test_sealed_lips_show_no_teeth_whatever_lies_inside_the_contour(self):
        """Lips 2 px apart: the inner contour encloses bright pixels, which read as teeth
        unless the clip's threshold calls the lips sealed."""
        frame, points = _painted(2.0, TEETH_RGB)
        opening = M.mediapipe_mouth_opening(points[None])[0]
        assert opening < SEALED_MP
        sealed = MM.inner_mouth_colours(frame[None], points[None], SEALED_MP)
        assert sealed["teeth"][0] == 0.0 and sealed["cavity"][0] == 0.0
        apart = MM.inner_mouth_colours(frame[None], points[None], 0.5 * opening)
        assert apart["teeth"][0] == 1.0
        np.testing.assert_array_equal(sealed["lip_lab"], apart["lip_lab"])  # the lips are read either way

    def test_the_series_need_the_clips_threshold(self):
        frame, points = _painted(10.0, TEETH_RGB)
        fan = _fan_face(10.0)[None]
        masks = np.ones((1,) + frame.shape[:2], dtype=np.float32)
        blendshapes = np.zeros((1, len(CFG.BLENDSHAPES)))
        series = MM.frame_series(frame[None], fan, points[None], blendshapes, masks, {"fan_": 0.01, "mp_": SEALED_MP})
        assert series["teeth"][0] == 1.0
        for sealed in ({"fan_": 0.01}, {"fan_": 0.01, "mp_": float("nan")}):
            with pytest.raises(ValueError, match="closure threshold"):
                MM.frame_series(frame[None], fan, points[None], blendshapes, masks, sealed)

    def test_the_threshold_is_read_off_the_clips_openings(self):
        gaps = np.linspace(0.0, 20.0, 21)
        fan = np.stack([_fan_face(g) for g in gaps])
        mp = np.stack([_mp_face(g) for g in gaps])
        sealed = MM.sealed_below(MM.openings(fan, mp))
        expected = CFG.CLOSURE_FRACTION * np.percentile(gaps / 60.0, CFG.PEAK_PERCENTILE)
        assert sealed["fan_"] == pytest.approx(expected) and sealed["mp_"] == pytest.approx(expected)

    def test_the_lips_mean_colour_leaves_out_the_inside(self):
        frame, points = _painted(16.0, CAVITY_RGB)
        expected = M.rgb_to_lab(_lab_to_rgb8(LIP_LAB)[None, None])[0, 0]
        read = MM.inner_mouth_colours(frame[None], points[None], SEALED_MP)
        np.testing.assert_allclose(read["lip_lab"][0], expected, atol=1e-6)

    def test_lip_de_is_the_shift_of_the_lips_colour(self):
        clip, points = _painted(10.0, CAVITY_RGB)
        shifted, _ = _painted(10.0, CAVITY_RGB, lip_lab=(LIP_LAB[0] + 3.0, LIP_LAB[1], LIP_LAB[2] - 4.0))
        masks = np.zeros((1,) + clip.shape[:2], dtype=np.float32)
        masks[0, 150:210, 90:170] = 1.0
        clip_series = MM.inner_mouth_colours(clip[None], points[None], SEALED_MP)
        same = MM.edited_values(clip[None], clip_series, clip[None], clip_series, masks, self_driven=True)
        assert same["lip_de"][0] == 0.0 and same["ssim_mask"][0] == pytest.approx(1.0)
        out_series = MM.inner_mouth_colours(shifted[None], points[None], SEALED_MP)
        moved = MM.edited_values(shifted[None], out_series, clip[None], clip_series, masks, self_driven=False)
        # (+3, 0, -4) in L*a*b*, as 8-bit RGB realises it
        realised = np.diff([M.rgb_to_lab(_lab_to_rgb8(lab)[None, None])[0, 0]
                            for lab in (LIP_LAB, (LIP_LAB[0] + 3.0, LIP_LAB[1], LIP_LAB[2] - 4.0))], axis=0)[0]
        np.testing.assert_allclose(moved["lip_shift"][0], realised, atol=1e-6)
        assert moved["lip_de"][0] == pytest.approx(np.linalg.norm(realised)) == pytest.approx(5.0, abs=1.0)
        assert "ssim_mask" not in moved

    def test_lip_contours_around_no_pixel_raise(self):
        frame, points = _painted(10.0)
        points[list(MEDIAPIPE_MOUTH_POINTS.OUTER_CONTOUR)] = points[list(MEDIAPIPE_MOUTH_POINTS.INNER_CONTOUR)]
        with pytest.raises(ValueError, match="no lip pixel"):
            MM.inner_mouth_colours(frame[None], points[None], SEALED_MP)


class TestFlickerAndSsim:
    def _masks(self, n: int) -> np.ndarray:
        masks = np.zeros((n, 64, 64), dtype=np.float32)
        masks[:, 20:40, 20:40] = 1.0
        return masks

    def test_flicker_reads_changes_inside_the_mask_only(self):
        frames = np.full((4, 64, 64, 3), 100, dtype=np.uint8)
        frames[1, 20:40, 20:40] = 106
        frames[2, 20:40, 20:40] = 103
        frames[3, :5] = 255  # outside the mask
        f = MM.flicker(frames, self._masks(4))
        assert np.isnan(f[0])
        np.testing.assert_allclose(f[1:], [6.0, 3.0, 3.0])

    def test_a_still_mouth_has_no_flicker_and_an_empty_mask_raises(self):
        frames = np.full((3, 64, 64, 3), 100, dtype=np.uint8)
        np.testing.assert_array_equal(MM.flicker(frames, self._masks(3))[1:], 0.0)
        masks = self._masks(3)
        masks[2] = 0
        with pytest.raises(ValueError, match="no pixel"):
            MM.flicker(frames, masks)

    def test_ssim_in_the_mask(self):
        rng = np.random.RandomState(0)
        frames = rng.randint(0, 256, (2, 64, 64, 3)).astype(np.uint8)
        masks = self._masks(2)
        np.testing.assert_allclose(MM.ssim_in_masks(frames, frames, masks), 1.0)
        noisy = frames.copy()
        noisy[1, 20:40, 20:40] = np.clip(noisy[1, 20:40, 20:40] + rng.randint(-40, 41, (20, 20, 3)), 0, 255)
        far = frames.copy()
        far[:, :, 55:] = 0  # beyond the mask's box and its margin
        ssim = MM.ssim_in_masks(noisy, frames, masks)
        assert ssim[0] == pytest.approx(1.0) and ssim[1] < 0.99
        np.testing.assert_allclose(MM.ssim_in_masks(far, frames, masks), 1.0)


# --------------------------------------------------------------------------- summaries

def _opening(n: int = 120, seed: int = 0) -> np.ndarray:
    """A speaking mouth's opening: syllables, a few closures, noise."""
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    opening = 0.12 + 0.08 * np.sin(2 * np.pi * t / 9.0) + 0.02 * rng.randn(n)
    opening[::15] = 0.0
    return np.clip(opening, 0.0, None)


def _series(opening: np.ndarray, jaw: float = 1.0) -> dict:
    """frame_series of a mouth whose readings follow its opening; jaw scales jawOpen's
    movement about its mean."""
    n = len(opening)
    series = {}
    for prefix in ("fan_", "mp_"):
        series.update({prefix + "opening": opening, prefix + "width": 0.7 + 0.3 * opening,
                       prefix + "aspect": 3.0 - 6.0 * opening, prefix + "area": 0.5 * opening})
    names = CFG.BLENDSHAPES
    blendshapes = np.full((n, len(names)), 0.1)
    blendshapes[:, names.index("jawOpen")] = 0.2 + jaw * (2 * opening - 2 * opening.mean())
    blendshapes[:, names.index("mouthFunnel")] = 0.6 - opening
    series["blendshapes"] = blendshapes
    series["teeth"], series["cavity"] = 2 * opening, opening ** 2
    series["lip_lab"] = np.tile(LIP_LAB, (n, 1))
    series["flicker"] = np.concatenate([[np.nan], 10 * np.abs(np.diff(opening))])
    return series


def _pairs(n: int, contour: float = 0.0, sync: float = 0.0) -> dict:
    return {"contour": np.full(n, contour), "mp_contour": np.full(n, contour), "lip_de": np.zeros(n),
            "lip_shift": np.zeros((n, 3)), "ssim_mask": np.ones(n),
            "sync_visual": np.full(n - SYNC_CONFIG.WINDOW_FRAMES, sync)}


def _summary(output_opening, target_opening, paired=True, jaw=1.0, **pairs):
    target = _series(target_opening)
    return MM.summarise(_series(output_opening, jaw), target, _pairs(len(target_opening), **pairs),
                        MM.sealed_below(target), paired)


IDENTITY = {
    **{prefix + key: value for prefix in ("", "mp_") for key, value in (
        ("width_corr", 1.0), ("width_std_ratio", 1.0), ("aspect_corr", 1.0), ("aspect_std_ratio", 1.0),
        ("area_ratio", 1.0), ("area_std_ratio", 1.0), ("area_corr", 1.0), ("contour", 0.0),
        ("velocity_std_ratio", 1.0), ("velocity_corr", 1.0), ("lag", 0.0), ("lag_corr", 1.0),
        ("peak_ratio", 1.0), ("closure_recall", 1.0))},
    "bs_corr": 1.0, "bs_std_ratio": 1.0, "flicker_ratio": 1.0, "teeth_ratio": 1.0, "teeth_corr": 1.0,
    "cavity_ratio": 1.0, "cavity_corr": 1.0, "lip_de": 0.0, "ssim_mask": 1.0, "sync_visual": 0.0,
}


class TestSummaries:
    def test_identity(self):
        opening = _opening()
        values = _summary(opening, opening)
        assert set(values) == set(IDENTITY) == {k for k, _, _ in MM.METRICS}
        for key, expected in IDENTITY.items():
            assert values[key] == pytest.approx(expected), key

    def test_unpaired_has_only_the_targets_statistics(self):
        opening = _opening()
        values = _summary(opening, _opening(seed=1), paired=False)
        paired_only = {k for k in IDENTITY if k.endswith(("_corr", "contour", "lag", "closure_recall"))
                       or k == "sync_visual"}
        assert set(values) == set(IDENTITY) - paired_only

    def test_a_muted_mouth(self):
        """Half the movement about the mean: the spreads and the peaks fall, the
        correlations stay."""
        opening = _opening()
        muted = opening.mean() + 0.5 * (opening - opening.mean())
        values = _summary(muted, opening)
        for key in ("velocity_std_ratio", "mp_velocity_std_ratio", "area_std_ratio", "aspect_std_ratio"):
            assert values[key] == pytest.approx(0.5), key
        assert values["peak_ratio"] < 0.9 and values["velocity_corr"] == pytest.approx(1.0)
        assert values["closure_recall"] == 0.0  # the muted mouth never seals
        assert values["teeth_ratio"] == pytest.approx(muted.mean() / opening.mean())

    @pytest.mark.parametrize("k", [1, 2, 4, -3])
    def test_the_lag_is_the_shift_of_the_output(self, k):
        opening = _opening()
        late = np.roll(opening, k)  # output[t] = target[t - k]
        values = _summary(late, opening)
        assert values["lag"] == k and values["mp_lag"] == k
        assert values["lag_corr"] == pytest.approx(1.0)
        assert values["width_corr"] < 0.9 and values["closure_recall"] < 1.0

    def test_of_equal_correlations_the_smallest_shift_wins(self):
        periodic = np.tile([0.0, 0.1, 0.3, 0.1], 10)
        assert MM.best_lag(periodic, periodic, np.arange(40)) == (0.0, pytest.approx(1.0))
        assert MM.best_lag(np.full(40, 0.1), periodic, np.arange(40)) == (pytest.approx(np.nan, nan_ok=True),) * 2

    def test_closures_count_the_targets_sealed_frames_the_output_seals(self):
        opening = _opening()
        sealed = np.nonzero(opening < MM.sealed_below(_series(opening))["fan_"])[0]
        assert len(sealed) >= 4
        output = opening.copy()
        output[sealed[::2]] = 0.1
        values = _summary(output, opening)
        assert values["closure_recall"] == pytest.approx(len(sealed[1::2]) / len(sealed))

    def test_the_seal_is_a_tenth_of_the_clips_peak(self):
        opening = _opening()
        sealed = MM.sealed_below(_series(opening))
        expected = CFG.CLOSURE_FRACTION * np.percentile(opening, CFG.PEAK_PERCENTILE)
        assert sealed["fan_"] == sealed["mp_"] == pytest.approx(expected)

    def test_blendshapes_average_the_coefficients_the_target_moves(self):
        opening = _opening()
        target = _series(opening)
        kept = MM.kept_blendshapes(target["blendshapes"])
        assert [CFG.BLENDSHAPES[i] for i in kept] == ["jawOpen", "mouthFunnel"]
        values = _summary(opening, opening, jaw=0.5)
        assert values["bs_std_ratio"] == pytest.approx(0.75)  # jawOpen at half, mouthFunnel whole
        assert values["bs_corr"] == pytest.approx(1.0)
        still = {**target, "blendshapes": np.full_like(target["blendshapes"], 0.1)}
        lone = MM.summarise(still, still, _pairs(len(opening)), MM.sealed_below(target), paired=True)
        assert np.isnan(lone["bs_std_ratio"]) and np.isnan(lone["bs_corr"])

    def test_the_pairs_are_averaged_over_the_chosen_frames_and_windows(self):
        opening = _opening()
        values = _summary(opening, opening, contour=2.5, sync=4.0)
        assert values["contour"] == values["mp_contour"] == 2.5 and values["sync_visual"] == 4.0

    def test_a_flickering_mouth(self):
        opening = _opening()
        target = _series(opening)
        output = {**target, "flicker": 3 * target["flicker"]}
        values = MM.summarise(output, target, _pairs(len(opening)), MM.sealed_below(target), paired=True)
        assert values["flicker_ratio"] == pytest.approx(3.0)


class TestSyncVisual:
    def test_the_distance_between_window_embeddings(self):
        fan, mp = _fan_face(5.0)[None], _mp_face(5.0)[None]
        visual = np.random.RandomState(0).randn(1, 1024)
        assert MM.pair_values(fan, mp, visual, fan, mp, visual)["sync_visual"][0] == 0.0
        moved = visual.copy()
        moved[0, :2] += (3.0, 4.0)
        assert MM.pair_values(fan, mp, moved, fan, mp, visual)["sync_visual"][0] == pytest.approx(5.0)
        with pytest.raises(ValueError, match="window"):
            MM.pair_values(fan, mp, np.zeros((2, 1024)), fan, mp, visual)

    def test_window_i_starts_at_crop_i(self):
        from flash_lips.scripts.evaluation.syncnet.scorer import SyncNetScorer

        class Net:
            def forward_lip(self, x):  # (B, 3, 5, H, W) -> each frame's blue value at (0, 0)
                return x[:, 0, :, 0, 0]

        scorer = object.__new__(SyncNetScorer)
        scorer.net, scorer.device = Net(), torch.device("cpu")
        w = SYNC_CONFIG.WINDOW_FRAMES
        crops = np.zeros((w + 3, 4, 4, 3), dtype=np.uint8)
        crops[:, 0, 0, 0] = np.arange(w + 3)
        features = scorer.lip_features(crops)
        assert features.shape == (3, w)
        np.testing.assert_array_equal(features, [np.arange(i, i + w) for i in range(3)])
        with pytest.raises(ValueError, match="window"):
            scorer.lip_features(crops[:w])


# --------------------------------------------------------------------------- the report

class TestReport:
    def _blocks(self, edited=None, driver_edited=None, paired=True):
        opening = _opening()
        output, target = _series(0.8 * opening), _series(opening)
        pairs = _pairs(len(opening))
        values = MM.summarise(output, target, pairs, MM.sealed_below(target), paired)
        return values, MM.report_blocks(values, output, target, pairs, MM.sealed_below(target), paired,
                                        edited, driver_edited)

    def test_every_metric_is_reported_where_reported_says(self):
        values, blocks = self._blocks()
        assert set(blocks) == set(MM.BLOCKS)
        for key in values:
            assert MM.reported(blocks, key) == values[key]
        with pytest.raises(KeyError):
            MM.reported(blocks, "opening_ratio")
        assert blocks["mouth_blendshapes"]["left_out"] == [n for n in CFG.BLENDSHAPES
                                                           if n not in ("jawOpen", "mouthFunnel")]
        assert blocks["mouth_blendshapes"]["coefficients"]["jawOpen"]["std_ratio"] == pytest.approx(0.8)
        assert blocks["mouth_motion"]["closure_frames"] > 0

    def test_against_the_edited_frame_only_the_frame_by_frame_readings(self):
        edited = {k: 0.5 for k in IDENTITY}
        _, blocks = self._blocks(edited=edited, driver_edited=edited)
        suffixed = {(block, name[:-len("_edited")]) for block, entries in blocks.items() for name in entries
                    if name.endswith("_edited") and not name.endswith("_driver_edited")}
        places = {key: (block, name) for key, block, name in MM.REPORTED}
        assert suffixed == {places[key] for key in MM.LEAK}
        assert blocks["mouth_shape"]["width_corr_driver_edited"] == 0.5
        assert "area_ratio_edited" not in blocks["mouth_shape"]

    def test_unpaired_blocks_hold_no_pairs(self):
        _, blocks = self._blocks(paired=False)
        assert "sync_visual" not in blocks and "closure_frames" not in blocks["mouth_motion"]
        assert "corr" not in blocks["mouth_blendshapes"]["coefficients"]["jawOpen"]


# --------------------------------------------------------------------------- MediaPipe's blendshapes

class TestMediaPipeBlendshapes:
    def _reader(self, with_blendshapes=True):
        pytest.importorskip("mediapipe")
        from flash_lips.scripts.evaluation.landmarks import MediaPipeLandmarks

        class Detector:
            def detect(self, image):
                level = float(image.numpy_view()[0, 0, 0])
                points = [type("P", (), {"x": 0.5, "y": 0.25})()] * 478
                scores = [type("C", (), {"category_name": name, "score": level / 255 + i})()
                          for i, name in enumerate(("_neutral", "jawOpen", "mouthFunnel"))]
                return type("Result", (), {"face_landmarks": [points],
                                           "face_blendshapes": [scores] if with_blendshapes else []})()

        reader = object.__new__(MediaPipeLandmarks)
        reader._landmarker = Detector()
        return reader

    def test_read_gives_points_and_named_blendshapes(self):
        frames = np.stack([np.full((8, 8, 3), v, dtype=np.uint8) for v in (0, 51)])
        reading = self._reader().read(frames)
        np.testing.assert_allclose(reading.points[0, 0], (4.0, 2.0))
        assert reading.names == ("_neutral", "jawOpen", "mouthFunnel")
        np.testing.assert_allclose(reading.select(("mouthFunnel", "jawOpen")), [[2.0, 1.0], [2.2, 1.2]], rtol=1e-6)
        with pytest.raises(ValueError, match="mouthPucker"):
            reading.select(("mouthPucker",))

    def test_a_face_without_blendshapes_raises(self):
        with pytest.raises(ValueError, match="no blendshapes"):
            self._reader(with_blendshapes=False).read(np.zeros((1, 8, 8, 3), dtype=np.uint8))


# --------------------------------------------------------------------------- one landmarker alone

class TestOneLandmarker:
    """The readings of one landmarker alone (the trainer's sync check reads FAN's) are
    frame_series', summarise()'s, sealed_below's and pair_values' own."""

    def test_the_series_are_frame_series(self):
        gaps = np.array([2.0, 6.0, 10.0, 14.0])
        frames = np.zeros((len(gaps), 256, 256, 3), dtype=np.uint8)
        fan = np.stack([_fan_face(g, width=g / 3) for g in gaps])
        mp = np.stack([_mp_face(g, mouth_scale=1.1) for g in gaps])
        full = MM.frame_series(frames, fan, mp, np.zeros((len(gaps), len(CFG.BLENDSHAPES))),
                               np.ones(frames.shape[:3]), {"fan_": 0.01, "mp_": SEALED_MP})
        for series, points in (("fan_", fan), ("mp_", mp)):
            alone = MM.landmark_series(points, series)
            assert set(alone) == {series + k for k in ("opening", "width", "aspect", "area")}
            for key, values in alone.items():
                np.testing.assert_array_equal(values, full[key])

    @pytest.mark.parametrize("paired", [True, False])
    def test_the_summary_is_summarises(self, paired):
        target = _series(_opening())
        output = _series(0.8 * _opening(seed=1) + 0.01)
        output["fan_width"] = output["fan_width"] + 0.01 * np.sin(np.arange(len(_opening())))
        pairs = _pairs(len(_opening()), contour=1.5)
        pairs["contour"] = pairs["contour"] + np.linspace(0.0, 1.0, len(_opening()))
        sealed = MM.sealed_below(target)
        frames = np.arange(5, 100, 2)
        for chosen in (None, frames):
            full = MM.summarise(output, target, pairs, sealed, paired, frames=chosen)
            for series, key, _, _ in MM.LANDMARKERS:
                alone = MM.landmark_summary(output, target, pairs[key + "contour"], sealed[series], series, paired,
                                            frames=chosen)
                keys = {key + k for k in MM._LANDMARK_LABELS}
                if not paired:
                    keys = {k for k in keys if not k.endswith(("_corr", "contour", "lag", "closure_recall"))}
                assert set(alone) == keys
                np.testing.assert_equal(alone, {k: full[k] for k in alone})

    def test_the_closure_threshold_is_sealed_belows(self):
        series = _series(_opening())
        assert MM.closure_threshold(series["fan_opening"]) == MM.sealed_below(series)["fan_"]

    def test_the_visual_distance_is_pair_values(self):
        rng = np.random.RandomState(2)
        fan, mp = np.stack([_fan_face(5.0)] * 3), np.stack([_mp_face(5.0)] * 3)
        a, b = rng.randn(3, 1024), rng.randn(3, 1024)
        np.testing.assert_array_equal(MM.visual_distance(a, b), MM.pair_values(fan, mp, a, fan, mp, b)["sync_visual"])
        with pytest.raises(ValueError, match="window"):
            MM.visual_distance(a, b[:2])

    def test_an_unknown_landmarker_or_a_paired_summary_without_contour_is_refused(self):
        series = _series(_opening())
        with pytest.raises(ValueError, match="series prefix"):
            MM.landmark_series(np.stack([_fan_face(5.0)]), "dlib_")
        with pytest.raises(ValueError, match="contour"):
            MM.landmark_summary(series, series, None, 0.01, "fan_", paired=True)
