"""
Tests of EX-24's and EX-25's diagnostics: the alignment without the mouth
(scripts/evaluation/alignment.py), the parts of the face around a fixed hole and their swap
(face_parts.py), and the readings of the arms (leak_arms.py). Synthetic inputs and the
public faces' landmarks; no model download.

    .venv\\Scripts\\python.exe -m pytest scripts/tests/test_leak_diagnostics.py -q --tb=short
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from flash_lips.scripts.data.config import CONFIG, FILES
from flash_lips.scripts.evaluation import alignment as A
from flash_lips.scripts.evaluation import face_parts as F
from flash_lips.scripts.evaluation import leak_arms as L
from flash_lips.scripts.evaluation import metrics as M
from flash_lips.scripts.evaluation.clip import SAMPLES_PER_FRAME, HeldOutClip
from flash_lips.scripts.evaluation.config import LEAK_CONFIG
from flash_lips.scripts.preprocessing.face_extraction import CANONICAL_LANDMARKS_5_NORMALIZED, FaceExtractor

_PUBLIC_FACES = Path(__file__).parent / "data" / "insightface_106_landmarks.json"
SIZE = CONFIG.DEFAULT_FACE_SIZE


def _public_faces():
    faces = json.loads(_PUBLIC_FACES.read_text())["landmarks"]
    return {name: np.array(points, dtype=np.float64) for name, points in faces.items()}


def _face() -> np.ndarray:
    return _public_faces()["astronaut"]


def _similarity(scale: float, angle_deg: float, tx: float, ty: float) -> np.ndarray:
    a = np.radians(angle_deg)
    return np.array([[scale * np.cos(a), -scale * np.sin(a), tx], [scale * np.sin(a), scale * np.cos(a), ty]])


def _textured(n: int, seed: int = 0) -> np.ndarray:
    """(n, SIZE, SIZE, 3) smooth random frames, so that a warp and its inverse change little."""
    rng = np.random.RandomState(seed)
    small = rng.randint(0, 256, (n, 16, 16, 3)).astype(np.uint8)
    return np.stack([cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC) for f in small])


def _clip(frames: np.ndarray, landmarks: np.ndarray) -> HeldOutClip:
    n = len(frames)
    return HeldOutClip(directory=Path("synthetic"), stems=np.arange(n), frames=frames,
                       landmarks=landmarks.astype(np.float32), source_indices=np.arange(n),
                       audio=np.zeros(n * SAMPLES_PER_FRAME, dtype=np.int16), blendshapes=None,
                       source_video=Path("synthetic.mp4"))


# --------------------------------------------------------------------------- landmark indices

class TestStablePoints:
    """The inner eye corners and the top of the nose bridge name those points on real faces."""

    @pytest.mark.parametrize("name", sorted(_public_faces()))
    def test_inner_corners_lie_between_the_outer_corners_and_the_bridge(self, name):
        lm = _public_faces()[name]
        left_outer, left_inner = lm[CONFIG.LEFT_EYE_OUTER_IDX], lm[CONFIG.LEFT_EYE_INNER_IDX]
        right_inner, right_outer = lm[CONFIG.RIGHT_EYE_INNER_IDX], lm[CONFIG.RIGHT_EYE_OUTER_IDX]
        bridge = lm[list(CONFIG.NOSE_BRIDGE_TOP_IDX)]
        # each eye's corners are its points' extremes along x
        assert left_inner[0] == lm[list(CONFIG.LEFT_EYE_IDX), 0].max()
        assert left_outer[0] == lm[list(CONFIG.LEFT_EYE_IDX), 0].min()
        assert right_inner[0] == lm[list(CONFIG.RIGHT_EYE_IDX), 0].min()
        assert right_outer[0] == lm[list(CONFIG.RIGHT_EYE_IDX), 0].max()
        assert left_outer[0] < left_inner[0] < bridge[:, 0].min() and bridge[:, 0].max() < right_inner[0] < right_outer[0]
        # the bridge's top is near the eyes' height, well above the nose tip
        eye_row = np.mean([left_inner[1], right_inner[1]])
        assert np.all(np.abs(bridge[:, 1] - eye_row) < 12)
        assert bridge[:, 1].max() < lm[CONFIG.NOSE_TIP_IDX][1] - 20

    def test_the_stable_points_leave_out_the_mouth_and_the_lids(self):
        points = set(LEAK_CONFIG.STABLE_POINTS)
        assert not points & set(range(CONFIG.MOUTH_ALL_START, CONFIG.MOUTH_ALL_END))
        assert points == {CONFIG.LEFT_EYE_OUTER_IDX, CONFIG.LEFT_EYE_INNER_IDX, CONFIG.RIGHT_EYE_INNER_IDX,
                          CONFIG.RIGHT_EYE_OUTER_IDX, *CONFIG.NOSE_BRIDGE_TOP_IDX}


# --------------------------------------------------------------------------- transforms

class TestTransforms:
    def test_compose_and_invert(self):
        m = np.stack([_similarity(1.1, 5, 3, -2), _similarity(0.9, -10, -4, 7)])
        identity = A.compose(A.invert(m), m)
        np.testing.assert_allclose(identity, np.broadcast_to(np.eye(2, 3), identity.shape), atol=1e-12)
        points = np.random.RandomState(0).uniform(0, SIZE, (2, 5, 2))
        np.testing.assert_allclose(A.apply(A.compose(m[::-1], m), points), A.apply(m[::-1], A.apply(m, points)))

    def test_parameters_of_a_known_similarity(self):
        centre = A.crop_centre(SIZE)
        # scale 1.05 and 3 degrees about the crop's centre, then 2 px right and 1 px down
        linear = _similarity(1.05, 3, 0, 0)[:, :2]
        m = np.concatenate([linear, (centre - linear @ centre + [2.0, 1.0])[:, None]], axis=1)[None]
        params = A.parameters(m, SIZE)
        np.testing.assert_allclose([params[k][0] for k in A.PARAMETERS], [1.05, 3.0, 2.0, 1.0], atol=1e-9)

    def test_realignment_undoes_a_known_move_of_the_stable_points(self):
        base = _face()
        moves = np.stack([_similarity(s, a, x, y) for s, a, x, y in ((1.0, 0, 0, 0), (0.95, 2, 3, -4), (1.04, -3, -2, 5))])
        moved = A.apply(moves, np.broadcast_to(base, (3,) + base.shape))
        target = base[list(LEAK_CONFIG.STABLE_POINTS)]
        m = A.realignment(moved, target)
        np.testing.assert_allclose(A.apply(m, moved), np.broadcast_to(base, moved.shape), atol=1e-9)
        np.testing.assert_allclose(A.parameters(m, SIZE)["scale"], 1.0 / np.array([1.0, 0.95, 1.04]), rtol=1e-9)

    def test_warp_moves_the_pixels_as_apply_moves_the_points(self):
        frame = np.zeros((1, SIZE, SIZE, 3), dtype=np.uint8)
        cv2.circle(frame[0], (100, 120), 3, (255, 255, 255), -1)
        m = _similarity(1.1, 10, -5, 8)[None]
        warped = A.warp(frame, m)[0, :, :, 0].astype(np.float64)
        rows, cols = np.nonzero(warped > 128)
        np.testing.assert_allclose([cols.mean(), rows.mean()], A.apply(m, np.array([[[100.0, 120.0]]]))[0, 0], atol=0.6)


class TestArmFrames:
    def _scaled_clip(self, scales):
        """Frames of one textured crop scaled about the centre, landmarks moved with them."""
        base, frame = _face(), _textured(1)[0]
        centre = A.crop_centre(SIZE)
        moves = np.stack([np.concatenate([s * np.eye(2), ((1 - s) * centre)[:, None]], axis=1) for s in scales])
        frames = A.warp(np.repeat(frame[None], len(scales), 0), moves)
        landmarks = A.apply(moves, np.broadcast_to(base, (len(scales),) + base.shape))
        return _clip(frames, landmarks), base[list(LEAK_CONFIG.STABLE_POINTS)]

    def test_aligned_puts_the_stable_points_on_the_target(self):
        clip, target = self._scaled_clip([1.0, 0.95, 1.05, 0.97])
        arm, warps = A.aligned_clip(clip, target)
        np.testing.assert_allclose(arm.landmarks[:, list(LEAK_CONFIG.STABLE_POINTS)],
                                   np.broadcast_to(target, (4,) + target.shape), atol=1e-3)
        # every re-aligned frame is the first frame again, but for the interpolation
        assert np.abs(arm.frames[1:].astype(int) - arm.frames[:1].astype(int))[:, 20:-20, 20:-20].mean() < 3

    def test_other_alignment_sits_as_the_other_moment_sits(self):
        clip, target = self._scaled_clip([1.0, 0.95, 1.05, 0.97])
        arm, _ = A.other_alignment_clip(clip, target, 1)
        stable = list(LEAK_CONFIG.STABLE_POINTS)
        np.testing.assert_allclose(arm.landmarks[:, stable], np.roll(clip.landmarks, -1, axis=0)[:, stable], atol=1e-3)

    def test_resampled_keeps_the_geometry(self):
        clip, target = self._scaled_clip([1.0, 0.95, 1.05])
        arm, _ = A.resampled_clip(clip, target)
        np.testing.assert_array_equal(arm.landmarks, clip.landmarks)
        assert np.abs(arm.frames.astype(int) - clip.frames.astype(int))[:, 20:-20, 20:-20].mean() < 3


# --------------------------------------------------------------------------- coupling

class TestCoupling:
    def _frames(self, n=200, coupled=True, seed=0):
        rng = np.random.RandomState(seed)
        jaw = rng.uniform(0, 0.5, n)
        base = _face()
        centre = A.crop_centre(SIZE)
        scale = 1.0 - (0.06 * jaw if coupled else 0.0) + rng.normal(0, 0.002, n)
        moves = np.stack([np.concatenate([s * np.eye(2), ((1 - s) * centre)[:, None]], axis=1) for s in scale])
        landmarks = A.apply(moves, np.broadcast_to(base, (n,) + base.shape))
        return A.SavedFrames(Path(f"set{seed}"), np.arange(n), landmarks, jaw, SIZE)

    def test_a_face_drawn_smaller_as_the_mouth_opens_reads_as_coupled(self):
        frames = self._frames()
        target = frames.landmarks[:, list(LEAK_CONFIG.STABLE_POINTS)].mean(0)
        report = A.coupling(frames, target)
        assert report["parameters"]["scale"]["r_jaw_open"] > 0.95
        assert report["parameters"]["scale"]["change_p5_p95_jaw_open"] > 0
        # after the re-alignment the stable points do not move
        for point in report["points"].values():
            assert point["row"]["sd"] < 1e-6 and point["column"]["sd"] < 1e-6

    def test_the_held_out_r2_of_the_scale(self):
        report = A.coupling_report(self._frames(seed=0), [self._frames(seed=1)])
        held = report["sets"]["set1"]["stable_points"]["heldout_r2_jaw_open"]
        assert held["scale"] > 0.9 and held["parameters"] > 0.9
        uncoupled = A.coupling_report(self._frames(seed=0, coupled=False), [self._frames(seed=1, coupled=False)])
        assert uncoupled["sets"]["set1"]["stable_points"]["heldout_r2_jaw_open"]["scale"] < 0.1

    def test_heldout_r2_of_an_exact_line_is_one(self):
        x = np.arange(10.0)
        assert A.heldout_r2(x, 2 * x + 1, x + 0.5, 2 * (x + 0.5) + 1) == pytest.approx(1.0)


# --------------------------------------------------------------------------- smoothing and the five points

class TestSmoothing:
    def test_the_moving_average(self):
        np.testing.assert_allclose(A.exponential_average(np.full(5, 3.0), 0.3), np.full(5, 3.0))
        step = A.exponential_average(np.array([0.0, 1.0, 1.0, 1.0]), 0.5)
        np.testing.assert_allclose(step, [0.0, 0.5, 0.75, 0.875])
        with pytest.raises(ValueError):
            A.exponential_average(np.zeros(3), 0.0)

    def test_the_similarity_vector_round_trips(self):
        m = np.stack([_similarity(2.0, 1, 100, -50), _similarity(2.1, -2, 90, -40)])
        np.testing.assert_allclose(A.similarity_from_vector(A.similarity_vector(m, SIZE), SIZE), m, atol=1e-9)

    def test_smoothing_with_full_weight_changes_nothing_and_steadies_a_jitter(self):
        rng = np.random.RandomState(0)
        m = np.stack([_similarity(2.0 + rng.normal(0, 0.02), 0, 100 + rng.normal(0, 2), -50) for _ in range(50)])
        np.testing.assert_allclose(A.smooth_transforms(m, SIZE, alpha=1.0), m, atol=1e-9)
        smoothed = A.smooth_transforms(m, SIZE, alpha=0.3)
        raw, steady = A.similarity_vector(m, SIZE), A.similarity_vector(smoothed, SIZE)
        assert np.diff(steady[:, 0]).std() < 0.5 * np.diff(raw[:, 0]).std()

    def test_fit_residuals(self):
        canonical = CANONICAL_LANDMARKS_5_NORMALIZED.astype(np.float64) * SIZE
        m = _similarity(2.0, 3, 10, 20)[None]
        keypoints = A.apply(A.invert(m), canonical[None])
        keypoints[0, 3] += [1.0, 0.0]  # the left mouth corner off by 1 source px = 2 crop px
        np.testing.assert_allclose(A.fit_residuals(m, keypoints, canonical)[0], [0, 0, 0, 2.0, 0], atol=1e-9)


def _flat_video(path: Path, levels) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (96, 64))
    for level in levels:
        writer.write(np.full((64, 96, 3), level, dtype=np.uint8))
    writer.release()


class _LevelExtractor:
    """A FaceExtractor stand-in: reads which source frame it got from the frame's grey level
    (20 per frame), and fits it with a transform that moves 1 px per frame."""
    target_size = SIZE

    def extract(self, frame):
        index = int(round(frame.mean() / 20.0))
        transform = _similarity(2.0, 0, -10.0 - index, -5.0)
        canonical = CANONICAL_LANDMARKS_5_NORMALIZED.astype(np.float64) * SIZE
        crop = cv2.warpAffine(frame, transform, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return SimpleNamespace(success=True, transform=transform, landmarks=np.tile(_face()[:1], (106, 1)) + index,
                               keypoints=A.apply(A.invert(transform[None]), canonical[None])[0], confidence=0.9,
                               face_crop=crop)


class TestRecut:
    def test_each_stored_frame_is_cut_from_its_own_source_frame(self, tmp_path):
        clip_dir = tmp_path / "clip"
        (clip_dir / FILES.FRAMES_DIR).mkdir(parents=True)
        (clip_dir / FILES.LANDMARKS_DIR).mkdir()
        video = tmp_path / "source.avi"
        _flat_video(video, [20 * i for i in range(7)])
        # source frame 2 had no face: the stored frames are source frames 0, 1, 3, 4, 5
        source = np.array([0, 1, 3, 4, 5])
        for stem, index in enumerate(source):
            Image.fromarray(np.full((SIZE, SIZE, 3), 20 * index, dtype=np.uint8)).save(
                clip_dir / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(stem))
        np.save(clip_dir / FILES.LANDMARKS_DIR / FILES.SOURCE_INDICES_FILE, source)
        (clip_dir / FILES.METADATA_FILE).write_text(json.dumps({"processing_stats": {str(video): {
            "effective_fps": 25.0, "processed_frames": len(source), "first_frame": 0, "source_index_offset": 0}}}))
        cut = A.recut(clip_dir, video, _LevelExtractor(), alpha=0.5)
        np.testing.assert_array_equal(cut.stems, np.arange(5))
        np.testing.assert_array_equal(cut.source_indices, source)
        np.testing.assert_allclose(cut.transforms[:, 0, 2], -10.0 - source)
        np.testing.assert_allclose(cut.landmarks[:, 0, 0], _face()[0, 0] + source)
        assert cut.crop_difference.max() < 3  # flat frames, re-cut as stored
        # the smoothed crop's centre lags the raw one's, in the source frame
        centre_x = A.similarity_vector(cut.smoothed, SIZE)[:, 2]
        raw_x = A.similarity_vector(cut.transforms, SIZE)[:, 2]
        assert centre_x[0] == pytest.approx(raw_x[0]) and np.all(centre_x[1:] < raw_x[1:])
        assert cut.smoothed_frames.shape == (5, SIZE, SIZE, 3)
        np.testing.assert_allclose(A.apply(A.compose(cut.transforms, A.invert(cut.smoothed)), cut.smoothed_landmarks),
                                   cut.landmarks, atol=1e-6)
        np.testing.assert_array_equal(cut.rows(np.array([3, 0])), [3, 0])
        with pytest.raises(ValueError):
            cut.rows(np.array([7]))


def test_the_extractor_keeps_the_five_points():
    face = SimpleNamespace(bbox=np.array([0, 0, 100, 100.0]), det_score=0.99,
                           kps=CANONICAL_LANDMARKS_5_NORMALIZED * SIZE * 0.5 + 10,
                           landmark_2d_106=np.tile(_face()[:1], (106, 1)) * 0.5)
    extractor = FaceExtractor(providers=["CPUExecutionProvider"])
    extractor._face_analyzer = SimpleNamespace(get=lambda frame: [face])
    result = extractor.extract(np.zeros((300, 300, 3), dtype=np.uint8))
    assert result.success
    np.testing.assert_allclose(result.keypoints, face.kps)
    np.testing.assert_allclose(A.apply(result.transform[None], result.keypoints[None])[0],
                               CANONICAL_LANDMARKS_5_NORMALIZED * SIZE, atol=1e-3)


# --------------------------------------------------------------------------- the parts and the larger holes

def _region() -> np.ndarray:
    """A hole like the fixed region: a trapezoid wider at the bottom, rows 140-255."""
    region = np.zeros((SIZE, SIZE), dtype=bool)
    for row in range(140, SIZE):
        half = 40 + (row - 140) // 2
        region[row, 128 - half:128 + half] = True
    return region


class TestParts:
    def test_the_parts_cut_the_visible_face(self):
        region = _region()
        parts = F.visible_parts(region)
        beside, above, rest, visible = (parts[p] for p in F.PARTS)
        np.testing.assert_array_equal(visible, ~region)
        np.testing.assert_array_equal(beside | above | rest, visible)
        assert not (beside & above).any() and not (beside & rest).any() and not (above & rest).any()
        top, bottom, left, right = F.rectangle_bounds(region)
        rows, cols = np.nonzero(above)
        assert rows.min() == top - LEAK_CONFIG.ABOVE_PX and rows.max() == top - 1
        assert cols.min() == left and cols.max() == right
        np.testing.assert_array_equal(beside | region, F.bounding_rectangle(region))

    def test_the_larger_holes_hold_the_region(self):
        region = _region()
        holes = F.larger_holes(region)
        assert set(F.ARMS.values()) <= set(holes)
        for hole in holes.values():
            assert (hole | region).sum() == hole.sum() and hole.sum() > region.sum()
        raised = holes[f"raised_{LEAK_CONFIG.ARM_RAISE_PX}"]
        for col in (100, 128, 160):
            assert np.argmax(raised[:, col]) == np.argmax(region[:, col]) - LEAK_CONFIG.ARM_RAISE_PX
        grown = holes[f"grown_{LEAK_CONFIG.ARM_GROW_PX}"]
        assert np.argmax(grown[:, 128]) == np.argmax(region[:, 128]) - LEAK_CONFIG.ARM_GROW_PX
        np.testing.assert_array_equal(holes["rectangle_raised"],
                                      F.bounding_rectangle(region) | F.visible_parts(region)["above"])


class TestSwap:
    def test_the_part_comes_from_the_other_moment_and_the_hole_stays(self):
        region = _region()
        part = F.visible_parts(region)["beside"]
        frames, other = np.full((2, SIZE, SIZE, 3), 10, np.uint8), np.full((2, SIZE, SIZE, 3), 200, np.uint8)
        out = F.swap(frames, other, part, region)
        deep = cv2.erode(part.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
        assert np.all(out[:, deep] == 200)
        assert np.all(out[:, region] == 10)
        assert np.all(out[:, ~part] == 10)
        # where the part meets the hole it is not blended: its pixels beside the hole, away
        # from the rest of the face, are the other moment's
        rectangle = F.bounding_rectangle(region).astype(np.uint8)
        away = cv2.erode(rectangle, np.ones((11, 11), np.uint8)).astype(bool)
        touching = part & away & cv2.dilate(region.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        assert touching.any() and np.all(out[:, touching] == 200)
        # where it meets the rest of the face it is blended over SWAP_FEATHER_PX inside its edge
        edge = part & ~cv2.erode(rectangle, np.ones((3, 3), np.uint8)).astype(bool)
        values = out[0][edge][:, 0]
        assert edge.any() and np.all((values > 10) & (values < 200))

    def test_the_whole_visible_face_from_the_other_moment(self):
        region = _region()
        frames, other = _textured(2, 1), _textured(2, 2)
        out = F.swap(frames, other, ~region, region)
        np.testing.assert_array_equal(out[:, ~region], other[:, ~region])
        np.testing.assert_array_equal(out[:, region], frames[:, region])

    def test_a_part_inside_the_hole_is_refused(self):
        region = _region()
        with pytest.raises(ValueError):
            F.swap(np.zeros((1, SIZE, SIZE, 3), np.uint8), np.zeros((1, SIZE, SIZE, 3), np.uint8), region, region)


# --------------------------------------------------------------------------- the probe

class TestProbe:
    def test_ridge_path_is_the_closed_form(self):
        rng = np.random.RandomState(0)
        x, y = rng.normal(size=(50, 6)), rng.normal(size=(50, 2))
        path = F.ridge_path(x, y, [0.5, 10.0])
        for weights, alpha in zip(path, [0.5, 10.0]):
            np.testing.assert_allclose(weights, np.linalg.solve(x.T @ x + alpha * np.eye(6), x.T @ y), atol=1e-9)

    def test_the_probe_reads_a_target_carried_by_some_pixels(self):
        rng = np.random.RandomState(0)

        def split(n):
            x = rng.normal(size=(n, 40))
            y = np.stack([x[:, 0] - 2 * x[:, 3], x[:, 5]], 1) + rng.normal(0, 0.05, (n, 2))
            return x, y

        result = F.probe(split(400), split(100), split(100))
        assert result["features"] == 40 and min(result["test_r2"]) > 0.95
        assert result["alpha"] in LEAK_CONFIG.PROBE_ALPHAS
        noise = [(rng.normal(size=(n, 40)), rng.normal(size=(n, 2))) for n in (400, 100, 100)]
        assert max(F.probe(*noise)["test_r2"]) < 0.1

    def test_constant_features_are_left_out(self):
        x = np.zeros((20, 3))
        with pytest.raises(ValueError):
            F.probe((x, np.ones((20, 1))), (x, np.ones((20, 1))), (x, np.ones((20, 1))))

    def test_small_mask_keeps_the_pixels_mostly_inside(self):
        mask = np.zeros((SIZE, SIZE), dtype=bool)
        mask[:, :130] = True
        small = F.small_mask(mask, 64)
        assert small[:, :32].all() and not small[:, 33:].any()


# --------------------------------------------------------------------------- the arms' readings

class TestReadings:
    def test_other_shift_rounds_up(self):
        fraction = LEAK_CONFIG.THIRD_MOMENT_FRACTION
        for shift in (349, 742):
            assert L.other_shift(shift) == math.ceil(fraction * shift)
            assert isinstance(L.other_shift(shift), int)

    def test_standardised_fit_recovers_the_weights(self):
        rng = np.random.RandomState(0)
        a, b = rng.normal(size=500), rng.normal(size=500)
        fit = L.standardised_fit(0.7 * a + 0.3 * b, {"driver": a, "edited": b})
        assert fit["driver"] == pytest.approx(0.7 / np.hypot(0.7, 0.3), abs=0.03)
        assert fit["edited"] == pytest.approx(0.3 / np.hypot(0.7, 0.3), abs=0.03)
        assert fit["r2"] == pytest.approx(1.0)

    def test_leak_block_reads_the_moments_on_the_stored_openings(self):
        rng = np.random.RandomState(0)
        own = {"fan_opening": rng.uniform(0, 1, 100), "mp_opening": rng.uniform(0, 1, 100)}
        # the output follows the driver (50 later) and a little the edited frame
        output = {k: np.roll(v, -50) + 0.3 * v for k, v in own.items()}
        block = L.leak_block(output, own, {"driver": 50, "other_moment": 25, "next_frame": 1})
        for entry in block.values():
            assert entry["r_driver"] > 0.9 and 0.1 < entry["r_edited"] < 0.5
            assert abs(entry["r_other_moment"]) < 0.3
            assert entry["fit_driver_edited"]["driver"] > 0.9 and entry["fit_driver_edited"]["r2"] > 0.99
            assert set(entry["fit_driver_edited_other"]) == {"driver", "edited", "other_moment", "r2"}

    def test_seam_by_disagreement_averages_by_quartile(self, monkeypatch):
        n = 8
        colours = {"inside": [M.BandColour(float(t), (0.0, 0.0, 0.0), 1) for t in range(n)],
                   "outside": [M.BandColour(10.0 + t, (0.0, 0.0, 0.0), 1) for t in range(n)]}
        monkeypatch.setattr(L, "seam_band_colours", lambda *a: colours)
        clip = SimpleNamespace(frames=None, landmarks=None)
        reference = SimpleNamespace(editor_masks=None, lips_masks=None)
        out = L.seam_by_disagreement(None, clip, reference, np.arange(n, dtype=float))
        assert [q["frames"] for q in out["quartiles"]] == [2, 2, 2, 2]
        assert [q["de_inside"] for q in out["quartiles"]] == [0.5, 2.5, 4.5, 6.5]
        assert out["quartiles"][3]["de_outside"] == 16.5

    def test_lips_outside(self):
        region = _region()
        lm = np.tile(_face(), (2, 1, 1))
        lm[:, list(L.LIP_POINTS)] = [128.0, 200.0]
        lm[1, L.LIP_POINTS[0]] = [128.0, 100.0]
        assert L.lips_outside(lm, region)["frames_with_lips_outside"] == 1

    def test_targets_read_each_moment_once_and_regate_for_other_thresholds(self, monkeypatch):
        calls, regates = [], []
        monkeypatch.setattr(L, "mouth_target", lambda frames, lm, scorers, sealed: calls.append(frames[0, 0, 0, 0]) or
                            SimpleNamespace(frames=frames))
        monkeypatch.setattr(L, "regated", lambda target, sealed: regates.append(sealed) or target)
        frames = np.arange(4, dtype=np.uint8)[:, None, None, None] * np.ones((4, 2, 2, 3), np.uint8)
        targets = L.Targets(_clip(frames, np.zeros((4, 106, 2))), scorers=None)
        first = targets.at(2, {"mp_": 0.1})
        assert first.frames[0, 0, 0, 0] == 2
        targets.at(2, {"mp_": 0.1})
        targets.at(2, {"mp_": 0.2})
        targets.at(1, {"mp_": 0.1})
        assert calls == [2, 1] and regates == [{"mp_": 0.2}]


class TestArms:
    def _setting(self, tmp_path):
        n = 6
        base = _face()
        centre = A.crop_centre(SIZE)
        scales = np.linspace(0.95, 1.05, n)
        moves = np.stack([np.concatenate([s * np.eye(2), ((1 - s) * centre)[:, None]], axis=1) for s in scales])
        landmarks = A.apply(moves, np.broadcast_to(base, (n,) + base.shape))
        clip = _clip(_textured(n), landmarks)
        return L.Setting(clip=clip, driver=None, shift=3, other=2, target=base[list(LEAK_CONFIG.STABLE_POINTS)],
                         region=_region(), source_video=Path("unused.mp4"), out_dir=tmp_path)

    def test_each_arm_changes_only_the_edited_frames_it_names(self, tmp_path):
        setting = self._setting(tmp_path)
        clip = setting.clip
        as_is = L.build_arm("as_is", setting)
        assert as_is.clip is clip and not as_is.changed
        for name in ("aligned", "other_alignment"):
            arm = L.build_arm(name, setting)
            assert arm.changed and arm.warps.shape == (len(clip), 2, 3)
            assert not np.array_equal(arm.clip.landmarks, clip.landmarks)
        swapped = L.build_arm("swap_rest", setting)
        np.testing.assert_array_equal(swapped.clip.landmarks, clip.landmarks)
        np.testing.assert_array_equal(swapped.clip.frames[:, setting.region], clip.frames[:, setting.region])
        assert swapped.moment == setting.other
        edge = L.build_arm("swap_edge", setting)
        assert edge.moment == LEAK_CONFIG.NEXT_MOMENT
        with pytest.raises(ValueError):
            L.build_arm("nothing", setting)

    def test_the_geometry_of_a_warp(self, tmp_path):
        setting = self._setting(tmp_path)
        arm = L.build_arm("aligned", setting)
        jaw = np.linspace(0, 0.5, len(setting.clip))
        out = L.geometry(arm, setting.region, jaw)
        # the faces were drawn larger with the jaw: the re-alignment shrinks them back
        assert out["warp"]["scale"]["r_jaw_open"] < -0.99
        assert "frames_with_lips_outside" in out

    def test_the_summary_line_shows_a_missing_correlation_as_a_dash(self):
        fan = {"r_driver": 0.5, "r_edited": None, "r_other_moment": 0.1}
        report = {"arm": "as_is", "cross": {"sync": {"lse_c": 7.0}, "mouth": {"opening_corr_edited": None}},
                  "leak": {"fan": fan, "mediapipe": {"r_edited": 0.2}},
                  "other_moment": {"mouth": {"opening_corr": 0.3}}}
        line = L.summary_line(report)
        assert "r edited (stored) - / MediaPipe 0.200" in line
        assert "r arm's moment 0.300" in line


def test_seam_colour_averages_the_band_colours():
    rng = np.random.RandomState(0)
    landmarks = np.tile(_face(), (2, 1, 1)).astype(np.float32)
    source = np.full((2, SIZE, SIZE, 3), 180, dtype=np.uint8)
    output = np.clip(source.astype(int) + rng.randint(-20, 20, source.shape), 0, 255).astype(np.uint8)
    mouth, lips = M.masks_of(landmarks, (SIZE, SIZE))
    colours = M.seam_band_colours(output, source, mouth, lips, landmarks)
    summary = M.seam_colour(output, source, mouth, lips, landmarks)
    for side in ("inside", "outside"):
        assert summary[f"de_{side}"] == pytest.approx(np.mean([c.delta_e for c in colours[side]]))
