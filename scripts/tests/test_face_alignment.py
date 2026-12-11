"""
EX-24, Step 3: the crop fitted on the 106-point landmarks that do not move with the mouth
(FaceExtractor's stable_points alignment), the transforms preprocessing saves, and a
character prepared again with the frames of another (prepare_character --same-frames-as).

InsightFace is replaced by a fake analyzer whose faces are a known similarity of a template,
with the mouth corners moving as if the mouth opened; the videos are small synthetic files
whose frames carry their own index.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from flash_lips.scripts.data.config import (
    CONFIG,
    FACE_ALIGNMENT_FIVE_POINTS,
    FACE_ALIGNMENT_STABLE_POINTS,
    FACE_ALIGNMENTS,
    FILES,
)
from flash_lips.scripts.evaluation.config import LEAK_CONFIG
from flash_lips.scripts.preprocessing import face_extraction as fe
from flash_lips.scripts.preprocessing import prepare_character as pc
from flash_lips.scripts.preprocessing.character_data_pipeline import (
    CharacterDataPipeline,
    preparation_differences,
    recorded_videos,
    reference_pool_indices,
)

SIZE = CONFIG.DEFAULT_FACE_SIZE
STABLE = list(CONFIG.STABLE_LANDMARK_IDX)
STABLE_PX = np.asarray(CONFIG.STABLE_LANDMARKS_NORMALIZED, dtype=np.float64) * SIZE
CANONICAL_PX = fe.CANONICAL_LANDMARKS_5_NORMALIZED.astype(np.float64) * SIZE
MOUTH_CORNERS = [3, 4]  # of the five detector points
# The synthetic videos: a frame's index is written in its two halves' grey levels
VIDEO_SIZE = (128, 96)
LEVEL_BASE, LEVEL_STEP, LEVELS = 10, 10, 23


def _similarity(scale: float, degrees: float, tx: float, ty: float) -> np.ndarray:
    a = np.radians(degrees)
    return np.array([[scale * np.cos(a), -scale * np.sin(a), tx],
                     [scale * np.sin(a), scale * np.cos(a), ty]])


def _apply(m: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ m[:, :2].T + m[:, 2]


def _invert(m: np.ndarray) -> np.ndarray:
    return np.linalg.inv(np.vstack([m, [0, 0, 1]]))[:2]


def _crop_template() -> np.ndarray:
    """(106, 2) a face in crop pixels: the stable points on their fixed positions, the rest
    spread over the crop."""
    points = np.random.default_rng(0).uniform(40, SIZE - 40, (CONFIG.N_LANDMARKS, 2))
    points[STABLE] = STABLE_PX
    return points


def _face(crop_to_source: np.ndarray, opening: float = 0.0, score: float = 0.95) -> SimpleNamespace:
    """A detected face: the template's landmarks and the five-point template carried into
    the source frame by crop_to_source, with the mouth corners `opening` crop pixels lower."""
    kps = CANONICAL_PX.copy()
    kps[MOUTH_CORNERS, 1] += opening
    return SimpleNamespace(bbox=np.array([0.0, 0.0, 50.0, 50.0]), det_score=score,
                           kps=_apply(crop_to_source, kps).astype(np.float32),
                           landmark_2d_106=_apply(crop_to_source, _crop_template()).astype(np.float32))


def _opening(index: int) -> float:
    """Frame index's mouth opening: how far its mouth corners drop, in crop pixels."""
    return 4.0 * (1 + np.sin(0.5 * index))


def _frame_pose(index: int) -> np.ndarray:
    """Frame index's crop-to-source similarity: the face small in the frame, moving a little."""
    return _similarity(0.25 + 0.002 * np.sin(index), 3.0 * np.sin(0.3 * index), 30 + np.sin(index), 20.0)


def _extractor(alignment: str, face) -> fe.FaceExtractor:
    extractor = fe.FaceExtractor(providers=["CPUExecutionProvider"], alignment=alignment)
    extractor._face_analyzer = SimpleNamespace(get=lambda frame: [] if face is None else [face])
    return extractor


# --------------------------------------------------------------------------- the fit


class TestStablePointsFit:
    def test_a_known_similarity_is_recovered(self):
        source_to_crop = _similarity(3.7, -8.0, -55.0, 12.0)
        landmarks = _apply(_invert(source_to_crop), _crop_template())
        extractor = fe.FaceExtractor(alignment=FACE_ALIGNMENT_STABLE_POINTS)
        transform = extractor.fit_transform(np.zeros((CONFIG.N_LANDMARKS_5, 2)), landmarks)
        np.testing.assert_allclose(transform, source_to_crop, atol=1e-9)

    def test_the_fit_ignores_the_mouth(self):
        """The mouth corners drop by 12 px: the stable fit is the same as with the mouth
        closed, and puts the stable points on their fixed positions."""
        pose = _frame_pose(3)
        frame = np.zeros((96, 128, 3), dtype=np.uint8)
        closed = _extractor(FACE_ALIGNMENT_STABLE_POINTS, _face(pose)).extract(frame)
        result = _extractor(FACE_ALIGNMENT_STABLE_POINTS, _face(pose, opening=12.0)).extract(frame)
        np.testing.assert_allclose(result.transform, _invert(pose), atol=1e-6)
        np.testing.assert_allclose(result.transform, closed.transform, atol=1e-12)
        np.testing.assert_allclose(result.landmarks[STABLE], STABLE_PX, atol=1e-4)
        np.testing.assert_allclose(result.keypoints, _face(pose, opening=12.0).kps)
        assert result.face_crop.shape == (SIZE, SIZE, 3)

    def test_least_squares_on_every_stable_point(self):
        """One point off by 3 px moves the fit, as the least-squares fit of all seven says."""
        from flash_lips.scripts.utils.geometry import similarity_matrix

        landmarks = _apply(_invert(_similarity(2.0, 5.0, -10.0, -4.0)), _crop_template())
        landmarks[STABLE[0], 0] += 3.0
        transform = fe.FaceExtractor(alignment=FACE_ALIGNMENT_STABLE_POINTS).fit_transform(np.zeros((CONFIG.N_LANDMARKS_5, 2)), landmarks)
        np.testing.assert_allclose(transform, similarity_matrix(landmarks[STABLE][None], STABLE_PX[None])[0])
        residual = np.linalg.norm(_apply(transform, landmarks[STABLE]) - STABLE_PX, axis=-1)
        assert residual.max() < 3.0 * 2.0 and np.all(residual > 0)

    def test_the_five_point_default_is_the_least_median_fit(self):
        """The default alignment fits the five detector points with cv2.LMEDS onto the
        five-point template, whatever the 106-point landmarks say."""
        face = _face(_frame_pose(5), opening=9.0)
        face.landmark_2d_106 = face.landmark_2d_106 + 40.0
        extractor = fe.FaceExtractor(providers=["CPUExecutionProvider"])
        extractor._face_analyzer = SimpleNamespace(get=lambda frame: [face])
        assert extractor.alignment == FACE_ALIGNMENT_FIVE_POINTS == CONFIG.DEFAULT_FACE_ALIGNMENT
        result = extractor.extract(np.zeros((96, 128, 3), dtype=np.uint8))
        expected, _ = cv2.estimateAffinePartial2D(face.kps.astype(np.float32), extractor.canonical_landmarks,
                                                  method=cv2.LMEDS)
        np.testing.assert_allclose(result.transform, expected)
        np.testing.assert_allclose(result.landmarks, _apply(expected, face.landmark_2d_106), atol=1e-4)

    def test_no_106_point_landmarks_is_a_failed_frame(self):
        face = _face(_frame_pose(1))
        face.landmark_2d_106 = None
        assert not _extractor(FACE_ALIGNMENT_STABLE_POINTS, face).extract(np.zeros((96, 128, 3), np.uint8)).success

    def test_unknown_alignment_is_refused(self):
        with pytest.raises(ValueError, match="Unknown face alignment 'eyes'"):
            fe.FaceExtractor(alignment="eyes")
        with pytest.raises(ValueError, match="landmark_2d_106"):
            fe.FaceExtractor(alignment=FACE_ALIGNMENT_STABLE_POINTS, allowed_modules=("detection",))
        fe.FaceExtractor(alignment=FACE_ALIGNMENT_STABLE_POINTS, allowed_modules=("detection", "landmark_2d_106"))
        with pytest.raises(ValueError, match="Unknown face alignment"):
            CharacterDataPipeline(character_name="c", output_dir=".", face_alignment="eyes")

    def test_the_cli_offers_the_alignments(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, "argv", ["prepare_character", "--name", "c", "--output-dir", str(tmp_path),
                                          "--video", "v.mp4", "--alignment", "eyes"])
        with pytest.raises(SystemExit) as exit_info:
            pc.main()
        assert exit_info.value.code == 2  # argparse's refusal of a choice
        assert FACE_ALIGNMENTS == (FACE_ALIGNMENT_FIVE_POINTS, FACE_ALIGNMENT_STABLE_POINTS)

    def test_the_positions_are_the_points_the_evaluation_reads(self):
        assert LEAK_CONFIG.STABLE_POINTS == CONFIG.STABLE_LANDMARK_IDX
        assert len(CONFIG.STABLE_LANDMARKS_NORMALIZED) == len(CONFIG.STABLE_LANDMARK_IDX)
        positions = np.asarray(CONFIG.STABLE_LANDMARKS_NORMALIZED)
        # eye corners left to right on one row, the bridge's top between the inner corners
        assert np.all(np.diff(positions[:4, 0]) > 0)
        assert positions[1, 0] < positions[4, 0] < positions[2, 0]

    def test_the_positions_are_the_training_mean(self):
        """The recorded positions are what alignment.py's `target` computes from the local
        obama_bench_train (skipped without it)."""
        from flash_lips.scripts.evaluation.alignment import training_target

        character = Path(__file__).parents[2] / "data" / "characters" / "obama_bench_train"
        if not (character / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE).exists():
            pytest.skip(f"{character} is not on this machine")
        np.testing.assert_allclose(training_target(character) / SIZE, CONFIG.STABLE_LANDMARKS_NORMALIZED, atol=1e-6)


# --------------------------------------------------------------------------- the pipeline


def _write_video(path: Path, n_frames: int) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), CONFIG.DEFAULT_TARGET_FPS, VIDEO_SIZE)
    width, height = VIDEO_SIZE
    for i in range(n_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :width // 2] = LEVEL_BASE + LEVEL_STEP * (i // LEVELS)
        frame[:, width // 2:] = LEVEL_BASE + LEVEL_STEP * (i % LEVELS)
        writer.write(frame)
    writer.release()
    return path


def _frame_index(frame: np.ndarray) -> int:
    width = frame.shape[1]
    high = round((frame[:, :width // 2].mean() - LEVEL_BASE) / LEVEL_STEP)
    low = round((frame[:, width // 2:].mean() - LEVEL_BASE) / LEVEL_STEP)
    return int(high * LEVELS + low)


class _Analyzer:
    """InsightFace's stand-in: frame i has the face of _frame_pose(i), its mouth opening with
    i; scores[i] overrides its detection score, and the frames in `none` have no face."""

    def __init__(self, scores=None, none=()):
        self.scores, self.none, self.seen = dict(scores or {}), set(none), []

    def get(self, frame):
        i = _frame_index(frame)
        self.seen.append(i)
        if i in self.none:
            return []
        return [_face(_frame_pose(i), opening=_opening(i), score=self.scores.get(i, 0.95))]


@pytest.fixture
def analyzer(monkeypatch):
    """Every FaceExtractor made from here on finds its faces with one _Analyzer."""
    fake = _Analyzer()
    monkeypatch.setattr(fe.FaceExtractor, "face_analyzer", property(lambda self: fake))
    return fake


class TestTransformsSaved:
    def test_each_frame_keeps_its_transform_and_five_points(self, tmp_path, analyzer):
        video = _write_video(tmp_path / "v.mp4", 30)
        analyzer.none = {4}
        pipeline = CharacterDataPipeline("c", output_dir=str(tmp_path), face_alignment=FACE_ALIGNMENT_STABLE_POINTS)
        stats = pipeline.process_video(str(video), skip_audio=True)
        assert (stats.processed_frames, stats.failed_frames) == (29, 1)
        landmarks_dir = tmp_path / "c" / FILES.LANDMARKS_DIR
        transforms = np.load(landmarks_dir / FILES.TRANSFORMS_FILE)
        keypoints = np.load(landmarks_dir / FILES.KEYPOINTS_FILE)
        landmarks = np.load(landmarks_dir / FILES.LANDMARKS_FILE)
        source = np.load(landmarks_dir / FILES.SOURCE_INDICES_FILE)
        assert transforms.shape == (29, 2, 3) and keypoints.shape == (29, CONFIG.N_LANDMARKS_5, 2)
        assert 4 not in source
        for row, i in enumerate(source):
            face = _face(_frame_pose(int(i)), opening=_opening(int(i)))
            # the fake's landmarks are float32, as InsightFace's
            np.testing.assert_allclose(transforms[row], _invert(_frame_pose(int(i))), atol=1e-4)
            np.testing.assert_allclose(keypoints[row], face.kps)
            np.testing.assert_allclose(landmarks[row], _apply(transforms[row], face.landmark_2d_106), atol=1e-6)
        metadata = json.loads((tmp_path / "c" / FILES.METADATA_FILE).read_text())
        assert metadata["face_alignment"] == FACE_ALIGNMENT_STABLE_POINTS
        validation = pipeline.validate_output()
        assert validation["stats"]["transforms_shape"] == (29, 2, 3)
        assert validation["stats"]["face_alignment"] == FACE_ALIGNMENT_STABLE_POINTS

        np.save(landmarks_dir / FILES.TRANSFORMS_FILE, transforms[:-1])
        assert any(FILES.TRANSFORMS_FILE in issue and "shape" in issue for issue in pipeline.validate_output()["issues"])

    def test_metadata_without_an_alignment_is_the_five_point_fit(self, tmp_path):
        from flash_lips.scripts.preprocessing.character_data_pipeline import recorded_face_alignment

        assert recorded_face_alignment(tmp_path) is None
        (tmp_path / FILES.METADATA_FILE).write_text(json.dumps({"character_name": "c"}))
        assert recorded_face_alignment(tmp_path) == FACE_ALIGNMENT_FIVE_POINTS

    def test_a_second_video_appends_its_transforms(self, tmp_path, analyzer):
        pipeline = CharacterDataPipeline("c", output_dir=str(tmp_path))
        pipeline.process_video(str(_write_video(tmp_path / "a.mp4", 6)), skip_audio=True)
        pipeline.process_video(str(_write_video(tmp_path / "b.mp4", 5)), skip_audio=True)
        landmarks_dir = tmp_path / "c" / FILES.LANDMARKS_DIR
        assert np.load(landmarks_dir / FILES.TRANSFORMS_FILE).shape == (11, 2, 3)
        assert np.load(landmarks_dir / FILES.KEYPOINTS_FILE).shape == (11, CONFIG.N_LANDMARKS_5, 2)

    def test_one_character_takes_one_alignment(self, tmp_path, analyzer):
        CharacterDataPipeline("c", output_dir=str(tmp_path)).process_video(
            str(_write_video(tmp_path / "a.mp4", 4)), skip_audio=True)
        stable = CharacterDataPipeline("c", output_dir=str(tmp_path), face_alignment=FACE_ALIGNMENT_STABLE_POINTS)
        with pytest.raises(ValueError, match="five_points face alignment"):
            stable.process_video(str(_write_video(tmp_path / "b.mp4", 4)), skip_audio=True)
        with pytest.raises(ValueError, match="misstate"):
            stable.save_metadata()

    def test_frames_without_transforms_are_not_appended_to(self, tmp_path, analyzer):
        pipeline = CharacterDataPipeline("c", output_dir=str(tmp_path))
        pipeline.process_video(str(_write_video(tmp_path / "a.mp4", 4)), skip_audio=True)
        (tmp_path / "c" / FILES.LANDMARKS_DIR / FILES.TRANSFORMS_FILE).unlink()
        with pytest.raises(ValueError, match="without saved transforms"):
            CharacterDataPipeline("c", output_dir=str(tmp_path)).process_video(
                str(_write_video(tmp_path / "b.mp4", 4)), skip_audio=True)


class TestKeptFrames:
    def test_only_the_kept_frames_are_cut_whatever_their_score(self, tmp_path, analyzer):
        analyzer.scores = {6: 0.5}
        pipeline = CharacterDataPipeline("c", output_dir=str(tmp_path))
        stats = pipeline.process_video(str(_write_video(tmp_path / "v.mp4", 12)), skip_audio=True,
                                       kept_frames=[1, 2, 6, 9])
        assert stats.processed_frames == 4
        np.testing.assert_array_equal(np.load(tmp_path / "c" / FILES.LANDMARKS_DIR / FILES.SOURCE_INDICES_FILE),
                                      [1, 2, 6, 9])
        assert sorted(analyzer.seen) == [1, 2, 6, 9]

    def test_a_kept_frame_without_a_face_is_an_error(self, tmp_path, analyzer):
        analyzer.none = {2}
        with pytest.raises(ValueError, match="No face in kept frame 2"):
            CharacterDataPipeline("c", output_dir=str(tmp_path)).process_video(
                str(_write_video(tmp_path / "v.mp4", 6)), skip_audio=True, kept_frames=[1, 2])

    def test_a_kept_frame_beyond_the_end_is_an_error(self, tmp_path, analyzer):
        with pytest.raises(ValueError, match="ends before kept frames"):
            CharacterDataPipeline("c", output_dir=str(tmp_path)).process_video(
                str(_write_video(tmp_path / "v.mp4", 6)), skip_audio=True, kept_frames=[1, 8])

    def test_not_with_max_frames(self, tmp_path, analyzer):
        with pytest.raises(ValueError, match="max_frames"):
            CharacterDataPipeline("c", output_dir=str(tmp_path)).process_video(
                str(_write_video(tmp_path / "v.mp4", 6)), skip_audio=True, kept_frames=[1], max_frames=3)


# --------------------------------------------------------------------------- the same frames again


# Enough frames for one validation, one test and two training segments
SAME_FRAMES_VIDEO = 4 * round(CONFIG.SPLIT_SEGMENT_SECONDS * CONFIG.DEFAULT_TARGET_FPS)


def _prepare(monkeypatch, tmp_path: Path, name: str, *extra: str) -> int:
    """prepare_character on the synthetic video, without audio; its exit code."""
    argv = ["prepare_character", "--video", str(tmp_path / "Clip.mp4"), "--name", name,
            "--output-dir", str(tmp_path / "characters"), "--skip-audio", "--n-references", "8", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        pc.main()
    return exit_info.value.code


class TestSameFramesAs:
    @pytest.fixture
    def reference(self, tmp_path, monkeypatch, analyzer):
        """A five-point character of the synthetic clip: frames 7 and 8 under the score,
        frame 300 without a face."""
        _write_video(tmp_path / "Clip.mp4", SAME_FRAMES_VIDEO)
        analyzer.scores, analyzer.none = {7: 0.79, 8: 0.5}, {300}
        _prepare(monkeypatch, tmp_path, "ref")
        return tmp_path / "characters" / "ref"

    def test_the_frames_splits_and_pool_are_the_reference_s(self, tmp_path, monkeypatch, analyzer, reference):
        kept = np.load(reference / FILES.LANDMARKS_DIR / FILES.SOURCE_INDICES_FILE)
        assert not {7, 8, 300} & set(kept.tolist()) and len(kept) == SAME_FRAMES_VIDEO - 3
        # Detection differs a little on another GPU: a kept frame under the score now, a
        # dropped one over it
        analyzer.scores, analyzer.none = {7: 0.81, 50: 0.79}, set()
        analyzer.seen = []
        _prepare(monkeypatch, tmp_path, "stable", "--alignment", FACE_ALIGNMENT_STABLE_POINTS,
                 "--same-frames-as", str(reference))
        stable = tmp_path / "characters" / "stable"
        assert preparation_differences(stable, reference) == []
        assert sorted(analyzer.seen) == sorted(kept.tolist())
        assert reference_pool_indices(stable) == reference_pool_indices(reference)
        assert len(list((stable / FILES.STAGE1_DIR / FILES.REFERENCE_DIR).glob("ref_*.png"))) == 8
        assert json.loads((stable / FILES.METADATA_FILE).read_text())["face_alignment"] == FACE_ALIGNMENT_STABLE_POINTS
        np.testing.assert_allclose(np.load(stable / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE)[:, STABLE],
                                   np.broadcast_to(STABLE_PX, (len(kept), len(STABLE), 2)), atol=1e-4)

    def test_a_kept_frame_without_a_face_stops_it(self, tmp_path, monkeypatch, analyzer, reference):
        analyzer.none = {60}
        with pytest.raises(ValueError, match="No face in kept frame 60"):
            _prepare(monkeypatch, tmp_path, "stable", "--alignment", FACE_ALIGNMENT_STABLE_POINTS,
                     "--same-frames-as", str(reference))

    def test_differences_are_named(self, tmp_path, reference):
        import shutil

        copy = tmp_path / "copy"
        shutil.copytree(reference, copy)
        assert preparation_differences(copy, reference) == []
        splits = copy / FILES.STAGE1_DIR / FILES.SPLITS_DIR
        (splits / FILES.VAL_SPLIT).write_text((splits / FILES.VAL_SPLIT).read_text().split("\n", 1)[1])
        pool = copy / FILES.STAGE1_DIR / FILES.REFERENCE_DIR / FILES.REFERENCE_INDICES_FILE
        pool.write_text(pool.read_text().split("\n", 1)[1])
        source = copy / FILES.LANDMARKS_DIR / FILES.SOURCE_INDICES_FILE
        np.save(source, np.load(source) + 1)
        differences = preparation_differences(copy, reference)
        assert len(differences) == 3
        assert any(FILES.VAL_SPLIT in d for d in differences)
        assert any("reference pool" in d for d in differences)
        assert any(FILES.SOURCE_INDICES_FILE in d for d in differences)

    def test_other_videos_or_settings_are_refused(self, tmp_path, monkeypatch, reference):
        other = _write_video(tmp_path / "Other.mp4", 5)
        with pytest.raises(SystemExit, match="was prepared from Clip.mp4"):
            pc.same_frames_plan([other], reference, SIZE, CONFIG.DEFAULT_TARGET_FPS, with_audio=False)
        with pytest.raises(SystemExit, match="--face-size 256"):
            pc.same_frames_plan([tmp_path / "Clip.mp4"], reference, 128, CONFIG.DEFAULT_TARGET_FPS, with_audio=False)
        with pytest.raises(SystemExit, match="no audio-video offset"):
            pc.same_frames_plan([tmp_path / "Clip.mp4"], reference, SIZE, CONFIG.DEFAULT_TARGET_FPS, with_audio=True)
        assert "not with --max-frames" in str(
            _prepare(monkeypatch, tmp_path, "x", "--same-frames-as", str(reference), "--max-frames", "3"))
        assert "is the character being prepared" in str(
            _prepare(monkeypatch, tmp_path, "ref", "--same-frames-as", str(reference)))

    def test_the_recorded_offset_is_carried_over(self, reference):
        metadata_path = reference / FILES.METADATA_FILE
        metadata = json.loads(metadata_path.read_text())
        sync = {"confident_windows": 5, "windows": 5, "agreement": 1.0, "agreement_frames": 1, "confidence": 8.0}
        for stats in metadata["processing_stats"].values():
            stats.update(av_offset_frames=-6, av_offset_method="syncnet", av_sync=sync)
        metadata_path.write_text(json.dumps(metadata))
        (video,) = recorded_videos(reference)
        assert (video.av_offset.frames, video.av_offset.method, video.av_offset.sync) == (-6, "syncnet", sync)
        np.testing.assert_array_equal(video.kept_frames,
                                      np.load(reference / FILES.LANDMARKS_DIR / FILES.SOURCE_INDICES_FILE))

    def test_the_pool_must_come_from_the_training_split(self, tmp_path, reference):
        pipeline = CharacterDataPipeline("ref", output_dir=str(reference.parent))
        val = int((reference / FILES.STAGE1_DIR / FILES.SPLITS_DIR / FILES.VAL_SPLIT).read_text().split()[0])
        with pytest.raises(ValueError, match="not in the training split"):
            pipeline.use_reference_pool([val])
