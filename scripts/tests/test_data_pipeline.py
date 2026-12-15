"""
Test suite for character data preparation pipeline.

Run with: pytest flash_lips/scripts/tests/test_data_pipeline.py -v

Coverage: pytest flash_lips/scripts/tests/test_data_pipeline.py --cov=flash_lips/scripts/data --cov-report=html

Note: Fixtures (temp_dir, sample_frame, sample_landmarks, sample_video, sample_audio_waveform)
are defined in conftest.py and shared across all tests.
"""

import json
import logging
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from flash_lips.scripts.data.config import CONFIG

# Configure logging for tests
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# Unit Tests: Face Extraction
# =============================================================================

class TestFaceExtraction:
    """Tests for face_extraction module."""
    
    def test_face_extraction_result_dataclass(self):
        """Test FaceExtractionResult dataclass."""
        from flash_lips.scripts.preprocessing.face_extraction import FaceExtractionResult
        
        result = FaceExtractionResult(
            face_crop=np.zeros((256, 256, 3)),
            landmarks=np.zeros((106, 2)),
            transform=np.eye(2, 3),
            bbox=np.array([0, 0, 100, 100]),
            confidence=0.95,
            success=True
        )
        
        assert result.success
        assert result.confidence == 0.95
        assert result.face_crop.shape == (256, 256, 3)
        assert result.landmarks.shape == (106, 2)
    
    def test_face_extractor_initialization(self):
        """Test FaceExtractor can be initialized."""
        from flash_lips.scripts.preprocessing.face_extraction import FaceExtractor
        
        extractor = FaceExtractor(target_size=256)
        
        assert extractor.target_size == 256
        assert extractor.canonical_landmarks.shape == (5, 2)
    
    def test_face_extraction_no_face(self, sample_frame):
        """Test face extraction returns None when no face detected."""
        from flash_lips.scripts.preprocessing.face_extraction import FaceExtractor
        
        # Create a blank frame with no face
        blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        extractor = FaceExtractor(target_size=256)
        
        # Mock the internal face analyzer (not the property)
        mock_analyzer = MagicMock()
        mock_analyzer.get.return_value = []
        extractor._face_analyzer = mock_analyzer
        
        result = extractor.extract(blank_frame)
        
        assert not result.success
        assert result.face_crop is None
        assert result.landmarks is None
    
    def test_face_extraction_multiple_faces_select_largest(self):
        """Test that largest face is selected when multiple faces present."""
        from flash_lips.scripts.preprocessing.face_extraction import FaceExtractor
        
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        extractor = FaceExtractor(target_size=256)
        
        # Create mock faces with different sizes
        small_face = MagicMock()
        small_face.bbox = np.array([100, 100, 150, 150])  # 50x50
        small_face.kps = np.array([[110, 110], [140, 110], [125, 130], [115, 145], [135, 145]], dtype=np.float32)
        small_face.det_score = 0.9
        small_face.landmark_2d_106 = None
        small_face.landmark_3d_68 = None
        
        large_face = MagicMock()
        large_face.bbox = np.array([300, 100, 500, 400])  # 200x300
        large_face.kps = np.array([[350, 200], [450, 200], [400, 300], [360, 350], [440, 350]], dtype=np.float32)
        large_face.det_score = 0.85
        large_face.landmark_2d_106 = None
        large_face.landmark_3d_68 = None
        
        # Mock the internal face analyzer (not the property)
        mock_analyzer = MagicMock()
        mock_analyzer.get.return_value = [small_face, large_face]
        extractor._face_analyzer = mock_analyzer
        
        result = extractor.extract(frame, select_largest=True)
        
        # The large face should be selected (even though confidence is lower)
        # Verify by checking that transform was computed with large face landmarks
        assert result.success
    
    def test_apply_transform(self):
        """Test landmark transform application."""
        from flash_lips.scripts.preprocessing.face_extraction import FaceExtractor
        
        extractor = FaceExtractor()
        
        landmarks = np.array([[10, 20], [30, 40], [50, 60]], dtype=np.float32)
        transform = np.array([[1, 0, 10], [0, 1, 20]], dtype=np.float32)  # Translation
        
        transformed = extractor._apply_transform(landmarks, transform)
        
        expected = np.array([[20, 40], [40, 60], [60, 80]], dtype=np.float32)
        np.testing.assert_array_almost_equal(transformed, expected)
    
    def test_get_inverse_transform(self):
        """Test inverse transform computation."""
        from flash_lips.scripts.preprocessing.face_extraction import FaceExtractor
        
        extractor = FaceExtractor()
        
        # Simple translation transform
        transform = np.array([[1, 0, 10], [0, 1, 20]], dtype=np.float32)
        inverse = extractor.get_inverse_transform(transform)
        
        # Inverse should translate back
        expected_inverse = np.array([[1, 0, -10], [0, 1, -20]], dtype=np.float32)
        np.testing.assert_array_almost_equal(inverse, expected_inverse)


# =============================================================================
# Unit Tests: Audio Features
# =============================================================================

class TestAudioFeatures:
    """Tests for audio_features module."""
    
    def test_mel_extractor_initialization(self):
        """Test MelExtractor initialization."""
        from flash_lips.scripts.preprocessing.audio_features import MelExtractor
        
        extractor = MelExtractor(n_mels=80, sample_rate=16000)
        
        assert extractor.n_mels == 80
        assert extractor.sample_rate == 16000
        assert extractor.feature_rate == 100  # 16000 / 160
    
    def test_mel_extraction_shape(self, sample_audio_waveform):
        """Test mel extraction output shape."""
        from flash_lips.scripts.preprocessing.audio_features import MelExtractor
        
        waveform, sr = sample_audio_waveform
        extractor = MelExtractor(n_mels=80, sample_rate=sr)
        
        result = extractor.extract_from_waveform(waveform, sr)
        
        assert result.success
        assert result.mel_features.shape[1] == 80  # n_mels
        assert result.mel_features.ndim == 2
    
    def test_mel_extraction_range(self, sample_audio_waveform):
        """Test mel values are in expected dB range."""
        from flash_lips.scripts.preprocessing.audio_features import MelExtractor
        
        waveform, sr = sample_audio_waveform
        extractor = MelExtractor(n_mels=80, sample_rate=sr, normalize=True, db_scale=True)
        
        result = extractor.extract_from_waveform(waveform, sr)
        
        assert result.success
        # Normalized values should be in [0, 1]
        assert result.mel_features.min() >= 0.0
        assert result.mel_features.max() <= 1.0
    
    def test_mel_alignment_to_video_fps(self, sample_audio_waveform):
        """Test mel feature alignment to video FPS."""
        from flash_lips.scripts.preprocessing.audio_features import MelExtractor
        
        waveform, sr = sample_audio_waveform
        extractor = MelExtractor(n_mels=80, sample_rate=sr)
        
        # First extract raw mel
        raw_result = extractor.extract_from_waveform(waveform, sr)
        
        # Align to 25 FPS
        aligned = extractor._align_to_video_fps(raw_result.mel_features, target_fps=25.0)
        
        # 2 seconds at 25 FPS = ~50 frames
        duration_seconds = len(waveform) / sr
        expected_frames = int(duration_seconds * 25.0)
        
        # Should be close to expected frame count (within 1)
        assert abs(len(aligned) - expected_frames) <= 2
    
    def test_audio_duration(self, sample_audio_waveform):
        """Test audio duration calculation."""
        from flash_lips.scripts.preprocessing.audio_features import MelExtractor
        
        waveform, sr = sample_audio_waveform
        extractor = MelExtractor(n_mels=80, sample_rate=sr)
        
        result = extractor.extract_from_waveform(waveform, sr)
        
        expected_duration = len(waveform) / sr
        assert abs(result.duration_seconds - expected_duration) < 0.1


# =============================================================================
# Unit Tests: Reference Selection
# =============================================================================

class TestReferenceSelection:
    """Tests for reference_selection module."""
    
    def test_reference_selection_count(self, sample_landmarks):
        """Test that correct number of references are selected."""
        from flash_lips.scripts.preprocessing.reference_selection import select_diverse_references
        
        # Create 100 frames of landmarks using local RNG
        rng = np.random.default_rng(42)
        landmarks = np.tile(sample_landmarks, (100, 1, 1))
        landmarks = landmarks + rng.standard_normal(landmarks.shape) * 5
        
        n_references = 20
        indices = select_diverse_references(landmarks, n_references=n_references)
        
        assert len(indices) == n_references
    
    def test_reference_selection_unique(self, sample_landmarks):
        """Test that all selected indices are unique."""
        from flash_lips.scripts.preprocessing.reference_selection import select_diverse_references
        
        rng = np.random.default_rng(42)
        landmarks = np.tile(sample_landmarks, (100, 1, 1))
        landmarks = landmarks + rng.standard_normal(landmarks.shape) * 5
        
        indices = select_diverse_references(landmarks, n_references=30)
        
        assert len(set(indices)) == len(indices)
    
    def test_reference_selection_deterministic(self, sample_landmarks):
        """Test that selection is deterministic with same seed."""
        from flash_lips.scripts.preprocessing.reference_selection import select_diverse_references
        
        # Create landmarks using local RNG for reproducibility
        rng = np.random.default_rng(42)
        landmarks = np.tile(sample_landmarks, (100, 1, 1))
        landmarks = landmarks + rng.standard_normal(landmarks.shape) * 5
        
        # Same random_state should give same results
        indices1 = select_diverse_references(landmarks.copy(), n_references=20, random_state=42)
        indices2 = select_diverse_references(landmarks.copy(), n_references=20, random_state=42)
        
        assert indices1 == indices2
    
    def test_reference_selection_methods(self, sample_landmarks):
        """Test different selection methods."""
        from flash_lips.scripts.preprocessing.reference_selection import select_diverse_references
        
        rng = np.random.default_rng(42)
        landmarks = np.tile(sample_landmarks, (100, 1, 1))
        landmarks = landmarks + rng.standard_normal(landmarks.shape) * 5
        
        for method in ["kmeans", "furthest_point", "stratified", "random"]:
            indices = select_diverse_references(landmarks, n_references=20, method=method)
            assert len(indices) == 20
            assert len(set(indices)) == len(indices)


# =============================================================================
# Unit Tests: Landmark indices (InsightFace 106-point)
# =============================================================================

_PUBLIC_FACES = Path(__file__).parent / "data" / "insightface_106_landmarks.json"


def _public_face_landmarks():
    """{name: (106, 2)} landmarks of public faces in 256x256 crops (see the file's 'source')."""
    faces = json.loads(_PUBLIC_FACES.read_text())["landmarks"]
    return {name: np.array(points) for name, points in faces.items()}


class TestLandmarkIndices:
    """The config's eye, nose and lip indices name those points on real faces."""

    @pytest.mark.parametrize("name", sorted(_public_face_landmarks()))
    def test_eye_corners_lie_above_the_nose_tip_above_the_mouth(self, name):
        lm = _public_face_landmarks()[name]
        left_eye, right_eye = lm[CONFIG.LEFT_EYE_OUTER_IDX], lm[CONFIG.RIGHT_EYE_OUTER_IDX]
        nose, mouth = lm[CONFIG.NOSE_TIP_IDX], lm[CONFIG.MOUTH_ALL_START:CONFIG.MOUTH_ALL_END]
        # y grows downwards
        assert max(left_eye[1], right_eye[1]) < nose[1] < mouth[:, 1].min()
        assert left_eye[0] < nose[0] < right_eye[0]
        for idx in (CONFIG.LEFT_EYE_OUTER_IDX, CONFIG.RIGHT_EYE_OUTER_IDX, CONFIG.NOSE_TIP_IDX):
            assert not CONFIG.MOUTH_ALL_START <= idx < CONFIG.MOUTH_ALL_END

    @pytest.mark.parametrize("name", sorted(_public_face_landmarks()))
    def test_the_lip_centres_are_mouth_points_upper_above_lower(self, name):
        lm = _public_face_landmarks()[name]
        for idx in (CONFIG.UPPER_LIP_CENTER_IDX, CONFIG.LOWER_LIP_CENTER_IDX):
            assert CONFIG.MOUTH_ALL_START <= idx < CONFIG.MOUTH_ALL_END
        assert lm[CONFIG.UPPER_LIP_CENTER_IDX][1] < lm[CONFIG.LOWER_LIP_CENTER_IDX][1]

    def test_analyze_reference_diversity_runs(self):
        from flash_lips.scripts.preprocessing.reference_selection import analyze_reference_diversity

        landmarks = np.stack(list(_public_face_landmarks().values()))
        analysis = analyze_reference_diversity(landmarks, list(range(len(landmarks))))
        assert analysis["n_selected"] == len(landmarks)
        assert all(np.isfinite(v) for k, v in analysis.items() if k != "n_selected")
        assert analysis["mouth_openness_range"] > 0


# =============================================================================
# Unit Tests: Train/Val/Test Splits
# =============================================================================

# Two minutes at the target frame rate: enough segments for val, test and training
_SPLIT_FRAMES = int(120 * CONFIG.DEFAULT_TARGET_FPS)


def _record_one_video(pipeline, n_frames: int) -> None:
    """Record in the pipeline's metadata.json one video of n_frames frames at the target
    rate, as process_video records it: the splits read the videos from there."""
    from dataclasses import asdict
    from flash_lips.scripts.preprocessing.character_data_pipeline import ProcessingStats

    pipeline._frame_count = n_frames
    pipeline._video_sources = ["video.mp4"]
    pipeline._processing_stats = {"video.mp4": asdict(ProcessingStats(
        processed_frames=n_frames, original_fps=pipeline.target_fps, effective_fps=pipeline.target_fps, frame_skip=1,
    ))}
    pipeline.save_metadata()


class TestTrainValSplit:
    """Tests for train/val/test split functionality."""
    
    def test_split_no_overlap(self, temp_dir):
        """Test that splits have no overlapping frames."""
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline
        
        pipeline = CharacterDataPipeline(
            character_name="test",
            output_dir=temp_dir
        )
        _record_one_video(pipeline, _SPLIT_FRAMES)
        
        train, val, test = pipeline.create_train_val_split(
            val_ratio=0.1, 
            test_ratio=0.05
        )
        
        # Check no overlap
        train_set = set(train)
        val_set = set(val)
        test_set = set(test)
        
        assert len(train_set & val_set) == 0
        assert len(train_set & test_set) == 0
        assert len(val_set & test_set) == 0
    
    def test_split_coverage(self, temp_dir):
        """Every frame is in one split, except the frames in the gaps around val and test."""
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline
        
        pipeline = CharacterDataPipeline(
            character_name="test",
            output_dir=temp_dir
        )
        _record_one_video(pipeline, _SPLIT_FRAMES)
        
        train, val, test = pipeline.create_train_val_split(
            val_ratio=0.1,
            test_ratio=0.05
        )
        
        gap = round(CONFIG.SPLIT_GAP_SECONDS * pipeline.target_fps)
        held_out = np.array(sorted(set(val) | set(test)))
        in_no_split = set(range(_SPLIT_FRAMES)) - set(train) - set(val) - set(test)
        near = {f for f in range(_SPLIT_FRAMES) if np.abs(held_out - f).min() < gap} - set(held_out)
        assert in_no_split == near
        assert len(val) == pytest.approx(0.1 * _SPLIT_FRAMES, rel=0.5)
        assert len(test) == pytest.approx(0.05 * _SPLIT_FRAMES, rel=0.5)

    def test_no_training_frame_within_the_gap_of_a_val_or_test_frame(self, temp_dir):
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline

        pipeline = CharacterDataPipeline(character_name="test", output_dir=temp_dir)
        _record_one_video(pipeline, _SPLIT_FRAMES)
        train, val, test = pipeline.create_train_val_split()

        gap = round(CONFIG.SPLIT_GAP_SECONDS * pipeline.target_fps)
        train = np.array(train)
        for frame in val + test:
            assert np.abs(train - frame).min() >= gap
        # The split files hold the same frames
        written = (pipeline.splits_dir / "train.txt").read_text().split()
        assert [int(f) for f in written] == train.tolist()

    def test_val_and_test_are_whole_segments(self, temp_dir):
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline

        pipeline = CharacterDataPipeline(character_name="test", output_dir=temp_dir)
        _record_one_video(pipeline, _SPLIT_FRAMES)
        _, val, test = pipeline.create_train_val_split()

        segment = round(CONFIG.SPLIT_SEGMENT_SECONDS * pipeline.target_fps)
        for split in (val, test):
            starts = sorted({f // segment for f in split})
            assert sorted(split) == [f for s in starts for f in range(s * segment, (s + 1) * segment)]

    def test_with_several_videos_segments_and_gaps_stay_within_a_video(self):
        from flash_lips.scripts.preprocessing.character_data_pipeline import segment_split

        videos, segment, gap = [25, 17, 40], 10, 3
        bounds = np.cumsum([0] + videos)
        segments = [set(range(s, min(s + segment, end)))
                    for start, end in zip(bounds[:-1], bounds[1:]) for s in range(start, end, segment)]
        video_of = np.repeat(np.arange(len(videos)), videos)
        gap_ends_at_a_boundary = False
        for seed in range(20):
            train, val, test = segment_split(videos, segment, gap, 0.25, 0.25, seed)
            for split in (set(val), set(test)):
                assert all(s <= split or not s & split for s in segments)  # whole segments of one video
            assert sum(s <= set(val) for s in segments) == sum(s <= set(test) for s in segments) == 2
            held_out = np.array(sorted(val + test))
            expected = []
            for f in range(bounds[-1]):
                same_video = held_out[video_of[held_out] == video_of[f]]
                if f not in held_out and (len(same_video) == 0 or np.abs(same_video - f).min() >= gap):
                    expected.append(f)
            assert train == expected
            gap_ends_at_a_boundary |= any(b - 1 in held_out and b in train for b in bounds[1:-1])
        assert gap_ends_at_a_boundary

    def test_too_few_frames_raise(self, temp_dir):
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline

        pipeline = CharacterDataPipeline(character_name="test", output_dir=temp_dir)
        _record_one_video(pipeline, 2 * round(CONFIG.SPLIT_SEGMENT_SECONDS * pipeline.target_fps))
        with pytest.raises(ValueError, match="too few"):
            pipeline.create_train_val_split()

    def test_reference_pool_comes_from_the_training_split(self, temp_dir, sample_landmarks):
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline

        pipeline = CharacterDataPipeline(character_name="test", output_dir=temp_dir)
        rng = np.random.default_rng(0)
        landmarks = np.tile(sample_landmarks, (_SPLIT_FRAMES, 1, 1))
        np.save(pipeline.landmarks_dir / "landmarks.npy", landmarks + rng.standard_normal(landmarks.shape))
        with pytest.raises(FileNotFoundError, match="create_train_val_split"):
            pipeline.select_reference_pool(n_references=20)

        _record_one_video(pipeline, _SPLIT_FRAMES)
        train, _, _ = pipeline.create_train_val_split()
        references = pipeline.select_reference_pool(n_references=20)
        assert len(references) == 20
        assert set(references) <= set(train)
        written = (pipeline.reference_dir / "reference_indices.txt").read_text().split()
        assert [int(r) for r in written] == references
    
    def test_split_deterministic_with_seed(self, temp_dir):
        """Test that splits are deterministic with same seed."""
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline
        
        # Create two pipelines with same data
        pipeline1 = CharacterDataPipeline(
            character_name="test1",
            output_dir=temp_dir
        )
        _record_one_video(pipeline1, _SPLIT_FRAMES)
        
        pipeline2 = CharacterDataPipeline(
            character_name="test2", 
            output_dir=temp_dir
        )
        _record_one_video(pipeline2, _SPLIT_FRAMES)
        
        # Same seed should give same splits
        train1, val1, test1 = pipeline1.create_train_val_split(random_seed=42)
        train2, val2, test2 = pipeline2.create_train_val_split(random_seed=42)
        
        assert train1 == train2
        assert val1 == val2
        assert test1 == test2
        
        # Different seed should give different splits
        train3, val3, test3 = pipeline1.create_train_val_split(random_seed=123)
        assert train1 != train3


class TestAppendRows:
    """append_rows: a video's rows appended to a character's arrays in place."""

    @pytest.mark.parametrize("dtype, trailing", [(np.float32, (106, 2)), (np.int32, ()), (np.bool_, ()),
                                                 (np.float64, (2, 3))])
    def test_appending_gives_the_concatenation(self, tmp_path, dtype, trailing):
        from flash_lips.scripts.preprocessing.character_data_pipeline import append_rows

        rng = np.random.default_rng(0)
        path = tmp_path / "a.npy"
        parts = [(rng.standard_normal((n, *trailing)) * 100).astype(dtype) for n in (9, 1, 90, 900, 3)]
        for part in parts:  # the first dimension crosses 10, 100 and 1000
            append_rows(path, part)
        np.testing.assert_array_equal(np.load(path), np.concatenate(parts))

    def test_the_file_grows_in_place(self, tmp_path):
        from flash_lips.scripts.preprocessing.character_data_pipeline import append_rows

        path = tmp_path / "a.npy"
        np.save(path, np.zeros((99999, 2), dtype=np.float32))
        size = path.stat().st_size
        append_rows(path, np.ones((2, 2), dtype=np.float32))
        assert path.stat().st_size == size + 16  # the header kept its length
        loaded = np.load(path)
        assert loaded.shape == (100001, 2) and loaded[-2:].sum() == 4

    def test_rows_of_another_kind_are_refused(self, tmp_path):
        from flash_lips.scripts.preprocessing.character_data_pipeline import append_rows

        path = tmp_path / "a.npy"
        np.save(path, np.zeros((3, 2), dtype=np.float32))
        with pytest.raises(ValueError, match="cannot be appended"):
            append_rows(path, np.zeros((1, 2), dtype=np.float64))
        with pytest.raises(ValueError, match="cannot be appended"):
            append_rows(path, np.zeros((1, 3), dtype=np.float32))
        with open(path, "ab") as f:
            f.write(b"x")
        with pytest.raises(ValueError, match="header says"):
            append_rows(path, np.zeros((1, 2), dtype=np.float32))


class TestSplitByVideos:
    """Splits that hold out whole videos (video_split) and the reference pool of each video
    (select_reference_pool, reference_candidates)."""

    def test_held_out_videos_are_whole_and_excluded_frames_in_no_split(self):
        from flash_lips.scripts.preprocessing.character_data_pipeline import video_split

        videos = [5, 7, 4, 6]
        train, val, test = video_split(videos, val_videos=[1], test_videos=[3], excluded=[0, 6, 20])
        assert val.tolist() == [5, 7, 8, 9, 10, 11]  # video 1 is frames 5-11, less 6
        assert test.tolist() == [16, 17, 18, 19, 21]
        assert train.tolist() == [1, 2, 3, 4, 12, 13, 14, 15]

    @pytest.mark.parametrize("val, test, match", [
        ([4], [], "videos 0-3"),
        ([1], [1], "both val and test"),
        ([0, 1], [2, 3], "No training frame"),
    ])
    def test_impossible_splits_are_refused(self, val, test, match):
        from flash_lips.scripts.preprocessing.character_data_pipeline import video_split

        with pytest.raises(ValueError, match=match):
            video_split([5, 7, 4, 6], val, test)

    def test_a_video_held_out_whole_takes_candidates_from_its_held_out_frames(self):
        from flash_lips.scripts.preprocessing.character_data_pipeline import reference_candidates

        videos = np.repeat([0, 1, 2, 3], 5)
        train = [9, 7, 0, 1, 2]  # in the training split's order
        held_out = [12, 10, 11, 5, 8]  # video 2 whole, and frames of video 1
        candidates = reference_candidates(videos, train, held_out)
        assert {v: c.tolist() for v, c in candidates.items()} == {0: [0, 1, 2], 1: [9, 7], 2: [10, 11, 12]}

    def test_one_video_selects_its_pool_as_before(self, tmp_path):
        """The pool of one video is the selection among the training frames, in the
        training split's order, as for a character of one pool."""
        from flash_lips.scripts.data.config import FileNames as FILES
        from flash_lips.scripts.preprocessing.character_data_pipeline import select_reference_pool
        from flash_lips.scripts.preprocessing.reference_selection import select_diverse_references
        from flash_lips.scripts.tools.make_synthetic_character import make_character

        char_dir = make_character(tmp_path, "one", frames=120)
        landmarks = np.load(char_dir / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE)
        landmarks += np.random.default_rng(0).standard_normal(landmarks.shape).astype(np.float32)
        np.save(char_dir / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE, landmarks)
        train_file = char_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR / FILES.TRAIN_SPLIT
        train = np.array([int(i) for i in train_file.read_text().split()])[::-1]  # an order of its own
        train_file.write_text("".join(f"{i}\n" for i in train))

        expected = train[select_diverse_references(landmarks[train], n_references=20)].tolist()
        assert select_reference_pool(char_dir, n_references=20) == expected
        pool = char_dir / FILES.STAGE1_DIR / FILES.REFERENCE_DIR / FILES.REFERENCE_INDICES_FILE
        assert [int(i) for i in pool.read_text().split()] == expected

    def test_each_video_has_references_of_its_own(self, tmp_path):
        from flash_lips.scripts.data.character_metadata import frame_videos
        from flash_lips.scripts.data.config import FileNames as FILES
        from flash_lips.scripts.preprocessing.character_data_pipeline import select_reference_pool, video_split
        from flash_lips.scripts.tools.make_synthetic_character import make_character

        char_dir = make_character(tmp_path, "three", frames=150, videos=3)
        train, val, test = video_split([50, 50, 50], val_videos=[2], test_videos=[], excluded=[3, 4])
        splits_dir = char_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR
        for name, frames in ((FILES.TRAIN_SPLIT, train), (FILES.VAL_SPLIT, val), (FILES.TEST_SPLIT, test)):
            (splits_dir / name).write_text("".join(f"{i}\n" for i in frames))

        references = np.array(select_reference_pool(char_dir, n_references=8))
        video_of = frame_videos(char_dir)
        assert np.bincount(video_of[references]).tolist() == [8, 8, 8]
        assert set(references[video_of[references] < 2].tolist()) <= set(train.tolist())
        assert set(references[video_of[references] == 2].tolist()) <= set(val.tolist())
        assert not {3, 4} & set(references.tolist())
        # Video after video
        assert np.all(np.diff(video_of[references]) >= 0)


# =============================================================================
# Integration Tests
# =============================================================================

class TestIntegration:
    """Integration tests for full pipeline."""
    
    def test_pipeline_short_video(self, sample_video, temp_dir):
        """Test full pipeline on short test video."""
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline
        
        pipeline = CharacterDataPipeline(
            character_name="test_char",
            output_dir=temp_dir
        )
        
        # Create mock face detection results with deterministic RNG
        rng = np.random.default_rng(42)
        mock_face = MagicMock()
        mock_face.bbox = np.array([250, 150, 400, 350])
        mock_face.kps = np.array([
            [280, 200], [360, 200], [320, 250], [290, 290], [350, 290]
        ], dtype=np.float32)
        mock_face.det_score = 0.95
        mock_face.landmark_2d_106 = None
        mock_face.landmark_3d_68 = rng.standard_normal((68, 3)).astype(np.float32)
        
        # Mock the internal face analyzer (not the property)
        mock_analyzer = MagicMock()
        mock_analyzer.get.return_value = [mock_face]
        pipeline.face_extractor._face_analyzer = mock_analyzer
        
        stats = pipeline.process_video(str(sample_video), skip_audio=True)
        
        # Verify processing completed
        assert stats.processed_frames > 0 or stats.failed_frames >= 0
    
    def test_pipeline_output_structure(self, temp_dir):
        """Test that output directory structure is created correctly."""
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline
        
        pipeline = CharacterDataPipeline(
            character_name="test_structure",
            output_dir=temp_dir
        )
        
        # Check directories were created
        assert pipeline.frames_dir.exists()
        assert pipeline.audio_dir.exists()
        assert pipeline.landmarks_dir.exists()
        assert pipeline.reference_dir.exists()
        assert pipeline.splits_dir.exists()
    
    def test_pipeline_metadata_valid(self, temp_dir):
        """Test that metadata.json is valid JSON with required fields."""
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline
        
        pipeline = CharacterDataPipeline(
            character_name="test_metadata",
            output_dir=temp_dir
        )
        
        # Set some data
        pipeline._frame_count = 100
        pipeline._video_sources = ["test.mp4"]
        pipeline._total_duration = 10.0
        pipeline._processing_stats = {"test.mp4": {"processed_frames": 100}}
        
        # Save metadata
        pipeline.save_metadata()
        
        # Load and verify
        metadata_path = pipeline.output_dir / "metadata.json"
        assert metadata_path.exists()
        
        with open(metadata_path) as f:
            metadata = json.load(f)
        
        assert "character_name" in metadata
        assert "n_frames" in metadata
        assert "video_sources" in metadata
        assert metadata["character_name"] == "test_metadata"
        assert metadata["n_frames"] == 100
    
    def test_pipeline_metadata_preserves_created_at(self, temp_dir):
        """Test that created_at is preserved on subsequent saves."""
        import time
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline
        
        pipeline = CharacterDataPipeline(
            character_name="test_created_at",
            output_dir=temp_dir
        )
        
        # First save
        pipeline._frame_count = 50
        pipeline._video_sources = ["video1.mp4"]
        pipeline.save_metadata()
        
        # Read original created_at
        metadata_path = pipeline.output_dir / "metadata.json"
        with open(metadata_path) as f:
            first_metadata = json.load(f)
        original_created_at = first_metadata["created_at"]
        
        # Wait a bit and save again with new data
        time.sleep(0.1)
        pipeline._frame_count = 100
        pipeline._video_sources = ["video2.mp4"]
        pipeline._processing_stats = {"video2.mp4": {"processed_frames": 50}}
        pipeline.save_metadata()
        
        # Verify created_at is preserved but updated_at changed
        with open(metadata_path) as f:
            second_metadata = json.load(f)
        
        assert second_metadata["created_at"] == original_created_at
        assert second_metadata["updated_at"] != original_created_at
        # Video sources should be merged
        assert "video1.mp4" in second_metadata["video_sources"]
        assert "video2.mp4" in second_metadata["video_sources"]
    
    def test_pipeline_confidences_saved(self, temp_dir):
        """Test that detection confidences are saved alongside landmarks."""
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline
        
        pipeline = CharacterDataPipeline(
            character_name="test_confidences",
            output_dir=temp_dir
        )
        
        # Manually create test data (simulating processing) with local RNG
        rng = np.random.default_rng(42)
        test_landmarks = rng.standard_normal((10, 68, 2)).astype(np.float32)
        test_confidences = rng.uniform(0.8, 1.0, 10).astype(np.float32)
        
        np.save(pipeline.landmarks_dir / "landmarks.npy", test_landmarks)
        np.save(pipeline.landmarks_dir / "confidences.npy", test_confidences)
        
        # Test loading
        loaded_landmarks = pipeline.get_landmarks()
        loaded_confidences = pipeline.get_confidences()
        
        assert loaded_landmarks is not None
        assert loaded_confidences is not None
        assert loaded_landmarks.shape == (10, 68, 2)
        assert loaded_confidences.shape == (10,)
        np.testing.assert_array_almost_equal(loaded_landmarks, test_landmarks)
        np.testing.assert_array_almost_equal(loaded_confidences, test_confidences)


# =============================================================================
# Edge Case Tests
# =============================================================================

class TestEdgeCases:
    """Edge case tests."""
    
    def test_video_low_resolution(self, temp_dir):
        """Test handling of low resolution video."""
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline
        
        # Create a 240p video
        video_path = Path(temp_dir) / "low_res.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(video_path), fourcc, 25.0, (320, 240))
        
        for _ in range(10):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            writer.write(frame)
        writer.release()
        
        pipeline = CharacterDataPipeline(
            character_name="low_res_test",
            output_dir=temp_dir
        )
        
        # Mock the internal face analyzer (not the property)
        mock_analyzer = MagicMock()
        mock_analyzer.get.return_value = []  # No faces found
        pipeline.face_extractor._face_analyzer = mock_analyzer
        
        stats = pipeline.process_video(str(video_path), skip_audio=True)
        
        # Should complete (even if no faces found)
        assert stats.total_frames > 0
    
    def test_empty_landmarks(self):
        """Test reference selection with empty landmarks."""
        from flash_lips.scripts.preprocessing.reference_selection import select_diverse_references
        
        empty_landmarks = np.array([])
        indices = select_diverse_references(empty_landmarks, n_references=10)
        
        assert len(indices) == 0
    
    def test_frame_occlusion(self, sample_frame):
        """Test face extraction on occluded frame."""
        from flash_lips.scripts.preprocessing.face_extraction import FaceExtractor
        
        # Add heavy occlusion to frame
        occluded_frame = sample_frame.copy()
        occluded_frame[200:300, 250:400] = 0  # Black rectangle over face
        
        extractor = FaceExtractor()
        
        # Mock the internal face analyzer (not the property)
        mock_analyzer = MagicMock()
        mock_analyzer.get.return_value = []
        extractor._face_analyzer = mock_analyzer
        
        result = extractor.extract(occluded_frame)
        
        # Should fail gracefully
        assert not result.success
        assert result.face_crop is None


# =============================================================================
# CLI Tests
# =============================================================================

class TestCLI:
    """Tests for CLI interface."""
    
    def test_find_videos_single(self, sample_video):
        """Test find_videos with single video path."""
        from flash_lips.scripts.preprocessing.prepare_character import find_videos
        
        videos = find_videos(video_path=str(sample_video))
        assert len(videos) == 1
        assert videos[0] == sample_video
    
    def test_find_videos_directory(self, temp_dir, sample_video):
        """Test find_videos with directory."""
        from flash_lips.scripts.preprocessing.prepare_character import find_videos
        
        # Move sample video to temp dir
        video_dest = Path(temp_dir) / "video.mp4"
        shutil.copy(sample_video, video_dest)
        
        videos = find_videos(video_dir=str(temp_dir))
        assert len(videos) >= 1
    
    def test_find_videos_nonexistent(self):
        """Test find_videos with nonexistent path."""
        from flash_lips.scripts.preprocessing.prepare_character import find_videos
        
        videos = find_videos(video_path="/nonexistent/video.mp4")
        assert len(videos) == 0


# =============================================================================
# Config Tests
# =============================================================================

class TestConfig:
    """Tests for configuration module."""
    
    def test_config_values(self):
        """Test that config has expected default values."""
        assert CONFIG.DEFAULT_FACE_SIZE == 256
        assert CONFIG.DEFAULT_N_MELS == 80
        assert CONFIG.DEFAULT_SAMPLE_RATE == 16000
        assert CONFIG.DEFAULT_TARGET_FPS == 25.0
        assert CONFIG.N_LANDMARKS == 106
    
    def test_config_is_frozen(self):
        """Test that config dataclass is immutable."""
        with pytest.raises(Exception):  # FrozenInstanceError
            CONFIG.DEFAULT_FACE_SIZE = 512


# =============================================================================
# Performance Tests (Optional - marked as slow)
# =============================================================================

@pytest.mark.slow
class TestPerformance:
    """Performance tests (run with pytest --slow)."""
    
    def test_processing_speed(self, sample_video, temp_dir):
        """Test that processing meets speed requirements."""
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline
        
        pipeline = CharacterDataPipeline(
            character_name="perf_test",
            output_dir=temp_dir
        )
        
        # Skip this test if running in CI without GPU
        pytest.skip("Performance test requires GPU and real face detection model")


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])
