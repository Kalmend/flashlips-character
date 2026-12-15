"""
Merging prepared characters (preprocessing/merge_characters.py).

Covers:
- four videos prepared in one go equal the same videos prepared as two halves and merged,
  copied or moved: every per-frame array, the frame files, the source indices and each
  video's first_frame and source_index_offset, metadata.json apart from the fields that
  differ between any two preparations (LEGITIMATE_DIFFERENCES); among the videos a 50 fps
  one, frames without a face (gaps in the source indices) and stated audio-video offsets
- blendshapes extracted per half equal one extraction over the whole character, also when
  the second half's first frames have no face (one extraction fills them from the frame
  before them, the half's own from the one after)
- the merged character passes prepare_character's validation and takes its Stage 1 splits
  by address, the reference pool and the Stage 2 splits
- a merge that stops while moving frames, or while writing an array, leaves no character
  under the target's name and finishes when run again; another merge is not mixed into it
- inputs prepared differently, a video in two inputs, blendshapes in only some inputs and
  an existing target are refused

The videos are written with PyAV (uniform grey frames whose level grows by one a frame, a
different range per video, and noise as 16 kHz PCM audio). The face extractor and MediaPipe
are stand-ins whose results follow the frame's grey level, so that each preparation of a
frame gives the same face and the same blendshapes, and the frames without a face are the
same in every preparation.
"""

import json
import os
import shutil
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from flash_lips.scripts.data.character_metadata import source_videos
from flash_lips.scripts.data.config import CONFIG, FILES
from flash_lips.scripts.models.config import AUDIO_PREDICTOR_CONFIG
from flash_lips.scripts.preprocessing import extract_blendshapes as blendshape_module
from flash_lips.scripts.preprocessing import merge_characters as merge_module
from flash_lips.scripts.preprocessing.av_offset import AvOffset
from flash_lips.scripts.preprocessing.face_extraction import FaceExtractionResult
from flash_lips.scripts.preprocessing.merge_characters import merge_characters, per_frame_files, staging_dir
from flash_lips.scripts.tools.make_synthetic_character import MEDIAPIPE_BLENDSHAPE_NAMES

SAMPLE_RATE = AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE
SIZE = CONFIG.DEFAULT_FACE_SIZE
# (grey level of the first frame, frame rate, audio-video offset) of each video: the level
# ranges do not overlap, so a frame's level names it
VIDEOS = ((0, 25, 0), (60, 50, -2), (120, 25, 1), (180, 25, 0))
SECONDS = 2.0
# Fields of metadata.json that differ between any two preparations of the same videos
LEGITIMATE_DIFFERENCES = ("character_name", "created_at", "updated_at")
PER_VIDEO_DIFFERENCES = ("processing_time_seconds",)


def _write_clip(path: Path, base: int, fps: int, seed: int) -> Path:
    import av

    audio = (np.random.default_rng(seed).normal(0, 3000, int(SECONDS * SAMPLE_RATE))).astype(np.int16)
    with av.open(str(path), "w") as out:
        video = out.add_stream("mpeg4", rate=Fraction(fps))
        video.width = video.height = 64
        video.pix_fmt = "yuv420p"
        sound = out.add_stream("pcm_s16le", rate=SAMPLE_RATE, layout="mono")
        for i in range(round(SECONDS * fps)):
            # A 50 fps video keeps every 2nd frame: its level grows by one a kept frame
            image = np.full((64, 64, 3), (base + i // (fps // 25)) % 256, dtype=np.uint8)
            out.mux(video.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        out.mux(video.encode(None))
        for start in range(0, len(audio), SAMPLE_RATE // 10):
            piece = av.AudioFrame.from_ndarray(audio[None, start:start + SAMPLE_RATE // 10], format="s16", layout="mono")
            piece.sample_rate = SAMPLE_RATE
            out.mux(sound.encode(piece))
        out.mux(sound.encode(None))
    return path


def _level(image: np.ndarray) -> int:
    return int(round(float(image[..., 0].mean())))


class _Faces:
    """Stands in for FaceExtractor: a face whose crop, landmarks, transform and five points
    follow the frame's grey level, none when the level is 7 modulo 50."""

    def extract(self, frame, min_confidence=CONFIG.MIN_FACE_CONFIDENCE):
        level = _level(frame)
        if level % 50 == 7:
            return FaceExtractionResult(None, None, None, None, 0.0, False)
        crop = np.full((SIZE, SIZE, 3), level, np.uint8)
        crop[:, :, 1] = (level + np.arange(SIZE)) % 256
        landmarks = level + 0.5 * np.arange(CONFIG.N_LANDMARKS * 2, dtype=np.float64).reshape(-1, 2)
        transform = np.array([[1.0, 0.0, level], [0.0, 1.0, -level]])
        keypoints = np.full((CONFIG.N_LANDMARKS_5, 2), level, np.float32)
        return FaceExtractionResult(crop, landmarks, transform, None, np.float32(0.9 + level % 10 / 100), True,
                                    keypoints=keypoints)


class _FakeMediaPipe:
    """MediaPipe's Task API as extract_blendshapes uses it: blendshapes that follow the
    frame's grey level, no face at the levels in `failing`."""

    def __init__(self):
        self.failing = set()
        self.calls = 0
        fake = self

        class _Landmarker:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def detect(self, image):
                fake.calls += 1
                level = int(image.data[0, 0, 0])
                if level in fake.failing:
                    return SimpleNamespace(face_blendshapes=[])
                scores = [((level * 31 + j * 7) % 101) / 101 for j in range(len(MEDIAPIPE_BLENDSHAPE_NAMES))]
                return SimpleNamespace(face_blendshapes=[[
                    SimpleNamespace(category_name=name, score=score)
                    for name, score in zip(MEDIAPIPE_BLENDSHAPE_NAMES, scores)
                ]])

        self.modules = (
            SimpleNamespace(Image=lambda image_format, data: SimpleNamespace(data=data),
                            ImageFormat=SimpleNamespace(SRGB="srgb")),
            SimpleNamespace(BaseOptions=lambda **options: options),
            SimpleNamespace(FaceLandmarkerOptions=lambda **options: options,
                            FaceLandmarker=SimpleNamespace(create_from_options=lambda options: _Landmarker())),
        )


def _use_fake_mediapipe(monkeypatch, fake: _FakeMediaPipe, scratch: Path) -> None:
    monkeypatch.setattr(blendshape_module, "_mediapipe", lambda: fake.modules)
    monkeypatch.setattr(blendshape_module, "_ROOT", scratch / "repo")  # its debug output
    monkeypatch.setenv("MEDIAPIPE_FACE_LANDMARKER_PATH", str(scratch / "face_landmarker.task"))


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    directory = tmp_path_factory.mktemp("clips")
    return [_write_clip(directory / f"v{k}.mkv", base, fps, seed=k) for k, (base, fps, _) in enumerate(VIDEOS)]


def _prepare(root: Path, name: str, clips, which) -> Path:
    from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline

    pipeline = CharacterDataPipeline(name, output_dir=str(root))
    pipeline.face_extractor = _Faces()
    for k in which:
        pipeline.process_video(str(clips[k]), av_offset=AvOffset.manual(VIDEOS[k][2]))
    return pipeline.output_dir


def _extract(root: Path, name: str) -> None:
    blendshape_module.extract_blendshapes(name, data_root=root)


@pytest.fixture(scope="module")
def prepared_once(tmp_path_factory, clips):
    """(root, failing levels): the four videos prepared in one go ("whole") and as two halves
    ("half_a", "half_b"), each with blendshapes; MediaPipe finds no face at the failing
    levels, those of the second half's first two frames."""
    scratch = tmp_path_factory.mktemp("prepared")
    root = scratch / "data"
    _prepare(root, "whole", clips, range(4))
    _prepare(root, "half_a", clips, (0, 1))
    half_b = _prepare(root, "half_b", clips, (2, 3))
    fake = _FakeMediaPipe()
    fake.failing = {_level(cv2.imread(str(half_b / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(i))))
                    for i in (0, 1)}
    with pytest.MonkeyPatch.context() as monkeypatch:
        _use_fake_mediapipe(monkeypatch, fake, scratch)
        for name in ("whole", "half_a", "half_b"):
            _extract(root, name)
    return root, fake.failing


@pytest.fixture
def mediapipe(monkeypatch, tmp_path, prepared_once):
    fake = _FakeMediaPipe()
    fake.failing = set(prepared_once[1])
    _use_fake_mediapipe(monkeypatch, fake, tmp_path)
    return fake


@pytest.fixture
def prepared(tmp_path, prepared_once, mediapipe):
    """(root, whole, halves): a copy of prepared_once's characters, for one test."""
    root = tmp_path / "data"
    shutil.copytree(prepared_once[0], root)
    return root, root / "whole", [root / "half_a", root / "half_b"]


def _metadata(character_dir: Path) -> dict:
    return json.loads((character_dir / FILES.METADATA_FILE).read_text())


def _without_differences(metadata: dict) -> dict:
    metadata = {k: v for k, v in metadata.items() if k not in LEGITIMATE_DIFFERENCES}
    metadata["processing_stats"] = {
        path: {k: v for k, v in record.items() if k not in PER_VIDEO_DIFFERENCES}
        for path, record in metadata["processing_stats"].items()
    }
    return metadata


def _assert_same_character(merged: Path, whole: Path) -> None:
    arrays = per_frame_files(whole)
    assert per_frame_files(merged) == arrays
    for relative in arrays:
        ours, theirs = np.load(merged / relative), np.load(whole / relative)
        assert ours.dtype == theirs.dtype, relative
        np.testing.assert_array_equal(ours, theirs, err_msg=relative)
    names = sorted(os.listdir(whole / FILES.FRAMES_DIR))
    assert sorted(os.listdir(merged / FILES.FRAMES_DIR)) == names
    for name in names:
        assert (merged / FILES.FRAMES_DIR / name).read_bytes() == (whole / FILES.FRAMES_DIR / name).read_bytes()
    blendshape_names = f"{FILES.LANDMARKS_DIR}/{FILES.BLENDSHAPE_NAMES_FILE}"
    assert (merged / blendshape_names).read_text() == (whole / blendshape_names).read_text()
    assert _without_differences(_metadata(merged)) == _without_differences(_metadata(whole))
    assert list(_metadata(merged)["processing_stats"]) == list(_metadata(whole)["processing_stats"])


class TestMergeEqualsOnePreparation:

    @pytest.mark.parametrize("move", [False, True])
    def test_halves_merged_equal_the_whole(self, prepared, move):
        root, whole, halves = prepared
        # The case the merge exists for: frames without a face, and the second half's first
        # frames without blendshapes, which one extraction fills from the first half
        assert sum(s["failed_frames"] for s in _metadata(whole)["processing_stats"].values()) > 0
        whole_bs = np.load(whole / FILES.LANDMARKS_DIR / FILES.BLENDSHAPES_FILE)
        start = _metadata(halves[0])["n_frames"]
        half_bs = np.load(halves[1] / FILES.LANDMARKS_DIR / FILES.BLENDSHAPES_FILE)
        assert not np.array_equal(half_bs[:2], whole_bs[start:start + 2])
        np.testing.assert_array_equal(whole_bs[start], whole_bs[start - 1])

        merged = merge_characters(halves, root / "merged", move=move, log=lambda line: None)

        _assert_same_character(merged, whole)
        assert not staging_dir(merged).exists()
        record = json.loads((merged / FILES.MERGE_RECORD_FILE).read_text())
        assert [e["n_frames"] for e in record["inputs"]] == [_metadata(h)["n_frames"] for h in halves]
        assert record["completed_at"] is not None
        left = [len(list((h / FILES.FRAMES_DIR).glob("*.png"))) for h in halves]
        assert left == ([0, 0] if move else [_metadata(h)["n_frames"] for h in halves])

    def test_each_video_keeps_its_place_in_the_source_indices(self, prepared):
        root, whole, halves = prepared
        merged = merge_characters(halves, root / "merged", log=lambda line: None)
        indices = np.load(merged / FILES.LANDMARKS_DIR / FILES.SOURCE_INDICES_FILE)
        videos = source_videos(merged)
        for k, video in enumerate(videos):
            own = indices[video.first_frame:video.first_frame + video.n_frames]
            assert own.min() >= video.source_index_offset
            if k:
                previous = videos[k - 1]
                last = indices[previous.first_frame + previous.n_frames - 1]
                assert video.source_index_offset == last + 1 + CONFIG.VIDEO_SOURCE_INDEX_GAP

    def test_blendshapes_are_detected_again_only_where_an_input_starts_with_equal_rows(self, prepared, mediapipe):
        root, whole, halves = prepared
        mediapipe.calls = 0
        merge_characters(halves, root / "merged", log=lambda line: None)
        assert mediapipe.calls == 3  # the second half's first three frames: two without a face, then one

        rows = np.load(halves[1] / FILES.LANDMARKS_DIR / FILES.BLENDSHAPES_FILE)
        assert not np.array_equal(rows[2], rows[3])

    def test_the_merged_character_validates_and_takes_its_splits_pool_and_stage2(self, prepared):
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline, select_reference_pool
        from flash_lips.scripts.tools.address_splits import write_address_splits

        root, whole, halves = prepared
        merged = merge_characters(halves, root / "merged", log=lambda line: None)
        manifest = {"addresses": [{"address_id": f"v{k}", "date": f"2010-01-0{k + 1}"} for k in range(len(VIDEOS))]}
        record = write_address_splits(merged, manifest, val_per_year=1, test_per_year=0, seed=42)
        assert len(record["val"]) == 1
        pool = select_reference_pool(merged, n_references=5, method="random")
        assert len(pool) == 5 * len(VIDEOS)
        pipeline = CharacterDataPipeline("merged", output_dir=str(root))
        pipeline.create_stage2_splits()
        assert (merged / FILES.STAGE2_DIR / FILES.SPLITS_DIR / FILES.TRAIN_SPLIT).exists()
        validation = pipeline.validate_output()
        assert validation["valid"], validation["issues"]


class TestStoppedMerges:

    def test_a_merge_stopped_while_moving_frames_finishes_when_run_again(self, prepared, monkeypatch):
        root, whole, halves = prepared
        real_replace, moved = os.replace, []

        def failing_replace(source, target):
            if str(target).endswith(".png"):
                if len(moved) == 30:
                    raise OSError("the disk went away")
                moved.append(target)
            return real_replace(source, target)

        monkeypatch.setattr(os, "replace", failing_replace)
        with pytest.raises(OSError, match="went away"):
            merge_characters(halves, root / "merged", move=True, log=lambda line: None)
        monkeypatch.setattr(os, "replace", real_replace)
        assert not (root / "merged").exists()
        assert not (staging_dir(root / "merged") / FILES.METADATA_FILE).exists()
        assert len(list((halves[0] / FILES.FRAMES_DIR).glob("*.png"))) == _metadata(halves[0])["n_frames"] - 30

        with pytest.raises(ValueError, match="this one is of"):
            merge_characters(halves, root / "merged", move=False, log=lambda line: None)
        merged = merge_characters(halves, root / "merged", move=True, log=lambda line: None)
        _assert_same_character(merged, whole)

    def test_a_merge_stopped_while_writing_an_array_finishes_when_run_again(self, prepared, monkeypatch):
        root, whole, halves = prepared

        def broken(*args, **kwargs):
            raise RuntimeError("stopped")

        join = merge_module._join_blendshape_fills
        monkeypatch.setattr(merge_module, "_join_blendshape_fills", broken)
        with pytest.raises(RuntimeError, match="stopped"):
            merge_characters(halves, root / "merged", log=lambda line: None)
        staging = staging_dir(root / "merged")
        assert not (root / "merged").exists()
        assert not (staging / FILES.LANDMARKS_DIR / FILES.BLENDSHAPES_FILE).exists()
        monkeypatch.setattr(merge_module, "_join_blendshape_fills", join)
        merged = merge_characters(halves, root / "merged", log=lambda line: None)
        _assert_same_character(merged, whole)
        assert not list(merged.rglob("*.partial*"))


class TestRefusals:

    def test_inputs_prepared_differently_are_refused(self, prepared):
        root, _, halves = prepared
        metadata = _metadata(halves[1])
        metadata["crop"]["placement"]["scale"] = 0.9
        metadata["mel_n_mels"] = 64
        (halves[1] / FILES.METADATA_FILE).write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match="not prepared alike.*crop.*mel_n_mels"):
            merge_characters(halves, root / "merged", log=lambda line: None)
        assert not staging_dir(root / "merged").exists()

    def test_a_video_in_two_inputs_is_refused(self, prepared, clips):
        root, _, halves = prepared
        again = _prepare(root, "again", clips, (1, 2))
        with pytest.raises(ValueError, match="v1.mkv is in both"):
            merge_characters([halves[0], again], root / "merged", log=lambda line: None)

    def test_blendshapes_in_only_some_inputs_are_refused(self, prepared):
        root, _, halves = prepared
        (halves[1] / FILES.LANDMARKS_DIR / FILES.BLENDSHAPES_FILE).unlink()
        with pytest.raises(ValueError, match="extract_blendshapes on every input"):
            merge_characters(halves, root / "merged", log=lambda line: None)

    def test_an_existing_target_is_refused(self, prepared):
        root, _, halves = prepared
        (root / "merged").mkdir()
        with pytest.raises(FileExistsError):
            merge_characters(halves, root / "merged", log=lambda line: None)

    def test_without_blendshapes_the_merge_says_to_extract_them(self, tmp_path, clips):
        root = tmp_path / "data"
        halves = [_prepare(root, "a", clips, (0,)), _prepare(root, "b", clips, (1,))]
        lines = []
        merged = merge_characters(halves, root / "merged", log=lines.append)
        assert not (merged / FILES.LANDMARKS_DIR / FILES.BLENDSHAPES_FILE).exists()
        assert any("extract_blendshapes" in line for line in lines)
        assert any("stage2-splits-only" in line for line in lines)
