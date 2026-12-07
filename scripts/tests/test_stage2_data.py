"""
Stage 2 data from preprocessing: frame rates, the waveform's timing and the source indices.

Covers:
- a source whose rate is not a whole multiple of the target rate (29.97 fps for 25) raises
  with the ffmpeg command that re-encodes it; the clip at 25 fps passes
- metadata.json holds every video's original_fps, effective_fps and frame_skip as soon as it
  is processed, and a fresh pipeline object's Stage 2 step reads the frame rate from it;
  character_frame_rate raises on a missing file, a missing rate or a rate off the target
- after several videos (25 and 50 fps, with a frame without a face) the frames, landmarks,
  source indices, mel features and waveform segments are as many
- the waveform segment of the frame at each click of a clip contains the click, at 25 fps
  and at 50 fps (every 2nd frame kept)
- the Stage 2 dataset reads the source indices preprocessing writes, raises without them,
  and makes no chunk across a stretch where face detection failed

Videos are written with PyAV (16 kHz PCM audio, so the samples are exact); the face
extractor is a stand-in that finds a face in every frame but the ones it is told to miss.
"""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from flash_lips.scripts.data.character_metadata import character_frame_rate
from flash_lips.scripts.data.config import CONFIG, FILES
from flash_lips.scripts.models.config import AUDIO_PREDICTOR_CONFIG, FLASHLIPS_ENCODER_CONFIG
from flash_lips.scripts.preprocessing.face_extraction import FaceExtractionResult

SAMPLE_RATE = AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE
TARGET_FPS = CONFIG.DEFAULT_TARGET_FPS
SAMPLES_PER_FRAME = int(SAMPLE_RATE / TARGET_FPS)
CHUNK_FRAMES = int(CONFIG.DEFAULT_CHUNK_DURATION_SEC * TARGET_FPS)


def _write_clip(path: Path, fps: Fraction, seconds: float, clicks=()) -> Path:
    """A small video at `fps` with silent 16 kHz PCM audio and a one-sample click at each
    time in `clicks` (seconds)."""
    import av

    audio = np.zeros(int(seconds * SAMPLE_RATE), dtype=np.int16)
    for t in clicks:
        audio[int(t * SAMPLE_RATE)] = 30000
    with av.open(str(path), "w") as out:
        video = out.add_stream("mpeg4", rate=fps)
        video.width = video.height = 64
        video.pix_fmt = "yuv420p"
        sound = out.add_stream("pcm_s16le", rate=SAMPLE_RATE, layout="mono")
        for i in range(round(seconds * fps)):
            image = np.full((64, 64, 3), i % 256, dtype=np.uint8)
            out.mux(video.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        out.mux(video.encode(None))
        for start in range(0, len(audio), SAMPLE_RATE // 10):
            piece = av.AudioFrame.from_ndarray(audio[None, start:start + SAMPLE_RATE // 10], format="s16", layout="mono")
            piece.sample_rate = SAMPLE_RATE
            out.mux(sound.encode(piece))
        out.mux(sound.encode(None))
    return path


class _Faces:
    """Stands in for FaceExtractor: a face in every frame it is given, except the calls
    (counted from 0 over the pipeline's life) in `missing`."""

    def __init__(self, missing=()):
        self.calls, self.missing = 0, set(missing)

    def extract(self, frame):
        call, self.calls = self.calls, self.calls + 1
        if call in self.missing:
            return FaceExtractionResult(None, None, None, None, 0.0, False)
        size = CONFIG.DEFAULT_FACE_SIZE
        return FaceExtractionResult(
            np.zeros((size, size, 3), np.uint8), np.zeros((CONFIG.N_LANDMARKS, 2), np.float32),
            None, None, 0.99, True,
        )


def _pipeline(root: Path, name: str = "clip", missing=()):
    from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline

    pipeline = CharacterDataPipeline(name, output_dir=str(root))
    pipeline.face_extractor = _Faces(missing)
    return pipeline


def _metadata(char_dir: Path) -> dict:
    return json.loads((char_dir / FILES.METADATA_FILE).read_text())


# ---------------------------------------------------------------------------
# Frame rates
# ---------------------------------------------------------------------------

class TestFrameRate:

    def test_a_source_off_the_target_rate_raises_with_the_reencode_command(self, tmp_path):
        pipeline = _pipeline(tmp_path / "data")
        ntsc = _write_clip(tmp_path / "clip_ntsc.mkv", Fraction(30000, 1001), 2.0)
        with pytest.raises(ValueError, match=r"29\.970 fps.*ffmpeg -i .* -vf fps=25 "):
            pipeline.process_video(str(ntsc))
        assert not list(pipeline.frames_dir.glob("*.png"))

        at_25 = _write_clip(tmp_path / "clip_25fps.mkv", Fraction(25), 2.0)
        stats = pipeline.process_video(str(at_25))
        assert (stats.original_fps, stats.effective_fps, stats.frame_skip) == (25, 25, 1)
        assert stats.processed_frames == 50

    def test_metadata_holds_each_videos_rates_and_stage2_reads_them(self, tmp_path, monkeypatch):
        from flash_lips.scripts.preprocessing import audio_sequence_pipeline

        pipeline = _pipeline(tmp_path / "data")
        clips = [
            _write_clip(tmp_path / "a.mkv", Fraction(25), 2.0),
            _write_clip(tmp_path / "b.mkv", Fraction(50), 2.0),
        ]
        for clip in clips:
            pipeline.process_video(str(clip))

        videos = _metadata(pipeline.output_dir)["processing_stats"]
        rates = {Path(v).name: (s["original_fps"], s["effective_fps"], s["frame_skip"]) for v, s in videos.items()}
        assert rates == {"a.mkv": (25, 25, 1), "b.mkv": (50, 25, 2)}

        seen = []

        class _Recorder:
            def __init__(self, character_dir, config, effective_fps):
                seen.append(effective_fps)

            def run_full_pipeline(self, **unused):
                return {
                    "splits": {"train": [], "val": [], "test": []},
                    "statistics": {"speech_frames": 0, "total_frames": 0, "speech_ratio": 0.0},
                }

        monkeypatch.setattr(audio_sequence_pipeline, "AudioSequencePipeline", _Recorder)
        _pipeline(tmp_path / "data").create_stage2_splits()  # a fresh object: nothing in memory
        assert seen == [TARGET_FPS]

    def test_frames_and_waveform_segments_are_as_many_after_several_videos(self, tmp_path):
        pipeline = _pipeline(tmp_path / "data", missing={10, 11, 70})
        for i, fps in enumerate((25, 50, 25)):
            pipeline.process_video(str(_write_clip(tmp_path / f"v{i}.mkv", Fraction(fps), 2.0)))

        n = len(list(pipeline.frames_dir.glob("*.png")))
        assert n == 3 * 50 - 3
        waveform = np.load(pipeline.audio_dir / FILES.WAVEFORM_FILE)
        assert waveform.shape == (n, SAMPLES_PER_FRAME)
        for name in (FILES.LANDMARKS_FILE, FILES.CONFIDENCES_FILE, FILES.SOURCE_INDICES_FILE):
            assert len(np.load(pipeline.landmarks_dir / name)) == n
        assert len(np.load(pipeline.audio_dir / FILES.MEL_SPECTROGRAMS_FILE)) == n

    def test_character_frame_rate_raises_on_missing_or_off_target_rates(self, tmp_path):
        char_dir = tmp_path / "c"
        char_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="prepare_character"):
            character_frame_rate(char_dir)

        def write(stats):
            (char_dir / FILES.METADATA_FILE).write_text(json.dumps({"target_fps": TARGET_FPS, "processing_stats": stats}))

        write({"a.mp4": {"original_fps": 25.0, "effective_fps": 25.0, "frame_skip": 1}})
        assert character_frame_rate(char_dir) == TARGET_FPS
        write({"a.mp4": {"original_fps": 25.0, "effective_fps": 25.0, "frame_skip": 1},
               "b.mp4": {"original_fps": 29.97, "effective_fps": 29.97, "frame_skip": 1}})
        with pytest.raises(ValueError, match=r"b\.mp4 was kept at 29\.970 fps"):
            character_frame_rate(char_dir)
        write({"a.mp4": {"original_fps": 25.0}})
        with pytest.raises(ValueError, match="no effective_fps"):
            character_frame_rate(char_dir)
        write({})
        with pytest.raises(ValueError, match="no processed video"):
            character_frame_rate(char_dir)


# ---------------------------------------------------------------------------
# The waveform's timing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fps", [25, 50])
def test_each_click_is_in_the_waveform_segment_of_its_frame(tmp_path, fps):
    clicks = [1.01, 2.53, 4.07]
    pipeline = _pipeline(tmp_path / "data")
    pipeline.process_video(str(_write_clip(tmp_path / f"clicks_{fps}.mkv", Fraction(fps), 6.0, clicks)))

    waveform = np.load(pipeline.audio_dir / FILES.WAVEFORM_FILE)
    assert waveform.shape == (6 * TARGET_FPS, SAMPLES_PER_FRAME)
    loud = {k for k in range(len(waveform)) if np.abs(waveform[k]).max() > 0.5}
    assert loud == {int(t * TARGET_FPS) for t in clicks}


# ---------------------------------------------------------------------------
# The Stage 2 dataset's source indices
# ---------------------------------------------------------------------------

class TestStage2DatasetSourceIndices:
    """A 6 s clip at 25 fps whose kept frames 60-62 have no face: saved frames 59 and 60
    are 0.16 s apart in the video."""

    def _character(self, tmp_path):
        pipeline = _pipeline(tmp_path / "data", missing={60, 61, 62})
        pipeline.process_video(str(_write_clip(tmp_path / "gap.mkv", Fraction(25), 6.0)))
        n = len(np.load(pipeline.landmarks_dir / FILES.SOURCE_INDICES_FILE))
        np.save(pipeline.landmarks_dir / "blendshapes.npy",
                np.zeros((n, FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM), np.float32))
        splits = pipeline.output_dir / FILES.STAGE2_DIR / FILES.SPLITS_DIR
        splits.mkdir(parents=True)
        (splits / FILES.TRAIN_SPLIT).write_text(" ".join(str(i) for i in range(n)) + "\n")
        return pipeline

    def test_no_chunk_spans_the_gap(self, tmp_path):
        from flash_lips.scripts.data.audio_predictor_dataset import AudioPredictorDataset

        pipeline = self._character(tmp_path)
        source = np.load(pipeline.landmarks_dir / FILES.SOURCE_INDICES_FILE)
        assert source[60] - source[59] == 4

        dataset = AudioPredictorDataset("clip", tmp_path / "data", split="train")
        assert np.array_equal(dataset.source_indices, source)
        assert dataset.chunks == [list(range(0, CHUNK_FRAMES)), list(range(60, 60 + CHUNK_FRAMES))]
        for chunk in dataset.chunks:
            assert np.all(np.diff(source[chunk]) == 1)

    def test_without_the_source_indices_the_dataset_raises(self, tmp_path):
        from flash_lips.scripts.data.audio_predictor_dataset import AudioPredictorDataset

        pipeline = self._character(tmp_path)
        (pipeline.landmarks_dir / FILES.SOURCE_INDICES_FILE).unlink()
        with pytest.raises(FileNotFoundError, match="source_indices.npy.*prepare_character"):
            AudioPredictorDataset("clip", tmp_path / "data", split="train")
