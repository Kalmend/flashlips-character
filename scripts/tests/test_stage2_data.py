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
- a stated audio-video offset moves each frame's waveform segment and mel features; the
  frames it leaves without audio are flagged and silent; an untrusted measurement stops
  the run before any face is extracted; audio far shorter than its video raises
- two videos of one character: the source indices leave a gap between them, metadata.json
  records where each one's frames are, each frame's audio comes from its own video, and no
  Stage 2 sequence or chunk spans the two; a video is not added twice
- the audio of a prepared character is re-done from its source videos (measured or stated
  offsets, a video that moved) while its frames, landmarks and Stage 1 files stay as they are

Videos are written with PyAV (16 kHz PCM audio, so the samples are exact); the face
extractor is a stand-in that finds a face in every frame but the ones it is told to miss.
The clips show no face SyncNet could measure, so each states its audio-video offset
(NO_SHIFT: 0, the audio as it is).
"""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from flash_lips.scripts.data.character_metadata import character_frame_rate, source_videos
from flash_lips.scripts.data.config import CONFIG, FILES
from flash_lips.scripts.models.config import AUDIO_PREDICTOR_CONFIG, FLASHLIPS_ENCODER_CONFIG
from flash_lips.scripts.preprocessing.av_offset import (
    METHOD_MANUAL, METHOD_SYNCNET, AvOffset, AvOffsetUntrusted, WindowScore, consensus,
)
from flash_lips.scripts.preprocessing.face_extraction import FaceExtractionResult

SAMPLE_RATE = AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE
TARGET_FPS = CONFIG.DEFAULT_TARGET_FPS
SAMPLES_PER_FRAME = int(SAMPLE_RATE / TARGET_FPS)
CHUNK_FRAMES = int(CONFIG.DEFAULT_CHUNK_DURATION_SEC * TARGET_FPS)
NO_SHIFT = AvOffset.manual(0)


def _write_clip(path: Path, fps: Fraction, seconds: float, clicks=(), audio_seconds=None) -> Path:
    """A small video at `fps` with silent 16 kHz PCM audio (as long as the video, or
    audio_seconds) and a one-sample click at each time in `clicks` (seconds)."""
    import av

    audio = np.zeros(int((seconds if audio_seconds is None else audio_seconds) * SAMPLE_RATE), dtype=np.int16)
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

    def extract(self, frame, min_confidence=CONFIG.MIN_FACE_CONFIDENCE):
        call, self.calls = self.calls, self.calls + 1
        if call in self.missing:
            return FaceExtractionResult(None, None, None, None, 0.0, False)
        size = CONFIG.DEFAULT_FACE_SIZE
        return FaceExtractionResult(
            np.zeros((size, size, 3), np.uint8), np.zeros((CONFIG.N_LANDMARKS, 2), np.float32),
            np.eye(2, 3), None, 0.99, True, keypoints=np.zeros((CONFIG.N_LANDMARKS_5, 2)),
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
        stats = pipeline.process_video(str(at_25), av_offset=NO_SHIFT)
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
            pipeline.process_video(str(clip), av_offset=NO_SHIFT)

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
            pipeline.process_video(str(_write_clip(tmp_path / f"v{i}.mkv", Fraction(fps), 2.0)), av_offset=NO_SHIFT)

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
    pipeline.process_video(str(_write_clip(tmp_path / f"clicks_{fps}.mkv", Fraction(fps), 6.0, clicks)), av_offset=NO_SHIFT)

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
        pipeline.process_video(str(_write_clip(tmp_path / "gap.mkv", Fraction(25), 6.0)), av_offset=NO_SHIFT)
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


# ---------------------------------------------------------------------------
# The audio-video offset, applied
# ---------------------------------------------------------------------------

def _loud(waveform: np.ndarray) -> set:
    """The frames whose waveform segment holds a click."""
    return {k for k in range(len(waveform)) if np.abs(waveform[k]).max() > 0.5}


class TestAvOffsetApplied:
    """With offset d, the frame with source index i gets the audio from (i - d) frames on:
    a click in audio frame c is in the segment of frame c + d."""

    @pytest.mark.parametrize("fps, offset", [(25, -3), (25, 2), (50, -3)])
    def test_each_click_moves_to_the_frame_the_offset_gives(self, tmp_path, fps, offset):
        clicks = [1.01, 2.53, 4.07]
        pipeline = _pipeline(tmp_path / "data")
        clip = _write_clip(tmp_path / f"clicks_{fps}.mkv", Fraction(fps), 6.0, clicks)
        stats = pipeline.process_video(str(clip), av_offset=AvOffset.manual(offset))

        n = int(6 * TARGET_FPS)
        waveform = np.load(pipeline.audio_dir / FILES.WAVEFORM_FILE)
        has_audio = np.load(pipeline.audio_dir / FILES.HAS_AUDIO_FILE)
        mel = np.load(pipeline.audio_dir / FILES.MEL_SPECTROGRAMS_FILE)
        assert len(waveform) == len(has_audio) == len(mel) == n
        assert _loud(waveform) == {int(t * TARGET_FPS) + offset for t in clicks}
        # A late track (offset < 0) runs out for the last frames, an early one has nothing for the first
        without = list(range(n + offset, n)) if offset < 0 else list(range(offset))
        assert np.flatnonzero(~has_audio).tolist() == without
        assert not waveform[~has_audio].any() and not mel[~has_audio].any()
        assert (stats.av_offset_frames, stats.av_offset_method, stats.frames_without_audio) == (
            offset, METHOD_MANUAL, abs(offset))
        recorded = _metadata(pipeline.output_dir)["processing_stats"][str(clip)]
        assert (recorded["av_offset_frames"], recorded["av_offset_method"], recorded["av_sync"]) == (
            offset, METHOD_MANUAL, None)

    def test_the_mel_features_move_with_the_waveform(self, tmp_path):
        clip = _write_clip(tmp_path / "clicks.mkv", Fraction(25), 4.0, [1.01, 2.53])
        mel = {}
        for offset in (0, -3):
            pipeline = _pipeline(tmp_path / f"data_{offset}")
            pipeline.process_video(str(clip), av_offset=AvOffset.manual(offset))
            mel[offset] = np.load(pipeline.audio_dir / FILES.MEL_SPECTROGRAMS_FILE)
        assert mel[0][3:].any()
        np.testing.assert_array_equal(mel[-3][:-3], mel[0][3:])

    def test_an_untrusted_measurement_stops_before_any_face_is_extracted(self, tmp_path, monkeypatch):
        pipeline = _pipeline(tmp_path / "data")

        def untrusted(video_path):
            raise AvOffsetUntrusted("windows disagree")

        monkeypatch.setattr(pipeline, "measure_av_offset", untrusted)
        with pytest.raises(AvOffsetUntrusted):
            pipeline.process_video(str(_write_clip(tmp_path / "clip.mkv", Fraction(25), 2.0)))
        assert pipeline.face_extractor.calls == 0
        assert not list(pipeline.frames_dir.glob("*.png"))

    def test_audio_much_shorter_than_its_video_raises(self, tmp_path):
        pipeline = _pipeline(tmp_path / "data")
        clip = _write_clip(tmp_path / "short.mkv", Fraction(25), 4.0, audio_seconds=3.0)
        with pytest.raises(ValueError, match=r"25 of the 100 frames of short\.mkv have no audio"):
            pipeline.process_video(str(clip), av_offset=NO_SHIFT)


# ---------------------------------------------------------------------------
# Two videos of one character
# ---------------------------------------------------------------------------

# Video a: 3 s at 25 fps, a click 1.01 s in (audio frame 25). Video b: 4 s at 50 fps (every
# 2nd frame kept), a click 0.53 s in (audio frame 13). Frames 0-74 are a's, 75-174 b's.
A_FRAMES, B_FRAMES = 75, 100


def _two_video_character(tmp_path: Path, offsets=(0, 0), name: str = "two"):
    pipeline = _pipeline(tmp_path / "data", name)
    a = _write_clip(tmp_path / "a.mkv", Fraction(25), 3.0, [1.01])
    b = _write_clip(tmp_path / "b.mkv", Fraction(50), 4.0, [0.53])
    for clip, offset in zip((a, b), offsets):
        pipeline.process_video(str(clip), av_offset=AvOffset.manual(offset))
    return pipeline, a, b


def _audio_files(pipeline) -> dict:
    return {name: np.load(pipeline.audio_dir / name)
            for name in (FILES.WAVEFORM_FILE, FILES.MEL_SPECTROGRAMS_FILE, FILES.HAS_AUDIO_FILE)}


class TestVideoBoundaries:

    def test_each_video_keeps_its_own_source_indices_and_audio(self, tmp_path):
        pipeline, a, b = _two_video_character(tmp_path, offsets=(-2, 1))
        gap = CONFIG.VIDEO_SOURCE_INDEX_GAP
        b_offset = A_FRAMES + gap
        source = np.load(pipeline.landmarks_dir / FILES.SOURCE_INDICES_FILE)
        assert source.tolist() == list(range(A_FRAMES)) + list(range(b_offset, b_offset + B_FRAMES))
        assert np.diff(source)[A_FRAMES - 1] == 1 + gap

        layout = [(v.path, v.first_frame, v.n_frames, v.source_index_offset, v.av_offset_frames)
                  for v in source_videos(pipeline.output_dir)]
        assert layout == [(str(a), 0, A_FRAMES, 0, -2), (str(b), A_FRAMES, B_FRAMES, b_offset, 1)]

        # a's click (audio frame 25) in a's frame 23; b's (audio frame 13) in b's frame 14
        waveform = np.load(pipeline.audio_dir / FILES.WAVEFORM_FILE)
        assert _loud(waveform) == {25 - 2, A_FRAMES + 13 + 1}
        # a's last two frames and b's first have no audio: none borrows the other video's
        has_audio = np.load(pipeline.audio_dir / FILES.HAS_AUDIO_FILE)
        assert np.flatnonzero(~has_audio).tolist() == [A_FRAMES - 2, A_FRAMES - 1, A_FRAMES]

    def test_a_video_already_part_of_the_character_is_refused(self, tmp_path):
        pipeline, a, _ = _two_video_character(tmp_path)
        with pytest.raises(ValueError, match="already part of 'two'"):
            pipeline.process_video(str(a), av_offset=NO_SHIFT)
        with pytest.raises(ValueError, match="already part of 'two'"):  # recorded in metadata.json
            _pipeline(tmp_path / "data", "two").process_video(str(a), av_offset=NO_SHIFT)

    @pytest.mark.parametrize("offsets", [(0, 0), (-2, 1)])
    def test_no_stage2_sequence_spans_two_videos(self, tmp_path, monkeypatch, offsets):
        """With speech in every frame, the only cuts are the boundary between the videos
        and the frames without audio."""
        from flash_lips.scripts.preprocessing import audio_sequence_pipeline

        pipeline, _, _ = _two_video_character(tmp_path, offsets)
        monkeypatch.setattr(audio_sequence_pipeline, "detect_audio_presence_webrtc",
                            lambda waveform, **unused: np.ones(len(waveform), dtype=bool))
        stage2 = audio_sequence_pipeline.AudioSequencePipeline(pipeline.output_dir, CONFIG, TARGET_FPS)
        stage2.load_stage1_data()
        stage2.detect_audio_quality()
        sequences = stage2.create_audio_aware_sequences()
        has_audio = np.load(pipeline.audio_dir / FILES.HAS_AUDIO_FILE)
        a_frames = [k for k in range(A_FRAMES) if has_audio[k]]
        b_frames = [k for k in range(A_FRAMES, A_FRAMES + B_FRAMES) if has_audio[k]]
        assert sequences == [a_frames, b_frames]

    def test_no_stage2_chunk_spans_two_videos(self, tmp_path):
        """The split lists the frames of both videos (in shuffled sequence order, as
        create_temporal_splits writes it); a's 75 frames make one chunk of 50 and b's 100
        two, none across the boundary."""
        from flash_lips.scripts.data.audio_predictor_dataset import AudioPredictorDataset

        pipeline, _, _ = _two_video_character(tmp_path)
        n = A_FRAMES + B_FRAMES
        np.save(pipeline.landmarks_dir / "blendshapes.npy",
                np.zeros((n, FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM), np.float32))
        splits = pipeline.output_dir / FILES.STAGE2_DIR / FILES.SPLITS_DIR
        splits.mkdir(parents=True)
        (splits / FILES.TRAIN_SPLIT).write_text(
            " ".join(str(i) for i in range(A_FRAMES, n)) + "\n" + " ".join(str(i) for i in range(A_FRAMES)) + "\n"
        )
        dataset = AudioPredictorDataset("two", tmp_path / "data", split="train")
        assert dataset.chunks == [
            list(range(0, CHUNK_FRAMES)),
            list(range(A_FRAMES, A_FRAMES + CHUNK_FRAMES)),
            list(range(A_FRAMES + CHUNK_FRAMES, A_FRAMES + 2 * CHUNK_FRAMES)),
        ]

    def test_the_synthetic_character_lays_out_its_videos_as_preprocessing_does(self, tmp_path):
        from flash_lips.scripts.data.audio_predictor_dataset import AudioPredictorDataset
        from flash_lips.scripts.tools.make_synthetic_character import make_character

        half = A_FRAMES  # two videos of 75 frames: a chunk of 50 in each, none across
        char_dir = make_character(tmp_path, "synth", frames=2 * half, videos=2)
        layout = [(v.first_frame, v.n_frames, v.source_index_offset, v.av_offset_frames)
                  for v in source_videos(char_dir)]
        assert layout == [(0, half, 0, 0), (half, half, half + CONFIG.VIDEO_SOURCE_INDEX_GAP, 0)]
        splits = char_dir / FILES.STAGE2_DIR / FILES.SPLITS_DIR
        splits.mkdir(parents=True)
        (splits / FILES.TRAIN_SPLIT).write_text(" ".join(str(i) for i in range(2 * half)) + "\n")
        dataset = AudioPredictorDataset("synth", tmp_path, split="train")
        assert dataset.chunks == [list(range(0, CHUNK_FRAMES)), list(range(half, half + CHUNK_FRAMES))]

    def test_the_stage2_dataset_leaves_out_frames_without_audio(self, tmp_path):
        from flash_lips.scripts.data.audio_predictor_dataset import AudioPredictorDataset

        pipeline, _, _ = _two_video_character(tmp_path, offsets=(-2, 1))
        n = A_FRAMES + B_FRAMES
        np.save(pipeline.landmarks_dir / "blendshapes.npy",
                np.zeros((n, FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM), np.float32))
        splits = pipeline.output_dir / FILES.STAGE2_DIR / FILES.SPLITS_DIR
        splits.mkdir(parents=True)
        (splits / FILES.TRAIN_SPLIT).write_text(" ".join(str(i) for i in range(n)) + "\n")
        dataset = AudioPredictorDataset("two", tmp_path / "data", split="train")
        assert not {A_FRAMES - 2, A_FRAMES - 1, A_FRAMES} & set(dataset.frame_indices)
        assert dataset.chunks[1][0] == A_FRAMES + 1

    def test_the_stage2_dataset_refuses_audio_cut_without_an_offset(self, tmp_path):
        from flash_lips.scripts.data.audio_predictor_dataset import AudioPredictorDataset

        pipeline, a, _ = _two_video_character(tmp_path)
        np.save(pipeline.landmarks_dir / "blendshapes.npy",
                np.zeros((A_FRAMES + B_FRAMES, FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM), np.float32))
        splits = pipeline.output_dir / FILES.STAGE2_DIR / FILES.SPLITS_DIR
        splits.mkdir(parents=True)
        (splits / FILES.TRAIN_SPLIT).write_text(" ".join(str(i) for i in range(A_FRAMES)) + "\n")
        metadata = _metadata(pipeline.output_dir)
        metadata["processing_stats"][str(a)]["av_offset_frames"] = None
        (pipeline.output_dir / FILES.METADATA_FILE).write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match=r"offset of .*a\.mkv is not recorded.*--audio-only"):
            AudioPredictorDataset("two", tmp_path / "data", split="train")

    def test_several_videos_without_their_layout_must_be_prepared_again(self, tmp_path):
        pipeline, _, _ = _two_video_character(tmp_path)
        metadata = _metadata(pipeline.output_dir)
        for stats in metadata["processing_stats"].values():
            del stats["first_frame"], stats["source_index_offset"]
        (pipeline.output_dir / FILES.METADATA_FILE).write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match="2 videos without where each one's frames are.*--clean"):
            source_videos(pipeline.output_dir)


# ---------------------------------------------------------------------------
# Re-doing the audio of a prepared character
# ---------------------------------------------------------------------------

class TestAudioRedo:

    def _kept(self, pipeline) -> dict:
        """The files the audio redo must leave as they are."""
        files = [pipeline.landmarks_dir / name for name in
                 (FILES.LANDMARKS_FILE, FILES.CONFIDENCES_FILE, FILES.SOURCE_INDICES_FILE, "blendshapes.npy")]
        files += sorted(pipeline.frames_dir.glob("*.png"))[::20] + [pipeline.splits_dir / FILES.TRAIN_SPLIT]
        return {f: f.read_bytes() for f in files}

    def test_stated_offsets_give_the_audio_preprocessing_gives(self, tmp_path):
        pipeline, a, b = _two_video_character(tmp_path / "redo", offsets=(0, 0))
        np.save(pipeline.landmarks_dir / "blendshapes.npy", np.ones((A_FRAMES + B_FRAMES, 52), np.float32))
        (pipeline.splits_dir / FILES.TRAIN_SPLIT).write_text("0\n1\n")
        stage2 = pipeline.output_dir / FILES.STAGE2_DIR
        stage2.mkdir(exist_ok=True)
        (stage2 / "sequences.json").write_text("{}")
        kept = self._kept(pipeline)

        found = _pipeline(tmp_path / "redo" / "data", "two").redo_audio(
            av_offsets={str(a): AvOffset.manual(-2), str(b): AvOffset.manual(1)},
        )
        assert found == {str(a): AvOffset.manual(-2), str(b): AvOffset.manual(1)}
        direct, _, _ = _two_video_character(tmp_path / "direct", offsets=(-2, 1))
        redone, expected = _audio_files(pipeline), _audio_files(direct)
        for name in expected:
            np.testing.assert_array_equal(redone[name], expected[name])
        assert {f: f.read_bytes() for f in kept} == kept
        assert not stage2.exists()
        stats = _metadata(pipeline.output_dir)["processing_stats"]
        assert [(s["av_offset_frames"], s["av_offset_method"], s["frames_without_audio"]) for s in stats.values()] == [
            (-2, METHOD_MANUAL, 2), (1, METHOD_MANUAL, 1)]
        assert [s["first_frame"] for s in stats.values()] == [0, A_FRAMES]

    def test_offsets_not_stated_are_measured_before_anything_is_written(self, tmp_path, monkeypatch):
        pipeline, a, b = _two_video_character(tmp_path)
        before = _audio_files(pipeline)
        measured = []
        syncnet = consensus([WindowScore(15 + 125 * k, -2, 8.0, 125) for k in range(5)], n_spans=5)

        def measure(video_path):
            measured.append(Path(video_path).name)
            if Path(video_path).name == "b.mkv":
                raise AvOffsetUntrusted("windows disagree")
            return syncnet

        redo = _pipeline(tmp_path / "data", "two")
        monkeypatch.setattr(redo, "measure_av_offset", measure)
        with pytest.raises(AvOffsetUntrusted):
            redo.redo_audio()
        assert measured == ["a.mkv", "b.mkv"]
        for name, rows in _audio_files(pipeline).items():
            np.testing.assert_array_equal(rows, before[name])

        measured.clear()
        found = redo.redo_audio(av_offsets={str(b): AvOffset.manual(1)})
        assert measured == ["a.mkv"]
        assert found[str(a)] == syncnet
        stats = _metadata(pipeline.output_dir)["processing_stats"][str(a)]
        assert (stats["av_offset_frames"], stats["av_offset_method"]) == (-2, METHOD_SYNCNET)
        assert stats["av_sync"]["confident_windows"] == 5

    def test_a_video_that_moved_is_read_from_where_it_is_given(self, tmp_path):
        pipeline, a, b = _two_video_character(tmp_path)
        moved = tmp_path / "elsewhere" / a.name
        moved.parent.mkdir()
        a.rename(moved)
        offsets = {str(a): NO_SHIFT, str(b): NO_SHIFT}
        with pytest.raises(FileNotFoundError, match=r"a\.mkv .* --video <file>"):
            pipeline.redo_audio(av_offsets=offsets)
        pipeline.redo_audio(sources={str(a): moved}, av_offsets=offsets)
        assert _loud(np.load(pipeline.audio_dir / FILES.WAVEFORM_FILE)) == {25, A_FRAMES + 13}

    def test_the_command_line_matches_given_videos_and_offsets_by_name(self, tmp_path, monkeypatch):
        from argparse import Namespace

        from flash_lips.scripts.preprocessing.prepare_character import run_audio_only

        pipeline, a, b = _two_video_character(tmp_path)
        moved = tmp_path / "elsewhere" / a.name
        moved.parent.mkdir()
        a.rename(moved)
        calls = {}
        monkeypatch.setattr(pipeline, "redo_audio", lambda sources, av_offsets: calls.update(
            sources=sources, av_offsets=av_offsets) or av_offsets)
        monkeypatch.setattr(pipeline, "create_stage2_splits", lambda **unused: ([], [], []))
        args = Namespace(name="two", av_offset=0, av_offset_video=["a.mkv=-6"], av_offsets_dir=None,
                         val_ratio=0.1, test_ratio=0.05, debug=False)
        run_audio_only(pipeline, args, [moved])
        assert calls["sources"] == {str(a): moved}
        assert calls["av_offsets"] == {str(a): AvOffset.manual(-6), str(b): AvOffset.manual(0)}

        with pytest.raises(SystemExit, match="matches 0 of the character's videos"):
            run_audio_only(pipeline, args, [tmp_path / "c.mkv"])


class TestStage2SplitsFollowStage1:
    """Stage 2's splits are its speech sequences cut along Stage 1's splits (BUG-24)."""

    MIN = CONFIG.MIN_SEQUENCE_LENGTH_STAGE2

    def _pipeline(self, tmp_path, train, val, test):
        from flash_lips.scripts.preprocessing.audio_sequence_pipeline import AudioSequencePipeline

        splits = tmp_path / "c" / FILES.STAGE1_DIR / FILES.SPLITS_DIR
        splits.mkdir(parents=True)
        for filename, frames in ((FILES.TRAIN_SPLIT, train), (FILES.VAL_SPLIT, val), (FILES.TEST_SPLIT, test)):
            (splits / filename).write_text("".join(f"{i}\n" for i in frames))
        return AudioSequencePipeline(tmp_path / "c", CONFIG, TARGET_FPS)

    def test_every_stage2_frame_is_in_its_stage1_split_and_none_in_a_gap(self, tmp_path):
        m = self.MIN
        # Stage 1: train [0, 2m), gap [2m, 2m+5), val [2m+5, 3m+5), gap, train after; test elsewhere
        train = list(range(0, 2 * m)) + list(range(3 * m + 10, 5 * m))
        val = list(range(2 * m + 5, 3 * m + 5))
        test = list(range(6 * m, 7 * m))
        pipeline = self._pipeline(tmp_path, train, val, test)
        sequences = [list(range(0, 5 * m)), list(range(6 * m, 7 * m))]

        splits = pipeline.create_temporal_splits(sequences)

        assert splits["train"] == [list(range(0, 2 * m)), list(range(3 * m + 10, 5 * m))]
        assert splits["val"] == [list(range(2 * m + 5, 3 * m + 5))]
        assert splits["test"] == [list(range(6 * m, 7 * m))]
        written = (tmp_path / "c" / FILES.STAGE2_DIR / FILES.SPLITS_DIR / FILES.TRAIN_SPLIT).read_text().splitlines()
        assert [[int(i) for i in line.split()] for line in written] == splits["train"]

    def test_pieces_shorter_than_the_minimum_are_dropped(self, tmp_path):
        m = self.MIN
        train = list(range(0, m - 1)) + list(range(m + 4, 3 * m))
        val = list(range(m - 1, m + 4))  # 5 frames of val inside one sequence
        pipeline = self._pipeline(tmp_path, train, val, [3 * m + 100])
        splits = pipeline.create_temporal_splits([list(range(0, 3 * m))])
        assert splits == {"train": [list(range(m + 4, 3 * m))], "val": [], "test": []}

    def test_without_stage1_splits_stage2_splits_are_refused(self, tmp_path):
        from flash_lips.scripts.preprocessing.audio_sequence_pipeline import AudioSequencePipeline

        (tmp_path / "c").mkdir()
        with pytest.raises(FileNotFoundError, match="Stage 1"):
            AudioSequencePipeline(tmp_path / "c", CONFIG, TARGET_FPS).create_temporal_splits([list(range(60))])

    def test_the_dataset_refuses_a_character_without_stage2_splits(self, tmp_path):
        from flash_lips.scripts.data.audio_predictor_dataset import AudioPredictorDataset
        from flash_lips.scripts.tools.make_synthetic_character import make_character

        char_dir = make_character(tmp_path, "synth", frames=2 * CHUNK_FRAMES)
        splits = char_dir / FILES.STAGE2_DIR / FILES.SPLITS_DIR
        if splits.exists():
            for f in splits.iterdir():
                f.unlink()
        with pytest.raises(FileNotFoundError, match="--stage2-splits-only"):
            AudioPredictorDataset("synth", tmp_path, split="train")


class TestStage2SplitsOnly:
    """prepare_character --stage2-splits-only runs the Stage 2 split step alone."""

    def test_it_runs_only_the_stage2_split_step(self, tmp_path, monkeypatch):
        import sys

        from flash_lips.scripts.preprocessing import character_data_pipeline as cdp
        from flash_lips.scripts.preprocessing import prepare_character
        from flash_lips.scripts.tools.make_synthetic_character import make_character

        make_character(tmp_path, "synth", frames=2 * CHUNK_FRAMES)
        calls = []
        monkeypatch.setattr(cdp.CharacterDataPipeline, "create_stage2_splits",
                            lambda self, debug=False: calls.append(self.output_dir) or ([], [], []))
        for step in ("process_video", "validate_output", "save_metadata"):
            monkeypatch.setattr(cdp.CharacterDataPipeline, step, lambda *a, _step=step, **k: pytest.fail(f"{_step} ran"))
        monkeypatch.setattr(sys, "argv", [
            "prepare_character", "--name", "synth", "--output-dir", str(tmp_path), "--stage2-splits-only",
        ])
        with pytest.raises(SystemExit) as info:
            prepare_character.main()
        assert info.value.code == 0
        assert calls == [tmp_path / "synth"]

    def test_it_refuses_the_flags_that_touch_more(self, tmp_path, monkeypatch):
        import sys

        from flash_lips.scripts.preprocessing import prepare_character

        monkeypatch.setattr(sys, "argv", [
            "prepare_character", "--name", "synth", "--output-dir", str(tmp_path), "--stage2-splits-only", "--clean",
        ])
        with pytest.raises(SystemExit, match="not with --clean"):
            prepare_character.main()
