"""
Audio from video files: load_audio (PyAV), the mel and Stage 2 waveform paths of
CharacterDataPipeline, and prepare_character stopping when a video's audio cannot be read.

The MP4s are generated in the test with PyAV: a tone in AAC and solid colour frames.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from flash_lips.scripts.data.config import CONFIG, FILES
from flash_lips.scripts.models.config import AUDIO_PREDICTOR_CONFIG
from flash_lips.scripts.preprocessing import character_data_pipeline as cdp
from flash_lips.scripts.preprocessing.audio_features import MelExtractor, load_audio
from flash_lips.scripts.preprocessing.face_extraction import FaceExtractionResult

FPS = CONFIG.DEFAULT_TARGET_FPS
MEL_RATE = CONFIG.DEFAULT_SAMPLE_RATE
STAGE2_RATE = AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE
SOURCE_RATE = 48000  # a typical camera's AAC rate, resampled by load_audio
SECONDS = 3.0
TONE_HZ = 440.0
WAVEFORM_FILE = FILES.WAVEFORM_FILE


def write_mp4(path: Path, seconds: float = SECONDS, fps: float = FPS, audio_rate: int | None = SOURCE_RATE,
              channels: int = 2) -> Path:
    """An MP4 with colour frames (MPEG-4) and, unless *audio_rate* is None, a tone (AAC)."""
    import av

    n_frames = int(round(seconds * fps))
    with av.open(str(path), "w") as out:
        video = out.add_stream("mpeg4", rate=int(fps))
        video.width = video.height = 64
        video.pix_fmt = "yuv420p"
        audio = None
        if audio_rate is not None:
            layout = "stereo" if channels == 2 else "mono"
            audio = out.add_stream("aac", rate=audio_rate, layout=layout)
        for i in range(n_frames):
            rgb = np.zeros((64, 64, 3), np.uint8)
            rgb[..., i % 3] = 200
            out.mux(video.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        out.mux(video.encode(None))
        if audio is not None:
            n_samples = int(seconds * audio_rate)
            t = np.arange(n_samples) / audio_rate
            tone = (0.3 * np.sin(2 * np.pi * TONE_HZ * t)).astype(np.float32)
            chunk = 1024
            for start in range(0, n_samples, chunk):
                planes = np.stack([tone[start:start + chunk]] * channels)
                frame = av.AudioFrame.from_ndarray(planes, format="fltp", layout=layout)
                frame.sample_rate = audio_rate
                frame.pts = start
                out.mux(audio.encode(frame))
            out.mux(audio.encode(None))
    return path


@pytest.fixture
def mp4_with_tone(tmp_path):
    return write_mp4(tmp_path / "tone.mp4")


@pytest.fixture
def mp4_without_audio(tmp_path):
    return write_mp4(tmp_path / "silent.mp4", audio_rate=None)


def _expected_mel_frames(n_samples: int, extractor: MelExtractor, fps: float) -> int:
    """Frames of a centred STFT (librosa's default) averaged into video frames."""
    n_stft = 1 + n_samples // extractor.hop_length
    return int(n_stft / (extractor.feature_rate / fps))


# ---------------------------------------------------------------------------
# load_audio
# ---------------------------------------------------------------------------


class TestLoadAudio:
    def test_mp4_gives_mono_float32_at_each_rate(self, mp4_with_tone):
        for rate in (MEL_RATE, STAGE2_RATE, SOURCE_RATE):
            y = load_audio(mp4_with_tone, rate)
            assert y.ndim == 1 and y.dtype == np.float32
            # AAC adds encoder delay that the decoder trims; the length is within a codec frame
            assert abs(len(y) - SECONDS * rate) <= 1024 * rate / SOURCE_RATE + 1

    def test_mp4_tone_survives(self, mp4_with_tone):
        y = load_audio(mp4_with_tone, STAGE2_RATE)
        spectrum = np.abs(np.fft.rfft(y))
        peak_hz = np.argmax(spectrum) * STAGE2_RATE / len(y)
        assert abs(peak_hz - TONE_HZ) < 2.0
        assert 0.2 < np.abs(y).max() < 0.4

    @pytest.mark.parametrize("rate,channels,subtype", [
        (16000, 1, "PCM_16"), (44100, 2, "PCM_16"), (48000, 2, "FLOAT"), (22050, 1, "PCM_24"),
    ])
    def test_wav_matches_librosa_load(self, tmp_path, rate, channels, subtype):
        """On WAV files (which librosa reads itself) the samples equal librosa.load's."""
        import librosa

        rng = np.random.default_rng(0)
        n = int(rate * 2.3)
        t = np.arange(n) / rate
        signal = np.stack(
            [0.3 * np.sin(2 * np.pi * (220 + 110 * c) * t) + 0.05 * rng.standard_normal(n) for c in range(channels)],
            axis=1,
        )
        path = tmp_path / "x.wav"
        sf.write(path, signal if channels > 1 else signal[:, 0], rate, subtype=subtype)
        for target in (MEL_RATE, STAGE2_RATE):
            expected, _ = librosa.load(str(path), sr=target, mono=True)
            got = load_audio(path, target)
            assert got.shape == expected.shape
            np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_audio(tmp_path / "nope.mp4", MEL_RATE)

    def test_video_without_audio_raises(self, mp4_without_audio):
        with pytest.raises(ValueError, match="no audio stream"):
            load_audio(mp4_without_audio, MEL_RATE)

    def test_undecodable_file_raises(self, tmp_path):
        path = tmp_path / "broken.mp4"
        path.write_bytes(np.random.default_rng(0).integers(0, 256, 4096, dtype=np.uint8).tobytes())
        with pytest.raises(RuntimeError, match="FFmpeg cannot decode"):
            load_audio(path, MEL_RATE)


# ---------------------------------------------------------------------------
# Mel features and the Stage 2 waveform from an MP4
# ---------------------------------------------------------------------------


class TestPipelineAudioFromMp4:
    def test_mel_features_from_video(self, mp4_with_tone):
        extractor = MelExtractor()
        result = extractor.extract_from_video(str(mp4_with_tone), target_fps=FPS)
        assert result.success, result.error_message
        n_samples = len(load_audio(mp4_with_tone, extractor.sample_rate))
        assert result.mel_features.shape == (_expected_mel_frames(n_samples, extractor, FPS), CONFIG.DEFAULT_N_MELS)
        assert result.mel_features.shape[0] == int(SECONDS * FPS)

    def test_pipeline_writes_mel_and_waveform(self, mp4_with_tone, tmp_path):
        pipeline = cdp.CharacterDataPipeline(character_name="tone", output_dir=str(tmp_path / "chars"))
        n_frames = int(SECONDS * FPS)
        source_indices = list(range(n_frames))
        without = pipeline._extract_and_save_audio(mp4_with_tone, FPS, source_indices, 0)

        mel = np.load(pipeline.audio_dir / FILES.MEL_SPECTROGRAMS_FILE)
        assert mel.shape == (n_frames, CONFIG.DEFAULT_N_MELS)
        waveform = np.load(pipeline.audio_dir / WAVEFORM_FILE)
        assert waveform.shape == (n_frames, int(STAGE2_RATE / FPS))
        assert waveform.dtype == np.float32
        # The tone is in every frame but the last, whose window AAC's trimmed tail may cut:
        # then that frame has no audio, and silence
        has_audio = np.load(pipeline.audio_dir / FILES.HAS_AUDIO_FILE)
        assert has_audio[:-1].all() and without == int((~has_audio).sum()) <= 1
        assert np.abs(waveform[:-1]).max(axis=1).min() > 0.2
        assert np.abs(waveform[~has_audio]).max(initial=0.0) == 0.0


# ---------------------------------------------------------------------------
# A video whose audio cannot be read stops the preparation
# ---------------------------------------------------------------------------


def _fake_face(self, frame, **kwargs):
    return FaceExtractionResult(
        face_crop=np.zeros((CONFIG.DEFAULT_FACE_SIZE, CONFIG.DEFAULT_FACE_SIZE, 3), np.uint8),
        landmarks=np.zeros((CONFIG.N_LANDMARKS, 2), np.float32),
        transform=np.eye(2, 3),
        bbox=np.zeros(4),
        confidence=1.0,
        success=True,
    )


class TestAudioFailureStopsPreparation:
    def test_extract_and_save_audio_raises(self, mp4_without_audio, tmp_path):
        pipeline = cdp.CharacterDataPipeline(character_name="silent", output_dir=str(tmp_path / "chars"))
        with pytest.raises(RuntimeError, match="Audio extraction failed.*no audio stream"):
            pipeline._extract_and_save_audio(mp4_without_audio, FPS, [0, 1, 2], 0)
        assert not (pipeline.audio_dir / FILES.MEL_SPECTROGRAMS_FILE).exists()

    def test_waveform_step_raises(self, mp4_without_audio, tmp_path):
        pipeline = cdp.CharacterDataPipeline(character_name="silent", output_dir=str(tmp_path / "chars"))
        with pytest.raises(RuntimeError, match="Audio extraction failed") as info:
            pipeline._video_audio(mp4_without_audio, FPS, [0, 1, 2], 0)
        assert isinstance(info.value.__cause__, ValueError)
        assert not (pipeline.audio_dir / WAVEFORM_FILE).exists()

    def test_prepare_character_raises(self, mp4_without_audio, tmp_path, monkeypatch):
        from flash_lips.scripts.preprocessing import prepare_character

        monkeypatch.setattr(cdp.FaceExtractor, "extract", _fake_face)
        monkeypatch.setattr(sys, "argv", [
            "prepare_character", "--video", str(mp4_without_audio), "--name", "silent",
            "--output-dir", str(tmp_path / "chars"),
        ])
        with pytest.raises(RuntimeError, match="Audio extraction failed"):
            prepare_character.main()
