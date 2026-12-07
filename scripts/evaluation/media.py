"""
Video and audio files for the evaluation, read and written with PyAV (FFmpeg's libraries,
bundled in its wheels; no system ffmpeg needed).

Audio is decoded the way syncnet_python's `ffmpeg -ac 1 -ar 16000 -acodec pcm_s16le`
decodes it: FFmpeg's resampler down-mixes to mono and resamples to 16 kHz signed 16-bit.
"""

from fractions import Fraction
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .config import SYNC_CONFIG


def read_audio(path: Path, sample_rate: int = SYNC_CONFIG.SAMPLE_RATE) -> np.ndarray:
    """Mono int16 samples at *sample_rate* of the first audio stream of a video or audio file.

    Raises:
        FileNotFoundError: *path* does not exist.
        ValueError: the file has no audio stream or no samples.
    """
    import av

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio source not found: {path}")
    chunks = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError(f"{path} has no audio stream")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
        for frame in container.decode(container.streams.audio[0]):
            chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
        chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
    if not chunks:
        raise ValueError(f"The audio stream of {path} has no samples")
    return np.concatenate(chunks).astype(np.int16, copy=False)


def read_video(path: Path, max_frames: Optional[int] = None) -> Tuple[np.ndarray, float]:
    """(T, H, W, 3) RGB uint8 frames of the first video stream, and its frame rate.

    Raises:
        FileNotFoundError: *path* does not exist.
        ValueError: the file has no video stream or no frames.
    """
    import av

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    frames = []
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"{path} has no video stream")
        stream = container.streams.video[0]
        fps = float(stream.average_rate)
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format="rgb24"))
            if max_frames is not None and len(frames) >= max_frames:
                break
    if not frames:
        raise ValueError(f"{path} has no video frames")
    return np.stack(frames), fps


def write_video(path: Path, frames: np.ndarray, fps: float, audio: Optional[np.ndarray] = None,
                sample_rate: int = SYNC_CONFIG.SAMPLE_RATE) -> Path:
    """Write RGB uint8 frames, and mono int16 audio if given, losslessly: H.264 in RGB
    (libx264rgb, qp 0) and PCM audio in Matroska, so that a score of the file equals the
    score of the frames.

    Raises:
        ValueError: *path* is not .mkv, or the frames are not (T, H, W, 3) uint8.
    """
    import av

    path = Path(path)
    if path.suffix.lower() != ".mkv":
        raise ValueError(f"Lossless output is written as Matroska: use a .mkv path, not {path}")
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError(f"Expected (T, H, W, 3) uint8 frames, got {frames.dtype} {frames.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    rate = Fraction(fps).limit_denominator(1001)
    with av.open(str(path), "w") as out:
        video = out.add_stream("libx264rgb", rate=rate, options={"qp": "0", "preset": "fast"})
        video.width, video.height = frames.shape[2], frames.shape[1]
        video.pix_fmt = "rgb24"
        audio_stream = None
        if audio is not None:
            audio_stream = out.add_stream("pcm_s16le", rate=sample_rate, layout="mono")
        for frame in frames:
            out.mux(video.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")))
        out.mux(video.encode(None))
        if audio_stream is not None:
            samples = np.ascontiguousarray(audio.astype(np.int16).reshape(1, -1))
            chunk = sample_rate // 10
            for start in range(0, samples.shape[1], chunk):
                piece = av.AudioFrame.from_ndarray(samples[:, start:start + chunk], format="s16", layout="mono")
                piece.sample_rate = sample_rate
                out.mux(audio_stream.encode(piece))
            out.mux(audio_stream.encode(None))
    return path
