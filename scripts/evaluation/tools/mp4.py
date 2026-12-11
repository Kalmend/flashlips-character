"""
MP4 files for watching, as the developer tools write them: H.264 (yuv420p) and AAC, which
browsers and media players play. The harness's own outputs are lossless Matroska
(media.write_video); these are for the eye.
"""

import itertools
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from ..config import SYNC_CONFIG


def write_mp4(path: Path, frames: Iterable[np.ndarray], audio: Optional[np.ndarray], *, crf: int, preset: str,
              audio_rate: int, audio_bitrate: int, fps: int = SYNC_CONFIG.FPS,
              sample_rate: int = SYNC_CONFIG.SAMPLE_RATE, threads: Optional[int] = None) -> Path:
    """RGB uint8 frames, and mono int16 audio if given, as H.264 (yuv420p) and AAC in MP4:
    interleaved frame by frame, the index at the front so browsers can seek.

    Args:
        frames: (H, W, 3) frames, consumed one at a time.
        audio: mono samples at *sample_rate*, sample_rate // fps of them per frame; None
            writes no sound stream.
        crf, preset: libx264's quality (lower is closer to lossless) and speed.
        audio_rate, audio_bitrate: the AAC stream's.
        threads: libx264's threads (None: FFmpeg's choice, every core).

    Raises:
        ValueError: the frames' sizes are odd (yuv420p halves them).
    """
    import av

    frames = iter(frames)
    first = next(frames)
    height, width = first.shape[:2]
    if height % 2 or width % 2:
        raise ValueError(f"H.264 in yuv420p needs even sizes, got {width}x{height}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    per_frame = sample_rate // fps
    options = {"crf": str(crf), "preset": preset}
    if threads is not None:
        options["threads"] = str(threads)
    with av.open(str(path), "w", format="mp4", options={"movflags": "+faststart"}) as out:
        video = out.add_stream("libx264", rate=fps, options=options)
        video.width, video.height, video.pix_fmt = width, height, "yuv420p"
        sound = resampler = samples = None
        if audio is not None:
            sound = out.add_stream("aac", rate=audio_rate, layout="mono")
            sound.bit_rate = audio_bitrate
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=audio_rate)
            samples = audio.astype(np.int16)

        def mux_audio(t: Optional[int]) -> None:
            if t is None:
                pieces = resampler.resample(None)
            else:
                chunk = np.ascontiguousarray(samples[t * per_frame:(t + 1) * per_frame].reshape(1, -1))
                if chunk.size == 0:
                    return
                piece = av.AudioFrame.from_ndarray(chunk, format="s16", layout="mono")
                piece.sample_rate, piece.pts, piece.time_base = sample_rate, t * per_frame, Fraction(1, sample_rate)
                pieces = resampler.resample(piece)
            for p in pieces:
                out.mux(sound.encode(p))

        for t, frame in enumerate(itertools.chain([first], frames)):
            out.mux(video.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")))
            if sound is not None:
                mux_audio(t)
        out.mux(video.encode(None))
        if sound is not None:
            mux_audio(None)
            out.mux(sound.encode(None))
    return path
