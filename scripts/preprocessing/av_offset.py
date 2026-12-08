"""
The audio-video offset of a source video: measured with SyncNet or stated by hand, and
applied wherever a frame's audio is cut from its video.

Sign convention: SyncNet's, as EX-01's scorer reports it. The offset is -k when the audio
is k frames late: the sound of a frame is in the track k frames after the frame. With the
offset applied, the frame whose source index (its index among its video's kept frames, at
the target rate) is i gets the audio window that starts at (i - offset) frames into the
track. The AD-NeRF Obama clip measures -6: frame i's audio is read 6 frames (240 ms) later.

A frame whose shifted window does not lie wholly inside the track has no audio. That
happens to the first `offset` frames of a video when the offset is positive, to the last
-offset frames when it is negative, and to the frames past the end of a track that ends
early (up to MAX_AUDIO_SHORTFALL_FRAMES: AAC encoders trim the tail). More frames without
audio than that is an error (frames_without_audio_error): the audio is not this video's,
or the offset is wrong.

The measurement (measure_av_offset) reads the video's frames at the target rate in spans
of AV_SYNC_SPAN_SECONDS, starting VSHIFT frames in so that every span has its audio and
VSHIFT frames of audio on either side; a long video is measured on AV_SYNC_MAX_SPANS of
them, spread evenly. In each span, S3FD finds the face tracks on the original frames. A
track ends at a cut (the face jumps) and where the face is missing for over a second, so
the windows SyncNet scores are the unbroken track pieces of at least
AV_SYNC_MIN_TRACK_SECONDS: each piece's crops against its audio, every offset of the
±VSHIFT search against real audio (SyncNetScorer.score_crops_in_context). A span without
a face (a title card) gives no window, and a cut gives a window on either side of it. The
crops skip the reference scorer's XVID and JPEG round trip, which only matters when Sync-C
is compared with published numbers. The consensus is described at consensus().
"""

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..data.config import CONFIG, PipelineConfig
from ..evaluation.config import SYNC_CONFIG

logger = logging.getLogger(__name__)

METHOD_SYNCNET = "syncnet"
METHOD_MANUAL = "manual"
SAMPLES_PER_FRAME = SYNC_CONFIG.SAMPLE_RATE // SYNC_CONFIG.FPS


@dataclass(frozen=True)
class AvOffset:
    """A video's audio-video offset in frames (SyncNet's sign: negative when the audio is
    late), how it was found (METHOD_SYNCNET or METHOD_MANUAL), and SyncNet's window
    statistics when measured."""
    frames: int
    method: str
    sync: Optional[Dict] = None

    @classmethod
    def manual(cls, frames: int) -> "AvOffset":
        """An offset stated by hand; 0 states deliberately that the audio stays as it is."""
        return cls(int(frames), METHOD_MANUAL)

    def metadata(self) -> Dict:
        """The fields metadata.json records for the video under processing_stats."""
        return {"av_offset_frames": self.frames, "av_offset_method": self.method, "av_sync": self.sync}

    def describe(self) -> str:
        if self.method == METHOD_MANUAL:
            return f"{self.frames:+d} frames (manual)"
        s = self.sync
        return (
            f"{self.frames:+d} frames (SyncNet: {s['confident_windows']} of {s['windows']} face-track windows "
            f"confident, {s['agreement']:.0%} within ±{s['agreement_frames']}, median Sync-C {s['confidence']:.2f})"
        )


class AvOffsetUntrusted(ValueError):
    """The measured offset of a video cannot be trusted; the message says why, and how to
    state the offset by hand."""


@dataclass(frozen=True)
class WindowScore:
    """SyncNet's result on one window (an unbroken face-track piece): its first frame, the
    offset where the distance is smallest, Sync-C (the median distance over the offsets
    minus the smallest) and its length in frames."""
    start_frame: int
    offset: int
    confidence: float
    n_frames: int


def offset_record(video: str, offset: Optional[AvOffset] = None, untrusted: Optional[str] = None) -> Dict:
    """The JSON record of one video's measurement (measure_av_offsets): its file name and
    either the offset found (frames, method, SyncNet's statistics) or why it cannot be
    trusted."""
    if (offset is None) == (untrusted is None):
        raise ValueError("a record holds either an offset or why it cannot be trusted")
    if offset is None:
        return {"video": video, "untrusted": untrusted}
    return {"video": video, "offset": offset.frames, "method": offset.method, "sync": offset.sync}


def read_measured_offsets(directory, videos: Sequence[str]) -> Dict[str, AvOffset]:
    """The offsets a measurement pass (measure_av_offsets) recorded for these videos, by
    video path. Each video's record is <its file name's stem>.json in directory; a video
    without one is left out, to be measured as usual.

    Raises:
        AvOffsetUntrusted: a video's record says its measurement cannot be trusted.
        ValueError: a record names another video, or holds no SyncNet measurement.
    """
    import json
    from pathlib import Path

    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"No measured offsets at {directory}: run measure_av_offsets first")
    offsets = {}
    for video in videos:
        name = Path(str(video).replace("\\", "/")).name
        path = directory / f"{Path(name).stem}.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        if record.get("video") != name:
            raise ValueError(f"{path} is the record of {record.get('video')!r}, not of {name}")
        if "untrusted" in record:
            raise AvOffsetUntrusted(f"{path}: {record['untrusted']}")
        if record.get("method") != METHOD_SYNCNET:
            raise ValueError(f"{path} holds no SyncNet measurement (method {record.get('method')!r})")
        offsets[video] = AvOffset(int(record["offset"]), METHOD_SYNCNET, record["sync"])
    return offsets


def override_hint(video: str) -> str:
    return (
        f"If {video}'s offset is known, state it: prepare_character --av-offset-video {video}=<frames> "
        "(SyncNet's sign: negative when the audio is late), or "
        f"--av-offset-video {video}=0 to keep its audio as it is, deliberately."
    )


def consensus(
    windows: Sequence[WindowScore],
    n_spans: int,
    video: str = "the video",
    config: PipelineConfig = CONFIG,
) -> AvOffset:
    """The video's offset from its scored windows.

    The windows whose Sync-C reaches AV_SYNC_MIN_CONFIDENCE are the confident ones; the
    offset is their median, rounded to a frame. It is trusted only when:
    - there are at least AV_SYNC_MIN_WINDOWS confident windows;
    - at least AV_SYNC_MIN_AGREEMENT of them lie within AV_SYNC_AGREEMENT_FRAMES of it;
    - the medians of the first and the second half of them, in time order, differ by at
      most AV_SYNC_MAX_DRIFT_FRAMES (no drift);
    - it lies at least AV_SYNC_EDGE_MARGIN_FRAMES inside the ±VSHIFT search.

    Args:
        windows: the face-track windows that were scored.
        n_spans: the spans of AV_SYNC_SPAN_SECONDS the video was read in.

    Raises:
        AvOffsetUntrusted: one of the conditions fails.
    """
    windows = sorted(windows, key=lambda w: w.start_frame)
    confident = [w for w in windows if w.confidence >= config.AV_SYNC_MIN_CONFIDENCE]
    offsets = np.array([w.offset for w in confident], dtype=int)
    stats: Dict = {
        "span_seconds": config.AV_SYNC_SPAN_SECONDS,
        "spans": n_spans,
        "min_track_seconds": config.AV_SYNC_MIN_TRACK_SECONDS,
        "windows": len(windows),
        "window_frames": sum(w.n_frames for w in windows),
        "min_confidence": config.AV_SYNC_MIN_CONFIDENCE,
        "confident_windows": len(confident),
        "agreement_frames": config.AV_SYNC_AGREEMENT_FRAMES,
        "offsets_of_confident_windows": {str(o): n for o, n in sorted(Counter(offsets.tolist()).items())},
    }
    hint = override_hint(video)
    if len(confident) < config.AV_SYNC_MIN_WINDOWS:
        raise AvOffsetUntrusted(
            f"The audio-video offset of {video} cannot be measured: {len(confident)} of the "
            f"{len(windows)} face-track windows in its {n_spans} spans of {config.AV_SYNC_SPAN_SECONDS:g} s "
            f"are confident (Sync-C at least {config.AV_SYNC_MIN_CONFIDENCE:g}), fewer than "
            f"{config.AV_SYNC_MIN_WINDOWS}. Too little visible speech, or too short. {hint}"
        )
    value = int(round(float(np.median(offsets))))
    agreement = float(np.mean(np.abs(offsets - value) <= config.AV_SYNC_AGREEMENT_FRAMES))
    half = len(confident) // 2
    first, second = float(np.median(offsets[:half])), float(np.median(offsets[half:]))
    stats.update({
        "offset": value,
        "agreement": agreement,
        "confidence": float(np.median([w.confidence for w in confident])),
        "first_half_offset": first,
        "second_half_offset": second,
    })
    if agreement < config.AV_SYNC_MIN_AGREEMENT:
        raise AvOffsetUntrusted(
            f"The windows of {video} disagree on its audio-video offset: {agreement:.0%} of the "
            f"{len(confident)} confident windows lie within ±{config.AV_SYNC_AGREEMENT_FRAMES} of the "
            f"median {value:+d}, fewer than {config.AV_SYNC_MIN_AGREEMENT:.0%} (offsets and window "
            f"counts: {stats['offsets_of_confident_windows']}). {hint}"
        )
    if abs(first - second) > config.AV_SYNC_MAX_DRIFT_FRAMES:
        raise AvOffsetUntrusted(
            f"The audio-video offset of {video} drifts: {first:+g} frames in the first half of its "
            f"confident windows, {second:+g} in the second. One offset cannot correct it; re-encode "
            f"the video with its audio resynchronised, or {hint[0].lower()}{hint[1:]}"
        )
    if abs(value) > SYNC_CONFIG.VSHIFT - config.AV_SYNC_EDGE_MARGIN_FRAMES:
        raise AvOffsetUntrusted(
            f"The audio-video offset of {video} measures {value:+d} frames, at the edge of SyncNet's "
            f"±{SYNC_CONFIG.VSHIFT}-frame search: the true offset may lie beyond it. {hint}"
        )
    return AvOffset(value, METHOD_SYNCNET, stats)


def span_starts(n_audio_frames: int, span: int, context: int, max_spans: int) -> List[int]:
    """First frames of the spans a video is read in: back to back from frame `context` on,
    each with `context` frames of audio after it; at most max_spans of them, spread evenly
    over the video when it has more."""
    starts = list(range(context, n_audio_frames - span - context + 1, span))
    if len(starts) > max_spans:
        keep = np.unique(np.round(np.linspace(0, len(starts) - 1, max_spans)).astype(int))
        starts = [starts[k] for k in keep]
    return starts


def _score_span(scorer, frames: np.ndarray, audio: np.ndarray, start: int, min_frames: int) -> List[WindowScore]:
    """SyncNet's results on the face-track pieces of at least min_frames frames in the span
    of frames that starts at frame `start`. `audio` starts VSHIFT frames before the span
    and ends VSHIFT frames after it."""
    context = SYNC_CONFIG.VSHIFT
    windows = []
    for track in scorer.face_tracks(frames):
        first, n = int(track["frame"][0]), len(track["frame"])
        if n < min_frames:
            continue
        crops = scorer.track_crops(frames[first:first + n], track["bbox"])
        score = scorer.score_crops_in_context(
            crops, audio[first * SAMPLES_PER_FRAME:(first + n + 2 * context) * SAMPLES_PER_FRAME],
        )
        windows.append(WindowScore(start + first, score.offset, score.lse_c, n))
    return windows


def measure_av_offset(
    frames: Iterable[np.ndarray],
    audio: np.ndarray,
    fps: float,
    video: str = "the video",
    scorer=None,
    config: PipelineConfig = CONFIG,
) -> AvOffset:
    """The audio-video offset of a video, measured with SyncNet in windows (module docstring).

    Args:
        frames: the video's RGB uint8 frames at the target rate, in order. An iterator is
            read once, window by window, so a long video is never held whole.
        audio: the video's audio, 16 kHz mono int16 (evaluation.media.read_audio, decoded
            as SyncNet's reference decodes it).
        fps: the frames' rate; SyncNet was trained at 25 fps.
        video: the video's name, for messages.
        scorer: a SyncNetScorer (built without the codec round trip when None; its weights
            download into the torch hub cache on first use).

    Raises:
        ValueError: fps is not SyncNet's rate.
        AvOffsetUntrusted: the windows do not give a trustworthy offset (consensus).
    """
    if abs(fps - SYNC_CONFIG.FPS) > config.FPS_TOLERANCE * fps:
        raise ValueError(
            f"SyncNet measures audio-video offsets at {SYNC_CONFIG.FPS} fps; {video} is kept at "
            f"{fps:g} fps. {override_hint(video)}"
        )
    span = round(config.AV_SYNC_SPAN_SECONDS * fps)
    min_frames = round(config.AV_SYNC_MIN_TRACK_SECONDS * fps)
    context = SYNC_CONFIG.VSHIFT
    starts = span_starts(len(audio) // SAMPLES_PER_FRAME, span, context, config.AV_SYNC_MAX_SPANS)
    if len(starts) < config.AV_SYNC_MIN_WINDOWS:
        raise AvOffsetUntrusted(
            f"{video} is too short to measure its audio-video offset: its audio holds {len(starts)} "
            f"spans of {config.AV_SYNC_SPAN_SECONDS:g} s with {context} frames of audio on either "
            f"side, and {config.AV_SYNC_MIN_WINDOWS} confident windows are needed. {override_hint(video)}"
        )
    if scorer is None:
        from ..evaluation.syncnet import SyncNetScorer

        scorer = SyncNetScorer(codec_round_trip=False)
    scored: List[WindowScore] = []
    n_spans = 0
    pending = iter(starts)
    start = next(pending, None)
    buffer: Optional[np.ndarray] = None
    filled = 0
    for t, frame in enumerate(frames):
        if start is None:
            break
        if t < start:
            continue
        if buffer is None:
            buffer = np.empty((span,) + frame.shape, dtype=np.uint8)
        buffer[filled] = frame
        filled += 1
        if filled < span:
            continue
        end = start + span
        n_spans += 1
        windows = _score_span(
            scorer, buffer, audio[(start - context) * SAMPLES_PER_FRAME:(end + context) * SAMPLES_PER_FRAME],
            start, min_frames,
        )
        scored.extend(windows)
        logger.debug(f"{video} frames {start}-{end - 1}: " + (", ".join(
            f"{w.n_frames} frames from {w.start_frame}: offset {w.offset:+d}, Sync-C {w.confidence:.2f}"
            for w in windows) or f"no face track of {min_frames} frames"))
        filled, start = 0, next(pending, None)

    offset = consensus(scored, n_spans, video, config)
    logger.info(f"Audio-video offset of {video}: {offset.describe()}")
    return offset


def audio_windows(
    source_indices: Sequence[int],
    av_offset_frames: int,
    n_samples: int,
    samples_per_frame: int,
    frame_rate: float,
    sample_rate: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Where each frame's audio is in its video's track, with the offset applied.

    Args:
        source_indices: each frame's index among its video's kept frames (at frame_rate).
        av_offset_frames: the video's offset (SyncNet's sign).
        n_samples: the track's length in samples.

    Returns:
        (start sample of each frame's window, whether the window lies wholly inside the track)
    """
    starts = np.round(
        (np.asarray(source_indices, dtype=np.int64) - av_offset_frames) * sample_rate / frame_rate
    ).astype(np.int64)
    return starts, (starts >= 0) & (starts + samples_per_frame <= n_samples)


def frames_without_audio_error(
    n_without: int, n_frames: int, av_offset_frames: int, video: str, config: PipelineConfig = CONFIG,
) -> Optional[ValueError]:
    """The error to raise when more of a video's frames have no audio than its offset and
    an early end of the track explain (module docstring), or None."""
    allowed = abs(av_offset_frames) + config.MAX_AUDIO_SHORTFALL_FRAMES
    if n_without <= allowed:
        return None
    return ValueError(
        f"{n_without} of the {n_frames} frames of {video} have no audio once the offset of "
        f"{av_offset_frames:+d} frames is applied; the offset and an early end of the track "
        f"(at most {config.MAX_AUDIO_SHORTFALL_FRAMES} frames) explain {allowed}. The audio is not "
        "this video's, or it is cut short, or the offset is wrong."
    )
