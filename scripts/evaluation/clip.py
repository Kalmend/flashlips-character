"""
A held-out clip: a character directory written by the preprocessing pipeline
(`prepare_character`, then `extract_blendshapes` for Stage 1 evaluation), with its audio.

The pipeline keeps only frames with a face, so a clip may have gaps (the benchmark clip
keeps 706 of 728 frames). The clip's audio is cut the same way: frame t gets the 40 ms of
source audio at its own source frame, moved by the video's audio-video offset as
metadata.json records it (preprocessing/av_offset.py), so frames and audio stay aligned
frame by frame and the gaps are cut out of both. The few frames at the clip's ends whose
shifted window falls outside the audio track are left out of the clip, as preprocessing
leaves them out of Stage 2.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image

from ..data.character_metadata import require_av_offsets, source_videos
from ..data.config import FILES
from ..data.crop import Crop, character_crop
from ..preprocessing.av_offset import audio_windows, frames_without_audio_error
from .config import SYNC_CONFIG
from .media import read_audio

SAMPLES_PER_FRAME = SYNC_CONFIG.SAMPLE_RATE // SYNC_CONFIG.FPS
_REPO_ROOT = Path(__file__).parents[2]


@dataclass
class HeldOutClip:
    """Frames, landmarks and audio of a prepared clip, in frame order.

    Attributes:
        directory: the character directory.
        stems: (T,) frame numbers (file stems in frames/), the rows of the landmark arrays.
        frames: (T, S, S, 3) RGB uint8 aligned face crops, S the crop's size.
        landmarks: (T, 106, 2) InsightFace landmarks in crop pixels.
        source_indices: (T,) frame numbers in the source video (its kept frames).
        audio: (T * 640,) mono int16 at 16 kHz; frame t's audio is [640 t, 640 (t + 1)).
        blendshapes: (T, 52) MediaPipe blendshapes, or None when not loaded.
        source_video: the video the clip was prepared from.
        crop: the crop the frames were cut with (data/crop.py).
    """
    directory: Path
    stems: np.ndarray
    frames: np.ndarray
    landmarks: np.ndarray
    source_indices: np.ndarray
    audio: np.ndarray
    blendshapes: Optional[np.ndarray]
    source_video: Path
    crop: Crop

    @property
    def name(self) -> str:
        return self.directory.name

    def __len__(self) -> int:
        return len(self.frames)

    def gaps(self) -> List[int]:
        """Positions t where frame t does not follow frame t - 1 in the source video."""
        return [int(t) for t in np.nonzero(np.diff(self.source_indices) != 1)[0] + 1]

    def head(self, n: int) -> "HeldOutClip":
        """The first n frames, with their audio."""
        if not 0 < n <= len(self):
            raise ValueError(f"The clip has {len(self)} frames; cannot keep {n}")
        return HeldOutClip(
            directory=self.directory,
            stems=self.stems[:n],
            frames=self.frames[:n],
            landmarks=self.landmarks[:n],
            source_indices=self.source_indices[:n],
            audio=self.audio[:n * SAMPLES_PER_FRAME],
            blendshapes=None if self.blendshapes is None else self.blendshapes[:n],
            source_video=self.source_video,
            crop=self.crop,
        )


def _source_video(directory: Path, recorded: str) -> Path:
    raw = Path(recorded)
    for candidate in (raw, Path.cwd() / raw, _REPO_ROOT / raw):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"The source video of {directory} ({raw}) is not here. Pass the clip's audio source "
        "explicitly (--audio <the video the clip was prepared from>)."
    )


def load_clip(
    directory: Path,
    audio_source: Optional[Path] = None,
    max_frames: Optional[int] = None,
    with_blendshapes: bool = False,
) -> HeldOutClip:
    """Load a prepared clip.

    Args:
        directory: the character directory (frames/, landmarks/, metadata.json).
        audio_source: the video or audio file the clip was prepared from; by default the
            video named in metadata.json. Its audio is moved by the offset metadata.json
            records for the video.
        max_frames: keep the first max_frames frames.
        with_blendshapes: also load landmarks/blendshapes.npy (Stage 1 evaluation).

    Raises:
        FileNotFoundError: a required file is missing.
        ValueError: the clip is not one video at 25 fps, its audio-video offset is not
            recorded, its arrays disagree, its frames are not of its crop's size, or its
            audio ends too early.
    """
    directory = Path(directory)
    metadata_path = directory / FILES.METADATA_FILE
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"{metadata_path} not found: prepare the clip first "
            "(python -m flash_lips.scripts.preprocessing.prepare_character --video <clip> --name <name>)"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    for source, stats in metadata.get("processing_stats", {}).items():
        if stats.get("effective_fps") != SYNC_CONFIG.FPS:
            raise ValueError(
                f"{directory} holds {source} at {stats.get('effective_fps')} fps; the evaluation "
                f"needs {SYNC_CONFIG.FPS} fps (SyncNet's rate). Re-encode the source to "
                f"{SYNC_CONFIG.FPS} fps and prepare it again."
            )

    videos = source_videos(directory)
    if len(videos) != 1:
        raise ValueError(f"{directory} was prepared from {len(videos)} videos; a held-out clip has one.")
    video = videos[0]
    require_av_offsets(directory, videos)

    landmarks_dir = directory / FILES.LANDMARKS_DIR
    for name in (FILES.LANDMARKS_FILE, FILES.SOURCE_INDICES_FILE):
        if not (landmarks_dir / name).is_file():
            raise FileNotFoundError(f"{landmarks_dir / name} not found: prepare the clip again")
    landmarks = np.load(landmarks_dir / FILES.LANDMARKS_FILE)
    source_indices = np.load(landmarks_dir / FILES.SOURCE_INDICES_FILE)

    stems = np.array(sorted(int(p.stem) for p in (directory / FILES.FRAMES_DIR).glob("*.png")))
    if len(stems) == 0:
        raise FileNotFoundError(f"No frames in {directory / FILES.FRAMES_DIR}")
    if stems[-1] >= len(landmarks) or len(landmarks) != len(source_indices):
        raise ValueError(
            f"{directory}: frames up to {stems[-1]}, {len(landmarks)} landmark rows and "
            f"{len(source_indices)} source indices do not match. Run: python -m "
            f"flash_lips.scripts.tools.sync_character_data --name {directory.name}"
        )

    source_video = _source_video(directory, video.path) if audio_source is None else Path(audio_source)
    full_audio = read_audio(source_video)
    starts, has_audio = audio_windows(
        source_indices[stems] - video.source_index_offset, video.av_offset_frames, len(full_audio),
        SAMPLES_PER_FRAME, SYNC_CONFIG.FPS, SYNC_CONFIG.SAMPLE_RATE,
    )
    error = frames_without_audio_error(int((~has_audio).sum()), len(stems), video.av_offset_frames, source_video.name)
    if error is not None:
        raise ValueError(f"{error} Is {source_video} the clip's audio source?")
    stems, starts = stems[has_audio], starts[has_audio]
    if max_frames is not None:
        stems, starts = stems[:max_frames], starts[:max_frames]

    blendshapes = None
    if with_blendshapes:
        path = landmarks_dir / "blendshapes.npy"
        if not path.is_file():
            raise FileNotFoundError(
                f"Blendshapes not found: {path}. Run: python -m "
                f"flash_lips.scripts.preprocessing.extract_blendshapes --name {directory.name}"
            )
        blendshapes = np.load(path)[stems].astype(np.float32)

    frames = np.stack([
        np.asarray(Image.open(directory / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(s)).convert("RGB"))
        for s in stems
    ])

    crop = character_crop(directory)
    if frames.shape[1:3] != crop.image_size:
        raise ValueError(f"{directory}: {frames.shape[2]}x{frames.shape[1]} px frames, but its crop is {crop.describe()}")
    clip_source = source_indices[stems] - video.source_index_offset
    audio = np.concatenate([full_audio[start:start + SAMPLES_PER_FRAME] for start in starts])

    return HeldOutClip(
        directory=directory,
        stems=stems,
        frames=frames,
        landmarks=landmarks[stems].astype(np.float32),
        source_indices=clip_source,
        audio=audio,
        blendshapes=blendshapes,
        source_video=source_video,
        crop=crop,
    )
