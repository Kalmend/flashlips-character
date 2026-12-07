"""
A held-out clip: a character directory written by the preprocessing pipeline
(`prepare_character`, then `extract_blendshapes` for Stage 1 evaluation), with its audio.

The pipeline keeps only frames with a face, so a clip may have gaps (the benchmark clip
keeps 706 of 728 frames). The clip's audio is cut the same way: frame t gets the 40 ms of
source audio at its own source frame, so frames and audio stay aligned frame by frame and
the gaps are cut out of both.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image

from ..data.config import FILES
from .config import SYNC_CONFIG
from .media import read_audio

SAMPLES_PER_FRAME = SYNC_CONFIG.SAMPLE_RATE // SYNC_CONFIG.FPS
# How far the audio may end before the last frame does
MAX_AUDIO_SHORTFALL_FRAMES = 2
_REPO_ROOT = Path(__file__).parents[2]


@dataclass
class HeldOutClip:
    """Frames, landmarks and audio of a prepared clip, in frame order.

    Attributes:
        directory: the character directory.
        stems: (T,) frame numbers (file stems in frames/), the rows of the landmark arrays.
        frames: (T, 256, 256, 3) RGB uint8 aligned face crops.
        landmarks: (T, 106, 2) InsightFace landmarks in crop pixels.
        source_indices: (T,) frame numbers in the source video.
        audio: (T * 640,) mono int16 at 16 kHz; frame t's audio is [640 t, 640 (t + 1)).
        blendshapes: (T, 52) MediaPipe blendshapes, or None when not loaded.
        source_video: the video the clip was prepared from.
    """
    directory: Path
    stems: np.ndarray
    frames: np.ndarray
    landmarks: np.ndarray
    source_indices: np.ndarray
    audio: np.ndarray
    blendshapes: Optional[np.ndarray]
    source_video: Path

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
        )


def _source_video(directory: Path, metadata: dict) -> Path:
    sources = metadata.get("video_sources", [])
    if len(sources) != 1:
        raise ValueError(
            f"{directory} was prepared from {len(sources)} videos; a held-out clip has one. "
            "Pass the clip's audio source explicitly (--audio)."
        )
    raw = Path(sources[0])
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
            single video named in metadata.json.
        max_frames: keep the first max_frames frames.
        with_blendshapes: also load landmarks/blendshapes.npy (Stage 1 evaluation).

    Raises:
        FileNotFoundError: a required file is missing.
        ValueError: the clip is not at 25 fps, or its arrays disagree.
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
    if max_frames is not None:
        stems = stems[:max_frames]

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

    source_video = _source_video(directory, metadata) if audio_source is None else Path(audio_source)
    full_audio = read_audio(source_video)
    clip_source = source_indices[stems]
    needed = (int(clip_source.max()) + 1) * SAMPLES_PER_FRAME
    if needed - len(full_audio) > MAX_AUDIO_SHORTFALL_FRAMES * SAMPLES_PER_FRAME:
        raise ValueError(
            f"The audio of {source_video} ends {(needed - len(full_audio)) / SYNC_CONFIG.SAMPLE_RATE:.3f} s "
            f"before frame {int(clip_source.max())} of the clip: the wrong audio source?"
        )
    if needed > len(full_audio):
        # An AAC track may end a few ms before the video (the benchmark clip: 43 ms); the
        # last frame's missing tail is silence
        full_audio = np.pad(full_audio, (0, needed - len(full_audio)))
    audio = np.concatenate([full_audio[i * SAMPLES_PER_FRAME:(i + 1) * SAMPLES_PER_FRAME] for i in clip_source])

    return HeldOutClip(
        directory=directory,
        stems=stems,
        frames=frames,
        landmarks=landmarks[stems].astype(np.float32),
        source_indices=clip_source,
        audio=audio,
        blendshapes=blendshapes,
        source_video=source_video,
    )
