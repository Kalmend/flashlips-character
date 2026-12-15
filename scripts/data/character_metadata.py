"""
What a prepared character's metadata.json records about its source videos.

Preprocessing (CharacterDataPipeline.process_video) records each source video under
processing_stats, keyed by the path it was read from:
- its rates: original_fps (the source's rate), frame_skip (one frame kept every
  frame_skip) and effective_fps (original_fps / frame_skip, the rate of the kept frames).
  Every video of a character is kept at the character's target_fps.
- where its frames are: processed_frames frame files from first_frame on, and
  source_index_offset. landmarks/source_indices.npy holds, for each frame, its index among
  its video's kept frames plus its video's source_index_offset; the videos are
  VIDEO_SOURCE_INDEX_GAP indices apart, so no frame of one video is consecutive with a
  frame of the next.
- its audio-video offset: av_offset_frames, in frames, with SyncNet's sign (negative when
  the audio is late; the frame with kept-frame index i gets the audio that starts at
  i - av_offset_frames frames into the track; preprocessing/av_offset.py), av_offset_method
  ("syncnet" or "manual"), av_sync (SyncNet's window statistics) and frames_without_audio.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from .config import CONFIG, FILES


def _rerun(character_dir: Path) -> str:
    return (
        "Prepare the character again: python -m flash_lips.scripts.preprocessing.prepare_character "
        f"--name {character_dir.name} --clean --video <video>"
    )


def audio_step_command(character_dir: Path) -> str:
    """The command that re-does a prepared character's audio from its source videos."""
    character_dir = Path(character_dir)
    return (
        "python -m flash_lips.scripts.preprocessing.prepare_character "
        f"--name {character_dir.name} --output-dir {character_dir.parent} --audio-only"
    )


def _read_metadata(character_dir: Path) -> dict:
    metadata_path = character_dir / FILES.METADATA_FILE
    if not metadata_path.exists():
        raise FileNotFoundError(f"No {FILES.METADATA_FILE} in {character_dir}. {_rerun(character_dir)}")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def character_frame_rate(character_dir: Path) -> float:
    """The frame rate of every frame of a prepared character: its target_fps, after checking
    that each of its videos was kept at that rate.

    Raises:
        FileNotFoundError: the character has no metadata.json.
        ValueError: metadata.json records no target_fps or no video, a video without its
            effective_fps, or a video kept at another rate than target_fps.
    """
    character_dir = Path(character_dir)
    metadata_path = character_dir / FILES.METADATA_FILE
    rerun = _rerun(character_dir)
    metadata = _read_metadata(character_dir)

    target_fps = metadata.get("target_fps")
    videos = metadata.get("processing_stats") or {}
    if target_fps is None or not videos:
        raise ValueError(f"{metadata_path} records no target_fps or no processed video. {rerun}")
    for video, stats in videos.items():
        effective_fps = stats.get("effective_fps")
        if effective_fps is None:
            raise ValueError(f"{metadata_path} records no effective_fps for {video}. {rerun}")
        if abs(effective_fps - target_fps) > CONFIG.FPS_TOLERANCE * target_fps:
            raise ValueError(
                f"{video} was kept at {effective_fps:.3f} fps, not the character's {target_fps:g} fps "
                f"({metadata_path}). Re-encode it to a constant {target_fps:g} fps "
                f"(ffmpeg -i <video> -vf fps={target_fps:g} -c:v libx264 -crf 18 -c:a copy <out>.mp4), "
                f"then {rerun[0].lower()}{rerun[1:]}"
            )
    return float(target_fps)


@dataclass(frozen=True)
class SourceVideo:
    """One source video of a prepared character, as metadata.json records it.

    path: the path the video was read from (its key under processing_stats).
    first_frame, n_frames: its frames are frame files first_frame .. first_frame + n_frames - 1.
    source_index_offset: a frame's source index minus its index among the video's kept frames.
    effective_fps: the rate of its kept frames.
    av_offset_frames, av_offset_method: its audio-video offset (SyncNet's sign) and how it
        was found; None when not recorded.
    """
    path: str
    first_frame: int
    n_frames: int
    source_index_offset: int
    effective_fps: float
    av_offset_frames: Optional[int]
    av_offset_method: Optional[str]

    @property
    def frames(self) -> range:
        return range(self.first_frame, self.first_frame + self.n_frames)

    @property
    def name(self) -> str:
        return Path(self.path.replace("\\", "/")).name


def source_videos(character_dir: Path) -> List[SourceVideo]:
    """The source videos of a prepared character, in frame order.

    A character prepared before first_frame and source_index_offset were recorded is read
    as its preprocessing wrote it only when it has one video: that video's frames start at
    frame 0 and its source indices are its own kept-frame indices. With several videos,
    its source indices run from one video into the next, and it must be prepared again.

    Raises:
        FileNotFoundError: the character has no metadata.json.
        ValueError: no video is recorded, a video lacks its frame count or rate, several
            videos lack their layout, or the videos' frames do not follow one another.
    """
    character_dir = Path(character_dir)
    metadata_path = character_dir / FILES.METADATA_FILE
    rerun = _rerun(character_dir)
    stats = _read_metadata(character_dir).get("processing_stats") or {}
    if not stats:
        raise ValueError(f"{metadata_path} records no processed video. {rerun}")
    has_layout = ["first_frame" in s and "source_index_offset" in s for s in stats.values()]
    if not all(has_layout) and len(stats) > 1:
        raise ValueError(
            f"{metadata_path} records {len(stats)} videos without where each one's frames are: "
            "the character was prepared before its videos were kept apart, so its source indices "
            f"run from one video into the next. {rerun}"
        )
    videos = []
    for path, s in stats.items():
        missing = [k for k in ("processed_frames", "effective_fps") if s.get(k) is None]
        if missing:
            raise ValueError(f"{metadata_path} records no {' or '.join(missing)} for {path}. {rerun}")
        videos.append(SourceVideo(
            path=path,
            first_frame=int(s.get("first_frame", 0)),
            n_frames=int(s["processed_frames"]),
            source_index_offset=int(s.get("source_index_offset", 0)),
            effective_fps=float(s["effective_fps"]),
            av_offset_frames=None if s.get("av_offset_frames") is None else int(s["av_offset_frames"]),
            av_offset_method=s.get("av_offset_method"),
        ))
    videos.sort(key=lambda v: v.first_frame)
    expected = 0
    for v in videos:
        if v.first_frame != expected:
            raise ValueError(
                f"{metadata_path}: {v.path} starts at frame {v.first_frame}, but the videos before it "
                f"end at frame {expected - 1}. {rerun}"
            )
        expected += v.n_frames
    return videos


def frame_videos(character_dir: Path) -> np.ndarray:
    """(N,) int64: the number of each frame's video, its position among source_videos (in
    frame order), for the character's N frames.

    Raises:
        FileNotFoundError, ValueError: as source_videos.
    """
    videos = source_videos(character_dir)
    return np.repeat(np.arange(len(videos), dtype=np.int64), [v.n_frames for v in videos])


def require_av_offsets(character_dir: Path, videos: List[SourceVideo]) -> None:
    """Raise unless every video's audio-video offset is recorded.

    Raises:
        ValueError: a video's audio was cut without its offset measured or stated; the
            message names the command that re-does the audio.
    """
    missing = [v.path for v in videos if v.av_offset_frames is None]
    if missing:
        raise ValueError(
            f"The audio-video offset of {', '.join(missing)} is not recorded in "
            f"{Path(character_dir) / FILES.METADATA_FILE}: the character's audio was cut without "
            "it, so a frame's audio may not be the sound of that frame. Re-do the audio (frames, "
            f"landmarks and latents stay as they are): {audio_step_command(character_dir)}"
        )
