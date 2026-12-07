"""
The frame rate of a prepared character, read from its metadata.json.

Preprocessing (CharacterDataPipeline.process_video) records each source video's rates in
metadata.json under processing_stats: original_fps (the source's rate), frame_skip (one
frame kept every frame_skip) and effective_fps (original_fps / frame_skip, the rate of the
kept frames). Every video of a character is kept at the character's target_fps.
"""

import json
from pathlib import Path

from .config import CONFIG, FILES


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
    rerun = (
        "Prepare the character again: python -m flash_lips.scripts.preprocessing.prepare_character "
        f"--name {character_dir.name} --clean --video <video>"
    )
    if not metadata_path.exists():
        raise FileNotFoundError(f"No {FILES.METADATA_FILE} in {character_dir}. {rerun}")
    metadata = json.loads(metadata_path.read_text())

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
