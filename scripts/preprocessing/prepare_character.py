#!/usr/bin/env python3
"""
CLI interface for character data preparation pipeline.

Usage:
    # Process a single video
    python -m flash_lips.scripts.preprocessing.prepare_character --video path/to/video.mp4 --name character_name
    
    # Process multiple videos
    python -m flash_lips.scripts.preprocessing.prepare_character --videos video1.mp4 video2.mp4 --name character_name
    
    # Process all videos in a directory
    python -m flash_lips.scripts.preprocessing.prepare_character --video-dir path/to/videos/ --name character_name
    
    # Skip audio extraction (for testing)
    python -m flash_lips.scripts.preprocessing.prepare_character --video path/to/video.mp4 --name character_name --skip-audio
    
    # Customize processing
    python -m flash_lips.scripts.preprocessing.prepare_character --video path/to/video.mp4 --name character_name \
        --face-size 256 --target-fps 25 --n-references 200

    # State a video's audio-video offset instead of measuring it (SyncNet's sign: negative
    # when the audio is late), or keep its audio as it is, deliberately (0)
    python -m flash_lips.scripts.preprocessing.prepare_character --video clip.mp4 --name c --av-offset-video clip.mp4=-6
    python -m flash_lips.scripts.preprocessing.prepare_character --videos a.mp4 b.mp4 --name c --av-offset 0

    # Reuse the offsets a measurement pass recorded (measure_av_offsets); videos without a
    # record are measured here
    python -m flash_lips.scripts.preprocessing.prepare_character --videos a.mp4 b.mp4 --name c --av-offsets-dir offsets

    # Re-do only the audio of a prepared character from its source videos: offsets, mel,
    # waveform, Stage 2 sequences and splits, metadata. Frames, landmarks, blendshapes,
    # Stage 1 splits, references and latents stay as they are
    python -m flash_lips.scripts.preprocessing.prepare_character --name c --audio-only

    # Make only the Stage 2 sequences and splits again (stage2/), from the character's audio
    # and Stage 1 splits; nothing else is touched
    python -m flash_lips.scripts.preprocessing.prepare_character --name c --stage2-splits-only

    # Cut the crops on the points that do not move with the mouth (default: five_points,
    # InsightFace's detector points, mouth corners included)
    python -m flash_lips.scripts.preprocessing.prepare_character --video clip.mp4 --name c_stable --alignment stable_points

    # Prepare the frames of a prepared character again, cut another way: the frames it
    # kept, its recorded offsets and its reference pool; the Stage 1 splits follow from the
    # frames. Ends with an error if the frames, splits or reference pool differ from its
    python -m flash_lips.scripts.preprocessing.prepare_character --video clip.mp4 --name c_stable \\
        --alignment stable_points --same-frames-as data/characters/c

    # Place the template: scale it about the crop's centre and move it, in fractions of
    # the crop's side (data/crop.py; evaluation/alignment.py placement fits them), here
    # with a 320 px crop. A crop is prepared into a new character: one character takes one
    # crop, recorded in its metadata.json
    python -m flash_lips.scripts.preprocessing.prepare_character --video clip.mp4 --name c_stable_320 \\
        --alignment stable_points --face-size 320 --placement-scale 0.8 --placement-offset 0.01 -0.05 \\
        --same-frames-as data/characters/c

Every video's audio-video offset is measured with SyncNet before any face is extracted
(preprocessing/av_offset.py), unless --av-offset or --av-offset-video states it,
--av-offsets-dir holds its measurement or --same-frames-as records it; a measurement that
cannot be trusted stops the run and says how to state the offset.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).parents[2]  # flash_lips/
from typing import Dict, List, Optional, Tuple

import numpy as np
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from ..data.character_metadata import source_videos
from ..data.config import CONFIG, FACE_ALIGNMENTS, FILES, VIDEO_EXTENSIONS
from ..data.crop import DEFAULT_PLACEMENT_OFFSET, DEFAULT_PLACEMENT_SCALE, Crop, Placement, character_crop
from .av_offset import AvOffset, read_measured_offsets
from .character_data_pipeline import (
    CharacterDataPipeline,
    ProcessingStats,
    preparation_differences,
    recorded_videos,
    reference_pool_indices,
)

# Set up rich console
console = Console()


def setup_logging(verbose: bool = False):
    """Configure logging with rich handler."""
    level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)]
    )


def find_videos(
    video_path: Optional[str] = None,
    video_paths: Optional[List[str]] = None,
    video_dir: Optional[str] = None,
) -> List[Path]:
    """Find video files from various input sources."""
    videos = []
    
    if video_path:
        path = Path(video_path)
        if path.exists():
            videos.append(path)
        else:
            console.print(f"[red]Video not found: {video_path}[/red]")
    
    if video_paths:
        for vp in video_paths:
            path = Path(vp)
            if path.exists():
                videos.append(path)
            else:
                console.print(f"[yellow]Warning: Video not found: {vp}[/yellow]")
    
    if video_dir:
        dir_path = Path(video_dir)
        if dir_path.is_dir():
            for ext in VIDEO_EXTENSIONS:
                videos.extend(dir_path.glob(f"*{ext}"))
                videos.extend(dir_path.glob(f"*{ext.upper()}"))
        else:
            console.print(f"[red]Directory not found: {video_dir}[/red]")
    
    return sorted(set(videos))


def _parse_video_offsets(items: Optional[List[str]]) -> Dict[str, int]:
    """--av-offset-video VIDEO=FRAMES items, by VIDEO (a file name or path)."""
    offsets = {}
    for item in items or []:
        video, sep, frames = item.rpartition("=")
        try:
            offsets[video] = int(frames)
        except ValueError:
            sep = ""
        if not sep or not video:
            raise SystemExit(f"--av-offset-video takes VIDEO=FRAMES (a whole number of frames), got {item!r}")
    return offsets


def _match(videos: List[str], key: str) -> List[str]:
    """The videos (paths) that a name or path given on the command line means."""
    name = Path(key.replace("\\", "/")).name
    return [v for v in videos if v == key or Path(v.replace("\\", "/")).name == name]


def stated_offsets(videos: List[str], all_videos: Optional[int], per_video: Dict[str, int]) -> Dict[str, AvOffset]:
    """The offsets stated on the command line, by video path: --av-offset-video for the
    videos it names, --av-offset for the rest.

    Raises:
        SystemExit: a --av-offset-video names no video, or more than one.
    """
    offsets = {} if all_videos is None else {v: AvOffset.manual(all_videos) for v in videos}
    for key, frames in per_video.items():
        matches = _match(videos, key)
        if len(matches) != 1:
            raise SystemExit(
                f"--av-offset-video {key}={frames} names {len(matches)} of the videos "
                f"({', '.join(Path(v).name for v in videos)}); give one video's file name or path"
            )
        offsets[matches[0]] = AvOffset.manual(frames)
    return offsets


def known_offsets(
    videos: List[str], all_videos: Optional[int], per_video: Dict[str, int], measured_dir: Optional[Path],
) -> Dict[str, AvOffset]:
    """The offsets known before measuring, by video path: stated on the command line
    (stated_offsets) or recorded by a measurement pass in measured_dir
    (av_offset.read_measured_offsets). The other videos are measured.

    Raises:
        SystemExit: a video has both a stated offset and a recorded one.
        av_offset.AvOffsetUntrusted: a video's recorded measurement cannot be trusted.
    """
    stated = stated_offsets(videos, all_videos, per_video)
    measured = {} if measured_dir is None else read_measured_offsets(measured_dir, videos)
    both = sorted(set(stated) & set(measured))
    if both:
        raise SystemExit(
            f"{', '.join(Path(v).name for v in both)}: an offset is both stated and recorded in "
            f"{measured_dir}; state it or measure it, not both"
        )
    return {**measured, **stated}


def same_frames_plan(
    videos: List[Path], reference: Path, target_fps: float, with_audio: bool,
) -> Dict[str, Tuple[np.ndarray, Optional[AvOffset]]]:
    """For --same-frames-as: each video's (kept frames, recorded offset), by video path, from
    the prepared character `reference`, whose videos they must be, by file name and in the
    same order (the frame numbers follow the videos' order). The crop (its size included)
    may differ from the reference's: the frames are the same, cut another way.

    Raises:
        SystemExit: the videos or the frame rate are not the reference's, or (with audio)
            the reference records no offset for a video.
    """
    recorded = recorded_videos(reference)
    given_names = [v.name for v in videos]
    recorded_names = [r.video.name for r in recorded]
    if given_names != recorded_names:
        raise SystemExit(
            f"--same-frames-as {reference} was prepared from {', '.join(recorded_names)}, in this order; "
            f"the videos given are {', '.join(given_names)}"
        )
    metadata = json.loads((Path(reference) / FILES.METADATA_FILE).read_text(encoding="utf-8"))
    if abs(float(metadata.get("target_fps", 0.0)) - target_fps) > CONFIG.FPS_TOLERANCE * target_fps:
        raise SystemExit(f"--same-frames-as {reference} was prepared at {metadata.get('target_fps')} fps: give "
                         f"--target-fps {metadata.get('target_fps')}")
    without_offset = [r.video.name for r in recorded if r.av_offset is None]
    if with_audio and without_offset:
        raise SystemExit(f"--same-frames-as {reference} records no audio-video offset for "
                         f"{', '.join(without_offset)}: redo its audio first (--audio-only)")
    return {str(v): (r.kept_frames, r.av_offset) for v, r in zip(videos, recorded)}


def pipeline_crop(args) -> Crop:
    """The crop the pipeline cuts. A mode that works on the prepared character
    (--audio-only, --validate-only, --stage2-splits-only) takes the character's recorded
    crop, which the crop flags given must agree with; otherwise the flags', each one not
    given at its default.

    Raises:
        SystemExit: a crop flag given disagrees with the prepared character's crop.
    """
    character_dir = Path(args.output_dir) / args.name
    on_prepared = args.audio_only or args.validate_only or args.stage2_splits_only
    offset = None if args.placement_offset is None else tuple(args.placement_offset)
    if on_prepared and (character_dir / FILES.METADATA_FILE).exists():
        recorded = character_crop(character_dir)
        clashes = [
            f"{flag} {given} (the character's is {theirs})"
            for flag, given, theirs in (
                ("--face-size", args.face_size, recorded.face_size),
                ("--alignment", args.alignment, recorded.face_alignment),
                ("--placement-scale", args.placement_scale, recorded.placement.scale),
                ("--placement-offset", offset, recorded.placement.offset),
            )
            if given is not None and given != theirs
        ]
        if clashes:
            raise SystemExit(f"'{args.name}' was cut with the crop {recorded.describe()}: {'; '.join(clashes)}")
        return recorded
    placement = Placement(
        scale=DEFAULT_PLACEMENT_SCALE if args.placement_scale is None else args.placement_scale,
        offset=DEFAULT_PLACEMENT_OFFSET if offset is None else offset,
    )
    return Crop.placed(
        CONFIG.DEFAULT_FACE_ALIGNMENT if args.alignment is None else args.alignment,
        CONFIG.DEFAULT_FACE_SIZE if args.face_size is None else args.face_size,
        placement,
    )


def run_audio_only(pipeline: CharacterDataPipeline, args, given_videos: List[Path]) -> None:
    """Re-do the character's audio (CharacterDataPipeline.redo_audio), then its Stage 2
    sequences and splits."""
    recorded = [v.path for v in source_videos(pipeline.output_dir)]
    sources = {}
    for given in given_videos:
        matches = _match(recorded, str(given))
        if len(matches) != 1:
            raise SystemExit(
                f"{given} matches {len(matches)} of the character's videos "
                f"({', '.join(Path(r).name for r in recorded)}) by name"
            )
        sources[matches[0]] = given
    offsets = known_offsets(recorded, args.av_offset, _parse_video_offsets(args.av_offset_video), args.av_offsets_dir)

    console.print(f"\n[bold]Re-doing the audio of '{args.name}' ({len(recorded)} videos)...[/bold]")
    found = pipeline.redo_audio(sources=sources, av_offsets=offsets)
    for path, offset in found.items():
        console.print(f"  {Path(path).name}: audio-video offset {offset.describe()}")
    train, val, test = pipeline.create_stage2_splits(debug=args.debug)
    console.print(f"[green]Stage 2 splits: train={len(train)}, val={len(val)}, test={len(test)}[/green]")


def display_results(stats_dict: Dict[str, ProcessingStats]):
    """Display processing results in a nice table."""
    table = Table(title="Processing Results")
    
    table.add_column("Video", style="cyan")
    table.add_column("Frames", style="green")
    table.add_column("Failed", style="red")
    table.add_column("Success Rate", style="yellow")
    table.add_column("Duration", style="blue")
    
    total_frames = 0
    total_failed = 0
    
    for video_path, stats in stats_dict.items():
        video_name = Path(video_path).name
        
        table.add_row(
            video_name,
            str(stats.processed_frames),
            str(stats.failed_frames),
            f"{stats.success_rate:.1%}",
            f"{stats.video_duration_seconds:.1f}s",
        )
        
        total_frames += stats.processed_frames
        total_failed += stats.failed_frames
    
    console.print(table)
    console.print(f"\n[bold]Total:[/bold] {total_frames} frames processed, {total_failed} failed")


def display_validation(validation: dict):
    """Display validation results."""
    table = Table(title="Validation Results")
    
    table.add_column("Check", style="cyan")
    table.add_column("Value", style="green")
    
    for key, value in validation["stats"].items():
        table.add_row(key, str(value))
    
    console.print(table)
    
    if validation["issues"]:
        console.print("\n[yellow]Issues:[/yellow]")
        for issue in validation["issues"]:
            console.print(f"  • {issue}")
    
    status = "[bold green]PASSED[/bold green]" if validation["valid"] else "[bold red]FAILED[/bold red]"
    console.print(f"\nValidation: {status}")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare character video data for lip-sync training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single video
  python -m flash_lips.scripts.preprocessing.prepare_character --video my_video.mp4 --name my_character

  # Process multiple videos  
  python -m flash_lips.scripts.preprocessing.prepare_character --videos vid1.mp4 vid2.mp4 --name my_character
  
  # Process a directory of videos
  python -m flash_lips.scripts.preprocessing.prepare_character --video-dir ./videos/ --name my_character
        """
    )
    
    # Input options
    input_group = parser.add_argument_group("Input")
    input_group.add_argument(
        "--video", "-v",
        type=str,
        help="Path to a single video file"
    )
    input_group.add_argument(
        "--videos",
        type=str,
        nargs="+",
        help="Paths to multiple video files"
    )
    input_group.add_argument(
        "--video-dir",
        type=str,
        help="Directory containing video files"
    )
    
    # Required
    parser.add_argument(
        "--name", "-n",
        type=str,
        required=True,
        help="Character name (used for output directory)"
    )
    
    # Output options
    output_group = parser.add_argument_group("Output")
    output_group.add_argument(
        "--output-dir", "-o",
        type=str,
        default=str(_ROOT / "data/characters"),
        help="Base output directory"
    )
    
    # Processing options
    proc_group = parser.add_argument_group("Processing")
    proc_group.add_argument(
        "--face-size",
        type=int,
        default=None,
        help=f"Output face crop size (default: {CONFIG.DEFAULT_FACE_SIZE}; the prepared character's with "
             "--audio-only, --validate-only and --stage2-splits-only)"
    )
    proc_group.add_argument(
        "--target-fps",
        type=float,
        default=CONFIG.DEFAULT_TARGET_FPS,
        help=f"Target FPS for processing (default: {CONFIG.DEFAULT_TARGET_FPS})"
    )
    proc_group.add_argument(
        "--mel-n-mels",
        type=int,
        default=CONFIG.DEFAULT_N_MELS,
        help=f"Number of mel frequency bins (default: {CONFIG.DEFAULT_N_MELS})"
    )
    proc_group.add_argument(
        "--n-references",
        type=int,
        default=CONFIG.DEFAULT_N_REFERENCES,
        help=f"Number of reference frames to select (default: {CONFIG.DEFAULT_N_REFERENCES})"
    )
    proc_group.add_argument(
        "--reference-method",
        type=str,
        default=CONFIG.DEFAULT_REFERENCE_METHOD,
        choices=["kmeans", "furthest_point", "stratified", "random"],
        help=f"Reference selection method (default: {CONFIG.DEFAULT_REFERENCE_METHOD})"
    )
    proc_group.add_argument(
        "--val-ratio",
        type=float,
        default=CONFIG.DEFAULT_VAL_RATIO,
        help=f"Validation set ratio (default: {CONFIG.DEFAULT_VAL_RATIO})"
    )
    proc_group.add_argument(
        "--test-ratio",
        type=float,
        default=CONFIG.DEFAULT_TEST_RATIO,
        help=f"Test set ratio (default: {CONFIG.DEFAULT_TEST_RATIO})"
    )
    proc_group.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum frames to process per video (default: all)"
    )
    proc_group.add_argument(
        "--alignment",
        choices=FACE_ALIGNMENTS,
        default=None,
        help="What each crop is fitted on: InsightFace's five detector points, mouth corners "
             "included (five_points), or the 106-point landmarks that do not move with the mouth, "
             f"the eye corners and the top of the nose bridge (stable_points). Default: {CONFIG.DEFAULT_FACE_ALIGNMENT} "
             "(the prepared character's with --audio-only, --validate-only and --stage2-splits-only)"
    )
    proc_group.add_argument(
        "--placement-scale",
        type=float,
        default=None,
        help="The alignment's template scaled about the crop's centre by this (data/crop.py): below 1 the "
             f"face is smaller in the crop. Default: {DEFAULT_PLACEMENT_SCALE:g}. Printed for a crop by "
             "python -m flash_lips.scripts.evaluation.alignment placement"
    )
    proc_group.add_argument(
        "--placement-offset",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        default=None,
        help="The scaled template moved by this, in fractions of the crop's side (a negative Y moves the "
             f"face up). Default: {DEFAULT_PLACEMENT_OFFSET[0]:g} {DEFAULT_PLACEMENT_OFFSET[1]:g}"
    )
    proc_group.add_argument(
        "--same-frames-as",
        type=Path,
        metavar="DIR",
        help="A prepared character of the same videos (matched by file name, in its order) to "
             "prepare again, cut another way: only the frames it kept are cut, each video takes "
             "its recorded audio-video offset, and its reference pool is used instead of selecting "
             "one. Ends with an error if the frames, Stage 1 splits or reference pool differ from its"
    )
    
    # Flags
    flags_group = parser.add_argument_group("Flags")
    flags_group.add_argument(
        "--clean",
        action="store_true",
        help="Clear existing data before processing (prevents duplication)"
    )
    flags_group.add_argument(
        "--skip-audio",
        action="store_true",
        help="Skip audio extraction (for debugging)"
    )
    flags_group.add_argument(
        "--skip-references",
        action="store_true",
        help="Skip reference pool selection"
    )
    flags_group.add_argument(
        "--skip-splits",
        action="store_true",
        help="Skip train/val/test split creation"
    )
    flags_group.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate existing output, don't process"
    )
    flags_group.add_argument(
        "--audio-only",
        action="store_true",
        help="Re-do only the audio of the existing character --name from its source videos: "
             "each video's audio-video offset, mel, waveform, Stage 2 sequences and splits, "
             "metadata. Frames, landmarks, blendshapes, Stage 1 splits, references and latents "
             "are kept. The videos are read from the paths metadata.json records; "
             "--video/--videos/--video-dir give them where they moved (matched by file name)"
    )
    flags_group.add_argument(
        "--stage2-splits-only",
        action="store_true",
        help="Make only the Stage 2 sequences and splits of the existing character --name "
             "again (stage2/), from its audio and its Stage 1 splits; nothing else is touched"
    )

    # Audio-video offset
    sync_group = parser.add_argument_group(
        "Audio-video offset",
        "Each video's offset is measured with SyncNet unless stated here. Frames, with "
        "SyncNet's sign: negative when the audio is late (the AD-NeRF Obama clip is -6). "
        "A stated offset is recorded as manual; 0 keeps the audio as it is, deliberately."
    )
    sync_group.add_argument(
        "--av-offset",
        type=int,
        metavar="FRAMES",
        help="The offset of every video not named by --av-offset-video"
    )
    sync_group.add_argument(
        "--av-offset-video",
        action="append",
        metavar="VIDEO=FRAMES",
        help="The offset of one video, named by its file name or path (repeatable)"
    )
    sync_group.add_argument(
        "--av-offsets-dir",
        type=Path,
        metavar="DIR",
        help="Offsets measured beforehand by measure_av_offsets, one <stem>.json per video; "
             "recorded as measured, with SyncNet's statistics. Videos without a record are measured"
    )
    flags_group.add_argument(
        "--debug",
        action="store_true",
        help="Save debug data (sequences_debug.json) for viewer scripts"
    )
    flags_group.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    
    # Find videos
    videos = find_videos(
        video_path=args.video,
        video_paths=args.videos,
        video_dir=args.video_dir,
    )
    
    if not videos and not (args.validate_only or args.audio_only or args.stage2_splits_only):
        console.print("[red]No videos found! Specify --video, --videos, or --video-dir[/red]")
        parser.print_help()
        sys.exit(1)
    if args.audio_only and (args.clean or args.validate_only or args.skip_audio):
        raise SystemExit("--audio-only re-does the audio of a prepared character: not with --clean, --validate-only or --skip-audio")
    if args.stage2_splits_only:
        clashes = [flag for flag, given in (
            ("--clean", args.clean), ("--validate-only", args.validate_only), ("--audio-only", args.audio_only),
            ("--same-frames-as", args.same_frames_as is not None), ("--video/--videos/--video-dir", bool(videos)),
        ) if given]
        if clashes:
            raise SystemExit(f"--stage2-splits-only touches only stage2/ of a prepared character: not with {', '.join(clashes)}")
    same_frames = args.same_frames_as
    if same_frames is not None:
        clashes = [flag for flag, given in (
            ("--validate-only", args.validate_only), ("--audio-only", args.audio_only),
            ("--max-frames", args.max_frames is not None), ("--skip-splits", args.skip_splits),
            ("--skip-references", args.skip_references), ("--av-offset", args.av_offset is not None),
            ("--av-offset-video", bool(args.av_offset_video)), ("--av-offsets-dir", args.av_offsets_dir is not None),
        ) if given]
        if clashes:
            raise SystemExit(f"--same-frames-as takes the frames, offsets and reference pool of {same_frames}: "
                             f"not with {', '.join(clashes)}")
        if Path(args.output_dir).resolve() / args.name == Path(same_frames).resolve():
            raise SystemExit(f"--same-frames-as {same_frames} is the character being prepared: give another --name")

    # Create pipeline
    crop = pipeline_crop(args)
    pipeline = CharacterDataPipeline(
        character_name=args.name,
        output_dir=args.output_dir,
        face_size=crop.face_size,
        mel_n_mels=args.mel_n_mels,
        target_fps=args.target_fps,
        face_alignment=crop.face_alignment,
        placement=crop.placement,
    )
    
    if args.stage2_splits_only:
        train, val, test = pipeline.create_stage2_splits(debug=args.debug)
        console.print(f"[green]Stage 2 splits: train={len(train)}, val={len(val)}, test={len(test)} sequences[/green]")
        sys.exit(0)

    # Validate only mode
    if args.validate_only:
        console.print(f"\n[bold]Validating existing data for '{args.name}'...[/bold]\n")
        validation = pipeline.validate_output()
        display_validation(validation)
        sys.exit(0 if validation["valid"] else 1)

    if args.audio_only:
        run_audio_only(pipeline, args, videos)
        validation = pipeline.validate_output()
        display_validation(validation)
        sys.exit(0 if validation["valid"] else 1)

    # Every video's audio-video offset before anything is cleared or extracted: a
    # measurement that cannot be trusted stops the run here
    offsets: Dict[str, AvOffset] = {}
    kept_frames: Dict[str, np.ndarray] = {}
    if same_frames is not None:
        plan = same_frames_plan(videos, same_frames, args.target_fps, not args.skip_audio)
        kept_frames = {video: kept for video, (kept, _) in plan.items()}
        if not args.skip_audio:
            offsets = {video: offset for video, (_, offset) in plan.items()}
        console.print(f"  The frames of {same_frames}: {sum(len(k) for k in kept_frames.values())} frames")
    if not args.skip_audio:
        if same_frames is None:
            offsets = known_offsets(
                [str(v) for v in videos], args.av_offset, _parse_video_offsets(args.av_offset_video), args.av_offsets_dir,
            )
        for video in videos:
            if str(video) not in offsets:
                offsets[str(video)] = pipeline.measure_av_offset(str(video))
            console.print(f"  {video.name}: audio-video offset {offsets[str(video)].describe()}")

    # Clear existing data if --clean flag is set
    if args.clean:
        console.print("[yellow]Clearing existing data (--clean flag)[/yellow]")
        pipeline.clear_data()
    
    # Display configuration
    console.print(f"\n[bold]Character Data Preparation Pipeline[/bold]")
    console.print(f"  Character: [cyan]{args.name}[/cyan]")
    console.print(f"  Output: [cyan]{pipeline.output_dir}[/cyan]")
    console.print(f"  Videos: [cyan]{len(videos)}[/cyan]")
    console.print(f"  Face size: [cyan]{crop.face_size}x{crop.face_size}[/cyan]")
    console.print(f"  Target FPS: [cyan]{args.target_fps}[/cyan]")
    console.print(f"  Face alignment: [cyan]{crop.face_alignment}[/cyan], placement {crop.placement.describe()}")
    console.print()
    
    # Process videos
    console.print("[bold]Processing videos...[/bold]\n")
    stats_dict: Dict[str, ProcessingStats] = {}
    
    # A video that fails (no face model, unreadable audio, ...) stops the run: a character
    # missing part of its data would only fail validation at the end, or training later.
    for video in videos:
        console.print(f"[bold blue]Processing: {video.name}[/bold blue]")
        stats = pipeline.process_video(
            str(video),
            max_frames=args.max_frames,
            skip_audio=args.skip_audio,
            av_offset=offsets.get(str(video)),
            kept_frames=kept_frames.get(str(video)),
        )
        stats_dict[str(video)] = stats
    
    if stats_dict:
        display_results(stats_dict)
    
    # Create splits
    if not args.skip_splits:
        console.print(f"\n[bold]Creating train/val/test splits...[/bold]")
        try:
            # Stage 1 splits (random, for Visual Editor)
            train, val, test = pipeline.create_train_val_split(
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
            )
            console.print(f"[green]Stage 1 splits: train={len(train)}, val={len(val)}, test={len(test)}[/green]")
            
            # Stage 2 splits (temporal, for Audio-to-Lips)
            train2, val2, test2 = pipeline.create_stage2_splits(debug=args.debug)
            console.print(f"[green]Stage 2 splits: train={len(train2)}, val={len(val2)}, test={len(test2)}[/green]")
        except Exception as e:
            console.print(f"[red]Error creating splits: {e}[/red]")
            if args.verbose:
                console.print_exception()
    
    # Select reference pool (from the Stage 1 training split)
    if same_frames is not None:
        refs = pipeline.use_reference_pool(reference_pool_indices(same_frames))
        console.print(f"[green]Reference pool of {same_frames}: {len(refs)} frames[/green]")
    elif not args.skip_references:
        console.print(f"\n[bold]Selecting reference pool ({args.n_references} frames)...[/bold]")
        try:
            refs = pipeline.select_reference_pool(
                n_references=args.n_references,
                method=args.reference_method,
            )
            console.print(f"[green]Selected {len(refs)} reference frames[/green]")
        except Exception as e:
            console.print(f"[red]Error selecting references: {e}[/red]")

    # Save metadata
    console.print(f"\n[bold]Saving metadata...[/bold]")
    try:
        pipeline.save_metadata()
        console.print(f"[green]Metadata saved to {pipeline.output_dir / 'metadata.json'}[/green]")
    except Exception as e:
        console.print(f"[red]Error saving metadata: {e}[/red]")
    
    # Final validation
    console.print(f"\n[bold]Validating output...[/bold]")
    validation = pipeline.validate_output()
    display_validation(validation)

    same = True
    if same_frames is not None:
        differences = preparation_differences(pipeline.output_dir, same_frames)
        same = not differences
        if same:
            console.print(f"[green]The frames, Stage 1 splits and reference pool are {same_frames}'s[/green]")
        for difference in differences:
            console.print(f"[red]Not as in {same_frames}: {difference}[/red]")

    # Summary
    console.print(f"\n[bold green]Done![/bold green]")
    console.print(f"Output directory: [cyan]{pipeline.output_dir}[/cyan]")

    sys.exit(0 if validation["valid"] and same else 1)


if __name__ == "__main__":
    main()
