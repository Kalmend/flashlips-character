"""
Character data preparation pipeline for character-specific lip-sync.

Processes character video footage into training-ready format.

Usage:
    from flash_lips.scripts.data.character_data_pipeline import CharacterDataPipeline
    
    pipeline = CharacterDataPipeline(character_name="my_character")
    pipeline.process_video("path/to/video.mp4")
    pipeline.create_train_val_split()
    pipeline.select_reference_pool()  # from the training split
"""

import io
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).parents[2]  # flash_lips/
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from ..data.character_metadata import SourceVideo, character_frame_rate, frame_videos, source_videos
from ..data.config import CONFIG, FACE_ALIGNMENT_FIVE_POINTS, FILES
from ..data.crop import Crop, Placement, character_crop
from ..data.editor_mask_files import read_frame_list
from ..models.config import AUDIO_PREDICTOR_CONFIG
from .av_offset import AvOffset, audio_windows, frames_without_audio_error, measure_av_offset
from .face_extraction import FaceExtractor
from .audio_features import MelExtractor, load_audio
from .reference_selection import select_diverse_references

logger = logging.getLogger(__name__)


def _audio_failure(video_path: Path, error: object) -> RuntimeError:
    """The error raised when a video's audio cannot be read: a character needs its audio."""
    return RuntimeError(
        f"Audio extraction failed for {video_path}: {error}. Without it the character has no "
        "mel spectrograms and no Stage 2 waveform. Check that the file has an audio track "
        "(ffprobe, or av.open(path).streams.audio in Python) and that PyAV is installed "
        "(pip install -r requirements.txt), then run prepare_character again with --clean."
    )


def segment_split(
    video_frames: Sequence[int],
    segment_frames: int,
    gap_frames: int,
    val_ratio: float,
    test_ratio: float,
    random_seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Split a character's frames into (train, val, test) by segments of consecutive frames.

    video_frames holds each video's frame count, in frame order: video k has the frames
    that follow those of videos 0..k-1. Each video is cut into segments of
    segment_frames (its last may be shorter), so no segment spans two videos. A seeded
    draw gives round(ratio * n_segments) whole segments, at least one, to val and to
    test. The rest is training, minus every frame closer than gap_frames to a val or
    test frame of the same video: those frames belong to no split.

    Raises:
        ValueError: too few frames for at least one training segment besides val and test.
    """
    if segment_frames < 1 or gap_frames < 0:
        raise ValueError(f"segment_frames must be >= 1 and gap_frames >= 0, got {segment_frames}, {gap_frames}")
    video_frames = [int(n) for n in video_frames]
    n_frames = sum(video_frames)
    video_of_frame = np.repeat(np.arange(len(video_frames)), video_frames)
    first_of_video = np.concatenate([[0], np.cumsum(video_frames)[:-1]]).astype(int)
    # Segment number of every frame, counted over the videos one after another
    segments_per_video = [-(-n // segment_frames) for n in video_frames]
    first_segment = np.concatenate([[0], np.cumsum(segments_per_video)[:-1]]).astype(int)
    frames = np.arange(n_frames)
    segment_of_frame = (
        first_segment[video_of_frame] + (frames - first_of_video[video_of_frame]) // segment_frames
    )
    n_segments = sum(segments_per_video)
    n_val = max(1, round(val_ratio * n_segments)) if val_ratio > 0 else 0
    n_test = max(1, round(test_ratio * n_segments)) if test_ratio > 0 else 0
    if n_val + n_test >= n_segments:
        raise ValueError(
            f"{n_frames} frames make {n_segments} segments of {segment_frames}: too few for "
            f"{n_val} val and {n_test} test segments and a training segment"
        )
    order = np.random.default_rng(random_seed).permutation(n_segments)
    val = np.isin(segment_of_frame, order[:n_val])
    test = np.isin(segment_of_frame, order[n_val:n_val + n_test])
    # Distance of every frame to the nearest val or test frame of its own video
    train = np.ones(n_frames, dtype=bool)
    for video in range(len(video_frames)):
        in_video = frames[video_of_frame == video]
        held_out = in_video[(val | test)[in_video]]
        if len(held_out):
            pos = np.searchsorted(held_out, in_video)
            before = held_out[np.maximum(pos - 1, 0)]
            after = held_out[np.minimum(pos, len(held_out) - 1)]
            distance = np.minimum(np.abs(in_video - before), np.abs(after - in_video))
            train[in_video] = distance >= max(gap_frames, 1)
    return (
        np.flatnonzero(train).tolist(),
        np.flatnonzero(val).tolist(),
        np.flatnonzero(test).tolist(),
    )


def append_rows(path: Path, rows: np.ndarray) -> None:
    """Append rows to the array of an .npy file along its first axis, in place: the rows are
    written after the file's and the header's first dimension grown, so appending a video
    costs the video's rows, not the character's (numpy writes its headers with room for the
    first dimension to grow). A header without that room is written again with the whole
    array. A missing file is saved with the rows.

    Raises:
        ValueError: the rows are of another dtype or other trailing dimensions than the
            file's, the file's array is in Fortran order, or the file is not as long as its
            header says.
    """
    path, rows = Path(path), np.asarray(rows)
    if not path.exists():
        np.save(path, rows)
        return
    fmt = np.lib.format
    with open(path, "r+b") as f:
        version = fmt.read_magic(f)
        read_header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
        shape, fortran_order, dtype = read_header(f)
        data_start = f.tell()
        if fortran_order or dtype != rows.dtype or tuple(shape[1:]) != rows.shape[1:]:
            raise ValueError(
                f"{path} holds a {dtype} array of shape {shape}{' in Fortran order' if fortran_order else ''}: "
                f"rows of {rows.dtype} and shape {rows.shape} cannot be appended"
            )
        expected = data_start + int(np.prod(shape)) * dtype.itemsize
        if os.path.getsize(path) != expected:
            raise ValueError(f"{path} is {os.path.getsize(path)} bytes, its header says {expected}")
        header = io.BytesIO()
        write_header = fmt.write_array_header_1_0 if version == (1, 0) else fmt.write_array_header_2_0
        write_header(header, {"descr": fmt.dtype_to_descr(dtype), "fortran_order": False,
                              "shape": (shape[0] + len(rows), *shape[1:])})
        if len(header.getvalue()) == data_start:
            f.seek(0, os.SEEK_END)
            f.write(np.ascontiguousarray(rows).tobytes())
            f.seek(0)
            f.write(header.getvalue())
            return
    np.save(path, np.concatenate([np.load(path), rows], axis=0))


def video_split(
    video_frames: Sequence[int],
    val_videos: Sequence[int],
    test_videos: Sequence[int],
    excluded: Sequence[int] = (),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a character's frames into (train, val, test) by whole videos: every frame of the
    val videos is val, of the test videos test, of the others training, less the excluded
    frames, which belong to no split. No frame of a held-out video is next to a training
    frame of its video, so no gap is left out (segment_split's).

    Args:
        video_frames: each video's frame count, in frame order (segment_split's).
        val_videos, test_videos: the numbers of the held-out videos.
        excluded: frames left out of every split.

    Returns:
        (train, val, test), each (K,) int64 ascending.

    Raises:
        ValueError: a video number out of range or in both held-out sets, or no training
            frame left.
    """
    n_videos = len(video_frames)
    val_videos, test_videos = np.asarray(val_videos, dtype=np.int64), np.asarray(test_videos, dtype=np.int64)
    held_out = np.concatenate([val_videos, test_videos])
    if len(held_out) and (held_out.min() < 0 or held_out.max() >= n_videos):
        raise ValueError(f"The character has videos 0-{n_videos - 1}; held out: {sorted(held_out.tolist())}")
    both = np.intersect1d(val_videos, test_videos)
    if len(both):
        raise ValueError(f"Videos {both.tolist()} are both val and test")
    videos = np.repeat(np.arange(n_videos), [int(n) for n in video_frames])
    kept = ~np.isin(np.arange(len(videos)), np.asarray(excluded, dtype=np.int64))
    val = kept & np.isin(videos, val_videos)
    test = kept & np.isin(videos, test_videos)
    train = kept & ~np.isin(videos, held_out)
    if not train.any():
        raise ValueError("No training frame is left")
    return np.flatnonzero(train), np.flatnonzero(val), np.flatnonzero(test)


def reference_candidates(
    videos: np.ndarray,
    train: Sequence[int],
    held_out: Sequence[int],
) -> Dict[int, np.ndarray]:
    """The frames each source video takes its Stage 1 references from
    (CharacterDataPipeline.select_reference_pool), by the video's number: its training
    frames, in the training split's order; for a video held out whole (none of its frames
    trains: a split by whole videos, tools/address_splits.py), its held-out frames,
    ascending, since a frame's reference comes from its own video. A video with neither is
    left out.

    Args:
        videos:   (N,) each frame's video (character_metadata.frame_videos).
        train:    the training split's frames.
        held_out: the val and test splits' frames.
    """
    train = np.asarray(train, dtype=np.int64)
    held_out = np.sort(np.asarray(held_out, dtype=np.int64))
    train_videos, held_out_videos = videos[train], videos[held_out]
    candidates = {}
    for video in range(int(videos.max()) + 1 if len(videos) else 0):
        own = train[train_videos == video]
        if not len(own):
            own = held_out[held_out_videos == video]
        if len(own):
            candidates[video] = own
    return candidates


def held_out_frames(character_dir: Path) -> np.ndarray:
    """The frames of a character's Stage 1 val and test splits (those of the two files that
    exist)."""
    splits_dir = Path(character_dir) / FILES.STAGE1_DIR / FILES.SPLITS_DIR
    paths = [splits_dir / name for name in (FILES.VAL_SPLIT, FILES.TEST_SPLIT)]
    return np.concatenate([np.zeros(0, dtype=np.int64)] + [read_frame_list(p) for p in paths if p.exists()])


def select_reference_pool(
    character_dir: Path,
    n_references: int = CONFIG.DEFAULT_N_REFERENCES,
    method: str = CONFIG.DEFAULT_REFERENCE_METHOD,
) -> List[int]:
    """
    Select diverse reference frames for Stage 1 conditioning, n_references of each source
    video (all its candidates when it has fewer), video after video, and write them
    (write_reference_pool): a frame takes its reference from its own video
    (VisualEditorDataset). A video's candidates are its training frames
    (create_train_val_split first), so that no validation or test frame of a video that
    trains is ever a reference; a video held out whole takes them from its own val and
    test frames (reference_candidates), and the dataset draws none closer to its frame than
    the split gap. With one video, the pool is the selection among the training frames.

    Args:
        n_references: Number of reference frames to select of each video
        method: Selection method ("kmeans", "furthest_point", "stratified")

    Returns:
        List of selected frame indices

    Raises:
        FileNotFoundError: no landmarks, no training split, or no metadata.json.
    """
    character_dir = Path(character_dir)
    landmarks_path = character_dir / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE
    if not landmarks_path.exists():
        raise FileNotFoundError("No landmarks found. Process videos first.")
    train_path = character_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR / FILES.TRAIN_SPLIT
    if not train_path.exists():
        raise FileNotFoundError(
            f"Training split not found: {train_path}. The reference pool comes from the "
            "training split: run create_train_val_split() before select_reference_pool()."
        )
    candidates = reference_candidates(
        frame_videos(character_dir), read_frame_list(train_path), held_out_frames(character_dir))
    landmarks = np.load(landmarks_path, mmap_mode="r")
    logger.info(
        f"Selecting {n_references} references of each of {len(candidates)} videos among "
        f"{sum(len(c) for c in candidates.values())} frames (of {len(landmarks)})"
    )

    reference_indices = []
    for frames in tqdm(candidates.values(), desc="Reference pool", unit="video", disable=len(candidates) == 1):
        reference_indices += frames[select_diverse_references(
            np.asarray(landmarks[frames]),
            n_references=min(n_references, len(frames)),
            method=method,
        )].tolist()

    logger.info(f"Selected {len(reference_indices)} reference frames")
    write_reference_pool(character_dir, reference_indices)
    return reference_indices


def write_reference_pool(character_dir: Path, reference_indices: Sequence[int]) -> None:
    """Copy the reference frames to reference_pool/ and write their numbers, replacing an
    earlier pool."""
    character_dir = Path(character_dir)
    frames_dir = character_dir / FILES.FRAMES_DIR
    reference_dir = character_dir / FILES.STAGE1_DIR / FILES.REFERENCE_DIR
    reference_dir.mkdir(parents=True, exist_ok=True)
    for old in reference_dir.glob("ref_*.png"):
        old.unlink()
    for i, frame_idx in enumerate(reference_indices):
        src_path = frames_dir / FILES.FRAME_PATTERN.format(frame_idx)
        if src_path.exists():
            dst_path = reference_dir / FILES.REFERENCE_PATTERN.format(i)
            shutil.copy(src_path, dst_path)

    # Save reference indices
    ref_indices_path = reference_dir / FILES.REFERENCE_INDICES_FILE
    with open(ref_indices_path, 'w') as f:
        for idx in reference_indices:
            f.write(f"{idx}\n")


@dataclass
class ProcessingStats:
    """Statistics from video processing."""
    total_frames: int = 0
    processed_frames: int = 0
    failed_frames: int = 0
    success_rate: float = 0.0
    processing_time_seconds: float = 0.0
    video_duration_seconds: float = 0.0
    original_fps: float = 0.0
    effective_fps: float = 0.0
    frame_skip: int = 0
    # The video's frames are frame files first_frame .. first_frame + processed_frames - 1;
    # a frame's source index is its index among the video's kept frames + source_index_offset
    first_frame: int = 0
    source_index_offset: int = 0
    # The audio-video offset in frames (SyncNet's sign: negative when the audio is late),
    # how it was found ("syncnet" or "manual"), SyncNet's window statistics, and the
    # frames whose shifted audio window falls outside the track; None without audio
    av_offset_frames: Optional[int] = None
    av_offset_method: Optional[str] = None
    av_sync: Optional[dict] = None
    frames_without_audio: Optional[int] = None


@dataclass
class CharacterMetadata:
    """Metadata for a processed character dataset."""
    character_name: str
    created_at: str
    updated_at: str
    n_frames: int
    n_reference_frames: int
    video_sources: List[str]
    total_duration_seconds: float
    face_size: int
    mel_n_mels: int
    target_fps: float
    processing_stats: Dict
    face_alignment: str  # what the crops' transforms are fitted on (data/config.py, FACE_ALIGNMENTS)
    crop: Dict  # the crop the frames were cut with (data/crop.py, Crop.as_record)
    train_frames: int = 0
    val_frames: int = 0
    test_frames: int = 0


@dataclass
class _VideoFaces:
    """The faces found in one video's kept frames (_extract_faces_from_video), one entry per
    frame written, in frame order; the failed frames by their index in the video."""
    landmarks: List[np.ndarray] = field(default_factory=list)
    confidences: List[float] = field(default_factory=list)
    transforms: List[np.ndarray] = field(default_factory=list)
    keypoints: List[np.ndarray] = field(default_factory=list)
    source_indices: List[int] = field(default_factory=list)
    failed_indices: List[int] = field(default_factory=list)

    @property
    def processed(self) -> int:
        return len(self.source_indices)

    @property
    def failed(self) -> int:
        return len(self.failed_indices)


def recorded_crop(character_dir: Path) -> Optional[Crop]:
    """The crop a prepared character's frames were cut with (data/crop.py, character_crop),
    None when it has no metadata.json."""
    if not (Path(character_dir) / FILES.METADATA_FILE).exists():
        return None
    return character_crop(character_dir)


def recorded_face_alignment(character_dir: Path) -> Optional[str]:
    """The face alignment a prepared character's crops were cut with, None when it has no
    metadata.json. A metadata.json without face_alignment was written by a pipeline that
    knew only the five-point fit."""
    metadata_path = Path(character_dir) / FILES.METADATA_FILE
    if not metadata_path.exists():
        return None
    return json.loads(metadata_path.read_text(encoding="utf-8")).get("face_alignment", FACE_ALIGNMENT_FIVE_POINTS)


@dataclass(frozen=True)
class RecordedVideo:
    """One source video of a prepared character: where its frames are (video), the index
    among the video's kept frames of each of its frames (kept_frames), and its audio-video
    offset as recorded, None when none is."""
    video: SourceVideo
    kept_frames: np.ndarray
    av_offset: Optional[AvOffset]


def recorded_videos(character_dir: Path) -> List[RecordedVideo]:
    """The source videos of a prepared character, in frame order, with the frames it kept
    of each and their recorded offsets: what preparing the same frames again needs
    (prepare_character --same-frames-as).

    Raises:
        FileNotFoundError: no metadata.json or no source indices.
        ValueError: the source indices do not match the videos metadata.json records.
    """
    character_dir = Path(character_dir)
    videos = source_videos(character_dir)
    path = character_dir / FILES.LANDMARKS_DIR / FILES.SOURCE_INDICES_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: {character_dir} is not a prepared character")
    source_indices = np.load(path)
    if len(source_indices) != sum(v.n_frames for v in videos):
        raise ValueError(
            f"{path} has {len(source_indices)} frames; {FILES.METADATA_FILE} records "
            f"{sum(v.n_frames for v in videos)}"
        )
    stats = json.loads((character_dir / FILES.METADATA_FILE).read_text(encoding="utf-8"))["processing_stats"]
    recorded = []
    for video in videos:
        offset = None
        if video.av_offset_frames is not None:
            offset = AvOffset(video.av_offset_frames, video.av_offset_method, stats[video.path].get("av_sync"))
        kept = source_indices[video.first_frame:video.first_frame + video.n_frames] - video.source_index_offset
        recorded.append(RecordedVideo(video=video, kept_frames=kept.astype(np.int64), av_offset=offset))
    return recorded


def reference_pool_indices(character_dir: Path) -> List[int]:
    """The frame numbers of a prepared character's Stage 1 reference pool.

    Raises:
        FileNotFoundError: the character has no reference pool.
    """
    path = Path(character_dir) / FILES.STAGE1_DIR / FILES.REFERENCE_DIR / FILES.REFERENCE_INDICES_FILE
    if not path.exists():
        raise FileNotFoundError(f"No reference pool at {path}: select it first (prepare_character)")
    return [int(line) for line in path.read_text().split()]


def preparation_differences(prepared: Path, reference: Path) -> List[str]:
    """How two preparations of the same videos differ in what Stage 1 reads besides the
    pixels: the frames (frame files and source indices), the Stage 1 splits and the
    reference pool. Empty when they are the same.

    Raises:
        FileNotFoundError: either lacks its source indices, a split or its reference pool.
    """
    prepared, reference = Path(prepared), Path(reference)
    differences = []
    stems = {}
    for name, directory in (("prepared", prepared), ("reference", reference)):
        stems[name] = sorted(int(p.stem) for p in (directory / FILES.FRAMES_DIR).glob("*.png"))
    if stems["prepared"] != stems["reference"]:
        differences.append(f"frames: {len(stems['prepared'])} frame files against {len(stems['reference'])}, "
                           f"or other numbers")

    def load(directory: Path, *parts: str) -> Path:
        path = directory.joinpath(*parts)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found")
        return path

    a = np.load(load(prepared, FILES.LANDMARKS_DIR, FILES.SOURCE_INDICES_FILE))
    b = np.load(load(reference, FILES.LANDMARKS_DIR, FILES.SOURCE_INDICES_FILE))
    if not np.array_equal(a, b):
        differ = "lengths differ" if len(a) != len(b) else f"first at frame {int(np.flatnonzero(a != b)[0])}"
        differences.append(f"{FILES.SOURCE_INDICES_FILE}: {len(a)} against {len(b)} frames, {differ}")
    for split in (FILES.TRAIN_SPLIT, FILES.VAL_SPLIT, FILES.TEST_SPLIT):
        parts = (FILES.STAGE1_DIR, FILES.SPLITS_DIR, split)
        ours = [int(line) for line in load(prepared, *parts).read_text().split()]
        theirs = [int(line) for line in load(reference, *parts).read_text().split()]
        if ours != theirs:
            differences.append(f"split {split}: {len(ours)} frames against {len(theirs)}, or other frames")
    if reference_pool_indices(prepared) != reference_pool_indices(reference):
        differences.append(f"reference pool: {FILES.REFERENCE_INDICES_FILE} differs")
    return differences


class CharacterDataPipeline:
    """Process character videos into training-ready format.
    
    Creates the following output structure:
    
    data/characters/{character_name}/
    ├── metadata.json              # Character info, video sources, statistics
    ├── frames/                    # Extracted face crops (256x256) [shared]
    │   ├── 000000.png
    │   └── ...
    ├── audio/                     # Audio features [shared]
    │   ├── mel_spectrograms.npy   # (N_frames, 80) mel features
    │   ├── waveform_16khz.npy     # (N_frames, 640) each frame's audio, Stage 2's input
    │   └── has_audio.npy          # (N_frames,) the frame's audio window lies inside its track
    ├── landmarks/                 # Facial landmarks [shared]
    │   ├── landmarks.npy          # (N_frames, 106, 2) facial landmarks (InsightFace 106-point)
    │   ├── confidences.npy        # (N_frames,) detection confidences
    │   ├── source_indices.npy     # (N_frames,) maps output→source video frame
    │   ├── transforms.npy         # (N_frames, 2, 3) source frame pixels → crop pixels
    │   └── keypoints.npy          # (N_frames, 5, 2) InsightFace's five points, source frame pixels
    ├── stage1/                    # Stage 1 specific outputs
    │   ├── reference_pool/        # Diverse reference images for Visual Editor
    │   │   ├── ref_000.png
    │   │   └── ...
    │   └── splits/
    │       ├── train.txt          # Frame indices for training
    │       ├── val.txt            # Frame indices for validation
    │       └── test.txt           # Frame indices for testing
    └── stage2/                    # Stage 2 specific outputs (created on-demand)
        ├── audio_quality.npy      # (N_frames,) audio presence flags
        ├── sequences.json         # Temporal sequence metadata
        └── splits/                # Stage 2 temporal splits
            ├── train.txt
            ├── val.txt
            └── test.txt
    
    The source_indices.npy file enables correct audio alignment when face detection
    fails for some frames. Each entry is the index of the output frame's frame among the
    frames kept from its source video (at the target rate), plus its video's
    source_index_offset, so a gap in the indices is a gap in time. Each video's indices
    start VIDEO_SOURCE_INDEX_GAP + 1 after the previous video's last, so frames of two
    videos are never consecutive.

    Every frame is at the target rate: a source must run at a whole multiple of it
    (25 or 50 fps for 25), and its frames are kept one in frame_skip. Each video's
    original_fps, effective_fps and frame_skip, where its frames are (first_frame,
    source_index_offset) and its audio-video offset are recorded in metadata.json as soon
    as the video is processed (data/character_metadata.py).

    A frame's audio is its video's audio at the frame's time, moved by the video's
    audio-video offset (preprocessing/av_offset.py): measured with SyncNet before the
    faces are extracted, or stated by the caller.

    Each crop is cut by a similarity transform fitted as the face alignment says
    (FaceExtractor); the transform and the five detector points are saved beside the
    landmarks, and the alignment in metadata.json.
    """
    
    def __init__(
        self,
        character_name: str,
        output_dir: str = str(_ROOT / "data/characters"),
        face_size: int = CONFIG.DEFAULT_FACE_SIZE,
        mel_n_mels: int = CONFIG.DEFAULT_N_MELS,
        target_fps: float = CONFIG.DEFAULT_TARGET_FPS,
        mel_sample_rate: int = CONFIG.DEFAULT_SAMPLE_RATE,
        face_alignment: str = CONFIG.DEFAULT_FACE_ALIGNMENT,
        placement: Placement = Placement(),
    ):
        """
        Initialize character data pipeline.

        Args:
            character_name: Name of the character (used for directory naming)
            output_dir: Base directory for character data
            face_size: Size of extracted face crops (square)
            mel_n_mels: Number of mel frequency bins
            target_fps: Target frames per second for processing
            mel_sample_rate: Audio sample rate for mel extraction
            face_alignment: what each crop's transform is fitted on (FaceExtractor's
                alignment, one of data/config.py's FACE_ALIGNMENTS); recorded in
                metadata.json. Every video of a character is cut with the same one.
            placement: the scale and offset applied to the alignment's template
                (data/crop.py). The crop (alignment, placed template, placement, size) is
                recorded in metadata.json; every video of a character is cut with the same one.

        Raises:
            ValueError: an unknown face alignment.
        """
        self.character_name = character_name
        self.output_dir = Path(output_dir) / character_name
        self.face_size = face_size
        self.mel_n_mels = mel_n_mels
        self.target_fps = target_fps
        self.face_alignment = face_alignment

        # Initialize extractors
        self.face_extractor = FaceExtractor(target_size=face_size, alignment=face_alignment, placement=placement)
        self.crop = self.face_extractor.crop
        self.mel_extractor = MelExtractor(
            n_mels=mel_n_mels, 
            sample_rate=mel_sample_rate
        )
        
        # Internal state; frames already on disk (an earlier run) are kept and appended to
        self._frame_count = self._frames_on_disk()
        self._video_sources: List[str] = []
        self._processing_stats: Dict = {}
        
        # Create output directories
        self._setup_directories()
        
        logger.info(f"CharacterDataPipeline initialized for '{character_name}'")
        logger.info(f"Output directory: {self.output_dir}")
    
    def _frames_on_disk(self) -> int:
        """Frames already prepared: the rows of the landmarks file."""
        path = self.output_dir / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE
        return len(np.load(path, mmap_mode="r")) if path.exists() else 0

    def _setup_directories(self):
        """Create output directory structure."""
        # Shared directories (used by both Stage 1 and Stage 2)
        self.frames_dir = self.output_dir / FILES.FRAMES_DIR
        self.audio_dir = self.output_dir / FILES.AUDIO_DIR
        self.landmarks_dir = self.output_dir / FILES.LANDMARKS_DIR
        
        # Stage 1 specific directories
        self.stage1_dir = self.output_dir / FILES.STAGE1_DIR
        self.reference_dir = self.stage1_dir / FILES.REFERENCE_DIR
        self.splits_dir = self.stage1_dir / FILES.SPLITS_DIR
        
        for dir_path in [
            self.output_dir,
            self.frames_dir,
            self.audio_dir,
            self.landmarks_dir,
            self.stage1_dir,
            self.reference_dir,
            self.splits_dir,
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def clear_data(self):
        """Clear all existing data for this character.
        
        Use this before re-processing to avoid data duplication.
        """
        import shutil
        
        # Clear frames
        if self.frames_dir.exists():
            shutil.rmtree(self.frames_dir)
            self.frames_dir.mkdir(parents=True, exist_ok=True)
        
        # Clear audio
        if self.audio_dir.exists():
            shutil.rmtree(self.audio_dir)
            self.audio_dir.mkdir(parents=True, exist_ok=True)
        
        # Clear landmarks
        if self.landmarks_dir.exists():
            shutil.rmtree(self.landmarks_dir)
            self.landmarks_dir.mkdir(parents=True, exist_ok=True)
        
        # Clear reference pool
        if self.reference_dir.exists():
            shutil.rmtree(self.reference_dir)
            self.reference_dir.mkdir(parents=True, exist_ok=True)
        
        # Clear splits
        if self.splits_dir.exists():
            shutil.rmtree(self.splits_dir)
            self.splits_dir.mkdir(parents=True, exist_ok=True)
        
        # Clear metadata
        metadata_path = self.output_dir / FILES.METADATA_FILE
        if metadata_path.exists():
            metadata_path.unlink()
        
        # Reset internal state
        self._frame_count = 0
        self._video_sources = []
        self._processing_stats = {}
        
        logger.info(f"Cleared all data for character '{self.character_name}'")
    
    def process_video(
        self,
        video_path: str,
        max_frames: Optional[int] = None,
        skip_audio: bool = False,
        av_offset: Optional[AvOffset] = None,
        kept_frames: Optional[Sequence[int]] = None,
    ) -> ProcessingStats:
        """
        Process a single video into training data.

        Args:
            video_path: Path to video file
            max_frames: Maximum frames to process (None = all)
            skip_audio: Skip audio extraction (useful for debugging)
            av_offset: The video's audio-video offset; None measures it with SyncNet
                (measure_av_offset) before the faces are extracted. AvOffset.manual(0)
                states deliberately that the audio stays as it is.
            kept_frames: the frames to cut, by their index among the video's kept frames
                (at the target rate), as another preparation of the video kept them
                (recorded_videos); None cuts every frame with a face. Each of them is cut
                whatever its detection confidence, and one without a face is an error.

        Returns:
            ProcessingStats with processing information

        Raises:
            ValueError: the video is already part of the character, the character's other
                videos were cut with another face alignment or before transforms were
                saved, its rate is not a whole multiple of target_fps, its offset cannot be
                trusted (av_offset.AvOffsetUntrusted), kept_frames comes with max_frames,
                or a frame of kept_frames has no face or is beyond the video's end.
            RuntimeError: its audio cannot be read.
        """
        start_time = time.time()

        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        if str(video_path) in self._recorded_videos():
            raise ValueError(
                f"{video_path} is already part of '{self.character_name}'. To prepare it again, "
                "start from an empty character (prepare_character --clean)."
            )
        if kept_frames is not None and max_frames is not None:
            raise ValueError("kept_frames names the frames to cut: not with max_frames")
        self._check_appendable()

        logger.info(f"Processing video: {video_path}")
        # The offset first: an untrusted measurement stops the run before the faces are extracted
        if not skip_audio and av_offset is None:
            av_offset = self.measure_av_offset(video_path)
        
        # Open video and get properties
        cap, video_info = self._open_video(video_path)
        first_frame = self._frame_count
        
        try:
            faces = self._extract_faces_from_video(cap, video_info, max_frames, kept_frames)
            processed_count, failed_count = faces.processed, faces.failed
            source_indices = faces.source_indices

            # Save landmarks, confidences, source frame indices, transforms and five points
            source_index_offset = self._save_landmarks(faces)

            # Log failed frames
            if faces.failed_indices:
                logger.warning(f"Failed to extract faces from {faces.failed} frames")
                if faces.failed <= 20:
                    logger.warning(f"Failed frame indices: {faces.failed_indices}")
        finally:
            cap.release()
        
        # Extract audio features at each frame's own time, moved by the video's offset
        frames_without_audio = None
        if not skip_audio and processed_count > 0:
            frames_without_audio = self._extract_and_save_audio(
                video_path, video_info['effective_fps'], source_indices, av_offset.frames,
            )
        
        # Update internal state
        self._frame_count += processed_count
        self._video_sources.append(str(video_path))
        
        processing_time = time.time() - start_time
        
        stats = ProcessingStats(
            total_frames=video_info['total_frames'],
            processed_frames=processed_count,
            failed_frames=failed_count,
            success_rate=processed_count / (processed_count + failed_count) if (processed_count + failed_count) > 0 else 0,
            processing_time_seconds=processing_time,
            video_duration_seconds=video_info['duration'],
            original_fps=video_info['original_fps'],
            effective_fps=video_info['effective_fps'],
            frame_skip=video_info['frame_skip'],
            first_frame=first_frame,
            source_index_offset=source_index_offset,
            frames_without_audio=frames_without_audio,
            **({} if skip_audio else av_offset.metadata()),
        )
        
        self._processing_stats[str(video_path)] = asdict(stats)
        # The video's rates are on disk with its frames: Stage 2 reads them from metadata.json
        self.save_metadata()
        
        logger.info(f"Processed {processed_count} frames in {processing_time:.1f}s "
                    f"({stats.success_rate:.1%} success rate)")
        
        return stats
    
    def _open_video(self, video_path: Path) -> Tuple[cv2.VideoCapture, dict]:
        """Open video and extract properties.

        Raises:
            RuntimeError: the video cannot be opened.
            ValueError: the video's frame rate is not a whole multiple of target_fps, so
                dropping frames cannot bring it to target_fps.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / original_fps if original_fps > 0 else 0
        
        # Keep one frame in frame_skip: the result must be at the target rate
        frame_skip = int(round(original_fps / self.target_fps))
        if frame_skip < 1 or abs(original_fps / frame_skip - self.target_fps) > CONFIG.FPS_TOLERANCE * self.target_fps:
            cap.release()
            raise ValueError(
                f"{video_path} runs at {original_fps:.3f} fps, which is not a whole multiple of the "
                f"target {self.target_fps:g} fps: dropping frames cannot bring it to {self.target_fps:g} fps. "
                f"Re-encode it to a constant {self.target_fps:g} fps first, e.g.: ffmpeg -i {video_path} "
                f"-vf fps={self.target_fps:g} -c:v libx264 -crf 18 -c:a copy "
                f"{video_path.with_name(video_path.stem + f'_{self.target_fps:g}fps.mp4')}"
            )
        effective_fps = original_fps / frame_skip
        
        logger.info(f"Video properties: {width}x{height}, {original_fps:.2f} FPS, "
                    f"{total_frames} frames, {duration:.1f}s")
        
        return cap, {
            'original_fps': original_fps,
            'effective_fps': effective_fps,
            'total_frames': total_frames,
            'width': width,
            'height': height,
            'duration': duration,
            'frame_skip': frame_skip,
        }
    
    def _recorded_videos(self) -> List[str]:
        """The videos already part of the character: this run's and metadata.json's."""
        metadata_path = self.output_dir / FILES.METADATA_FILE
        recorded = list(self._processing_stats)
        if metadata_path.exists():
            recorded += list(json.loads(metadata_path.read_text(encoding="utf-8")).get("processing_stats", {}))
        return recorded

    def _check_appendable(self) -> None:
        """A video's frames join the frames already on disk only if those were cut the same
        way and their transforms were saved, so that every row of the landmark arrays lines
        up with every row of transforms.npy and keypoints.npy.

        Raises:
            ValueError: the character's frames were cut with another face alignment or
                another crop, or before transforms were saved.
        """
        recorded = recorded_face_alignment(self.output_dir)
        if recorded is not None and recorded != self.face_alignment:
            raise ValueError(
                f"'{self.character_name}' was cut with the {recorded} face alignment, this pipeline "
                f"cuts with {self.face_alignment}: one character takes one alignment. Prepare it "
                "again from an empty character (prepare_character --clean) or pass "
                f"--alignment {recorded}."
            )
        self._check_recorded_crop()
        if self._frame_count > 0 and not (self.landmarks_dir / FILES.TRANSFORMS_FILE).exists():
            raise ValueError(
                f"'{self.character_name}' has {self._frame_count} frames without saved transforms: "
                "the new video's transforms would not line up with its frames. Prepare it again "
                "from an empty character (prepare_character --clean)."
            )

    def _check_recorded_crop(self) -> None:
        """Raises ValueError when the character's metadata.json records another crop than
        this pipeline cuts: frames cut two ways would not line up, and its metadata would
        misstate how they were cut."""
        recorded = recorded_crop(self.output_dir)
        if recorded is not None and not recorded.matches(self.crop):
            raise ValueError(
                f"'{self.character_name}' was cut with the crop {recorded.describe()}; this pipeline "
                f"cuts {self.crop.describe()}: one character takes one crop. Prepare it again from an "
                "empty character (prepare_character --clean), or prepare the new crop under another --name."
            )

    def _frames_at_target_rate(self, video_path: Path) -> Iterator[np.ndarray]:
        """The video's frames that preprocessing keeps (one in frame_skip), as RGB, in order:
        frame t of the iterator is the frame with source index t."""
        cap, video_info = self._open_video(video_path)
        try:
            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % video_info['frame_skip'] == 0:
                    yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_idx += 1
        finally:
            cap.release()

    def measure_av_offset(self, video_path: str) -> AvOffset:
        """The video's audio-video offset, measured with SyncNet on its frames at the target
        rate (av_offset.measure_av_offset).

        Raises:
            ValueError: the video's rate is not a whole multiple of target_fps, or the
                target rate is not SyncNet's.
            av_offset.AvOffsetUntrusted: the measurement cannot be trusted; the message
                says how to state the offset instead.
            RuntimeError: the video's audio cannot be read.
        """
        from ..evaluation.media import read_audio

        video_path = Path(video_path)
        cap, video_info = self._open_video(video_path)
        cap.release()
        try:
            audio = read_audio(video_path)
        except (OSError, ValueError, RuntimeError) as e:
            raise _audio_failure(video_path, e) from e
        logger.info(f"Measuring the audio-video offset of {video_path.name} with SyncNet...")
        return measure_av_offset(
            self._frames_at_target_rate(video_path), audio, video_info['effective_fps'], video=video_path.name,
        )

    def _extract_faces_from_video(
        self,
        cap: cv2.VideoCapture,
        video_info: dict,
        max_frames: Optional[int],
        kept_frames: Optional[Sequence[int]] = None,
    ) -> _VideoFaces:
        """Extract faces from video frames, writing each crop as the next frame file.

        Each frame written gets its source index, its index among the video's kept frames
        (at the target rate), so the audio is cut at its own time when faces are missing in
        some frames.

        Args:
            kept_frames: the kept-frame indices to cut (process_video); None cuts every
                frame with a face of at least MIN_FACE_CONFIDENCE.

        Raises:
            ValueError: a frame of kept_frames has no face, or the video ends before one.
        """
        frame_skip = video_info['frame_skip']
        total_frames = video_info['total_frames']
        wanted = None if kept_frames is None else {int(i) for i in kept_frames}
        # The frames another preparation kept are cut whatever their confidence now: the
        # choice of frames is that preparation's
        min_confidence = CONFIG.MIN_FACE_CONFIDENCE if wanted is None else 0.0

        frame_idx = 0
        faces = _VideoFaces()

        frames_to_process = min(total_frames, max_frames or total_frames)
        pbar = tqdm(total=frames_to_process // frame_skip, desc="Extracting faces")

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # Skip frames for target FPS
                if frame_idx % frame_skip != 0:
                    frame_idx += 1
                    continue

                # The index among the kept frames (at the target rate): the frame's time
                # is logical_frame_idx / effective_fps
                logical_frame_idx = frame_idx // frame_skip
                if wanted is not None and logical_frame_idx not in wanted:
                    frame_idx += 1
                    pbar.update(1)
                    continue

                # Extract face
                result = self.face_extractor.extract(frame, min_confidence=min_confidence)

                if result.success:
                    # Save face crop
                    output_idx = self._frame_count + faces.processed
                    frame_path = self.frames_dir / FILES.FRAME_PATTERN.format(output_idx)
                    cv2.imwrite(str(frame_path), result.face_crop)

                    # Store landmarks
                    if result.landmarks is not None:
                        faces.landmarks.append(result.landmarks)
                    else:
                        # Placeholder if landmarks not available
                        faces.landmarks.append(np.zeros((CONFIG.N_LANDMARKS, 2)))

                    faces.confidences.append(result.confidence)
                    faces.transforms.append(np.asarray(result.transform, dtype=np.float64))
                    faces.keypoints.append(np.asarray(result.keypoints, dtype=np.float64))
                    faces.source_indices.append(logical_frame_idx)  # Track source frame
                elif wanted is not None:
                    raise ValueError(
                        f"No face in kept frame {logical_frame_idx} (source frame {frame_idx}), which "
                        "the other preparation of this video kept: the frames cannot be the same"
                    )
                else:
                    faces.failed_indices.append(frame_idx)

                frame_idx += 1
                pbar.update(1)

                if max_frames and faces.processed >= max_frames:
                    break
        finally:
            pbar.close()

        if wanted is not None:
            missing = sorted(wanted - set(faces.source_indices))
            if missing:
                raise ValueError(
                    f"The video ends before kept frames {missing[:10]} ({len(missing)} in all): "
                    "is it the video the other preparation was made from?"
                )
            confidences = np.asarray(faces.confidences)
            below = int((confidences < CONFIG.MIN_FACE_CONFIDENCE).sum())
            if below:
                logger.info(f"{below} of the kept frames detect below {CONFIG.MIN_FACE_CONFIDENCE} now "
                            f"(lowest {confidences.min():.3f}); they are cut as the other preparation kept them")
        return faces

    def _save_landmarks(self, faces: _VideoFaces) -> int:
        """Append the video's landmarks, confidences, source frame indices, transforms and
        five detector points to disk.

        The video's source indices are moved past the previous videos' with a gap of
        VIDEO_SOURCE_INDEX_GAP, so that no frame of this video is consecutive with a frame
        of the one before.

        Returns:
            The video's source_index_offset: what was added to its source indices.
        """
        source_indices_path = self.landmarks_dir / FILES.SOURCE_INDICES_FILE

        existing_source_indices = np.load(source_indices_path) if source_indices_path.exists() else None
        offset = 0
        if existing_source_indices is not None and len(existing_source_indices) > 0:
            offset = int(existing_source_indices.max()) + 1 + CONFIG.VIDEO_SOURCE_INDEX_GAP
        if not faces.landmarks:
            return offset

        arrays = {
            FILES.LANDMARKS_FILE: np.array(faces.landmarks),
            FILES.CONFIDENCES_FILE: np.array(faces.confidences),
            FILES.SOURCE_INDICES_FILE: np.array(faces.source_indices, dtype=np.int32) + offset,
            FILES.TRANSFORMS_FILE: np.array(faces.transforms),
            FILES.KEYPOINTS_FILE: np.array(faces.keypoints),
        }
        # Append to the frames of the character's earlier videos
        for name, rows in arrays.items():
            append_rows(self.landmarks_dir / name, rows)
        logger.info("Saved " + ", ".join(
            f"{Path(name).stem}: {np.load(self.landmarks_dir / name, mmap_mode='r').shape}" for name in arrays))
        return offset
    
    def _video_audio(
        self,
        video_path: Path,
        effective_fps: float,
        source_indices: Sequence[int],
        av_offset_frames: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The mel features, waveform segments and audio flags of one video's frames.

        A frame with source index i (counted in the video's kept frames, effective_fps
        apart) gets the audio from (i - av_offset_frames) / effective_fps seconds on: the
        sound that belongs to it once the video's offset is applied (av_offset.py). Its
        waveform segment is sample_rate / target_fps samples long (640 at 16 kHz and
        25 fps), the same for every video. Example: a 50 fps video keeps every 2nd frame
        (effective_fps = 25); its frame at 20.0 s is source frame 1000 and has source
        index 500, so with an offset of -6 its audio starts at (500 + 6) / 25 = 20.24 s.

        A frame whose window does not lie wholly inside the track has no audio: its
        segment and mel features are silence (zeros), and its flag is False.

        Args:
            video_path: the source video.
            effective_fps: the rate of the kept frames (original fps / frame_skip).
            source_indices: each frame's index among the video's kept frames.
            av_offset_frames: the video's offset (SyncNet's sign).

        Returns:
            (mel (N, n_mels), waveform segments (N, samples per frame) float32, has_audio (N,) bool)

        Raises:
            RuntimeError: the video's audio cannot be read.
            ValueError: more frames have no audio than the offset and an early end of the
                track explain (av_offset.frames_without_audio_error).
        """
        sr = AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE  # the Stage 2 model's sample rate
        try:
            waveform = load_audio(video_path, sr)
        except (OSError, ValueError, RuntimeError) as e:
            raise _audio_failure(video_path, e) from e
        samples_per_frame = int(sr / self.target_fps)
        starts, has_audio = audio_windows(
            source_indices, av_offset_frames, len(waveform), samples_per_frame, effective_fps, sr,
        )
        error = frames_without_audio_error(
            int((~has_audio).sum()), len(has_audio), av_offset_frames, video_path.name,
        )
        if error is not None:
            raise error
        segments = np.zeros((len(starts), samples_per_frame), dtype=np.float32)
        for k in np.flatnonzero(has_audio):
            segments[k] = waveform[starts[k]:starts[k] + samples_per_frame]

        # Mel features: one row per kept frame of the whole track, at effective_fps
        audio_result = self.mel_extractor.extract_from_video(str(video_path), target_fps=effective_fps)
        if not audio_result.success:
            raise _audio_failure(video_path, audio_result.error_message)
        full_mel = audio_result.mel_features
        mel_rows = np.asarray(source_indices, dtype=np.int64) - av_offset_frames
        if np.any(mel_rows[has_audio] >= len(full_mel)):
            raise RuntimeError(
                f"{video_path}: the mel features cover {len(full_mel)} frames of audio, fewer than "
                "the waveform: the mel and waveform sample rates disagree"
            )
        mel = np.zeros((len(starts), full_mel.shape[1]), dtype=np.float32)
        mel[has_audio] = full_mel[mel_rows[has_audio]]
        return mel, segments, has_audio

    def _extract_and_save_audio(
        self,
        video_path: Path,
        effective_fps: float,
        source_indices: Sequence[int],
        av_offset_frames: int,
    ) -> int:
        """Append one video's mel features, waveform segments and audio flags (_video_audio)
        to the character's audio files.

        The mel spectrograms are kept for inspection; the raw waveform is Stage 2's input
        (differentiable mel extraction during training, without the source videos).

        Returns:
            The number of the video's frames without audio.

        Raises:
            RuntimeError: the video's audio cannot be read.
            ValueError: too many frames have no audio (_video_audio).
        """
        logger.info("Extracting audio features...")
        mel, segments, has_audio = self._video_audio(
            Path(video_path), effective_fps, source_indices, av_offset_frames,
        )
        for name, rows in (
            (FILES.MEL_SPECTROGRAMS_FILE, mel),
            (FILES.WAVEFORM_FILE, segments),
            (FILES.HAS_AUDIO_FILE, has_audio),
        ):
            append_rows(self.audio_dir / name, rows)
        logger.info(
            f"Saved audio of {len(has_audio)} frames ({int((~has_audio).sum())} without audio, "
            f"offset {av_offset_frames:+d} frames): mel {mel.shape}, waveform {segments.shape} "
            f"at {AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE} Hz, effective_fps={effective_fps:.2f}"
        )
        return int((~has_audio).sum())

    def redo_audio(
        self,
        sources: Optional[Dict[str, Path]] = None,
        av_offsets: Optional[Dict[str, AvOffset]] = None,
    ) -> Dict[str, AvOffset]:
        """Cut the audio of a prepared character again from its source videos, each moved by
        its audio-video offset, and leave everything else as it is.

        Every offset is known before anything is written: the ones not given are measured
        (measure_av_offset). Then the mel features, waveform segments and audio flags are
        written anew for all the frames, metadata.json records each video's offset and
        layout, and the Stage 2 outputs (stage2/), which derive from the audio, are
        removed: run create_stage2_splits next. Frames, landmarks, source indices,
        blendshapes, Stage 1 splits, the reference pool and latents are not touched.

        Args:
            sources: the file to read for a video, by the path metadata.json records for it,
                when the video is no longer there. Other videos are read from that path.
            av_offsets: stated offsets, by recorded path; the others are measured.

        Returns:
            Each video's offset, by recorded path.

        Raises:
            FileNotFoundError: a source video or the source indices are missing.
            ValueError: the character was prepared at another rate than target_fps, its
                videos are not recorded apart (source_videos), a video is not kept at its
                recorded rate, an offset cannot be trusted, or too many frames have no audio.
            RuntimeError: a video's audio cannot be read.
        """
        sources, av_offsets = sources or {}, av_offsets or {}
        fps = character_frame_rate(self.output_dir)
        if abs(fps - self.target_fps) > CONFIG.FPS_TOLERANCE * fps:
            raise ValueError(
                f"'{self.character_name}' was prepared at {fps:g} fps; this pipeline cuts audio for "
                f"{self.target_fps:g} fps (--target-fps {fps:g})"
            )
        videos = source_videos(self.output_dir)
        source_indices_path = self.landmarks_dir / FILES.SOURCE_INDICES_FILE
        if not source_indices_path.exists():
            raise FileNotFoundError(f"{source_indices_path} not found: prepare the character first")
        source_indices = np.load(source_indices_path)
        if len(source_indices) != sum(v.n_frames for v in videos):
            raise ValueError(
                f"{source_indices_path} has {len(source_indices)} frames; metadata.json records "
                f"{sum(v.n_frames for v in videos)}. Prepare the character again with --clean."
            )

        # Every video is found and checked before the first (slow) measurement
        found: List[Tuple[SourceVideo, Path, float, np.ndarray]] = []
        for video in videos:
            path = Path(sources.get(video.path, video.path))
            if not path.is_file():
                raise FileNotFoundError(
                    f"The source video {video.path} of '{self.character_name}' is not at {path}. "
                    "Give its file (prepare_character --audio-only --video <file>, matched by name)."
                )
            cap, video_info = self._open_video(path)
            cap.release()
            if abs(video_info['effective_fps'] - video.effective_fps) > CONFIG.FPS_TOLERANCE * video.effective_fps:
                raise ValueError(
                    f"{path} is kept at {video_info['effective_fps']:g} fps; {video.path} was kept at "
                    f"{video.effective_fps:g} fps. Is it the same video?"
                )
            local = source_indices[video.first_frame:video.first_frame + video.n_frames] - video.source_index_offset
            if len(local) and local.min() < 0:
                raise ValueError(f"{video.path}: its source indices start below its source_index_offset")
            found.append((video, path, video_info['effective_fps'], local))
        plans = [
            (video, path, rate, local, av_offsets[video.path] if video.path in av_offsets else self.measure_av_offset(path))
            for video, path, rate, local in found
        ]

        mels, segments, flags, updates = [], [], [], {}
        for video, path, effective_fps, local, offset in plans:
            mel, wave, has_audio = self._video_audio(path, effective_fps, local, offset.frames)
            mels.append(mel)
            segments.append(wave)
            flags.append(has_audio)
            updates[video.path] = {
                "first_frame": video.first_frame,
                "source_index_offset": video.source_index_offset,
                "frames_without_audio": int((~has_audio).sum()),
                **offset.metadata(),
            }
            logger.info(f"{video.name}: offset {offset.describe()}, {int((~has_audio).sum())} frames without audio")
        np.save(self.audio_dir / FILES.MEL_SPECTROGRAMS_FILE, np.concatenate(mels, axis=0))
        np.save(self.audio_dir / FILES.WAVEFORM_FILE, np.concatenate(segments, axis=0))
        np.save(self.audio_dir / FILES.HAS_AUDIO_FILE, np.concatenate(flags, axis=0))

        metadata_path = self.output_dir / FILES.METADATA_FILE
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for path, fields in updates.items():
            metadata["processing_stats"][path].update(fields)
        metadata["updated_at"] = datetime.now().isoformat()
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        stage2_dir = self.output_dir / FILES.STAGE2_DIR
        if stage2_dir.exists():
            shutil.rmtree(stage2_dir)
        return {video.path: offset for video, _, _, _, offset in plans}

    def process_all_videos(
        self,
        video_paths: List[str],
        max_frames_per_video: Optional[int] = None,
    ) -> Dict[str, ProcessingStats]:
        """
        Process multiple videos for one character.
        
        Args:
            video_paths: List of video file paths
            max_frames_per_video: Maximum frames per video
            
        Returns:
            Dictionary mapping video paths to their processing stats
        """
        all_stats = {}
        
        for video_path in video_paths:
            try:
                stats = self.process_video(
                    video_path, 
                    max_frames=max_frames_per_video
                )
                all_stats[video_path] = stats
            except Exception as e:
                logger.error(f"Failed to process {video_path}: {e}")
                all_stats[video_path] = ProcessingStats()
        
        return all_stats
    
    def select_reference_pool(
        self,
        n_references: int = CONFIG.DEFAULT_N_REFERENCES,
        method: str = CONFIG.DEFAULT_REFERENCE_METHOD,
    ) -> List[int]:
        """Select the Stage 1 reference pool from the splits (select_reference_pool;
        create_train_val_split first) and write it.

        Returns:
            The selected frame numbers.
        """
        return select_reference_pool(self.output_dir, n_references, method)

    def use_reference_pool(self, reference_indices: Sequence[int]) -> List[int]:
        """Make these frames the Stage 1 reference pool instead of selecting it: the pool of
        another preparation of the same frames (reference_pool_indices), which selection
        would not reproduce, since it clusters the landmarks in the crop.

        Returns:
            The frame numbers, as written.

        Raises:
            FileNotFoundError: no training split yet (create_train_val_split first).
            ValueError: a frame is not one of its video's candidates (reference_candidates:
                the training split's frames, or a video held out whole's held-out frames),
                or has no frame file.
        """
        train_path = self.splits_dir / FILES.TRAIN_SPLIT
        if not train_path.exists():
            raise FileNotFoundError(
                f"Training split not found: {train_path}. The reference pool comes from the "
                "training split: run create_train_val_split() before use_reference_pool()."
            )
        reference_indices = [int(i) for i in reference_indices]
        candidates = reference_candidates(
            frame_videos(self.output_dir), read_frame_list(train_path), held_out_frames(self.output_dir))
        allowed = np.concatenate([np.zeros(0, dtype=np.int64)] + list(candidates.values()))
        outside = np.asarray(reference_indices, dtype=np.int64)
        outside = outside[~np.isin(outside, allowed)].tolist()
        if outside:
            raise ValueError(
                f"Reference frames {outside[:10]} ({len(outside)} in all) are not in the training split "
                "(nor held-out frames of a video held out whole)"
            )
        missing = [i for i in reference_indices if not (self.frames_dir / FILES.FRAME_PATTERN.format(i)).exists()]
        if missing:
            raise ValueError(f"Reference frames {missing[:10]} ({len(missing)} in all) have no frame file")
        write_reference_pool(self.output_dir, reference_indices)
        logger.info(f"Reference pool: {len(reference_indices)} given frames")
        return reference_indices

    def create_train_val_split(
        self,
        val_ratio: float = CONFIG.DEFAULT_VAL_RATIO,
        test_ratio: float = CONFIG.DEFAULT_TEST_RATIO,
        random_seed: int = CONFIG.DEFAULT_RANDOM_SEED,
        segment_seconds: float = CONFIG.SPLIT_SEGMENT_SECONDS,
        gap_seconds: float = CONFIG.SPLIT_GAP_SECONDS,
    ) -> Tuple[List[int], List[int], List[int]]:
        """
        Create train/val/test splits for Stage 1 by segments (segment_split).
        
        Val and test are whole segments of segment_seconds of consecutive frames of one
        video, and the training frames of that video closer than gap_seconds to them
        are left out, so a validation frame has no near-identical neighbour in the
        training set. The gap is counted in output frames at target_fps; frames without
        a face are skipped in the output, so the gap in the source is at least as long.
        The videos and their frame counts come from metadata.json (source_videos).
        
        For Stage 2 Audio-to-Lips training, use create_stage2_splits() instead,
        which preserves temporal continuity.
        
        Args:
            val_ratio: Fraction of segments for validation
            test_ratio: Fraction of segments for testing
            random_seed: Random seed for reproducibility
            segment_seconds: Length of a segment
            gap_seconds: Minimum distance between a training frame and a val or test frame
            
        Returns:
            Tuple of (train_indices, val_indices, test_indices)
        """
        video_frames = [video.n_frames for video in source_videos(self.output_dir)]
        n_frames = sum(video_frames)
        if n_frames == 0:
            raise ValueError("No frames found. Process videos first.")
        
        train_indices, val_indices, test_indices = segment_split(
            video_frames,
            segment_frames=max(1, round(segment_seconds * self.target_fps)),
            gap_frames=round(gap_seconds * self.target_fps),
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed,
        )
        
        # Save splits
        split_files = [
            (FILES.TRAIN_SPLIT, train_indices),
            (FILES.VAL_SPLIT, val_indices),
            (FILES.TEST_SPLIT, test_indices),
        ]
        for filename, indices in split_files:
            split_path = self.splits_dir / filename
            with open(split_path, 'w') as f:
                for idx in indices:
                    f.write(f"{idx}\n")
        
        logger.info(f"Split: train={len(train_indices)}, val={len(val_indices)}, "
                    f"test={len(test_indices)}, in the gaps={n_frames - len(train_indices) - len(val_indices) - len(test_indices)}")
        
        return train_indices, val_indices, test_indices
    
    def create_stage2_splits(self, debug: bool = False) -> Tuple[List[List[int]], List[List[int]], List[List[int]]]:
        """
        Create temporal train/val/test splits for Stage 2 Audio-to-Lips training.
        
        Uses audio-aware splitting to ensure training chunks contain speech data:
        1. Detect audio quality (speech vs silence) using WebRTC VAD
        2. Find continuous sequences considering both video and audio continuity
        3. Split long sequences at silence boundaries
        4. Cut the sequences along Stage 1's splits (create_train_val_split, made first):
           a frame Stage 1 holds out, Stage 2 holds out too
           (AudioSequencePipeline.create_temporal_splits)
        5. Maintain temporal order within each split
        
        Args:
            debug: If True, save sequences_debug.json for viewer scripts
            
        Returns:
            Tuple of (train, val, test), each a list of sequences of frame indices
        """
        from .audio_sequence_pipeline import AudioSequencePipeline
        
        # Check that Stage 1 data exists
        source_indices_path = self.landmarks_dir / FILES.SOURCE_INDICES_FILE
        waveform_path = self.audio_dir / FILES.WAVEFORM_FILE
        
        if not source_indices_path.exists():
            raise FileNotFoundError(
                "source_indices.npy not found. Process videos first."
            )
        
        if not waveform_path.exists():
            raise FileNotFoundError(
                "waveform_16khz.npy not found. Process videos with audio first."
            )
        
        logger.info("Running Stage 2 audio-aware data pipeline...")
        
        # The frame rate of every video, as metadata.json records it
        fps = character_frame_rate(self.output_dir)
        logger.info(f"Frame rate: {fps:g} fps")
        
        # Create Stage 2 pipeline and run
        stage2_pipeline = AudioSequencePipeline(self.output_dir, CONFIG, fps)
        results = stage2_pipeline.run_full_pipeline(debug=debug)
        
        # Extract splits from results
        splits = results['splits']
        train_indices = splits['train']
        val_indices = splits['val']
        test_indices = splits['test']
        
        logger.info(
            f"Stage 2 audio-aware splits created: "
            f"train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}"
        )
        
        # Log audio statistics
        stats = results['statistics']
        logger.info(
            f"Audio quality: {stats['speech_frames']}/{stats['total_frames']} frames with speech "
            f"({stats['speech_ratio']:.1%})"
        )
        
        # Estimate training chunks as the Stage 2 dataset builds them: continuous in time only
        from ..utils.chunking import create_continuous_chunks
        chunk_frames = int(CONFIG.DEFAULT_CHUNK_DURATION_SEC * fps)
        flat_train_indices = sorted([idx for seq in train_indices for idx in seq])
        train_chunks, _ = create_continuous_chunks(
            flat_train_indices, chunk_size=chunk_frames, source_indices=np.load(source_indices_path),
        )
        logger.info(f"Estimated {len(train_chunks)} training chunks for Stage 2 ({chunk_frames} frames per chunk)")
        
        if len(train_chunks) < 20:
            logger.warning(
                f"Only {len(train_chunks)} training chunks available. "
                f"Recommend at least 50+ chunks for good results. "
                f"Consider using longer videos or multiple videos."
            )
        
        return train_indices, val_indices, test_indices
    
    def save_metadata(self) -> CharacterMetadata:
        """Save character metadata to JSON.
        
        Preserves the original `created_at` timestamp if metadata already exists,
        only updating `updated_at` on subsequent saves.

        Returns:
            CharacterMetadata object that was saved

        Raises:
            ValueError: the metadata records another face alignment or another crop than
                this pipeline's.
        """
        recorded_alignment = recorded_face_alignment(self.output_dir)
        if recorded_alignment is not None and recorded_alignment != self.face_alignment:
            raise ValueError(
                f"'{self.character_name}' records the {recorded_alignment} face alignment; this "
                f"pipeline's is {self.face_alignment}: its metadata would misstate how the crops were cut"
            )
        self._check_recorded_crop()
        # Count reference frames
        n_refs = len(list(self.reference_dir.glob("ref_*.png")))
        
        # Load splits for counts
        split_counts = {"train": 0, "val": 0, "test": 0}
        split_files = {
            "train": FILES.TRAIN_SPLIT,
            "val": FILES.VAL_SPLIT, 
            "test": FILES.TEST_SPLIT,
        }
        for name, filename in split_files.items():
            split_path = self.splits_dir / filename
            if split_path.exists():
                with open(split_path) as f:
                    split_counts[name] = len(f.readlines())
        
        # Preserve created_at from existing metadata if it exists
        metadata_path = self.output_dir / FILES.METADATA_FILE
        created_at = datetime.now().isoformat()
        existing_video_sources = []
        existing_processing_stats = {}
        
        if metadata_path.exists():
            try:
                with open(metadata_path) as f:
                    existing_metadata = json.load(f)
                    created_at = existing_metadata.get("created_at", created_at)
                    # Merge video sources and stats from existing metadata
                    existing_video_sources = existing_metadata.get("video_sources", [])
                    existing_processing_stats = existing_metadata.get("processing_stats", {})
            except (json.JSONDecodeError, KeyError):
                pass  # Use new timestamp if metadata is corrupted
        
        # Merge video sources (avoid duplicates)
        all_video_sources = list(dict.fromkeys(existing_video_sources + self._video_sources))
        
        # Merge processing stats
        merged_stats = {**existing_processing_stats, **self._processing_stats}
        
        # Calculate n_frames: use _frame_count if we processed, else count files
        n_frames = self._frame_count
        if n_frames == 0:
            n_frames = len(list(self.frames_dir.glob("*.png")))
        
        metadata = CharacterMetadata(
            character_name=self.character_name,
            created_at=created_at,
            updated_at=datetime.now().isoformat(),
            n_frames=n_frames,
            n_reference_frames=n_refs,
            video_sources=all_video_sources,
            total_duration_seconds=sum(s.get("video_duration_seconds", 0.0) for s in merged_stats.values()),
            face_size=self.face_size,
            mel_n_mels=self.mel_n_mels,
            target_fps=self.target_fps,
            processing_stats=merged_stats,
            face_alignment=self.face_alignment,
            crop=self.crop.as_record(),
            train_frames=split_counts["train"],
            val_frames=split_counts["val"],
            test_frames=split_counts["test"],
        )
        
        with open(metadata_path, 'w') as f:
            json.dump(asdict(metadata), f, indent=2)
        
        logger.info(f"Saved metadata to {metadata_path}")
        
        return metadata
    
    def validate_output(self) -> Dict:
        """
        Validate the output data structure.
        
        Returns:
            Dictionary with validation results
        """
        results = {
            "valid": True,
            "issues": [],
            "stats": {},
        }
        
        # Check frames
        n_frames = len(list(self.frames_dir.glob("*.png")))
        results["stats"]["n_frames"] = n_frames
        if n_frames == 0:
            results["valid"] = False
            results["issues"].append("No frame files found")
        
        # Check mel spectrograms
        mel_path = self.audio_dir / FILES.MEL_SPECTROGRAMS_FILE
        if mel_path.exists():
            mel = np.load(mel_path)
            results["stats"]["mel_shape"] = mel.shape
            if mel.shape[0] != n_frames:
                results["valid"] = False
                results["issues"].append(
                    f"Mel frame count ({mel.shape[0]}) doesn't match video frames ({n_frames})"
                )
        else:
            results["valid"] = False
            results["issues"].append("Mel spectrograms not found")

        # Check the audio flags and every video's audio-video offset
        has_audio_path = self.audio_dir / FILES.HAS_AUDIO_FILE
        if has_audio_path.exists():
            has_audio = np.load(has_audio_path)
            results["stats"]["frames_without_audio"] = int((~has_audio).sum())
            if has_audio.shape[0] != n_frames:
                results["valid"] = False
                results["issues"].append(
                    f"Audio flags count ({has_audio.shape[0]}) doesn't match video frames ({n_frames})"
                )
        else:
            results["valid"] = False
            results["issues"].append("Audio flags (has_audio.npy) not found")
        metadata_path = self.output_dir / FILES.METADATA_FILE
        if metadata_path.exists():
            videos = source_videos(self.output_dir)
            results["stats"]["av_offsets"] = {v.name: v.av_offset_frames for v in videos}
            missing = [v.name for v in videos if v.av_offset_frames is None]
            if missing:
                results["valid"] = False
                results["issues"].append(f"No audio-video offset recorded for {', '.join(missing)}")
        
        # Check landmarks
        landmarks_path = self.landmarks_dir / FILES.LANDMARKS_FILE
        if landmarks_path.exists():
            landmarks = np.load(landmarks_path)
            results["stats"]["landmarks_shape"] = landmarks.shape
            if landmarks.shape[0] != n_frames:
                results["valid"] = False
                results["issues"].append(
                    f"Landmarks count ({landmarks.shape[0]}) doesn't match video frames ({n_frames})"
                )
        else:
            results["valid"] = False
            results["issues"].append("Landmarks not found")
        
        # Check confidences
        confidences_path = self.landmarks_dir / FILES.CONFIDENCES_FILE
        if confidences_path.exists():
            confidences = np.load(confidences_path)
            results["stats"]["confidences_shape"] = confidences.shape
            results["stats"]["mean_confidence"] = float(np.mean(confidences))
            if confidences.shape[0] != n_frames:
                results["valid"] = False
                results["issues"].append(
                    f"Confidences count ({confidences.shape[0]}) doesn't match video frames ({n_frames})"
                )
        
        # Check source indices (for audio-video sync)
        source_indices_path = self.landmarks_dir / FILES.SOURCE_INDICES_FILE
        if source_indices_path.exists():
            source_indices = np.load(source_indices_path)
            results["stats"]["source_indices_shape"] = source_indices.shape
            if source_indices.shape[0] != n_frames:
                results["valid"] = False
                results["issues"].append(
                    f"Source indices count ({source_indices.shape[0]}) doesn't match video frames ({n_frames})"
                )
            # Check for gaps (discontinuities in source indices)
            if len(source_indices) > 1:
                gaps = np.where(np.diff(source_indices) > 1)[0]
                results["stats"]["n_gaps"] = len(gaps)
                if len(gaps) > 0:
                    results["stats"]["gap_locations"] = gaps.tolist()[:10]  # First 10 gaps
        else:
            # Not a hard failure for backwards compatibility, but note it
            results["issues"].append("Source indices not found (audio sync may be affected)")

        # Each frame's transform and five detector points: the paste-back into the source
        # frame needs them, Stage 1 does not
        results["stats"]["face_alignment"] = recorded_face_alignment(self.output_dir)
        for name, shape in ((FILES.TRANSFORMS_FILE, (2, 3)), (FILES.KEYPOINTS_FILE, (CONFIG.N_LANDMARKS_5, 2))):
            path = self.landmarks_dir / name
            if not path.exists():
                results["issues"].append(f"{name} not found: the frames cannot be pasted back into their "
                                         "source frames (prepare the character again to save it)")
                continue
            rows = np.load(path, mmap_mode="r")
            results["stats"][f"{Path(name).stem}_shape"] = rows.shape
            if rows.shape != (n_frames, *shape):
                results["valid"] = False
                results["issues"].append(f"{name} has shape {rows.shape}, not ({n_frames}, {', '.join(map(str, shape))})")

        # Check reference pool
        n_refs = len(list(self.reference_dir.glob("ref_*.png")))
        results["stats"]["n_references"] = n_refs
        if n_refs == 0:
            results["issues"].append("No reference frames selected")
        
        # Check splits
        split_files = {
            "train": FILES.TRAIN_SPLIT,
            "val": FILES.VAL_SPLIT,
            "test": FILES.TEST_SPLIT,
        }
        for split_name, filename in split_files.items():
            split_path = self.splits_dir / filename
            if split_path.exists():
                with open(split_path) as f:
                    n_split = len(f.readlines())
                results["stats"][f"n_{split_name}"] = n_split
            else:
                results["issues"].append(f"Missing {split_name} split file")
        
        # Check metadata
        metadata_path = self.output_dir / FILES.METADATA_FILE
        if not metadata_path.exists():
            results["issues"].append("Metadata file not found")
        
        # Estimate Stage 2 training chunks
        # This helps users understand how much training data they have
        if source_indices_path.exists() and results["stats"].get("n_train"):
            from ..utils.chunking import create_continuous_chunks
            
            source_indices = np.load(source_indices_path)
            train_split_path = self.splits_dir / FILES.TRAIN_SPLIT
            if train_split_path.exists():
                with open(train_split_path) as f:
                    train_indices = sorted(int(line.strip()) for line in f)
                
                # Chunks of Stage 2's duration at the target rate, continuous in time only,
                # as Stage 2 training builds them
                chunk_frames = int(CONFIG.DEFAULT_CHUNK_DURATION_SEC * self.target_fps)
                chunks, sequences = create_continuous_chunks(
                    train_indices, chunk_size=chunk_frames, source_indices=source_indices,
                )
                
                results["stats"]["stage2_train_chunks"] = len(chunks)
                results["stats"]["stage2_continuous_sequences"] = len(sequences)
                results["stats"]["stage2_filtered_train_frames"] = len(train_indices)
                
                if len(chunks) < 20:
                    results["issues"].append(
                        f"WARNING: Only {len(chunks)} training chunks for Stage 2 (need 50+ for good results). "
                        f"Found {len(sequences)} continuous sequences from {len(train_indices)} frames."
                    )
        
        return results
    
    def get_frame(self, idx: int) -> Optional[np.ndarray]:
        """Load a specific frame by index."""
        frame_path = self.frames_dir / FILES.FRAME_PATTERN.format(idx)
        if frame_path.exists():
            return cv2.imread(str(frame_path))
        return None
    
    def get_mel_features(self) -> Optional[np.ndarray]:
        """Load mel spectrograms."""
        mel_path = self.audio_dir / FILES.MEL_SPECTROGRAMS_FILE
        if mel_path.exists():
            return np.load(mel_path)
        return None
    
    def get_landmarks(self) -> Optional[np.ndarray]:
        """Load landmarks."""
        landmarks_path = self.landmarks_dir / FILES.LANDMARKS_FILE
        if landmarks_path.exists():
            return np.load(landmarks_path)
        return None
    
    def get_confidences(self) -> Optional[np.ndarray]:
        """Load detection confidences for quality filtering."""
        confidences_path = self.landmarks_dir / FILES.CONFIDENCES_FILE
        if confidences_path.exists():
            return np.load(confidences_path)
        return None


def load_character_data(
    character_dir: str,
    include_confidences: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Load processed character data for training.
    
    Args:
        character_dir: Path to character data directory
        include_confidences: If True, includes confidences in metadata dict
        
    Returns:
        Tuple of (mel_features, landmarks, metadata)
        If include_confidences=True, metadata["confidences"] contains the array
    """
    character_dir = Path(character_dir)
    
    # Load mel spectrograms
    mel_path = character_dir / FILES.AUDIO_DIR / FILES.MEL_SPECTROGRAMS_FILE
    mel_features = np.load(mel_path)
    
    # Load landmarks
    landmarks_path = character_dir / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE
    landmarks = np.load(landmarks_path)
    
    # Load metadata
    metadata_path = character_dir / FILES.METADATA_FILE
    with open(metadata_path) as f:
        metadata = json.load(f)
    
    # Optionally load confidences
    if include_confidences:
        confidences_path = character_dir / FILES.LANDMARKS_DIR / FILES.CONFIDENCES_FILE
        if confidences_path.exists():
            metadata["confidences"] = np.load(confidences_path)
    
    return mel_features, landmarks, metadata


if __name__ == "__main__":
    # Quick test
    import sys
    
    logging.basicConfig(level=logging.INFO)
    
    if len(sys.argv) < 3:
        print("Usage: python character_data_pipeline.py <character_name> <video_path>")
        sys.exit(1)
    
    character_name = sys.argv[1]
    video_path = sys.argv[2]
    
    pipeline = CharacterDataPipeline(character_name=character_name)
    
    # Process video
    stats = pipeline.process_video(video_path)
    print(f"\nProcessing stats:")
    print(f"  Processed: {stats.processed_frames}")
    print(f"  Failed: {stats.failed_frames}")
    print(f"  Success rate: {stats.success_rate:.1%}")
    
    # Create splits
    train, val, test = pipeline.create_train_val_split()
    print(f"\nSplits: train={len(train)}, val={len(val)}, test={len(test)}")
    
    # Select references (from the training split)
    refs = pipeline.select_reference_pool(n_references=50)
    print(f"\nSelected {len(refs)} reference frames")
    
    # Save metadata
    pipeline.save_metadata()
    
    # Validate
    validation = pipeline.validate_output()
    print(f"\nValidation: {'PASSED' if validation['valid'] else 'FAILED'}")
    if validation['issues']:
        print(f"Issues: {validation['issues']}")
