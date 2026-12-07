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

import json
import logging
import shutil
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).parents[2]  # flash_lips/
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from ..data.character_metadata import character_frame_rate
from ..data.config import CONFIG, FILES
from ..models.config import AUDIO_PREDICTOR_CONFIG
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
    n_frames: int,
    segment_frames: int,
    gap_frames: int,
    val_ratio: float,
    test_ratio: float,
    random_seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Split frames 0..n_frames-1 into (train, val, test) by segments of consecutive frames.

    The frames are cut into segments of segment_frames (the last may be shorter). A
    seeded draw gives round(ratio * n_segments) whole segments, at least one, to val
    and to test. The rest is training, minus every frame closer than gap_frames to a
    val or test frame: those frames belong to no split.

    Raises:
        ValueError: too few frames for at least one training segment besides val and test.
    """
    if segment_frames < 1 or gap_frames < 0:
        raise ValueError(f"segment_frames must be >= 1 and gap_frames >= 0, got {segment_frames}, {gap_frames}")
    n_segments = -(-n_frames // segment_frames)
    n_val = max(1, round(val_ratio * n_segments)) if val_ratio > 0 else 0
    n_test = max(1, round(test_ratio * n_segments)) if test_ratio > 0 else 0
    if n_val + n_test >= n_segments:
        raise ValueError(
            f"{n_frames} frames make {n_segments} segments of {segment_frames}: too few for "
            f"{n_val} val and {n_test} test segments and a training segment"
        )
    order = np.random.default_rng(random_seed).permutation(n_segments)
    segment_of_frame = np.arange(n_frames) // segment_frames
    val = np.isin(segment_of_frame, order[:n_val])
    test = np.isin(segment_of_frame, order[n_val:n_val + n_test])
    # Distance of every frame to the nearest val or test frame
    frames = np.arange(n_frames)
    held_out = np.flatnonzero(val | test)
    train = np.ones(n_frames, dtype=bool)
    if len(held_out):
        pos = np.searchsorted(held_out, frames)
        before = held_out[np.maximum(pos - 1, 0)]
        after = held_out[np.minimum(pos, len(held_out) - 1)]
        distance = np.minimum(np.abs(frames - before), np.abs(after - frames))
        train = distance >= max(gap_frames, 1)
    return (
        np.flatnonzero(train).tolist(),
        np.flatnonzero(val).tolist(),
        np.flatnonzero(test).tolist(),
    )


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
    train_frames: int = 0
    val_frames: int = 0
    test_frames: int = 0


class CharacterDataPipeline:
    """Process character videos into training-ready format.
    
    Creates the following output structure:
    
    data/characters/{character_name}/
    ├── metadata.json              # Character info, video sources, statistics
    ├── frames/                    # Extracted face crops (256x256) [shared]
    │   ├── 000000.png
    │   └── ...
    ├── audio/                     # Audio features [shared]
    │   └── mel_spectrograms.npy   # (N_frames, 80) mel features
    ├── landmarks/                 # Facial landmarks [shared]
    │   ├── landmarks.npy          # (N_frames, 106, 2) facial landmarks (InsightFace 106-point)
    │   ├── confidences.npy        # (N_frames,) detection confidences
    │   └── source_indices.npy     # (N_frames,) maps output→source video frame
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
    fails for some frames. Each entry maps an output frame to the index of its frame
    among the frames kept from the source video (at the target rate), so a gap in the
    indices is a gap in time.

    Every frame is at the target rate: a source must run at a whole multiple of it
    (25 or 50 fps for 25), and its frames are kept one in frame_skip. Each video's
    original_fps, effective_fps and frame_skip are recorded in metadata.json as soon as
    the video is processed.
    """
    
    def __init__(
        self,
        character_name: str,
        output_dir: str = str(_ROOT / "data/characters"),
        face_size: int = CONFIG.DEFAULT_FACE_SIZE,
        mel_n_mels: int = CONFIG.DEFAULT_N_MELS,
        target_fps: float = CONFIG.DEFAULT_TARGET_FPS,
        mel_sample_rate: int = CONFIG.DEFAULT_SAMPLE_RATE,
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
        """
        self.character_name = character_name
        self.output_dir = Path(output_dir) / character_name
        self.face_size = face_size
        self.mel_n_mels = mel_n_mels
        self.target_fps = target_fps
        
        # Initialize extractors
        self.face_extractor = FaceExtractor(target_size=face_size)
        self.mel_extractor = MelExtractor(
            n_mels=mel_n_mels, 
            sample_rate=mel_sample_rate
        )
        
        # Internal state
        self._frame_count = 0
        self._video_sources: List[str] = []
        self._total_duration = 0.0
        self._processing_stats: Dict = {}
        
        # Create output directories
        self._setup_directories()
        
        logger.info(f"CharacterDataPipeline initialized for '{character_name}'")
        logger.info(f"Output directory: {self.output_dir}")
    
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
        self._total_duration = 0.0
        self._processing_stats = {}
        
        logger.info(f"Cleared all data for character '{self.character_name}'")
    
    def process_video(
        self,
        video_path: str,
        max_frames: Optional[int] = None,
        skip_audio: bool = False,
    ) -> ProcessingStats:
        """
        Process a single video into training data.
        
        Args:
            video_path: Path to video file
            max_frames: Maximum frames to process (None = all)
            skip_audio: Skip audio extraction (useful for debugging)
            
        Returns:
            ProcessingStats with processing information
        """
        start_time = time.time()
        
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        logger.info(f"Processing video: {video_path}")
        
        # Open video and get properties
        cap, video_info = self._open_video(video_path)
        
        try:
            # Extract faces from video frames
            processed_count, failed_count, all_landmarks, all_confidences, failed_indices, source_indices = \
                self._extract_faces_from_video(cap, video_info, max_frames)
            
            # Save landmarks, confidences, and source frame indices
            self._save_landmarks(all_landmarks, all_confidences, source_indices)
            
            # Log failed frames
            if failed_indices:
                logger.warning(f"Failed to extract faces from {len(failed_indices)} frames")
                if len(failed_indices) <= 20:
                    logger.warning(f"Failed frame indices: {failed_indices}")
        finally:
            cap.release()
        
        # Extract audio features (using source indices for correct alignment)
        if not skip_audio and processed_count > 0:
            self._extract_and_save_audio(video_path, video_info['effective_fps'], source_indices)
        
        # Update internal state
        self._frame_count += processed_count
        self._video_sources.append(str(video_path))
        self._total_duration += video_info['duration']
        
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
    
    def _extract_faces_from_video(
        self,
        cap: cv2.VideoCapture,
        video_info: dict,
        max_frames: Optional[int],
    ) -> Tuple[int, int, List[np.ndarray], List[float], List[int], List[int]]:
        """Extract faces from video frames.
        
        Returns:
            Tuple of (processed_count, failed_count, landmarks, confidences, 
                     failed_frame_indices, source_frame_indices)
            
            source_frame_indices maps each output frame to its source video frame index,
            enabling correct audio alignment when faces are missing in some frames.
        """
        frame_skip = video_info['frame_skip']
        total_frames = video_info['total_frames']
        
        frame_idx = 0
        processed_count = 0
        failed_count = 0
        
        all_landmarks = []
        all_confidences = []
        failed_frame_indices = []
        source_frame_indices = []  # Track which video frame each output comes from
        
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
                
                # Extract face
                result = self.face_extractor.extract(frame)
                
                if result.success:
                    # Save face crop
                    output_idx = self._frame_count + processed_count
                    frame_path = self.frames_dir / FILES.FRAME_PATTERN.format(output_idx)
                    cv2.imwrite(str(frame_path), result.face_crop)
                    
                    # Store landmarks
                    if result.landmarks is not None:
                        all_landmarks.append(result.landmarks)
                    else:
                        # Placeholder if landmarks not available
                        all_landmarks.append(np.zeros((CONFIG.N_LANDMARKS, 2)))
                    
                    all_confidences.append(result.confidence)
                    source_frame_indices.append(logical_frame_idx)  # Track source frame
                    processed_count += 1
                else:
                    failed_count += 1
                    failed_frame_indices.append(frame_idx)
                
                frame_idx += 1
                pbar.update(1)
                
                if max_frames and processed_count >= max_frames:
                    break
        finally:
            pbar.close()
        
        return processed_count, failed_count, all_landmarks, all_confidences, failed_frame_indices, source_frame_indices
    
    def _save_landmarks(
        self,
        all_landmarks: List[np.ndarray],
        all_confidences: List[float],
        source_indices: List[int],
    ) -> None:
        """Save landmarks, confidences, and source frame indices to disk."""
        if not all_landmarks:
            return
        
        landmarks_array = np.array(all_landmarks)
        confidences_array = np.array(all_confidences)
        source_indices_array = np.array(source_indices, dtype=np.int32)
        
        # Load existing data and append
        landmarks_path = self.landmarks_dir / FILES.LANDMARKS_FILE
        confidences_path = self.landmarks_dir / FILES.CONFIDENCES_FILE
        source_indices_path = self.landmarks_dir / FILES.SOURCE_INDICES_FILE
        
        if landmarks_path.exists():
            existing_landmarks = np.load(landmarks_path)
            landmarks_array = np.concatenate([existing_landmarks, landmarks_array], axis=0)
        
        if confidences_path.exists():
            existing_confidences = np.load(confidences_path)
            confidences_array = np.concatenate([existing_confidences, confidences_array], axis=0)
        
        if source_indices_path.exists():
            existing_source_indices = np.load(source_indices_path)
            # Offset new indices by max existing index + 1 for multi-video support
            if len(existing_source_indices) > 0:
                offset = existing_source_indices.max() + 1
                source_indices_array = source_indices_array + offset
            source_indices_array = np.concatenate([existing_source_indices, source_indices_array], axis=0)
        
        np.save(landmarks_path, landmarks_array)
        np.save(confidences_path, confidences_array)
        np.save(source_indices_path, source_indices_array)
        logger.info(f"Saved landmarks: {landmarks_array.shape}, confidences: {confidences_array.shape}, "
                    f"source_indices: {source_indices_array.shape}")
    
    def _extract_and_save_audio(
        self,
        video_path: Path,
        effective_fps: float,
        source_indices: List[int],
    ) -> None:
        """Extract audio features and save to disk.
        
        Uses source_indices to correctly align mel features with extracted frames,
        handling gaps where face detection failed.
        
        Saves both:
        1. Mel spectrograms (precomputed, for inspection/Stage 1 if needed)
        2. Raw audio waveform (for Stage 2 differentiable training)
        
        Both place a frame with source index i at i / effective_fps seconds.

        Raises:
            RuntimeError: the video's audio cannot be read.
        """
        logger.info("Extracting audio features...")
        audio_result = self.mel_extractor.extract_from_video(
            str(video_path),
            target_fps=effective_fps
        )

        if not audio_result.success:
            raise _audio_failure(video_path, audio_result.error_message)
        
        # Full mel features for all video frames
        full_mel_features = audio_result.mel_features
        
        # Select only mel features for frames where face extraction succeeded
        # source_indices maps: output_idx -> index among the kept frames (at effective_fps)
        mel_features = []
        for source_idx in source_indices:
            if source_idx < len(full_mel_features):
                mel_features.append(full_mel_features[source_idx])
            else:
                # Edge case: audio shorter than video, use last available
                logger.warning(f"Audio frame {source_idx} not available, using last frame")
                mel_features.append(full_mel_features[-1] if len(full_mel_features) > 0 else np.zeros(self.mel_n_mels))
        
        mel_features = np.array(mel_features)
        
        if len(mel_features) != len(source_indices):
            logger.error(f"Mel/frame count mismatch: {len(mel_features)} mel vs {len(source_indices)} frames")
        
        # Save mel features (backward compatible)
        mel_path = self.audio_dir / FILES.MEL_SPECTROGRAMS_FILE
        if mel_path.exists():
            existing_mel = np.load(mel_path)
            mel_features = np.concatenate([existing_mel, mel_features], axis=0)
        
        np.save(mel_path, mel_features)
        logger.info(f"Saved mel spectrograms: {mel_features.shape} (indexed by source frames)")
        
        # Also save raw audio waveform for Stage 2 differentiable training
        self._extract_and_save_raw_audio(video_path, effective_fps, source_indices)
    
    def _extract_and_save_raw_audio(
        self,
        video_path: Path,
        effective_fps: float,
        source_indices: List[int],
    ) -> None:
        """
        Extract and save raw audio waveform aligned to video frames.
        
        This enables Stage 2 (Audio-to-Lips) to load raw audio for differentiable
        mel extraction during training, without needing access to source videos.
        
        source_indices count the kept frames, so a frame with source index i starts at
        i / effective_fps seconds. Example: a 50 fps video keeps every 2nd frame
        (effective_fps = 25); its frame at 20.0 s is source frame 1000 and has source
        index 500, so its audio starts at 500 / 25 = 20.0 s.

        Each segment is sample_rate / target_fps samples long (640 at 16 kHz and 25 fps),
        the same for every video of the character.
        
        Saves: audio/waveform_16khz.npy - (N_frames, samples_per_frame) float32

        Args:
            video_path: Path to source video
            effective_fps: Rate of the kept frames (original fps / frame_skip)
            source_indices: Index of each output frame among the kept frames

        Raises:
            RuntimeError: the video's audio cannot be read.
        """
        logger.info("Extracting raw audio waveform...")

        # The Stage 2 model's sample rate
        sr = AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE
        try:
            waveform = load_audio(video_path, sr)
        except (OSError, ValueError, RuntimeError) as e:
            raise _audio_failure(video_path, e) from e
        
        samples_per_frame = int(sr / self.target_fps)
        
        # Extract audio segments aligned to each frame
        audio_segments = []
        for source_idx in source_indices:
            # source_idx counts the kept frames, which are effective_fps apart
            start_sample = int(round(source_idx * sr / effective_fps))
            end_sample = start_sample + samples_per_frame
            
            if end_sample <= len(waveform):
                segment = waveform[start_sample:end_sample]
            elif start_sample < len(waveform):
                # Partial segment at end, pad with zeros
                segment = waveform[start_sample:]
                segment = np.pad(segment, (0, samples_per_frame - len(segment)))
            else:
                # Audio ended, use silence
                segment = np.zeros(samples_per_frame, dtype=np.float32)
            
            audio_segments.append(segment)
        
        audio_segments = np.array(audio_segments, dtype=np.float32)  # Shape: (N_frames, samples_per_frame)
        
        # Save raw audio segments
        waveform_path = self.audio_dir / FILES.WAVEFORM_FILE
        if waveform_path.exists():
            existing_waveform = np.load(waveform_path)
            audio_segments = np.concatenate([existing_waveform, audio_segments], axis=0)
        
        np.save(waveform_path, audio_segments)
        
        logger.info(f"Saved raw audio waveform: {audio_segments.shape} "
                   f"({samples_per_frame} samples/frame @ {sr}Hz, effective_fps={effective_fps:.2f})")
    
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
        """
        Select diverse reference frames for Stage 1 conditioning, from the training
        split only (create_train_val_split first), so that no validation or test frame
        is ever a reference.
        
        Args:
            n_references: Number of reference frames to select
            method: Selection method ("kmeans", "furthest_point", "stratified")
            
        Returns:
            List of selected frame indices
        """
        # Load landmarks
        landmarks_path = self.landmarks_dir / FILES.LANDMARKS_FILE
        if not landmarks_path.exists():
            raise FileNotFoundError("No landmarks found. Process videos first.")
        train_path = self.splits_dir / FILES.TRAIN_SPLIT
        if not train_path.exists():
            raise FileNotFoundError(
                f"Training split not found: {train_path}. The reference pool comes from the "
                "training split: run create_train_val_split() before select_reference_pool()."
            )
        train_indices = np.array([int(line) for line in train_path.read_text().split()])
        
        landmarks = np.load(landmarks_path)
        logger.info(
            f"Selecting references among {len(train_indices)} training frames "
            f"(of {len(landmarks)})"
        )
        
        # Select diverse references
        reference_indices = train_indices[select_diverse_references(
            landmarks[train_indices],
            n_references=min(n_references, len(train_indices)),
            method=method,
        )].tolist()
        
        logger.info(f"Selected {len(reference_indices)} reference frames")
        
        # Copy reference frames to reference_pool directory, replacing an earlier pool
        for old in self.reference_dir.glob("ref_*.png"):
            old.unlink()
        for i, frame_idx in enumerate(reference_indices):
            src_path = self.frames_dir / FILES.FRAME_PATTERN.format(frame_idx)
            if src_path.exists():
                dst_path = self.reference_dir / FILES.REFERENCE_PATTERN.format(i)
                shutil.copy(src_path, dst_path)
        
        # Save reference indices
        ref_indices_path = self.reference_dir / FILES.REFERENCE_INDICES_FILE
        with open(ref_indices_path, 'w') as f:
            for idx in reference_indices:
                f.write(f"{idx}\n")
        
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
        
        Val and test are whole segments of segment_seconds of consecutive frames, and
        the training frames closer than gap_seconds to them are left out, so a
        validation frame has no near-identical neighbour in the training set. The
        gap is counted in output frames at target_fps; frames without a face are
        skipped in the output, so the gap in the source is at least as long.
        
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
        # Get total frame count
        n_frames = self._frame_count
        if n_frames == 0:
            # Try to count from files
            n_frames = len(list(self.frames_dir.glob("*.png")))
        
        if n_frames == 0:
            raise ValueError("No frames found. Process videos first.")
        
        train_indices, val_indices, test_indices = segment_split(
            n_frames,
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
    
    def create_stage2_splits(
        self,
        val_ratio: float = CONFIG.DEFAULT_VAL_RATIO,
        test_ratio: float = CONFIG.DEFAULT_TEST_RATIO,
        random_seed: int = CONFIG.DEFAULT_RANDOM_SEED,
        min_sequence_length: int = 50,
        debug: bool = False,
    ) -> Tuple[List[int], List[int], List[int]]:
        """
        Create temporal train/val/test splits for Stage 2 Audio-to-Lips training.
        
        Uses audio-aware splitting to ensure training chunks contain speech data.
        Unlike Stage 1 splits which randomly shuffle frames, Stage 2 splits:
        1. Detect audio quality (speech vs silence) using WebRTC VAD
        2. Find continuous sequences considering both video and audio continuity
        3. Split long sequences at silence boundaries
        4. Assign whole sequences to train/val/test (never split a sequence)
        5. Maintain temporal order within each split
        
        This ensures Stage 2 can create continuous chunks for temporal audio-visual training
        without silence gaps or poor audio quality.
        
        Args:
            val_ratio: Fraction of data for validation
            test_ratio: Fraction of data for testing
            random_seed: Random seed for reproducibility
            min_sequence_length: Minimum frames in a continuous sequence to include
            
        Returns:
            Tuple of (train_indices, val_indices, test_indices)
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
        results = stage2_pipeline.run_full_pipeline(
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed,
            debug=debug
        )
        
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
        
        # Estimate training chunks
        # Note: train_indices is a list of sequences (list of lists), need to flatten and sort
        from ..utils.chunking import create_continuous_chunks
        chunk_frames = int(CONFIG.DEFAULT_CHUNK_DURATION_SEC * fps)
        flat_train_indices = sorted([idx for seq in train_indices for idx in seq])
        train_chunks, _ = create_continuous_chunks(flat_train_indices, chunk_size=chunk_frames)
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
        """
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
            total_duration_seconds=self._total_duration,
            face_size=self.face_size,
            mel_n_mels=self.mel_n_mels,
            target_fps=self.target_fps,
            processing_stats=merged_stats,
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
            # Filter train indices by source_indices
            train_split_path = self.splits_dir / FILES.TRAIN_SPLIT
            if train_split_path.exists():
                with open(train_split_path) as f:
                    train_indices = [int(line.strip()) for line in f]
                filtered_train = sorted([idx for idx in train_indices if idx in source_indices])
                
                # Chunks of Stage 2's duration at the target rate, continuous only, as
                # Stage 2 training builds them
                chunk_frames = int(CONFIG.DEFAULT_CHUNK_DURATION_SEC * self.target_fps)
                chunks, sequences = create_continuous_chunks(filtered_train, chunk_size=chunk_frames)
                
                results["stats"]["stage2_train_chunks"] = len(chunks)
                results["stats"]["stage2_continuous_sequences"] = len(sequences)
                results["stats"]["stage2_filtered_train_frames"] = len(filtered_train)
                
                if len(chunks) < 20:
                    results["issues"].append(
                        f"WARNING: Only {len(chunks)} training chunks for Stage 2 (need 50+ for good results). "
                        f"Found {len(sequences)} continuous sequences from {len(filtered_train)} frames."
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
