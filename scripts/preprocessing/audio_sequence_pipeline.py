"""
Stage 2 Data Pipeline: Audio-aware temporal sequence creation.

Extends Stage 1 (frame extraction, face detection, alignment) with audio quality
detection and temporal splitting. Creates train/val/test splits that respect both
visual and audio continuity.

Stage 1 outputs:
- frames/ - Extracted video frames
- audio/waveform_16khz.npy - Frame-aligned audio at 16kHz
- audio/has_audio.npy - Whether each frame's audio window lies inside its video's track
- landmarks/source_indices.npy - Frame mapping to original video (videos kept apart by a gap)

Every per-frame step reads only the frame's own audio segment, which preprocessing cut
from the frame's own video, and sequences break wherever the source indices do, so no
step crosses from one video into the next.

Stage 2 outputs:
- stage2/audio_quality.npy - Per-frame speech detection (bool array)
- stage2/sequences.json - Continuous sequences with audio quality
- stage2/splits/*.txt - Train/val/test frame lists
"""

from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
import json
import logging

import numpy as np

from ..data.character_metadata import audio_step_command
from ..data.config import FILES, PipelineConfig
from ..models.config import AUDIO_PREDICTOR_CONFIG
from ..utils.audio_quality import (
    detect_audio_presence_webrtc,
    detect_silence_gaps,
    validate_audio_video_sync,
    get_audio_statistics
)
from ..utils.chunking import (
    find_continuous_sequences,
    find_audio_aware_sequences,
    split_sequence_at_boundaries
)

logger = logging.getLogger(__name__)


class AudioSequencePipeline:
    """
    Stage 2 audio-aware data preparation pipeline.
    
    Workflow:
    1. Load Stage 1 outputs (audio, frame indices)
    2. Detect audio quality (speech vs silence) using WebRTC VAD
    3. Find sequences with both visual and audio continuity
    4. Split long sequences at silence boundaries
    5. Create train/val/test splits
    6. Save Stage 2 outputs
    """
    
    def __init__(self, character_dir: Path, config: PipelineConfig, effective_fps: float):
        """
        Initialize Stage 2 pipeline.
        
        Args:
            character_dir: Path to character data directory (e.g., data/characters/test_character)
            config: Pipeline configuration with audio detection settings
            effective_fps: Frame rate of the character's frames (character_frame_rate)
        """
        self.character_dir = Path(character_dir)
        self.config = config
        self._effective_fps = effective_fps  # Actual data FPS
        
        # Stage 1 paths
        self.audio_dir = self.character_dir / FILES.AUDIO_DIR
        self.landmarks_dir = self.character_dir / FILES.LANDMARKS_DIR
        
        # Stage 2 paths
        self.stage2_dir = self.character_dir / FILES.STAGE2_DIR
        self.stage2_dir.mkdir(exist_ok=True)
        
        # Cached data
        self._waveform = None
        self._source_indices = None
        self._has_audio = None
        self._audio_presence = None
    
    def load_stage1_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load Stage 1 outputs: audio waveform, source frame indices and audio flags.
        
        Returns:
            Tuple of (waveform, source_indices):
            - waveform: Audio array, shape (N_frames, samples_per_frame)
            - source_indices: Frame mapping, shape (N_frames,)
        
        Raises:
            FileNotFoundError: If Stage 1 outputs are missing
            ValueError: the audio flags are not one per frame
        """
        waveform_path = self.audio_dir / FILES.WAVEFORM_FILE
        source_indices_path = self.landmarks_dir / FILES.SOURCE_INDICES_FILE
        
        if not waveform_path.exists():
            raise FileNotFoundError(
                f"Stage 1 audio not found: {waveform_path}. "
                "Run Stage 1 pipeline first."
            )
        
        if not source_indices_path.exists():
            raise FileNotFoundError(
                f"Stage 1 frame indices not found: {source_indices_path}. "
                "Run Stage 1 pipeline first."
            )
        
        logger.info(f"Loading Stage 1 data from {self.character_dir}")
        
        has_audio_path = self.audio_dir / FILES.HAS_AUDIO_FILE
        if not has_audio_path.exists():
            raise FileNotFoundError(
                f"Audio flags not found: {has_audio_path}. The character's audio was cut before "
                "each video's audio-video offset was applied; re-do it: "
                f"{audio_step_command(self.character_dir)}"
            )
        
        self._waveform = np.load(waveform_path)
        self._source_indices = np.load(source_indices_path)
        self._has_audio = np.load(has_audio_path)
        if len(self._has_audio) != len(self._source_indices):
            raise ValueError(
                f"{has_audio_path} has {len(self._has_audio)} flags for {len(self._source_indices)} frames. "
                f"Re-do the audio: {audio_step_command(self.character_dir)}"
            )
        
        logger.info(f"Loaded audio: {self._waveform.shape}, frames: {self._source_indices.shape}, "
                   f"effective_fps: {self._effective_fps:.2f}")
        
        return self._waveform, self._source_indices
    
    def detect_audio_quality(self) -> np.ndarray:
        """
        Detect audio quality (speech vs silence) using WebRTC VAD.
        
        Returns:
            Boolean array of shape (N_frames,) where True = speech, False = silence.
        
        Raises:
            RuntimeError: If Stage 1 data not loaded or audio validation fails
        """
        if self._waveform is None or self._source_indices is None:
            raise RuntimeError("Must call load_stage1_data() first")
        
        logger.info("Validating audio-video synchronization...")
        is_valid, error_msg = validate_audio_video_sync(
            self._waveform, 
            self._source_indices,
            fps=self._effective_fps,  # Use effective_fps - the actual data FPS
            sample_rate=AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE
        )
        
        if not is_valid:
            raise RuntimeError(f"Audio-video validation failed: {error_msg}")
        
        logger.info("✓ Audio-video sync validated")
        
        logger.info("Detecting audio presence with WebRTC VAD...")
        self._audio_presence = detect_audio_presence_webrtc(
            self._waveform,
            sample_rate=AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE,
            aggressiveness=self.config.WEBRTC_AGGRESSIVENESS,
            frame_duration_ms=self.config.WEBRTC_FRAME_DURATION_MS,
            fps=self._effective_fps  # Use effective_fps - the actual data FPS
        )
        
        # Log statistics
        stats = get_audio_statistics(self._audio_presence, fps=self._effective_fps)
        logger.info(
            f"Audio quality detected: {stats['speech_frames']}/{stats['total_frames']} "
            f"frames have speech ({stats['speech_ratio']:.1%})"
        )
        logger.info(
            f"Total duration: {stats['total_duration_sec']:.1f}s, "
            f"Speech: {stats['speech_duration_sec']:.1f}s"
        )
        
        # Save audio quality for Stage 2
        audio_quality_path = self.stage2_dir / "audio_quality.npy"
        np.save(audio_quality_path, self._audio_presence)
        logger.info(f"Saved audio quality to {audio_quality_path}")
        
        return self._audio_presence
    
    def create_audio_aware_sequences(self) -> List[List[int]]:
        """
        Create sequences considering both visual and audio continuity.
        
        Uses a two-stage approach:
        1. **Temporal Continuity**: Split at gaps in source_indices (original frame numbers)
           where face detection failed. Ensures no temporal jumps in video.
           Example: frames [268,269,270,272,273] splits to [268,269,270] and [272,273]
        
        2. **Audio Continuity**: Within each temporal sequence, further split at 
           prolonged silence gaps using WebRTC VAD results.
        
        This prevents training on sequences like [0,1,2,3] where saved images are
        consecutive but original frames [268,269,270,272] have a temporal gap at 271.
        
        Sequences are broken at:
        - Visual gaps (missing frames due to face detection failures) 
        - Prolonged silence (no speech for >MAX_SILENCE_GAP_FRAMES)
        
        Returns:
            List of sequences, where each sequence is a list of saved image indices (0-N).
            Each sequence has both temporal and audio continuity.
        
        Raises:
            RuntimeError: If audio quality not detected yet
        """
        if self._audio_presence is None:
            raise RuntimeError("Must call detect_audio_quality() first")
        
        logger.info("Finding audio-aware continuous sequences...")
        
        # STEP 1: Find temporal continuity based on source_indices (original frame numbers)
        # This detects gaps where face detection failed (e.g., frame 270->272 has gap at 271)
        logger.info("Step 1: Finding temporally continuous sequences from source_indices...")
        temporal_sequences = find_continuous_sequences(
            list(self._source_indices),  # Original frame numbers
            min_length=1  # Don't filter yet, just split at temporal gaps
        )
        logger.info(f"Found {len(temporal_sequences)} temporally continuous segments")
        
        # STEP 2: Convert original frame numbers to saved image indices
        # source_indices[i] = original_frame_number means saved image i came from that frame
        # We need to map back: for each original frame sequence, find the saved image indices
        saved_image_sequences = []
        for orig_seq in temporal_sequences:
            # Find saved image indices for this original frame sequence
            # Since source_indices is sorted and we're looking at a subset, we can find the range
            first_orig = orig_seq[0]
            last_orig = orig_seq[-1]
            
            # Find indices in source_indices array
            first_idx = int(np.where(self._source_indices == first_orig)[0][0])
            last_idx = int(np.where(self._source_indices == last_orig)[0][0])
            
            # Saved images are consecutive in this range
            saved_seq = list(range(first_idx, last_idx + 1))
            saved_image_sequences.append(saved_seq)
        
        logger.info(f"Mapped to {len(saved_image_sequences)} saved image sequences")
        
        # Frames without audio (their shifted window falls outside their video's track, at
        # a video's start or end) belong to no sequence: a sequence breaks around them
        with_audio = []
        for saved_seq in saved_image_sequences:
            frames = np.array(saved_seq)
            keep = self._has_audio[frames]
            breaks = np.flatnonzero(np.diff(frames[keep]) != 1) + 1
            with_audio.extend(run.tolist() for run in np.split(frames[keep], breaks) if len(run))
        n_dropped = sum(len(seq) for seq in saved_image_sequences) - sum(len(seq) for seq in with_audio)
        saved_image_sequences = with_audio
        logger.info(f"Left out {n_dropped} frames without audio")
        
        # STEP 3: Apply audio-based splitting within each temporal sequence
        # This further splits based on prolonged silence using WebRTC VAD
        logger.info("Step 2: Applying audio-based splitting within temporal sequences...")
        sequences = []
        for saved_seq in saved_image_sequences:
            # Apply audio-aware splitting to this temporally continuous sequence
            audio_split_seqs = find_audio_aware_sequences(
                saved_seq,
                audio_presence=self._audio_presence,
                min_length=self.config.MIN_SEQUENCE_LENGTH_STAGE2,
                max_silence_gap=self.config.MAX_SILENCE_GAP_FRAMES
            )
            sequences.extend(audio_split_seqs)
        
        logger.info(f"Found {len(sequences)} continuous sequences (min length: {self.config.MIN_SEQUENCE_LENGTH_STAGE2})")
        
        # Log sequence statistics
        seq_lengths = [len(seq) for seq in sequences]
        if seq_lengths:
            logger.info(
                f"Sequence lengths: min={min(seq_lengths)}, max={max(seq_lengths)}, "
                f"mean={np.mean(seq_lengths):.1f}, total_frames={sum(seq_lengths)}"
            )
        
        # Check for very long sequences that should be split
        # 150 frames = 6 seconds at 25fps - split these for better training diversity
        TARGET_MAX_SEQUENCE_LENGTH = 150
        long_sequences = [seq for seq in sequences if len(seq) > TARGET_MAX_SEQUENCE_LENGTH]
        if long_sequences:
            logger.info(f"Found {len(long_sequences)} long sequences that may need splitting")
            logger.info("Splitting long sequences at silence boundaries...")
            
            # Split long sequences at silence boundaries
            final_sequences = []
            for seq in sequences:
                if len(seq) > TARGET_MAX_SEQUENCE_LENGTH:
                    split_seqs = split_sequence_at_boundaries(
                        seq,
                        audio_presence=self._audio_presence,
                        target_chunk_frames=TARGET_MAX_SEQUENCE_LENGTH,
                        max_silence_gap=self.config.MAX_SILENCE_GAP_FRAMES,
                        min_subsequence_length=self.config.MIN_SEQUENCE_LENGTH_STAGE2
                    )
                    final_sequences.extend(split_seqs)
                else:
                    final_sequences.append(seq)
            
            logger.info(f"After splitting: {len(final_sequences)} sequences")
            seq_lengths = [len(seq) for seq in final_sequences]
            logger.info(
                f"New sequence lengths: min={min(seq_lengths)}, max={max(seq_lengths)}, "
                f"mean={np.mean(seq_lengths):.1f}"
            )
            
            sequences = final_sequences
        
        # Save sequences metadata
        sequences_metadata = {
            'n_sequences': len(sequences),
            'total_frames': sum(len(seq) for seq in sequences),
            'min_sequence_length': self.config.MIN_SEQUENCE_LENGTH_STAGE2,
            'max_silence_gap_frames': self.config.MAX_SILENCE_GAP_FRAMES,
            'sequence_lengths': [len(seq) for seq in sequences],
            'sequences': [seq for seq in sequences]  # Full sequence data
        }
        
        sequences_path = self.stage2_dir / "sequences.json"
        with open(sequences_path, 'w') as f:
            json.dump(sequences_metadata, f, indent=2)
        logger.info(f"Saved sequences metadata to {sequences_path}")
        
        return sequences
    
    def stage1_split_of_frames(self) -> Dict[int, str]:
        """The Stage 1 split of each frame in one ('train', 'val' or 'test'), from
        stage1/splits/. Frames in none (the gaps segment_split leaves around the val and
        test segments) are absent.

        Raises:
            FileNotFoundError: a Stage 1 split file is missing.
        """
        splits_dir = self.character_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR
        split_of = {}
        for name, filename in (("train", FILES.TRAIN_SPLIT), ("val", FILES.VAL_SPLIT), ("test", FILES.TEST_SPLIT)):
            path = splits_dir / filename
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} not found: Stage 2's splits follow Stage 1's, which are made first "
                    "(prepare_character, CharacterDataPipeline.create_train_val_split)"
                )
            for frame in path.read_text().split():
                split_of[int(frame)] = name
        return split_of

    def create_temporal_splits(self, sequences: List[List[int]]) -> Dict[str, List[List[int]]]:
        """
        Split the sequences along Stage 1's splits, and write stage2/splits/.

        Each sequence is cut where the Stage 1 split of its frames changes. Its frames in
        no Stage 1 split (the gaps around Stage 1's val and test segments) are dropped,
        and so are pieces shorter than MIN_SEQUENCE_LENGTH_STAGE2. Each piece goes to the
        split of its frames. So a frame Stage 1 holds out, Stage 2 holds out too, and no
        Stage 2 training frame is nearer a held-out one than Stage 1's gap.

        The split files hold one sequence per line (space-separated frame indices), in
        frame order, so that two sequences adjacent in frame numbers are never merged.

        Args:
            sequences: List of frame index sequences (create_audio_aware_sequences).

        Returns:
            Dictionary with keys 'train', 'val', 'test', each a list of sequences.

        Raises:
            ValueError: no sequences, or no training piece.
            FileNotFoundError: Stage 1's splits are missing (stage1_split_of_frames).
        """
        if not sequences:
            raise ValueError("No sequences provided for splitting")
        split_of = self.stage1_split_of_frames()
        min_length = self.config.MIN_SEQUENCE_LENGTH_STAGE2

        splits: Dict[str, List[List[int]]] = {"train": [], "val": [], "test": []}
        dropped = 0
        for sequence in sequences:
            piece, piece_split = [], None
            for frame in list(sequence) + [None]:  # None closes the last piece
                frame_split = None if frame is None else split_of.get(frame)
                if piece and frame_split != piece_split:
                    if len(piece) >= min_length:
                        splits[piece_split].append(piece)
                    else:
                        dropped += len(piece)
                    piece = []
                if frame_split is not None:
                    piece.append(frame)
                elif frame is not None:
                    dropped += 1
                piece_split = frame_split
        if not splits["train"]:
            raise ValueError(
                f"No training sequence of at least {min_length} frames inside Stage 1's training split"
            )

        counts = {name: sum(len(seq) for seq in seqs) for name, seqs in splits.items()}
        total = sum(counts.values())
        logger.info(f"Split statistics (total: {total} frames; {dropped} dropped in Stage 1's gaps "
                    f"or in pieces under {min_length} frames):")
        for name, seqs in splits.items():
            logger.info(f"  {name}: {counts[name]} frames ({counts[name] / total:.1%}) from {len(seqs)} sequences")

        splits_dir = self.stage2_dir / FILES.SPLITS_DIR
        splits_dir.mkdir(exist_ok=True)
        for split_name, split_sequences in splits.items():
            split_path = splits_dir / f"{split_name}.txt"
            with open(split_path, 'w') as f:
                for seq in split_sequences:
                    f.write(' '.join(str(idx) for idx in seq) + '\n')
            logger.info(f"Saved {split_name} split to {split_path}")

        return splits

    def run_full_pipeline(self, debug: bool = False) -> Dict[str, Any]:
        """
        Run complete Stage 2 pipeline.
        
        Steps:
        1. Load Stage 1 data
        2. Detect audio quality
        3. Create audio-aware sequences
        4. Create train/val/test splits along Stage 1's
        
        Args:
            debug: If True, save sequences_debug.json for viewer scripts
        
        Returns:
            Dictionary with pipeline results:
            - 'audio_presence': Audio quality array
            - 'sequences': List of sequences
            - 'splits': Dictionary of train/val/test frame indices
            - 'statistics': Summary statistics
        """
        logger.info(f"Starting Stage 2 pipeline for {self.character_dir}")
        
        # Step 1: Load Stage 1 data
        waveform, source_indices = self.load_stage1_data()
        
        # Step 2: Detect audio quality
        audio_presence = self.detect_audio_quality()
        
        # Step 3: Create audio-aware sequences
        sequences = self.create_audio_aware_sequences()
        
        # Step 4: Create splits
        splits = self.create_temporal_splits(sequences)
        
        # Compute summary statistics
        stats = get_audio_statistics(audio_presence, fps=self._effective_fps)
        stats['n_sequences'] = len(sequences)
        stats['total_split_frames'] = sum(len(seq) for seqs in splits.values() for seq in seqs)
        
        # Save debug data if requested
        if debug:
            self._save_debug_data(sequences)
        
        logger.info("✓ Stage 2 pipeline complete")
        logger.info(f"  Output directory: {self.stage2_dir}")
        logger.info(f"  Audio quality: {stats['speech_frames']}/{stats['total_frames']} frames with speech")
        logger.info(f"  Sequences: {stats['n_sequences']} (min length: {self.config.MIN_SEQUENCE_LENGTH_STAGE2})")
        logger.info(f"  Splits: {len(splits['train'])} train, {len(splits['val'])} val, {len(splits['test'])} test sequences")
        
        return {
            'audio_presence': audio_presence,
            'sequences': sequences,
            'splits': splits,
            'statistics': stats
        }
    
    def _save_debug_data(self, sequences: List[List[int]]):
        """
        Save debug data for viewer scripts (view_sequences.py, test_audio.py).
        
        Creates sequences_debug.json with:
        - sequences: List of sequences (frame index lists)
        - source_indices: Array mapping saved image indices to original frame numbers
        - audio_presence: Boolean array indicating speech presence per frame
        
        Args:
            sequences: List of sequences to save
        """
        debug_data = {
            'sequences': sequences,
            'source_indices': self._source_indices.tolist(),
            'audio_presence': self._audio_presence.tolist()
        }
        
        debug_path = self.stage2_dir / "sequences_debug.json"
        with open(debug_path, 'w') as f:
            json.dump(debug_data, f, indent=2)
        
        logger.info(f"Saved debug data to {debug_path}")


def prepare_stage2_data(character_dir: Path, config: PipelineConfig, effective_fps: float) -> Dict[str, Any]:
    """
    Convenience function to run Stage 2 pipeline.
    
    Args:
        character_dir: Path to character data directory
        config: Pipeline configuration
        effective_fps: Frame rate of the character's frames (character_frame_rate)
    
    Returns:
        Stage 2 pipeline results dictionary
    """
    pipeline = AudioSequencePipeline(character_dir, config, effective_fps)
    return pipeline.run_full_pipeline()
