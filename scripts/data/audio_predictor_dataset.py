"""
PyTorch Dataset for Stage 2 (Audio-to-Lips Predictor) training.

Reads pre-processed character data from disk and produces audio/video chunk
pairs that are used to train the flow-matching transformer.

Each sample is a fixed-length temporal chunk:
    audio       (chunk_samples,)   waveform at 16 kHz
    frames      (T, H, W, 3)       RGB face crops in [0, 1]
    blendshapes (T, 52)            MediaPipe ARKit coefficients per frame
    mouth_masks (T, 1, H, W)       mouth mask per frame, as the Stage 1 dataset builds it
                                   (the lips encoder crops the mouth from it)

Chunks are built from CONTINUOUS sequences only (no temporal gaps): consecutive
frames whose source indices (landmarks/source_indices.npy) are consecutive too, so a
chunk never spans a stretch where face detection failed, nor two videos (preprocessing
leaves a gap in the source indices between videos). Frames without audio
(audio/has_audio.npy: their window falls outside their video's track once the video's
audio-video offset is applied) are in no chunk, and every video's offset must be
recorded in metadata.json: a frame's audio is then the sound of that frame.
Stage 2 temporal splits (stage2/splits/) are preferred over Stage 1 random
splits because they respect audio-continuity boundaries.

The character's frame rate comes from its metadata.json (character_frame_rate) and
must be the Stage 2 model's AUDIO_PREDICTOR_CONFIG.VIDEO_FPS.

Run data preparation before using this dataset:
    python -m flash_lips.scripts.preprocessing.prepare_character --video ... --name <name>
    python -m flash_lips.scripts.preprocessing.extract_blendshapes --name <name>
"""

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .character_metadata import audio_step_command, character_frame_rate, require_av_offsets, source_videos
from .config import FileNames as FILES, PIPELINE_CONFIG
from ..models.config import AUDIO_PREDICTOR_CONFIG
from ..utils.chunking import create_continuous_chunks

_ROOT = Path(__file__).parents[2]  # flash_lips/

logger = logging.getLogger(__name__)


class AudioPredictorDataset(Dataset):
    """
    Chunk-based dataset for Stage 2 training.

    Loads overlapping (or non-overlapping) audio/video/blendshape chunks
    from continuous sequences so the audio-to-lips model sees coherent
    temporal context without gaps.

    Args:
        character_name:         Directory name under data_root.
        data_root:              Root directory containing character subdirectories.
        split:                  "train", "val", or "test".
        sample_rate:            Audio sample rate; must be 16000.
        chunk_duration:         Chunk length in seconds.
        chunk_overlap:          Overlap fraction in [0.0, 1.0).
                                0.0 = non-overlapping, 0.5 = 50 % overlap, etc.
        cache_frames_in_memory: Load all frames into RAM on first worker access
                                (faster iteration, higher memory use).

    Raises:
        FileNotFoundError: the waveform, the audio flags, metadata.json, source_indices.npy,
            the blendshapes or the landmarks are missing, or there is no split file.
        ValueError: the character's frame rate is not VIDEO_FPS, its waveform was cut at
            another rate or without a recorded audio-video offset, or it has a different
            number of frames, waveform segments and audio flags.
    """

    def __init__(
        self,
        character_name: str,
        data_root: Path = _ROOT / "data/characters",
        split: str = "train",
        sample_rate: int = AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE,
        chunk_duration: float = PIPELINE_CONFIG.DEFAULT_CHUNK_DURATION_SEC,
        chunk_overlap: float = PIPELINE_CONFIG.DEFAULT_CHUNK_OVERLAP,
        cache_frames_in_memory: bool = False,
    ):
        if not 0.0 <= chunk_overlap < 1.0:
            raise ValueError(f"chunk_overlap must be in [0.0, 1.0), got {chunk_overlap}")

        self.character_path = Path(data_root) / character_name
        self.split = split
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration

        prepare = (
            "Run: python -m flash_lips.scripts.preprocessing.prepare_character "
            f"--name {character_name} --clean --video <video>"
        )

        # --- Frame rate: the character's, which the Stage 2 model must share ---
        self.video_fps = character_frame_rate(self.character_path)
        if abs(self.video_fps - AUDIO_PREDICTOR_CONFIG.VIDEO_FPS) > PIPELINE_CONFIG.FPS_TOLERANCE * self.video_fps:
            raise ValueError(
                f"{character_name} is at {self.video_fps:g} fps; the Stage 2 model predicts "
                f"{AUDIO_PREDICTOR_CONFIG.VIDEO_FPS} frames per second of audio. Prepare the "
                f"character with --target-fps {AUDIO_PREDICTOR_CONFIG.VIDEO_FPS}."
            )

        # --- Audio waveform (per-frame segments, shape: N_frames × samples_per_frame) ---
        waveform_path = self.character_path / FILES.AUDIO_DIR / FILES.WAVEFORM_FILE
        if not waveform_path.exists():
            raise FileNotFoundError(f"Pre-computed audio not found: {waveform_path}. {prepare}")
        logger.info(f"Loading audio waveform from {waveform_path}")
        self.audio_waveform = np.load(waveform_path)  # (N_frames, samples_per_frame)
        samples_per_frame = int(sample_rate / self.video_fps)
        if self.audio_waveform.shape[1] != samples_per_frame:
            raise ValueError(
                f"{waveform_path} has {self.audio_waveform.shape[1]} samples per frame, not the "
                f"{samples_per_frame} of {self.video_fps:g} fps at {sample_rate} Hz. {prepare}"
            )

        self.chunk_frames = int(chunk_duration * self.video_fps)
        self.chunk_samples = int(chunk_duration * sample_rate)

        # --- Split file (Stage 2 temporal splits preferred) ---
        split_stage2 = self.character_path / FILES.STAGE2_DIR / FILES.SPLITS_DIR / f"{split}.txt"
        split_stage1 = self.character_path / FILES.STAGE1_DIR / FILES.SPLITS_DIR / f"{split}.txt"

        if split_stage2.exists():
            split_file = split_stage2
            logger.info(f"Using Stage 2 temporal split: {split_file}")
        elif split_stage1.exists():
            split_file = split_stage1
            logger.warning(
                "Stage 2 temporal split not found — using Stage 1 random split. "
                "Run pipeline.create_stage2_splits() for better temporal continuity."
            )
        else:
            raise FileNotFoundError(
                f"No split file found for split '{split}'. "
                f"Checked: {split_stage2} and {split_stage1}"
            )

        with open(split_file) as f:
            sequences = []
            for line in f:
                line = line.strip()
                if line:
                    sequences.append([int(i) for i in line.split()])
        # The split file lists its sequences in shuffled order; chunks follow time
        self.frame_indices = sorted(i for seq in sequences for i in seq)

        logger.info(
            f"Loaded {len(self.frame_indices)} frames from "
            f"{len(sequences)} sequences ({split_file.name})"
        )

        # --- Source indices: a chunk never spans a gap in time (fail fast) ---
        source_path = self.character_path / FILES.LANDMARKS_DIR / FILES.SOURCE_INDICES_FILE
        if not source_path.exists():
            raise FileNotFoundError(
                f"Source indices not found: {source_path}. Without them a chunk can span a "
                f"stretch where face detection failed. {prepare}"
            )
        self.source_indices = np.load(source_path)
        if len(self.source_indices) != len(self.audio_waveform):
            raise ValueError(
                f"{character_name} has {len(self.source_indices)} frames but "
                f"{len(self.audio_waveform)} waveform segments. {prepare}"
            )

        # --- Each frame's audio is its own: offsets recorded, frames without audio left out ---
        require_av_offsets(self.character_path, source_videos(self.character_path))
        has_audio_path = self.character_path / FILES.AUDIO_DIR / FILES.HAS_AUDIO_FILE
        if not has_audio_path.exists():
            raise FileNotFoundError(
                f"Audio flags not found: {has_audio_path}. Re-do the audio: {audio_step_command(self.character_path)}"
            )
        has_audio = np.load(has_audio_path)
        if len(has_audio) != len(self.source_indices):
            raise ValueError(
                f"{character_name} has {len(self.source_indices)} frames but {len(has_audio)} audio "
                f"flags. Re-do the audio: {audio_step_command(self.character_path)}"
            )
        n_listed = len(self.frame_indices)
        self.frame_indices = [i for i in self.frame_indices if has_audio[i]]
        if len(self.frame_indices) < n_listed:
            logger.info(f"Left out {n_listed - len(self.frame_indices)} frames without audio")

        # --- Blendshapes (fail fast) ---
        blendshapes_path = self.character_path / "landmarks" / "blendshapes.npy"
        if not blendshapes_path.exists():
            raise FileNotFoundError(
                f"Blendshapes not found: {blendshapes_path}. "
                f"Run: python -m flash_lips.scripts.preprocessing.extract_blendshapes "
                f"--name {character_name}"
            )
        self._blendshapes = np.load(blendshapes_path)  # (N_frames, 52)
        logger.info(f"Loaded blendshapes: {self._blendshapes.shape}")

        # --- Landmarks for the mouth masks (fail fast); MaskGenerator built per worker ---
        self.landmarks_file = self.character_path / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE
        if not self.landmarks_file.exists():
            raise FileNotFoundError(
                f"Landmarks not found: {self.landmarks_file}. The lips encoder crops the "
                "mouth from the landmark mask. Run: python -m "
                f"flash_lips.scripts.preprocessing.prepare_character --name {character_name}"
            )
        self.mask_generator = None

        # --- Build chunks from continuous sequences ---
        stride = max(1, int(self.chunk_frames * (1.0 - chunk_overlap)))
        self.chunks, continuous_seqs = create_continuous_chunks(
            self.frame_indices,
            chunk_size=self.chunk_frames,
            stride=stride,
            source_indices=self.source_indices,
        )
        logger.info(
            f"{len(continuous_seqs)} continuous sequences → "
            f"{len(self.chunks)} chunks "
            f"(overlap {chunk_overlap*100:.0f}%, stride {stride} frames)"
        )

        if not self.chunks:
            raise ValueError(
                f"No chunks for '{split}' split. "
                f"Need ≥{self.chunk_frames} consecutive frames; "
                f"have {len(self.frame_indices)}."
            )

        # --- Optional frame cache (lazy-init per worker) ---
        self.cache_frames_in_memory = cache_frames_in_memory
        self._frame_cache: dict = {}
        self._cache_initialized = False

    def __len__(self) -> int:
        return len(self.chunks)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_cache(self) -> None:
        """Populate in-memory frame cache on first worker access."""
        if not self.cache_frames_in_memory or self._cache_initialized:
            return
        logger.info(f"[Worker] Caching {len(self.frame_indices)} frames in memory …")
        for idx in self.frame_indices:
            frame = self._read_frame_from_disk(idx)
            if frame is not None:
                self._frame_cache[idx] = frame
        self._cache_initialized = True
        logger.info(f"[Worker] Cached {len(self._frame_cache)} frames")

    def _read_frame_from_disk(self, frame_idx: int) -> Optional[np.ndarray]:
        """Return (H, W, 3) float32 RGB array in [0, 1], or None on failure."""
        path = self.character_path / "frames" / f"{frame_idx:06d}.png"
        bgr = cv2.imread(str(path))
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    def _load_frame(self, frame_idx: int) -> np.ndarray:
        self._ensure_cache()
        if self.cache_frames_in_memory and frame_idx in self._frame_cache:
            return self._frame_cache[frame_idx]
        frame = self._read_frame_from_disk(frame_idx)
        if frame is None:
            raise ValueError(f"Failed to load frame {frame_idx:06d}.png")
        return frame

    def _load_audio(self, chunk_frame_indices: list) -> np.ndarray:
        """Return (chunk_samples,) waveform for this chunk."""
        audio = np.concatenate([self.audio_waveform[fi] for fi in chunk_frame_indices])
        # Ensure exact length
        if len(audio) < self.chunk_samples:
            audio = np.pad(audio, (0, self.chunk_samples - len(audio)))
        return audio[: self.chunk_samples].astype(np.float32)

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def _mouth_mask(self, frame_idx: int) -> torch.Tensor:
        """(1, H, W) mouth mask of a frame, built as VisualEditorDataset builds it."""
        if self.mask_generator is None:
            from ..training.mask_generator import MaskGenerator
            self.mask_generator = MaskGenerator(
                image_size=(PIPELINE_CONFIG.DEFAULT_FACE_SIZE, PIPELINE_CONFIG.DEFAULT_FACE_SIZE),
                landmarks=np.load(self.landmarks_file),
            )
        return self.mask_generator.create_mouth_mask(frame_idx)

    def __getitem__(self, idx: int) -> dict:
        chunk = self.chunks[idx]
        frames = np.stack([self._load_frame(fi) for fi in chunk])  # (T, H, W, 3)
        audio = self._load_audio(chunk)
        blendshapes = np.stack([self._blendshapes[fi] for fi in chunk])  # (T, 52)
        return {
            "audio": torch.from_numpy(audio),
            "frames": torch.from_numpy(frames),
            "blendshapes": torch.from_numpy(blendshapes).float(),
            "mouth_masks": torch.stack([self._mouth_mask(fi) for fi in chunk]),  # (T, 1, H, W)
        }
