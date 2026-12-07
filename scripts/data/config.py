"""
Configuration constants for character data preparation pipeline.

Centralizes magic numbers, file paths, and default values.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the data preparation pipeline."""
    
    # Face extraction
    DEFAULT_FACE_SIZE: int = 256
    DEFAULT_DET_SIZE: Tuple[int, int] = (640, 640)
    DEFAULT_FACE_MODEL: str = "buffalo_l"
    MIN_FACE_CONFIDENCE: float = 0.8  # Reject detections below this threshold
    
    # Landmark configuration
    # Using InsightFace native 106-point format (no conversion needed)
    N_LANDMARKS: int = 106       # Active landmark format
    N_LANDMARKS_5: int = 5       # Used for face alignment
    
    # Eye, nose and lip points of InsightFace's 106-point format, drawn on public faces
    # and checked by eye (scripts/tests/data/insightface_106_landmarks.json)
    LEFT_EYE_OUTER_IDX: int = 35   # outer corner of the eye on the image's left
    RIGHT_EYE_OUTER_IDX: int = 93  # outer corner of the eye on the image's right
    NOSE_TIP_IDX: int = 86
    UPPER_LIP_CENTER_IDX: int = 62  # centre of the upper lip's inner edge
    LOWER_LIP_CENTER_IDX: int = 60  # centre of the lower lip's inner edge
    
    # Mouth region landmarks for 106-point format (InsightFace)
    # Visually verified from test_character data: indices 52-71 cover the full mouth
    # (outer and inner lip contours)
    MOUTH_ALL_START: int = 52
    MOUTH_ALL_END: int = 72  # Exclusive (covers 52-71 inclusive, 20 points total)
    
    # Chin landmarks to include in mouth mask (verified from landmark visualization)
    BOTTOM_CHIN_INDEX: int = 0  # Bottom center of chin (single point)
    CHIN_LANDMARKS_START: int = 4
    CHIN_LANDMARKS_END: int = 9  # Exclusive (covers 4-8 inclusive, left side)
    
    # Right side of face to include in mouth mask
    RIGHT_FACE_START: int = 20
    RIGHT_FACE_END: int = 25  # Exclusive (covers 20-24 inclusive, right side)
    
    INCLUDE_CHIN_IN_MOUTH_MASK: bool = True  # Enable chin/face side inclusion
    
    # Audio extraction
    DEFAULT_N_MELS: int = 80
    DEFAULT_SAMPLE_RATE: int = 16000
    DEFAULT_N_FFT: int = 1024
    DEFAULT_HOP_LENGTH: int = 160  # 10ms at 16kHz
    DEFAULT_FMIN: float = 0.0
    DEFAULT_FMAX: float = 8000.0
    DEFAULT_MIN_DB: float = -80.0
    
    # Video processing. Frames are kept at the target rate by dropping whole frames, so a
    # source must run at a whole multiple of it, within FPS_TOLERANCE (relative)
    DEFAULT_TARGET_FPS: float = 25.0
    FPS_TOLERANCE: float = 0.001
    
    # Reference selection
    DEFAULT_N_REFERENCES: int = 200
    DEFAULT_REFERENCE_METHOD: str = "kmeans"
    
    # Mask dilation (expands mask beyond landmark hull to ensure full coverage)
    # Increase these if mouth extends beyond landmarks (large lips, open mouth)
    MASK_DILATION_KERNEL_SIZE: int = 5    # Size of dilation kernel
    MASK_DILATION_ITERATIONS: int = 10     # Number of dilation iterations
    # Total expansion: ~18 pixels (6 * 3), adjust if needed for character
    
    # Mask offset (shifts mask after generation to compensate for landmark bias)
    # Positive values shift DOWN (useful if landmarks are biased high on full lips)
    MASK_VERTICAL_OFFSET: int = 0 # Pixels to shift mask vertically (0 = no shift)
    
    # Lips mask (tighter than mouth mask, for L_lips loss per FlashLips paper)
    # Uses same landmarks but with minimal dilation for precise lip coverage; its
    # minimum area τ_lips is VISUAL_EDITOR_CONFIG.LIPS_MASK_THRESHOLD
    LIPS_MASK_DILATION_KERNEL_SIZE: int = 5   # Smaller kernel for tight lips mask
    LIPS_MASK_DILATION_ITERATIONS: int = 3     # Minimal dilation
    
    # Train/val/test splits (Stage 1): whole segments of consecutive frames go to val
    # and test, and no training frame lies within SPLIT_GAP_SECONDS of a val or test
    # frame, so validation is not a near-copy of a neighbouring training frame
    DEFAULT_VAL_RATIO: float = 0.1
    DEFAULT_TEST_RATIO: float = 0.05
    DEFAULT_RANDOM_SEED: int = 42
    SPLIT_SEGMENT_SECONDS: float = 5.0
    SPLIT_GAP_SECONDS: float = 1.0
    
    # ===== Audio Quality Detection (Stage 2) =====
    # WebRTC VAD settings (production-grade voice activity detection)
    WEBRTC_AGGRESSIVENESS: int = 2  # 0-3, higher = more aggressive at filtering
    WEBRTC_FRAME_DURATION_MS: int = 30  # Must be 10, 20, or 30ms for WebRTC
    
    # Sequence splitting (Stage 2 temporal splits)
    MAX_SILENCE_GAP_FRAMES: int = 10  # ~0.4s at 25fps - break sequences at silence
    MIN_SPEECH_DURATION_FRAMES: int = 25  # ~1s at 25fps - min valid sequence
    MIN_SEQUENCE_LENGTH_STAGE2: int = 50  # 2 seconds minimum for Stage 2 training
    
    # Stage 2 training chunk defaults
    DEFAULT_CHUNK_DURATION_SEC: float = 2.0  # Duration of training chunks in seconds
    DEFAULT_CHUNK_OVERLAP: float = 0.0  # Overlap fraction (0.0-0.9). 0.5 = 50% overlap = 2x chunks


@dataclass(frozen=True)
class FileNames:
    """Standard file names used in the output structure."""
    
    # Shared directories (used by both stages)
    FRAMES_DIR: str = "frames"
    AUDIO_DIR: str = "audio"
    LANDMARKS_DIR: str = "landmarks"
    
    # Stage-specific directories
    STAGE1_DIR: str = "stage1"
    STAGE2_DIR: str = "stage2"
    
    # Stage 1 subdirectories (within stage1/)
    REFERENCE_DIR: str = "reference_pool"
    SPLITS_DIR: str = "splits"

    # Pre-computed VAE latents (precompute_latents.py), one row per frame stem:
    # the frame, the frame with its mouth zeroed, and the same two of the mirrored frame
    LATENTS_DIR: str = "latents"
    LATENTS_FILE: str = "latents.npy"
    LATENTS_MASKED_FILE: str = "latents_masked.npy"
    LATENTS_FLIPPED_FILE: str = "latents_flipped.npy"
    LATENTS_MASKED_FLIPPED_FILE: str = "latents_masked_flipped.npy"

    # Data files
    LANDMARKS_FILE: str = "landmarks.npy"
    BLENDSHAPE_NAMES_FILE: str = "blendshapes_names.json"  # column names of blendshapes.npy
    CONFIDENCES_FILE: str = "confidences.npy"
    SOURCE_INDICES_FILE: str = "source_indices.npy"  # Maps output frame → source video frame
    MEL_SPECTROGRAMS_FILE: str = "mel_spectrograms.npy"
    WAVEFORM_FILE: str = "waveform_16khz.npy"  # (N_frames, samples per frame) Stage 2 audio
    METADATA_FILE: str = "metadata.json"
    REFERENCE_INDICES_FILE: str = "reference_indices.txt"
    
    # Split files
    TRAIN_SPLIT: str = "train.txt"
    VAL_SPLIT: str = "val.txt"
    TEST_SPLIT: str = "test.txt"
    
    # Frame naming
    FRAME_PATTERN: str = "{:06d}.png"
    REFERENCE_PATTERN: str = "ref_{:03d}.png"


# Video file extensions (lowercase, with dot)
VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})

# Audio file extensions (lowercase, with dot)
AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".flac", ".m4a", ".ogg"})


# Global singleton instance
PIPELINE_CONFIG = PipelineConfig()
# Global singleton instances
CONFIG = PipelineConfig()
FILES = FileNames()
