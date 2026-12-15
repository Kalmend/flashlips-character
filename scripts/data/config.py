"""
Configuration constants for character data preparation pipeline.

Centralizes magic numbers, file paths, and default values.
"""

from dataclasses import dataclass
from typing import Tuple

# What FaceExtractor fits each frame's similarity transform on (preprocessing/face_extraction.py):
# - five_points: InsightFace's five detector points (the eye centres, the nose tip and the
#   two mouth corners) onto a fixed template, least-median (cv2.LMEDS). The mouth corners
#   drop as the mouth opens, so the face's scale in the crop follows the opening (EX-24).
# - stable_points: the 106-point landmarks that do not move with the mouth
#   (PipelineConfig.STABLE_LANDMARK_IDX) onto fixed positions (STABLE_LANDMARKS_NORMALIZED),
#   least squares.
FACE_ALIGNMENT_FIVE_POINTS = "five_points"
FACE_ALIGNMENT_STABLE_POINTS = "stable_points"
FACE_ALIGNMENTS = (FACE_ALIGNMENT_FIVE_POINTS, FACE_ALIGNMENT_STABLE_POINTS)


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for the data preparation pipeline."""
    
    # Face extraction
    DEFAULT_FACE_SIZE: int = 256
    DEFAULT_DET_SIZE: Tuple[int, int] = (640, 640)
    DEFAULT_FACE_MODEL: str = "buffalo_l"
    MIN_FACE_CONFIDENCE: float = 0.8  # Reject detections below this threshold
    DEFAULT_FACE_ALIGNMENT: str = FACE_ALIGNMENT_FIVE_POINTS
    
    # Landmark configuration
    # Using InsightFace native 106-point format (no conversion needed)
    N_LANDMARKS: int = 106       # Active landmark format
    N_LANDMARKS_5: int = 5       # Used for face alignment
    
    # Eye, nose and lip points of InsightFace's 106-point format, drawn on public faces
    # and checked by eye (scripts/tests/data/insightface_106_landmarks.json)
    LEFT_EYE_OUTER_IDX: int = 35   # outer corner of the eye on the image's left
    RIGHT_EYE_OUTER_IDX: int = 93  # outer corner of the eye on the image's right
    LEFT_EYE_INNER_IDX: int = 39   # inner corner of the eye on the image's left
    RIGHT_EYE_INNER_IDX: int = 89  # inner corner of the eye on the image's right
    # The top of the nose bridge, between the eyes: its centre, then beside it on the
    # image's left and right
    NOSE_BRIDGE_TOP_IDX: Tuple[int, ...] = (72, 75, 81)
    # The points that do not move with the mouth: the four eye corners and the top of the
    # nose bridge. Not the eyelids, which move with blinks, nor the nose below the bridge's
    # top, which moves with the opening (EX-24, Step 1)
    STABLE_LANDMARK_IDX: Tuple[int, ...] = (
        LEFT_EYE_OUTER_IDX, LEFT_EYE_INNER_IDX, RIGHT_EYE_INNER_IDX, RIGHT_EYE_OUTER_IDX,
        *NOSE_BRIDGE_TOP_IDX,
    )
    # Where the stable_points alignment puts STABLE_LANDMARK_IDX (in that order), as (x, y)
    # fractions of the crop's size: their mean position in the five-point crops of
    # obama_bench_train's training split (5,688 frames, split SHA-256 7d724e5a…), so that the
    # face sits where the five-point fit puts it on average and the fixed editor region keeps
    # its place. They are this character's; another face would want its own. Printed by:
    #   python -m flash_lips.scripts.evaluation.alignment target --train data/characters/obama_bench_train
    STABLE_LANDMARKS_NORMALIZED: Tuple[Tuple[float, float], ...] = (
        (0.245327, 0.362742),
        (0.396271, 0.361065),
        (0.592875, 0.359886),
        (0.739290, 0.359912),
        (0.498500, 0.330914),
        (0.439005, 0.361283),
        (0.556236, 0.360479),
    )
    # The points around each eye (corners, lids and centre), on the image's left and right
    LEFT_EYE_IDX: Tuple[int, ...] = tuple(range(33, 43))
    RIGHT_EYE_IDX: Tuple[int, ...] = tuple(range(87, 97))
    NOSE_TIP_IDX: int = 86
    # The nose's points in order around it: the bridge's top (72), down the image's left side
    # past the wing (77) to the centre of the base (80), and up the right side past its wing (83)
    # to the bridge (81). The tip (86) and the bridge's middle (73, 74) lie inside the polygon
    # (mask_generator.nose_notch)
    NOSE_POLYGON: Tuple[int, ...] = (72, 75, 76, 77, 78, 79, 80, 85, 84, 83, 82, 81)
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

    # The face's outline: BOTTOM_CHIN_INDEX and the points up both sides of the face to the
    # temples (evaluation/alignment.py placement centres it and keeps the chin in the crop)
    FACE_OUTLINE_START: int = 0
    FACE_OUTLINE_END: int = 33  # Exclusive (covers 0-32)
    # The same points in order around the face: down the image's left side from the temple
    # (1, 9-16, 2-8), the chin (0), and up the right side (24-18, 32-25, 17). As a polygon
    # they close across the top at about eye level (mask_generator.lower_head)
    FACE_OUTLINE_POLYGON: Tuple[int, ...] = (
        1, *range(9, 17), *range(2, 9), 0, *range(24, 17, -1), *range(32, 24, -1), 17)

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
    # Source indices left unused between two videos of a character, so that no frame of
    # one video is consecutive with a frame of another (a chunk never spans two videos)
    VIDEO_SOURCE_INDEX_GAP: int = 1
    # An audio track may end this many frames before its video's last frame: AAC encoders
    # trim the tail (the AD-NeRF Obama clip's audio ends 43 ms early). A frame whose audio
    # window is not wholly inside the track has no audio
    MAX_AUDIO_SHORTFALL_FRAMES: int = 2

    # ===== Audio-video offset of each source video (DA-02) =====
    # The video at the target rate is read in spans; in each, S3FD's face tracks are cut
    # into windows at every break (a cut, a face missing for over a second), and SyncNet
    # (EX-01's port) scores each window against its audio with ±15 frames of context. The
    # median offset of the confident windows is the video's offset, trusted only under the
    # conditions below. Calibrated on the AD-NeRF Obama clip (DA-02, "Thresholds")
    # A span is as long as the longest window: long enough for a sharp minimum (120
    # SyncNet windows), short enough that a pause spoils only its own window
    AV_SYNC_SPAN_SECONDS: float = 5.0
    # A five-minute address has about 60 spans; 24 spread evenly over it show agreement
    # and drift as well (12 per half) in 40% of the time. S3FD on every frame of a span is
    # most of the cost (about 2 s of 2.6 s per span on a laptop RTX 1000 Ada)
    AV_SYNC_MAX_SPANS: int = 24
    # The shortest face-track piece scored as a window. Shorter pieces score speech that
    # is not theirs (a face on screen that is not the speaker's) as high as their own: on
    # the Obama clip's train part, 1 s windows against speech from 4 s away reach Sync-C 10
    AV_SYNC_MIN_TRACK_SECONDS: float = 2.0
    # A window counts when its Sync-C (median minus minimum distance over the offsets)
    # reaches this. On the Obama clip's train part (290 s), against their own audio:
    # 5 s windows 5.9 to 10.4 (57), 2 s windows 93% at 5 or more (134 of 144). Against
    # speech from 4 s and 11 s away: 5 s windows at most 4.2 (114), 2 s windows 4 of 288 at
    # 5 or more (3.0 lets 23% of them through); silence scores 0, noise under 1
    AV_SYNC_MIN_CONFIDENCE: float = 5.0
    # Fewer confident windows cannot show agreement or drift: with 3, one stray window
    # already leaves 67%. The 29 s test part has 5 windows
    AV_SYNC_MIN_WINDOWS: int = 4
    # This fraction of the confident windows must lie within AV_SYNC_AGREEMENT_FRAMES of
    # the median. Every window of the Obama clip gives the same offset; 80% leaves room for
    # a window spoilt by a cut or a pause, while a window that found nothing falls within
    # ±1 of a given offset only 3 times in 31
    AV_SYNC_AGREEMENT_FRAMES: int = 1
    AV_SYNC_MIN_AGREEMENT: float = 0.8
    # Drift: the medians of the first and the second half of the confident windows (in
    # time order) may differ by at most this; one offset cannot correct more
    AV_SYNC_MAX_DRIFT_FRAMES: int = 1
    # The median must lie this far inside SyncNet's ±15-frame search: an offset at its edge
    # may be a larger one cut off by the search, and the ±1 agreement band must fit inside
    AV_SYNC_EDGE_MARGIN_FRAMES: int = 2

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
    # A fixed editor mask (models/editor_mask.py), beside the latents, each file named by
    # the mask's name ("fixed", "fixed_raised16", ...): its region, the latents of the
    # frames masked with it (and of the mirrored frames), and the record that ties them to
    # the region and to the training split it was made from (data/editor_mask_files.py)
    EDITOR_MASK_REGION_PATTERN: str = "editor_mask_{}.npy"
    LATENTS_MASKED_REGION_PATTERN: str = "latents_masked_{}.npy"
    LATENTS_MASKED_REGION_FLIPPED_PATTERN: str = "latents_masked_{}_flipped.npy"
    EDITOR_MASK_RECORD_PATTERN: str = "editor_mask_{}.json"
    # A fixed mask's region taken from another prepared character (editor_mask_files.borrow_region):
    # where it came from, and the character's frames whose mouth-and-jaw hull leaves it, which
    # no split may hold
    EDITOR_MASK_SOURCE_PATTERN: str = "editor_mask_{}_source.json"
    EDITOR_MASK_OUTSIDE_PATTERN: str = "editor_mask_{}_outside.txt"
    # Latents encoded by training on first use (data/latent_cache.py, training.latent_cache),
    # under the latents directory: the frames' (shared by every editor mask) and the frames
    # masked with a fixed editor mask's region, by the mask's name
    LATENT_CACHE_DIR: str = "cache"
    LATENT_CACHE_FULL: str = "full"
    LATENT_CACHE_MASKED_PATTERN: str = "masked_{}"

    # Data files
    LANDMARKS_FILE: str = "landmarks.npy"
    BLENDSHAPES_FILE: str = "blendshapes.npy"  # (N_frames, 52) MediaPipe blendshapes, one row per frame stem
    BLENDSHAPE_NAMES_FILE: str = "blendshapes_names.json"  # column names of blendshapes.npy
    CONFIDENCES_FILE: str = "confidences.npy"
    SOURCE_INDICES_FILE: str = "source_indices.npy"  # Maps output frame → source video frame
    # (N_frames, 2, 3) each frame's similarity transform from its source video frame's
    # pixels to the crop's (the paste-back inverts it), and (N_frames, 5, 2) InsightFace's
    # five detector points in the source frame's pixels
    TRANSFORMS_FILE: str = "transforms.npy"
    KEYPOINTS_FILE: str = "keypoints.npy"
    MEL_SPECTROGRAMS_FILE: str = "mel_spectrograms.npy"
    WAVEFORM_FILE: str = "waveform_16khz.npy"  # (N_frames, samples per frame) Stage 2 audio
    # (N_frames,) bool: the frame's audio window lies wholly inside its video's audio track
    HAS_AUDIO_FILE: str = "has_audio.npy"
    METADATA_FILE: str = "metadata.json"
    # A character merged from others (preprocessing/merge_characters.py): what it was merged
    # from and how; beside metadata.json
    MERGE_RECORD_FILE: str = "merge.json"
    REFERENCE_INDICES_FILE: str = "reference_indices.txt"
    
    # Split files
    TRAIN_SPLIT: str = "train.txt"
    VAL_SPLIT: str = "val.txt"
    TEST_SPLIT: str = "test.txt"
    # Beside the splits when they hold out whole videos (tools/address_splits.py): which
    # videos each split has, how they were drawn, the frames left out, and the training
    # subsets written from them
    SPLIT_VIDEOS_FILE: str = "split_videos.json"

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
