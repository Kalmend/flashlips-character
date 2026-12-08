"""
Constants of the evaluation harness.

Each group names the published definition it follows; the values are those of the
reference implementations, so that the numbers compare with the papers' tables.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class SyncConfig:
    """LSE-C / LSE-D (Sync-C / Sync-D) as computed by joonson/syncnet_python, the scorer
    of Wav2Lip's `evaluation/` and of the NeRF papers' Sync columns."""

    # Public SyncNet weights (Chung & Zisserman 2016), from syncnet_python's download_model.sh
    WEIGHTS_URL: str = "http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model"
    WEIGHTS_SHA256: str = "961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442"
    # S3FD face detector of syncnet_python's run_pipeline.py
    S3FD_WEIGHTS_URL: str = "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/sfd_face.pth"
    S3FD_WEIGHTS_SHA256: str = "d54a87c2b7543b64729c9a25eafd188da15fd3f6e02f0ecec76ae1b30d86c491"

    # SyncNet was trained on 25 fps video and 16 kHz audio; 640 samples per video frame
    FPS: int = 25
    SAMPLE_RATE: int = 16000
    # Offset search of ±15 frames: run_syncnet.py's default, used by Wav2Lip's evaluation
    VSHIFT: int = 15
    BATCH_SIZE: int = 20
    # Video windows of 5 frames against 20 MFCC frames (4 per video frame at 100 Hz)
    WINDOW_FRAMES: int = 5

    # run_pipeline.py: face detection, tracking and the 224-px crop
    FACEDET_SCALE: float = 0.25
    FACEDET_CONFIDENCE: float = 0.9
    FACEDET_NMS_IOU: float = 0.1
    TRACK_IOU: float = 0.5
    TRACK_MAX_MISSED: int = 25
    MIN_FACE_SIZE: int = 100
    SMOOTH_KERNEL: int = 13
    CROP_SCALE: float = 0.40
    CROP_SIZE: int = 224
    CROP_PAD_VALUE: int = 110


@dataclass(frozen=True)
class MouthConfig:
    """Mouth landmarks from FAN (face_alignment, 2D, 68 points in the iBUG 300-W order),
    the landmark model of RAD-NeRF's, ER-NeRF's and TalkingGaussian's LMD."""

    # LMD: the 20 mouth points, each set centred on its mean (RAD-NeRF LMDMeter, region='mouth')
    MOUTH_START: int = 48
    MOUTH_END: int = 68  # exclusive
    # Mouth opening: inner-lip gap between the three upper and the three lower inner-lip
    # points, over the distance between the outer eye corners
    INNER_UPPER: Tuple[int, ...] = (61, 62, 63)
    INNER_LOWER: Tuple[int, ...] = (67, 66, 65)
    EYE_OUTER_LEFT: int = 36
    EYE_OUTER_RIGHT: int = 45


@dataclass(frozen=True)
class SeamConfig:
    """Seam colour: CIE L*a*b* difference between output and source in bands of skin on
    both sides of the editor's mouth-mask edge (LANDSCAPE §7.1 items 1 and 7)."""

    # Width of each band; AUDIT E02 measured the masked-encode bleed within 8 px of the mask
    BAND_PX: int = 8
    # Pixels of the lips themselves stay out of the inner band: the tight lips mask grown by this
    LIPS_MARGIN_PX: int = 8
    # Skin anchors as in VidDub's colour harmonisation: L outside 35-235 (8-bit L) is not skin
    L_MIN: float = 35.0 / 255.0 * 100.0
    L_MAX: float = 235.0 / 255.0 * 100.0


@dataclass(frozen=True)
class ImageQualityConfig:
    """PSNR, SSIM and LPIPS on self-driven frames (RAD-NeRF / TalkingGaussian meters)."""

    # LPIPS with AlexNet features, inputs in [0, 1] normalised to [-1, 1]
    LPIPS_NET: str = "alex"
    # SSIM of Wang et al. 2004: Gaussian window sigma 1.5, population covariance
    SSIM_SIGMA: float = 1.5
    LPIPS_BATCH: int = 32


@dataclass(frozen=True)
class MediaPipeMouthConfig:
    """Mouth opening on MediaPipe FaceLandmarker's 478-point face mesh: the same measure as
    MOUTH_CONFIG's (inner-lip gap over the outer-eye-corner distance), read by a second
    landmarker. EX-21 uses it to judge the realised opening of a warped mouth, so that FAN
    is not the only judge of a warp the harness's own code made; the scorer reports it
    beside FAN's as a secondary reading (score.py says why it is secondary)."""

    # Inner-lip points of the canonical mesh paired top to bottom (lipsUpperInner and
    # lipsLowerInner): left of centre, centre, right of centre
    INNER_UPPER: Tuple[int, ...] = (82, 13, 312)
    INNER_LOWER: Tuple[int, ...] = (87, 14, 317)
    EYE_OUTER_LEFT: int = 33
    EYE_OUTER_RIGHT: int = 263


@dataclass(frozen=True)
class BlurMatchConfig:
    """FAN's mouth opening against a target blurred to the output's mouth sharpness: EX-21's
    proposal (a) (docs/tickets/experiments/tickets/EX-21-do-the-metrics-measure-what-they-claim).
    FAN reads a blurred mouth as a closing one (opening ratio 0.987, 0.961 and 0.809 at σ 1,
    2 and 4 px of EX-21's mouth blur, perturbations.blur_mouth), so a soft output reads
    muted for its softness alone.

    The sharpness is the mean squared Laplacian of the grey image over the tight lips mask
    (MaskGenerator.create_lips_mask: the convex hull of the 20 InsightFace lip points,
    outer and inner contour, dilated by about 6 px; lips, teeth and the inside of the
    mouth), where FAN's inner-lip points sit, of the pixels the blur reaches in full (the
    mouth mask less its feathered band, VALIDITY_CONFIG.FEATHER_PX inside its edge; on
    obama_bench_test that is the whole lips mask). Over the whole mouth mask the skin, which
    the editor keeps sharper than the lips, dilutes it: EX-02's Stage 1 outputs are 0.52-0.54
    of the truth's sharpness in the lips mask self-driven and 0.66-0.69 in the mouth mask.
    And the mouth mask's feathered band keeps its texture under the blur, so there the
    sharpness stops falling near σ 3 px (0.105 of the truth's at 3 px, 0.098 at 4, 0.096 at
    6, 0.097 at 8) and softer mouths could not be placed; in the lips mask it keeps falling
    (0.024, 0.014, 0.0090, 0.0076).

    Cross-driven, the lips mask is the edited frame's: the output's mouth takes the driver's
    shape, so where it opens wider than the edited frame's, part of its lips lies outside
    the mask."""

    # Blur levels (px) of the calibration, from 0, rising. OpenCV's 8-bit Gaussian leaves
    # the frames nearly as they are up to σ 0.3 (obama_bench_test: 0.9998 of the truth's
    # lips sharpness at 0.3), and the sharpness falls steeply from there (0.97 at 0.35, 0.73
    # at 0.5, 0.46 at 0.75), so the levels are dense there. The largest is EX-21's largest,
    # the strongest blur FAN was measured under: a mouth softer than the truth at that level
    # gets no blur-matched numbers.
    SIGMAS: Tuple[float, ...] = (0.0, 0.35, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)
    # Laplacian aperture (cv2.Laplacian ksize)
    LAPLACIAN_KSIZE: int = 3


@dataclass(frozen=True)
class ValidityConfig:
    """EX-21: the perturbation matrix that checks each metric on real footage, and its pass
    criteria (docs/tickets/experiments/tickets/EX-21-do-the-metrics-measure-what-they-claim)."""

    # Levels of each change, in the order the ticket lists them
    WARP_FACTORS: Tuple[float, ...] = (0.5, 0.7, 0.85, 1.0, 1.15)
    COLOUR_SHIFTS: Tuple[float, ...] = (0.0, 1.0, 2.0, 4.0, 8.0)
    AUDIO_DELAYS: Tuple[int, ...] = (0, 1, 2, 4, 8, 20)
    REPLACED_FRACTIONS: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    BLUR_SIGMAS: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 4.0)
    JPEG_QUALITIES: Tuple[int, ...] = (95, 75, 50, 30, 15)
    FREEZE_PERIODS: Tuple[int, ...] = (1, 2, 3, 5, 10)

    # The colour shift's direction in L*a*b* (unit length): darker, redder and yellower, the
    # direction of the generated skin's error in EX-01's smoke run (L* down)
    COLOUR_DIRECTION: Tuple[float, float, float] = (-2.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0)
    # Other speech replaces whole 1-s blocks (25 frames)
    REPLACEMENT_BLOCK_FRAMES: int = 25
    # Blur and freeze blend into the mouth mask over this many pixels inside its edge
    FEATHER_PX: int = 8
    # The warp scales a box around the lips (their landmarks, scaled, plus this margin)
    # exactly, and falls off smoothly to nothing at the mouth mask's edge
    WARP_CORE_MARGIN_PX: int = 3
    # The noise floor's second capture: every channel of every pixel moved by -1, 0 or +1
    DITHER_LEVELS: int = 1

    # Moving-block bootstrap over frames: 2-s blocks, since neighbouring frames are correlated
    BOOTSTRAP_BLOCK_FRAMES: int = 50
    BOOTSTRAP_RESAMPLES: int = 1000
    INTERVAL: Tuple[float, float] = (2.5, 97.5)
    SEED: int = 0

    # Pass criterion 2, as written in the ticket before the matrix ran
    OPENING_TOLERANCE: float = 0.05        # opening ratio against MediaPipe's realised factor
    SEAM_RELATIVE_TOLERANCE: float = 0.15  # seam ΔE against the injected shift ...
    SEAM_ABSOLUTE_TOLERANCE: float = 0.3   # ... or this, whichever is larger
    OFFSET_TOLERANCE_FRAMES: int = 1
    # The offset is an integer: a noise floor narrower than one frame is read as one frame
    OFFSET_RESOLUTION_FRAMES: int = 1

    # Contact sheets: frames at these percentiles of the clip's FAN opening (closed, half
    # open, wide open), cropped to the lower face (rows, columns of the 256-px crop)
    CONTACT_PERCENTILES: Tuple[float, ...] = (5.0, 50.0, 95.0)
    CONTACT_ROWS: Tuple[int, int] = (140, 256)
    CONTACT_COLUMNS: Tuple[int, int] = (48, 208)


SYNC_CONFIG = SyncConfig()
MOUTH_CONFIG = MouthConfig()
SEAM_CONFIG = SeamConfig()
IMAGE_CONFIG = ImageQualityConfig()
MEDIAPIPE_MOUTH_CONFIG = MediaPipeMouthConfig()
BLUR_MATCH_CONFIG = BlurMatchConfig()
VALIDITY_CONFIG = ValidityConfig()
