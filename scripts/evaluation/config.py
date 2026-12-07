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


SYNC_CONFIG = SyncConfig()
MOUTH_CONFIG = MouthConfig()
SEAM_CONFIG = SeamConfig()
IMAGE_CONFIG = ImageQualityConfig()
