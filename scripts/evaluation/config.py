"""
Constants of the evaluation harness.

Each group names the published definition it follows; the values are those of the
reference implementations, so that the numbers compare with the papers' tables.
"""

from dataclasses import dataclass
from typing import Tuple

from ..data.config import CONFIG as PIPELINE_CONFIG
from ..models.editor_mask import FIXED_REGIONS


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
    # cuDNN's flags held on every call of FAN's networks (landmarks.FanLandmarks).
    # face_alignment turns the benchmark mode on, in which cuDNN times its algorithms in each
    # process and may pick ones that round differently. With it off the face boxes repeat
    # exactly between processes and the landmarks flip about a third as often, at no cost
    # in speed; deterministic algorithms add nothing (DA-04, 2026-12-13)
    CUDNN_BENCHMARK: bool = False
    CUDNN_DETERMINISTIC: bool = False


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
class MouthPoints:
    """One landmarker's points for the mouth's shape (scripts/evaluation/mouth_metrics.py).

    INNER_UPPER, INNER_LOWER, EYE_OUTER_LEFT, EYE_OUTER_RIGHT: the opening's points
        (MOUTH_CONFIG's or MEDIAPIPE_MOUTH_CONFIG's).
    CORNERS: the outer mouth corners, whose distance is the width.
    OUTER_TOP_BOTTOM: the outer lip's top and bottom midpoints, whose distance is the
        height in the width over height: it never closes, unlike the inner gap.
    INNER_CONTOUR, OUTER_CONTOUR: the inner and outer lip contours, each in order round
        its polygon.
    STABLE: the eye corners and the nose bridge, which the mouth does not move: the
        similarity transform that carries one face onto another is fitted on them. The
        nose tip and nostrils are left out, because a fixed editor mask (the union of a
        character's mouth masks, EX-22) can reach them.
    """
    INNER_UPPER: Tuple[int, ...]
    INNER_LOWER: Tuple[int, ...]
    EYE_OUTER_LEFT: int
    EYE_OUTER_RIGHT: int
    CORNERS: Tuple[int, int]
    OUTER_TOP_BOTTOM: Tuple[int, int]
    INNER_CONTOUR: Tuple[int, ...]
    OUTER_CONTOUR: Tuple[int, ...]
    STABLE: Tuple[int, ...]


@dataclass(frozen=True)
class MouthDetailConfig:
    """The mouth against its target by more than its opening: shape, motion, appearance and
    SyncNet's view of it (docs/tickets/experiments/tickets/EX-23-the-mouth-against-the-drivers-by-more-than-its-opening;
    scripts/evaluation/mouth_metrics.py)."""

    # MediaPipe's mouth blendshapes (names as the model reports them, its category_name)
    BLENDSHAPES: Tuple[str, ...] = (
        "jawOpen", "mouthClose", "mouthFunnel", "mouthPucker",
        "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
        "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
        "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight",
        "mouthUpperUpLeft", "mouthUpperUpRight", "mouthLeft", "mouthRight",
    )
    # A coefficient whose spread over the target's frames is under this (standard deviation
    # on the coefficient's 0-1 scale) is left out of the means: its correlation and spread
    # ratio would be MediaPipe's noise. On obama_bench_test 6 of the 20 are under it
    # (mouthClose 0.0075, mouthShrugUpper 0.0056, mouthRollLower 0.0047, mouthLeft 0.0032,
    # mouthShrugLower 0.0021, mouthRight 0.0011); the next is mouthPressRight at 0.017
    BLENDSHAPE_MIN_STD: float = 0.01

    # Lag: the shifts searched, in frames either way
    LAG_MAX_FRAMES: int = 10
    # Peaks: this percentile of the opening, output over target
    PEAK_PERCENTILE: float = 95.0
    # Closures: lips count as sealed when the opening is under CLOSURE_FRACTION of the
    # clip's own PEAK_PERCENTILE opening, by the same landmarker: set on the clip, so that
    # it follows the landmarker's scale and the speaker's. A frame whose lips MediaPipe
    # reads as sealed shows no teeth and no cavity: its inner contour still encloses the
    # lip seam (27-140 px² on obama_bench_test's sealed frames, median 66; an open mouth's
    # 76-650), whose dark pixels would count as cavity
    CLOSURE_FRACTION: float = 0.1

    # Inside MediaPipe's inner-lip contour, in CIE L*a*b* (D65): teeth are bright and
    # unsaturated, the cavity dark. On obama_bench_test the inner-mouth pixels' L* runs from
    # 4 to 66 (5th to 95th percentile) with the lips' mode near 31 and chroma 12-25; 12% of
    # them are teeth by this rule and 25% cavity
    TEETH_L_MIN: float = 50.0
    TEETH_CHROMA_MAX: float = 20.0
    CAVITY_L_MAX: float = 15.0
    # The polygons are drawn with sub-pixel vertices (cv2.fillPoly's shift)
    POLYGON_SHIFT_BITS: int = 4
    # SSIM in the mask: the map is computed on the mask's bounding box grown by this, more
    # than the Gaussian window's reach (3.5 σ), so every pixel inside reads as on the frame
    SSIM_BOX_MARGIN_PX: int = 8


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
    # EX-23's change: the mouth region of frame t taken from frame t - k
    LAG_FRAMES: Tuple[int, ...] = (0, 1, 2, 4)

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
    # The offset and the lag are integers: a noise floor narrower than one frame is read as
    # one frame
    OFFSET_RESOLUTION_FRAMES: int = 1
    # EX-23, written before its matrix ran: the lag metric within this of the injected lag,
    # and the lips' ΔE within the seam's tolerances of the injected colour shift
    LAG_TOLERANCE_FRAMES: int = 1

    # Contact sheets: frames at these percentiles of the clip's FAN opening (closed, half
    # open, wide open), cropped to the lower face (rows, columns of the 256-px crop)
    CONTACT_PERCENTILES: Tuple[float, ...] = (5.0, 50.0, 95.0)
    CONTACT_ROWS: Tuple[int, int] = (140, 256)
    CONTACT_COLUMNS: Tuple[int, int] = (48, 208)


@dataclass(frozen=True)
class MouthGainConfig:
    """EX-09: the Stage 1 editor driven with the mouth pushed past its usual range
    (docs/tickets/experiments/tickets/EX-09-can-the-editor-open-the-mouth-wider;
    scripts/evaluation/gain.py)."""

    # The ticket's jaw and mouth blendshapes, as shell patterns over the column names of
    # blendshapes.npy (blendshapes_names.json: MediaPipe's category names); each pattern
    # must match at least one name
    MOUTH_BLENDSHAPES: Tuple[str, ...] = (
        "jawOpen", "mouthFunnel", "mouthPucker", "mouthStretch*", "mouthLowerDown*", "mouthUpperUp*",
    )
    # The jaw alone: the blendshape MLP's first LayerNorm cancels a gain common to all its
    # inputs (but for the first layer's bias), and a gain on many channels comes closer to
    # that than a gain on one
    JAW_BLENDSHAPES: Tuple[str, ...] = ("jawOpen",)
    # The ticket's gains; 1 is the edit without a gain, which the others are read against
    GAINS: Tuple[float, ...] = (1.0, 1.25, 1.5, 2.0)
    # Each gained channel's range on the trained character's training frames: its maximum
    # and this percentile
    RANGE_PERCENTILE: float = 99.0
    # MediaPipe's blendshape scores lie in [0, 1]
    BLENDSHAPE_SCALE_MAX: float = 1.0


@dataclass(frozen=True)
class CropMarginConfig:
    """EX-09: the jaw against the bottom of the aligned crop (scripts/evaluation/crop_margin.py)."""

    # A jaw point below the row this far above the crop's bottom edge is near the edge: the
    # audit's row 250 of a 256 px crop, the same rows above the edge in a crop of any size
    JAW_ROWS_ABOVE_EDGE: float = 6.0
    # The widest-open frames listed one by one
    WIDEST_FRAMES: int = 10
    # The wide-open frames read as a group: this top fraction of the frames by inner-lip gap
    WIDE_FRACTION: float = 0.1
    # Percentiles of the lowest jaw and lip rows reported
    PERCENTILES: Tuple[float, ...] = (0.0, 5.0, 50.0, 95.0, 100.0)


@dataclass(frozen=True)
class LeakConfig:
    """EX-24 and EX-25: what of the edited frame outside a fixed-mask editor's hole carries
    the edited frame's mouth into the output: where the face sits in the crop
    (scripts/evaluation/alignment.py) and the face around the hole
    (scripts/evaluation/face_parts.py); scripts/evaluation/leak_arms.py runs the model on
    edited frames changed either way. The tickets:
    docs/tickets/experiments/tickets/EX-24-an-alignment-that-ignores-the-mouth and
    EX-25-a-larger-hole."""

    # The 106-point landmarks the crop is re-aligned on: those the stable_points alignment
    # fits (the eye corners and the top of the nose bridge; EX-24's Step 1 reads each
    # against the opening)
    STABLE_POINTS: Tuple[int, ...] = PIPELINE_CONFIG.STABLE_LANDMARK_IDX
    # The edited frame's other moment: the frame this share of the cross-driven driver's
    # shift later (the "third moment", 175 frames on obama_bench_test, whose driver is 349
    # frames later), rounded up
    THIRD_MOMENT_FRACTION: float = 0.5
    # The swap's edge control (EX-25 arm 5): the frame this many frames later
    NEXT_MOMENT: int = 1
    # Arm 4 of EX-24: the five-point transform's parameters smoothed by a causal exponential
    # moving average, this weight on the new frame. 0.3 lags about 2.3 frames, passes 82%
    # of a 1 Hz head motion and 29% of a 5 Hz one (syllables) at 25 fps.
    SMOOTHING_ALPHA: float = 0.3

    # EX-25's parts of the visible face, from the fixed region: the band this many rows
    # above the region's bounding rectangle, over its columns, is "above the hole": what
    # arm D adds to arm C
    ABOVE_PX: int = FIXED_REGIONS["fixed_rectangle_raised16"].raise_px
    # Its arms, the larger fixed editor masks a Stage 1 editor trains with
    # (models/editor_mask.FIXED_REGIONS): arm A, the region grown by a disc of radius
    # ARM_GROW_PX (fixed_grown8); arm B, each column's top edge raised by ARM_RAISE_PX rows
    # (fixed_raised16); arm C, the region's bounding rectangle (fixed_rectangle); arm D, the
    # rectangle raised by ABOVE_PX rows (fixed_rectangle_raised16). A and B are also read
    # grown and raised by the other sizes here, for scale.
    ARM_GROW_PX: int = FIXED_REGIONS["fixed_grown8"].grow_px
    ARM_RAISE_PX: int = FIXED_REGIONS["fixed_raised16"].raise_px
    GROW_PX: Tuple[int, ...] = (4, 8, 16)
    RAISE_PX: Tuple[int, ...] = (8, 16, 24)
    # A swapped part is blended into the frame over this many pixels inside its edge
    SWAP_FEATHER_PX: int = 4
    # The linear probe (EX-25 Step 1): the grey crop at this size, ridge regression whose
    # penalty is the one of these that scores best on the trained character's validation
    # split (on the features standardised over its training split)
    PROBE_SIZE: int = 64
    PROBE_ALPHAS: Tuple[float, ...] = (1e-1, 1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6)


SYNC_CONFIG = SyncConfig()
MOUTH_CONFIG = MouthConfig()
SEAM_CONFIG = SeamConfig()
IMAGE_CONFIG = ImageQualityConfig()
MEDIAPIPE_MOUTH_CONFIG = MediaPipeMouthConfig()
BLUR_MATCH_CONFIG = BlurMatchConfig()

# FAN's 68 points in the iBUG 300-W order: outer lip 48-59 (corners 48 and 54, midpoints 51
# and 57), inner lip 60-67, eye corners 36, 39, 42, 45, nose bridge 27-29
FAN_MOUTH_POINTS = MouthPoints(
    INNER_UPPER=MOUTH_CONFIG.INNER_UPPER, INNER_LOWER=MOUTH_CONFIG.INNER_LOWER,
    EYE_OUTER_LEFT=MOUTH_CONFIG.EYE_OUTER_LEFT, EYE_OUTER_RIGHT=MOUTH_CONFIG.EYE_OUTER_RIGHT,
    CORNERS=(48, 54), OUTER_TOP_BOTTOM=(51, 57),
    INNER_CONTOUR=tuple(range(60, 68)), OUTER_CONTOUR=tuple(range(48, 60)),
    STABLE=(36, 39, 42, 45, 27, 28, 29),
)

# MediaPipe's canonical face mesh (FaceLandmarksConnections.FACE_LANDMARKS_LIPS and _NOSE of
# mediapipe.tasks.python.vision.face_landmarker): outer lip from corner 61 over the top (0)
# to corner 291 and back under the bottom (17); inner lip from 78 over 13 to 308 and back
# under 14; eye corners 33, 133, 362, 263; nose bridge 168, 6, 197, 195
MEDIAPIPE_MOUTH_POINTS = MouthPoints(
    INNER_UPPER=MEDIAPIPE_MOUTH_CONFIG.INNER_UPPER, INNER_LOWER=MEDIAPIPE_MOUTH_CONFIG.INNER_LOWER,
    EYE_OUTER_LEFT=MEDIAPIPE_MOUTH_CONFIG.EYE_OUTER_LEFT, EYE_OUTER_RIGHT=MEDIAPIPE_MOUTH_CONFIG.EYE_OUTER_RIGHT,
    CORNERS=(61, 291), OUTER_TOP_BOTTOM=(0, 17),
    INNER_CONTOUR=(78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95),
    OUTER_CONTOUR=(61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146),
    STABLE=(33, 133, 362, 263, 168, 6, 197, 195),
)

MOUTH_DETAIL_CONFIG = MouthDetailConfig()
VALIDITY_CONFIG = ValidityConfig()
MOUTH_GAIN_CONFIG = MouthGainConfig()
CROP_MARGIN_CONFIG = CropMarginConfig()
LEAK_CONFIG = LeakConfig()
