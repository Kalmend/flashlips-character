"""
Metric functions of the evaluation harness. Frames are (T, H, W, 3) RGB uint8 arrays;
every function returns per-frame values, which the scorer averages.

Definitions and their sources:
- PSNR: -10 log10(MSE) of images in [0, 1], per frame (RAD-NeRF's PSNRMeter); identical
  frames give inf.
- SSIM: Wang et al. 2004, Gaussian window sigma 1.5, mean over RGB (scikit-image).
- LPIPS: Zhang et al. 2018, AlexNet features (RAD-NeRF's and TalkingGaussian's LPIPSMeter).
- LMD: mean distance between the 20 FAN mouth landmarks of output and reference, each set
  centred on its mean (RAD-NeRF's LMDMeter, region 'mouth'), in crop pixels.
- Mouth opening: the FAN inner-lip gap over the outer-eye-corner distance.
- Mouth sharpness: the mean squared 3×3 Laplacian of the grey image over the lips mask,
  all frames pooled. Its ratio to the ground truth's, read off the truth blurred at known
  levels (EX-21's blur_mouth), gives an output's equivalent blur (BLUR_MATCH_CONFIG).
- Seam colour: CIE 1976 ΔE between the mean L*a*b* colours of output and source in a band
  of skin, on each side of the mouth mask's edge.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from ..data.crop import DEFAULT_FACE_SCALE
from ..models.config import FLASHLIPS_ENCODER_CONFIG
from ..models.editor_mask import LANDMARK_EDITOR_MASK, EditorMask
from ..models.flashlips_encoder import mouth_crop_box
from .config import BLUR_MATCH_CONFIG, IMAGE_CONFIG, MEDIAPIPE_MOUTH_CONFIG, MOUTH_CONFIG, SEAM_CONFIG
from .perturbations import blur_mouth, feather_weight


def _unit(frames: np.ndarray) -> np.ndarray:
    return frames.astype(np.float64) / 255.0


# --------------------------------------------------------------------------- image quality

def psnr(output: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-frame PSNR in dB; inf where a frame equals its target."""
    mse = ((_unit(output) - _unit(target)) ** 2).reshape(len(output), -1).mean(1)
    with np.errstate(divide="ignore"):
        return -10.0 * np.log10(mse)


def ssim(output: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-frame SSIM (Gaussian window, sigma 1.5), averaged over the RGB channels."""
    from skimage.metrics import structural_similarity

    return np.array([
        structural_similarity(
            o, t, channel_axis=-1, data_range=1.0, gaussian_weights=True,
            sigma=IMAGE_CONFIG.SSIM_SIGMA, use_sample_covariance=False,
        )
        for o, t in zip(_unit(output), _unit(target))
    ])


def ssim_maps(output: np.ndarray, target: np.ndarray) -> np.ndarray:
    """(T, H, W) ssim's per-pixel map, averaged over the RGB channels. ssim is the map's
    mean without the border half a window wide; a mean over a region of the map counts
    the border pixels the region holds."""
    from skimage.metrics import structural_similarity

    return np.stack([
        structural_similarity(
            o, t, channel_axis=-1, data_range=1.0, gaussian_weights=True,
            sigma=IMAGE_CONFIG.SSIM_SIGMA, use_sample_covariance=False, full=True,
        )[1].mean(-1)
        for o, t in zip(_unit(output), _unit(target))
    ])


class Lpips:
    """Per-frame LPIPS (AlexNet); the weights download on first use."""

    def __init__(self, device: Optional[torch.device] = None):
        import lpips

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = lpips.LPIPS(net=IMAGE_CONFIG.LPIPS_NET, verbose=False).to(self.device).eval()
        self._spatial_net = None

    def _batches(self, output: np.ndarray, target: np.ndarray):
        for i in range(0, len(output), IMAGE_CONFIG.LPIPS_BATCH):
            a = torch.from_numpy(output[i:i + IMAGE_CONFIG.LPIPS_BATCH]).to(self.device)
            b = torch.from_numpy(target[i:i + IMAGE_CONFIG.LPIPS_BATCH]).to(self.device)
            yield a.permute(0, 3, 1, 2).float() / 255.0, b.permute(0, 3, 1, 2).float() / 255.0

    @torch.no_grad()
    def __call__(self, output: np.ndarray, target: np.ndarray) -> np.ndarray:
        return np.concatenate([self.net(a, b, normalize=True).flatten().cpu().numpy()
                               for a, b in self._batches(output, target)])

    @torch.no_grad()
    def maps(self, output: np.ndarray, target: np.ndarray) -> np.ndarray:
        """(T, H, W) LPIPS per pixel: each layer's distance map upsampled to the frame and
        summed (lpips' spatial mode). Its mean over a frame differs from the frame's LPIPS
        only by the upsampling; each pixel's value draws on the layers' receptive fields,
        tens of pixels wide."""
        import lpips

        if self._spatial_net is None:
            self._spatial_net = lpips.LPIPS(net=IMAGE_CONFIG.LPIPS_NET, spatial=True,
                                            verbose=False).to(self.device).eval()
        return np.concatenate([self._spatial_net(a, b, normalize=True)[:, 0].cpu().numpy()
                               for a, b in self._batches(output, target)])


def mouth_boxes(lips_masks: np.ndarray) -> np.ndarray:
    """(T, 4) boxes (y0, y1, x0, x1), inclusive, around each frame's lips: the lips
    encoder's mouth_crop_box of the tight lips mask."""
    return np.array([mouth_crop_box(torch.from_numpy(m)) for m in lips_masks])


def crop_boxes(frames: np.ndarray, boxes: np.ndarray, size: Optional[int] = None) -> list:
    """The box of each frame; resized to size × size (bilinear) when size is given."""
    crops = [f[y0:y1 + 1, x0:x1 + 1] for f, (y0, y1, x0, x1) in zip(frames, boxes)]
    if size is None:
        return crops
    return np.stack([cv2.resize(c, (size, size), interpolation=cv2.INTER_LINEAR) for c in crops])


def image_quality_per_frame(output: np.ndarray, target: np.ndarray, lips_masks: np.ndarray,
                            lpips_fn: Lpips) -> Dict[str, np.ndarray]:
    """Per-frame PSNR, SSIM and LPIPS over the whole crop and in a box around the target's
    lips (LPIPS on the box resized to the lips encoder's mouth-crop size).

    LPIPS runs in batches of IMAGE_CONFIG.LPIPS_BATCH frames, and cuDNN's TF32 convolutions
    (PyTorch's default) make a frame's value depend on its batch by about 1e-4 relative, so
    per-frame values match image_quality's only when taken from the same call."""
    boxes = mouth_boxes(lips_masks)
    out_mouth, tgt_mouth = crop_boxes(output, boxes), crop_boxes(target, boxes)
    size = FLASHLIPS_ENCODER_CONFIG.MOUTH_CROP_SIZE
    return {
        "psnr": psnr(output, target),
        "ssim": ssim(output, target),
        "lpips": lpips_fn(output, target),
        "psnr_mouth": np.array([psnr(o[None], t[None])[0] for o, t in zip(out_mouth, tgt_mouth)]),
        "ssim_mouth": np.array([ssim(o[None], t[None])[0] for o, t in zip(out_mouth, tgt_mouth)]),
        "lpips_mouth": lpips_fn(crop_boxes(output, boxes, size), crop_boxes(target, boxes, size)),
    }


def image_quality(output: np.ndarray, target: np.ndarray, lips_masks: np.ndarray, lpips_fn: Lpips) -> Dict[str, float]:
    """The means over frames of image_quality_per_frame."""
    return {k: float(v.mean()) for k, v in image_quality_per_frame(output, target, lips_masks, lpips_fn).items()}


# --------------------------------------------------------------------------- mouth

def lmd(landmarks: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Per-frame mouth landmark distance of (T, 68, 2) FAN landmarks, in pixels."""
    a = landmarks[:, MOUTH_CONFIG.MOUTH_START:MOUTH_CONFIG.MOUTH_END]
    b = reference[:, MOUTH_CONFIG.MOUTH_START:MOUTH_CONFIG.MOUTH_END]
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return np.sqrt(((a - b) ** 2).sum(-1)).mean(1)


def eye_corner_distance(landmarks: np.ndarray) -> np.ndarray:
    """Per-frame distance between the outer eye corners of (T, 68, 2) FAN landmarks, in
    pixels: the face's scale."""
    return np.linalg.norm(
        landmarks[:, MOUTH_CONFIG.EYE_OUTER_LEFT] - landmarks[:, MOUTH_CONFIG.EYE_OUTER_RIGHT], axis=-1
    )


def mouth_opening(landmarks: np.ndarray) -> np.ndarray:
    """Per-frame inner-lip gap of (T, 68, 2) FAN landmarks over the outer-eye-corner
    distance: 0 for closed lips, about 0.2-0.4 for a wide-open mouth."""
    upper = landmarks[:, list(MOUTH_CONFIG.INNER_UPPER)]
    lower = landmarks[:, list(MOUTH_CONFIG.INNER_LOWER)]
    gap = np.linalg.norm(upper - lower, axis=-1).mean(1)
    return gap / eye_corner_distance(landmarks)


def mediapipe_mouth_opening(landmarks: np.ndarray) -> np.ndarray:
    """mouth_opening's measure on (T, 478, 2) MediaPipe FaceLandmarker points: the
    inner-lip gap of three point pairs over the outer-eye-corner distance."""
    upper = landmarks[:, list(MEDIAPIPE_MOUTH_CONFIG.INNER_UPPER)]
    lower = landmarks[:, list(MEDIAPIPE_MOUTH_CONFIG.INNER_LOWER)]
    gap = np.linalg.norm(upper - lower, axis=-1).mean(1)
    eyes = np.linalg.norm(
        landmarks[:, MEDIAPIPE_MOUTH_CONFIG.EYE_OUTER_LEFT] - landmarks[:, MEDIAPIPE_MOUTH_CONFIG.EYE_OUTER_RIGHT],
        axis=-1,
    )
    return gap / eyes


def opening_summary(opening: np.ndarray, reference: np.ndarray, paired: bool) -> Dict[str, float]:
    """Mouth opening of the output against a reference.

    opening_ratio: mean opening over the reference's mean; below 1 is a muted mouth.
    opening_std_ratio: the same for the spread over frames (how much the mouth moves).
    opening_corr: per-frame Pearson correlation, when the frames are paired (self-driven,
        or driven by the reference's own mouth); left out otherwise.
    """
    out = {
        "opening_ratio": float(opening.mean() / reference.mean()),
        "opening_std_ratio": float(opening.std() / reference.std()),
        "opening_mean": float(opening.mean()),
        "opening_mean_reference": float(reference.mean()),
    }
    if paired:
        if len(opening) != len(reference):
            raise ValueError(f"Paired openings differ in length: {len(opening)} and {len(reference)}")
        out["opening_corr"] = float(np.corrcoef(opening, reference)[0, 1])
    return out


# --------------------------------------------------------------------------- mouth sharpness

def sharpness_energy(frames: np.ndarray, masks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Each frame's summed squared Laplacian of the grey frame over the pixels inside its
    mask (above 0.5), and that pixel count: (T,) float64 and (T,) int64. mouth_sharpness
    pools them over the frames; EX-21's matrix resamples them (validity.Reader)."""
    energy = np.empty(len(frames), dtype=np.float64)
    pixels = np.empty(len(frames), dtype=np.int64)
    for t, (frame, mask) in enumerate(zip(frames, masks)):
        inside = mask > 0.5
        grey = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
        laplacian = cv2.Laplacian(grey, cv2.CV_32F, ksize=BLUR_MATCH_CONFIG.LAPLACIAN_KSIZE)
        energy[t] = float(np.square(laplacian[inside], dtype=np.float64).sum())
        pixels[t] = int(inside.sum())
    return energy, pixels


def pooled_sharpness(energy: Sequence[float], pixels: Sequence[int]) -> float:
    """Mean squared Laplacian over the frames' pixels pooled: the energies summed in order,
    over the pixel counts summed.

    Raises:
        ValueError: the frames hold no pixel.
    """
    total = sum(float(e) for e in energy)
    count = sum(int(n) for n in pixels)
    if count == 0:
        raise ValueError("The masks hold no pixel: no mouth to measure the sharpness of")
    return total / count


def mouth_sharpness(frames: np.ndarray, masks: np.ndarray) -> float:
    """Mean squared Laplacian of the grey frames over the pixels inside the masks (above
    0.5), all frames pooled: the high-frequency energy of the region.

    Raises:
        ValueError: the masks hold no pixel.
    """
    return pooled_sharpness(*sharpness_energy(frames, masks))


def full_blur_region(mouth_masks: np.ndarray) -> np.ndarray:
    """(T, H, W) bool: the pixels of each mouth mask that blur_mouth blurs in full, its
    feather weight 1 (VALIDITY_CONFIG.FEATHER_PX or more inside the mask's edge)."""
    return np.stack([feather_weight(m) >= 1.0 for m in mouth_masks])


@dataclass(frozen=True)
class BlurCalibration:
    """A clip's mouth sharpness under EX-21's mouth blur (perturbations.blur_mouth) at each
    level of BLUR_MATCH_CONFIG.SIGMAS: the curve that turns an output's sharpness into the
    blur that makes the clip as soft.

    sharpness: the clip's own mouth_sharpness.
    sigmas: the blur levels in pixels, from 0.
    ratios: the blurred clip's mouth_sharpness over `sharpness` at each level: 1 at 0,
        falling strictly, above 0.
    """
    sharpness: float
    sigmas: Tuple[float, ...]
    ratios: Tuple[float, ...]

    def sigma(self, ratio: float) -> Optional[float]:
        """The blur at which the clip's mouth is `ratio` times as sharp as its own: 0 for a
        mouth as sharp as the clip's or sharper, and None for one softer than the clip's at
        the largest level, which the curve cannot place. Between two levels the log of the
        ratio is interpolated linearly: the sharpness falls about exponentially with the
        blur, so this follows the curve more closely than the ratio itself does."""
        if ratio >= self.ratios[0]:
            return 0.0
        if ratio < self.ratios[-1]:
            return None
        return float(np.interp(-np.log(ratio), -np.log(np.asarray(self.ratios)), self.sigmas))


def blur_calibration(frames: np.ndarray, mouth_masks: np.ndarray, sharpness_masks: np.ndarray) -> BlurCalibration:
    """The BlurCalibration of a clip: its frames blurred inside their mouth masks at each
    level of BLUR_MATCH_CONFIG.SIGMAS, their sharpness measured inside sharpness_masks.

    Raises:
        ValueError: the mouth has no texture, or a level does not soften it more than the
            level before (the curve could not be inverted).
    """
    sigmas = BLUR_MATCH_CONFIG.SIGMAS
    if sigmas[0] != 0.0 or any(b <= a for a, b in zip(sigmas, sigmas[1:])):
        raise ValueError(f"BLUR_MATCH_CONFIG.SIGMAS must rise strictly from 0, got {sigmas}")
    own = mouth_sharpness(frames, sharpness_masks)
    if own <= 0.0:
        raise ValueError("The clip's mouth has no texture: its sharpness is 0")
    ratios = [1.0] + [mouth_sharpness(blur_mouth(frames, mouth_masks, s), sharpness_masks) / own for s in sigmas[1:]]
    if any(b >= a for a, b in zip(ratios, ratios[1:])) or ratios[-1] <= 0.0:
        raise ValueError(
            "The clip's mouth sharpness does not fall strictly and stay above 0 with the blur ("
            + ", ".join(f"σ {s:g}: {r:.4f}" for s, r in zip(sigmas, ratios))
            + "): the calibration cannot be inverted"
        )
    return BlurCalibration(own, tuple(sigmas), tuple(ratios))


# --------------------------------------------------------------------------- seam colour

def _disc(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def face_region(landmarks_106: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Boolean mask of the convex hull of a frame's 106 InsightFace landmarks."""
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(landmarks_106.astype(np.int32)), 1)
    return mask.astype(bool)


def seam_bands(mouth_mask: np.ndarray, lips_mask: np.ndarray, face: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(inside, outside): BAND_PX-wide bands on each side of the mouth mask's edge, inside
    the face, with the lips (grown by LIPS_MARGIN_PX) left out."""
    mask = mouth_mask > 0.5
    kernel = _disc(SEAM_CONFIG.BAND_PX)
    grown = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    shrunk = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
    lips = cv2.dilate((lips_mask > 0.5).astype(np.uint8), _disc(SEAM_CONFIG.LIPS_MARGIN_PX)).astype(bool)
    keep = face & ~lips
    return mask & ~shrunk & keep, grown & ~mask & keep


def rgb_to_lab(frame: np.ndarray) -> np.ndarray:
    """CIE L*a*b* (D65) of an RGB uint8 image."""
    from skimage.color import rgb2lab

    return rgb2lab(_unit(frame))


@dataclass(frozen=True)
class BandColour:
    """ΔE76 between the mean L*a*b* colours of output and source over a band, the signed
    shift (output − source) of each channel, and the band's skin pixel count."""
    delta_e: float
    shift: Tuple[float, float, float]
    pixels: int


def band_colour(output_lab: np.ndarray, source_lab: np.ndarray, band: np.ndarray) -> BandColour:
    """The colour difference over the skin pixels of *band* (L* of the source within the
    skin range).

    Raises:
        ValueError: the band holds no skin pixel.
    """
    l_src = source_lab[..., 0]
    skin = band & (l_src >= SEAM_CONFIG.L_MIN) & (l_src <= SEAM_CONFIG.L_MAX)
    n = int(skin.sum())
    if n == 0:
        raise ValueError("The seam band holds no skin pixel: check the mouth mask and landmarks")
    shift = output_lab[skin].mean(0) - source_lab[skin].mean(0)
    return BandColour(float(np.linalg.norm(shift)), tuple(float(s) for s in shift), n)


def seam_band_colours(output: np.ndarray, source: np.ndarray, mouth_masks: np.ndarray,
                      lips_masks: np.ndarray, landmarks_106: np.ndarray) -> Dict[str, List[BandColour]]:
    """Each frame's seam colour: {"inside": [BandColour per frame], "outside": [...]},
    inside the mask edge (the generated skin next to the seam) and outside it (the context
    around the seam).

    Args:
        output, source: (T, H, W, 3) RGB uint8.
        mouth_masks, lips_masks: (T, H, W) masks of the source frames (MaskGenerator).
        landmarks_106: (T, 106, 2) InsightFace landmarks of the source frames.
    """
    shape = output.shape[1:3]
    per_side: Dict[str, List[BandColour]] = {"inside": [], "outside": []}
    for o, s, m, lm, lips in zip(output, source, mouth_masks, landmarks_106, lips_masks):
        inside, outside = seam_bands(m, lips, face_region(lm, shape))
        o_lab, s_lab = rgb_to_lab(o), rgb_to_lab(s)
        per_side["inside"].append(band_colour(o_lab, s_lab, inside))
        per_side["outside"].append(band_colour(o_lab, s_lab, outside))
    return per_side


def seam_colour(output: np.ndarray, source: np.ndarray, mouth_masks: np.ndarray,
                lips_masks: np.ndarray, landmarks_106: np.ndarray) -> Dict[str, object]:
    """seam_band_colours averaged over the frames: the ΔE, the L*a*b* shift and the band's
    skin pixels on each side."""
    per_side = seam_band_colours(output, source, mouth_masks, lips_masks, landmarks_106)
    out: Dict[str, object] = {}
    for side, colours in per_side.items():
        out[f"de_{side}"] = float(np.mean([c.delta_e for c in colours]))
        out[f"shift_lab_{side}"] = [float(v) for v in np.mean([c.shift for c in colours], axis=0)]
        out[f"pixels_{side}"] = float(np.mean([c.pixels for c in colours]))
    return out


def masks_of(landmarks_106: np.ndarray, shape: Tuple[int, int],
             editor_mask: EditorMask = LANDMARK_EDITOR_MASK,
             face_scale: float = DEFAULT_FACE_SCALE) -> Tuple[np.ndarray, np.ndarray]:
    """(mouth_masks, lips_masks), (T, H, W) float32: the editor's masks, from the training
    MaskGenerator, for frames with these InsightFace landmarks. mouth_masks is the region
    the editor generates, editor_mask's mask of each frame (editor_mask_of(editor)); the
    landmark mask by default. face_scale: the frames' crop's (data/crop.py; HeldOutClip.crop),
    which the masks' pixel sizes follow."""
    from ..training.mask_generator import MaskGenerator

    generator = MaskGenerator(image_size=shape, landmarks=landmarks_106, face_scale=face_scale)
    mouth = np.stack([editor_mask.mask(generator, t)[0].numpy() for t in range(len(landmarks_106))])
    lips = np.stack([generator.create_lips_mask(t)[0].numpy() for t in range(len(landmarks_106))])
    return mouth, lips
