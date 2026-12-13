"""
Stage 1 driven by held-out frames: the editor alone, without Stage 2.

Each clip frame is edited with the inputs training validates on (SelfReconStrategy with
augment=False): the frame with the editor's mask zeroed (a Stage 1 editor: the mask it was
trained with, VisualEditor.editor_mask) or the whole frame (a LipsChange editor, which is
fine-tuned without masks), an unmasked reference from the character's reference pool, and
z_lips from the lips encoder on the driving frame's blendshapes and mouth crop (no colour
jitter). Self-driven, the driving frame is the frame itself; cross-driven, it is another
frame, so the output should take the other frame's mouth.

The reference can instead be the editor's input itself (REFERENCE_BLANKED), as the
cross-reconstruction samples of a run with training.cross_reference=blanked take it: a
model trained only on those never sees a reference with a mouth.

A gain (gain.MouthGain) can push the driver's mouth past its usual range: on the driver's
blendshapes before the lips encoder, or on z_lips about its mean over the driver's frames.
lips_terms gives the encoder's two terms under a gain, to see how far it gets into z_lips.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from PIL import Image

from ..data.config import FILES
from ..data.crop import Crop
from ..data.visual_editor_dataset import DEFAULT_RNG_SEED
from ..models.character_loader import EDITOR_TYPES
from ..models.editor_mask import editor_mask_of
from ..preprocessing.face_extraction import FaceExtractor
from ..training.mask_generator import MaskGenerator
from ..training.training_strategy import CROSS_REFERENCE_BLANKED
from .clip import HeldOutClip
from .gain import MouthGain
from .media import read_video

# The editor's reference (run_editor's reference_mode)
REFERENCE_POOL = "pool"  # a frame of the character's reference pool, unmasked, as at inference
# The editor's input itself, the frame with its editor mask zeroed: training's blanked
# cross-reconstruction reference, under the same name as training.cross_reference's value
REFERENCE_BLANKED = CROSS_REFERENCE_BLANKED
REFERENCE_MODES = (REFERENCE_POOL, REFERENCE_BLANKED)


@dataclass
class Driver:
    """What drives the mouth: frames with their InsightFace landmarks and blendshapes, one
    per clip frame, the audio that goes with them, and the crop the frames were cut with."""
    frames: np.ndarray
    landmarks: np.ndarray
    blendshapes: np.ndarray
    audio: np.ndarray
    description: str
    crop: Crop


def self_driver(clip: HeldOutClip) -> Driver:
    """The clip drives itself."""
    if clip.blendshapes is None:
        raise ValueError(f"{clip.directory}: load the clip with its blendshapes to drive the editor")
    return Driver(clip.frames, clip.landmarks, clip.blendshapes, clip.audio, f"self ({clip.name})", clip.crop)


def shifted_driver(clip: HeldOutClip, shift: int) -> Driver:
    """The clip driven by itself `shift` frames later (wrapping round): every frame gets
    the mouth and audio of another moment of the same speaker."""
    if clip.blendshapes is None:
        raise ValueError(f"{clip.directory}: load the clip with its blendshapes to drive the editor")
    if not 0 < shift < len(clip):
        raise ValueError(f"The shift must be within the clip's {len(clip)} frames, got {shift}")
    spf = len(clip.audio) // len(clip)
    return Driver(
        frames=np.roll(clip.frames, -shift, axis=0),
        landmarks=np.roll(clip.landmarks, -shift, axis=0),
        blendshapes=np.roll(clip.blendshapes, -shift, axis=0),
        audio=np.roll(clip.audio, -shift * spf),
        description=f"cross ({clip.name} shifted by {shift} frames)",
        crop=clip.crop,
    )


def other_clip_driver(clip: HeldOutClip, other: HeldOutClip) -> Driver:
    """The clip driven by another prepared clip, frame for frame (the shorter length), cut
    with the same crop."""
    if other.blendshapes is None:
        raise ValueError(f"{other.directory}: load the driving clip with its blendshapes")
    if not other.crop.matches(clip.crop):
        raise ValueError(f"The driving clip {other.name} is cut with the crop {other.crop.describe()}, "
                         f"{clip.name} with {clip.crop.describe()}: the lips encoder reads both alike")
    if len(other) < len(clip):
        raise ValueError(f"The driving clip has {len(other)} frames, fewer than the clip's {len(clip)}")
    n = len(clip)
    spf = len(other.audio) // len(other)
    return Driver(other.frames[:n], other.landmarks[:n], other.blendshapes[:n], other.audio[:n * spf],
                  f"cross ({other.name})", other.crop)


def reference_pool(character_dir: Path) -> np.ndarray:
    """(R, S, S, 3) RGB uint8 frames of a character's Stage 1 reference pool, S its crop's size."""
    character_dir = Path(character_dir)
    pool_file = character_dir / FILES.STAGE1_DIR / FILES.REFERENCE_DIR / FILES.REFERENCE_INDICES_FILE
    if not pool_file.is_file():
        raise FileNotFoundError(f"Reference pool not found: {pool_file}. Prepare the character first.")
    indices = [int(line) for line in pool_file.read_text().split()]
    return np.stack([
        np.asarray(Image.open(character_dir / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(i)).convert("RGB"))
        for i in indices
    ])


def reference_choice(n_frames: int, pool_size: int) -> np.ndarray:
    """One reference per frame, drawn once from the dataset's seed, as the dataset draws
    the references of its unaugmented splits."""
    return np.random.RandomState(DEFAULT_RNG_SEED).randint(0, pool_size, n_frames)


def _to_tensor(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 255.0


def check_editor_type(editor_type: str) -> None:
    """Raises ValueError unless editor_type is one of EDITOR_TYPES."""
    if editor_type not in EDITOR_TYPES:
        raise ValueError(f"editor_type must be one of {EDITOR_TYPES}, got {editor_type!r}")


def check_reference_mode(reference_mode: str, editor_type: str) -> None:
    """Raises ValueError unless reference_mode is one of REFERENCE_MODES and the editor can
    take it: the blanked reference is the frame with its editor mask zeroed, an input only
    a "stage1" editor gets."""
    if reference_mode not in REFERENCE_MODES:
        raise ValueError(f"reference_mode must be one of {REFERENCE_MODES}, got {reference_mode!r}")
    if reference_mode == REFERENCE_BLANKED and editor_type != "stage1":
        raise ValueError(
            f"The {REFERENCE_BLANKED!r} reference is the frame with its editor mask zeroed, which only "
            f"a 'stage1' editor takes; got editor_type {editor_type!r}"
        )


def _masks(landmarks: np.ndarray, indices, crop: Crop) -> torch.Tensor:
    generator = MaskGenerator.for_crop(crop, landmarks)
    return torch.stack([generator.create_mouth_mask(int(i)) for i in indices])


def _driver_batches(driver: Driver, batch_size: int, device: torch.device, gain: Optional[MouthGain]):
    """(indices, blendshapes, frames, mouth masks) of the driver in batches: the lips
    encoder's inputs, the blendshapes with a blendshape gain applied."""
    blendshapes = driver.blendshapes if gain is None else gain.blendshapes(driver.blendshapes)
    for start in range(0, len(driver.frames), batch_size):
        idx = np.arange(start, min(start + batch_size, len(driver.frames)))
        yield (idx, torch.from_numpy(blendshapes[idx]).to(device), _to_tensor(driver.frames[idx], device),
               _masks(driver.landmarks, idx, driver.crop).to(device))


@torch.no_grad()
def driver_z_lips(
    lips_encoder: torch.nn.Module,
    driver: Driver,
    device: torch.device,
    batch_size: int = 8,
    amp: bool = False,
    gain: Optional[MouthGain] = None,
) -> torch.Tensor:
    """(T, M) float32 z_lips of every driver frame, as run_editor gives them to the
    editor: from the frame's blendshapes, the frame and its mouth mask (the lips encoder,
    put in eval mode here, under fp16 autocast with amp), with the gain (None: none)
    applied to the blendshapes before the encoder or to z_lips after it."""
    lips_encoder.eval()
    codes = []
    for _, blendshapes, frames, masks in _driver_batches(driver, batch_size, device, gain):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            codes.append(lips_encoder(blendshapes, frames, masks).float())
    z_lips = torch.cat(codes)
    return z_lips if gain is None else gain.z_lips(z_lips)


@torch.no_grad()
def lips_terms(
    lips_encoder: torch.nn.Module,
    driver: Driver,
    device: torch.device,
    batch_size: int = 8,
    amp: bool = False,
    gain: Optional[MouthGain] = None,
) -> Dict[str, np.ndarray]:
    """The lips encoder's terms of every driver frame, (T, M) float32 each, with the gain
    (None: none) as driver_z_lips applies it: z_main (from the blendshapes), z_add (from
    the mouth crop) and z_lips, their sum, with a z_lips gain applied.

    Raises:
        AttributeError: the encoder has no branches (FlashLipsEncoder.branches).
    """
    lips_encoder.eval()
    mains, adds = [], []
    for _, blendshapes, frames, masks in _driver_batches(driver, batch_size, device, gain):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            z_main, z_add = lips_encoder.branches(blendshapes, frames, masks)
        mains.append(z_main.float())
        adds.append(z_add.float())
    z_main, z_add = torch.cat(mains), torch.cat(adds)
    z_lips = z_main + z_add
    if gain is not None:
        z_lips = gain.z_lips(z_lips)
    return {"z_main": z_main.cpu().numpy(), "z_add": z_add.cpu().numpy(), "z_lips": z_lips.cpu().numpy()}


@torch.no_grad()
def run_editor(
    lips_encoder: torch.nn.Module,
    visual_editor: torch.nn.Module,
    clip: HeldOutClip,
    driver: Driver,
    references: np.ndarray,
    editor_type: str,
    batch_size: int = 8,
    amp: bool = False,
    *,
    reference_mode: str = REFERENCE_POOL,
    gain: Optional[MouthGain] = None,
) -> np.ndarray:
    """(T, S, S, 3) RGB uint8: every clip frame edited to the driver's mouth, S the clip's crop size.

    Args:
        lips_encoder, visual_editor: the lips encoder and the visual editor, put in eval
            mode here.
        references: the character's reference pool (reference_pool); unused with the
            blanked reference.
        editor_type: "stage1" (the editor gets the frame with its editor mask zeroed,
            editor_mask_of(visual_editor)) or "lipschange" (the whole frame);
            character_loader.editor_type_of tells which a checkpoint is.
        amp: run the editor under fp16 autocast, as training does (the VAE stays fp32).
        reference_mode: the editor's reference, one of REFERENCE_MODES. REFERENCE_POOL:
            one frame of `references` per clip frame, drawn with reference_choice.
            REFERENCE_BLANKED: the editor's input itself, the frame with its editor mask
            zeroed (a "stage1" editor only).
        gain: a gain on the driver's mouth (driver_z_lips applies it); None: none.

    Raises:
        ValueError: editor_type is neither; reference_mode is not one of REFERENCE_MODES,
            or is REFERENCE_BLANKED with a "lipschange" editor; the driver's length is not
            the clip's; the driver's blendshapes do not have the width a blendshape gain's
            names describe.
        TypeError: a "stage1" editor carries no editor mask.
    """
    check_editor_type(editor_type)
    check_reference_mode(reference_mode, editor_type)
    if len(driver.frames) != len(clip):
        raise ValueError(f"The driver has {len(driver.frames)} frames, the clip {len(clip)}: one driver frame per clip frame")
    device = next(visual_editor.parameters()).device
    z_lips = driver_z_lips(lips_encoder, driver, device, batch_size, amp, gain)
    return edit_clip(visual_editor, clip, z_lips, references, editor_type, batch_size, amp, reference_mode=reference_mode)


def edit_clip(
    visual_editor: torch.nn.Module,
    clip: HeldOutClip,
    z_lips: torch.Tensor,
    references: np.ndarray,
    editor_type: str,
    batch_size: int = 8,
    amp: bool = False,
    *,
    reference_mode: str = REFERENCE_POOL,
) -> np.ndarray:
    """(T, S, S, 3) RGB uint8: every clip frame edited to the mouth of its z_lips.

    The editing step of run_editor, for z_lips from anywhere: the lips encoder of a driver
    (run_editor) or Stage 2 from audio (audio_driven), so both are edited alike.

    Args:
        z_lips: (T, M), one per clip frame, on the editor's device.
        Other arguments: see run_editor.

    Raises:
        ValueError: editor_type is neither; reference_mode is not one of REFERENCE_MODES,
            or is REFERENCE_BLANKED with a "lipschange" editor; z_lips has not one row per
            clip frame.
        TypeError: a "stage1" editor carries no editor mask.
    """
    check_editor_type(editor_type)
    check_reference_mode(reference_mode, editor_type)
    if len(z_lips) != len(clip):
        raise ValueError(f"{len(z_lips)} z_lips for a clip of {len(clip)} frames: one per clip frame")
    editor_mask = editor_mask_of(visual_editor) if editor_type == "stage1" else None
    visual_editor.eval()
    device = next(visual_editor.parameters()).device
    choice = reference_choice(len(clip), len(references)) if reference_mode == REFERENCE_POOL else None
    out = np.empty_like(clip.frames)
    for start in range(0, len(clip), batch_size):
        idx = np.arange(start, min(start + batch_size, len(clip)))
        target = _to_tensor(clip.frames[idx], device)
        mask = _masks(clip.landmarks, idx, clip.crop).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            source = target * (1.0 - editor_mask.for_frames(mask)) if editor_type == "stage1" else target
            reference = source if choice is None else _to_tensor(references[choice[idx]], device)
            image = visual_editor(source, reference, z_lips[start:start + len(idx)])
        out[idx] = (image.float().clamp(0, 1) * 255.0).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    return out


def _timed(fn, repeats: int, device: torch.device) -> float:
    """Median wall time of fn() in milliseconds."""
    times = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(times))


@torch.no_grad()
def measure_speed(
    lips_encoder: torch.nn.Module,
    visual_editor: torch.nn.Module,
    clip: HeldOutClip,
    references: np.ndarray,
    editor_type: str,
    repeats: int = 50,
    amp: bool = False,
) -> Dict[str, object]:
    """Per-frame time of each step of the real-time path, at batch 1 on this GPU.

    crop_ms: face detection, landmarks and the aligned crop (the clip's) of a source frame
        (InsightFace, as preprocessing does), on the clip's source video.
    mask_ms: the editor's mask of the frame (EditorMask.mask: the mouth mask from the
        landmarks, or a fixed region); 0 for a LipsChange editor (editor_type
        "lipschange"), which takes the whole frame.
    edit_ms: encode the editor's input (the masked frame, or the whole frame), the UNet
        and decode, with the reference latent cached (a character's reference is fixed
        at inference).
    lips_encoder_ms: z_lips from blendshapes and a mouth crop (the Stage 1 driver;
        audio-driven inference gets z_lips from Stage 2 instead).
    fps: 1000 / (crop_ms + mask_ms + edit_ms). Pasting the crop back into the full
        frame is not part of the pipeline, so it is not counted.
    frame_latency_ms: from a source frame to its edited crop, one frame at a time. The
        latency from audio to the first frame adds Stage 2 and its look-ahead, which
        this does not measure.
    """
    check_editor_type(editor_type)
    device = next(visual_editor.parameters()).device
    lips_encoder.eval()
    visual_editor.eval()
    frames, _ = read_video(clip.source_video, max_frames=repeats)
    extractor = FaceExtractor(target_size=clip.crop.face_size, alignment=clip.crop.face_alignment,
                              placement=clip.crop.placement)
    extractor.extract(frames[0][..., ::-1].copy())  # loads InsightFace
    bgr = [f[..., ::-1].copy() for f in frames]
    position = iter(range(10 ** 9))
    crop_ms = _timed(lambda: extractor.extract(bgr[next(position) % len(bgr)]), repeats, device)

    generator = MaskGenerator.for_crop(clip.crop, clip.landmarks)
    target = _to_tensor(clip.frames[:1], device)
    # The lips encoder takes the mouth mask whichever editor follows it.
    mask = generator.create_mouth_mask(0)[None].to(device)
    if editor_type == "stage1":
        editor_mask = editor_mask_of(visual_editor)
        mask_ms = _timed(lambda: editor_mask.mask(generator, 0), repeats, device)
        source = target * (1.0 - editor_mask.mask(generator, 0)[None].to(device))
    else:
        mask_ms, source = 0.0, target
    blendshapes = torch.from_numpy(clip.blendshapes[:1]).to(device) if clip.blendshapes is not None else None
    z_ref = visual_editor.encode(_to_tensor(references[:1], device), deterministic=True)
    z_lips = torch.zeros(1, visual_editor.z_lips_dim, device=device)

    def edit():
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            return visual_editor(source, target, z_lips, z_ref=z_ref)

    for _ in range(5):
        edit()
    edit_ms = _timed(edit, repeats, device)
    report: Dict[str, object] = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "amp": amp,
        "editor_type": editor_type,
        "crop_ms": crop_ms,
        "mask_ms": mask_ms,
        "edit_ms": edit_ms,
        "fps": 1000.0 / (crop_ms + mask_ms + edit_ms),
        "frame_latency_ms": crop_ms + mask_ms + edit_ms,
        "paste_back_ms": None,
    }
    if blendshapes is not None:
        lips_encoder(blendshapes, target, mask)
        report["lips_encoder_ms"] = _timed(lambda: lips_encoder(blendshapes, target, mask), repeats, device)
    return report
