"""
Stage 1 driven by held-out frames: the editor alone, without Stage 2.

Each clip frame is edited with the inputs training validates on (SelfReconStrategy with
augment=False): the frame with its mouth mask zeroed, an unmasked reference from the
character's reference pool, and z_lips from the lips encoder on the driving frame's
blendshapes and mouth crop (no colour jitter). Self-driven, the driving frame is the frame
itself; cross-driven, it is another frame, so the output should take the other frame's
mouth.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from PIL import Image

from ..data.config import FILES
from ..data.visual_editor_dataset import DEFAULT_RNG_SEED
from ..preprocessing.face_extraction import FaceExtractor
from ..training.mask_generator import MaskGenerator
from .clip import HeldOutClip
from .media import read_video


@dataclass
class Driver:
    """What drives the mouth: frames with their InsightFace landmarks and blendshapes, one
    per clip frame, and the audio that goes with them."""
    frames: np.ndarray
    landmarks: np.ndarray
    blendshapes: np.ndarray
    audio: np.ndarray
    description: str


def self_driver(clip: HeldOutClip) -> Driver:
    """The clip drives itself."""
    if clip.blendshapes is None:
        raise ValueError(f"{clip.directory}: load the clip with its blendshapes to drive the editor")
    return Driver(clip.frames, clip.landmarks, clip.blendshapes, clip.audio, f"self ({clip.name})")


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
    )


def other_clip_driver(clip: HeldOutClip, other: HeldOutClip) -> Driver:
    """The clip driven by another prepared clip, frame for frame (the shorter length)."""
    if other.blendshapes is None:
        raise ValueError(f"{other.directory}: load the driving clip with its blendshapes")
    if len(other) < len(clip):
        raise ValueError(f"The driving clip has {len(other)} frames, fewer than the clip's {len(clip)}")
    n = len(clip)
    spf = len(other.audio) // len(other)
    return Driver(other.frames[:n], other.landmarks[:n], other.blendshapes[:n], other.audio[:n * spf],
                  f"cross ({other.name})")


def reference_pool(character_dir: Path) -> np.ndarray:
    """(R, 256, 256, 3) RGB uint8 frames of a character's Stage 1 reference pool."""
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


def _masks(landmarks: np.ndarray, indices) -> torch.Tensor:
    generator = MaskGenerator(image_size=(256, 256), landmarks=landmarks)
    return torch.stack([generator.create_mouth_mask(int(i)) for i in indices])


@torch.no_grad()
def run_editor(
    lips_encoder: torch.nn.Module,
    visual_editor: torch.nn.Module,
    clip: HeldOutClip,
    driver: Driver,
    references: np.ndarray,
    batch_size: int = 8,
    amp: bool = False,
) -> np.ndarray:
    """(T, 256, 256, 3) RGB uint8: every clip frame edited to the driver's mouth.

    Args:
        lips_encoder, visual_editor: the Stage 1 models, put in eval mode here.
        references: the character's reference pool (reference_pool).
        amp: run the editor under fp16 autocast, as training does (the VAE stays fp32).
    """
    lips_encoder.eval()
    visual_editor.eval()
    device = next(visual_editor.parameters()).device
    choice = reference_choice(len(clip), len(references))
    out = np.empty_like(clip.frames)
    for start in range(0, len(clip), batch_size):
        idx = np.arange(start, min(start + batch_size, len(clip)))
        target = _to_tensor(clip.frames[idx], device)
        mask = _masks(clip.landmarks, idx).to(device)
        drive = _to_tensor(driver.frames[idx], device)
        drive_mask = _masks(driver.landmarks, idx).to(device)
        blendshapes = torch.from_numpy(driver.blendshapes[idx]).to(device)
        reference = _to_tensor(references[choice[idx]], device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            z_lips = lips_encoder(blendshapes, drive, drive_mask)
            image = visual_editor(target * (1.0 - mask), reference, z_lips.float())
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
    repeats: int = 50,
    amp: bool = False,
) -> Dict[str, object]:
    """Per-frame time of each step of the real-time path, at batch 1 on this GPU.

    crop_ms: face detection, landmarks and the aligned 256-px crop of a source frame
        (InsightFace, as preprocessing does), on the clip's source video.
    mask_ms: the mouth mask from the landmarks.
    edit_ms: encode the masked frame, the UNet and decode, with the reference latent
        cached (a character's reference is fixed at inference).
    lips_encoder_ms: z_lips from blendshapes and a mouth crop (the Stage 1 driver;
        audio-driven inference gets z_lips from Stage 2 instead).
    fps: 1000 / (crop_ms + mask_ms + edit_ms). Pasting the crop back into the full
        frame is not part of the pipeline, so it is not counted.
    frame_latency_ms: from a source frame to its edited crop, one frame at a time. The
        latency from audio to the first frame adds Stage 2 and its look-ahead, which
        this does not measure.
    """
    device = next(visual_editor.parameters()).device
    lips_encoder.eval()
    visual_editor.eval()
    frames, _ = read_video(clip.source_video, max_frames=repeats)
    extractor = FaceExtractor()
    extractor.extract(frames[0][..., ::-1].copy())  # loads InsightFace
    bgr = [f[..., ::-1].copy() for f in frames]
    position = iter(range(10 ** 9))
    crop_ms = _timed(lambda: extractor.extract(bgr[next(position) % len(bgr)]), repeats, device)

    generator = MaskGenerator(image_size=(256, 256), landmarks=clip.landmarks)
    mask_ms = _timed(lambda: generator.create_mouth_mask(0), repeats, device)

    target = _to_tensor(clip.frames[:1], device)
    mask = generator.create_mouth_mask(0)[None].to(device)
    masked = target * (1.0 - mask)
    blendshapes = torch.from_numpy(clip.blendshapes[:1]).to(device) if clip.blendshapes is not None else None
    z_ref = visual_editor.encode(_to_tensor(references[:1], device), deterministic=True)
    z_lips = torch.zeros(1, visual_editor.z_lips_dim, device=device)

    def edit():
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            return visual_editor(masked, target, z_lips, z_ref=z_ref)

    for _ in range(5):
        edit()
    edit_ms = _timed(edit, repeats, device)
    report: Dict[str, object] = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "amp": amp,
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
