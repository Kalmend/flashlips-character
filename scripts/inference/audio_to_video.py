"""
Audio to video: a character's face crops with the mouth driven by an audio file.

    audio --Stage 2 (AudioPipeline)--> z_lips per frame --visual editor--> edited crops

The output is the character's own face crops (frames/, cut with its crop: data/crop.py)
with the edited mouth, at the Stage 2 frame rate (AUDIO_PREDICTOR_CONFIG.VIDEO_FPS),
written with the audio. It is the crop only: pasting it back into the full frame is not
done here.

The Stage 2 model and the editor must share a lips encoder: load_models refuses a pair
that does not (models/provenance.py). Both must have been trained on frames cut with the
character's crop: render refuses a character of another crop, and checkpoints that record
no crop unless allow_unrecorded_crop (--allow-unrecorded-crop) is given.

Python:
    from flash_lips.scripts.inference.audio_to_video import audio_to_video

    frames = audio_to_video(
        Path("checkpoints/obama_bench_train"), "obama_bench_test",
        Path("speech.wav"), Path("out.mp4"),
    )

    # Several clips with the same models: load them once
    models = load_models(Path("checkpoints/obama_bench_train"))
    waveform = load_audio(Path("speech.wav"), SAMPLE_RATE)
    frames = render(models, Path("data/characters/obama_bench_test"), waveform)
    write_video(Path("out.mkv"), frames, waveform)

Command line:
    python -m flash_lips.scripts.inference.audio_to_video \\
        --checkpoint-dir checkpoints/obama_bench_train --character obama_bench_test \\
        --audio speech.wav --output out.mp4
"""

import argparse
import logging
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from ..data.character_metadata import character_frame_rate
from ..data.config import CONFIG, FILES
from ..data.crop import Crop, character_crop
from ..models.audio_encoder import AudioEncoder
from ..models.audio_predictor import CHUNK_FRAMES_KEY, AudioPipeline
from ..models.character_loader import EDITOR_TYPES, pick_visual_editor
from ..models.config import AUDIO_PREDICTOR_CONFIG, FLASHLIPS_ENCODER_CONFIG
from ..models.editor_mask import editor_mask_of
from ..models.provenance import ALLOW_UNRECORDED_CROP_FLAG, check_crop, check_stage2_editor_pair
from ..models.visual_editor import VisualEditor, load_checkpoint as load_visual_editor_checkpoint
from ..preprocessing.audio_features import load_audio

_ROOT = Path(__file__).parents[2]  # flash_lips/

logger = logging.getLogger(__name__)

AUDIO_PIPELINE_BEST = "audio_pipeline_best.pt"
FPS = AUDIO_PREDICTOR_CONFIG.VIDEO_FPS
SAMPLE_RATE = AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE


@dataclass
class InferenceModels:
    """The models of the audio path, on one device and in eval mode (load_models sets it;
    models built in memory are the caller's to switch).

    Attributes:
        audio_pipeline: Stage 2, audio -> z_lips.
        visual_editor:  Stage 1 reconstruction editor or LipsChange editor.
        editor_type:    "stage1": the editor sees the frame with its mouth masked, as in
                        Stage 1 training; "lipschange": it sees the whole frame.
        checkpoints:    (name, extra_state) of the checkpoints the models were loaded from,
                        for check_models_crop; empty for models built in memory.
    """
    audio_pipeline: AudioPipeline
    visual_editor: VisualEditor
    editor_type: str
    checkpoints: Tuple[Tuple[str, Dict[str, Any]], ...] = ()

    def __post_init__(self):
        if self.editor_type not in EDITOR_TYPES:
            raise ValueError(f"editor_type must be one of {EDITOR_TYPES}, got {self.editor_type!r}")

    @property
    def device(self) -> torch.device:
        return next(self.audio_pipeline.parameters()).device


def load_audio_pipeline(path: Path, device: torch.device) -> Tuple[AudioPipeline, Dict[str, Any]]:
    """The Stage 2 model of a train_stage2 checkpoint, in eval mode, predicting in windows
    of its training chunk length, and the checkpoint's extra_state.

    Raises:
        FileNotFoundError: path does not exist.
        ValueError: the checkpoint does not record its training chunk length.
        RuntimeError: the checkpoint's weights do not fit the current model.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Stage 2 checkpoint not found: {path}. Train Stage 2 first: python -m "
            "flash_lips.scripts.training.train_stage2 --character <name> "
            "--lips-encoder <the editor's lips encoder> --output-dir <dir>"
        )
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    extra_state = dict(checkpoint.get("extra_state") or {})
    if CHUNK_FRAMES_KEY not in extra_state:
        raise ValueError(
            f"{path.name} does not record its training chunk length ({CHUNK_FRAMES_KEY} in its "
            "extra_state), the window Stage 2 predicts in; retrain it with the current train_stage2"
        )
    model = AudioPipeline(
        AudioEncoder(), z_lips_dim=FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM, window_frames=extra_state[CHUNK_FRAMES_KEY],
    )
    model.load_state_dict(checkpoint["audio_pipeline_state_dict"])
    return model.to(device).eval(), extra_state


def load_models(
    checkpoint_dir: Path,
    device: Optional[torch.device] = None,
    visual_editor_file: Optional[str] = None,
    audio_pipeline_file: str = AUDIO_PIPELINE_BEST,
) -> InferenceModels:
    """Load the Stage 2 model and the visual editor of a character's checkpoint directory.

    Args:
        checkpoint_dir:      The directory of the editor (a train_stage1 or train_lipschange
                             output directory).
        device:              Defaults to CUDA when available.
        visual_editor_file:  A file in checkpoint_dir. None picks the best available one
                             (LipsChange before Stage 1, EMA before live; character_loader).
                             A name starting with "lipschange" is a LipsChange editor.
        audio_pipeline_file: A train_stage2 checkpoint, in checkpoint_dir or an absolute path.

    Raises:
        FileNotFoundError: a checkpoint, or the editor's lips encoder, is missing.
        ValueError: the Stage 2 model learned another lips encoder's z_lips than the
            editor reads, or does not record its encoder.
    """
    checkpoint_dir = Path(checkpoint_dir)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if visual_editor_file is None:
        editor_path, editor_type = pick_visual_editor(checkpoint_dir)
    else:
        editor_path = checkpoint_dir / visual_editor_file
        if not editor_path.exists():
            raise FileNotFoundError(f"Visual editor checkpoint not found: {editor_path}")
        editor_type = "lipschange" if editor_path.name.startswith("lipschange") else "stage1"
    audio_path = checkpoint_dir / audio_pipeline_file

    logger.info(f"Visual editor ({editor_type}): {editor_path}")
    logger.info(f"Stage 2: {audio_path}")
    audio_pipeline, stage2_extra_state = load_audio_pipeline(audio_path, device)
    editor_checkpoint = load_visual_editor_checkpoint(editor_path, device=device, load_optimizer=False)
    editor_extra_state = dict(editor_checkpoint.metadata.get("extra_state") or {})
    check_stage2_editor_pair(audio_path, stage2_extra_state, editor_path, editor_extra_state)
    return InferenceModels(
        audio_pipeline, editor_checkpoint.model.eval(), editor_type,
        checkpoints=((f"Stage 2 checkpoint {audio_path.name}", stage2_extra_state),
                     (f"Visual editor {editor_path.name}", editor_extra_state)),
    )


def check_models_crop(models: InferenceModels, crop: Crop, data_what: str, allow_unrecorded: bool = False) -> None:
    """Refuse to run the models on frames of another crop than their checkpoints record
    (provenance.check_crop), and an editor built for another size.

    Raises:
        ValueError: a checkpoint records another crop, or none and allow_unrecorded is
            False; or the editor takes crops of another size.
    """
    for what, extra_state in models.checkpoints:
        check_crop(extra_state, what, crop, data_what, allow_unrecorded)
    if models.visual_editor.input_size != crop.face_size:
        raise ValueError(f"The visual editor takes {models.visual_editor.input_size} px crops; "
                         f"{data_what} is cut with {crop.describe()}")


@torch.no_grad()
def predict_z_lips(
    audio_pipeline: AudioPipeline,
    waveform: np.ndarray,
    seed: int = 0,
    n_steps: int = AUDIO_PREDICTOR_CONFIG.N_INFERENCE_STEPS,
) -> torch.Tensor:
    """(T, M) z_lips of a mono waveform at SAMPLE_RATE, one per frame at FPS.

    T is the number of frames the Stage 2 audio encoder makes of the waveform
    (audio_encoder.get_num_frames): one per 1 / FPS seconds. The flow-matching noise is
    drawn from `seed`, so the same audio and seed give the same z_lips.
    """
    device = next(audio_pipeline.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    audio = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))[None].to(device)
    return audio_pipeline.inference(audio, n_steps=n_steps, generator=generator)[0]


@torch.no_grad()
def edit_frames(
    visual_editor: VisualEditor,
    editor_type: str,
    frames: torch.Tensor,
    editor_masks: torch.Tensor,
    reference: torch.Tensor,
    z_lips: torch.Tensor,
) -> torch.Tensor:
    """Edit a batch of face crops to the mouths of z_lips.

    Args:
        visual_editor: The editor, in eval mode.
        editor_type:   "stage1" (the frame's editor mask is zeroed, as in Stage 1
                       training) or "lipschange" (the whole frame).
        frames:        (B, 3, H, W) RGB in [0, 1].
        editor_masks:  (B, 1, H, W), 1 where the editor's input is zeroed: the mask the
                       editor was trained with (VisualEditor.editor_mask, EditorMask.mask).
        reference:     (3, H, W) RGB in [0, 1], the same identity, unmasked.
        z_lips:        (B, M).

    Returns:
        (B, 3, H, W) edited crops in [0, 1].
    """
    if editor_type not in EDITOR_TYPES:
        raise ValueError(f"editor_type must be one of {EDITOR_TYPES}, got {editor_type!r}")
    source = frames * (1.0 - editor_masks) if editor_type == "stage1" else frames
    z_ref = visual_editor.encode(reference[None], deterministic=True).expand(len(frames), -1, -1, -1)
    references = reference[None].expand(len(frames), -1, -1, -1)
    return visual_editor(source, references, z_lips, z_ref=z_ref)


def bounce_indices(n_available: int, n: int) -> List[int]:
    """n positions in 0..n_available-1 that go forward, then back, and so on:
    0, 1, ..., n_available-1, n_available-2, ..., 0, 1, ..."""
    if n_available < 1:
        raise ValueError("No frames to choose from")
    if n_available == 1:
        return [0] * n
    period = 2 * (n_available - 1)
    return [k % period if k % period < n_available else period - k % period for k in range(n)]


def _read_frame(character_dir: Path, index: int) -> torch.Tensor:
    path = character_dir / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(index)
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Frame not found or unreadable: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1)


def _first_reference(character_dir: Path) -> int:
    path = character_dir / FILES.STAGE1_DIR / FILES.REFERENCE_DIR / FILES.REFERENCE_INDICES_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Reference pool not found: {path}. Pass reference_index, or select the pool: "
            "CharacterDataPipeline(<name>).select_reference_pool()"
        )
    return int(path.read_text().split()[0])


def render(
    models: InferenceModels,
    character_dir: Path,
    waveform: np.ndarray,
    frame_indices: Optional[Sequence[int]] = None,
    reference_index: Optional[int] = None,
    batch_size: int = 16,
    seed: int = 0,
    n_steps: int = AUDIO_PREDICTOR_CONFIG.N_INFERENCE_STEPS,
    allow_unrecorded_crop: bool = False,
) -> np.ndarray:
    """Edit a character's face crops to the mouths Stage 2 predicts for a waveform.

    Args:
        models:          load_models(...), or InferenceModels built from models in memory.
        character_dir:   A prepared character (data/characters/<name>) at FPS.
        waveform:        Mono float audio at SAMPLE_RATE.
        frame_indices:   The character frame edited for each output frame, one per frame
                         of the audio. None: the character's frames from the first, going
                         back and forth when the audio is longer (bounce_indices). The
                         frames are the saved crops: where face detection failed, a crop is
                         missing, so frame k is not always at k / FPS in the source video
                         (landmarks/source_indices.npy has each crop's time).
        reference_index: The character frame used as the reference. None: the first frame
                         of the character's reference pool.
        batch_size:      Frames per editor call.
        seed, n_steps:   Stage 2 sampling (predict_z_lips).
        allow_unrecorded_crop: run checkpoints that record no crop (check_models_crop).

    Returns:
        (T, S, S, 3) uint8 RGB edited crops, T frames at FPS for the audio, S the
        character's crop size.

    Raises:
        FileNotFoundError: a frame, the landmarks, metadata.json or the reference pool is missing.
        ValueError: the character is not at FPS; frame_indices does not have T entries
            within the character's frames; or the models were trained on another crop
            than the character's (check_models_crop).
    """
    from ..training.mask_generator import MaskGenerator

    character_dir = Path(character_dir)
    fps = character_frame_rate(character_dir)
    if abs(fps - FPS) > CONFIG.FPS_TOLERANCE * FPS:
        raise ValueError(f"{character_dir.name} is at {fps:g} fps; Stage 2 makes {FPS} frames per second")
    landmarks_path = character_dir / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE
    if not landmarks_path.exists():
        raise FileNotFoundError(f"Landmarks not found: {landmarks_path}")
    crop = character_crop(character_dir)
    check_models_crop(models, crop, f"{character_dir.name}'s frames", allow_unrecorded_crop)
    landmarks = np.load(landmarks_path)
    masks = MaskGenerator.for_crop(crop, landmarks)

    z_lips = predict_z_lips(models.audio_pipeline, waveform, seed=seed, n_steps=n_steps)
    n_frames = len(z_lips)
    if frame_indices is None:
        frame_indices = bounce_indices(len(landmarks), n_frames)
        if n_frames > len(landmarks):
            logger.info(f"The audio needs {n_frames} frames, the character has {len(landmarks)}: going back and forth")
    frame_indices = list(frame_indices)
    if len(frame_indices) != n_frames:
        raise ValueError(f"frame_indices has {len(frame_indices)} entries; the audio has {n_frames} frames")
    if min(frame_indices) < 0 or max(frame_indices) >= len(landmarks):
        raise ValueError(f"frame_indices must lie in 0..{len(landmarks) - 1}")
    if reference_index is None:
        reference_index = _first_reference(character_dir)

    device = models.device
    editor_mask = editor_mask_of(models.visual_editor)
    reference = _read_frame(character_dir, reference_index).to(device)
    out = np.empty((n_frames, crop.face_size, crop.face_size, 3), dtype=np.uint8)
    for start in range(0, n_frames, batch_size):
        batch = frame_indices[start:start + batch_size]
        frames = torch.stack([_read_frame(character_dir, i) for i in batch]).to(device)
        editor_masks = torch.stack([editor_mask.mask(masks, i) for i in batch]).to(device)
        edited = edit_frames(
            models.visual_editor, models.editor_type, frames, editor_masks, reference,
            z_lips[start:start + len(batch)],
        )
        out[start:start + len(batch)] = (
            (edited.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        )
    return out


def write_video(
    path: Path,
    frames: np.ndarray,
    waveform: np.ndarray,
    fps: float = FPS,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    """Write (T, H, W, 3) uint8 RGB frames with a mono float waveform.

    .mp4: H.264 (yuv420p, CRF 18) and AAC, for watching.
    .mkv: lossless H.264 in RGB (libx264rgb, qp 0) and 16-bit PCM, for measuring: the
    decoded frames are the frames given.

    Raises:
        ValueError: the suffix is neither .mp4 nor .mkv, or the frames are not uint8 RGB.
    """
    import av

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".mp4", ".mkv"):
        raise ValueError(f"Write .mp4 (to watch) or .mkv (lossless), not {path}")
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError(f"Expected (T, H, W, 3) uint8 frames, got {frames.dtype} {frames.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    lossless = suffix == ".mkv"
    audio = np.clip(np.asarray(waveform, dtype=np.float32), -1.0, 1.0)

    with av.open(str(path), "w") as out:
        if lossless:
            video = out.add_stream("libx264rgb", rate=Fraction(fps).limit_denominator(1001), options={"qp": "0"})
            video.pix_fmt = "rgb24"
            audio_stream = out.add_stream("pcm_s16le", rate=sample_rate, layout="mono")
            samples, sample_format = (audio * 32767).astype(np.int16), "s16"
        else:
            video = out.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001), options={"crf": "18"})
            video.pix_fmt = "yuv420p"
            audio_stream = out.add_stream("aac", rate=sample_rate, layout="mono")
            samples, sample_format = audio, "flt"
        video.width, video.height = frames.shape[2], frames.shape[1]

        for frame in frames:
            out.mux(video.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")))
        out.mux(video.encode(None))
        chunk = sample_rate // 10
        for start in range(0, len(samples), chunk):
            piece = av.AudioFrame.from_ndarray(
                np.ascontiguousarray(samples[None, start:start + chunk]), format=sample_format, layout="mono",
            )
            piece.sample_rate = sample_rate
            out.mux(audio_stream.encode(piece))
        out.mux(audio_stream.encode(None))
    return path


def audio_to_video(
    checkpoint_dir: Path,
    character: str,
    audio_path: Path,
    output_path: Path,
    data_root: Path = _ROOT / "data/characters",
    visual_editor_file: Optional[str] = None,
    audio_pipeline_file: str = AUDIO_PIPELINE_BEST,
    frame_indices: Optional[Sequence[int]] = None,
    reference_index: Optional[int] = None,
    device: Optional[torch.device] = None,
    batch_size: int = 16,
    seed: int = 0,
    n_steps: int = AUDIO_PREDICTOR_CONFIG.N_INFERENCE_STEPS,
    allow_unrecorded_crop: bool = False,
) -> np.ndarray:
    """Make a video of a character's face crops speaking an audio file.

    Loads the models (load_models), reads the audio at SAMPLE_RATE (any file FFmpeg reads,
    audio or video), edits the character's crops (render) and writes them with the audio
    (write_video).

    Args:
        checkpoint_dir: Directory of the editor (Stage 1 or LipsChange).
        character:      The character whose crops are edited, a directory in data_root.
        audio_path:     The driving audio.
        output_path:    .mp4 to watch, .mkv to measure (lossless).
        Other arguments: see load_models and render.

    Returns:
        (T, H, W, 3) uint8 RGB frames written, T frames at FPS for the audio.
    """
    models = load_models(checkpoint_dir, device, visual_editor_file, audio_pipeline_file)
    waveform = load_audio(audio_path, SAMPLE_RATE)
    frames = render(
        models, Path(data_root) / character, waveform, frame_indices=frame_indices,
        reference_index=reference_index, batch_size=batch_size, seed=seed, n_steps=n_steps,
        allow_unrecorded_crop=allow_unrecorded_crop,
    )
    write_video(output_path, frames, waveform)
    logger.info(f"Wrote {len(frames)} frames ({len(frames) / FPS:.2f} s) to {output_path}")
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Audio to video: a character's face crops speaking an audio file")
    parser.add_argument("--checkpoint-dir", type=Path, required=True, help="The editor's directory (Stage 1 or LipsChange)")
    parser.add_argument("--character", required=True, help="Character whose face crops are edited")
    parser.add_argument("--audio", type=Path, required=True, help="Driving audio (any file FFmpeg reads)")
    parser.add_argument("--output", type=Path, required=True, help=".mp4 to watch, .mkv lossless")
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data/characters")
    parser.add_argument("--visual-editor", help="Visual editor file in the checkpoint dir (default: the best available)")
    parser.add_argument("--audio-pipeline", default=AUDIO_PIPELINE_BEST,
                        help="Stage 2 checkpoint: a file in the checkpoint dir or an absolute path")
    parser.add_argument("--reference-index", type=int, help="Reference frame (default: the first of the reference pool)")
    parser.add_argument("--device", help="cuda or cpu (default: cuda when available)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(ALLOW_UNRECORDED_CROP_FLAG, action="store_true",
                        help="Run checkpoints that record no crop as though trained on the character's crop "
                             "(refused without it)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    audio_to_video(
        args.checkpoint_dir, args.character, args.audio, args.output,
        data_root=args.data_root, visual_editor_file=args.visual_editor,
        audio_pipeline_file=args.audio_pipeline, reference_index=args.reference_index,
        device=torch.device(args.device) if args.device else None,
        batch_size=args.batch_size, seed=args.seed, allow_unrecorded_crop=args.allow_unrecorded_crop,
    )


if __name__ == "__main__":
    main()
