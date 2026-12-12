"""
Audio-driven evaluation: the whole pipeline (audio → Stage 2 → z_lips → editor → decode)
renders the held-out clip's frames, and the core scores them.

The rendering is the inference entry point, scripts/inference/audio_to_video.py
(`load_models`, `render`); this module only feeds it the clip and the driving audio and
hands the frames to the scorer.
"""

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from .clip import SAMPLES_PER_FRAME, HeldOutClip
from .score import ClipReference, Scorers, score_output


def render_clip(models, clip: HeldOutClip, audio: np.ndarray, batch_size: int = 16, seed: int = 0) -> np.ndarray:
    """(T, 256, 256, 3) RGB uint8: the clip's frames, in order, with mouths from `audio`.

    Args:
        models: audio_to_video.load_models(...).
        audio: mono int16 at 16 kHz, len(clip) * 640 samples.

    Raises:
        ValueError: the audio does not cover the clip, or Stage 2 returns another frame count.
    """
    from ..inference.audio_to_video import render

    if len(audio) != len(clip) * SAMPLES_PER_FRAME:
        raise ValueError(f"The driving audio has {len(audio)} samples; the clip needs {len(clip) * SAMPLES_PER_FRAME}")
    frames = render(
        models, clip.directory, audio.astype(np.float32) / 32768.0,
        frame_indices=clip.stems.tolist(), batch_size=batch_size, seed=seed,
    )
    if len(frames) != len(clip):
        raise ValueError(f"Stage 2 made {len(frames)} frames of {len(clip)} frames' audio")
    return frames


def evaluate_audio_driven(
    checkpoint_dir: Path,
    clip: HeldOutClip,
    reference: ClipReference,
    scorers: Scorers,
    driving_audio: Optional[np.ndarray] = None,
    device: Optional[torch.device] = None,
    audio_pipeline_file: Optional[str] = None,
) -> Dict[str, object]:
    """Render the clip from audio and score it: self-driven with the clip's own audio,
    cross-driven with `driving_audio` (mono int16 at 16 kHz; the clip is cut to its length).

    Args:
        checkpoint_dir:      the editor's directory (audio_to_video.load_models).
        audio_pipeline_file: the Stage 2 checkpoint, in checkpoint_dir or an absolute path;
                             None takes load_models' default.
    """
    from ..inference.audio_to_video import AUDIO_PIPELINE_BEST, load_models

    models = load_models(Path(checkpoint_dir), device, audio_pipeline_file=audio_pipeline_file or AUDIO_PIPELINE_BEST)
    if driving_audio is None:
        frames = render_clip(models, clip, clip.audio)
        return score_output(frames, clip.audio, clip, reference, scorers, self_driven=True)
    n = min(len(clip), len(driving_audio) // SAMPLES_PER_FRAME)
    if n < len(clip):
        raise ValueError(
            f"The driving audio covers {n} of the clip's {len(clip)} frames: cut the clip "
            "(load_clip(max_frames=...)) or use longer audio"
        )
    audio = driving_audio[:n * SAMPLES_PER_FRAME]
    frames = render_clip(models, clip, audio)
    return score_output(frames, audio, clip, reference, scorers, self_driven=False)
