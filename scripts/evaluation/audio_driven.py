"""
Audio-driven evaluation: the whole pipeline (audio → Stage 2 → z_lips → editor → decode)
renders the held-out clip's frames, and the core scores them.

The models are loaded as the inference entry point loads them
(scripts/inference/audio_to_video.py, `load_models`, which refuses a Stage 2 model and an
editor of different lips encoders) and Stage 2 predicts the z_lips as it does
(`predict_z_lips`). The clip is then edited exactly as the Stage 1 evaluation edits it
(stage1.edit_clip: the clip's own frames, references from the trained character's pool),
so an audio-driven score differs from the Stage 1 self-driven score of the same editor only
by where the z_lips come from.
"""

from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .clip import SAMPLES_PER_FRAME, HeldOutClip
from .score import ClipReference, Scorers, score_output
from .stage1 import edit_clip


def render_clip(
    models,
    clip: HeldOutClip,
    audio: np.ndarray,
    references: np.ndarray,
    batch_size: int = 8,
    amp: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """(T, 256, 256, 3) RGB uint8: the clip's frames, in order, with mouths from `audio`.

    Args:
        models: audio_to_video.load_models(...).
        audio: mono int16 at 16 kHz, len(clip) * 640 samples.
        references: the trained character's reference pool (stage1.reference_pool).
        seed: Stage 2's sampling noise.

    Raises:
        ValueError: the audio does not cover the clip, or Stage 2 returns another frame count.
    """
    from ..inference.audio_to_video import predict_z_lips

    if len(audio) != len(clip) * SAMPLES_PER_FRAME:
        raise ValueError(f"The driving audio has {len(audio)} samples; the clip needs {len(clip) * SAMPLES_PER_FRAME}")
    z_lips = predict_z_lips(models.audio_pipeline, audio.astype(np.float32) / 32768.0, seed=seed)
    if len(z_lips) != len(clip):
        raise ValueError(f"Stage 2 made {len(z_lips)} frames of {len(clip)} frames' audio")
    device = next(models.visual_editor.parameters()).device
    return edit_clip(models.visual_editor, clip, z_lips.to(device), references, models.editor_type, batch_size, amp)


def evaluate_audio_driven(
    models,
    clip: HeldOutClip,
    reference: ClipReference,
    scorers: Scorers,
    references: np.ndarray,
    driving_audio: Optional[np.ndarray] = None,
    batch_size: int = 8,
    amp: bool = False,
    save_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Render the clip from audio and score it: self-driven with the clip's own audio,
    cross-driven with `driving_audio` (mono int16 at 16 kHz; the clip is cut to its length).

    Args:
        models:     audio_to_video.load_models(...).
        references: the trained character's reference pool (stage1.reference_pool).
        save_path:  write the rendered clip with its driving audio here (lossless .mkv).

    Raises:
        ValueError: the driving audio is shorter than the clip.
    """
    from .media import write_video

    if driving_audio is None:
        audio = clip.audio
    else:
        n = min(len(clip), len(driving_audio) // SAMPLES_PER_FRAME)
        if n < len(clip):
            raise ValueError(
                f"The driving audio covers {n} of the clip's {len(clip)} frames: cut the clip "
                "(load_clip(max_frames=...)) or use longer audio"
            )
        audio = driving_audio[:n * SAMPLES_PER_FRAME]
    frames = render_clip(models, clip, audio, references, batch_size, amp)
    if save_path is not None:
        write_video(save_path, frames, 25.0, audio)
    return score_output(frames, audio, clip, reference, scorers, self_driven=driving_audio is None)
