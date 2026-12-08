"""
Lip sync and mouth opening of the Stage 1 models during training: the trainer calls a
Stage1SyncValidation on its validation epochs, logs the numbers to TensorBoard and keeps
the models with the highest self-driven Sync-C (*_best_sync.pt). A low validation loss
does not mean a moving mouth: these numbers are the measure of a muted mouth.

The models edit a fixed held-out clip twice (stage1.run_editor, the inputs of training's
validation): self-driven, every frame with its own z_lips, and cross-driven, every frame
with the z_lips and audio of the clip half its length later (stage1.shifted_driver, as
EX-01's stage1 command drives it by default). Self-driven, what the mask leaves of the
frame agrees with z_lips, so a model that reads the mouth from it scores well; only the
cross-driven numbers show whether the mouth follows z_lips. A model can score near the
ground truth self-driven and still move the mouth through much less range cross-driven
(EX-02 measures both).

The output is scored as the evaluation CLI scores it, with one difference: SyncNet and FAN
look at the face boxes of the ground-truth frames instead of detecting a face in each
output. The output is the same aligned crop as its ground truth, so the boxes are the same
for a good model; for an early, blurred one, detection could miss the face and the measure
would fail or follow the detector rather than the mouth.
"""

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from .clip import load_clip
from .landmarks import FanLandmarks
from .metrics import mouth_opening, opening_summary
from .stage1 import check_editor_type, reference_pool, run_editor, self_driver, shifted_driver
from .syncnet import SyncNetScorer

logger = logging.getLogger(__name__)


def cross_opening(opening: np.ndarray, edited: np.ndarray, shift: int) -> Dict[str, float]:
    """Mouth opening of a cross-driven output: the clip driven by itself `shift` frames
    later, so the driver's opening is the edited frames' opening rolled by `shift`.

    Returns opening_summary against the driver (opening_ratio, opening_std_ratio,
    opening_corr, ...) and opening_corr_edited, the per-frame correlation with the edited
    frames' own opening. The edited frame and its driver are different moments, so a
    mouth drawn from what the mask leaves of the edited frame, instead of from z_lips,
    raises opening_corr_edited and lowers opening_corr.
    """
    out = opening_summary(opening, np.roll(edited, -shift), paired=True)
    out["opening_corr_edited"] = float(np.corrcoef(opening, edited)[0, 1])
    return out


class Stage1SyncValidation:
    """Sync-C, Sync-D and the mouth opening of the Stage 1 models on a held-out clip,
    self-driven and cross-driven.

    Args:
        clip_dir: a held-out clip prepared by prepare_character and extract_blendshapes
            (evaluation.clip.load_clip), at 25 fps.
        reference_dir: the character directory whose reference pool supplies the
            references: the trained character.
        editor_type: "stage1" or "lipschange", the input the editor takes (stage1.run_editor).
        max_frames: score the clip's first max_frames frames (None: all of them); the
            cross-driven driver wraps round within them.
        device: where the scorers run.
        amp: run the editor under fp16 autocast, as training does.
        batch_size: frames per editor call.

    Raises:
        FileNotFoundError, ValueError: the clip or the reference pool is missing or
            unusable, or no face track spans the clip's ground truth.
    """

    def __init__(
        self,
        clip_dir: Path,
        reference_dir: Path,
        editor_type: str,
        max_frames: Optional[int] = None,
        device: Optional[torch.device] = None,
        amp: bool = False,
        batch_size: int = 8,
    ):
        check_editor_type(editor_type)
        self.editor_type = editor_type
        self.clip = load_clip(Path(clip_dir), max_frames=max_frames, with_blendshapes=True)
        self.driver = self_driver(self.clip)
        self.cross_shift = len(self.clip) // 2
        self.cross_driver = shifted_driver(self.clip, self.cross_shift)
        self.references = reference_pool(Path(reference_dir))
        self.amp = amp
        self.batch_size = batch_size
        self.sync = SyncNetScorer(device)
        self.fan = FanLandmarks(device)
        self.sync_track = self.sync.face_track(self.clip.frames)
        self.fan_faces = self.fan.faces(self.clip.frames)
        self.truth_opening = mouth_opening(self.fan(self.clip.frames, self.fan_faces))
        truth_sync = self.score_sync(self.clip.frames)
        self.ground_truth = {
            "sync_c": truth_sync.lse_c,
            "sync_d": truth_sync.lse_d,
            "sync_offset": float(truth_sync.offset),
        }
        logger.info(
            "Sync validation on %s (%d frames): ground truth Sync-C %.3f, Sync-D %.3f, offset %d",
            self.clip.name, len(self.clip), truth_sync.lse_c, truth_sync.lse_d, truth_sync.offset,
        )

    def score_sync(self, frames: np.ndarray, audio: Optional[np.ndarray] = None):
        """SyncScore of frames of the clip, in the ground truth's track, with the clip's
        audio or the given audio (the cross-driven driver's)."""
        audio = self.clip.audio if audio is None else audio
        return self.sync.score_crops(self.sync.track_crops(frames, self.sync_track), audio)

    def score(self, frames: np.ndarray) -> Dict[str, float]:
        """The numbers of an output of the clip: Sync-C, Sync-D, the AV offset in frames,
        and the mouth opening against the ground truth (ratio of the means, ratio of the
        spreads, per-frame correlation)."""
        sync = self.score_sync(frames)
        opening = opening_summary(
            mouth_opening(self.fan(frames, self.fan_faces)), self.truth_opening, paired=True,
        )
        return {
            "sync_c": sync.lse_c,
            "sync_d": sync.lse_d,
            "sync_offset": float(sync.offset),
            "opening_ratio": opening["opening_ratio"],
            "opening_std_ratio": opening["opening_std_ratio"],
            "opening_corr": opening["opening_corr"],
        }

    def score_cross(self, frames: np.ndarray) -> Dict[str, float]:
        """The numbers of a cross-driven output (driven by self.cross_driver), prefixed
        cross_: Sync-C, Sync-D and the AV offset with the driver's audio, and
        cross_opening (ratio, spread ratio and correlation against the driver's opening,
        and the correlation with the edited frames' own)."""
        sync = self.score_sync(frames, self.cross_driver.audio)
        opening = cross_opening(
            mouth_opening(self.fan(frames, self.fan_faces)), self.truth_opening, self.cross_shift,
        )
        return {
            "cross_sync_c": sync.lse_c,
            "cross_sync_d": sync.lse_d,
            "cross_sync_offset": float(sync.offset),
            "cross_opening_ratio": opening["opening_ratio"],
            "cross_opening_std_ratio": opening["opening_std_ratio"],
            "cross_opening_corr": opening["opening_corr"],
            "cross_opening_corr_edited": opening["opening_corr_edited"],
        }

    def __call__(self, lips_encoder: torch.nn.Module, visual_editor: torch.nn.Module) -> Dict[str, float]:
        """Edit the clip self-driven and cross-driven with the models (left in eval mode)
        and score both: score's keys and score_cross's."""
        metrics = {}
        for driver, scorer in ((self.driver, self.score), (self.cross_driver, self.score_cross)):
            frames = run_editor(
                lips_encoder, visual_editor, self.clip, driver, self.references, self.editor_type,
                batch_size=self.batch_size, amp=self.amp,
            )
            metrics.update(scorer(frames))
        return metrics
