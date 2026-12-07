"""
Lip sync and mouth opening of the Stage 1 models during training: the trainer calls a
Stage1SyncValidation on its validation epochs, logs the numbers to TensorBoard and keeps
the models with the highest Sync-C (*_best_sync.pt). A low validation loss does not
mean a moving mouth: these numbers are the measure of a muted mouth.

The models edit a fixed held-out clip self-driven (stage1.run_editor, the inputs of
training's validation), and the output is scored as the evaluation CLI scores it, with one
difference: SyncNet and FAN look at the face boxes of the ground-truth frames instead of
detecting a face in each output. The output is the same aligned crop as its ground truth,
so the boxes are the same for a good model; for an early, blurred one, detection could
miss the face and the measure would fail or follow the detector rather than the mouth.
"""

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from .clip import load_clip
from .landmarks import FanLandmarks
from .metrics import mouth_opening, opening_summary
from .stage1 import reference_pool, run_editor, self_driver
from .syncnet import SyncNetScorer

logger = logging.getLogger(__name__)


class Stage1SyncValidation:
    """Sync-C, Sync-D and the mouth-opening ratio of the Stage 1 models on a held-out clip.

    Args:
        clip_dir: a held-out clip prepared by prepare_character and extract_blendshapes
            (evaluation.clip.load_clip), at 25 fps.
        reference_dir: the character directory whose reference pool supplies the
            references: the trained character.
        max_frames: score the clip's first max_frames frames (None: all of them).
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
        max_frames: Optional[int] = None,
        device: Optional[torch.device] = None,
        amp: bool = False,
        batch_size: int = 8,
    ):
        self.clip = load_clip(Path(clip_dir), max_frames=max_frames, with_blendshapes=True)
        self.driver = self_driver(self.clip)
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

    def score_sync(self, frames: np.ndarray):
        """SyncScore of frames of the clip, with the clip's audio, in the ground truth's track."""
        return self.sync.score_crops(self.sync.track_crops(frames, self.sync_track), self.clip.audio)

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

    def __call__(self, lips_encoder: torch.nn.Module, visual_editor: torch.nn.Module) -> Dict[str, float]:
        """Edit the clip self-driven with the models (left in eval mode) and score it."""
        frames = run_editor(
            lips_encoder, visual_editor, self.clip, self.driver, self.references,
            batch_size=self.batch_size, amp=self.amp,
        )
        return self.score(frames)
