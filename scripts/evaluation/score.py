"""
The core of the harness: scores output frames against a held-out clip, whatever made them
(this repo's editor, the audio-driven pipeline, or another editor).

The output is one 256-px aligned crop per clip frame, in clip order, edited from that
frame. Two modes:

- self-driven: the output was driven by the clip's own mouth or audio, so the clip's
  frames are the ground truth. Every metric applies.
- cross-driven: the output was driven by other audio (or another clip's mouth). Sync is
  scored against the driving audio; the mouth is compared with the driving frames when
  they exist (paired), else with the clip's own opening statistics; the seam is compared
  with the clip frames that were edited. Image quality needs a ground truth: left out.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from ..models.editor_mask import LANDMARK_EDITOR_MASK, EditorMask
from .clip import HeldOutClip
from .landmarks import FanLandmarks
from .media import read_audio, read_video
from .metrics import Lpips, image_quality, lmd, masks_of, mouth_opening, opening_summary, seam_colour
from .syncnet import SyncNetScorer, SyncScore


class Scorers:
    """The evaluation models, loaded on first use and shared between calls."""

    def __init__(self, device: Optional[torch.device] = None, sync_codec_round_trip: bool = True):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.sync_codec_round_trip = sync_codec_round_trip
        self._sync: Optional[SyncNetScorer] = None
        self._fan: Optional[FanLandmarks] = None
        self._lpips: Optional[Lpips] = None

    @property
    def sync(self) -> SyncNetScorer:
        if self._sync is None:
            self._sync = SyncNetScorer(self.device, codec_round_trip=self.sync_codec_round_trip)
        return self._sync

    @property
    def fan(self) -> FanLandmarks:
        if self._fan is None:
            self._fan = FanLandmarks(self.device)
        return self._fan

    @property
    def lpips(self) -> Lpips:
        if self._lpips is None:
            self._lpips = Lpips(self.device)
        return self._lpips


@dataclass
class ClipReference:
    """What the scorer needs of a clip, computed once per clip.

    fan: (T, 68, 2) FAN landmarks of the clip frames.
    mouth_masks, lips_masks: (T, H, W) the editor's masks of the clip frames.
    sync: the clip's own Sync scores (its frames with its audio): the ground-truth row.
    """
    fan: np.ndarray
    mouth_masks: np.ndarray
    lips_masks: np.ndarray
    sync: SyncScore

    @property
    def opening(self) -> np.ndarray:
        return mouth_opening(self.fan)


def clip_reference(clip: HeldOutClip, scorers: Scorers,
                   editor_mask: EditorMask = LANDMARK_EDITOR_MASK) -> ClipReference:
    """editor_mask: the input mask of the editor whose output is scored
    (editor_mask_of(editor)): the seam is the edge of that mask."""
    mouth, lips = masks_of(clip.landmarks, clip.frames.shape[1:3], editor_mask)
    return ClipReference(
        fan=scorers.fan(clip.frames),
        mouth_masks=mouth,
        lips_masks=lips,
        sync=scorers.sync.score(clip.frames, clip.audio),
    )


def ground_truth_report(clip: HeldOutClip, reference: ClipReference) -> Dict[str, object]:
    """The clip's own numbers: the bar a self-driven output is compared with."""
    opening = reference.opening
    return {
        "frames": len(clip),
        "gaps": len(clip.gaps()),
        "sync": reference.sync.as_dict(),
        "mouth": {"opening_mean": float(opening.mean()), "opening_std": float(opening.std())},
    }


def score_output(
    output: np.ndarray,
    audio: np.ndarray,
    clip: HeldOutClip,
    reference: ClipReference,
    scorers: Scorers,
    self_driven: bool,
    driver_fan: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Every metric of one output.

    Args:
        output: (T, H, W, 3) RGB uint8, one edited frame per clip frame.
        audio: the driving audio, mono int16 at 16 kHz, 640 samples per frame.
        clip: the held-out clip whose frames were edited.
        reference: clip_reference(clip).
        self_driven: the output was driven by the clip's own mouth or audio.
        driver_fan: cross-driven by another video's mouth: that video's (T, 68, 2) FAN
            landmarks, for the paired mouth metrics.

    Raises:
        ValueError: the output does not match the clip frame for frame, or a metric
            cannot be computed (no face found, empty seam band).
    """
    if output.shape != clip.frames.shape:
        raise ValueError(
            f"The output has frames {output.shape}, the clip {clip.frames.shape}: one edited "
            "frame per clip frame, same size"
        )
    if self_driven and driver_fan is not None:
        raise ValueError("A self-driven output follows the clip's own mouth: no driver landmarks")

    report: Dict[str, object] = {
        "mode": "self" if self_driven else "cross",
        "frames": len(output),
        "sync": scorers.sync.score(output, audio).as_dict(),
    }

    fan = scorers.fan(output)
    opening = mouth_opening(fan)
    paired = reference.fan if self_driven else driver_fan
    if paired is not None:
        mouth = opening_summary(opening, mouth_opening(paired), paired=True)
        mouth["lmd"] = float(lmd(fan, paired).mean())
    else:
        mouth = opening_summary(opening, reference.opening, paired=False)
    report["mouth"] = mouth

    report["seam"] = seam_colour(output, clip.frames, reference.mouth_masks, reference.lips_masks, clip.landmarks)
    if self_driven:
        report["image"] = image_quality(output, clip.frames, reference.lips_masks, scorers.lpips)
    return report


def score_video_file(
    video: Path,
    clip: HeldOutClip,
    reference: ClipReference,
    scorers: Scorers,
    self_driven: bool,
    driving_audio: Optional[Path] = None,
    driver_fan: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """score_output of a video file of aligned crops. Its own audio track is the driving
    audio unless driving_audio names another file.

    Raises:
        ValueError: the video is not at 25 fps, or has no audio and none is given.
    """
    frames, fps = read_video(video)
    if abs(fps - 25.0) > 1e-3:
        raise ValueError(f"{video} runs at {fps} fps; the evaluation needs 25 fps")
    audio = read_audio(driving_audio if driving_audio is not None else video)
    report = score_output(frames, audio, clip, reference, scorers, self_driven, driver_fan)
    report["video"] = str(video)
    return report
