"""
A gain on the driver's mouth: the Stage 1 editor driven with the mouth pushed past its
usual range (stage1.run_editor's gain), to tell an editor that cannot render a wider mouth
from a z_lips that never asks for one
(docs/tickets/experiments/tickets/EX-09-can-the-editor-open-the-mouth-wider).

The lips encoder (models/flashlips_encoder.py) sums two terms into z_lips: z_main, from
the driving frame's MediaPipe blendshapes through an MLP, and z_add, from the driving
frame's mouth crop through a CNN. A gain enters at one of two places:

- The blendshapes (GAIN_MOUTH: the ticket's jaw and mouth channels; GAIN_JAW: jawOpen
  alone, MOUTH_GAIN_CONFIG): those channels are multiplied by the gain before the encoder.
  Values past the trained character's range, and past MediaPipe's scale of 1, are kept,
  not clipped; blendshape_reach records how far they go. Only z_main sees the gain: the
  mouth crop, and so z_add, stays the driving frame's own. The MLP ends in a LayerNorm,
  which gives every z_main the same mean and spread over its channels before the
  LayerNorm's own scale and shift: a gain can turn z_main, not lengthen it.
- z_lips (GAIN_Z_LIPS): z̄ + g (z − z̄), with z̄ the mean z_lips over the driver's frames.
  Every frame's code lies g times as far from the clip's average mouth, and the average
  mouth stays where it is. A gain on the raw vector would scale z̄ too, moving even the
  average mouth's code to where training never put one, and mix a wider range with a
  changed rest pose.

code_readings says how far a gain gets along that path: the spread of z_main, z_add and
z_lips about their means over the driver's frames, gained over ungained, and how far the
gain moves each frame's code. Whether the editor follows is read off its output, by the
sync check (validation.Stage1SyncValidation).
"""

import json
import math
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from ..data.config import FILES
from ..data.editor_mask_files import train_split_file
from .config import MOUTH_GAIN_CONFIG

GAIN_MOUTH = "mouth"    # the ticket's jaw and mouth blendshapes
GAIN_JAW = "jaw"        # jawOpen alone
GAIN_Z_LIPS = "z_lips"  # z_lips about its mean over the driver's frames
GAIN_TARGETS = (GAIN_MOUTH, GAIN_JAW, GAIN_Z_LIPS)
# The blendshape patterns of each target that gains blendshapes
BLENDSHAPE_GAINS: Dict[str, Tuple[str, ...]] = {
    GAIN_MOUTH: MOUTH_GAIN_CONFIG.MOUTH_BLENDSHAPES,
    GAIN_JAW: MOUTH_GAIN_CONFIG.JAW_BLENDSHAPES,
}
# The lips encoder's terms, as stage1.lips_terms returns them
TERMS = ("z_main", "z_add", "z_lips")
# Where each target's gain enters, as a sweep's report states it
_BLENDSHAPE_PATH = ("the driver's blendshapes, before the lips encoder, not clipped: only z_main sees the gain; "
                    "z_add, from the driving frame's mouth crop, is not gained")
GAIN_PATHS: Dict[str, str] = {
    GAIN_MOUTH: _BLENDSHAPE_PATH,
    GAIN_JAW: _BLENDSHAPE_PATH,
    GAIN_Z_LIPS: "z_lips after the lips encoder, about its mean over the driver's frames, z̄ + g (z − z̄): "
                 "both terms are gained",
}


def check_gain(target: str, value: float) -> None:
    """Raises ValueError unless target is one of GAIN_TARGETS and value a finite number
    above 0."""
    if target not in GAIN_TARGETS:
        raise ValueError(f"The gain's target must be one of {GAIN_TARGETS}, got {target!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"A gain must be a finite number above 0, got {value!r}")


def blendshape_names(directory: Path) -> List[str]:
    """The column names of a character's blendshapes.npy, in column order.

    Raises:
        FileNotFoundError: blendshapes_names.json is missing.
    """
    directory = Path(directory)
    path = directory / FILES.LANDMARKS_DIR / FILES.BLENDSHAPE_NAMES_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"Blendshape names not found: {path}. Run: python -m "
            f"flash_lips.scripts.preprocessing.extract_blendshapes --name {directory.name}"
        )
    return list(json.loads(path.read_text(encoding="utf-8")))


def resolve_channels(patterns: Sequence[str], names: Sequence[str]) -> Tuple[str, ...]:
    """The names matched by any of the shell patterns (case-sensitive), in column order.

    Raises:
        ValueError: a pattern matches no name.
    """
    unmatched = [p for p in patterns if not any(fnmatchcase(n, p) for n in names)]
    if unmatched:
        raise ValueError(f"The blendshape patterns {unmatched} match none of the {len(names)} names {list(names)}")
    return tuple(n for n in names if any(fnmatchcase(n, p) for p in patterns))


@dataclass(frozen=True)
class MouthGain:
    """A gain on the driver's mouth; mouth_gain makes one from a target and the
    blendshape names.

    Attributes:
        target: one of GAIN_TARGETS.
        value: the gain, a finite number above 0; 1 leaves the edit as it is.
        channels: the blendshape names the gain multiplies, in column order; empty for
            GAIN_Z_LIPS.
        columns: their columns in blendshapes.npy.
        width: the number of blendshape columns the names describe; 0 for GAIN_Z_LIPS.

    Raises:
        ValueError: an unknown target or a value not above 0 (check_gain); a blendshape
            target without channels, or with columns that do not match them.
    """
    target: str
    value: float
    channels: Tuple[str, ...] = ()
    columns: Tuple[int, ...] = ()
    width: int = 0

    def __post_init__(self):
        check_gain(self.target, self.value)
        if self.on_blendshapes and not (self.channels and len(self.columns) == len(self.channels)
                                        and all(0 <= c < self.width for c in self.columns)):
            raise ValueError(f"A {self.target!r} gain needs its channels and their columns: make it with mouth_gain")

    @property
    def on_blendshapes(self) -> bool:
        """The gain multiplies blendshapes, before the lips encoder."""
        return self.target in BLENDSHAPE_GAINS

    @property
    def label(self) -> str:
        """A short name, e.g. mouth_x1.5."""
        return f"{self.target}_x{self.value:g}"

    def describe(self) -> Dict[str, object]:
        return {"target": self.target, "value": self.value, "channels": list(self.channels)}

    def blendshapes(self, values: np.ndarray) -> np.ndarray:
        """(T, width) float32 copy of the blendshapes with the gain's channels multiplied
        by the gain, not clipped; the blendshapes unchanged for GAIN_Z_LIPS.

        Raises:
            ValueError: the blendshapes do not have the width the names describe.
        """
        out = np.array(values, dtype=np.float32, copy=True)
        if not self.on_blendshapes:
            return out
        if out.ndim != 2 or out.shape[1] != self.width:
            raise ValueError(f"The gain's names describe {self.width} blendshape columns; got an array of {out.shape}")
        out[:, list(self.columns)] *= self.value
        return out

    def z_lips(self, z_lips: torch.Tensor) -> torch.Tensor:
        """(T, M) z̄ + g (z − z̄) with z̄ the mean over the T frames, for GAIN_Z_LIPS; the
        codes unchanged for a blendshape gain."""
        if self.target != GAIN_Z_LIPS:
            return z_lips
        mean = z_lips.mean(0, keepdim=True)
        return mean + self.value * (z_lips - mean)


def mouth_gain(target: str, value: float, names: Optional[Sequence[str]] = None) -> MouthGain:
    """The gain `value` on `target`, its channels resolved against the blendshape names
    (blendshape_names of the clip that drives the editor).

    Raises:
        ValueError: an unknown target, a value not above 0, a blendshape target without
            names, or a pattern of the target that matches none of them.
    """
    check_gain(target, value)
    if target not in BLENDSHAPE_GAINS:
        return MouthGain(target, float(value))
    if names is None:
        raise ValueError(f"A {target!r} gain multiplies blendshapes by name: give the clip's blendshape names")
    channels = resolve_channels(BLENDSHAPE_GAINS[target], names)
    columns = tuple(list(names).index(c) for c in channels)
    return MouthGain(target, float(value), channels, columns, len(names))


def _range(values: np.ndarray) -> Dict[str, float]:
    return {"min": float(values.min()), f"p{MOUTH_GAIN_CONFIG.RANGE_PERCENTILE:g}":
            float(np.percentile(values, MOUTH_GAIN_CONFIG.RANGE_PERCENTILE)), "max": float(values.max())}


def channel_range(blendshapes: np.ndarray, names: Sequence[str], channels: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Each channel's minimum, MOUTH_GAIN_CONFIG.RANGE_PERCENTILE-th percentile and
    maximum over the rows of blendshapes (columns named by names)."""
    return {c: _range(np.asarray(blendshapes)[:, list(names).index(c)]) for c in channels}


def training_range(character_dir: Path, channels: Sequence[str]) -> Dict[str, object]:
    """The channels' range over a character's Stage 1 training frames (channel_range of
    the rows of its training split), with the split file and its frame count.

    Raises:
        FileNotFoundError: the blendshapes, their names or the training split are missing.
        ValueError: a channel is not among the character's names, or the split names rows
            the blendshapes do not have.
    """
    character_dir = Path(character_dir)
    names = blendshape_names(character_dir)
    missing = [c for c in channels if c not in names]
    if missing:
        raise ValueError(f"{character_dir}'s blendshapes have no channels {missing}")
    path = character_dir / FILES.LANDMARKS_DIR / FILES.BLENDSHAPES_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"Blendshapes not found: {path}. Run: python -m "
            f"flash_lips.scripts.preprocessing.extract_blendshapes --name {character_dir.name}"
        )
    split = train_split_file(character_dir)
    if not split.is_file():
        raise FileNotFoundError(f"Training split not found: {split}. Prepare the character first.")
    rows = np.array([int(line) for line in split.read_text().split()])
    blendshapes = np.load(path)
    if len(rows) == 0 or rows.max() >= len(blendshapes):
        raise ValueError(f"{split} names {len(rows)} frames up to {rows.max() if len(rows) else None}; "
                         f"{path} has {len(blendshapes)} rows")
    return {"split": str(split), "frames": int(len(rows)), "channels": channel_range(blendshapes[rows], names, channels)}


def blendshape_reach(blendshapes: np.ndarray, gain: MouthGain,
                     training_max: Mapping[str, float]) -> Dict[str, object]:
    """How far a blendshape gain takes the driver's channels: the share of frames with a
    gained channel above its training maximum (frames_past_training_max) and above
    MediaPipe's scale (frames_past_scale), and each channel's largest gained value.

    Raises:
        ValueError: the gain is not on blendshapes, or a channel has no training maximum.
    """
    if not gain.on_blendshapes:
        raise ValueError(f"A {gain.target!r} gain does not multiply blendshapes")
    missing = [c for c in gain.channels if c not in training_max]
    if missing:
        raise ValueError(f"No training maximum for the channels {missing}")
    gained = gain.blendshapes(blendshapes)[:, list(gain.columns)]
    limits = np.array([training_max[c] for c in gain.channels])
    return {
        "frames_past_training_max": float(np.any(gained > limits, axis=1).mean()),
        "frames_past_scale": float(np.any(gained > MOUTH_GAIN_CONFIG.BLENDSHAPE_SCALE_MAX, axis=1).mean()),
        "max": {c: float(v) for c, v in zip(gain.channels, gained.max(0))},
    }


def sweep_definition(targets: Sequence[str], values: Sequence[float], names: Sequence[str],
                     driver_blendshapes: np.ndarray, character_dir: Path) -> Dict[str, object]:
    """The fields a sweep of gains shares: each target's path into z_lips (GAIN_PATHS)
    and channels, the gain values, and the gained channels' range on the trained
    character's training frames (training_range) and on the driver's frames, ungained.

    Args:
        targets, values: the sweep's targets (GAIN_TARGETS) and gains.
        names: the driver's blendshape names.
        driver_blendshapes: (T, len(names)) the driver's blendshapes.
        character_dir: the trained character's directory.

    Raises:
        ValueError: as mouth_gain, for a target or value.
        FileNotFoundError, ValueError: as training_range.
    """
    for value in values:
        for target in targets:
            check_gain(target, value)
    channels_of = {t: mouth_gain(t, 1.0, names).channels for t in dict.fromkeys(targets)}
    channels = list(dict.fromkeys(c for t in channels_of for c in channels_of[t]))
    out: Dict[str, object] = {
        "targets": {t: {"path": GAIN_PATHS[t], "channels": list(c)} for t, c in channels_of.items()},
        "values": [float(v) for v in values],
    }
    if channels:
        out["training_range"] = training_range(character_dir, channels)
        out["driver_range"] = channel_range(driver_blendshapes, names, channels)
    return out


def spread(codes: np.ndarray) -> float:
    """The root-mean-square distance of the rows of codes (T, M) from their mean."""
    codes = np.asarray(codes, np.float64)
    return float(np.sqrt(((codes - codes.mean(0)) ** 2).sum(1).mean()))


def code_spreads(terms: Mapping[str, np.ndarray]) -> Dict[str, float]:
    """The spread of each of the lips encoder's terms (TERMS) over the driver's frames:
    how much of z_lips' motion each term carries."""
    return {f"{term}_spread": spread(terms[term]) for term in TERMS}


def code_readings(ungained: Mapping[str, np.ndarray], gained: Mapping[str, np.ndarray]) -> Dict[str, float]:
    """How far a gain gets into each of the lips encoder's terms (TERMS, (T, M) arrays of
    the same frames): {term}_spread_ratio, its spread gained over ungained, and
    {term}_change, the root-mean-square distance each frame's code moved, over the
    ungained spread. A term the gain turns without widening has a change above 0 and a
    spread ratio near 1.

    Raises:
        ValueError: a term's ungained codes do not move (spread 0).
    """
    out = {}
    for term in TERMS:
        before, after = np.asarray(ungained[term], np.float64), np.asarray(gained[term], np.float64)
        base = spread(before)
        if base == 0:
            raise ValueError(f"The ungained {term} is the same on every frame: no ratio to it can be read")
        out[f"{term}_spread_ratio"] = spread(after) / base
        out[f"{term}_change"] = float(np.sqrt(((after - before) ** 2).sum(1).mean())) / base
    return out


# The sync check's opening readings, which output_response reads against the ungained edit
RESPONSE_KEYS = ("opening_ratio", "opening_std_ratio", "cross_opening_ratio", "cross_opening_std_ratio")


def output_response(metrics: Mapping[str, float], ungained: Mapping[str, float]) -> Dict[str, float]:
    """The output's FAN mouth opening under a gain over that without one, self- and
    cross-driven: {key}_over_ungained for each of RESPONSE_KEYS (the mean opening and its
    spread, each already over the same target in both, so their quotient is the output's
    own). An editor that follows the gain fully reads the gain in the spread."""
    return {f"{key}_over_ungained": metrics[key] / ungained[key] for key in RESPONSE_KEYS}
