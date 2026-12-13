"""Which checkpoints belong together.

z_lips means nothing outside the lips encoder that made it: an editor reads the z_lips of
the encoder it was trained with, and Stage 2 learns to predict that encoder's z_lips. So
every model that takes or makes z_lips is tied to one lips encoder:

- a Stage 1 editor, visual_editor_<tag>.pt, to the encoder saved beside it in the same
  step, lips_encoder_<tag>.pt (paired_lips_encoder);
- a LipsChange editor, lipschange_*.pt, to the encoder of the Stage 1 editor it was
  fine-tuned from, which train_lipschange copies beside it and records by name and SHA-256
  (LIPS_ENCODER_FILE_KEY, LIPS_ENCODER_SHA256_KEY in the checkpoint's extra_state);
- a Stage 2 model to the encoder whose z_lips it was trained on (recorded the same way).

check_lips_encoder_pair refuses an editor and an encoder that do not belong together,
check_stage2_editor_pair a Stage 2 model and an editor.

Every model is also tied to the crop of the frames it was trained on (data/crop.py): the
face's place, scale and the crop's size are what its weights learned. Each trainer records
the crop in every checkpoint's extra_state (crop_record), and check_crop refuses to run a
checkpoint on frames of another crop, or one that records no crop unless told to.
"""

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import torch

from ..data.crop import CROP_KEY, Crop

logger = logging.getLogger(__name__)

STAGE1_EDITOR_PREFIX = "visual_editor_"
LIPSCHANGE_EDITOR_PREFIX = "lipschange_"
LIPS_ENCODER_PREFIX = "lips_encoder_"

# extra_state keys of a checkpoint trained on a given lips encoder's z_lips
LIPS_ENCODER_FILE_KEY = "lips_encoder_file"
LIPS_ENCODER_SHA256_KEY = "lips_encoder_sha256"

# The command-line flag that runs a checkpoint recording no crop as though it had been
# trained on the frames' crop (check_crop)
ALLOW_UNRECORDED_CROP_FLAG = "--allow-unrecorded-crop"


def file_sha256(path: Path) -> str:
    """The SHA-256 of a file's bytes, as hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def paired_lips_encoder(editor_path: Path) -> Path:
    """The lips encoder trained with a Stage 1 editor: lips_encoder_<tag>.pt beside
    visual_editor_<tag>.pt.

    Raises:
        ValueError: editor_path is not named visual_editor_<tag>.pt.
        FileNotFoundError: the encoder is not beside it.
    """
    editor_path = Path(editor_path)
    if not editor_path.name.startswith(STAGE1_EDITOR_PREFIX):
        raise ValueError(
            f"{editor_path.name}: a Stage 1 editor is named {STAGE1_EDITOR_PREFIX}<tag>.pt, and "
            f"its lips encoder {LIPS_ENCODER_PREFIX}<tag>.pt"
        )
    encoder = editor_path.with_name(LIPS_ENCODER_PREFIX + editor_path.name[len(STAGE1_EDITOR_PREFIX):])
    if not encoder.exists():
        raise FileNotFoundError(
            f"The lips encoder trained with {editor_path.name} is not beside it: {encoder}"
        )
    return encoder


def lips_encoder_record(encoder_path: Path) -> Dict[str, str]:
    """The extra_state entries that tie a checkpoint to the lips encoder at encoder_path."""
    encoder_path = Path(encoder_path)
    return {LIPS_ENCODER_FILE_KEY: encoder_path.name, LIPS_ENCODER_SHA256_KEY: file_sha256(encoder_path)}


def recorded_lips_encoder_sha256(extra_state: Optional[Mapping[str, Any]], what: str) -> str:
    """The SHA-256 of the lips encoder a checkpoint records (lips_encoder_record).

    Raises:
        ValueError: it records none.
    """
    if not extra_state or LIPS_ENCODER_SHA256_KEY not in extra_state:
        raise ValueError(
            f"{what} does not record the lips encoder it was trained with "
            f"({LIPS_ENCODER_SHA256_KEY} in its extra_state); retrain it with the current trainer"
        )
    return extra_state[LIPS_ENCODER_SHA256_KEY]


def crop_record(crop: Crop) -> Dict[str, Any]:
    """The extra_state entry that records the crop of the frames a checkpoint was trained on."""
    return {CROP_KEY: crop.as_record()}


def recorded_crop(extra_state: Optional[Mapping[str, Any]]) -> Optional[Crop]:
    """The crop a checkpoint records (crop_record), None when it records none."""
    if not extra_state or CROP_KEY not in extra_state:
        return None
    return Crop.from_record(extra_state[CROP_KEY])


def check_crop(
    extra_state: Optional[Mapping[str, Any]],
    what: str,
    crop: Crop,
    data_what: str,
    allow_unrecorded: bool,
    override: str = ALLOW_UNRECORDED_CROP_FLAG,
) -> None:
    """Refuse to run a checkpoint on frames of another crop than it was trained on.

    Args:
        extra_state: the checkpoint's extra_state.
        what: the checkpoint, as the error names it.
        crop: the crop of the frames it is to run on.
        data_what: those frames, as the error names them.
        allow_unrecorded: run a checkpoint that records no crop (with a warning) instead of
            refusing it.
        override: how the caller passes allow_unrecorded, as the error names it.

    Raises:
        ValueError: the checkpoint records another crop, or none and allow_unrecorded is
            False.
    """
    recorded = recorded_crop(extra_state)
    if recorded is None:
        if allow_unrecorded:
            logger.warning(f"{what} records no crop: run on {data_what} ({crop.describe()}) as {override} says")
            return
        raise ValueError(
            f"{what} records no crop (its trainer did not record one), so it cannot be checked against "
            f"{data_what}, cut with the crop {crop.describe()}. If it was trained on frames cut that way "
            f"(the default crop at 256 px, of the same alignment), pass {override}"
        )
    if not recorded.matches(crop):
        raise ValueError(
            f"{what} was trained on frames cut with the crop {recorded.describe()}; {data_what} is cut with "
            f"{crop.describe()}. Run it on frames prepared with its crop"
        )


def read_extra_state(checkpoint_path: Path) -> Dict[str, Any]:
    """A checkpoint's extra_state ({} when it has none), without reading its weights into memory."""
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False, mmap=True)
    return dict(checkpoint.get("extra_state") or {})


def editor_lips_encoder(editor_path: Path, extra_state: Optional[Mapping[str, Any]] = None) -> Path:
    """The lips encoder file an editor was trained with: for a Stage 1 editor the one paired
    by name, for a LipsChange editor the one it records, beside it.

    Args:
        extra_state: the editor checkpoint's extra_state, if already loaded; read otherwise.

    Raises:
        ValueError: a LipsChange editor that records no encoder, or a file named as neither editor.
        FileNotFoundError: the encoder is not beside the editor.
    """
    editor_path = Path(editor_path)
    if editor_path.name.startswith(LIPSCHANGE_EDITOR_PREFIX):
        if extra_state is None:
            extra_state = read_extra_state(editor_path)
        recorded_lips_encoder_sha256(extra_state, editor_path.name)
        encoder = editor_path.with_name(extra_state[LIPS_ENCODER_FILE_KEY])
        if not encoder.exists():
            raise FileNotFoundError(
                f"{editor_path.name} was trained with the lips encoder {encoder.name}, which is not beside it"
            )
        return encoder
    return paired_lips_encoder(editor_path)


def editor_lips_encoder_sha256(
    editor_path: Path,
    extra_state: Optional[Mapping[str, Any]] = None,
) -> Tuple[str, str]:
    """(file name, SHA-256) of the lips encoder an editor was trained with: the hash of a
    Stage 1 editor's paired encoder, the one a LipsChange editor records.

    Args:
        extra_state: the editor checkpoint's extra_state, if already loaded; read otherwise.

    Raises:
        ValueError: a LipsChange editor that records no encoder, or a file named as neither editor.
        FileNotFoundError: a Stage 1 editor's own encoder is not beside it.
    """
    editor_path = Path(editor_path)
    if editor_path.name.startswith(LIPSCHANGE_EDITOR_PREFIX):
        if extra_state is None:
            extra_state = read_extra_state(editor_path)
        expected = recorded_lips_encoder_sha256(extra_state, editor_path.name)
        return extra_state.get(LIPS_ENCODER_FILE_KEY, "?"), expected
    own = paired_lips_encoder(editor_path)
    return own.name, file_sha256(own)


def check_lips_encoder_pair(
    editor_path: Path,
    encoder_path: Path,
    extra_state: Optional[Mapping[str, Any]] = None,
) -> None:
    """Refuse an editor and a lips encoder that were not trained together.

    A Stage 1 editor goes with an encoder whose bytes equal those of the encoder beside it
    (paired_lips_encoder); a LipsChange editor with one whose SHA-256 it records.

    Args:
        extra_state: the editor checkpoint's extra_state, if already loaded; read otherwise.

    Raises:
        ValueError: they do not belong together, or the editor records no encoder.
        FileNotFoundError: a Stage 1 editor's own encoder is not beside it.
    """
    editor_path, encoder_path = Path(editor_path), Path(encoder_path)
    expected_name, expected = editor_lips_encoder_sha256(editor_path, extra_state)
    if file_sha256(encoder_path) != expected:
        raise ValueError(
            f"{encoder_path} is not the lips encoder {editor_path.name} was trained with "
            f"({expected_name}, SHA-256 {expected[:12]}…): its z_lips would mean something else to the editor"
        )


def check_stage2_editor_pair(
    stage2_path: Path,
    stage2_extra_state: Optional[Mapping[str, Any]],
    editor_path: Path,
    editor_extra_state: Optional[Mapping[str, Any]] = None,
) -> None:
    """Refuse a Stage 2 model trained on another lips encoder's z_lips than an editor's.

    Args:
        stage2_extra_state: the Stage 2 checkpoint's extra_state.
        editor_extra_state: the editor checkpoint's extra_state, if already loaded; read otherwise.

    Raises:
        ValueError: they do not belong together, or either records no encoder.
        FileNotFoundError: a Stage 1 editor's own encoder is not beside it.
    """
    stage2_path, editor_path = Path(stage2_path), Path(editor_path)
    recorded = recorded_lips_encoder_sha256(stage2_extra_state, f"Stage 2 checkpoint {stage2_path.name}")
    expected_name, expected = editor_lips_encoder_sha256(editor_path, editor_extra_state)
    if recorded != expected:
        stage2_name = (stage2_extra_state or {}).get(LIPS_ENCODER_FILE_KEY, "?")
        raise ValueError(
            f"{stage2_path.name} predicts the z_lips of {stage2_name} (SHA-256 {recorded[:12]}…), "
            f"but {editor_path.name} was trained with {expected_name} (SHA-256 {expected[:12]}…): "
            "train Stage 2 on the editor's own lips encoder"
        )
