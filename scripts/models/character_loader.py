"""
Character model loader — single source of truth for checkpoint selection.

Priority order for the visual editor:
  1. lipschange_ema_best.pt     (LipsChange fine-tune, EMA)
  2. lipschange_best.pt         (LipsChange fine-tune)
  3. visual_editor_ema_best.pt  (Stage 1, EMA)
  4. visual_editor_best.pt      (Stage 1)
  5. latest lipschange_latest_epoch*.pt
  6. latest visual_editor_latest_epoch*.pt

Priority order for the lips encoder:
  1. lips_encoder_ema_best.pt
  2. lips_encoder_best.pt
  3. latest lips_encoder_latest_epoch*.pt

Usage:
    from flash_lips.scripts.models.character_loader import load_character_models

    models = load_character_models(
        Path("checkpoints/my_character"), device=torch.device("cuda")
    )
    print(models.editor_type)   # "lipschange" or "stage1"
    models.visual_editor.eval()
    models.lips_encoder.eval()
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)


@dataclass
class CharacterModels:
    """Loaded visual editor + lips encoder for a character.

    Attributes:
        visual_editor:  Ready-to-use VisualEditor (on the requested device, eval mode).
        lips_encoder:   Ready-to-use FlashLipsEncoder (on the requested device, eval mode).
        editor_type:    "lipschange" if a LipsChange fine-tune was found, "stage1" otherwise.
        editor_path:    Actual checkpoint file used for the visual editor.
        encoder_path:   Actual checkpoint file used for the lips encoder.
    """
    visual_editor: torch.nn.Module
    lips_encoder: torch.nn.Module
    editor_type: str
    editor_path: Path
    encoder_path: Path


def pick_visual_editor(checkpoint_dir: Path) -> tuple[Path, str]:
    """Return (path, editor_type) for the best available visual editor checkpoint, in
    the priority order of the module docstring.

    Raises:
        FileNotFoundError: no visual editor checkpoint in checkpoint_dir.
    """
    candidates = [
        ("lipschange_ema_best.pt",         "lipschange"),
        ("lipschange_best.pt",             "lipschange"),
        ("visual_editor_ema_best.pt",      "stage1"),
        ("visual_editor_best.pt",          "stage1"),
    ]
    for filename, editor_type in candidates:
        p = checkpoint_dir / filename
        if p.exists():
            return p, editor_type

    # Fall back to latest epoch checkpoint
    lc_latest = sorted(checkpoint_dir.glob("lipschange_latest_epoch*.pt"))
    if lc_latest:
        return lc_latest[-1], "lipschange"

    ve_latest = sorted(checkpoint_dir.glob("visual_editor_latest_epoch*.pt"))
    if ve_latest:
        return ve_latest[-1], "stage1"

    raise FileNotFoundError(
        f"No visual editor checkpoint found in {checkpoint_dir}.\n"
        "Train Stage 1 first:\n"
        "  python -m flash_lips.scripts.training.train_stage1 run.character=<name>"
    )


def _pick_lips_encoder(checkpoint_dir: Path) -> Path:
    """Return path for the best available lips encoder checkpoint."""
    candidates = [
        "lips_encoder_ema_best.pt",
        "lips_encoder_best.pt",
    ]
    for filename in candidates:
        p = checkpoint_dir / filename
        if p.exists():
            return p

    le_latest = sorted(checkpoint_dir.glob("lips_encoder_latest_epoch*.pt"))
    if le_latest:
        return le_latest[-1]

    raise FileNotFoundError(
        f"No lips encoder checkpoint found in {checkpoint_dir}.\n"
        "Train Stage 1 first:\n"
        "  python -m flash_lips.scripts.training.train_stage1 run.character=<name>"
    )


def load_character_models(
    checkpoint_dir: Path,
    device: Optional[torch.device] = None,
) -> CharacterModels:
    """Load visual editor + lips encoder for a character, preferring LipsChange.

    Args:
        checkpoint_dir:  Directory containing *.pt checkpoint files.
        device:          Target device. Auto-detects CUDA if None.

    Returns:
        CharacterModels with both models in eval mode on the target device.

    Raises:
        FileNotFoundError: If no suitable checkpoint is found.
    """
    from .flashlips_encoder import load_flashlips_encoder
    from .visual_editor import load_checkpoint as _load_ve_checkpoint

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_dir = Path(checkpoint_dir)

    ve_path, editor_type = pick_visual_editor(checkpoint_dir)
    le_path = _pick_lips_encoder(checkpoint_dir)

    logger.info(f"Visual editor  ({editor_type}): {ve_path.name}")
    encoder_weights = "EMA" if "_ema_" in le_path.name else "live"
    logger.info(f"Lips encoder:  {le_path.name} ({encoder_weights} weights)")

    ve_ckpt = _load_ve_checkpoint(ve_path, device=device, load_optimizer=False)
    visual_editor = ve_ckpt.model
    visual_editor.eval()

    le_ckpt = load_flashlips_encoder(le_path, device=device)
    lips_encoder = le_ckpt.model
    lips_encoder.eval()

    return CharacterModels(
        visual_editor=visual_editor,
        lips_encoder=lips_encoder,
        editor_type=editor_type,
        editor_path=ve_path,
        encoder_path=le_path,
    )
