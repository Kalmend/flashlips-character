"""
Stage 1b training entry point: LipsChange (mask-free self-refinement).

Loads a converged Stage 1 reconstruction checkpoint (R_φ), clones it into
L_θ, and fine-tunes L_θ on synthetic pseudo-pairs without mouth masks.

Usage:
    python -m flash_lips.scripts.training.train_lipschange \\
        --character test_character \\
        --reconstruction-checkpoint checkpoints/test_character/visual_editor_best.pt \\
        --lips-encoder-checkpoint checkpoints/test_character/lips_encoder_best.pt \\
        --epochs 10

Output checkpoints (in the same directory as the reconstruction checkpoint):
    lipschange_best.pt              — best val-loss L_θ
    lipschange_ema_best.pt          — EMA version
    lipschange_latest_epochXXX.pt   — rolling latest
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

import torch

_ROOT = Path(__file__).parents[2]  # flash_lips/

logger = logging.getLogger(__name__)


def train_lipschange(
    character_name: str,
    reconstruction_checkpoint: Path,
    lips_encoder_checkpoint: Optional[Path] = None,
    data_root: Path = _ROOT / "data/characters",
    output_dir: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    epochs: int = 10,
    batch_size: int = 4,
    lr: float = 5e-5,
    device: Optional[torch.device] = None,
    asymmetric_pixel_loss: bool = True,
) -> None:
    """
    Fine-tune LipsChange model from a converged reconstruction checkpoint.

    Args:
        character_name:              Character name (must match data directory).
        reconstruction_checkpoint:   Path to visual_editor_best.pt (or latest_epochXXX.pt).
        lips_encoder_checkpoint:     Path to lips_encoder_best.pt. If None, uses random weights.
        data_root:                   Root directory for character data.
        output_dir:                  Where to save lipschange_*.pt checkpoints.
                                     Defaults to the reconstruction checkpoint's parent directory.
        log_dir:                     TensorBoard log directory.
        epochs:                      Number of fine-tuning epochs.
        batch_size:                  Batch size.
        lr:                          Learning rate (smaller than Stage 1; default 5e-5).
        device:                      Torch device (auto-detected if None).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    reconstruction_checkpoint = Path(reconstruction_checkpoint)
    if output_dir is None:
        output_dir = reconstruction_checkpoint.parent
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Re-use the Stage 1 dataset (same frames / masks / blendshapes)
    from torch.utils.data import DataLoader
    from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset
    from flash_lips.scripts.training.lipschange_trainer import LipsChangeTrainer

    train_dataset = VisualEditorDataset(character_name, data_root, split="train")
    val_dataset = VisualEditorDataset(character_name, data_root, split="val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
    )
    logger.info(f"Dataset: {len(train_dataset)} train / {len(val_dataset)} val frames")

    trainer = LipsChangeTrainer.from_reconstruction_checkpoint(
        reconstruction_checkpoint=reconstruction_checkpoint,
        device=device,
        lips_encoder_checkpoint=lips_encoder_checkpoint,
        lr=lr,
        output_dir=output_dir,
        log_dir=log_dir,
        total_epochs=epochs,
        asymmetric_pixel_loss=asymmetric_pixel_loss,
    )

    trainer.train(train_loader, val_loader, epochs=epochs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 1b: LipsChange mask-free self-refinement"
    )
    parser.add_argument("--character", required=True, help="Character name")
    parser.add_argument(
        "--reconstruction-checkpoint",
        type=Path,
        required=True,
        help="Path to converged visual_editor_best.pt from Stage 1",
    )
    parser.add_argument(
        "--lips-encoder-checkpoint",
        type=Path,
        default=None,
        help="Path to lips_encoder_best.pt from Stage 1 (recommended)",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=_ROOT / "data/characters",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to reconstruction-checkpoint parent)",
    )
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument(
        "--symmetric-loss",
        action="store_true",
        default=False,
        help="Use paper-faithful symmetric loss (full loss in both directions). "
             "Default is asymmetric: pixel losses only for real targets.",
    )

    args = parser.parse_args()

    # Resolve lips encoder path from sibling file if not given explicitly
    if args.lips_encoder_checkpoint is None:
        candidate = args.reconstruction_checkpoint.parent / "lips_encoder_best.pt"
        if candidate.exists():
            args.lips_encoder_checkpoint = candidate
            logger.info(f"Auto-detected lips encoder: {candidate}")

    train_lipschange(
        character_name=args.character,
        reconstruction_checkpoint=args.reconstruction_checkpoint,
        lips_encoder_checkpoint=args.lips_encoder_checkpoint,
        data_root=args.data_root,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        asymmetric_pixel_loss=not args.symmetric_loss,
    )


if __name__ == "__main__":
    main()
