"""
Stage 1 Training: Joint training of Lips Encoder and Visual Editor.

Trains the Lips Encoder and Visual Editor together in a self-supervised manner.
The Lips Encoder learns to extract meaningful z_lips representations by
enabling the Visual Editor to reconstruct faces accurately.

Ticket: C1-3 (ticket_charspec_003_visual_editor.md)
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).parents[2]  # flash_lips/

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG, FileNames as FILES
from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset
from flash_lips.scripts.models import FlashLipsEncoder, VisualEditor
from flash_lips.scripts.models.config import (
    VISUAL_EDITOR_CONFIG,
    FLASHLIPS_ENCODER_CONFIG,
    get_z_lips_dim,
)
from flash_lips.scripts.training.losses import VisualEditorLoss
from flash_lips.scripts.training.stage1_trainer import Stage1Trainer

logger = logging.getLogger(__name__)


def train_stage1(
    character_name: str,
    data_root: Path = _ROOT / "data/characters",
    output_dir: Path = _ROOT / "checkpoints",
    epochs: int = 100,
    batch_size: int = 4,
    lr: float = 1e-4,
    device: Optional[torch.device] = None,
    resume_from: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    gradient_accumulation_steps: int = 2,
    lr_schedule_pct: Optional[float] = None,
    use_compile: bool = True,
    use_gradient_checkpointing: bool = False,
    training_strategy: Optional[str] = None,
    self_ratio: int = VISUAL_EDITOR_CONFIG.TRAINING_STRATEGY_SELF_RATIO,
    warmup_epochs: int = VISUAL_EDITOR_CONFIG.TRAINING_STRATEGY_WARMUP_EPOCHS,
):
    """
    Train Stage 1: Lips Encoder + Visual Editor jointly.
    
    Args:
        character_name: Name of character to train on
        data_root: Root directory for character data
        output_dir: Directory to save checkpoints
        epochs: Number of training epochs
        batch_size: Training batch size
        lr: Learning rate
        device: Device to train on (auto-detect if None)
        resume_from: Path to checkpoint to resume from
        log_dir: Directory for TensorBoard logs
        gradient_accumulation_steps: Steps to accumulate gradients (effective batch = batch_size * steps)
    """
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Training on device: {device}")
    
    # Create output directories
    output_dir = Path(output_dir) / character_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if log_dir is None:
        log_dir = output_dir / "logs"
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize TensorBoard
    writer = SummaryWriter(log_dir)
    
    # Create datasets
    train_dataset = VisualEditorDataset(character_name, data_root, split='train')
    val_dataset = VisualEditorDataset(character_name, data_root, split='val')
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,  # Parallel data loading (4 workers loading disk data simultaneously)
        pin_memory=True,
        persistent_workers=True,  # Reuse worker processes between epochs
        prefetch_factor=2  # Each worker prefetches 2 batches ahead
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,  # Validation doesn't need as many workers
        pin_memory=True,
        persistent_workers=True
    )
    
    logger.info(
        f"Datasets loaded: {len(train_dataset)} train, {len(val_dataset)} val"
    )
    
    # Create trainer (handles model creation, loading, and training)
    # Check for resume: explicit path or auto-detect "latest" checkpoint
    if resume_from is not None:
        # Explicit resume path provided
        resume_from = Path(resume_from)
        lips_encoder_path = resume_from.parent / resume_from.name.replace(
            "visual_editor", "lips_encoder"
        )
        
        logger.info(f"Resuming from explicit checkpoint: {resume_from}")
        
        trainer = Stage1Trainer.from_checkpoints(
            visual_editor_checkpoint=resume_from,
            lips_encoder_checkpoint=lips_encoder_path,
            device=device,
            lr=lr,
            output_dir=output_dir,
            log_dir=log_dir,
            total_epochs=epochs,
            lr_schedule_pct=lr_schedule_pct if lr_schedule_pct is not None else VISUAL_EDITOR_CONFIG.LR_SCHEDULE_PERCENTAGE,
        )
        start_epoch = trainer.current_epoch + 1
        logger.info(f"Resuming from epoch {trainer.current_epoch}, continuing to epoch {start_epoch}")
    else:
        checkpoint_dir = output_dir
        
        logger.info(f"Looking for checkpoints in: {checkpoint_dir.absolute()}")
        
        # Find all "latest" checkpoints
        latest_visual_checkpoints = list(checkpoint_dir.glob("visual_editor_latest_epoch*.pt"))
        latest_lips_checkpoints = list(checkpoint_dir.glob("lips_encoder_latest_epoch*.pt"))
        
        logger.info(f"Found {len(latest_visual_checkpoints)} visual, {len(latest_lips_checkpoints)} lips checkpoints")
        
        if latest_visual_checkpoints and latest_lips_checkpoints:
            # Sort by epoch number (extract from filename) and take the highest
            latest_visual_editor = sorted(latest_visual_checkpoints)[-1]
            latest_lips_encoder = sorted(latest_lips_checkpoints)[-1]
            
            logger.info(f"Found existing checkpoint: {latest_visual_editor.name}")
            logger.info("Resuming training...")
            
            trainer = Stage1Trainer.from_checkpoints(
                visual_editor_checkpoint=latest_visual_editor,
                lips_encoder_checkpoint=latest_lips_encoder,
                device=device,
                lr=lr,
                output_dir=output_dir,
                log_dir=log_dir,
                total_epochs=epochs,
                lr_schedule_pct=lr_schedule_pct if lr_schedule_pct is not None else VISUAL_EDITOR_CONFIG.LR_SCHEDULE_PERCENTAGE,
            )
            start_epoch = trainer.current_epoch + 1
            logger.info(f"Resuming from epoch {trainer.current_epoch}, continuing to epoch {start_epoch}")
        else:
            # Create from scratch
            logger.info("No existing checkpoint found, starting from scratch...")
            
            # Create FlashLips-aligned encoder (32D z_lips, MediaPipe blendshapes)
            z_lips_dim = get_z_lips_dim()
            lips_encoder = FlashLipsEncoder(
                z_main_dim=FLASHLIPS_ENCODER_CONFIG.Z_MAIN_DIM,
                z_add_dim=FLASHLIPS_ENCODER_CONFIG.Z_ADD_DIM,
                blendshape_dim=FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM,
                blendshape_hidden_dim=FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_HIDDEN_DIM,
            ).to(device)
            logger.info(f"Using FlashLipsEncoder ({z_lips_dim}D z_lips, mediapipe blendshapes)")
            
            visual_editor = VisualEditor(
                z_lips_dim=z_lips_dim,
                use_gradient_checkpointing=use_gradient_checkpointing,
            ).to(device)
            
            logger.info(
                f"LipsEncoder: {lips_encoder.get_trainable_params():,} trainable params"
            )
            logger.info(
                f"VisualEditor: {visual_editor.get_trainable_params():,} trainable params"
            )
            
            criterion = VisualEditorLoss(use_vgg=True, use_vggface=True)
            optimizer = torch.optim.AdamW(
                list(lips_encoder.parameters()) + list(visual_editor.parameters()),
                lr=lr,
                weight_decay=1e-4,
            )
            
            trainer = Stage1Trainer(
                lips_encoder=lips_encoder,
                visual_editor=visual_editor,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                output_dir=output_dir,
                log_dir=log_dir,
                gradient_accumulation_steps=gradient_accumulation_steps,
                total_epochs=epochs,
                lr_schedule_pct=lr_schedule_pct if lr_schedule_pct is not None else VISUAL_EDITOR_CONFIG.LR_SCHEDULE_PERCENTAGE,
                use_compile=use_compile,
                use_gradient_checkpointing=use_gradient_checkpointing,
                training_strategy=training_strategy or VISUAL_EDITOR_CONFIG.TRAINING_STRATEGY,
                self_ratio=self_ratio,
                warmup_epochs=warmup_epochs,
            )
            start_epoch = 0
    
    # Run training
    trainer.train(train_loader, val_loader, epochs=epochs, start_epoch=start_epoch)


def main():
    parser = argparse.ArgumentParser(description="Train Stage 1: Lips Encoder + Visual Editor")
    parser.add_argument("--character", type=str, required=True, help="Character name")
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data/characters", help="Data root directory")
    parser.add_argument("--output-dir", type=Path, default=_ROOT / "checkpoints", help="Output directory")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size (gradient accumulation maintains effective batch of 8)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--resume", type=Path, help="Resume from specific checkpoint (auto-resumes from 'latest_epochXXX' if exists and not specified)")
    parser.add_argument("--log-dir", type=Path, help="TensorBoard log directory")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2, help="Gradient accumulation steps (default: 2, effective batch = batch_size * steps)")
    parser.add_argument("--lr-schedule-pct", type=float, default=None, help="LR schedule percentage (warmup/patience as %% of total epochs, default: from config)")
    parser.add_argument("--compile", action="store_true", default=False, help="torch.compile via cudagraphs (no Triton on Windows — minimal benefit; use on Linux with Triton for ~15%% speedup)")
    parser.add_argument("--no-compile", dest="compile", action="store_false", help="Disable torch.compile (default)")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing on UNet: trades ~30%% more backward compute for fewer activation bytes. Does not free enough VRAM to run batch_size=8 on a 16 GB GPU; mainly useful on Linux/cloud with larger VRAM.")
    parser.add_argument(
        "--strategy",
        choices=["self_only", "alternate", "cross_only"],
        default=None,
        help="Training strategy (default: from config, currently 'alternate'). "
             "'self_only': self-recon only (z_lips coupling not enforced — not recommended for single-character). "
             "'alternate': warmup self-recon then strict self/cross alternation. "
             "'cross_only': cross-recon only (experimental).",
    )
    parser.add_argument(
        "--self-ratio",
        type=int,
        default=VISUAL_EDITOR_CONFIG.TRAINING_STRATEGY_SELF_RATIO,
        help="Self-recon batches per cross-recon batch for 'alternate' strategy (default: %(default)s).",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=VISUAL_EDITOR_CONFIG.TRAINING_STRATEGY_WARMUP_EPOCHS,
        help="Epochs of pure self-recon before alternating cross-recon begins (default: %(default)s).",
    )

    args = parser.parse_args()
    
    train_stage1(
        character_name=args.character,
        data_root=args.data_root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        resume_from=args.resume,
        log_dir=args.log_dir,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        lr_schedule_pct=args.lr_schedule_pct,
        use_compile=args.compile,
        use_gradient_checkpointing=args.gradient_checkpointing,
        training_strategy=args.strategy,
        self_ratio=args.self_ratio,
        warmup_epochs=args.warmup_epochs,
    )


if __name__ == "__main__":
    main()
