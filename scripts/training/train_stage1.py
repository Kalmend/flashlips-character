"""
Stage 1 Training: Joint training of Lips Encoder and Visual Editor.

Trains the Lips Encoder and Visual Editor together in a self-supervised manner.
The Lips Encoder learns to extract meaningful z_lips representations by
enabling the Visual Editor to reconstruct faces accurately.

Configuration is loaded from YAML via OmegaConf.  See configs/base.yaml for
the full schema and configs/<gpu>.yaml for hardware profiles.

Usage:
    python -m flash_lips.scripts.training.train_stage1 \\
        --config rtx_4090 \\
        run.character=my_char \\
        training.epochs=200
"""

import logging
from pathlib import Path
from typing import Optional

from omegaconf import DictConfig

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
from flash_lips.scripts.training.train_config import (
    dump_config,
    load_config,
    parse_args_and_load,
)

logger = logging.getLogger(__name__)


def _resolve_path(raw: str, root: Path = _ROOT) -> Path:
    """Turn a config path into an absolute path relative to *root*."""
    p = Path(raw)
    return p if p.is_absolute() else root / p


def train_stage1(cfg: DictConfig):
    """Train Stage 1: Lips Encoder + Visual Editor jointly."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger.info("Resolved config:\n%s", dump_config(cfg))

    # --- Unpack config ---
    character_name = cfg.run.character
    data_root = _resolve_path(cfg.run.data_root)
    output_dir = _resolve_path(cfg.run.output_dir) / character_name
    output_dir.mkdir(parents=True, exist_ok=True)

    if cfg.run.log_dir is not None:
        log_dir = _resolve_path(cfg.run.log_dir)
    else:
        log_dir = output_dir / "logs"
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    resume_from: Optional[Path] = None
    if cfg.run.resume is not None:
        resume_from = Path(cfg.run.resume)

    # Training params
    epochs = cfg.training.epochs
    batch_size = cfg.training.batch_size
    lr = cfg.training.lr
    weight_decay = cfg.training.weight_decay
    grad_accum = cfg.training.gradient_accumulation_steps
    strategy = cfg.training.strategy
    sigma_max = cfg.training.ref_corrupt_sigma_max
    corrupt_probability = cfg.training.ref_corrupt_probability
    lr_schedule_pct = cfg.training.lr_schedule_pct
    lr_min = cfg.training.lr_min

    # Performance flags
    use_compile = cfg.performance.compile
    use_gradient_checkpointing = cfg.performance.gradient_checkpointing
    use_amp = cfg.performance.amp
    use_ema = cfg.performance.ema
    ema_decay = cfg.performance.ema_decay

    # DataLoader
    num_workers = cfg.dataloader.num_workers
    val_num_workers = cfg.dataloader.val_num_workers
    pin_memory = cfg.dataloader.pin_memory
    persistent_workers = cfg.dataloader.persistent_workers
    prefetch_factor = cfg.dataloader.prefetch_factor

    # --- Device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training on device: %s", device)

    # --- TensorBoard ---
    writer = SummaryWriter(log_dir)

    # --- Datasets ---
    train_dataset = VisualEditorDataset(character_name, data_root, split="train")
    val_dataset = VisualEditorDataset(character_name, data_root, split="val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=val_num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    logger.info(
        "Datasets loaded: %d train, %d val  (batch=%d, accum=%d, effective=%d)",
        len(train_dataset), len(val_dataset),
        batch_size, grad_accum, batch_size * grad_accum,
    )

    # --- Build or resume trainer ---
    if resume_from is not None:
        resume_from = Path(resume_from)
        lips_encoder_path = resume_from.parent / resume_from.name.replace(
            "visual_editor", "lips_encoder"
        )
        logger.info("Resuming from explicit checkpoint: %s", resume_from)
        trainer = Stage1Trainer.from_checkpoints(
            visual_editor_checkpoint=resume_from,
            lips_encoder_checkpoint=lips_encoder_path,
            device=device,
            lr=lr,
            weight_decay=weight_decay,
            output_dir=output_dir,
            log_dir=log_dir,
            training_strategy=strategy,
            gradient_accumulation_steps=grad_accum,
            total_epochs=epochs,
            lr_schedule_pct=lr_schedule_pct,
            lr_min=lr_min,
            use_compile=use_compile,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_amp=use_amp,
            use_ema=use_ema,
            ema_decay=ema_decay,
            sigma_max=sigma_max,
            corrupt_probability=corrupt_probability,
        )
        start_epoch = trainer.current_epoch + 1
    else:
        checkpoint_dir = output_dir
        logger.info("Looking for checkpoints in: %s", checkpoint_dir.absolute())

        latest_visual = list(checkpoint_dir.glob("visual_editor_latest_epoch*.pt"))
        latest_lips = list(checkpoint_dir.glob("lips_encoder_latest_epoch*.pt"))

        logger.info("Found %d visual, %d lips checkpoints", len(latest_visual), len(latest_lips))

        if latest_visual and latest_lips:
            latest_visual_editor = sorted(latest_visual)[-1]
            latest_lips_encoder = sorted(latest_lips)[-1]

            logger.info("Resuming from: %s", latest_visual_editor.name)
            trainer = Stage1Trainer.from_checkpoints(
                visual_editor_checkpoint=latest_visual_editor,
                lips_encoder_checkpoint=latest_lips_encoder,
                device=device,
                lr=lr,
                weight_decay=weight_decay,
                output_dir=output_dir,
                log_dir=log_dir,
                training_strategy=strategy,
                gradient_accumulation_steps=grad_accum,
                total_epochs=epochs,
                lr_schedule_pct=lr_schedule_pct,
                lr_min=lr_min,
                use_compile=use_compile,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_amp=use_amp,
                use_ema=use_ema,
                ema_decay=ema_decay,
                sigma_max=sigma_max,
                corrupt_probability=corrupt_probability,
            )
            start_epoch = trainer.current_epoch + 1
        else:
            logger.info("No existing checkpoint found, starting from scratch...")

            z_lips_dim = get_z_lips_dim()
            lips_encoder = FlashLipsEncoder(
                z_main_dim=FLASHLIPS_ENCODER_CONFIG.Z_MAIN_DIM,
                z_add_dim=FLASHLIPS_ENCODER_CONFIG.Z_ADD_DIM,
                blendshape_dim=FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM,
                blendshape_hidden_dim=FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_HIDDEN_DIM,
            ).to(device)

            visual_editor = VisualEditor(
                z_lips_dim=z_lips_dim,
                use_gradient_checkpointing=use_gradient_checkpointing,
            ).to(device)

            logger.info("LipsEncoder: %s trainable params", f"{lips_encoder.get_trainable_params():,}")
            logger.info("VisualEditor: %s trainable params", f"{visual_editor.get_trainable_params():,}")

            criterion = VisualEditorLoss(use_vgg=True, use_vggface=True)
            optimizer = torch.optim.AdamW(
                list(lips_encoder.parameters()) + list(visual_editor.parameters()),
                lr=lr,
                weight_decay=weight_decay,
            )

            trainer = Stage1Trainer(
                lips_encoder=lips_encoder,
                visual_editor=visual_editor,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                output_dir=output_dir,
                log_dir=log_dir,
                gradient_accumulation_steps=grad_accum,
                total_epochs=epochs,
                lr_schedule_pct=lr_schedule_pct,
                lr_min=lr_min,
                use_compile=use_compile,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_amp=use_amp,
                use_ema=use_ema,
                ema_decay=ema_decay,
                training_strategy=strategy,
                sigma_max=sigma_max,
                corrupt_probability=corrupt_probability,
            )
            start_epoch = 0

    trainer.train(train_loader, val_loader, epochs=epochs, start_epoch=start_epoch)


def main():
    cfg = parse_args_and_load()
    train_stage1(cfg)


if __name__ == "__main__":
    main()
