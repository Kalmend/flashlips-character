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

On several GPUs of one machine (DistributedDataParallel, one process per GPU):
    python -m torch.distributed.run --standalone --nproc_per_node 4 \\
        -m flash_lips.scripts.training.train_stage1 --config t4 run.character=my_char

Each rank trains on its own shard of every epoch with training.batch_size samples
per micro-batch, so the effective batch is
batch_size * gradient_accumulation_steps * number of GPUs.
"""

import logging
import os
import random
from datetime import timedelta
from pathlib import Path
from typing import Optional

import numpy as np
from omegaconf import DictConfig

_ROOT = Path(__file__).parents[2]  # flash_lips/

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from flash_lips.scripts.data.visual_editor_dataset import DEFAULT_RNG_SEED, VisualEditorDataset
from flash_lips.scripts.models import FlashLipsEncoder, VisualEditor
from flash_lips.scripts.models.config import (
    VISUAL_EDITOR_CONFIG,
    FLASHLIPS_ENCODER_CONFIG,
    get_z_lips_dim,
)
from flash_lips.scripts.data.crop import Crop, character_crop
from flash_lips.scripts.models.editor_mask import EditorMask, check_editor_mask_name
from flash_lips.scripts.models.provenance import check_crop, crop_record, read_extra_state
from flash_lips.scripts.training.losses import VisualEditorLoss
from flash_lips.scripts.training.stage1_trainer import Stage1Trainer
from flash_lips.scripts.training.train_config import (
    dump_config,
    load_config,
    parse_args_and_load,
)

logger = logging.getLogger(__name__)

# How long the ranks of a distributed run wait for each other: rank 0 validates and
# writes checkpoints at the end of each epoch while the others wait at a barrier.
DISTRIBUTED_TIMEOUT = timedelta(minutes=60)


def _resolve_path(raw: str, root: Path = _ROOT) -> Path:
    """Turn a config path into an absolute path relative to *root*."""
    p = Path(raw)
    return p if p.is_absolute() else root / p


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and every GPU).

    DataLoader workers draw their torch seeds from the main process's generator, so
    they follow too.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def init_distributed() -> tuple[int, int, int]:
    """Join the process group when launched by torchrun; return (rank, local_rank, world_size).

    Without torchrun (WORLD_SIZE unset or 1) this is a single-process run: (0, 0, 1).
    NCCL on GPUs, gloo on the CPU.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        return 0, 0, 1
    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        backend = "nccl"
    else:
        backend = "gloo"
    dist.init_process_group(backend, timeout=DISTRIBUTED_TIMEOUT)
    return dist.get_rank(), local_rank, world_size


def resolve_output_dirs(cfg: DictConfig) -> tuple[Path, Path]:
    """Return (output_dir, log_dir) for the run, creating both."""
    output_dir = _resolve_path(cfg.run.output_dir) / cfg.run.character
    output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.run.log_dir is not None:
        log_dir = _resolve_path(cfg.run.log_dir)
    else:
        log_dir = output_dir / "logs"
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    return output_dir, log_dir


def make_datasets(cfg: DictConfig, rank: int = 0) -> tuple[VisualEditorDataset, VisualEditorDataset]:
    """Return the (train, val) datasets of cfg.run.character, with the editor mask
    cfg.training.editor_mask names (models/editor_mask.EDITOR_MASKS).

    The training dataset's reference and flip draws are seeded per rank, so the ranks
    of a distributed run do not repeat each other's draws; rank 0 draws as a
    single-process run does.

    Raises:
        ValueError: an unknown editor mask, before any data is read.
    """
    data_root = _resolve_path(cfg.run.data_root)
    editor_mask = check_editor_mask_name(cfg.training.editor_mask)
    train_dataset = VisualEditorDataset(
        cfg.run.character, data_root, split="train", rng_seed=DEFAULT_RNG_SEED + rank,
        editor_mask=editor_mask,
    )
    val_dataset = VisualEditorDataset(cfg.run.character, data_root, split="val", editor_mask=editor_mask)
    return train_dataset, val_dataset


def make_train_loader(cfg: DictConfig, dataset: VisualEditorDataset, sampler=None) -> DataLoader:
    """Training DataLoader; shuffles unless a sampler is given."""
    return DataLoader(
        dataset,
        batch_size=cfg.training.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=cfg.dataloader.num_workers,
        pin_memory=cfg.dataloader.pin_memory,
        persistent_workers=cfg.dataloader.persistent_workers,
        prefetch_factor=cfg.dataloader.prefetch_factor,
    )


def make_val_loader(cfg: DictConfig, dataset: VisualEditorDataset) -> DataLoader:
    """Validation DataLoader (no shuffle)."""
    return DataLoader(
        dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.dataloader.val_num_workers,
        pin_memory=cfg.dataloader.pin_memory,
        persistent_workers=cfg.dataloader.persistent_workers,
    )


def make_sync_validation(cfg: DictConfig, device: torch.device):
    """The lip-sync and mouth-opening validation on cfg.training.sync_val_clip (with the
    trained character's reference pool), or None when no clip is set."""
    if cfg.training.sync_val_clip is None:
        return None
    from flash_lips.scripts.evaluation.validation import Stage1SyncValidation

    clip_dir = _resolve_path(cfg.training.sync_val_clip)
    character_dir = _resolve_path(cfg.run.data_root) / cfg.run.character
    clip_crop, trained_crop = character_crop(clip_dir), character_crop(character_dir)
    if not clip_crop.matches(trained_crop):
        raise ValueError(
            f"The sync validation clip {clip_dir} is cut with the crop {clip_crop.describe()}; "
            f"{cfg.run.character} with {trained_crop.describe()}: prepare the clip with the character's crop"
        )
    return Stage1SyncValidation(
        clip_dir=clip_dir,
        reference_dir=character_dir,
        editor_type="stage1",
        max_frames=cfg.training.sync_val_frames,
        device=device,
        amp=cfg.performance.amp,
    )


def build_trainer(
    cfg: DictConfig,
    device: torch.device,
    output_dir: Path,
    log_dir: Path,
    sync_validation=None,
    *,
    editor_mask: EditorMask,
    crop: Crop,
) -> tuple[Stage1Trainer, int]:
    """Build the Stage 1 trainer and return (trainer, start_epoch).

    Resumes from cfg.run.resume when set, else from the latest checkpoint in
    output_dir when there is one, else builds fresh models. sync_validation: see
    Stage1Trainer (rank 0 only). editor_mask: the datasets' editor mask
    (VisualEditorDataset.editor_mask), which a fresh editor takes and records. crop: the
    crop of the datasets' frames (VisualEditorDataset.crop): a fresh editor takes its
    size, every checkpoint records it, the reference blur's sigma
    (training.ref_corrupt_sigma_max, in the default crop's pixels) is scaled with its
    face, and a checkpoint resumed must record it (or, with run.allow_unrecorded_crop,
    record none).

    Raises:
        ValueError: the editor to resume was trained with another editor mask, another
            crop or input size, or records no crop without run.allow_unrecorded_crop.
    """
    resume_from: Optional[Path] = None
    if cfg.run.resume is not None:
        resume_from = Path(cfg.run.resume)

    # Training params
    epochs = cfg.training.epochs
    lr = cfg.training.lr
    weight_decay = cfg.training.weight_decay
    grad_accum = cfg.training.gradient_accumulation_steps
    strategy = cfg.training.strategy
    # The blur's sigma is measured on the face: scaled to the crop's pixels
    sigma_max = cfg.training.ref_corrupt_sigma_max * crop.face_scale
    corrupt_probability = cfg.training.ref_corrupt_probability
    provenance = crop_record(crop)
    logger.info("Crop: %s; reference blur sigma_max %.3g px", crop.describe(), sigma_max)
    cross_fraction = cfg.training.cross_fraction
    cross_reference = cfg.training.cross_reference
    cross_targets = cfg.training.cross_targets
    lr_schedule_pct = cfg.training.lr_schedule_pct
    lr_min = cfg.training.lr_min

    # Performance flags
    use_compile = cfg.performance.compile
    use_gradient_checkpointing = cfg.performance.gradient_checkpointing
    use_amp = cfg.performance.amp
    use_ema = cfg.performance.ema
    ema_decay = cfg.performance.ema_decay

    if resume_from is not None:
        resume_from = Path(resume_from)
        lips_encoder_path = resume_from.parent / resume_from.name.replace(
            "visual_editor", "lips_encoder"
        )
        logger.info("Resuming from explicit checkpoint: %s", resume_from)
        resumed_from = resume_from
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
            cross_fraction=cross_fraction,
            cross_reference=cross_reference,
            cross_targets=cross_targets,
            log_interval=cfg.logging.interval,
            val_every_n_epochs=cfg.training.val_every_n_epochs,
            sync_validation=sync_validation,
            keep_ema_every_n_epochs=cfg.training.keep_ema_every_n_epochs,
            provenance=provenance,
        )
        start_epoch = trainer.current_epoch + 1
    else:
        resumed_from = None
        checkpoint_dir = output_dir
        logger.info("Looking for checkpoints in: %s", checkpoint_dir.absolute())

        latest_visual = list(checkpoint_dir.glob("visual_editor_latest_epoch*.pt"))
        latest_lips = list(checkpoint_dir.glob("lips_encoder_latest_epoch*.pt"))

        logger.info("Found %d visual, %d lips checkpoints", len(latest_visual), len(latest_lips))

        if latest_visual and latest_lips:
            latest_visual_editor = sorted(latest_visual)[-1]
            latest_lips_encoder = sorted(latest_lips)[-1]

            logger.info("Resuming from: %s", latest_visual_editor.name)
            resumed_from = latest_visual_editor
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
                cross_fraction=cross_fraction,
                cross_reference=cross_reference,
                cross_targets=cross_targets,
                log_interval=cfg.logging.interval,
                val_every_n_epochs=cfg.training.val_every_n_epochs,
                sync_validation=sync_validation,
                keep_ema_every_n_epochs=cfg.training.keep_ema_every_n_epochs,
                provenance=provenance,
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
                editor_mask=editor_mask,
                input_size=crop.face_size,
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
                cross_fraction=cross_fraction,
                cross_reference=cross_reference,
                cross_targets=cross_targets,
                log_interval=cfg.logging.interval,
                val_every_n_epochs=cfg.training.val_every_n_epochs,
                sync_validation=sync_validation,
                keep_ema_every_n_epochs=cfg.training.keep_ema_every_n_epochs,
                provenance=provenance,
            )
            start_epoch = 0

    resumed_mask = trainer.visual_editor.editor_mask
    if resumed_mask != editor_mask:
        raise ValueError(
            f"The editor to resume was trained with the {resumed_mask.describe()} editor mask; "
            f"this run's data has the {editor_mask.describe()} one (training.editor_mask). "
            "Resume with the setting it was trained with, or start a new run in another output_dir."
        )
    logger.info("Editor mask: %s", editor_mask.describe())
    if resumed_from is not None:
        check_crop(
            read_extra_state(resumed_from), f"The editor to resume ({resumed_from.name})", crop,
            f"{cfg.run.character}'s frames", cfg.run.allow_unrecorded_crop, override="run.allow_unrecorded_crop=true",
        )
    if trainer.visual_editor.input_size != crop.face_size:
        raise ValueError(
            f"The editor to resume takes {trainer.visual_editor.input_size} px crops; "
            f"{cfg.run.character}'s are {crop.face_size} px. Start a new run in another output_dir."
        )
    return trainer, start_epoch


def train_stage1(cfg: DictConfig):
    """Train Stage 1: Lips Encoder + Visual Editor jointly.

    Under torchrun, each process trains one GPU's rank of a DistributedDataParallel run.
    """
    rank = int(os.environ.get("RANK", "0"))
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger.info("Resolved config:\n%s", dump_config(cfg))

    rank, local_rank, world_size = init_distributed()
    try:
        # Rank 0 seeds as a single-process run; DDP copies its initial weights to
        # every rank, and the other ranks draw different augmentations.
        seed_everything(cfg.run.seed + rank)

        output_dir, log_dir = resolve_output_dirs(cfg)

        if torch.cuda.is_available():
            device = torch.device("cuda", local_rank) if world_size > 1 else torch.device("cuda")
        else:
            device = torch.device("cpu")
        logger.info("Training on device: %s (%d process(es))", device, world_size)

        train_dataset, val_dataset = make_datasets(cfg, rank)
        sampler = (
            DistributedSampler(train_dataset, num_replicas=world_size, rank=rank,
                               shuffle=True, seed=cfg.run.seed)
            if world_size > 1 else None
        )
        train_loader = make_train_loader(cfg, train_dataset, sampler=sampler)
        val_loader = make_val_loader(cfg, val_dataset) if rank == 0 else None

        batch_size = cfg.training.batch_size
        grad_accum = cfg.training.gradient_accumulation_steps
        logger.info(
            "Datasets loaded: %d train, %d val  (batch=%d, accum=%d, ranks=%d, effective=%d)",
            len(train_dataset), len(val_dataset),
            batch_size, grad_accum, world_size, batch_size * grad_accum * world_size,
        )

        sync_validation = make_sync_validation(cfg, device) if rank == 0 else None
        trainer, start_epoch = build_trainer(
            cfg, device, output_dir, log_dir, sync_validation, editor_mask=train_dataset.editor_mask,
            crop=train_dataset.crop,
        )
        trainer.train(train_loader, val_loader, epochs=cfg.training.epochs, start_epoch=start_epoch)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


def main():
    cfg = parse_args_and_load()
    train_stage1(cfg)


if __name__ == "__main__":
    main()
