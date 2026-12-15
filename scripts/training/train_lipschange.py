"""
Stage 1b training entry point: LipsChange (mask-free self-refinement).

Loads a converged Stage 1 reconstruction checkpoint (R_φ), clones it into
L_θ, and fine-tunes L_θ on pairs without mouth masks (training/lipschange_trainer.py).

Usage:
    python -m flash_lips.scripts.training.train_lipschange \\
        --config l40s \\
        --character obama_bench_train_stable \\
        --data-root data/characters \\
        --reconstruction-checkpoint <stage 1 run>/visual_editor_ema_epoch039.pt \\
        --output-dir <new directory> \\
        [--pairs real]

--pairs chooses how the pairs are made:
    synthetic  (default) the paper's pseudo-pairs, synthesised by the frozen R_φ
    real       real pairs from the character's own footage (data/real_pairs.py): a frame A
               with R_φ's hole region taken from a donor frame of A's own video, A's own
               z_lips, and A as the target. R_φ only initialises L_θ. R_φ's editor mask must
               be a fixed one; a landmark-mask R_φ is refused. Not with --asymmetric-loss.

The lips encoder is the one saved beside R_φ (lips_encoder_ema_epoch039.pt above). The
data is the character's, with R_φ's editor mask; a character whose mask region differs
from the one R_φ records (another crop or alignment) is refused.

On a character of many videos, the budget is set as Stage 1's (training/epoch_sampling.py):
    --train-split    the training frames: a file under the character's stage1/splits/,
                     train.txt (default) or a part of it (tools/address_splits.py subset)
    --epoch-samples  each epoch draws this many samples of the training split afresh
                     (default: one pass over it); the schedule still counts epochs
    --val-samples    validate on a fixed subset of this many val frames, spread over their
                     videos (default: all of them)

Output checkpoints, in output_dir (which must hold no LipsChange checkpoint yet):
    lipschange_best.pt              — L_θ at its lowest validation loss
    lipschange_ema_best.pt          — the EMA at its lowest validation loss
    lipschange_ema_epochXXX.pt      — the EMA of every --keep-ema-every epochs and the last
    lipschange_latest_epochXXX.pt   — rolling latest (no optimizer state: a run is not resumed)
    lips_encoder_<tag>.pt           — a copy of R_φ's lips encoder, the one L_θ is used with
Every checkpoint's extra_state records R_φ, the lips encoder, the character, the seed, the
training split and the budget ("train_split", "epoch_samples", "val_samples") and the pair
mode ("pair_mode"); with real pairs, also how the donors and the paste were made
("real_pairs").
"""

import argparse
import logging
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from flash_lips.scripts.data.config import FileNames as FILES
from flash_lips.scripts.training.epoch_sampling import EpochSampler, validation_subset
from flash_lips.scripts.training.lipschange_trainer import PAIR_MODES, PAIRS_REAL, PAIRS_SYNTHETIC

_ROOT = Path(__file__).parents[2]  # flash_lips/

logger = logging.getLogger(__name__)


def train_lipschange(
    character_name: str,
    reconstruction_checkpoint: Path,
    data_root: Path,
    output_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    keep_ema_every_n_epochs: int,
    config_name: Optional[str] = None,
    seed: Optional[int] = None,
    log_dir: Optional[Path] = None,
    device: Optional[torch.device] = None,
    asymmetric_pixel_loss: bool = False,
    allow_unrecorded_crop: bool = False,
    pair_mode: str = PAIRS_SYNTHETIC,
    train_split: str = FILES.TRAIN_SPLIT,
    epoch_samples: Optional[int] = None,
    val_samples: Optional[int] = None,
) -> None:
    """
    Fine-tune LipsChange model from a converged reconstruction checkpoint.

    Args:
        character_name:            Character name (must match data directory).
        reconstruction_checkpoint: A Stage 1 editor, visual_editor_<tag>.pt, with its lips
                                   encoder lips_encoder_<tag>.pt beside it.
        data_root:                 Root directory for character data.
        output_dir:                Where to save the lipschange_*.pt checkpoints; must hold none.
        epochs:                    Number of fine-tuning epochs.
        batch_size:                Batch size (at least 2: z_lips are swapped within a batch).
        lr:                        Learning rate of the cosine schedule.
        keep_ema_every_n_epochs:   Keep the EMA of every Nth epoch and of the last; 0 keeps none.
        config_name:               Training config profile (train_config.load_config) for the
                                   weight decay, EMA decay, AMP, DataLoader settings and seed.
        seed:                      Seeds the run; None takes the config's run.seed.
        log_dir:                   TensorBoard log directory (defaults to output_dir/logs).
        device:                    Torch device (auto-detected if None).
        asymmetric_pixel_loss:     LipsChangeTrainer's asymmetric_pixel_loss.
        allow_unrecorded_crop:     Fine-tune an R_φ that records no crop as though it was
                                   trained on the character's crop (provenance.check_crop).
        pair_mode:                 PAIRS_SYNTHETIC (R_φ's pseudo-pairs) or
                                   PAIRS_REAL (data/real_pairs.RealPairDataset's real pairs).
        train_split:               The file under the character's stage1/splits/ that holds the
                                   training frames: train.txt, or a part of it
                                   (VisualEditorDataset's train_split); real pairs draw their
                                   donors from it.
        epoch_samples:             Samples per epoch, drawn afresh each epoch from the training
                                   split (epoch_sampling.EpochSampler, seeded with the run's
                                   seed); None: one shuffled pass over the split.
        val_samples:               Validate on this many val frames, spread over their videos
                                   (epoch_sampling.validation_subset, seeded with the run's
                                   seed), the same every epoch; None: all of them.

    Raises:
        FileExistsError: output_dir already holds LipsChange checkpoints.
        FileNotFoundError: R_φ's lips encoder is not beside it.
        ValueError: the character's editor mask or crop is not the one R_φ was trained
            with, or R_φ records no crop without allow_unrecorded_crop; an unknown pair
            mode; real pairs with a landmark-mask R_φ or with asymmetric_pixel_loss;
            epoch_samples outside 1 to the training split's size, or val_samples below 1.
    """
    from flash_lips.scripts.data.real_pairs import RealPairDataset, check_fixed_hole
    from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset
    from flash_lips.scripts.models.provenance import (
        ALLOW_UNRECORDED_CROP_FLAG,
        check_crop,
        crop_record,
        file_sha256,
        lips_encoder_record,
        paired_lips_encoder,
        read_extra_state,
    )
    from flash_lips.scripts.models.visual_editor import read_editor_mask
    from flash_lips.scripts.preprocessing.character_data_pipeline import recorded_face_alignment
    from flash_lips.scripts.training.lipschange_trainer import LipsChangeTrainer
    from flash_lips.scripts.training.train_config import load_config
    from flash_lips.scripts.training.train_stage1 import seed_everything

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    if pair_mode not in PAIR_MODES:
        raise ValueError(f"The pair mode must be one of {PAIR_MODES}, got {pair_mode!r}")
    if pair_mode == PAIRS_REAL and asymmetric_pixel_loss:
        raise ValueError("The asymmetric loss scores synthetic targets; real pairs have none")
    cfg = load_config(config_name)
    seed = cfg.run.seed if seed is None else seed
    seed_everything(seed)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}, seed {seed}")

    reconstruction_checkpoint = Path(reconstruction_checkpoint)
    lips_encoder_checkpoint = paired_lips_encoder(reconstruction_checkpoint)
    output_dir = Path(output_dir)
    existing = sorted(p.name for p in output_dir.glob("lipschange_*.pt")) if output_dir.exists() else []
    if existing:
        raise FileExistsError(f"{output_dir} already holds LipsChange checkpoints ({existing[:3]}); use a new directory")
    output_dir.mkdir(parents=True, exist_ok=True)

    # The Stage 1 dataset, with the editor mask R_φ was trained with; real pairs take its
    # region from a donor frame, so it must be a fixed one
    editor_mask = read_editor_mask(reconstruction_checkpoint)
    if pair_mode == PAIRS_REAL:
        check_fixed_hole(editor_mask)
    dataset_class = RealPairDataset if pair_mode == PAIRS_REAL else VisualEditorDataset
    train_dataset = dataset_class(character_name, data_root, split="train", editor_mask=editor_mask.name,
                                  train_split=train_split)
    val_dataset = dataset_class(character_name, data_root, split="val", editor_mask=editor_mask.name,
                                train_split=train_split)
    if train_dataset.editor_mask != editor_mask:
        raise ValueError(
            f"{reconstruction_checkpoint.name} was trained with the {editor_mask.describe()} editor mask; "
            f"{character_name}'s is {train_dataset.editor_mask.describe()} with another region: "
            "the character's crops are not those R_φ was trained on (another character, crop or alignment)"
        )
    check_crop(read_extra_state(reconstruction_checkpoint), reconstruction_checkpoint.name, train_dataset.crop,
               f"{character_name}'s frames", allow_unrecorded_crop, override=ALLOW_UNRECORDED_CROP_FLAG)

    workers = cfg.dataloader
    # Epochs of epoch_samples samples drawn afresh each epoch (LipsChangeTrainer.train sets
    # the sampler's epoch), or one shuffled pass over the training split
    sampler = None if epoch_samples is None else EpochSampler(len(train_dataset), epoch_samples, seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=True,
        num_workers=workers.num_workers,
        pin_memory=workers.pin_memory,
        persistent_workers=workers.persistent_workers and workers.num_workers > 0,
        prefetch_factor=workers.prefetch_factor if workers.num_workers > 0 else None,
    )
    # The val frames validated on (all of them, or a fixed subset spread over their videos) in
    # one fixed random order, so that a batch holds frames far apart and each sample's z_lips
    # comes from another moment of the speech
    positions = (np.arange(len(val_dataset), dtype=np.int64) if val_samples is None
                 else validation_subset(val_dataset.sample_videos, val_samples, seed))
    val_order = positions[torch.randperm(len(positions), generator=torch.Generator().manual_seed(seed)).numpy()]
    val_loader = DataLoader(
        Subset(val_dataset, val_order.tolist()),
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=workers.val_num_workers,
        pin_memory=workers.pin_memory,
        persistent_workers=workers.persistent_workers and workers.val_num_workers > 0,
    )
    logger.info(
        f"Dataset: {len(train_dataset)} train frames ({train_split}), epochs of "
        f"{len(train_dataset) if sampler is None else len(sampler)} samples "
        f"({'one pass' if sampler is None else '--epoch-samples'}); validation on {len(val_order)} of "
        f"{len(val_dataset)} val frames; {pair_mode} pairs"
    )

    # L_θ is used with R_φ's lips encoder: a copy goes beside its checkpoints
    shutil.copyfile(lips_encoder_checkpoint, output_dir / lips_encoder_checkpoint.name)
    provenance = {
        "character": character_name,
        "face_alignment": recorded_face_alignment(Path(data_root) / character_name),
        **crop_record(train_dataset.crop),
        "reconstruction_checkpoint": str(reconstruction_checkpoint),
        "reconstruction_sha256": file_sha256(reconstruction_checkpoint),
        "lips_encoder_checkpoint": str(lips_encoder_checkpoint),
        **lips_encoder_record(lips_encoder_checkpoint),
        "seed": seed,
        "train_split": train_split,
        "epoch_samples": epoch_samples,
        "val_samples": val_samples,
        **(train_dataset.record() if pair_mode == PAIRS_REAL else {}),
    }
    logger.info(f"Provenance: {provenance}")

    trainer = LipsChangeTrainer.from_reconstruction_checkpoint(
        reconstruction_checkpoint=reconstruction_checkpoint,
        lips_encoder_checkpoint=lips_encoder_checkpoint,
        device=device,
        lr=lr,
        weight_decay=cfg.training.weight_decay,
        output_dir=output_dir,
        log_dir=log_dir,
        use_amp=cfg.performance.amp and device.type == "cuda",
        use_ema=True,
        ema_decay=cfg.performance.ema_decay,
        total_epochs=epochs,
        asymmetric_pixel_loss=asymmetric_pixel_loss,
        val_seed=seed,
        keep_ema_every_n_epochs=keep_ema_every_n_epochs,
        provenance=provenance,
        pair_mode=pair_mode,
    )

    trainer.train(train_loader, val_loader, epochs=epochs)


def main() -> None:
    from flash_lips.scripts.models.provenance import ALLOW_UNRECORDED_CROP_FLAG

    parser = argparse.ArgumentParser(
        description="Stage 1b: LipsChange mask-free self-refinement"
    )
    parser.add_argument("--character", required=True, help="Character name")
    parser.add_argument(
        "--reconstruction-checkpoint",
        type=Path,
        required=True,
        help="A Stage 1 editor, visual_editor_<tag>.pt, with lips_encoder_<tag>.pt beside it",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=_ROOT / "data/characters",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="A directory without LipsChange checkpoints")
    parser.add_argument("--config", default=None, help="Training config profile, e.g. l40s (train_config)")
    parser.add_argument("--seed", type=int, default=None, help="Defaults to the config's run.seed")
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--keep-ema-every", type=int, default=1,
                        help="Keep the EMA of every Nth epoch and of the last (0: none)")
    parser.add_argument(
        "--asymmetric-loss",
        action="store_true",
        default=False,
        help="Pixel losses only for real targets (avoids brightness drift from "
             "R_phi's muted outputs). Off by default (paper-faithful).",
    )
    parser.add_argument(
        "--pairs",
        choices=PAIR_MODES,
        default=PAIRS_SYNTHETIC,
        help="How the pairs are made: synthetic, R_phi's pseudo-pairs (the paper's); real, a frame with "
             "R_phi's fixed hole region taken from a donor frame of the character's own footage, its own "
             "z_lips and itself as the target (needs a fixed-mask R_phi)",
    )
    parser.add_argument(
        ALLOW_UNRECORDED_CROP_FLAG,
        action="store_true",
        help="Fine-tune a reconstruction checkpoint that records no crop as though it was trained on "
             "the character's crop (refused without it)",
    )
    parser.add_argument(
        "--train-split",
        default=FILES.TRAIN_SPLIT,
        help=f"The training frames: a file under the character's stage1/splits/, {FILES.TRAIN_SPLIT} (default) "
             "or a part of it (tools/address_splits.py subset); real pairs draw their donors from it",
    )
    parser.add_argument(
        "--epoch-samples",
        type=int,
        default=None,
        help="Samples per epoch, drawn afresh each epoch from the training split (training/epoch_sampling.py); "
             "default: one pass over the split",
    )
    parser.add_argument(
        "--val-samples",
        type=int,
        default=None,
        help="Validate on a fixed subset of this many val frames, spread over their videos; default: all of them",
    )

    args = parser.parse_args()

    train_lipschange(
        character_name=args.character,
        reconstruction_checkpoint=args.reconstruction_checkpoint,
        data_root=args.data_root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        keep_ema_every_n_epochs=args.keep_ema_every,
        config_name=args.config,
        seed=args.seed,
        log_dir=args.log_dir,
        asymmetric_pixel_loss=args.asymmetric_loss,
        allow_unrecorded_crop=args.allow_unrecorded_crop,
        pair_mode=args.pairs,
        train_split=args.train_split,
        epoch_samples=args.epoch_samples,
        val_samples=args.val_samples,
    )


if __name__ == "__main__":
    main()
