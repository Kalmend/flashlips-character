"""
Training script for Stage 2: Audio-to-Lips Predictor.

Trains the audio predictor using ground truth z_lips from the frozen Lips Encoder.

Usage:
    python -m flash_lips.scripts.training.train_stage2 \
        --character my_character \
        --lips-encoder <stage 1 run>/lips_encoder_ema_epoch039.pt \
        --output-dir <new directory>

The lips encoder is the one of the editor the Stage 2 model will drive: z_lips mean
nothing to another editor. Every checkpoint records it (models/provenance.py), with the
character, its face alignment, the crop of its frames and the seed, and audio-to-video
refuses an editor trained with another encoder, and frames of another crop. The encoder
must record the character's crop (or none, with --allow-unrecorded-crop).
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).parents[2]  # flash_lips/

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..data.config import FileNames as FILES
from ..data.config import PIPELINE_CONFIG
from ..data.audio_predictor_dataset import AudioPredictorDataset
from ..models import FlashLipsEncoder, load_flashlips_encoder
from ..models.audio_encoder import AudioEncoder
from ..models.audio_predictor import CHUNK_FRAMES_KEY, AudioPipeline
from ..models.config import AUDIO_PREDICTOR_CONFIG, FLASHLIPS_ENCODER_CONFIG
from ..models.provenance import ALLOW_UNRECORDED_CROP_FLAG, check_crop, crop_record, lips_encoder_record, read_extra_state

logger = logging.getLogger(__name__)


def z_lips_targets(
    lips_encoder: FlashLipsEncoder,
    frames: torch.Tensor,
    blendshapes: torch.Tensor,
    mouth_masks: torch.Tensor,
) -> torch.Tensor:
    """The Stage 2 targets: the lips encoder's z_lips of every frame of a batch of chunks.

    The mouth crop comes from the same masks the Stage 1 dataset uses, so a frame's
    target is the z_lips the encoder computes for it in Stage 1.

    Args:
        lips_encoder: frozen lips encoder (eval mode).
        frames:       (B, T, H, W, 3) RGB in [0, 1], as AudioPredictorDataset returns them.
        blendshapes:  (B, T, 52).
        mouth_masks:  (B, T, 1, H, W).

    Returns:
        (B, T, M) z_lips.
    """
    B, T, H, W, C = frames.shape
    # (B, T, H, W, C) -> (B, T, C, H, W) -> (B*T, C, H, W)
    frames_flat = frames.permute(0, 1, 4, 2, 3).reshape(B * T, C, H, W)
    return lips_encoder(
        blendshapes.reshape(B * T, -1),
        frames_flat,
        mouth_masks.reshape(B * T, 1, H, W),
    ).view(B, T, -1)


@torch.no_grad()
def validation_loss(
    audio_pipeline: AudioPipeline,
    lips_encoder: FlashLipsEncoder,
    loader: DataLoader,
    device: torch.device,
    seed: int,
) -> float:
    """The flow-matching loss of the validation chunks, each scored at every time of
    AUDIO_PREDICTOR_CONFIG.VAL_FLOW_TIMES with noise from a generator seeded with seed:
    the same draws every validation, so two validations of one model agree."""
    audio_pipeline.eval()
    generator = torch.Generator().manual_seed(seed)
    total, n = 0.0, 0
    for batch in tqdm(loader, desc="Validation"):
        audio = batch['audio'].to(device)
        z_lips_gt = z_lips_targets(
            lips_encoder, batch['frames'].to(device), batch['blendshapes'].to(device),
            batch['mouth_masks'].to(device),
        )
        for t_value in AUDIO_PREDICTOR_CONFIG.VAL_FLOW_TIMES:
            t = torch.full((audio.shape[0],), t_value, device=device)
            v_pred, v_target = audio_pipeline(audio, z_lips_gt, t, generator=generator)
            total += F.mse_loss(v_pred, v_target).item()
            n += 1
    if n == 0:
        raise ValueError("The validation split gave no chunk")
    return total / n


def train_stage2(
    character_name: str,
    lips_encoder_checkpoint: Path,
    output_dir: Path,
    data_root: Path = _ROOT / "data/characters",
    epochs: int = 50,
    batch_size: int = 16,
    lr: float = 1e-4,
    chunk_overlap: float = PIPELINE_CONFIG.DEFAULT_CHUNK_OVERLAP,
    device: Optional[torch.device] = None,
    log_dir: Optional[Path] = None,
    val_interval: int = 5,
    seed: Optional[int] = None,
    allow_unrecorded_crop: bool = False,
):
    """
    Train Audio-to-Lips Predictor (Stage 2).
    
    Args:
        character_name: Name of character
        lips_encoder_checkpoint: The lips encoder of the editor this model will drive
        output_dir: Where the checkpoints go; must hold no Stage 2 checkpoint yet
        data_root: Root directory for character data
        epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        chunk_overlap: Training chunk overlap (0.0-0.9); 0.5 gives about twice the chunks
        device: Device to train on (auto-detect if None)
        log_dir: TensorBoard log directory (defaults to output_dir/logs)
        val_interval: Validation interval (epochs)
        seed: Seeds the run; None takes the training config's run.seed
        allow_unrecorded_crop: Train on a lips encoder that records no crop as though it
            was trained on the character's crop (provenance.check_crop)

    Raises:
        FileExistsError: output_dir already holds Stage 2 checkpoints.
        FileNotFoundError: the lips encoder is missing.
        ValueError: the lips encoder was trained on another crop than the character's, or
            records none without allow_unrecorded_crop.
    """
    from ..preprocessing.character_data_pipeline import recorded_face_alignment
    from .train_config import load_config
    from .train_stage1 import seed_everything

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = load_config().run.seed if seed is None else seed
    seed_everything(seed)
    logger.info(f"Training Stage 2 on device: {device}, seed {seed}")

    output_dir = Path(output_dir)
    existing = sorted(p.name for p in output_dir.glob("audio_pipeline_*.pt")) if output_dir.exists() else []
    if existing:
        raise FileExistsError(f"{output_dir} already holds Stage 2 checkpoints ({existing[:3]}); use a new directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if log_dir is None:
        log_dir = output_dir / "logs"
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    writer = SummaryWriter(log_dir)
    
    lips_encoder_checkpoint = Path(lips_encoder_checkpoint)
    if not lips_encoder_checkpoint.exists():
        raise FileNotFoundError(f"Lips encoder not found: {lips_encoder_checkpoint}")
    # What every checkpoint records: the z_lips it learned are this encoder's
    provenance = {
        **lips_encoder_record(lips_encoder_checkpoint),
        "lips_encoder_checkpoint": str(lips_encoder_checkpoint),
        "character": character_name,
        "face_alignment": recorded_face_alignment(Path(data_root) / character_name),
        "seed": seed,
    }
    logger.info(f"Provenance: {provenance}")

    logger.info(f"Training Stage 2 for character: {character_name}")
    logger.info(f"Device: {device}")
    logger.info(f"Batch size: {batch_size}, Learning rate: {lr}, Epochs: {epochs}")
    
    # Load trained Lips Encoder (frozen)
    logger.info(f"Loading Lips Encoder from {lips_encoder_checkpoint}")
    lips_encoder_result = load_flashlips_encoder(lips_encoder_checkpoint, device=device)
    lips_encoder = lips_encoder_result.model
    lips_encoder.eval()
    lips_encoder.requires_grad_(False)
    
    # Dataset and DataLoader
    logger.info("Loading datasets")
    logger.info(f"Training with {chunk_overlap*100:.0f}% chunk overlap")
    
    train_dataset = AudioPredictorDataset(
        character_name,
        data_root=data_root,
        split="train",
        chunk_overlap=chunk_overlap,
        cache_frames_in_memory=True
    )
    val_dataset = AudioPredictorDataset(
        character_name,
        data_root=data_root,
        split="val",
        chunk_overlap=0.0,
        cache_frames_in_memory=True
    )
    # Inference predicts in windows of the training chunk length (AudioToLipsPredictor.sample)
    provenance[CHUNK_FRAMES_KEY] = train_dataset.chunk_frames
    # The encoder reads z_lips from the crops: they must be cut as it was trained on
    check_crop(read_extra_state(lips_encoder_checkpoint), lips_encoder_checkpoint.name, train_dataset.crop,
               f"{character_name}'s frames", allow_unrecorded_crop, override=ALLOW_UNRECORDED_CROP_FLAG)
    provenance.update(crop_record(train_dataset.crop))

    logger.info("Initializing Audio Pipeline")
    audio_pipeline = AudioPipeline(
        audio_encoder=AudioEncoder(),
        z_lips_dim=FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM,
        window_frames=train_dataset.chunk_frames,
    ).to(device)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,  # Parallel data loading (if caching enabled, minimal benefit)
        pin_memory=True if device.type == 'cuda' else False,
        persistent_workers=True,  # Reuse worker processes
        prefetch_factor=2  # Prefetch 2 batches per worker
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,  # Validation needs fewer workers
        pin_memory=True if device.type == 'cuda' else False,
        persistent_workers=True
    )
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        audio_pipeline.parameters(),
        lr=lr,
        weight_decay=AUDIO_PREDICTOR_CONFIG.DEFAULT_WEIGHT_DECAY
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Training loop
    best_val_loss = float('inf')
    global_step = 0
    
    for epoch in range(epochs):
        # Training
        audio_pipeline.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, batch in enumerate(pbar):
            audio = batch['audio'].to(device)
            frames = batch['frames'].to(device)
            blendshapes = batch['blendshapes'].to(device)  # (B, T, 52)
            mouth_masks = batch['mouth_masks'].to(device)  # (B, T, 1, H, W)
            B = frames.shape[0]

            # Get ground truth z_lips from Lips Encoder
            with torch.no_grad():
                z_lips_gt = z_lips_targets(lips_encoder, frames, blendshapes, mouth_masks)
            t = torch.rand(B, device=device)
            
            # Forward pass
            v_pred, v_target = audio_pipeline(audio, z_lips_gt, t)
            
            # Flow matching loss (MSE on velocity)
            loss = F.mse_loss(v_pred, v_target)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(audio_pipeline.parameters(), max_norm=1.0)
            optimizer.step()
            
            # Logging
            train_loss += loss.item()
            writer.add_scalar('Train/Loss', loss.item(), global_step)
            writer.add_scalar('Train/LR', optimizer.param_groups[0]['lr'], global_step)
            
            pbar.set_postfix({'loss': loss.item()})
            global_step += 1
        
        avg_train_loss = train_loss / len(train_loader)
        logger.info(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.6f}")
        
        # Validation
        if (epoch + 1) % val_interval == 0:
            avg_val_loss = validation_loss(audio_pipeline, lips_encoder, val_loader, device, seed)
            writer.add_scalar('Val/Loss', avg_val_loss, epoch)
            logger.info(f"Epoch {epoch+1}: Val Loss = {avg_val_loss:.6f}")
            
            # Update best validation loss
            is_best = avg_val_loss < best_val_loss
            if is_best:
                best_val_loss = avg_val_loss
            
            # Learning rate scheduling
            scheduler.step(avg_val_loss)
        
        # Delete old "latest" checkpoints before saving new ones
        for old_ckpt in output_dir.glob("audio_pipeline_latest_epoch*.pt"):
            try:
                old_ckpt.unlink()
                logger.debug(f"Deleted old checkpoint: {old_ckpt.name}")
            except Exception as e:
                logger.warning(f"Failed to delete old checkpoint {old_ckpt.name}: {e}")
        
        # Save latest checkpoint every epoch (for resuming)
        checkpoint_path = output_dir / f"audio_pipeline_latest_epoch{epoch+1:03d}.pt"
        torch.save({
            'epoch': epoch,
            'audio_pipeline_state_dict': audio_pipeline.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': avg_val_loss if (epoch + 1) % val_interval == 0 else None,
            'best_val_loss': best_val_loss,
            'extra_state': provenance,
        }, checkpoint_path)
        logger.debug(f"Saved latest checkpoint: {checkpoint_path.name}")
        
        # Save best checkpoint when validation improves
        if (epoch + 1) % val_interval == 0 and is_best:
            checkpoint_path = output_dir / "audio_pipeline_best.pt"
            torch.save({
                'epoch': epoch,
                'audio_pipeline_state_dict': audio_pipeline.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'best_val_loss': best_val_loss,
                'extra_state': provenance,
            }, checkpoint_path)
            logger.info(f"New best model! Val loss: {avg_val_loss:.6f}")
    
    # Save final checkpoint
    logger.info("Training complete! Saving final checkpoint...")
    final_checkpoint_path = output_dir / "audio_pipeline_final.pt"
    torch.save({
        'epoch': epochs - 1,
        'audio_pipeline_state_dict': audio_pipeline.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_val_loss': best_val_loss,
        'extra_state': provenance,
    }, final_checkpoint_path)
    logger.info(f"Saved final checkpoint: {final_checkpoint_path}")
    
    writer.close()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Train Stage 2: Audio-to-Lips Predictor")
    parser.add_argument("--character", type=str, required=True, help="Character name")
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data/characters", help="Data root directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="A directory without Stage 2 checkpoints")
    parser.add_argument("--lips-encoder", type=Path, required=True,
                        help="The lips encoder of the editor this model will drive (lips_encoder_<tag>.pt)")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--chunk-overlap", type=float, default=PIPELINE_CONFIG.DEFAULT_CHUNK_OVERLAP, help=f"Chunk overlap (0.0-0.9). Default {PIPELINE_CONFIG.DEFAULT_CHUNK_OVERLAP} = {int(PIPELINE_CONFIG.DEFAULT_CHUNK_OVERLAP*100)}%% overlap")
    parser.add_argument("--log-dir", type=Path, help="TensorBoard log directory")
    parser.add_argument("--val-interval", type=int, default=1, help="Validation interval (epochs)")
    parser.add_argument("--seed", type=int, default=None, help="Defaults to the training config's run.seed")
    parser.add_argument(ALLOW_UNRECORDED_CROP_FLAG, action="store_true",
                        help="Train on a lips encoder that records no crop as though it was trained on the "
                             "character's crop (refused without it)")
    
    args = parser.parse_args()
    
    train_stage2(
        character_name=args.character,
        data_root=args.data_root,
        output_dir=args.output_dir,
        lips_encoder_checkpoint=args.lips_encoder,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        chunk_overlap=args.chunk_overlap,
        log_dir=args.log_dir,
        val_interval=args.val_interval,
        seed=args.seed,
        allow_unrecorded_crop=args.allow_unrecorded_crop,
    )


if __name__ == "__main__":
    main()
