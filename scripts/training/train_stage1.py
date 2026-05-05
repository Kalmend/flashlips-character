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
from typing import Dict, Optional

_ROOT = Path(__file__).parents[2]  # flash_lips/

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG, FileNames as FILES
from flash_lips.scripts.models import FlashLipsEncoder, VisualEditor
from flash_lips.scripts.models.config import (
    VISUAL_EDITOR_CONFIG, 
    FLASHLIPS_ENCODER_CONFIG,
    get_z_lips_dim,
)
from flash_lips.scripts.training.losses import VisualEditorLoss
from flash_lips.scripts.training.mask_generator import MaskGenerator
from flash_lips.scripts.training.stage1_trainer import Stage1Trainer

logger = logging.getLogger(__name__)


class CharacterDataset(Dataset):
    """
    Dataset for character-specific training.
    
    Loads prepared data from C1-1 (Data Preparation):
    - Face crops (256x256)
    - Landmarks for mouth masking
    - Reference pool for identity conditioning
    
    Args:
        character_name: Name of character (data dir name)
        data_root: Root directory for character data
        split: Which split to use ('train', 'val', 'test')
        mask_type: Type of masking ('mouth', 'lips', 'ellipse')
        rng_seed: Random seed for deterministic reference selection (default: 42)
    """
    
    def __init__(
        self,
        character_name: str,
        data_root: Path = _ROOT / "data/characters",
        split: str = "train",
        mask_type: str = "ellipse",
        rng_seed: int = 42,
    ):
        super().__init__()
        self.character_name = character_name
        self.data_dir = Path(data_root) / character_name
        self.split = split
        self.mask_type = mask_type
        
        # Create local RNG for deterministic reference selection
        self.rng = np.random.RandomState(rng_seed)
        
        # Load split indices
        split_file = self.data_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")
        
        with open(split_file, 'r') as f:
            self.frame_indices = [int(line.strip()) for line in f]
        
        # Fail fast: validate blendshapes exist before spawning workers.
        # Zero-vector fallback is not an option — the expression branch would output
        # only its bias for every frame, silently breaking z_lips quality.
        self.landmarks_file = self.data_dir / "landmarks" / "landmarks.npy"
        self.blendshapes_file = self.data_dir / "landmarks" / "blendshapes.npy"
        if not self.blendshapes_file.exists():
            raise FileNotFoundError(
                f"Blendshapes not found: {self.blendshapes_file}. "
                "Run: python -m flash_lips.scripts.data.extract_blendshapes "
                f"--name {character_name}"
            )
        self._landmarks = None  # Lazy-loaded per worker (avoids Windows pickling overhead)
        self._blendshapes = None  # Lazy-loaded per worker
        self.mask_generator = None  # Created per worker on first access
        
        # Load reference pool indices
        ref_indices_file = self.data_dir / FILES.STAGE1_DIR / FILES.REFERENCE_DIR / FILES.REFERENCE_INDICES_FILE
        if not ref_indices_file.exists():
            raise FileNotFoundError(
                f"Reference pool not found: {ref_indices_file}. "
                "Run data preparation first."
            )
        
        with open(ref_indices_file, 'r') as f:
            self.ref_indices = [int(line.strip()) for line in f]
        
        logger.info(
            f"CharacterDataset loaded: {len(self.frame_indices)} {split} frames, "
            f"{len(self.ref_indices)} reference frames"
        )
    
    def __len__(self) -> int:
        return len(self.frame_indices)
    
    def _ensure_mask_generator(self):
        """
        Lazy-load landmarks, blendshapes and create mask generator in worker process.

        This avoids pickling the large arrays when spawning workers on Windows.
        Each worker loads its own copy on first access instead.
        """
        if self.mask_generator is None:
            if not self.landmarks_file.exists():
                raise FileNotFoundError(
                    f"Landmarks not found: {self.landmarks_file}. "
                    "Run: python -m flash_lips.scripts.data.extract_landmarks --name "
                    f"{self.landmarks_file.parents[1].name}"
                )
            self._landmarks = np.load(self.landmarks_file)
            self._blendshapes = np.load(self.blendshapes_file)

            self.mask_generator = MaskGenerator(image_size=(256, 256), landmarks=self._landmarks)
    
    def _load_frame(self, idx: int) -> torch.Tensor:
        """
        Load and normalize frame to [0, 1] range.
        
        Args:
            idx: Frame index
        
        Returns:
            img_tensor: Normalized image tensor (3, H, W)
        """
        frame_path = self.data_dir / "frames" / f"{idx:06d}.png"
        
        img = Image.open(frame_path).convert('RGB')
        img_array = np.array(img, dtype=np.float32) / 255.0
        
        # Convert to tensor (C, H, W)
        img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)
        
        return img_tensor
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get training sample.
        
        Returns:
            Dictionary with keys:
                - 'target': Full face (B, 3, 256, 256)
                - 'target_masked': Face with mouth masked
                - 'reference': Reference frame (same or different)
                - 'mouth_mask': Binary mouth mask (B, 1, 256, 256)
                - 'frame_idx': Original frame index
        """
        # Ensure mask generator is initialized in this worker
        self._ensure_mask_generator()
        
        frame_idx = self.frame_indices[idx]
        
        # Load target frame
        target = self._load_frame(frame_idx)
        
        # Create mouth mask
        mouth_mask = self.mask_generator.create_mouth_mask(frame_idx)
        
        # Mask out mouth region (set to 0)
        target_masked = target * (1.0 - mouth_mask)
        
        # Select random reference frame from reference pool (deterministic)
        ref_idx = self.ref_indices[
            self.rng.randint(0, len(self.ref_indices))
        ]
        reference = self._load_frame(ref_idx)
        
        # Reference mask (for loss bookkeeping; not applied to the reference before the UNet)
        reference_mask = self.mask_generator.create_mouth_mask(ref_idx)
        
        # Create tight lips mask for L_lips loss (FlashLips paper)
        # Returns zeros if landmarks unavailable or mask too small (τ_lips threshold)
        lips_mask = self.mask_generator.create_lips_mask(frame_idx)

        # Random horizontal flip — FlashLips Appendix A.1: p=0.5.
        # All spatial tensors must flip together for consistency.
        if self.rng.rand() < 0.5:
            target = torch.flip(target, dims=[-1])
            target_masked = torch.flip(target_masked, dims=[-1])
            reference = torch.flip(reference, dims=[-1])
            mouth_mask = torch.flip(mouth_mask, dims=[-1])
            reference_mask = torch.flip(reference_mask, dims=[-1])
            lips_mask = torch.flip(lips_mask, dims=[-1])
        
        result = {
            'target': target,
            'target_masked': target_masked,
            'reference': reference,
            'mouth_mask': mouth_mask,
            'reference_mask': reference_mask,
            'lips_mask': lips_mask,  # Tight lips mask for L_lips loss (zeros if invalid)
            'frame_idx': frame_idx,
            'blendshapes': torch.from_numpy(self._blendshapes[frame_idx]).float(),
        }
        
        return result


def train_stage1(
    character_name: str,
    data_root: Path = _ROOT / "data/characters",
    output_dir: Path = _ROOT / "checkpoints",
    epochs: int = 100,
    batch_size: int = 4,  # Reduced from 8 to free GPU memory and improve bandwidth
    lr: float = 1e-4,
    device: Optional[torch.device] = None,
    resume_from: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    training_strategy: Optional[str] = None,
    training_strategy_ratio: Optional[float] = None,
    gradient_accumulation_steps: int = 2,
    lr_schedule_pct: Optional[float] = None,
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
        training_strategy: Training strategy ('self_only', 'alternate', 'both', 'ratio')
            If None, uses config default ('alternate')
        training_strategy_ratio: Percentage of cross-reconstruction for strategy='ratio' (0.0 to 1.0)
            Examples: 0.3 = 30% cross, 0.5 = 50% cross (balanced), 0.7 = 70% cross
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
    train_dataset = CharacterDataset(character_name, data_root, split='train')
    val_dataset = CharacterDataset(character_name, data_root, split='val')
    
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
            training_strategy=training_strategy,
            training_strategy_ratio=training_strategy_ratio,
            total_epochs=epochs,
            lr_schedule_pct=lr_schedule_pct if lr_schedule_pct is not None else VISUAL_EDITOR_CONFIG.LR_SCHEDULE_PERCENTAGE,
        )
        start_epoch = trainer.current_epoch + 1  # Continue from next epoch
    else:
        # Check for auto-resume from "latest" checkpoint (find highest epoch)
        # Note: output_dir already includes character_name (set on line 203)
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
                training_strategy=training_strategy,
                training_strategy_ratio=training_strategy_ratio,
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
            
            visual_editor = VisualEditor(z_lips_dim=z_lips_dim).to(device)
            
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
                training_strategy=training_strategy,
                training_strategy_ratio=training_strategy_ratio,
                gradient_accumulation_steps=gradient_accumulation_steps,
                total_epochs=epochs,
                lr_schedule_pct=lr_schedule_pct if lr_schedule_pct is not None else VISUAL_EDITOR_CONFIG.LR_SCHEDULE_PERCENTAGE,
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
    parser.add_argument("--strategy", type=str, default=None, help="Training strategy: 'self_only', 'alternate', 'both', 'ratio' (default: from config)")
    parser.add_argument("--ratio", type=float, default=None, help="Percentage of cross-recon (0.0-1.0, e.g., 0.3=30%%, 0.5=50%%, 0.7=70%%, 1.0=100%%). Auto-selects strategy='ratio' if provided without --strategy.")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2, help="Gradient accumulation steps (default: 2, effective batch = batch_size * steps)")
    parser.add_argument("--lr-schedule-pct", type=float, default=None, help="LR schedule percentage (warmup/patience as % of total epochs, default: from config)")
    
    args = parser.parse_args()
    
    # Auto-select "ratio" strategy if --ratio is provided without --strategy
    strategy = args.strategy
    if args.ratio is not None and args.strategy is None:
        strategy = "ratio"
        print(f"[INFO] Auto-selected strategy='ratio' because --ratio={args.ratio} was provided")
    
    train_stage1(
        character_name=args.character,
        data_root=args.data_root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        resume_from=args.resume,
        log_dir=args.log_dir,
        training_strategy=strategy,
        training_strategy_ratio=args.ratio,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        lr_schedule_pct=args.lr_schedule_pct,
    )


if __name__ == "__main__":
    main()
