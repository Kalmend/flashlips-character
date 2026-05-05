"""
Training script for Stage 2: Audio-to-Lips Predictor.

Trains the audio predictor using ground truth z_lips from the frozen Lips Encoder.

Usage:
    python -m flash_lips.scripts.training.train_stage2 \
        --character my_character \
        --epochs 50 \
        --batch-size 16
    
    # Lips Encoder checkpoint auto-detected from Stage 1 training output
    # Or specify explicitly:
    python -m flash_lips.scripts.training.train_stage2 \
        --character my_character \
        --lips-encoder path/to/lips_encoder_best.pt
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
from ..models import FlashLipsEncoder, load_flashlips_encoder
from ..models.audio_encoder import AudioEncoder
from ..models.audio_predictor import AudioPipeline
from ..models.config import AUDIO_PREDICTOR_CONFIG, FLASHLIPS_ENCODER_CONFIG
from ..utils.chunking import create_continuous_chunks

logger = logging.getLogger(__name__)


class CharacterAudioVideoDataset(torch.utils.data.Dataset):
    """
    Dataset for Stage 2 training.
    
    Loads audio waveforms and corresponding video frames.
    The Lips Encoder extracts z_lips from frames as ground truth.
    """
    
    def __init__(
        self,
        character_name: str,
        data_root: Path = _ROOT / "data/characters",
        split: str = "train",
        sample_rate: int = AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE,
        video_fps: Optional[float] = None,  # Auto-detect from audio if None
        chunk_duration: float = PIPELINE_CONFIG.DEFAULT_CHUNK_DURATION_SEC,
        chunk_overlap: float = PIPELINE_CONFIG.DEFAULT_CHUNK_OVERLAP,
        cache_frames_in_memory: bool = False,
    ):
        """
        Initialize dataset.
        
        Args:
            character_name: Name of character
            data_root: Root data directory
            split: Dataset split (train/val/test)
            sample_rate: Audio sample rate (must be 16000)
            video_fps: Video frame rate (auto-detects from audio if None)
            chunk_duration: Duration of audio/video chunks in seconds
            chunk_overlap: Overlap between chunks as fraction (0.0-0.9)
                          0.0 = non-overlapping (default)
                          0.5 = 50% overlap (2x more chunks)
                          0.75 = 75% overlap (4x more chunks)
            cache_frames_in_memory: Cache all frames in RAM (faster but memory-intensive)
        """
        if not 0.0 <= chunk_overlap < 1.0:
            raise ValueError(f"chunk_overlap must be in [0.0, 1.0), got {chunk_overlap}")
        
        self.character_path = Path(data_root) / character_name
        self.split = split
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        
        # Load audio early to auto-detect FPS if not provided
        waveform_path = self.character_path / "audio" / "waveform_16khz.npy"
        if not waveform_path.exists():
            raise FileNotFoundError(
                f"Precomputed audio not found at {waveform_path}. "
                "Run the data pipeline to generate waveform_16khz.npy first."
            )
        
        logger.info(f"Loading precomputed audio waveform from {waveform_path}")
        self.audio_waveform = np.load(waveform_path)  # Shape: (N_frames, samples_per_frame)
        
        # Auto-detect FPS from audio shape if not provided
        if video_fps is None:
            samples_per_frame = self.audio_waveform.shape[1]
            self.video_fps = sample_rate / samples_per_frame
            logger.info(f"Auto-detected video FPS from audio: {self.video_fps:.2f} fps "
                       f"({samples_per_frame} samples/frame @ {sample_rate}Hz)")
        else:
            self.video_fps = video_fps
            logger.info(f"Using provided video FPS: {self.video_fps} fps")
        
        self.chunk_frames = int(chunk_duration * self.video_fps)
        self.chunk_samples = int(chunk_duration * sample_rate)
        
        # Load frame indices for this split
        # Try Stage 2-specific splits first (temporal continuity), fallback to Stage 1 splits
        split_file_stage2 = self.character_path / FILES.STAGE2_DIR / FILES.SPLITS_DIR / f"{split}.txt"
        split_file_stage1 = self.character_path / FILES.STAGE1_DIR / FILES.SPLITS_DIR / f"{split}.txt"
        
        if split_file_stage2.exists():
            split_file = split_file_stage2
            logger.info(f"Using Stage 2 temporal split: {split_file}")
        elif split_file_stage1.exists():
            split_file = split_file_stage1
            logger.warning(
                f"Stage 2 temporal split not found, using Stage 1 random split: {split_file}. "
                f"This may result in fewer training chunks due to fragmentation. "
                f"Run pipeline.create_stage2_splits() to create temporal splits."
            )
        else:
            raise FileNotFoundError(
                f"No split files found for split '{split}'. "
                f"Expected: {split_file_stage2} or {split_file_stage1}"
            )
        
        with open(split_file) as f:
            # Stage 2 splits: one sequence per line (space-separated indices)
            # This preserves sequence boundaries from data pipeline
            sequences = []
            for line in f:
                line = line.strip()
                if line:  # Skip empty lines
                    sequence = [int(idx) for idx in line.split()]
                    sequences.append(sequence)
            
            # Flatten sequences to frame indices for backwards compatibility
            self.frame_indices = [idx for seq in sequences for idx in seq]
        
        logger.info(
            f"Loaded {len(self.frame_indices)} frame indices from {len(sequences)} sequences "
            f"in {split_file.name}"
        )
        
        # Load source_indices for temporal gap detection during chunking
        # This maps saved image indices to original video frame numbers
        source_indices_path = self.character_path / "frames" / "source_indices.npy"
        if not source_indices_path.exists():
            logger.warning(
                f"source_indices.npy not found at {source_indices_path}. "
                "Chunking will only check saved image continuity, not temporal gaps."
            )
            self.source_indices = None
        else:
            logger.info(f"Loading source_indices from {source_indices_path}")
            self.source_indices = np.load(source_indices_path)
            logger.info(f"Loaded source_indices: {len(self.source_indices)} frames")
        
        # NOTE: Stage 2 temporal splits already contain only frames where face detection
        # succeeded (they're created from continuous sequences in source_indices).
        # No additional filtering needed!
        
        # Audio already loaded earlier for FPS auto-detection
        logger.info(f"Audio waveform shape: {self.audio_waveform.shape}")
        
        # Create chunks from CONTINUOUS sequences only
        # We can't have gaps in chunks (e.g., [100, 101, 105, 106] is invalid)
        # Use shared chunking utilities (tested in test_chunking.py)
        #
        # CRITICAL: Pass source_indices to detect REAL temporal gaps (face detection failures)
        # rather than just checking saved image number continuity. This allows chunks to
        # cross artificial boundaries (e.g., audio silence splits) while respecting actual
        # temporal gaps in the original video.
        
        # Calculate stride from overlap
        # overlap=0.0 → stride=50 (non-overlapping)
        # overlap=0.5 → stride=25 (50% overlap, 2x chunks)
        # overlap=0.75 → stride=12 (75% overlap, 4x chunks)
        stride = int(self.chunk_frames * (1.0 - chunk_overlap))
        if stride < 1:
            stride = 1  # Minimum stride of 1 frame
        
        self.chunks, continuous_sequences = create_continuous_chunks(
            self.frame_indices,
            chunk_size=self.chunk_frames,
            stride=stride,
            source_indices=self.source_indices
        )
        
        overlap_pct = chunk_overlap * 100
        logger.info(
            f"Found {len(continuous_sequences)} continuous sequences, "
            f"created {len(self.chunks)} chunks from {len(self.frame_indices)} frames "
            f"(overlap: {overlap_pct:.0f}%, stride: {stride} frames)"
        )
        
        # Optional: Cache frames in memory (lazy-loaded per worker to avoid Windows pickling overhead)
        self.cache_frames_in_memory = cache_frames_in_memory
        self.frame_cache = {}
        self._cache_initialized = False  # Will be initialized in each worker on first access

        # Blendshapes: small array, load upfront (no pickling overhead).
        # Required — zero-vector fallback silently breaks the expression branch.
        blendshapes_path = self.character_path / "landmarks" / "blendshapes.npy"
        if not blendshapes_path.exists():
            raise FileNotFoundError(
                f"Blendshapes not found: {blendshapes_path}. "
                f"Run: python -m flash_lips.scripts.data.extract_blendshapes "
                f"--name {character_name}"
            )
        self._blendshapes = np.load(blendshapes_path)  # (N_frames, 52)
        logger.info(f"Loaded blendshapes: {self._blendshapes.shape}")
        
        logger.info(
            f"Loaded {len(self.chunks)} chunks ({len(self.frame_indices)} frames) "
            f"from {split} split for {character_name}"
        )
        
        # Validate dataset
        if len(self.chunks) == 0:
            raise ValueError(
                f"No chunks created for {split} split! "
                f"Need at least {self.chunk_frames} consecutive frames. "
                f"Available frames: {len(self.frame_indices)}"
            )
    
    def __len__(self) -> int:
        return len(self.chunks)
    
    def _ensure_cache_initialized(self):
        """
        Initialize frame cache in worker process (lazy-load to avoid Windows pickling overhead).
        
        When cache_frames_in_memory=True, this loads all frames into RAM on first access
        in each worker, rather than in __init__ which would cause massive pickling overhead
        on Windows (630MB × 8 workers = 5GB of data transfer!).
        """
        if self.cache_frames_in_memory and not self._cache_initialized:
            logger.info(f"[Worker] Caching {len(self.frame_indices)} frames in memory...")
            for idx in self.frame_indices:
                frame_path = self.character_path / "frames" / f"{idx:06d}.png"
                frame = cv2.imread(str(frame_path))
                if frame is not None:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = frame.astype(np.float32) / 255.0
                    self.frame_cache[idx] = frame
            self._cache_initialized = True
            logger.info(f"[Worker] Cached {len(self.frame_cache)} frames")
    
    def _load_frame(self, frame_idx: int) -> np.ndarray:
        """
        Load a single frame from disk or cache.
        
        Args:
            frame_idx: Frame index
            
        Returns:
            frame: (H, W, 3) RGB float32 array in [0, 1]
        """
        # Initialize cache on first access in this worker
        self._ensure_cache_initialized()
        
        if self.cache_frames_in_memory and frame_idx in self.frame_cache:
            return self.frame_cache[frame_idx]
        
        frame_path = self.character_path / "frames" / f"{frame_idx:06d}.png"
        frame = cv2.imread(str(frame_path))
        if frame is None:
            raise ValueError(f"Failed to load frame: {frame_path}")
        
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = frame.astype(np.float32) / 255.0
        return frame
    
    def _load_audio_for_chunk(self, chunk_frame_indices: list) -> np.ndarray:
        """
        Load audio segment corresponding to frame chunk from precomputed waveform.
        
        CRITICAL: chunk_frame_indices are saved image numbers (e.g., [100, 101, 102, ...])
        which are 0-indexed consecutive frame IDs. audio_waveform is also indexed this way
        (extracted using original video timestamps but stored in consecutive order).
        
        Args:
            chunk_frame_indices: List of saved image numbers (0-714 range)
            
        Returns:
            audio: (chunk_samples,) waveform at sample_rate
        """
        # Extract audio segments for this chunk
        # audio_waveform shape: (N_saved_frames, samples_per_frame)
        # chunk_frame_indices are saved image numbers, so direct indexing works
        audio_segments = []
        for frame_idx in chunk_frame_indices:
            if frame_idx < len(self.audio_waveform):
                audio_segments.append(self.audio_waveform[frame_idx])
            else:
                # Edge case: frame index out of bounds
                # This shouldn't happen if data pipeline worked correctly
                samples_per_frame = int(self.sample_rate / self.video_fps)
                audio_segments.append(np.zeros(samples_per_frame, dtype=np.float32))
                logger.warning(
                    f"Frame {frame_idx} out of bounds (audio_waveform has {len(self.audio_waveform)} frames). "
                    "Using zero audio."
                )
        
        # Concatenate segments into single waveform
        audio = np.concatenate(audio_segments)
        
        # Ensure exact chunk_samples length
        if len(audio) < self.chunk_samples:
            audio = np.pad(audio, (0, self.chunk_samples - len(audio)))
        elif len(audio) > self.chunk_samples:
            audio = audio[:self.chunk_samples]
        
        return audio.astype(np.float32)
    
    def __getitem__(self, idx: int) -> dict:
        """
        Get a training sample.
        
        Returns:
            dict with:
                - audio: (chunk_samples,) waveform
                - frames: (T, H, W, 3) RGB frames
        """
        chunk_frame_indices = self.chunks[idx]
        
        # Load frames (moved from training loop to dataset for async loading)
        frames = []
        for frame_idx in chunk_frame_indices:
            frame = self._load_frame(frame_idx)
            frames.append(frame)
        
        frames = np.stack(frames, axis=0)  # (T, H, W, 3)
        
        # Load audio segment
        audio = self._load_audio_for_chunk(chunk_frame_indices)

        blendshapes = torch.from_numpy(
            np.stack([self._blendshapes[fi] for fi in chunk_frame_indices])
        ).float()  # (T, 52)
        
        return {
            'audio': torch.from_numpy(audio),
            'frames': torch.from_numpy(frames),
            'blendshapes': blendshapes,
        }




def train_stage2(
    character_name: str,
    data_root: Path = _ROOT / "data/characters",
    output_dir: Path = _ROOT / "checkpoints",
    lips_encoder_checkpoint: Optional[Path] = None,
    epochs: int = 50,
    batch_size: int = 16,
    lr: float = 1e-4,
    chunk_overlap: float = PIPELINE_CONFIG.DEFAULT_CHUNK_OVERLAP,
    device: Optional[torch.device] = None,
    log_dir: Optional[Path] = None,
    val_interval: int = 5,
):
    """
    Train Audio-to-Lips Predictor (Stage 2).
    
    Args:
        character_name: Name of character
        data_root: Root directory for character data
        output_dir: Base directory for saving checkpoints
        lips_encoder_checkpoint: Path to trained lips encoder checkpoint (auto-detect if None)
        epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        chunk_overlap: Training chunk overlap (0.0-0.9). Default 0.5 = 50% overlap = 2x chunks
        device: Device to train on (auto-detect if None)
        log_dir: TensorBoard log directory (defaults to output_dir/character/logs)
        val_interval: Validation interval (epochs)
    """
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Training Stage 2 on device: {device}")
    
    # Create output directories (follows Stage 1 pattern)
    output_dir = Path(output_dir) / character_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if log_dir is None:
        log_dir = output_dir / "logs"
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    writer = SummaryWriter(log_dir)
    
    # Auto-detect Lips Encoder checkpoint if not provided
    if lips_encoder_checkpoint is None:
        # Look for best checkpoint from Stage 1 training
        checkpoint_candidates = [
            output_dir.parent / character_name / "lips_encoder_best.pt",
            output_dir.parent / character_name / "lips_encoder_final.pt",
        ]
        
        for candidate in checkpoint_candidates:
            if candidate.exists():
                lips_encoder_checkpoint = candidate
                logger.info(f"Auto-detected Lips Encoder checkpoint: {lips_encoder_checkpoint}")
                break
        
        if lips_encoder_checkpoint is None:
            raise FileNotFoundError(
                f"No Lips Encoder checkpoint found. Train Stage 1 first or specify --lips-encoder."
            )
    else:
        lips_encoder_checkpoint = Path(lips_encoder_checkpoint)
    
    logger.info(f"Training Stage 2 for character: {character_name}")
    logger.info(f"Device: {device}")
    logger.info(f"Batch size: {batch_size}, Learning rate: {lr}, Epochs: {epochs}")
    
    # Load trained Lips Encoder (frozen)
    logger.info(f"Loading Lips Encoder from {lips_encoder_checkpoint}")
    lips_encoder_result = load_flashlips_encoder(lips_encoder_checkpoint, device=device)
    lips_encoder = lips_encoder_result.model
    lips_encoder.eval()
    lips_encoder.requires_grad_(False)
    
    # Create Audio Pipeline
    logger.info("Initializing Audio Pipeline")
    audio_encoder = AudioEncoder().to(device)
    audio_pipeline = AudioPipeline(
        audio_encoder=audio_encoder,
        z_lips_dim=FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM
    ).to(device)
    
    # Dataset and DataLoader
    logger.info("Loading datasets")
    logger.info(f"Training with {chunk_overlap*100:.0f}% chunk overlap")
    
    train_dataset = CharacterAudioVideoDataset(
        character_name,
        data_root=data_root,
        split="train",
        chunk_overlap=chunk_overlap,  # Use overlap for training
        cache_frames_in_memory=True  # Cache all frames in RAM (eliminates disk I/O bottleneck)
    )
    val_dataset = CharacterAudioVideoDataset(
        character_name,
        data_root=data_root,
        split="val",
        chunk_overlap=0.0,  # Always non-overlapping for validation
        cache_frames_in_memory=True
    )
    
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
            
            # Get ground truth z_lips from Lips Encoder
            B, T, H, W, C = frames.shape
            # (B, T, H, W, C) -> (B, T, C, H, W) -> (B*T, C, H, W)
            frames = frames.permute(0, 1, 4, 2, 3)
            frames_flat = frames.reshape(B * T, C, H, W)
            blendshapes_flat = blendshapes.reshape(B * T, -1)  # (B*T, 52)
            with torch.no_grad():
                z_lips_gt = lips_encoder(blendshapes_flat, frames_flat).view(B, T, -1)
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
            audio_pipeline.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Validation"):
                    audio = batch['audio'].to(device)
                    frames = batch['frames'].to(device)
                    blendshapes = batch['blendshapes'].to(device)  # (B, T, 52)
                    
                    B, T, H, W, C = frames.shape
                    # (B, T, H, W, C) -> (B, T, C, H, W) -> (B*T, C, H, W)
                    frames = frames.permute(0, 1, 4, 2, 3)
                    frames_flat = frames.reshape(B * T, C, H, W)
                    blendshapes_flat = blendshapes.reshape(B * T, -1)  # (B*T, 52)
                    z_lips_gt = lips_encoder(blendshapes_flat, frames_flat).view(B, T, -1)

                    t = torch.rand(B, device=device)
                    v_pred, v_target = audio_pipeline(audio, z_lips_gt, t)
                    loss = F.mse_loss(v_pred, v_target)
                    
                    val_loss += loss.item()
            
            avg_val_loss = val_loss / len(val_loader)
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
            }, checkpoint_path)
            logger.info(f"New best model! Val loss: {avg_val_loss:.6f}")
    
    # Save final checkpoint
    logger.info("Training complete! Saving final checkpoint...")
    final_checkpoint_path = output_dir / "audio_pipeline_final.pt"
    torch.save({
        'epoch': num_epochs - 1,
        'audio_pipeline_state_dict': audio_pipeline.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_val_loss': best_val_loss,
    }, final_checkpoint_path)
    logger.info(f"Saved final checkpoint: {final_checkpoint_path}")
    
    writer.close()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Train Stage 2: Audio-to-Lips Predictor")
    parser.add_argument("--character", type=str, required=True, help="Character name")
    parser.add_argument("--data-root", type=Path, default=_ROOT / "data/characters", help="Data root directory")
    parser.add_argument("--output-dir", type=Path, default=_ROOT / "checkpoints", help="Output directory")
    parser.add_argument("--lips-encoder", type=Path, help="Path to lips encoder checkpoint (auto-detect from Stage 1 if not provided)")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--chunk-overlap", type=float, default=PIPELINE_CONFIG.DEFAULT_CHUNK_OVERLAP, help=f"Chunk overlap (0.0-0.9). Default {PIPELINE_CONFIG.DEFAULT_CHUNK_OVERLAP} = {int(PIPELINE_CONFIG.DEFAULT_CHUNK_OVERLAP*100)}%% overlap")
    parser.add_argument("--log-dir", type=Path, help="TensorBoard log directory")
    parser.add_argument("--val-interval", type=int, default=1, help="Validation interval (epochs)")
    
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
    )


if __name__ == "__main__":
    main()
