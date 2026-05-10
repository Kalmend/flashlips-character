"""
Trainer class for Stage 1 (Visual Editor + Lips Encoder) training.

Encapsulates training logic, checkpointing, and logging for better
code organization and testability.

Ticket: C1-3 (ticket_charspec_003_visual_editor.md) - Code quality improvements
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _compile(model: torch.nn.Module) -> torch.nn.Module:
    """torch.compile with inductor when Triton is available, else CUDA Graphs.

    - reduce-overhead (inductor): fused CUDA kernels via Triton — fastest, but
      Triton is not available on Windows.
    - cudagraphs: replays the captured CUDA Graph — same latency reduction,
      no Triton required.
    """
    try:
        import triton  # noqa: F401  (presence check only)
        return torch.compile(model, mode='reduce-overhead')
    except ImportError:
        return torch.compile(model, backend='cudagraphs')


def _strip_compile_prefix(state_dict: dict) -> dict:
    """Remove the '_orig_mod.' prefix that torch.compile adds to state_dict keys.

    When a model is wrapped by torch.compile, state_dict() returns keys like
    '_orig_mod.layer.weight'. Loading that into an uncompiled model (e.g. EMA)
    requires stripping the prefix first.
    """
    return {k.removeprefix('_orig_mod.'): v for k, v in state_dict.items()}
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..models import (
    FlashLipsEncoder,
    VisualEditor,
    load_flashlips_encoder,
    load_visual_editor,
    save_flashlips_encoder,
    save_visual_editor,
)
from ..models.config import VISUAL_EDITOR_CONFIG
from .losses import VisualEditorLoss
from .training_strategy import TrainingStrategy, create_strategy

logger = logging.getLogger(__name__)


class Stage1Trainer:
    """
    Trainer for Stage 1: Joint training of Lips Encoder and Visual Editor.
    
    Handles:
    - Model initialization and loading
    - Training loop orchestration with advanced features
    - Gradient accumulation for larger effective batch sizes
    - Mixed precision training (AMP) for speed
    - Exponential moving average (EMA) for stable models
    - Learning rate warmup for stable initialization
    - Validation
    - Checkpointing and logging
    - Learning rate scheduling
    
    Args:
        lips_encoder: Lips encoder model
        visual_editor: Visual editor model
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        output_dir: Directory for checkpoints
        log_dir: Directory for TensorBoard logs
        training_strategy: Optional[str] = None  (default: "self_recon")
        gradient_accumulation_steps: Number of steps to accumulate gradients (default: 1)
        use_amp: Whether to use automatic mixed precision (default: True if CUDA)
        use_ema: Whether to use exponential moving average (default: True)
        ema_decay: EMA decay rate (default: 0.999)
        total_epochs: Total number of training epochs (used to calculate proportional warmup/patience)
        lr_schedule_pct: Percentage of total_epochs for warmup and patience (default: 0.05 = 5%)
    
    Example:
        >>> trainer = Stage1Trainer(
        ...     lips_encoder, visual_editor,
        ...     gradient_accumulation_steps=4,  # Effective batch_size *= 4
        ...     use_amp=True,  # Faster training on GPU
        ...     use_ema=True,  # More stable models
        ... )
        >>> trainer.train(train_loader, val_loader, epochs=100)
    """
    
    def __init__(
        self,
        lips_encoder: FlashLipsEncoder,
        visual_editor: VisualEditor,
        criterion: VisualEditorLoss,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        output_dir: Path,
        log_dir: Optional[Path] = None,
        training_strategy: Optional[str] = None,
        gradient_accumulation_steps: int = 1,
        use_amp: bool = None,
        use_ema: bool = True,
        ema_decay: float = 0.999,
        total_epochs: int = 100,
        lr_schedule_pct: float = 0.05,
        lr_min: float = 0.0,
        use_compile: bool = False,
        use_gradient_checkpointing: bool = False,
        sigma_max: float = VISUAL_EDITOR_CONFIG.REF_CORRUPT_SIGMA_MAX,
        corrupt_probability: float = VISUAL_EDITOR_CONFIG.REF_CORRUPT_PROBABILITY,
    ):
        self.lips_encoder = lips_encoder
        self.visual_editor = visual_editor
        self.criterion = criterion.to(device)  # Move criterion to device (VGG/VGGFace have parameters)
        self.optimizer = optimizer
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Training strategy
        if training_strategy is None:
            training_strategy = VISUAL_EDITOR_CONFIG.TRAINING_STRATEGY
        if isinstance(training_strategy, str):
            self.strategy = create_strategy(
                training_strategy,
                sigma_max=sigma_max,
                corrupt_probability=corrupt_probability,
            )
        else:
            self.strategy = training_strategy
        
        # Advanced training features
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        
        # Calculate proportional warmup (minimum 1 epoch)
        self.warmup_epochs = max(1, int(total_epochs * lr_schedule_pct))
        cosine_epochs = max(1, total_epochs - self.warmup_epochs)
        
        # Auto-detect AMP support
        if use_amp is None:
            use_amp = torch.cuda.is_available()
        self.use_amp = use_amp
        self.scaler = torch.amp.GradScaler('cuda') if use_amp else None

        # Gradient checkpointing: applied at construction time via VisualEditor param.
        # The flag is stored so _create_ema_model can replicate the setting.
        self.use_gradient_checkpointing = use_gradient_checkpointing
        if use_gradient_checkpointing and hasattr(visual_editor, 'unet'):
            visual_editor.unet.use_gradient_checkpointing = True
            logger.info("Gradient checkpointing enabled on UNet")

        # torch.compile: traces the two trainable modules once and emits fused
        # CUDA kernels. First batch is slow (~10s compilation); every subsequent
        # batch is faster. Disabled on CPU (no benefit).
        # EMA and criterion are NOT compiled (eval-only / infrequently called).
        if use_compile and torch.cuda.is_available():
            try:
                import triton  # noqa: F401
                backend_desc = "inductor/reduce-overhead"
            except ImportError:
                backend_desc = "cudagraphs (Triton not available)"
            logger.info("Compiling lips_encoder and visual_editor.unet (%s)...", backend_desc)
            self.lips_encoder = _compile(lips_encoder)
            visual_editor.unet = _compile(visual_editor.unet)
            logger.info("torch.compile done")
        
        # Exponential Moving Average for stable models
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        if use_ema:
            self.ema_lips_encoder = self._create_ema_model(lips_encoder)
            self.ema_visual_editor = self._create_ema_model(visual_editor)
        
        # TensorBoard logging
        if log_dir is None:
            log_dir = self.output_dir / "logs"
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir)
        
        # LR scheduler: cosine decay over epochs after warmup.
        # ReduceLROnPlateau is unsuitable here because consistently improving
        # loss resets the patience counter before it fires.
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cosine_epochs, eta_min=lr_min
        )
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        
        # Store base learning rates for warmup
        self.base_lrs = [param_group['lr'] for param_group in optimizer.param_groups]
        
        logger.info(
            f"Trainer initialized: strategy={self.strategy.get_description()}, "
            f"grad_accum={gradient_accumulation_steps}, "
            f"amp={use_amp}, ema={use_ema}, warmup={self.warmup_epochs} epochs ({lr_schedule_pct*100:.0f}%), "
            f"cosine decay for remaining epochs, "
            f"compile={use_compile}, grad_ckpt={use_gradient_checkpointing}"
        )
    
    def _create_ema_model(self, model: nn.Module) -> nn.Module:
        """Create EMA copy of model."""
        import copy
        if isinstance(model, VisualEditor) and model.freeze_vae:
            ema_model = VisualEditor(
                z_lips_dim=model.z_lips_dim,
                vae_model_id=model.vae_model_id,
                freeze_vae=True,
                vae=model.vae,  # share frozen VAE to avoid duplicating weights
                ref_proj_channels=model.ref_proj_channels,
                unet_base_channels=model.unet_base_channels,
                unet_channel_mults=model.unet_channel_mults,
                use_gradient_checkpointing=False,  # EMA is eval-only; no backward needed
            )
            ema_model.ref_proj.load_state_dict(_strip_compile_prefix(model.ref_proj.state_dict()))
            ema_model.unet.load_state_dict(_strip_compile_prefix(model.unet.state_dict()))
        else:
            ema_model = copy.deepcopy(model)
        ema_device = next(model.parameters()).device
        ema_model.to(ema_device)
        ema_model.eval()
        for param in ema_model.parameters():
            param.requires_grad = False
        return ema_model
    
    def _update_ema(self):
        """Update EMA models."""
        if not self.use_ema:
            return

        def update_ema_params(ema_model: nn.Module, model: nn.Module) -> None:
            ema_params = dict(ema_model.named_parameters())
            # torch.compile wraps compiled sub-modules and inserts '_orig_mod' into
            # parameter paths (e.g. 'unet._orig_mod.layer.weight' when unet is compiled,
            # or '_orig_mod.layer.weight' when the whole model is compiled).
            # The EMA model is always uncompiled, so its names have no such prefix.
            # Stripping '_orig_mod' path components is the accepted workaround.
            # See: https://github.com/pytorch/pytorch/issues/101107
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                ema_name = '.'.join(p for p in name.split('.') if p != '_orig_mod')
                ema_param = ema_params.get(ema_name)
                if ema_param is None:
                    continue
                ema_param.data.mul_(self.ema_decay).add_(param.data, alpha=1 - self.ema_decay)

        with torch.no_grad():
            update_ema_params(self.ema_lips_encoder, self.lips_encoder)
            update_ema_params(self.ema_visual_editor, self.visual_editor)
    
    def _apply_warmup_lr(self, epoch: int):
        """
        Apply learning rate warmup.
        
        Linear warmup from 0 to base_lr over warmup_epochs.
        
        Args:
            epoch: Current epoch
        """
        if epoch < self.warmup_epochs:
            # Linear warmup
            scale = (epoch + 1) / self.warmup_epochs
            for i, param_group in enumerate(self.optimizer.param_groups):
                param_group['lr'] = self.base_lrs[i] * scale
        else:
            # After warmup, leave LR scheduling to the scheduler.
            return
    
    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Train for one epoch with gradient accumulation and mixed precision.
        
        Args:
            dataloader: Training dataloader
        
        Returns:
            Dictionary of average losses
        """
        self.lips_encoder.train()
        self.visual_editor.train()
        
        # Apply learning rate warmup
        self._apply_warmup_lr(self.current_epoch)
        current_lr = self.optimizer.param_groups[0]['lr']
        
        total_losses = {}
        n_batches = 0
        accumulation_count = 0
        
        total_batches = len(dataloader)
        
        # Configure tqdm for smooth updates (avoid buffering issues)
        pbar = tqdm(
            dataloader,
            desc=f"Epoch {self.current_epoch}",
            mininterval=0.2,  # Update at least every 0.2 seconds
            miniters=1,  # Update every iteration (but throttled by mininterval)
            file=sys.stdout,  # Force stdout to avoid hidden stderr in some terminals
            dynamic_ncols=True,  # Adjust width to terminal
        )
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            target = batch['target'].to(self.device)
            target_masked = batch['target_masked'].to(self.device)
            reference = batch['reference'].to(self.device)
            mouth_mask = batch['mouth_mask'].to(self.device)
            reference_mask = batch['reference_mask'].to(self.device)
            lips_mask = batch['lips_mask'].to(self.device)
            blendshapes = batch.get('blendshapes')
            if blendshapes is not None:
                blendshapes = blendshapes.to(self.device)

            # Pre-computed VAE latents (None when precompute_latents.py has not been run)
            z_gt = batch.get('z_target')
            if z_gt is not None:
                z_gt = z_gt.to(self.device)
            z_gt_masked = batch.get('z_target_masked')
            if z_gt_masked is not None:
                z_gt_masked = z_gt_masked.to(self.device)
            z_ref = batch.get('z_reference')
            if z_ref is not None:
                z_ref = z_ref.to(self.device)

            # Forward pass with AMP
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                # Use training strategy to compute losses
                # Strategy handles self-recon, cross-recon, or a mix
                losses = self.strategy.compute_losses(
                    batch_idx=batch_idx,
                    epoch=self.current_epoch,
                    lips_encoder=self.lips_encoder,
                    visual_editor=self.visual_editor,
                    criterion=self.criterion,
                    gt_frame=target,
                    gt_frame_masked=target_masked,
                    ref_frame=reference,
                    gt_mask=mouth_mask,
                    ref_mask=reference_mask,
                    device=self.device,
                    lips_mask=lips_mask,
                    blendshapes=blendshapes,
                    z_gt=z_gt,
                    z_gt_masked=z_gt_masked,
                    z_ref=z_ref,
                )
                
                # Diagnostic: Check for NaN in individual loss components
                if torch.isnan(losses['total']) or torch.isinf(losses['total']):
                    # Use tqdm.write() to avoid interfering with progress bar
                    pbar.write("NaN/Inf detected in total loss! Checking components:")
                    for key, value in losses.items():
                        if torch.isnan(value) or torch.isinf(value):
                            pbar.write(f"  {key}: {value.item()} (NaN/Inf)")
                        else:
                            pbar.write(f"  {key}: {value.item():.4f} (OK)")
                
                # Scale loss for gradient accumulation
                # Always scale by intended accumulation steps for consistent learning rate
                loss = losses['total'] / self.gradient_accumulation_steps
            
            # Backward pass with gradient scaling
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            accumulation_count += 1

            # Optimizer step (every accumulation window or at last batch)
            is_last_batch = batch_idx == (total_batches - 1)
            if accumulation_count % self.gradient_accumulation_steps == 0 or is_last_batch:
                # Unscale gradients for clipping
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    list(self.lips_encoder.parameters()) + list(self.visual_editor.parameters()),
                    max_norm=1.0
                )
                
                # Optimizer step
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                # Update EMA
                self._update_ema()
            
            # Accumulate losses (unscaled for reporting)
            for key, value in losses.items():
                if key not in total_losses:
                    total_losses[key] = 0.0
                total_losses[key] += value.item()
            
            n_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{losses['total'].item():.4f}",
                'l1_pix': f"{losses['l1_pixel_masked'].item():.4f}",
                'lr': f"{current_lr:.2e}",
            })
            
            # Log to tensorboard
            global_step = self.current_epoch * len(dataloader) + batch_idx
            for key, value in losses.items():
                self.writer.add_scalar(f'train/{key}', value.item(), global_step)
        
        # Average losses
        if n_batches == 0:
            logger.warning("No batches processed in epoch!")
            return {key: 0.0 for key in ['total', 'l1_latent', 'l1_pixel_masked', 'vgg', 'vggface']}
        
        avg_losses = {k: v / n_batches for k, v in total_losses.items()}
        
        return avg_losses
    
    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Validate on validation set.
        
        Args:
            dataloader: Validation dataloader
        
        Returns:
            Dictionary of average losses
        """
        self.lips_encoder.eval()
        self.visual_editor.eval()
        
        total_losses = {}
        n_batches = 0
        
        with torch.no_grad():
            pbar = tqdm(
                dataloader,
                desc="Validation",
                mininterval=0.2,
                miniters=1,
                file=sys.stdout,
                dynamic_ncols=True,
            )
            for batch in pbar:
                # Move to device
                target = batch['target'].to(self.device)
                target_masked = batch['target_masked'].to(self.device)
                reference = batch['reference'].to(self.device)
                mouth_mask = batch['mouth_mask'].to(self.device)
                reference_mask = batch['reference_mask'].to(self.device)
                lips_mask = batch['lips_mask'].to(self.device)
                blendshapes = batch.get('blendshapes')
                if blendshapes is not None:
                    blendshapes = blendshapes.to(self.device)

                z_gt = batch.get('z_target')
                if z_gt is not None:
                    z_gt = z_gt.to(self.device)
                z_gt_masked = batch.get('z_target_masked')
                if z_gt_masked is not None:
                    z_gt_masked = z_gt_masked.to(self.device)
                z_ref = batch.get('z_reference')
                if z_ref is not None:
                    z_ref = z_ref.to(self.device)

                # Use same strategy as training
                losses = self.strategy.compute_losses(
                    batch_idx=0,  # Batch index not used in validation
                    epoch=self.current_epoch,
                    lips_encoder=self.lips_encoder,
                    visual_editor=self.visual_editor,
                    criterion=self.criterion,
                    gt_frame=target,
                    gt_frame_masked=target_masked,
                    ref_frame=reference,
                    gt_mask=mouth_mask,
                    ref_mask=reference_mask,
                    device=self.device,
                    lips_mask=lips_mask,
                    blendshapes=blendshapes,
                    z_gt=z_gt,
                    z_gt_masked=z_gt_masked,
                    z_ref=z_ref,
                )
                
                # Accumulate losses
                for key, value in losses.items():
                    if key not in total_losses:
                        total_losses[key] = 0.0
                    total_losses[key] += value.item()
                
                n_batches += 1
        
        # Average losses
        if n_batches == 0:
            logger.warning("No batches processed in validation!")
            return {key: 0.0 for key in ['total', 'l1_latent', 'l1_pixel_masked', 'vgg', 'vggface']}
        
        avg_losses = {k: v / n_batches for k, v in total_losses.items()}
        
        # Log to tensorboard
        for key, value in avg_losses.items():
            self.writer.add_scalar(f'val/{key}', value, self.current_epoch)
        
        return avg_losses
    
    def save_checkpoint(self, epoch: int, val_losses: Dict[str, float], is_best: bool = False):
        """
        Save model checkpoints (latest and best only to save disk space).
        
        Saves:
        - "latest_epochXXX" checkpoint (for resuming training, includes epoch number)
        - "best" checkpoint (best validation loss)
        - Optionally EMA versions of both
        
        Old "latest" checkpoints are automatically deleted.
        
        Args:
            epoch: Current epoch number
            val_losses: Validation losses for this epoch
            is_best: Whether this is the best model so far
        """
        extra_state = {
            'val_losses': val_losses,
            'best_val_loss': self.best_val_loss,
            'use_ema': self.use_ema,
            'gradient_accumulation_steps': self.gradient_accumulation_steps,
        }
        
        # Delete old "latest" checkpoints before saving new ones
        for pattern in [
            "lips_encoder_latest_epoch*.pt",
            "visual_editor_latest_epoch*.pt",
            "lips_encoder_ema_latest_epoch*.pt",
            "visual_editor_ema_latest_epoch*.pt",
        ]:
            for old_ckpt in self.output_dir.glob(pattern):
                try:
                    old_ckpt.unlink()
                    logger.debug(f"Deleted old checkpoint: {old_ckpt.name}")
                except Exception as e:
                    logger.warning(f"Failed to delete old checkpoint {old_ckpt.name}: {e}")
        
        # Save as "latest_epochXXX" (for resuming)
        save_flashlips_encoder(
            self.lips_encoder,
            self.optimizer,
            epoch,
            self.output_dir,
            filename=f"lips_encoder_latest_epoch{epoch:03d}.pt",
            extra_state=extra_state,
        )
        
        save_visual_editor(
            self.visual_editor,
            self.optimizer,
            epoch,
            self.output_dir,
            filename=f"visual_editor_latest_epoch{epoch:03d}.pt",
            extra_state=extra_state,
        )
        
        # Also save EMA as latest if enabled
        if self.use_ema:
            save_flashlips_encoder(
                self.ema_lips_encoder,
                None,  # EMA models don't need optimizer state
                epoch,
                self.output_dir,
                filename=f"lips_encoder_ema_latest_epoch{epoch:03d}.pt",
                extra_state=extra_state,
            )
            
            save_visual_editor(
                self.ema_visual_editor,
                None,
                epoch,
                self.output_dir,
                filename=f"visual_editor_ema_latest_epoch{epoch:03d}.pt",
                extra_state=extra_state,
            )
        
        # Also save as "best" if this is the best model
        if is_best:
            logger.info(f"New best model! Val loss: {self.best_val_loss:.4f}")
            save_flashlips_encoder(
                self.lips_encoder,
                self.optimizer,
                epoch,
                self.output_dir,
                filename="lips_encoder_best.pt",
                extra_state=extra_state,
            )
            save_visual_editor(
                self.visual_editor,
                self.optimizer,
                epoch,
                self.output_dir,
                filename="visual_editor_best.pt",
                extra_state=extra_state,
            )
            
            # Also save EMA as best
            if self.use_ema:
                save_flashlips_encoder(
                    self.ema_lips_encoder,
                    None,
                    epoch,
                    self.output_dir,
                    filename="lips_encoder_ema_best.pt",
                    extra_state=extra_state,
                )
                save_visual_editor(
                    self.ema_visual_editor,
                    None,
                    epoch,
                    self.output_dir,
                    filename="visual_editor_ema_best.pt",
                    extra_state=extra_state,
                )
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        start_epoch: int = 0,
    ):
        """
        Main training loop.
        
        Args:
            train_loader: Training dataloader
            val_loader: Validation dataloader
            epochs: Total number of epochs to train
            start_epoch: Starting epoch (for resume)
        """
        logger.info(f"Starting training from epoch {start_epoch} to {epochs}...")
        
        # Calculate checkpoint save interval (every 10% of total epochs, minimum 1)
        save_interval = max(1, epochs // 10)
        logger.info(f"Will save checkpoints every {save_interval} epoch(s)")
        
        for epoch in range(start_epoch, epochs):
            self.current_epoch = epoch
            
            logger.info(f"\n{'='*50}")
            logger.info(f"Epoch {epoch+1}/{epochs}")
            logger.info(f"{'='*50}")
            
            # Train
            train_losses = self.train_epoch(train_loader)
            
            logger.info(
                f"Train losses: total={train_losses['total']:.4f}, "
                f"l1_pix={train_losses['l1_pixel_masked']:.4f}"
            )
            
            # Validate
            val_losses = self.validate(val_loader)
            
            logger.info(
                f"Val losses: total={val_losses['total']:.4f}, "
                f"l1_pix={val_losses['l1_pixel_masked']:.4f}"
            )
            
            # Learning rate scheduling: step cosine only after warmup
            if self.current_epoch >= self.warmup_epochs:
                self.scheduler.step()
            
            # Save checkpoint every 10% of epochs or when best
            is_best = val_losses['total'] < self.best_val_loss
            if (epoch + 1) % save_interval == 0 or is_best:
                if is_best:
                    self.best_val_loss = val_losses['total']
                self.save_checkpoint(epoch, val_losses, is_best=is_best)
        
        # Save final models
        logger.info("Training complete! Saving final checkpoints...")
        save_flashlips_encoder(
            self.lips_encoder,
            self.optimizer,
            epochs,
            self.output_dir,
            filename="lips_encoder_final.pt",
        )
        save_visual_editor(
            self.visual_editor,
            self.optimizer,
            epochs,
            self.output_dir,
            filename="visual_editor_final.pt",
        )
        
        self.writer.close()
    
    @classmethod
    def from_checkpoints(
        cls,
        visual_editor_checkpoint: Path,
        lips_encoder_checkpoint: Path,
        device: torch.device,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        output_dir: Path = Path("checkpoints"),
        log_dir: Optional[Path] = None,
        training_strategy: Optional[str] = None,
        gradient_accumulation_steps: int = 1,
        total_epochs: int = 100,
        lr_schedule_pct: float = 0.05,
        lr_min: float = 0.0,
        use_compile: bool = False,
        use_gradient_checkpointing: bool = False,
        use_amp: bool = None,
        use_ema: bool = True,
        ema_decay: float = 0.999,
        sigma_max: float = VISUAL_EDITOR_CONFIG.REF_CORRUPT_SIGMA_MAX,
        corrupt_probability: float = VISUAL_EDITOR_CONFIG.REF_CORRUPT_PROBABILITY,
    ) -> "Stage1Trainer":
        """Create trainer from existing checkpoints (for resuming training)."""
        visual_editor_ckpt = load_visual_editor(visual_editor_checkpoint, device=device)
        lips_encoder_ckpt = load_flashlips_encoder(lips_encoder_checkpoint, device=device)

        lips_encoder = lips_encoder_ckpt.model
        visual_editor = visual_editor_ckpt.model

        criterion = VisualEditorLoss(use_vgg=True, use_vggface=True)
        optimizer = torch.optim.AdamW(
            list(lips_encoder.parameters()) + list(visual_editor.parameters()),
            lr=lr,
            weight_decay=weight_decay,
        )

        if visual_editor_ckpt.optimizer_state is not None:
            optimizer.load_state_dict(visual_editor_ckpt.optimizer_state)
            logger.info("Loaded optimizer state from checkpoint")

        trainer = cls(
            lips_encoder=lips_encoder,
            visual_editor=visual_editor,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            output_dir=output_dir,
            log_dir=log_dir,
            training_strategy=training_strategy,
            gradient_accumulation_steps=gradient_accumulation_steps,
            total_epochs=total_epochs,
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
        
        # Restore training state
        trainer.current_epoch = visual_editor_ckpt.metadata.get('epoch', 0)
        trainer.best_val_loss = visual_editor_ckpt.metadata.get('extra_state', {}).get(
            'best_val_loss', float('inf')
        )
        
        logger.info(
            f"Resumed from epoch {trainer.current_epoch}, "
            f"best_val_loss={trainer.best_val_loss:.4f}"
        )
        
        return trainer
