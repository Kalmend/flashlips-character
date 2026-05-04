"""
Training strategies for Stage 1 (Visual Editor + Lips Encoder).

Encapsulates different approaches to self-reconstruction and cross-reconstruction
training. Each strategy defines how to compute forward passes and losses per batch.

Core Strategies:
- RatioStrategy: Percentage-based (0.0 to 1.0) cross vs self reconstruction
  * 0.0 = self-only (0% cross)
  * 0.5 = balanced/alternate (50% cross)
  * 1.0 = cross-only (100% cross)
- BothPerBatchStrategy: Computes both self+cross every batch (best quality, slowest)

Named shortcuts in create_strategy():
- "self_only" → RatioStrategy(ratio=0.0) → 0% cross
- "alternate" → RatioStrategy(ratio=0.5) → 50% cross (balanced)
- "ratio" → RatioStrategy(ratio=N) → N% cross (0.0 to 1.0)
- "both" → BothPerBatchStrategy() → blends both per batch using CROSS_RECON_WEIGHT

Ticket: C1-3 (ticket_charspec_003_visual_editor.md)
"""

import logging
from abc import ABC, abstractmethod
from typing import Dict, Optional

import torch
from torchvision import transforms

from ..models.config import VISUAL_EDITOR_CONFIG

logger = logging.getLogger(__name__)


def create_color_jitter_transform() -> Optional[transforms.ColorJitter]:
    """
    Create ColorJitter transform based on config settings.
    
    Following FlashLips paper (Appendix A.1):
    "ColorJitter with coefficient of 0.4 for hue, brightness, and contrast,
     3.2 for saturation, and application probability of 0.9"
    
    Returns:
        ColorJitter transform if enabled, None otherwise
    """
    if not VISUAL_EDITOR_CONFIG.COLOR_JITTER_ENABLED:
        return None
    
    return transforms.ColorJitter(
        brightness=VISUAL_EDITOR_CONFIG.COLOR_JITTER_BRIGHTNESS,
        contrast=VISUAL_EDITOR_CONFIG.COLOR_JITTER_CONTRAST,
        saturation=VISUAL_EDITOR_CONFIG.COLOR_JITTER_SATURATION,
        hue=VISUAL_EDITOR_CONFIG.COLOR_JITTER_HUE,
    )


def apply_color_jitter(
    target: torch.Tensor,
    transform: Optional[transforms.ColorJitter],
    probability: float = 0.9,
) -> torch.Tensor:
    """
    Apply ColorJitter to target with given probability.
    
    CRITICAL: This breaks z_lips → color associations by ensuring
    the same mouth shape appears with different colors during training.
    
    Args:
        target: Target tensor (B, C, H, W) in [0, 1] range
        transform: ColorJitter transform (or None to skip)
        probability: Probability of applying jitter (default: 0.9 per FlashLips)
    
    Returns:
        Augmented target (or original if transform is None or probability fails)
    """
    if transform is None:
        return target
    
    # Apply per-sample with given probability
    batch_size = target.shape[0]
    augmented = target.clone()
    
    for i in range(batch_size):
        if torch.rand(1).item() < probability:
            # ColorJitter expects (C, H, W), works in [0, 1] range
            augmented[i] = transform(target[i])
    
    return augmented


class TrainingStrategy(ABC):
    """
    Abstract base class for training strategies.
    
    A strategy defines how to compute forward passes and losses for a batch,
    balancing self-reconstruction (stability) and cross-reconstruction
    (disentanglement).
    """
    
    @abstractmethod
    def compute_losses(
        self,
        batch_idx: int,
        epoch: int,
        lips_encoder: torch.nn.Module,
        visual_editor: torch.nn.Module,
        criterion: torch.nn.Module,
        gt_frame: torch.Tensor,
        gt_frame_masked: torch.Tensor,
        ref_frame: torch.Tensor,
        gt_mask: torch.Tensor,
        ref_mask: torch.Tensor,
        device: torch.device,
        lips_mask: Optional[torch.Tensor] = None,
        blendshapes: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute losses for this batch according to the strategy.

        Args:
            batch_idx: Current batch index (for alternating strategies)
            epoch: Current epoch number (for rotating pattern across epochs)
            lips_encoder: Lips encoder model
            visual_editor: Visual editor model
            criterion: Loss function
            gt_frame: Ground truth frames (B, 3, H, W) - unmasked
            gt_frame_masked: GT frames with mouth masked (for self-recon convenience)
            ref_frame: Reference frames - unmasked
            gt_mask: Mouth mask for GT frame
            ref_mask: Mouth mask for reference frame
            device: Device for computation
            lips_mask: Optional tight lips mask for L_lips loss (FlashLips)
            blendshapes: (B, 52) MediaPipe blendshape coefficients for the GT frame.
                         Pre-extracted by extract_blendshapes.py and loaded by the dataset.
                         If None, the encoder must fall back gracefully (zeros).

        Returns:
            Dictionary of losses (must include 'total')
        """
        pass
    
    @abstractmethod
    def get_description(self) -> str:
        """Return human-readable description of this strategy."""
        pass


class BothPerBatchStrategy(TrainingStrategy):
    """
    Computes both self-reconstruction and cross-reconstruction every batch.
    
    Best quality and most stable gradients, but ~2x slower than alternating.
    Model sees both training signals in every step, preventing oscillation
    between "good at self" vs "good at cross".
    
    Forward per batch:
    - pred_self = VisualEditor(target_masked, reference, z_lips)
    - pred_cross = VisualEditor(reference_masked, target, z_lips)
    
    Loss = (1 - α) * loss_self + α * loss_cross
    where α = CROSS_RECON_WEIGHT
    
    Use when:
    - You have time/hardware for slower training
    - You want maximum stability and quality
    - You're willing to trade 2x training time for better convergence
    """
    
    def __init__(self):
        super().__init__()
        # Create ColorJitter for breaking z_lips → color associations
        self.color_jitter = create_color_jitter_transform()
        if self.color_jitter is not None:
            logger.info(
                f"ColorJitter enabled: brightness={VISUAL_EDITOR_CONFIG.COLOR_JITTER_BRIGHTNESS}, "
                f"contrast={VISUAL_EDITOR_CONFIG.COLOR_JITTER_CONTRAST}, "
                f"saturation={VISUAL_EDITOR_CONFIG.COLOR_JITTER_SATURATION}, "
                f"hue={VISUAL_EDITOR_CONFIG.COLOR_JITTER_HUE}, "
                f"probability={VISUAL_EDITOR_CONFIG.COLOR_JITTER_PROBABILITY}"
            )    
    def compute_losses(
        self,
        batch_idx: int,
        epoch: int,
        lips_encoder: torch.nn.Module,
        visual_editor: torch.nn.Module,
        criterion: torch.nn.Module,
        gt_frame: torch.Tensor,
        gt_frame_masked: torch.Tensor,
        ref_frame: torch.Tensor,
        gt_mask: torch.Tensor,
        ref_mask: torch.Tensor,
        device: torch.device,
        lips_mask: Optional[torch.Tensor] = None,
        blendshapes: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # Note: epoch parameter not used (we do both per batch regardless)

        # Apply ColorJitter to GT BEFORE extracting z_lips (FlashLips approach)
        # This breaks the z_lips → color association by showing same mouth shape
        # with different colors. Loss still compares output to ORIGINAL gt_frame.
        gt_for_lips = apply_color_jitter(
            gt_frame, self.color_jitter, VISUAL_EDITOR_CONFIG.COLOR_JITTER_PROBABILITY
        )

        if blendshapes is None:
            blendshapes = torch.zeros(gt_frame.shape[0], 52, device=device, dtype=gt_frame.dtype)

        # Extract z_lips from blendshapes (expression branch) and mouth crop (detail branch)
        z_lips = lips_encoder(blendshapes, gt_for_lips, gt_mask)
        
        # --- Compute latents ONCE for both forward pass and losses ---
        # This avoids double encoding and ensures consistency
        with torch.no_grad():
            z_gt = visual_editor.encode(gt_frame, deterministic=True)
            z_ref = visual_editor.encode(ref_frame, deterministic=True)
            z_gt_masked = visual_editor.encode(gt_frame_masked, deterministic=True)
            # For self-recon: Use masked reference (same as gt_masked since ref=gt)
            # For cross-recon: Use unmasked reference
            ref_frame_masked = ref_frame * (1.0 - gt_mask)  # ref=gt for self-recon
            z_ref_masked = visual_editor.encode(ref_frame_masked, deterministic=True)
        
        # --- Self-reconstruction ---
        # Use detached z_lips when FREEZE_LIPS_ENCODER_SELF_RECON=True
        # This prevents self-recon pixel losses from teaching encoder colors
        if VISUAL_EDITOR_CONFIG.FREEZE_LIPS_ENCODER_SELF_RECON:
            z_lips_self = z_lips.detach()  # No gradient to lips_encoder from self-recon
        else:
            z_lips_self = z_lips
        
        # Self-recon: GT frame → reconstruct itself
        # Pass pre-computed masked latent (since ref=gt for self-recon)
        # return_latent=True gives us z_out directly (FlashLips eq. 3: ẑsrc = zmasked + ẑtarget)
        out_self = visual_editor(gt_frame_masked, ref_frame, z_lips_self, 
                                 ref_mouth_mask=None, z_masked=z_gt_masked, z_ref=z_ref_masked,
                                 return_latent=True)
        pred_self, z_pred_self = out_self.image, out_self.z_out
        
        # --- Cross-reconstruction ---
        # FlashLips approach: GT frame (masked) goes to UNet, clean reference provides identity
        # return_latent=True avoids re-encoding (we use z_out directly for latent loss)
        out_cross = visual_editor(gt_frame_masked, ref_frame, z_lips, 
                                  ref_mouth_mask=None, z_masked=z_gt_masked, z_ref=z_ref,
                                  return_latent=True)
        pred_cross, z_pred_cross = out_cross.image, out_cross.z_out
        
        # Self-reconstruction loss
        losses_self = criterion(pred_self, gt_frame, z_pred_self, z_gt, gt_mask, lips_mask)
        
        # Cross-reconstruction loss
        # Compare pred vs gt_frame for mouth, pred vs ref_frame for identity
        losses_cross = criterion.forward_cross_recon(
            pred_cross, ref_frame, gt_frame,
            z_pred_cross, z_ref, z_gt,
            ref_mask, gt_mask
        )
        
        # Combine with configurable weight
        cross_weight = VISUAL_EDITOR_CONFIG.CROSS_RECON_WEIGHT
        self_weight = 1.0 - cross_weight
        
        losses = {}
        for key in losses_self:
            losses[key] = (
                self_weight * losses_self[key] 
                + cross_weight * losses_cross.get(key, torch.tensor(0.0, device=device))
            )
        
        return losses
    
    def get_description(self) -> str:
        return f"Both self+cross per batch (weight={VISUAL_EDITOR_CONFIG.CROSS_RECON_WEIGHT:.2f}, best quality, slowest)"


class RatioStrategy(TrainingStrategy):
    """
    Percentage-based training strategy for self vs cross reconstruction.
    
    Uses a probability (0.0 to 1.0) to determine whether each batch does
    self-reconstruction or cross-reconstruction. This is more intuitive than
    the old "N:1 ratio" system.
    
    Epoch Rotation:
    ──────────────
    Pattern rotates by 1 each epoch to ensure fair exposure across samples.
    
    Example (ratio=0.5, balanced):
    - Epoch 0: B0→self, B1→cross, B2→self, B3→cross, ...
    - Epoch 1: B0→cross, B1→self, B2→cross, B3→self, ...
    
    This ensures every sample sees both strategies, preventing bias where
    some batches never experience cross-reconstruction.
    
    Args:
        ratio: Probability of cross-reconstruction (0.0 to 1.0)
            - 0.0: self-reconstruction only (fast, may ignore z_lips)
            - 0.3: 70% self, 30% cross (conservative)
            - 0.5: balanced/alternating (default, good trade-off)
            - 0.7: 30% self, 70% cross (aggressive disentanglement)
            - 1.0: cross-reconstruction only (may be unstable)
            
            Internally mapped to cycle length:
            - 0.5 → cycle of 2 (alternate: self, cross, self, cross...)
            - 0.33 → cycle of 3 (2 self, 1 cross)
            - 0.25 → cycle of 4 (3 self, 1 cross)
    """
    
    def __init__(self, ratio: float = 0.5):
        super().__init__()
        # Validate range
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"ratio must be in [0.0, 1.0], got {ratio}")
        
        self.ratio = ratio  # Store as probability (0.0 to 1.0)
        self.self_only = ratio == 0.0
        self.cross_only = ratio == 1.0
        
        # Create ColorJitter transform for FlashLips-style augmentation
        self.color_jitter = create_color_jitter_transform()
        if self.color_jitter is not None:
            logger.info(f"ColorJitter enabled in RatioStrategy: p={VISUAL_EDITOR_CONFIG.COLOR_JITTER_PROBABILITY}")
        
        # Convert percentage to cycle pattern
        # ratio=0.5 → cycle_length=2, cross_count=1 (alternate: S C S C ...)
        # ratio=0.33 → cycle_length=3, cross_count=1 (S S C S S C ...)
        # ratio=0.25 → cycle_length=4, cross_count=1 (S S S C S S S C ...)
        # ratio=0.75 → cycle_length=4, cross_count=3 (S C C C S C C C ...)
        if not self.self_only and not self.cross_only:
            # Find best integer cycle length (up to 20 batches)
            # that approximates the desired ratio
            best_diff = float('inf')
            best_cycle = 2
            best_cross_count = 1
            
            for cycle_len in range(2, 21):
                cross_count = max(1, round(cycle_len * ratio))
                actual_ratio = cross_count / cycle_len
                diff = abs(actual_ratio - ratio)
                if diff < best_diff:
                    best_diff = diff
                    best_cycle = cycle_len
                    best_cross_count = cross_count
            
            self.cycle_length = best_cycle
            self.cross_count = best_cross_count
            self.actual_ratio = self.cross_count / self.cycle_length
        else:
            self.cycle_length = None
            self.cross_count = None
            self.actual_ratio = ratio
        
        # No need to import anything - criterion handles cross-recon
    
    def compute_losses(
        self,
        batch_idx: int,
        epoch: int,
        lips_encoder: torch.nn.Module,
        visual_editor: torch.nn.Module,
        criterion: torch.nn.Module,
        gt_frame: torch.Tensor,
        gt_frame_masked: torch.Tensor,
        ref_frame: torch.Tensor,
        gt_mask: torch.Tensor,
        ref_mask: torch.Tensor,
        device: torch.device,
        lips_mask: Optional[torch.Tensor] = None,
        blendshapes: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        from ..models.config import VISUAL_EDITOR_CONFIG
        
        # Determine if this batch should do self or cross based on cycle
        if self.self_only:
            do_cross = False
        elif self.cross_only:
            do_cross = True
        else:
            # Use cycle pattern to determine self vs cross
            # Rotate pattern by 1 each epoch for fair exposure
            effective_idx = batch_idx + epoch
            position_in_cycle = effective_idx % self.cycle_length
            # First (cycle_length - cross_count) positions are self-recon
            # Last cross_count positions are cross-recon
            do_cross = position_in_cycle >= (self.cycle_length - self.cross_count)
        
        do_self = not do_cross
        
        # Compute z_lips with or without gradients based on recon type
        # Apply ColorJitter to GT BEFORE extracting z_lips (FlashLips approach)
        # This breaks the z_lips → color association by showing same mouth shape
        # with different colors. Loss still compares output to ORIGINAL gt_frame.
        gt_for_lips = apply_color_jitter(
            gt_frame, self.color_jitter, VISUAL_EDITOR_CONFIG.COLOR_JITTER_PROBABILITY
        )
        
        # When FREEZE_LIPS_ENCODER_SELF_RECON=True:
        #   - Self-recon: no gradients → encoder doesn't learn color/lighting
        #   - Cross-recon: gradients → encoder learns from latent losses (shape only)
        freeze_lips = do_self and VISUAL_EDITOR_CONFIG.FREEZE_LIPS_ENCODER_SELF_RECON
        
        if blendshapes is None:
            blendshapes = torch.zeros(gt_frame.shape[0], 52, device=device, dtype=gt_frame.dtype)

        # Extract z_lips from blendshapes (expression branch) and mouth crop (detail branch)
        if freeze_lips:
            with torch.no_grad():
                z_lips = lips_encoder(blendshapes, gt_for_lips, gt_mask)
        else:
            z_lips = lips_encoder(blendshapes, gt_for_lips, gt_mask)
        
        # --- Compute latents ONCE for both forward pass and losses ---
        # This avoids double encoding and ensures consistency
        with torch.no_grad():
            z_gt = visual_editor.encode(gt_frame, deterministic=True)
            z_ref = visual_editor.encode(ref_frame, deterministic=True)
            z_gt_masked = visual_editor.encode(gt_frame_masked, deterministic=True)
        
        if do_self:
            # Self-reconstruction: GT → reconstruct itself
            # For self-recon: ref=gt, so mask the reference latent
            ref_frame_masked = ref_frame * (1.0 - gt_mask)
            with torch.no_grad():
                z_ref_masked = visual_editor.encode(ref_frame_masked, deterministic=True)
            
            # Pass pre-computed masked latents to avoid double encoding
            # return_latent=True gives us z_out directly (FlashLips eq. 3)
            out = visual_editor(gt_frame_masked, ref_frame, z_lips, 
                               ref_mouth_mask=None, z_masked=z_gt_masked, z_ref=z_ref_masked,
                               return_latent=True)
            pred, z_pred = out.image, out.z_out
            
            losses = criterion(pred, gt_frame, z_pred, z_gt, gt_mask, lips_mask)
        else:
            # Cross-reconstruction (FlashLips approach)
            # GT frame (pre-masked) → UNet, reference provides identity (unmasked)
            # return_latent=True avoids re-encoding (use z_out directly for latent loss)
            out = visual_editor(gt_frame_masked, ref_frame, z_lips, 
                               ref_mouth_mask=None, z_masked=z_gt_masked, z_ref=z_ref,
                               return_latent=True)
            pred, z_pred = out.image, out.z_out
            
            # Compare pred vs gt_frame for mouth, pred vs ref_frame for identity
            losses = criterion.forward_cross_recon(
                pred, ref_frame, gt_frame,
                z_pred, z_ref, z_gt,
                ref_mask, gt_mask
            )
        
        return losses
    
    def get_description(self) -> str:
        if self.self_only:
            return "Self-reconstruction only (0% cross, fast, may ignore z_lips)"
        elif self.cross_only:
            return "Cross-reconstruction only (100% cross, may be unstable)"
        else:
            pct = self.actual_ratio * 100
            return f"Ratio-based: {pct:.0f}% cross-recon (cycle: {self.cross_count}/{self.cycle_length} batches)"


def create_strategy(strategy_name: str, **kwargs) -> TrainingStrategy:
    """
    Factory function to create training strategy by name.
    
    Args:
        strategy_name: One of "self_only", "alternate", "both", "ratio"
        **kwargs: Additional arguments (e.g., ratio=0.3 for RatioStrategy)
    
    Returns:
        TrainingStrategy instance
    
    Examples:
        >>> strategy = create_strategy("self_only")        # RatioStrategy(ratio=0.0) → 0% cross
        >>> strategy = create_strategy("alternate")        # RatioStrategy(ratio=0.5) → 50% cross (balanced)
        >>> strategy = create_strategy("ratio", ratio=0.3) # RatioStrategy(ratio=0.3) → 30% cross
        >>> strategy = create_strategy("ratio", ratio=0.7) # RatioStrategy(ratio=0.7) → 70% cross
        >>> strategy = create_strategy("both")             # BothPerBatchStrategy() → blends both per batch
    """
    # Map friendly names to implementations
    if strategy_name == "self_only":
        strategy = RatioStrategy(ratio=0.0)  # 0% cross-recon
    elif strategy_name == "alternate":
        strategy = RatioStrategy(ratio=0.5)  # 50% cross-recon (balanced)
    elif strategy_name == "ratio":
        ratio = kwargs.get('ratio', 0.5)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"ratio must be in [0.0, 1.0] for percentage-based strategy, got {ratio}")
        strategy = RatioStrategy(ratio=ratio)
    elif strategy_name == "both":
        strategy = BothPerBatchStrategy()
    else:
        raise ValueError(
            f"Unknown strategy: {strategy_name}. "
            f"Choose from: self_only, alternate, ratio, both"
        )
    
    logger.info(f"Training strategy: {strategy.get_description()}")
    
    return strategy
