"""
Training strategy for Stage 1 (Visual Editor + Lips Encoder).

Self-reconstruction (paper §3.1.1 + Appendix A.1):
    z_lips is extracted from blendshapes + mouth crop, then the visual editor
    reconstructs the masked frame. Loss compares against the original unmasked
    frame. ColorJitter is applied to the GT before extracting z_lips to break
    any z_lips→colour association.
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
        z_gt: Optional[torch.Tensor] = None,
        z_gt_masked: Optional[torch.Tensor] = None,
        z_ref: Optional[torch.Tensor] = None,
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
            z_gt: Pre-computed VAE latent of gt_frame (B, 4, 32, 32). When provided
                  the frozen VAE encode call is skipped (saves ~100 ms/batch).
            z_gt_masked: Pre-computed VAE latent of gt_frame_masked. Same shape.
            z_ref: Pre-computed VAE latent of ref_frame. Same shape.

        Returns:
            Dictionary of losses (must include 'total')
        """
        pass
    
    @abstractmethod
    def get_description(self) -> str:
        """Return human-readable description of this strategy."""
        pass


class SelfReconStrategy(TrainingStrategy):
    """
    Self-reconstruction training (paper §3.1.1 + Appendix A.1).

    Each batch: extract z_lips from blendshapes + mouth crop, reconstruct the
    masked frame with the visual editor, compare to the original frame.
    ColorJitter applied to GT before lips encoder breaks z_lips→colour coupling.
    """
    
    def __init__(self):
        super().__init__()
        self.color_jitter = create_color_jitter_transform()
        if self.color_jitter is not None:
            logger.info(
                f"ColorJitter enabled: brightness={VISUAL_EDITOR_CONFIG.COLOR_JITTER_BRIGHTNESS}, "
                f"contrast={VISUAL_EDITOR_CONFIG.COLOR_JITTER_CONTRAST}, "
                f"saturation={VISUAL_EDITOR_CONFIG.COLOR_JITTER_SATURATION}, "
                f"hue={VISUAL_EDITOR_CONFIG.COLOR_JITTER_HUE}, "
                f"p={VISUAL_EDITOR_CONFIG.COLOR_JITTER_PROBABILITY}"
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
        z_gt: Optional[torch.Tensor] = None,
        z_gt_masked: Optional[torch.Tensor] = None,
        z_ref: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # ColorJitter applied to GT before extracting z_lips (FlashLips Appendix A.1):
        # breaks any z_lips→colour association. Loss compares against ORIGINAL gt_frame.
        gt_for_lips = apply_color_jitter(
            gt_frame, self.color_jitter, VISUAL_EDITOR_CONFIG.COLOR_JITTER_PROBABILITY
        )

        if blendshapes is None:
            blendshapes = torch.zeros(gt_frame.shape[0], 52, device=device, dtype=gt_frame.dtype)

        z_lips = lips_encoder(blendshapes, gt_for_lips, gt_mask)

        # Use pre-computed latents when available (eliminates 3 frozen VAE encodes).
        # Fall back to on-the-fly encoding when running without precompute_latents.
        with torch.no_grad():
            if z_gt is None:
                z_gt = visual_editor.encode(gt_frame, deterministic=True)
            if z_ref is None:
                z_ref = visual_editor.encode(ref_frame, deterministic=True)
            if z_gt_masked is None:
                z_gt_masked = visual_editor.encode(gt_frame_masked, deterministic=True)

        # Paper §3.1.1: reference is used unmasked.
        out = visual_editor(
            gt_frame_masked, ref_frame, z_lips,
            ref_mouth_mask=None, z_masked=z_gt_masked, z_ref=z_ref,
            return_latent=True,
        )
        pred, z_pred = out.image, out.z_out

        return criterion(pred, gt_frame, z_pred, z_gt, gt_mask, lips_mask)

    def get_description(self) -> str:
        return "Self-reconstruction (paper §3.1.1)"


def create_strategy(strategy_name: str = "self_only", **kwargs) -> TrainingStrategy:
    """
    Create a training strategy by name.

    Only "self_only" is supported (paper §3.1.1 self-reconstruction).
    """
    if strategy_name != "self_only":
        raise ValueError(
            f"Unknown strategy: {strategy_name!r}. Only 'self_only' is supported."
        )
    strategy = SelfReconStrategy()
    logger.info(f"Training strategy: {strategy.get_description()}")
    return strategy
