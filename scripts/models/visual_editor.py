"""
Visual Editor (Stage 1) for character-specific lip-sync system.

The Visual Editor reconstructs lip-synced faces by combining:
1. A masked target frame (mouth region hidden)
2. A reference frame (provides identity)
3. A lip pose vector z_lips (provides mouth shape)

Uses SDXL VAE (frozen) for latent space representation and a trainable
UNet for editing latents.

Architecture (FlashLips-aligned):
    - SDXL VAE Encoder (frozen): Both target_masked AND reference → latent space
    - Reference Projection (trainable): VAE reference latent → adapted features (4→16 channels)
    - z_lips Tiling (no params): M-dim vector replicated spatially per paper §3.1.1
    - UNet (trainable): Concatenated conditioning → residual (52 channels → 4)
    - SDXL VAE Decoder (frozen): Edited latent → output image

The UNet predicts a residual Δz that is added to the masked latent:
    z_out = z_masked + Δz

This matches FlashLips' approach of using the same VAE encoder for both target
and reference, with a small trainable projection for the reference latent.
Total input: 4 (masked) + 16 (ref) + 32 (lips) = 52 channels (FlashLips paper Section A.3).

Ticket: C1-3 (ticket_charspec_003_visual_editor.md)
"""

import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple, Union

import torch
import torch.nn as nn
from diffusers import AutoencoderKL

from ..data.config import CONFIG as PIPELINE_CONFIG
from .checkpoint_types import VisualEditorCheckpoint
from .config import VISUAL_EDITOR_CONFIG, get_z_lips_dim
from .editor_mask import CHECKPOINT_KIND_KEY, LANDMARK_EDITOR_MASK, EditorMask
from .flashlips_unet import FlashLipsUNet
from .small_unet import SmallUNet

logger = logging.getLogger(__name__)


class VisualEditorOutput(NamedTuple):
    """Output from VisualEditor.forward() during training.
    
    Attributes (S: the editor's input_size):
        image: Decoded reconstructed image (B, 3, S, S) in [0, 1]
        z_out: Predicted output latent (B, 4, S/8, S/8) - before decoding
               This is ẑsrc = zmasked + ẑtarget per FlashLips eq. 3
    """
    image: torch.Tensor
    z_out: torch.Tensor


class VisualEditor(nn.Module):
    """
    Stage 1: Visual Editor for lip-sync reconstruction.
    
    Given a masked face, reference, and lip pose, reconstructs the full face
    with the correct mouth shape. This model is trained jointly with the
    Lips Encoder to learn meaningful z_lips representations.
    
    Architecture (FlashLips-aligned):
        - SDXL VAE Encoder (frozen): target_masked → z_masked (4 channels)
        - SDXL VAE Encoder (frozen): reference → z_ref (4 channels)  
        - Reference Projection (trainable): z_ref → z_ref_adapted (16 channels, FlashLips)
        - z_lips Tiling (no params): z_lips replicated to (M, Hℓ, Wℓ) per paper §3.1.1
        - Small UNet (trainable): [z_masked, z_ref_adapted, z_lips_tiled] → Δz (52ch input)
        - SDXL VAE Decoder (frozen): (z_masked + Δz) → output_image
    
    The UNet predicts a residual Δz that is added to the masked latent:
        z_out = z_masked + Δz
    
    This matches FlashLips' design: both target and reference are encoded through
    the SAME VAE, ensuring latent space compatibility. The reference projection
    is small (4→16 channels) as described in their paper (Section A.3: 52 total channels).
    
    Args:
        z_lips_dim: Dimension of lip pose vector (default: VISUAL_EDITOR_CONFIG.Z_LIPS_SPATIAL_CHANNELS)
        vae_model_id: HuggingFace model ID for VAE (default: stabilityai/sdxl-vae)
        freeze_vae: Whether to freeze VAE parameters (default: True)
        vae: Optional preloaded VAE instance to reuse (default: None)
        ref_proj_channels: Output channels for reference projection (default: 16, FlashLips)
        unet_base_channels: Base channels for UNet (default: 128)
        unet_channel_mults: Channel multipliers for UNet (default: (1, 2, 4))
        editor_mask: The input mask the editor is trained with and takes (editor_mask.py);
            the frame's landmark mask by default. Saved in its checkpoints.
        input_size: the side S in pixels of the crops it takes (the character's crop,
            data/crop.py): a multiple of VAE_DOWNSAMPLING; the latents are input_size //
            VAE_DOWNSAMPLING on a side. Saved in its checkpoints.

    Example:
        >>> editor = VisualEditor()  # Uses FlashLips defaults (M=32 z_lips)
        >>> target_masked = torch.randn(2, 3, 256, 256)
        >>> reference = torch.randn(2, 3, 256, 256)
        >>> z_lips = torch.randn(2, 32)  # 32D (M=Z_LIPS_DIM)
        >>> reconstructed = editor(target_masked, reference, z_lips)
        >>> reconstructed.shape
        torch.Size([2, 3, 256, 256])
    """
    
    def __init__(
        self,
        z_lips_dim: Optional[int] = None,  # None = use get_z_lips_dim()
        vae_model_id: str = VISUAL_EDITOR_CONFIG.VAE_MODEL_ID,
        freeze_vae: bool = True,
        vae: Optional[AutoencoderKL] = None,
        ref_proj_channels: int = VISUAL_EDITOR_CONFIG.REF_PROJ_CHANNELS,
        unet_base_channels: int = 128,
        unet_channel_mults: Tuple[int, ...] = (1, 2, 4),
        use_gradient_checkpointing: bool = False,
        editor_mask: EditorMask = LANDMARK_EDITOR_MASK,
        input_size: int = PIPELINE_CONFIG.DEFAULT_FACE_SIZE,
    ):
        super().__init__()
        if input_size <= 0 or input_size % VISUAL_EDITOR_CONFIG.VAE_DOWNSAMPLING:
            raise ValueError(f"The editor's input size must be a positive multiple of "
                             f"{VISUAL_EDITOR_CONFIG.VAE_DOWNSAMPLING}, got {input_size}")
        self.input_size = int(input_size)

        # Use config-based z_lips_dim if not specified
        if z_lips_dim is None:
            z_lips_dim = get_z_lips_dim()
        
        self.z_lips_dim = z_lips_dim
        self.vae_model_id = vae_model_id
        self.freeze_vae = freeze_vae
        self.ref_proj_channels = ref_proj_channels
        self.unet_base_channels = unet_base_channels
        self.unet_channel_mults = unet_channel_mults
        self.use_gradient_checkpointing = use_gradient_checkpointing
        if not isinstance(editor_mask, EditorMask):
            raise TypeError(f"editor_mask must be an EditorMask, got {type(editor_mask).__name__}")
        self.editor_mask = editor_mask

        # Load SDXL VAE (auto-downloads from HuggingFace) unless provided
        if vae is None:
            logger.info(f"Loading SDXL VAE from {vae_model_id}...")
            self.vae = AutoencoderKL.from_pretrained(vae_model_id)
        else:
            self.vae = vae
            logger.info("Using provided SDXL VAE instance")
        
        if freeze_vae:
            self.vae.requires_grad_(False)
            logger.info("SDXL VAE frozen (not trainable)")
        
        # Get VAE latent configuration
        vae_latent_channels = self.vae.config.latent_channels
        
        # FlashLips-style reference projection (small trainable network)
        # Projects VAE-encoded reference from 4 channels to ref_proj_channels
        # Small projection as in FlashLips paper (Section A.3: 52 total channels)
        self.ref_proj = nn.Sequential(
            nn.Conv2d(vae_latent_channels, ref_proj_channels, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, ref_proj_channels), ref_proj_channels),
            nn.SiLU(),
            nn.Conv2d(ref_proj_channels, ref_proj_channels, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, ref_proj_channels), ref_proj_channels),
            nn.SiLU(),
        )
        
        # z_lips is tiled spatially — paper §3.1.1: "expanded spatially by replication"
        # No learned projection: every spatial position sees the same M-dim vector.
        # With M=z_lips_dim=32: 4 (z_masked) + 16 (z̄_ref) + 32 (z_lips tiled) = 52 channels ✓

        # UNet for latent editing
        # Input channels: z_masked + z_ref_adapted + z_lips_tiled
        # FlashLips paper: 4 + 16 + 32 = 52 channels ✓
        unet_in_channels = (
            vae_latent_channels + ref_proj_channels + z_lips_dim
        )
        
        # Use FlashLips UNet (31 ResNet2D blocks) or lightweight SmallUNet (5 blocks)
        if VISUAL_EDITOR_CONFIG.USE_FLASHLIPS_UNET:
            self.unet = FlashLipsUNet(
                in_channels=unet_in_channels,
                out_channels=vae_latent_channels,
                use_gradient_checkpointing=use_gradient_checkpointing,
            )
            unet_type = "FlashLipsUNet (31 ResNet2D blocks)"
        else:
            self.unet = SmallUNet(
                in_channels=unet_in_channels,
                out_channels=vae_latent_channels,
                base_channels=unet_base_channels,
                channel_mults=unet_channel_mults,
            )
            unet_type = "SmallUNet (5 ResBlocks)"
        
        # Cache VAE scaling factor
        self.vae_scaling_factor = self.vae.config.scaling_factor
        
        logger.info(
            f"VisualEditor initialized (paper-aligned §3.1.1): z_lips_dim={z_lips_dim} tiled, "
            f"VAE latent={vae_latent_channels}ch, ref_proj={ref_proj_channels}ch, "
            f"UNet={unet_type}, input={unet_in_channels}ch (4+16+{z_lips_dim}=52), "
            f"trainable params={self.get_trainable_params():,}"
        )
    
    def encode(self, images: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """
        Encode images to VAE latent space.
        
        Args:
            images: (B, 3, S, S) RGB images in [0, 1] range
            deterministic: If True, use mean instead of sampling (default: False)
        
        Returns:
            latents: (B, 4, S/8, S/8) VAE latent representation
        
        Note:
            When freeze_vae=True, the VAE parameters don't get gradients,
            but gradients still flow through the latents for downstream losses.
            This is correct - we freeze VAE weights but still need gradients
            through the latent representation for training the UNet.
        """
        # Normalize to [-1, 1] for SDXL VAE
        images_normalized = images.float() * 2.0 - 1.0
        
        # SDXL VAE is numerically sensitive in FP16; force FP32 for encode/decode.
        autocast_ctx = (
            torch.autocast("cuda", enabled=False)
            if images_normalized.is_cuda
            else nullcontext()
        )
        with autocast_ctx:
            # Encode - VAE params are frozen via requires_grad=False, not no_grad()
            latent_dist = self.vae.encode(images_normalized).latent_dist
            
            # Use mean for deterministic encoding, sample for training
            if deterministic:
                latents = latent_dist.mean
            else:
                latents = latent_dist.sample()
            
            # Scale latents
            latents = latents * self.vae_scaling_factor
        
        return latents
    
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Decode VAE latents to images.
        
        Args:
            latents: (B, 4, S/8, S/8) VAE latent representation
        
        Returns:
            images: (B, 3, S, S) RGB images in [0, 1] range
        
        Note:
            When freeze_vae=True, VAE parameters don't receive gradients,
            but gradients still flow through the output images. This is
            essential for training - reconstruction losses must backprop
            through the decoded image to the UNet that produced the latents.
        """
        # Unscale latents
        latents_unscaled = latents.float() / self.vae_scaling_factor
        
        # SDXL VAE is numerically sensitive in FP16; force FP32 for encode/decode.
        autocast_ctx = (
            torch.autocast("cuda", enabled=False)
            if latents_unscaled.is_cuda
            else nullcontext()
        )
        with autocast_ctx:
            # Decode - VAE params are frozen via requires_grad=False, not no_grad()
            images = self.vae.decode(latents_unscaled).sample
        
        # Denormalize from [-1, 1] to [0, 1]
        images = (images + 1.0) / 2.0
        
        return images.clamp(0.0, 1.0)
    
    def forward(
        self,
        target_masked: torch.Tensor,
        reference: torch.Tensor,
        z_lips: torch.Tensor,
        ref_mouth_mask: Optional[torch.Tensor] = None,
        z_masked: Optional[torch.Tensor] = None,
        z_ref: Optional[torch.Tensor] = None,
        return_latent: bool = False,
    ) -> Union[torch.Tensor, VisualEditorOutput]:
        """
        Reconstruct face with lip-sync.
        
        Args:
            target_masked: (B, 3, S, S) target face with mouth masked.
                RGB images in [0, 1] range. Masked region should be zeroed or blurred.
            reference: (B, 3, S, S) reference face (same identity).
                RGB images in [0, 1] range.
            z_lips: (B, z_lips_dim) lip pose representation.
                Output from Lips Encoder during training, or Audio Predictor at inference.
            ref_mouth_mask: (B, 1, S, S) mouth mask for reference. If provided, reference will be masked
                before extracting identity features to enforce disentanglement.
                1 = mouth region to mask out. If None, reference is used as-is.
            z_masked: Optional pre-computed latent for target_masked. If None, will encode target_masked.
            z_ref: Optional pre-computed latent for reference. If provided, ref_mouth_mask is ignored.
            return_latent: If True, return VisualEditorOutput(image, z_out). If False, return image only.
        
        Returns:
            If return_latent=True: VisualEditorOutput(image, z_out) where z_out is the predicted latent
                before decoding (ẑsrc = zmasked + ẑtarget per FlashLips eq. 3)
            If return_latent=False: (B, 3, S, S) reconstructed face with lip-sync.
        """
        # Input validation: the crops of the size the editor was built for
        size = self.input_size
        if target_masked.ndim != 4 or target_masked.shape[1:] != (3, size, size):
            raise ValueError(
                f"target_masked must be (B, 3, {size}, {size}), got {target_masked.shape}"
            )
        if reference.ndim != 4 or reference.shape[1:] != (3, size, size):
            raise ValueError(
                f"reference must be (B, 3, {size}, {size}), got {reference.shape}"
            )
        if z_lips.ndim != 2 or z_lips.shape[1] != self.z_lips_dim:
            raise ValueError(
                f"z_lips must be (B, {self.z_lips_dim}), got {z_lips.shape}"
            )
        if target_masked.shape[0] != reference.shape[0] or target_masked.shape[0] != z_lips.shape[0]:
            raise ValueError(
                f"Batch sizes must match: target_masked={target_masked.shape[0]}, "
                f"reference={reference.shape[0]}, z_lips={z_lips.shape[0]}"
            )
        
        # Encode masked target to latent (or use pre-computed)
        if z_masked is None:
            z_masked = self.encode(target_masked, deterministic=True)  # (B, 4, S/8, S/8)
        
        # Encode reference through the SAME VAE encoder.
        # Paper §3.1.1 uses the reference unmasked — identity leaks in freely;
        # z_lips (not z_ref) is the sole source of mouth-shape information.
        if z_ref is None:
            if ref_mouth_mask is not None:
                reference_masked = reference * (1.0 - ref_mouth_mask)
                z_ref = self.encode(reference_masked, deterministic=True)  # (B, 4, S/8, S/8)
            else:
                z_ref = self.encode(reference, deterministic=True)  # (B, 4, S/8, S/8)
        
        # Apply small trainable projection to reference latent
        z_ref_adapted = self.ref_proj(z_ref)  # (B, ref_proj_channels, S/8, S/8)
        
        # Tile z_lips spatially — paper §3.1.1: "expanded spatially by replication"
        # Every spatial position carries the same M-dim vector (FiLM-style global condition).
        # Shape: (B, M) → (B, M, Hℓ, Wℓ) by replication, no learned parameters.
        latent_h, latent_w = z_masked.shape[-2:]
        z_lips_spatial = z_lips.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, latent_h, latent_w)

        # Concatenate all conditioning: 4 (masked) + 16 (ref) + 32 (lips) = 52 channels
        conditioning = torch.cat([z_masked, z_ref_adapted, z_lips_spatial], dim=1)
        
        # Predict residual
        delta_z = self.unet(conditioning)  # (B, 4, S/8, S/8)
        
        # Add residual to masked latent (FlashLips eq. 3: ẑsrc = zmasked + ẑtarget)
        z_out = z_masked + delta_z
        
        # Decode to image
        reconstructed = self.decode(z_out)  # (B, 3, S, S)
        
        if return_latent:
            return VisualEditorOutput(image=reconstructed, z_out=z_out)
        return reconstructed
    
    def get_trainable_params(self) -> int:
        """Return number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_params(self) -> int:
        """Return total number of parameters (including frozen)."""
        return sum(p.numel() for p in self.parameters())
    
    def get_param_summary(self) -> Dict[str, int]:
        """Return detailed parameter count summary."""
        total = self.get_total_params()
        trainable = self.get_trainable_params()
        
        # Breakdown by component
        vae_params = sum(p.numel() for p in self.vae.parameters())
        ref_proj_params = sum(p.numel() for p in self.ref_proj.parameters())
        unet_params = sum(p.numel() for p in self.unet.parameters())

        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
            "breakdown": {
                "vae": vae_params,
                "ref_proj": ref_proj_params,
                "unet": unet_params,
                # z_lips is tiled spatially (no learned params) per §3.1.1
            }
        }


# model_config's key of the editor's input size. A checkpoint without it is of an editor
# that takes 256 px crops, the only size such an editor's forward accepted
INPUT_SIZE_KEY = "input_size"
UNRECORDED_INPUT_SIZE = 256


def save_checkpoint(
    model: VisualEditor,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    checkpoint_dir: Path,
    filename: str = "visual_editor_checkpoint.pt",
    extra_state: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Save Visual Editor checkpoint.
    
    Args:
        model: VisualEditor model instance
        optimizer: Optimizer (optional)
        epoch: Current epoch number
        checkpoint_dir: Directory to save checkpoint
        filename: Checkpoint filename
        extra_state: Additional state (losses, metrics, etc.)
    
    Returns:
        Path to saved checkpoint file
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / filename
    
    # Only save trainable components (not the frozen VAE)
    checkpoint = {
        "checkpoint_version": 1,
        "epoch": epoch,
        "model_config": {
            "z_lips_dim": model.z_lips_dim,
            "vae_model_id": model.vae_model_id,
            "freeze_vae": model.freeze_vae,
            "ref_proj_channels": model.ref_proj_channels,
            "unet_base_channels": model.unet_base_channels,
            "unet_channel_mults": model.unet_channel_mults,
            CHECKPOINT_KIND_KEY: model.editor_mask.kind,
            INPUT_SIZE_KEY: model.input_size,
        },
        **model.editor_mask.checkpoint_entries(),
        "ref_proj_state": model.ref_proj.state_dict(),
        "unet_state": model.unet.state_dict(),
    }
    
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    
    if extra_state is not None:
        checkpoint["extra_state"] = extra_state
    
    torch.save(checkpoint, checkpoint_path)
    logger.info(f"Saved Visual Editor checkpoint to {checkpoint_path}")
    
    return checkpoint_path


def load_checkpoint(
    checkpoint_path: Path,
    device: Optional[torch.device] = None,
    load_optimizer: bool = True,
) -> VisualEditorCheckpoint:
    """
    Load Visual Editor checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on (default: auto-detect)
        load_optimizer: Whether to return optimizer state
    
    Returns:
        VisualEditorCheckpoint with model, optimizer_state, and metadata
    
    Example:
        >>> checkpoint = load_checkpoint("checkpoints/model.pt")
        >>> model = checkpoint.model
        >>> if checkpoint.optimizer_state:
        ...     optimizer.load_state_dict(checkpoint.optimizer_state)
    
    Security Note:
        Uses torch.load with weights_only=False. Only load trusted checkpoints.
    """
    checkpoint_path = Path(checkpoint_path)
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Loading Visual Editor checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Reconstruct model with saved config
    model_config = checkpoint.get("model_config", {})
    model = VisualEditor(
        z_lips_dim=model_config.get("z_lips_dim", 32),
        vae_model_id=model_config.get("vae_model_id", VISUAL_EDITOR_CONFIG.VAE_MODEL_ID),
        freeze_vae=model_config.get("freeze_vae", True),
        ref_proj_channels=model_config.get("ref_proj_channels", VISUAL_EDITOR_CONFIG.REF_PROJ_CHANNELS),
        unet_base_channels=model_config.get("unet_base_channels", 128),
        unet_channel_mults=tuple(model_config.get("unet_channel_mults", (1, 2, 4))),
        editor_mask=EditorMask.from_checkpoint(checkpoint),
        input_size=model_config.get(INPUT_SIZE_KEY, UNRECORDED_INPUT_SIZE),
    )
    
    # Load trainable component states
    model.ref_proj.load_state_dict(checkpoint["ref_proj_state"])
    model.unet.load_state_dict(checkpoint["unet_state"])
    
    model.to(device)
    
    logger.info(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    optimizer_state = checkpoint.get("optimizer_state_dict") if load_optimizer else None
    
    return VisualEditorCheckpoint(
        model=model,
        optimizer_state=optimizer_state,
        metadata=checkpoint,
    )


def save_visual_editor(
    model: "VisualEditor",
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    checkpoint_dir: Path,
    filename: str = "visual_editor_checkpoint.pt",
    extra_state: Optional[Dict[str, Any]] = None,
) -> Path:
    """Alias for save_checkpoint (convenience name used by LipsChange trainer)."""
    return save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=epoch,
        checkpoint_dir=checkpoint_dir,
        filename=filename,
        extra_state=extra_state,
    )


def load_visual_editor(
    checkpoint_path: Path,
    device: Optional[torch.device] = None,
) -> "VisualEditor":
    """Load a VisualEditor model from a checkpoint, returning the model directly."""
    result = load_checkpoint(checkpoint_path, device=device, load_optimizer=False)
    return result.model


def read_editor_mask(checkpoint_path: Path) -> EditorMask:
    """The input mask a visual editor checkpoint records (EditorMask.from_checkpoint),
    without building the model."""
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    return EditorMask.from_checkpoint(checkpoint)


def create_model(
    z_lips_dim: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> VisualEditor:
    """
    Factory function to create and configure a VisualEditor model.
    
    Args:
        z_lips_dim: Dimension of lip pose vector (default: from config, M=32 for FlashLips)
        device: Device to place model on (default: auto-detect)
    
    Returns:
        Configured VisualEditor model
    """
    model = VisualEditor(z_lips_dim=z_lips_dim)
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = model.to(device)
    
    param_summary = model.get_param_summary()
    logger.info(
        f"Created VisualEditor on {device}: "
        f"{param_summary['trainable']:,} trainable / {param_summary['total']:,} total params"
    )
    
    return model
