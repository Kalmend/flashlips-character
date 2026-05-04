"""
FlashLips-aligned Lips Encoder for character-specific lip-sync system.

This module implements the LipsEncoder architecture from the FlashLips paper:
- Frozen expression backbone (VGGFace2 InceptionResNet) + MLP → 8D z_main_lips
- Trainable mouth-crop CNN → 4D z_add_lips  
- Output: z_lips = concat(z_main_lips, z_add_lips) = 12D

The frozen backbone uses VGGFace2-pretrained InceptionResnetV1 which provides
better facial expression features than ImageNet models. The mouth-crop CNN
adds fine-grained residual details.

Reference: FlashLips paper Section 3.1.1, Figure 4
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .checkpoint_types import LipsEncoderCheckpoint
from .config import FLASHLIPS_ENCODER_CONFIG

logger = logging.getLogger(__name__)


class MouthCropCNN(nn.Module):
    """
    Lightweight CNN for extracting fine-grained mouth features from mouth crops.
    
    Takes a cropped mouth region and outputs a small residual vector (z_add_lips).
    This captures details that the frozen expression encoder might miss.
    
    Architecture: Lightweight conv layers → Global average pool → Linear → 4D
    """
    
    def __init__(self, out_dim: int = 4, base_channels: int = 32):
        super().__init__()
        
        self.out_dim = out_dim
        
        # Lightweight conv backbone for mouth crops
        # Input: (B, 3, H, W) where H, W are mouth crop dimensions
        self.conv_layers = nn.Sequential(
            # Block 1: 3 → 32
            nn.Conv2d(3, base_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            
            # Block 2: 32 → 64
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            
            # Block 3: 64 → 128
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            
            # Block 4: 128 → 128
            nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            
            # Global average pooling
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        
        # Final projection to z_add_lips dimension
        self.fc = nn.Linear(base_channels * 4, out_dim)
        
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights for stable training."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, mouth_crops: torch.Tensor) -> torch.Tensor:
        """
        Extract residual lip features from mouth crops.
        
        Args:
            mouth_crops: (B, 3, H, W) cropped mouth regions
            
        Returns:
            z_add_lips: (B, out_dim) residual lip features
        """
        features = self.conv_layers(mouth_crops)
        z_add = self.fc(features)
        return z_add


class FlashLipsEncoder(nn.Module):
    """
    FlashLips-aligned Lips Encoder with dual-path architecture.
    
    Architecture (from FlashLips paper Figure 4):
        Path 1 (Expression): Face → Frozen VGGFace2 InceptionResNet → MLP → 8D (z_main_lips)
        Path 2 (Details): Mouth crop → Trainable CNN → 4D (z_add_lips)
        Output: z_lips = concat(z_main_lips, z_add_lips) = 12D
    
    The frozen backbone uses facenet-pytorch InceptionResnetV1 pretrained on VGGFace2,
    which provides better facial expression features than ImageNet models. This is
    a practical middle-ground vs EmoPortraits which requires complex Google Drive setup.
    
    Args:
        z_main_dim: Output dimension for main expression path (default: 8)
        z_add_dim: Output dimension for residual detail path (default: 4)
        expression_hidden_dim: Hidden dimension in expression MLP (default: 128)
        freeze_expression: Whether to freeze expression backbone (default: True)
        mouth_crop_size: Size to resize mouth crops to (default: 64)
    
    Example:
        >>> encoder = FlashLipsEncoder()
        >>> face_crops = torch.randn(8, 3, 256, 256)
        >>> mouth_mask = torch.zeros(8, 1, 256, 256)
        >>> mouth_mask[:, :, 160:240, 80:176] = 1.0  # Example mouth region
        >>> z_lips = encoder(face_crops, mouth_mask)
        >>> z_lips.shape
        torch.Size([8, 12])
    """
    
    def __init__(
        self,
        z_main_dim: int = 8,
        z_add_dim: int = 4,
        expression_hidden_dim: int = 128,
        freeze_expression: bool = True,
        mouth_crop_size: int = 64,
    ):
        super().__init__()
        
        self.z_main_dim = z_main_dim
        self.z_add_dim = z_add_dim
        self.z_dim = z_main_dim + z_add_dim  # Total z_lips dimension (12D)
        self.expression_hidden_dim = expression_hidden_dim
        self.freeze_expression = freeze_expression
        self.mouth_crop_size = mouth_crop_size
        
        # --- Path 1: Frozen expression backbone + trainable MLP ---
        # Load VGGFace2-pretrained InceptionResnetV1 from facenet-pytorch
        # Output: 512D face embeddings (better than ImageNet ResNet for faces)
        try:
            from facenet_pytorch import InceptionResnetV1
        except ImportError:
            raise ImportError(
                "facenet-pytorch is required for FlashLipsEncoder. "
                "Install with: pip install facenet-pytorch"
            )
        
        # Load pretrained model - outputs 512D embeddings
        self.expression_backbone = InceptionResnetV1(pretrained='vggface2')
        logger.info("Loaded VGGFace2-pretrained InceptionResnetV1 for expression encoding")
        
        # Freeze expression backbone if requested (FlashLips uses frozen)
        if freeze_expression:
            for param in self.expression_backbone.parameters():
                param.requires_grad = False
            # Keep in eval mode to prevent BatchNorm issues with batch_size=1
            self.expression_backbone.eval()
            logger.info("Expression backbone (VGGFace2 InceptionResnetV1) frozen + eval mode")
        
        # Trainable MLP: 512 → 128 → 8 (matches FlashLips Figure 4 architecture)
        inception_output_dim = 512  # InceptionResnetV1 embedding dimension
        self.expression_mlp = nn.Sequential(
            nn.Linear(inception_output_dim, expression_hidden_dim),
            nn.LayerNorm(expression_hidden_dim),
            nn.ReLU(),
            nn.Linear(expression_hidden_dim, z_main_dim),
            nn.LayerNorm(z_main_dim),
        )
        
        # --- Path 2: Trainable mouth-crop CNN ---
        self.mouth_cnn = MouthCropCNN(out_dim=z_add_dim, base_channels=32)
        
        # Initialize MLP weights
        self._init_mlp_weights()
        
        logger.info(
            f"FlashLipsEncoder initialized: z_main={z_main_dim}D, z_add={z_add_dim}D, "
            f"total z_lips={self.z_dim}D, freeze_expression={freeze_expression}"
        )
    
    def _init_mlp_weights(self):
        """Initialize MLP head weights."""
        for module in self.expression_mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def train(self, mode: bool = True):
        """
        Override train() to keep frozen expression_backbone in eval mode.
        
        BatchNorm in training mode requires batch_size > 1 to compute statistics.
        Since expression_backbone is frozen, we always keep it in eval mode to
        avoid errors with small batch sizes (e.g., last batch of epoch).
        """
        super().train(mode)
        if self.freeze_expression:
            self.expression_backbone.eval()
        return self
    
    def _extract_mouth_crop(
        self, 
        face_crops: torch.Tensor, 
        mouth_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Extract mouth region from face crops using the mask.
        
        Uses the mask bounding box to crop the mouth region, then resizes
        to a fixed size for the mouth CNN.
        
        Args:
            face_crops: (B, 3, H, W) face images
            mouth_mask: (B, 1, H, W) mouth region mask (1 = mouth)
            
        Returns:
            mouth_crops: (B, 3, mouth_crop_size, mouth_crop_size)
        """
        B, C, H, W = face_crops.shape
        device = face_crops.device
        
        # Find bounding box of mouth region for each sample
        # For efficiency, we use a fixed crop region based on typical mouth position
        # This is reasonable because faces are already aligned/cropped
        
        # Fallback: Use bottom-center region as mouth area (works for aligned faces)
        # Mouth is typically in bottom 40% of face, center 50% horizontally
        mouth_crops_list = []
        
        for b in range(B):
            mask = mouth_mask[b, 0]  # (H, W)
            
            # Find bounding box of mask
            nonzero_y, nonzero_x = torch.where(mask > 0.5)
            
            if len(nonzero_y) > 0:
                # Use mask bounding box
                y_min, y_max = nonzero_y.min().item(), nonzero_y.max().item()
                x_min, x_max = nonzero_x.min().item(), nonzero_x.max().item()
                
                # Add padding (10% of bbox size)
                pad_y = max(1, int((y_max - y_min) * 0.1))
                pad_x = max(1, int((x_max - x_min) * 0.1))
                y_min = max(0, y_min - pad_y)
                y_max = min(H - 1, y_max + pad_y)
                x_min = max(0, x_min - pad_x)
                x_max = min(W - 1, x_max + pad_x)
            else:
                # Fallback: center-bottom crop (typical mouth position)
                y_min, y_max = int(H * 0.5), int(H * 0.9)
                x_min, x_max = int(W * 0.25), int(W * 0.75)
            
            # Extract and resize
            crop = face_crops[b:b+1, :, y_min:y_max+1, x_min:x_max+1]
            crop_resized = F.interpolate(
                crop, 
                size=(self.mouth_crop_size, self.mouth_crop_size),
                mode='bilinear',
                align_corners=False
            )
            mouth_crops_list.append(crop_resized)
        
        return torch.cat(mouth_crops_list, dim=0)  # (B, 3, crop_size, crop_size)
    
    def forward(
        self, 
        face_crops: torch.Tensor,
        mouth_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Extract z_lips representation using dual-path architecture.
        
        Args:
            face_crops: (B, 3, H, W) aligned face images, [0, 1] range
            mouth_mask: (B, 1, H, W) mouth region mask (1 = mouth)
                If None, uses center-bottom crop as fallback.
        
        Returns:
            z_lips: (B, z_dim) lip pose representation (12D by default)
                Concatenation of z_main_lips (8D) + z_add_lips (4D)
        """
        B = face_crops.shape[0]
        device = face_crops.device
        
        # --- Path 1: Expression features from full face ---
        # Frozen backbone + trainable MLP
        with torch.no_grad() if self.freeze_expression else torch.enable_grad():
            expression_features = self.expression_backbone(face_crops)  # (B, 2048)
        
        z_main_lips = self.expression_mlp(expression_features)  # (B, 8)
        
        # --- Path 2: Fine details from mouth crop ---
        # Create default mask if not provided
        if mouth_mask is None:
            H, W = face_crops.shape[2], face_crops.shape[3]
            mouth_mask = torch.zeros(B, 1, H, W, device=device)
            # Default mouth region: bottom 40%, center 50%
            y_start, y_end = int(H * 0.55), int(H * 0.95)
            x_start, x_end = int(W * 0.25), int(W * 0.75)
            mouth_mask[:, :, y_start:y_end, x_start:x_end] = 1.0
        
        mouth_crops = self._extract_mouth_crop(face_crops, mouth_mask)  # (B, 3, 64, 64)
        z_add_lips = self.mouth_cnn(mouth_crops)  # (B, 4)
        
        # --- Combine ---
        z_lips = torch.cat([z_main_lips, z_add_lips], dim=1)  # (B, 12)
        
        return z_lips
    
    def get_trainable_params(self) -> int:
        """Return number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_params(self) -> int:
        """Return total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def get_param_summary(self) -> Dict[str, int]:
        """Return detailed parameter count summary."""
        trainable = self.get_trainable_params()
        total = self.get_total_params()
        
        # Breakdown by component
        backbone_params = sum(p.numel() for p in self.expression_backbone.parameters())
        mlp_params = sum(p.numel() for p in self.expression_mlp.parameters())
        mouth_params = sum(p.numel() for p in self.mouth_cnn.parameters())
        
        return {
            "trainable": trainable,
            "frozen": total - trainable,
            "total": total,
            "breakdown": {
                "expression_backbone": backbone_params,
                "expression_mlp": mlp_params,
                "mouth_cnn": mouth_params,
            }
        }


# Convenience function to create encoder with standard FlashLips config
def create_flashlips_encoder(
    z_main_dim: int = 8,
    z_add_dim: int = 4,
    freeze_expression: bool = True,
    device: Optional[torch.device] = None,
) -> FlashLipsEncoder:
    """
    Factory function to create FlashLips-aligned encoder.
    
    Args:
        z_main_dim: Expression path output dim (default: 8)
        z_add_dim: Mouth crop path output dim (default: 4)
        freeze_expression: Freeze expression backbone (default: True)
        device: Device to place model on
        
    Returns:
        Configured FlashLipsEncoder
    """
    encoder = FlashLipsEncoder(
        z_main_dim=z_main_dim,
        z_add_dim=z_add_dim,
        freeze_expression=freeze_expression,
    )
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    encoder = encoder.to(device)
    
    param_summary = encoder.get_param_summary()
    logger.info(
        f"Created FlashLipsEncoder on {device}: "
        f"{param_summary['trainable']:,} trainable / {param_summary['total']:,} total params"
    )
    
    return encoder


def save_flashlips_encoder(
    model: FlashLipsEncoder,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    checkpoint_dir: Path,
    filename: str = "flashlips_encoder_checkpoint.pt",
    extra_state: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save FlashLipsEncoder checkpoint."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = checkpoint_dir / filename
    
    checkpoint = {
        "checkpoint_version": 1,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "model_config": {
            "z_main_dim": model.z_main_dim,
            "z_add_dim": model.z_add_dim,
            "expression_hidden_dim": model.expression_hidden_dim,
            "freeze_expression": model.freeze_expression,
            "mouth_crop_size": model.mouth_crop_size,
        },
    }
    
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    
    if extra_state is not None:
        checkpoint["extra_state"] = extra_state
    
    torch.save(checkpoint, checkpoint_path)
    logger.info(f"Saved FlashLipsEncoder checkpoint to {checkpoint_path}")
    
    return checkpoint_path


def load_flashlips_encoder(
    checkpoint_path: Path,
    device: Optional[torch.device] = None,
    load_optimizer: bool = True,
) -> LipsEncoderCheckpoint:
    """Load FlashLipsEncoder checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Loading FlashLipsEncoder checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    model_config = checkpoint.get("model_config", {})
    
    model = FlashLipsEncoder(
        z_main_dim=model_config.get("z_main_dim", 8),
        z_add_dim=model_config.get("z_add_dim", 4),
        expression_hidden_dim=model_config.get("expression_hidden_dim", 128),
        freeze_expression=model_config.get("freeze_expression", True),
        mouth_crop_size=model_config.get("mouth_crop_size", 64),
    )
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    
    logger.info(f"Loaded FlashLipsEncoder from epoch {checkpoint.get('epoch', 'unknown')}")
    
    optimizer_state = checkpoint.get("optimizer_state_dict") if load_optimizer else None
    
    return LipsEncoderCheckpoint(
        model=model,
        optimizer_state=optimizer_state,
        metadata=checkpoint,
    )
