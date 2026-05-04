"""
FlashLips Lips Encoder — MediaPipe blendshape edition.

Architecture (paper-aligned, D1/D3/D4 + blendshape upgrade):
    Path 1 (Expression): pre-extracted MediaPipe blendshapes (52-D) → trainable MLP → M-dim (z_main_lips)
    Path 2 (Details):    mouth crop → trainable CNN → M-dim residual (z_add_lips)
    Output: z_lips = z_main_lips + z_add_lips = M-dim (sum, paper §3.1.1)

Why MediaPipe over any neural backbone:
    The 52 ARKit blendshape coefficients (jawOpen, mouthPucker, mouthFunnel, …) are the
    output of a fitted 3D face model — they are geometry-only, identity-invariant,
    pose-invariant, and scale-invariant by construction.  This is the closest practical
    approximation to the EmoPortraits expression encoder cited in FlashLips §3.1.1.
    Neural backbones (even mouth-crop-only ResNet-18) inevitably encode texture,
    colour, and lighting alongside geometry.

    Blendshapes are pre-extracted at data-prep time via extract_blendshapes.py and
    stored as `landmarks/blendshapes.npy` (N_frames, 52).

Note on distillation:
    This is the training-time encoder.  After Stage 1 converges, a compact ResNet-34
    head is distilled to predict z_lips directly from an RGB face crop so that
    blendshapes are no longer needed at inference.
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

    Takes a cropped mouth region and outputs a residual vector (z_add_lips)
    in the same M-dimensional space as the blendshape MLP output.
    Summed with z_main from blendshape_mlp to form z_lips.

    Architecture: 4-block conv (stride-2) → GlobalAvgPool → Linear → M-dim
    """

    def __init__(self, out_dim: int = 32, base_channels: int = 32):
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
    Lips Encoder: blendshape MLP + mouth-crop CNN residual.

    Path 1 (z_main): blendshapes (B, 52) → trainable MLP → (B, M)
    Path 2 (z_add):  mouth crop  (B, 3, H, W) → trainable CNN → (B, M)
    Output:          z_lips = z_main + z_add (sum, FlashLips §3.1.1)

    Both paths output the same M-dimensional space; z_add is a residual
    correction.  No frozen neural backbone — blendshapes are pre-extracted
    geometry coefficients, not pixel features.

    Args:
        z_main_dim: Blendshape MLP output dim (= M, default 32)
        z_add_dim:  Mouth CNN output dim (must equal z_main_dim, default 32)
        blendshape_dim: Input blendshape dimension (default 52, MediaPipe)
        blendshape_hidden_dim: MLP hidden dimension (default 128)
        mouth_crop_size: Size mouth crop is resized to (default 64)

    Example::

        >>> enc = FlashLipsEncoder()
        >>> blendshapes = torch.rand(4, 52)          # pre-extracted per frame
        >>> face_crops  = torch.rand(4, 3, 256, 256)
        >>> mouth_mask  = torch.zeros(4, 1, 256, 256)
        >>> mouth_mask[:, :, 160:220, 80:176] = 1.0
        >>> z_lips = enc(blendshapes, face_crops, mouth_mask)
        >>> z_lips.shape
        torch.Size([4, 32])
    """

    def __init__(
        self,
        z_main_dim: int = 32,
        z_add_dim: int = 32,
        blendshape_dim: int = 52,
        blendshape_hidden_dim: int = 128,
        mouth_crop_size: int = 64,
    ):
        super().__init__()

        if z_main_dim != z_add_dim:
            raise ValueError(
                f"z_main_dim ({z_main_dim}) must equal z_add_dim ({z_add_dim}): "
                "z_lips = z_main + z_add (sum per FlashLips §3.1.1, not concat)"
            )

        self.z_main_dim = z_main_dim
        self.z_add_dim = z_add_dim
        self.z_dim = z_main_dim  # M-dimensional output
        self.blendshape_dim = blendshape_dim
        self.blendshape_hidden_dim = blendshape_hidden_dim
        self.mouth_crop_size = mouth_crop_size

        # --- Path 1: Trainable MLP on pre-extracted blendshapes ---
        # 52 geometry coefficients → hidden → M
        # No frozen backbone — all parameters trainable.
        self.blendshape_mlp = nn.Sequential(
            nn.Linear(blendshape_dim, blendshape_hidden_dim),
            nn.LayerNorm(blendshape_hidden_dim),
            nn.ReLU(),
            nn.Linear(blendshape_hidden_dim, z_main_dim),
            nn.LayerNorm(z_main_dim),
        )

        # --- Path 2: Trainable mouth-crop CNN (unchanged) ---
        self.mouth_cnn = MouthCropCNN(out_dim=z_add_dim, base_channels=32)

        self._init_weights()

        logger.info(
            f"FlashLipsEncoder (mediapipe blendshapes): "
            f"blendshape_mlp(52→{blendshape_hidden_dim}→{z_main_dim}) + "
            f"mouth_cnn(→{z_add_dim}), z_lips=sum={self.z_dim}D"
        )

    def _init_weights(self):
        for m in self.blendshape_mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _extract_mouth_crop(
        self,
        face_crops: torch.Tensor,
        mouth_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Crop mouth region from face image using mask bounding box.

        Args:
            face_crops: (B, 3, H, W) aligned face images in [0, 1]
            mouth_mask: (B, 1, H, W) binary mask, 1 = mouth region

        Returns:
            (B, 3, mouth_crop_size, mouth_crop_size)
        """
        B, _C, H, W = face_crops.shape
        crops = []
        for b in range(B):
            ys, xs = torch.where(mouth_mask[b, 0] > 0.5)
            if len(ys) > 0:
                y0, y1 = ys.min().item(), ys.max().item()
                x0, x1 = xs.min().item(), xs.max().item()
                py = max(1, int((y1 - y0) * 0.1))
                px = max(1, int((x1 - x0) * 0.1))
                y0 = max(0, y0 - py);  y1 = min(H - 1, y1 + py)
                x0 = max(0, x0 - px);  x1 = min(W - 1, x1 + px)
            else:
                y0, y1 = int(H * 0.5), int(H * 0.9)
                x0, x1 = int(W * 0.25), int(W * 0.75)
            crop = face_crops[b:b+1, :, y0:y1+1, x0:x1+1]
            crop = F.interpolate(
                crop,
                size=(self.mouth_crop_size, self.mouth_crop_size),
                mode='bilinear', align_corners=False,
            )
            crops.append(crop)
        return torch.cat(crops, dim=0)

    def forward(
        self,
        blendshapes: torch.Tensor,
        face_crops: torch.Tensor,
        mouth_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute z_lips from pre-extracted blendshapes + mouth crop.

        Args:
            blendshapes: (B, 52) MediaPipe ARKit blendshape coefficients,
                         pre-loaded from blendshapes.npy by the dataset.
            face_crops:  (B, 3, H, W) aligned face images in [0, 1] range.
                         Used only for the mouth-crop CNN residual path.
            mouth_mask:  (B, 1, H, W) binary mask marking the mouth region.
                         If None, a default bottom-centre region is used.

        Returns:
            z_lips: (B, M) lip-pose vector (M = z_main_dim = z_add_dim)
        """
        B = blendshapes.shape[0]
        device = blendshapes.device

        # --- Path 1: blendshape MLP ---
        z_main = self.blendshape_mlp(blendshapes)  # (B, M)

        # --- Path 2: mouth-crop CNN residual ---
        if mouth_mask is None:
            H, W = face_crops.shape[2], face_crops.shape[3]
            mouth_mask = torch.zeros(B, 1, H, W, device=device)
            mouth_mask[:, :, int(H*0.55):int(H*0.95), int(W*0.25):int(W*0.75)] = 1.0

        mouth_crops = self._extract_mouth_crop(face_crops, mouth_mask)
        z_add = self.mouth_cnn(mouth_crops)  # (B, M)

        # Sum: z_add is a residual correction in the same M-dim space (§3.1.1)
        return z_main + z_add  # (B, M)

    def get_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_param_summary(self) -> Dict[str, int]:
        trainable = self.get_trainable_params()
        total = self.get_total_params()
        return {
            "trainable": trainable,
            "frozen": total - trainable,
            "total": total,
            "breakdown": {
                "blendshape_mlp": sum(p.numel() for p in self.blendshape_mlp.parameters()),
                "mouth_cnn":      sum(p.numel() for p in self.mouth_cnn.parameters()),
            },
        }


def create_flashlips_encoder(
    z_main_dim: int = 32,
    z_add_dim: int = 32,
    blendshape_dim: int = 52,
    blendshape_hidden_dim: int = 128,
    device: Optional[torch.device] = None,
) -> "FlashLipsEncoder":
    """Factory: create a FlashLipsEncoder and move it to device."""
    encoder = FlashLipsEncoder(
        z_main_dim=z_main_dim,
        z_add_dim=z_add_dim,
        blendshape_dim=blendshape_dim,
        blendshape_hidden_dim=blendshape_hidden_dim,
    )
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = encoder.to(device)
    s = encoder.get_param_summary()
    logger.info(
        f"FlashLipsEncoder on {device}: {s['trainable']:,} trainable / {s['total']:,} total params"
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
            "backbone": "mediapipe_blendshapes_52",
            "z_main_dim": model.z_main_dim,
            "z_add_dim": model.z_add_dim,
            "blendshape_dim": model.blendshape_dim,
            "blendshape_hidden_dim": model.blendshape_hidden_dim,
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
        z_main_dim=model_config.get("z_main_dim", 32),
        z_add_dim=model_config.get("z_add_dim", 32),
        blendshape_dim=model_config.get("blendshape_dim", 52),
        blendshape_hidden_dim=model_config.get("blendshape_hidden_dim", 128),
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
