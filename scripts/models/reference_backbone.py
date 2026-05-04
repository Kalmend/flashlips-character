"""
Reference Backbone for Visual Editor (Stage 1).

Extracts identity features from reference frames to provide character-specific
conditioning for the Visual Editor. This lightweight CNN preserves spatial
information for better reconstruction quality.

Ticket: C1-3 (ticket_charspec_003_visual_editor.md)
"""

import logging
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class ReferenceBackbone(nn.Module):
    """
    Extracts identity features from reference frame.
    
    This is a small CNN that outputs spatial features for conditioning the
    Visual Editor. Unlike the Lips Encoder which outputs a compact vector,
    this preserves spatial structure (32x32 feature maps) to help the UNet
    reconstruct fine-grained facial details.
    
    Architecture:
        Input: (B, 3, 256, 256) RGB reference frame
        - Conv1: 256→128 (3→32 channels)
        - Conv2: 128→64  (32→64 channels)
        - Conv3: 64→32   (64→128 channels)
        - Conv4: 32→32   (128→out_channels) - preserve spatial
        Output: (B, out_channels, 32, 32) spatial identity features
    
    Each conv block: Conv2d → GroupNorm → SiLU activation
    
    Args:
        out_channels: Number of output feature channels (default: 256)
        
    Example:
        >>> backbone = ReferenceBackbone(out_channels=256)
        >>> reference = torch.randn(8, 3, 256, 256)
        >>> z_ref = backbone(reference)
        >>> z_ref.shape
        torch.Size([8, 256, 32, 32])
    """
    
    def __init__(self, out_channels: int = 256):
        super().__init__()
        
        # Validate GroupNorm divisibility
        if 32 % 8 != 0 or 64 % 16 != 0 or 128 % 32 != 0 or out_channels % 32 != 0:
            raise ValueError(
                f"GroupNorm requires channels divisible by num_groups. "
                f"out_channels={out_channels} must be divisible by 32"
            )
        
        self.out_channels = out_channels
        
        # Lightweight encoder that downsamples 256→32
        self.encoder = nn.Sequential(
            # 256 → 128
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            
            # 128 → 64
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(16, 64),
            nn.SiLU(),
            
            # 64 → 32
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(32, 128),
            nn.SiLU(),
            
            # 32 → 32 (preserve spatial resolution)
            nn.Conv2d(128, out_channels, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(32, out_channels),
            nn.SiLU(),
        )
        
        # Initialize weights
        self._init_weights()
        
        logger.info(
            f"ReferenceBackbone initialized: out_channels={out_channels}, "
            f"params={self.get_param_count():,}"
        )
    
    def _init_weights(self) -> None:
        """
        Initialize conv layers with Kaiming initialization.
        
        Uses fan_out mode suitable for ReLU/SiLU activations.
        """
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, reference: torch.Tensor) -> torch.Tensor:
        """
        Extract spatial identity features from reference frame.
        
        Args:
            reference: (B, 3, 256, 256) reference face image.
                Expected to be RGB in [0, 1] or [-1, 1] range.
        
        Returns:
            z_ref: (B, out_channels, 32, 32) spatial identity features
        """
        return self.encoder(reference)
    
    def get_param_count(self) -> int:
        """
        Return total number of parameters.
        
        Returns:
            Total parameter count
        """
        return sum(p.numel() for p in self.parameters())
