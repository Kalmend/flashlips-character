"""
Small UNet for latent space editing in Visual Editor (Stage 1).

Lightweight UNet that operates in SDXL VAE latent space (32x32 resolution)
to predict residual corrections for lip-sync. Uses skip connections for
preserving spatial details.

Ticket: C1-3 (ticket_charspec_003_visual_editor.md)
"""

import logging
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class ResBlock(nn.Module):
    """
    Residual block with GroupNorm and SiLU activation.
    
    Used in both encoder and decoder paths of the UNet.
    
    Args:
        in_channels: Input channels
        out_channels: Output channels
    """
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(min(32, out_channels), out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(min(32, out_channels), out_channels)
        
        # Skip connection (1x1 conv if channels differ)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with residual connection.
        
        Args:
            x: Input tensor (B, C_in, H, W)
            
        Returns:
            Output tensor (B, C_out, H, W)
        """
        h = self.conv1(x)
        h = self.norm1(h)
        h = F.silu(h)
        
        h = self.conv2(h)
        h = self.norm2(h)
        
        return F.silu(h + self.skip(x))


class SmallUNet(nn.Module):
    """
    Lightweight UNet for latent space editing.
    
    Operates on concatenated conditioning (FlashLips-aligned):
        - z_masked: SDXL VAE latent of masked target (4 channels)
        - z_ref_adapted: Projected reference latent (16 channels, FlashLips)
        - z_lips: Spatially expanded lip pose (32 channels, FlashLips)
    
    Predicts a residual Δz to add to z_masked for reconstruction.
    
    Architecture:
        - Encoder: 3 downsample blocks with residual connections
        - Middle: 1 residual block at bottleneck
        - Decoder: 3 upsample blocks with skip connections
        - Output: Conv to match SDXL VAE latent channels (4)
    
    Args:
        in_channels: Input channels (default: 4+16+32=52, matches FlashLips paper)
        out_channels: Output channels, should match VAE latent (default: 4)
        base_channels: Base number of feature channels (default: 128)
        channel_mults: Channel multipliers for each level (default: (1, 2, 4))
    
    Example:
        >>> unet = SmallUNet(in_channels=52, out_channels=4)
        >>> conditioning = torch.randn(2, 52, 32, 32)
        >>> delta_z = unet(conditioning)
        >>> delta_z.shape
        torch.Size([2, 4, 32, 32])
    """
    
    def __init__(
        self,
        in_channels: int = 52,  # 4 + 16 + 32 = 52 (FlashLips paper Section A.3)
        out_channels: int = 4,  # Match VAE latent channels
        base_channels: int = 128,
        channel_mults: Tuple[int, ...] = (1, 2, 4),
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.channel_mults = channel_mults
        
        # Validate GroupNorm divisibility
        # ResBlock uses min(32, out_channels) for num_groups
        for mult in channel_mults:
            channels = base_channels * mult
            num_groups = min(32, channels)
            if channels % num_groups != 0:
                raise ValueError(
                    f"Channel count {channels} must be divisible by num_groups {num_groups}. "
                    f"Adjust base_channels or channel_mults."
                )
        
        # Encoder blocks (downsample)
        self.enc_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        
        ch_in = in_channels
        for mult in channel_mults:
            ch_out = base_channels * mult
            self.enc_blocks.append(ResBlock(ch_in, ch_out))
            self.downs.append(
                nn.Conv2d(ch_out, ch_out, kernel_size=3, stride=2, padding=1)
            )
            ch_in = ch_out
        
        # Middle block (no spatial change)
        self.mid = ResBlock(ch_in, ch_in)
        
        # Decoder blocks (upsample)
        self.dec_blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        
        for mult in reversed(channel_mults):
            ch_out = base_channels * mult
            # Upsample
            self.ups.append(
                nn.ConvTranspose2d(ch_in, ch_out, kernel_size=4, stride=2, padding=1)
            )
            # Residual block (processes upsampled + skip, so input is ch_out * 2)
            self.dec_blocks.append(ResBlock(ch_out * 2, ch_out))
            ch_in = ch_out
        
        # Output projection
        self.out_conv = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)
        
        # Initialize output layer to small values (residual should start near zero)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)
        
        logger.info(
            f"SmallUNet initialized: in={in_channels}, out={out_channels}, "
            f"base={base_channels}, mults={channel_mults}, params={self.get_param_count():,}"
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict residual correction for latent space.
        
        Args:
            x: (B, in_channels, 32, 32) concatenated conditioning
                [z_masked, z_ref_adapted, z_lips_spatial] (FlashLips-aligned)
        
        Returns:
            delta_z: (B, out_channels, 32, 32) residual for VAE latent
        """
        # Encoder path with skip connections
        skips: List[torch.Tensor] = []
        for enc_block, down in zip(self.enc_blocks, self.downs):
            x = enc_block(x)
            skips.append(x)
            x = down(x)
        
        # Middle block
        x = self.mid(x)
        
        # Decoder path with skip connections
        for up, dec_block, skip in zip(self.ups, self.dec_blocks, reversed(skips)):
            x = up(x)
            # Concatenate with skip connection
            x = torch.cat([x, skip], dim=1)
            x = dec_block(x)
        
        # Output projection
        delta_z = self.out_conv(x)
        
        return delta_z
    
    def get_param_count(self) -> int:
        """
        Return total number of parameters.
        
        Returns:
            Total parameter count
        """
        return sum(p.numel() for p in self.parameters())
    
    def get_architecture_summary(self) -> str:
        """
        Return string summary of architecture.
        
        Returns:
            Multi-line string describing architecture
        """
        summary = [
            f"SmallUNet Architecture:",
            f"  Input: {self.in_channels} channels",
            f"  Output: {self.out_channels} channels",
            f"  Base channels: {self.base_channels}",
            f"  Channel multipliers: {self.channel_mults}",
            f"  Encoder blocks: {len(self.enc_blocks)}",
            f"  Decoder blocks: {len(self.dec_blocks)}",
            f"  Total parameters: {self.get_param_count():,}",
        ]
        return "\n".join(summary)
