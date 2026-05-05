"""
FlashLips UNet for Stage 1 Visual Editor.

Implements the exact UNet architecture from FlashLips paper Table A.1.
This is a deeper, wider network compared to our lightweight SmallUNet,
designed to match FlashLips' quality and throughput characteristics.

Architecture (from FlashLips paper Appendix A.1):
    - Input Conv: 52 → 384 channels
    - Down Block 1: 4×ResNet2D + 1×ResNet2D (AvgPool), 384→384
    - Down Block 2: 4×ResNet2D + 1×ResNet2D (AvgPool), 384→512
    - Down Block 3: 4×ResNet2D (no downsample), 512→640
    - Mid Block: 2×ResNet2D, 640→640
    - Up Block 1: 5×ResNet2D + 1×ResNet2D (Upsample), 1280→640
    - Up Block 2: 5×ResNet2D + 1×ResNet2D (Upsample), 1152→512
    - Up Block 3: 5×ResNet2D (no upsample), 896→384
    - Output: GN(32) + SiLU + Conv, 384→4

Total: ~31 ResNet2D blocks (vs 5 in SmallUNet)

Ticket: C1-3 (ticket_charspec_003_visual_editor.md)
"""

import logging
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

logger = logging.getLogger(__name__)


class ResNet2DBlock(nn.Module):
    """
    ResNet2D block from FlashLips paper.
    
    Architecture:
        GroupNorm(32 groups) → SiLU → Conv2d(3×3)
        → GroupNorm(32 groups) → SiLU → Conv2d(3×3)
        + skip connection (1×1 conv if channels differ)
    
    Args:
        in_channels: Input channels
        out_channels: Output channels
        num_groups: Number of groups for GroupNorm (default: 32)
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_groups: int = 32,
    ):
        super().__init__()
        
        # First conv path
        self.norm1 = nn.GroupNorm(num_groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        
        # Second conv path
        self.norm2 = nn.GroupNorm(num_groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        
        # Skip connection (1×1 conv if channels differ)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1)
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
        # First conv
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        
        # Second conv
        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)
        
        # Add skip connection
        return h + self.skip(x)


class FlashLipsUNet(nn.Module):
    """
    FlashLips UNet for latent space editing (exact architecture from paper).
    
    Operates on concatenated conditioning:
        - z_masked: SDXL VAE latent of masked target (4 channels)
        - z_ref_adapted: Projected reference latent (16 channels)
        - z_lips_spatial: Spatially expanded lip pose (32 channels)
    
    Total input: 52 channels (4 + 16 + 32), matches FlashLips paper Section A.3.
    
    Architecture matches Table A.1 exactly:
        - Much deeper than SmallUNet (31 ResNet2D blocks vs 5)
        - Wider channels (384/512/640 vs 128/256/512)
        - AvgPool downsampling (vs stride-2 conv)
        - Resize+Conv upsampling (vs transpose conv)
    
    This design achieves FlashLips' reported throughput while maintaining
    identity preservation and confining edits to the mouth region.
    
    Args:
        in_channels: Input channels (default: 52, FlashLips Table A.1)
        out_channels: Output channels (default: 4, SDXL VAE latent)
        num_groups: GroupNorm groups (default: 32, FlashLips spec)
    
    Example:
        >>> unet = FlashLipsUNet(in_channels=52, out_channels=4)
        >>> conditioning = torch.randn(2, 52, 32, 32)
        >>> delta_z = unet(conditioning)
        >>> delta_z.shape
        torch.Size([2, 4, 32, 32])
    """
    
    def __init__(
        self,
        in_channels: int = 52,
        out_channels: int = 4,
        num_groups: int = 32,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_groups = num_groups
        self.use_gradient_checkpointing = use_gradient_checkpointing
        
        # Input projection: 52 → 384
        self.input_conv = nn.Conv2d(in_channels, 384, kernel_size=3, stride=1, padding=1)
        
        # Down Block 1: 4×ResNet2D + 1×ResNet2D (with AvgPool)
        # Channels: 384 → 384
        self.down1_blocks = nn.ModuleList([
            ResNet2DBlock(384, 384, num_groups) for _ in range(4)
        ])
        self.down1_res_downsample = ResNet2DBlock(384, 384, num_groups)
        self.down1_pool = nn.AvgPool2d(kernel_size=2, stride=2)
        
        # Down Block 2: 4×ResNet2D + 1×ResNet2D (with AvgPool)
        # Channels: 384 → 512
        self.down2_blocks = nn.ModuleList([
            ResNet2DBlock(384, 512, num_groups),  # First block changes channels
            ResNet2DBlock(512, 512, num_groups),
            ResNet2DBlock(512, 512, num_groups),
            ResNet2DBlock(512, 512, num_groups),
        ])
        self.down2_res_downsample = ResNet2DBlock(512, 512, num_groups)
        self.down2_pool = nn.AvgPool2d(kernel_size=2, stride=2)
        
        # Down Block 3: 4×ResNet2D (no downsampling)
        # Channels: 512 → 640
        self.down3_blocks = nn.ModuleList([
            ResNet2DBlock(512, 640, num_groups),  # First block changes channels
            ResNet2DBlock(640, 640, num_groups),
            ResNet2DBlock(640, 640, num_groups),
            ResNet2DBlock(640, 640, num_groups),
        ])
        
        # Mid Block: 2×ResNet2D
        # Channels: 640 → 640
        self.mid_blocks = nn.ModuleList([
            ResNet2DBlock(640, 640, num_groups),
            ResNet2DBlock(640, 640, num_groups),
        ])
        
        # Up Block 1: 5×ResNet2D + 1×ResNet2D (with Upsample)
        # Channels: 1280 (640 + 640 skip) → 640
        self.up1_blocks = nn.ModuleList([
            ResNet2DBlock(1280, 640, num_groups),  # First block takes concat
            ResNet2DBlock(640, 640, num_groups),
            ResNet2DBlock(640, 640, num_groups),
            ResNet2DBlock(640, 640, num_groups),
            ResNet2DBlock(640, 640, num_groups),
        ])
        self.up1_res_upsample = ResNet2DBlock(640, 640, num_groups)
        # Upsample: resize + conv (FlashLips uses this vs transpose conv)
        self.up1_upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(640, 640, kernel_size=3, stride=1, padding=1),
        )
        
        # Up Block 2: 5×ResNet2D + 1×ResNet2D (with Upsample)
        # Channels: 1152 (640 + 512 skip) → 512
        self.up2_blocks = nn.ModuleList([
            ResNet2DBlock(1152, 512, num_groups),  # First block takes concat
            ResNet2DBlock(512, 512, num_groups),
            ResNet2DBlock(512, 512, num_groups),
            ResNet2DBlock(512, 512, num_groups),
            ResNet2DBlock(512, 512, num_groups),
        ])
        self.up2_res_upsample = ResNet2DBlock(512, 512, num_groups)
        self.up2_upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
        )
        
        # Up Block 3: 5×ResNet2D (no upsampling)
        # Channels: 896 (512 + 384 skip) → 384
        self.up3_blocks = nn.ModuleList([
            ResNet2DBlock(896, 384, num_groups),  # First block takes concat
            ResNet2DBlock(384, 384, num_groups),
            ResNet2DBlock(384, 384, num_groups),
            ResNet2DBlock(384, 384, num_groups),
            ResNet2DBlock(384, 384, num_groups),
        ])
        
        # Output projection: GN(32) + SiLU + Conv, 384 → 4
        self.output_norm = nn.GroupNorm(num_groups, 384)
        self.output_conv = nn.Conv2d(384, out_channels, kernel_size=3, stride=1, padding=1)
        
        # Initialize output layer to small values (residual should start near zero)
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)
        
        logger.info(
            f"FlashLipsUNet initialized: in={in_channels}, out={out_channels}, "
            f"params={self.get_param_count():,} (~{self.get_param_count() / 1e6:.1f}M)"
            + (", gradient_checkpointing=ON" if use_gradient_checkpointing else "")
        )
    
    def _run_block(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Run a ResNet2D block, optionally with gradient checkpointing."""
        if self.use_gradient_checkpointing and x.requires_grad:
            return grad_checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict residual correction for latent space.
        
        Args:
            x: (B, 52, 32, 32) concatenated conditioning
                [z_masked, z_ref_adapted, z_lips_spatial]
        
        Returns:
            delta_z: (B, 4, 32, 32) residual for VAE latent
        """
        # Input projection
        x = self.input_conv(x)  # (B, 384, 32, 32)
        
        # Down Block 1: 4×ResNet2D + 1×ResNet2D + AvgPool
        for block in self.down1_blocks:
            x = self._run_block(block, x)  # (B, 384, 32, 32)
        skip1 = x  # Save for skip connection
        x = self._run_block(self.down1_res_downsample, x)
        x = self.down1_pool(x)  # (B, 384, 16, 16)
        
        # Down Block 2: 4×ResNet2D + 1×ResNet2D + AvgPool
        for block in self.down2_blocks:
            x = self._run_block(block, x)  # (B, 512, 16, 16)
        skip2 = x  # Save for skip connection
        x = self._run_block(self.down2_res_downsample, x)
        x = self.down2_pool(x)  # (B, 512, 8, 8)
        
        # Down Block 3: 4×ResNet2D (no downsampling)
        for block in self.down3_blocks:
            x = self._run_block(block, x)  # (B, 640, 8, 8)
        skip3 = x  # Save for skip connection
        
        # Mid Block: 2×ResNet2D
        for block in self.mid_blocks:
            x = self._run_block(block, x)  # (B, 640, 8, 8)
        
        # Up Block 1: concat skip3 → 5×ResNet2D + 1×ResNet2D + Upsample
        x = torch.cat([x, skip3], dim=1)  # (B, 1280, 8, 8)
        for block in self.up1_blocks:
            x = self._run_block(block, x)  # (B, 640, 8, 8)
        x = self._run_block(self.up1_res_upsample, x)
        x = self.up1_upsample(x)  # (B, 640, 16, 16)
        
        # Up Block 2: concat skip2 → 5×ResNet2D + 1×ResNet2D + Upsample
        x = torch.cat([x, skip2], dim=1)  # (B, 1152, 16, 16)
        for block in self.up2_blocks:
            x = self._run_block(block, x)  # (B, 512, 16, 16)
        x = self._run_block(self.up2_res_upsample, x)
        x = self.up2_upsample(x)  # (B, 512, 32, 32)
        
        # Up Block 3: concat skip1 → 5×ResNet2D (no upsampling)
        x = torch.cat([x, skip1], dim=1)  # (B, 896, 32, 32)
        for block in self.up3_blocks:
            x = self._run_block(block, x)  # (B, 384, 32, 32)
        
        # Output projection: GN + SiLU + Conv
        x = self.output_norm(x)
        x = F.silu(x)
        delta_z = self.output_conv(x)  # (B, 4, 32, 32)
        
        return delta_z
    
    def get_param_count(self) -> int:
        """Return total parameter count."""
        return sum(p.numel() for p in self.parameters())
    
    def get_trainable_param_count(self) -> int:
        """Return trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
