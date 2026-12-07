"""
Audio-to-Lips Predictor (Stage 2) with flow matching.

Predicts z_lips from audio features using temporal convolutional networks (TCN)
and flow matching for smooth, temporally coherent predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Generator

from .audio_encoder import TimeStepLayerNorm
from .config import AUDIO_PREDICTOR_CONFIG, FLASHLIPS_ENCODER_CONFIG


class TemporalConvBlock(nn.Module):
    """
    Single temporal convolution block with dilation.
    
    Causal: the convolutions are padded on the left only and the normalisation is
    per time step, so an output frame depends on no later input frame.
    """
    
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1
    ):
        """
        Initialize temporal conv block.
        
        Args:
            channels: Number of input/output channels
            kernel_size: Convolution kernel size
            dilation: Dilation factor for receptive field expansion
            dropout: Dropout probability
        """
        super().__init__()
        
        # Causal padding: only pad on the left (past)
        self.padding = (kernel_size - 1) * dilation
        
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size,
            padding=self.padding, dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size,
            padding=self.padding, dilation=dilation
        )
        
        self.norm1 = TimeStepLayerNorm(channels)
        self.norm2 = TimeStepLayerNorm(channels)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with residual connection.
        
        Args:
            x: (B, C, T) input features
            
        Returns:
            output: (B, C, T) with same temporal dimension
        """
        # Causal: remove future padding
        h = self.conv1(x)[:, :, :x.shape[2]]
        h = self.norm1(h)
        h = F.gelu(h)
        h = self.dropout(h)
        
        h = self.conv2(h)[:, :, :x.shape[2]]
        h = self.norm2(h)
        h = F.gelu(h)
        h = self.dropout(h)
        
        return x + h  # Residual connection


class AudioToLipsPredictor(nn.Module):
    """
    Stage 2: Predict z_lips from audio features using flow matching.
    
    Uses Temporal Convolutional Network (TCN) with exponentially increasing
    dilation for large receptive field (~1 second context).
    
    Flow matching enables smooth, temporally coherent predictions by learning
    to transform noise into target z_lips through a continuous flow.
    """
    
    def __init__(
        self,
        audio_dim: int = AUDIO_PREDICTOR_CONFIG.AUDIO_CNN_OUT_DIM,
        z_lips_dim: int = FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM,
        hidden_dim: int = AUDIO_PREDICTOR_CONFIG.HIDDEN_DIM,
        n_layers: int = AUDIO_PREDICTOR_CONFIG.N_LAYERS,
        kernel_size: int = AUDIO_PREDICTOR_CONFIG.KERNEL_SIZE,
        dropout: float = AUDIO_PREDICTOR_CONFIG.DROPOUT
    ):
        """
        Initialize Audio-to-Lips predictor.
        
        Args:
            audio_dim: Input audio feature dimension
            z_lips_dim: Output z_lips dimension (should match LipsEncoder)
            hidden_dim: Hidden layer dimension for TCN
            n_layers: Number of TCN layers
            kernel_size: Kernel size for temporal convolutions
            dropout: Dropout probability
        """
        super().__init__()
        
        # Input projection
        self.input_proj = nn.Linear(audio_dim, hidden_dim)
        
        # Time embedding for flow matching
        self.time_embed = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # TCN layers with exponential dilation
        self.tcn_layers = nn.ModuleList([
            TemporalConvBlock(
                hidden_dim,
                kernel_size,
                dilation=2**i,
                dropout=dropout
            )
            for i in range(n_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, z_lips_dim)
        
        self.hidden_dim = hidden_dim
        self.z_lips_dim = z_lips_dim
        
    def forward(
        self,
        audio_features: torch.Tensor,
        z_t: torch.Tensor,
        t: torch.Tensor
    ) -> torch.Tensor:
        """
        Flow matching forward pass: predict velocity at time t.
        
        During training, this predicts the velocity field v(z_t, t, audio)
        that transforms noise into target z_lips.
        
        Args:
            audio_features: (B, T, audio_dim) compressed audio features
            z_t: (B, T, z_lips_dim) noisy lip pose at time t
            t: (B,) or (B, T) time values in [0, 1]
            
        Returns:
            v: (B, T, z_lips_dim) predicted velocity
        """
        B, T, _ = audio_features.shape
        
        # Project audio features
        h = self.input_proj(audio_features)  # (B, T, hidden_dim)
        
        # Add time embedding
        if t.dim() == 1:
            t = t.unsqueeze(1).expand(B, T)
        t_embed = self.time_embed(t.unsqueeze(-1))  # (B, T, hidden_dim)
        h = h + t_embed
        
        # Add current z_t as conditioning
        # Handle dimension mismatch between z_lips_dim and hidden_dim
        if self.z_lips_dim < self.hidden_dim:
            # Pad with zeros (most common case: 64 → 256)
            z_proj = F.pad(z_t, (0, self.hidden_dim - self.z_lips_dim))
        elif self.z_lips_dim > self.hidden_dim:
            # Truncate if z_lips_dim is larger (unusual config)
            import logging
            logging.warning(
                f"z_lips_dim ({self.z_lips_dim}) > hidden_dim ({self.hidden_dim}). "
                f"Truncating z_t. Consider adjusting config for optimal performance."
            )
            z_proj = z_t[..., :self.hidden_dim]
        else:
            # Dimensions match exactly
            z_proj = z_t
        h = h + z_proj
        
        # TCN layers (need B, C, T format)
        h = h.transpose(1, 2)
        for layer in self.tcn_layers:
            h = layer(h)
        h = h.transpose(1, 2)
        
        # Output velocity
        v = self.output_proj(h)  # (B, T, z_lips_dim)
        
        return v
    
    @torch.no_grad()
    def sample(
        self,
        audio_features: torch.Tensor,
        n_steps: int = AUDIO_PREDICTOR_CONFIG.N_INFERENCE_STEPS,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """
        Sample z_lips using flow matching (inference).
        
        Performs Euler integration from noise to clean z_lips prediction.
        
        Args:
            audio_features: (B, T, audio_dim) compressed audio features
            n_steps: Number of ODE integration steps
            generator: Optional torch.Generator for reproducible sampling
            
        Returns:
            z_lips: (B, T, z_lips_dim) predicted lip poses
        """
        B, T, _ = audio_features.shape
        device = audio_features.device
        
        # Start from Gaussian noise (with optional generator for determinism)
        z = torch.randn(B, T, self.z_lips_dim, device=device, generator=generator)
        
        # Euler integration
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t = torch.full((B,), i / n_steps, device=device)
            v = self.forward(audio_features, z, t)
            z = z + v * dt
            
        return z


class AudioPipeline(nn.Module):
    """
    Complete audio → z_lips pipeline for Stage 2.
    
    Combines:
    1. AudioEncoder: waveform → compressed audio features
    2. AudioToLipsPredictor: audio features → z_lips (via flow matching)
    """
    
    def __init__(
        self,
        audio_encoder: nn.Module,
        z_lips_dim: int = FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM,
        audio_dim: int = AUDIO_PREDICTOR_CONFIG.AUDIO_CNN_OUT_DIM,
        hidden_dim: int = AUDIO_PREDICTOR_CONFIG.HIDDEN_DIM,
        n_layers: int = AUDIO_PREDICTOR_CONFIG.N_LAYERS,
        kernel_size: int = AUDIO_PREDICTOR_CONFIG.KERNEL_SIZE,
        dropout: float = AUDIO_PREDICTOR_CONFIG.DROPOUT
    ):
        """
        Initialize complete audio pipeline.
        
        Args:
            audio_encoder: Pre-initialized AudioEncoder module
            z_lips_dim: Output z_lips dimension
            audio_dim: Audio encoder output dimension
            hidden_dim: Predictor hidden dimension
            n_layers: Number of TCN layers
            kernel_size: TCN kernel size
            dropout: Dropout probability
        """
        super().__init__()
        
        self.audio_encoder = audio_encoder
        self.predictor = AudioToLipsPredictor(
            audio_dim=audio_dim,
            z_lips_dim=z_lips_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            kernel_size=kernel_size,
            dropout=dropout
        )
        
        self.z_lips_dim = z_lips_dim
        
    def forward(
        self,
        waveform: torch.Tensor,
        z_lips_gt: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None
    ) -> tuple:
        """
        Training forward pass (with ground truth for flow matching).
        
        Args:
            waveform: (B, num_samples) audio at 16kHz
            z_lips_gt: (B, T, z_lips_dim) ground truth from Lips Encoder
            t: (B,) time values for flow matching
            
        Returns:
            If training (z_lips_gt and t provided):
                (v_pred, v_target): Predicted and target velocity
            If inference:
                z_lips: (B, T, z_lips_dim) predicted lip poses
        """
        # Encode audio
        audio_features = self.audio_encoder(waveform)
        
        # Flow matching training
        if z_lips_gt is not None and t is not None:
            # Ensure temporal dimensions match
            T_audio = audio_features.shape[1]
            T_gt = z_lips_gt.shape[1]
            
            if T_audio != T_gt:
                # Temporal mismatch should only occur due to rounding in frame calculations
                frame_diff = abs(T_audio - T_gt)
                assert frame_diff <= 2, \
                    f"Temporal mismatch too large: T_audio={T_audio}, T_gt={T_gt}, diff={frame_diff}. " \
                    f"This indicates a bug in audio/frame alignment, not rounding error."
                
                # Interpolate z_lips_gt to match audio features
                z_lips_gt = F.interpolate(
                    z_lips_gt.transpose(1, 2),
                    size=T_audio,
                    mode='linear',
                    align_corners=False
                ).transpose(1, 2)
            
            # Interpolate: z_t = (1-t) * noise + t * z_lips_gt
            noise = torch.randn_like(z_lips_gt)
            t_expanded = t.view(-1, 1, 1)
            z_t = (1 - t_expanded) * noise + t_expanded * z_lips_gt
            
            # Predict velocity
            v_pred = self.predictor(audio_features, z_t, t)
            
            # Target velocity: z_lips_gt - noise
            v_target = z_lips_gt - noise
            
            return v_pred, v_target
        else:
            # Inference: sample from flow
            return self.predictor.sample(audio_features)
    
    @torch.no_grad()
    def inference(self, waveform: torch.Tensor, n_steps: int = 10,
                  generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """
        Inference: audio → z_lips.
        
        Args:
            waveform: (B, num_samples) audio waveform
            n_steps: Number of flow matching integration steps
            generator: Optional torch.Generator for reproducible sampling
            
        Returns:
            z_lips: (B, T, z_lips_dim) predicted lip poses
        """
        audio_features = self.audio_encoder(waveform)
        z_lips = self.predictor.sample(audio_features, n_steps=n_steps, generator=generator)
        return z_lips
