"""
Audio-to-Lips Predictor (Stage 2) with flow matching.

Predicts z_lips from audio features using temporal convolutional networks (TCN)
and flow matching for smooth, temporally coherent predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Generator

from ..data.config import PIPELINE_CONFIG
from .audio_encoder import TimeStepLayerNorm
from .config import AUDIO_PREDICTOR_CONFIG, FLASHLIPS_ENCODER_CONFIG

# The frames of one Stage 2 training chunk (AudioPredictorDataset's default chunk length)
TRAINING_CHUNK_FRAMES = int(PIPELINE_CONFIG.DEFAULT_CHUNK_DURATION_SEC * AUDIO_PREDICTOR_CONFIG.VIDEO_FPS)
# The key under which a Stage 2 checkpoint's extra_state records its training chunk length
CHUNK_FRAMES_KEY = "chunk_frames"
# Windows integrated in one batch by windowed sampling; bounds the memory of long clips
SAMPLE_WINDOW_BATCH = 512


def window_starts(n_frames: int, window: int, lookahead: int) -> torch.Tensor:
    """(n_frames,) the first frame of the window that predicts each frame.

    Frame k is predicted by the window that ends `lookahead` frames after it,
    [k + lookahead + 1 - window, k + lookahead], kept inside the clip: the first frames
    take the window at the clip's start, the last `lookahead` frames the one at its end.
    Inside a training chunk, the frame at that place sees window - lookahead - 1 frames of
    history and audio features with their look-ahead intact.
    """
    if n_frames < window:
        raise ValueError(f"A clip of {n_frames} frames is shorter than the window ({window})")
    k = torch.arange(n_frames)
    return (k + lookahead + 1 - window).clamp(0, n_frames - window)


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
    def integrate(self, audio_features: torch.Tensor, z: torch.Tensor, n_steps: int) -> torch.Tensor:
        """Euler integration of the flow from z at time 0 to time 1, over all frames of
        audio_features jointly.

        Args:
            audio_features: (B, T, audio_dim).
            z:              (B, T, z_lips_dim) the starting noise.

        Returns:
            (B, T, z_lips_dim) z_lips.
        """
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t = torch.full((z.shape[0],), i / n_steps, device=z.device)
            z = z + self.forward(audio_features, z, t) * dt
        return z

    @torch.no_grad()
    def sample(
        self,
        audio_features: torch.Tensor,
        n_steps: int = AUDIO_PREDICTOR_CONFIG.N_INFERENCE_STEPS,
        generator: Optional[torch.Generator] = None,
        window: Optional[int] = None,
        lookahead: int = AUDIO_PREDICTOR_CONFIG.LOOKAHEAD_FRAMES,
    ) -> torch.Tensor:
        """
        Sample z_lips using flow matching (inference).

        The starting noise is one draw per frame of the clip. With a window, each frame
        is integrated in the window that ends `lookahead` frames after it (window_starts),
        as long as the training chunks: the model never sees more history than it was
        trained on. The windows start from the same per-frame noise, so neighbouring
        frames move together. A clip no longer than the window is integrated in one pass.

        Args:
            audio_features: (B, T, audio_dim) compressed audio features, of the whole clip
            n_steps: Number of ODE integration steps
            generator: Optional torch.Generator for reproducible sampling
            window: Frames per window, the training chunk length; None integrates the
                whole clip in one pass
            lookahead: Frames of each window after the frame it predicts

        Returns:
            z_lips: (B, T, z_lips_dim) predicted lip poses
        """
        B, T, D = audio_features.shape
        device = audio_features.device
        noise = torch.randn(B, T, self.z_lips_dim, device=device, generator=generator)
        if window is None or T <= window:
            return self.integrate(audio_features, noise, n_steps)

        starts = window_starts(T, window, lookahead).to(device)
        n_windows = T - window + 1
        # (B, n_windows, window, C): window s holds frames s .. s + window - 1
        feature_windows = audio_features.unfold(1, window, 1).permute(0, 1, 3, 2).reshape(B * n_windows, window, D)
        noise_windows = noise.unfold(1, window, 1).permute(0, 1, 3, 2).reshape(B * n_windows, window, self.z_lips_dim)
        out = torch.cat([
            self.integrate(feature_windows[i:i + SAMPLE_WINDOW_BATCH], noise_windows[i:i + SAMPLE_WINDOW_BATCH], n_steps)
            for i in range(0, B * n_windows, SAMPLE_WINDOW_BATCH)
        ]).view(B, n_windows, window, self.z_lips_dim)
        frames = torch.arange(T, device=device)
        return out[:, starts, frames - starts]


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
        dropout: float = AUDIO_PREDICTOR_CONFIG.DROPOUT,
        window_frames: int = TRAINING_CHUNK_FRAMES,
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
            window_frames: The training chunk length, the window inference predicts in
                (AudioToLipsPredictor.sample); a checkpoint records it (CHUNK_FRAMES_KEY)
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
        self.window_frames = window_frames
        
    def forward(
        self,
        waveform: torch.Tensor,
        z_lips_gt: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> tuple:
        """
        Training forward pass (with ground truth for flow matching).
        
        Args:
            waveform: (B, num_samples) audio at 16kHz
            z_lips_gt: (B, T, z_lips_dim) ground truth from Lips Encoder
            t: (B,) time values for flow matching
            generator: CPU generator of the flow-matching noise (validation); None draws
                from torch's global one
            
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
            if generator is None:
                noise = torch.randn_like(z_lips_gt)
            else:
                noise = torch.randn(z_lips_gt.shape, generator=generator, dtype=z_lips_gt.dtype).to(z_lips_gt.device)
            t_expanded = t.view(-1, 1, 1)
            z_t = (1 - t_expanded) * noise + t_expanded * z_lips_gt
            
            # Predict velocity
            v_pred = self.predictor(audio_features, z_t, t)
            
            # Target velocity: z_lips_gt - noise
            v_target = z_lips_gt - noise
            
            return v_pred, v_target
        else:
            # Inference: sample from flow
            return self.predictor.sample(audio_features, window=self.window_frames)
    
    @torch.no_grad()
    def inference(self, waveform: torch.Tensor, n_steps: int = 10,
                  generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """
        Inference: audio → z_lips, in windows of the training chunk length
        (AudioToLipsPredictor.sample). The audio features are computed once for the clip.
        
        Args:
            waveform: (B, num_samples) audio waveform
            n_steps: Number of flow matching integration steps
            generator: Optional torch.Generator for reproducible sampling
            
        Returns:
            z_lips: (B, T, z_lips_dim) predicted lip poses
        """
        audio_features = self.audio_encoder(waveform)
        return self.predictor.sample(audio_features, n_steps=n_steps, generator=generator, window=self.window_frames)
