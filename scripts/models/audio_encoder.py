"""
Audio encoder module for Stage 2 Audio-to-Lips Predictor.

Provides mel spectrogram extraction and CNN-based audio feature encoding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from typing import Optional

from .config import AUDIO_PREDICTOR_CONFIG


class TimeStepLayerNorm(nn.Module):
    """LayerNorm over the channels of each time step of a (B, C, T) tensor.

    Unlike GroupNorm over (C, T), it never mixes time steps, so an output frame does
    not depend on the audio elsewhere in the chunk or on the chunk's length.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class MelSpectrogramEncoder(nn.Module):
    """
    Extract mel spectrogram from audio waveform.
    Runs on GPU for speed.
    
    This is a differentiable mel spectrogram extractor that can be part of
    the neural network pipeline.
    """
    
    def __init__(
        self,
        sample_rate: int = AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE,
        n_mels: int = AUDIO_PREDICTOR_CONFIG.N_MELS,
        n_fft: int = AUDIO_PREDICTOR_CONFIG.N_FFT,
        hop_length: int = AUDIO_PREDICTOR_CONFIG.HOP_LENGTH,
        normalize: bool = True
    ):
        """
        Initialize mel spectrogram encoder.
        
        Args:
            sample_rate: Audio sample rate (16kHz default)
            n_mels: Number of mel frequency bins (80 default)
            n_fft: FFT size (1024 default)
            hop_length: Hop length in samples (160 = 10ms at 16kHz)
            normalize: Whether to normalize output to ~[-1, 1]
        """
        super().__init__()
        
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length,
            normalized=True
        )
        
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.normalize = normalize
        
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract mel spectrogram from waveform.
        
        Args:
            waveform: (B, num_samples) audio waveform at sample_rate
            
        Returns:
            mel: (B, T, n_mels) mel spectrogram features
        """
        # Compute mel spectrogram
        mel = self.mel_transform(waveform)  # (B, n_mels, T)
        
        # Convert to dB scale
        mel = torchaudio.functional.amplitude_to_DB(
            mel, multiplier=10, amin=1e-10, db_multiplier=1
        )
        
        # Normalize to [-1, 1] using config values
        if self.normalize:
            mel_min_db = AUDIO_PREDICTOR_CONFIG.MEL_MIN_DB
            mel_max_db = AUDIO_PREDICTOR_CONFIG.MEL_MAX_DB
            mel = (mel - mel_min_db) / (mel_max_db - mel_min_db) * 2 - 1
            
        # Transpose to (B, T, n_mels)
        mel = mel.transpose(1, 2)
        
        return mel
    
    def get_num_frames(self, num_samples: int) -> int:
        """
        Calculate number of mel frames for given audio samples.
        
        This matches the actual number of frames produced by MelSpectrogram.
        Formula: (num_samples + pad - n_fft) // hop_length + 1
        where pad = n_fft // 2 on each side (center=True by default)
        
        Args:
            num_samples: Number of audio samples
            
        Returns:
            Number of mel spectrogram frames (0 if audio too short)
        """
        if num_samples < self.mel_transform.n_fft:
            return 0
        # MelSpectrogram uses center=True by default, adding n_fft//2 padding on each side
        padded_samples = num_samples + self.mel_transform.n_fft
        return (padded_samples - self.mel_transform.n_fft) // self.hop_length + 1


class AudioCNNEncoder(nn.Module):
    """
    1D CNN to compress mel spectrogram features.
    Aligns audio features to video frame rate.
    
    Input: (B, T, n_mels) mel spectrogram at 100 Hz
    Output: (B, T//4, out_dim) compressed features at 25 Hz (video rate)

    The normalisation is per time step; the symmetric convolutions see a few
    mel frames ahead (AUDIO_PREDICTOR_CONFIG.LOOKAHEAD_FRAMES).
    """
    
    def __init__(
        self,
        n_mels: int = AUDIO_PREDICTOR_CONFIG.N_MELS,
        hidden_dim: int = AUDIO_PREDICTOR_CONFIG.AUDIO_CNN_HIDDEN_DIM,
        out_dim: int = AUDIO_PREDICTOR_CONFIG.AUDIO_CNN_OUT_DIM,
        audio_fps: int = AUDIO_PREDICTOR_CONFIG.AUDIO_FPS,
        video_fps: int = AUDIO_PREDICTOR_CONFIG.VIDEO_FPS
    ):
        """
        Initialize CNN encoder.
        
        Args:
            n_mels: Number of mel frequency bins (input channels)
            hidden_dim: Hidden layer dimension
            out_dim: Output dimension
            audio_fps: Audio feature rate (Hz)
            video_fps: Target video frame rate (Hz)
        """
        super().__init__()
        
        # Temporal downsampling factor (100 Hz -> 25 Hz = 4x)
        self.downsample_factor = audio_fps // video_fps
        assert audio_fps % video_fps == 0, f"audio_fps ({audio_fps}) must be divisible by video_fps ({video_fps})"
        
        # 1D CNN layers
        self.conv_layers = nn.Sequential(
            # (B, n_mels, T) → (B, 128, T)
            nn.Conv1d(n_mels, 128, kernel_size=3, padding=1),
            TimeStepLayerNorm(128),
            nn.GELU(),
            
            # Downsample by 2: (B, 128, T) → (B, 128, T/2)
            nn.Conv1d(128, 128, kernel_size=4, stride=2, padding=1),
            TimeStepLayerNorm(128),
            nn.GELU(),
            
            # (B, 128, T/2) → (B, hidden_dim, T/2)
            nn.Conv1d(128, hidden_dim, kernel_size=3, padding=1),
            TimeStepLayerNorm(hidden_dim),
            nn.GELU(),
            
            # Downsample by 2: (B, hidden_dim, T/2) → (B, out_dim, T/4)
            nn.Conv1d(hidden_dim, out_dim, kernel_size=4, stride=2, padding=1),
            TimeStepLayerNorm(out_dim),
            nn.GELU(),
        )
        
        self.out_dim = out_dim
        
    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Encode mel spectrogram to compressed features.
        
        Args:
            mel: (B, T, n_mels) mel spectrogram
            
        Returns:
            features: (B, T//4, out_dim) compressed audio features
        """
        # Conv1d expects (B, C, T)
        x = mel.transpose(1, 2)
        x = self.conv_layers(x)
        # Back to (B, T, C)
        return x.transpose(1, 2)


class AudioEncoder(nn.Module):
    """
    Complete audio encoder: waveform → mel → compressed features.
    
    Combines MelSpectrogramEncoder and AudioCNNEncoder into a single module.
    """
    
    def __init__(
        self,
        sample_rate: int = AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE,
        n_mels: int = AUDIO_PREDICTOR_CONFIG.N_MELS,
        n_fft: int = AUDIO_PREDICTOR_CONFIG.N_FFT,
        hop_length: int = AUDIO_PREDICTOR_CONFIG.HOP_LENGTH,
        hidden_dim: int = AUDIO_PREDICTOR_CONFIG.AUDIO_CNN_HIDDEN_DIM,
        out_dim: int = AUDIO_PREDICTOR_CONFIG.AUDIO_CNN_OUT_DIM,
        audio_fps: int = AUDIO_PREDICTOR_CONFIG.AUDIO_FPS,
        video_fps: int = AUDIO_PREDICTOR_CONFIG.VIDEO_FPS
    ):
        """
        Initialize complete audio encoder.
        
        Args:
            sample_rate: Audio sample rate
            n_mels: Number of mel bins
            n_fft: FFT size
            hop_length: Hop length for mel extraction
            hidden_dim: CNN hidden dimension
            out_dim: Output feature dimension
            audio_fps: Audio feature rate
            video_fps: Target video frame rate
        """
        super().__init__()
        
        self.mel_encoder = MelSpectrogramEncoder(
            sample_rate=sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length
        )
        
        self.cnn_encoder = AudioCNNEncoder(
            n_mels=n_mels,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            audio_fps=audio_fps,
            video_fps=video_fps
        )
        
        self.sample_rate = sample_rate
        self.out_dim = out_dim
        
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Encode waveform to compressed audio features.
        
        Args:
            waveform: (B, num_samples) audio waveform
            
        Returns:
            features: (B, T, out_dim) compressed audio features at video rate
        """
        mel = self.mel_encoder(waveform)
        features = self.cnn_encoder(mel)
        return features
    
    def get_num_frames(self, num_samples: int) -> int:
        """
        Calculate number of output frames for given audio samples.
        
        Args:
            num_samples: Number of audio samples
            
        Returns:
            Number of output feature frames
        """
        mel_frames = self.mel_encoder.get_num_frames(num_samples)
        return mel_frames // self.cnn_encoder.downsample_factor
