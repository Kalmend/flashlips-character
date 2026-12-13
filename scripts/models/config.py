"""
Configuration constants for neural network models.

Centralizes model hyperparameters and default values.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class FlashLipsEncoderConfig:
    """Configuration for FlashLips-aligned LipsEncoder (12D z_lips)."""
    
    # Input configuration
    INPUT_CHANNELS: int = 3
    
    # Architecture (FlashLips paper Figure 4, §3.1.1)
    # M=32 from channel arithmetic: 52 total = 4 (z_masked) + 16 (z̄_ref) + 32 (z_lips tiled)
    # z_lips = z_main + z_add (SUM, not concat) — both branches operate in same M-dim space
    Z_MAIN_DIM: int = 32     # Output from expression backbone + MLP (= M per paper)
    Z_ADD_DIM: int = 32      # Output from mouth-crop CNN (must equal Z_MAIN_DIM: sum not concat)
    Z_LIPS_DIM: int = 32     # M=32: z_main and z_add are summed; result is M-dim
    
    # Blendshape MLP
    # Input: 52 pre-extracted MediaPipe ARKit blendshape coefficients per frame
    # (jawOpen, mouthPucker, mouthFunnel, mouthSmileLeft, … — geometry-only, identity-invariant)
    BLENDSHAPE_DIM: int = 52          # MediaPipe FaceMesh outputs 52 blendshape coefficients
    BLENDSHAPE_HIDDEN_DIM: int = 128  # MLP hidden dimension (52 → 128 → M)

    # Mouth crop CNN
    MOUTH_CROP_SIZE: int = 64         # Size to resize mouth crops to
    MOUTH_CNN_BASE_CHANNELS: int = 32 # Base channels for mouth CNN
    
    # Training defaults
    DEFAULT_LEARNING_RATE: float = 1e-4
    DEFAULT_WEIGHT_DECAY: float = 1e-4
    
    # Checkpoint naming
    CHECKPOINT_FILENAME: str = "flashlips_encoder_checkpoint.pt"


@dataclass(frozen=True)
class VisualEditorConfig:
    """Configuration for the Visual Editor (Stage 1) model."""
    
    # Input configuration: the crop's size is the character's (data/crop.py), recorded in
    # the editor's checkpoints (visual_editor.py, input_size)
    INPUT_CHANNELS: int = 3
    
    # VAE configuration
    VAE_MODEL_ID: str = "stabilityai/sdxl-vae"
    FREEZE_VAE: bool = True
    LATENT_CHANNELS: int = 4  # SDXL VAE latent channels
    VAE_DOWNSAMPLING: int = 8  # the latent's side is the image's // 8 (SDXL VAE)
    
    # Reference projection configuration (FlashLips-aligned)
    # Small trainable projection from VAE latent (4→16 channels)
    REF_PROJ_CHANNELS: int = 16
    
    # z_lips projection configuration (FlashLips-aligned)
    # Spatially expanded lip pose (32 spatial channels)
    Z_LIPS_SPATIAL_CHANNELS: int = 32
    
    # UNet configuration
    USE_FLASHLIPS_UNET: bool = True  # Use FlashLips architecture (31 ResNet2D blocks) vs SmallUNet (5 blocks)
    UNET_BASE_CHANNELS: int = 128
    UNET_CHANNEL_MULTS: Tuple[int, ...] = (1, 2, 4)
    # Total UNet input channels (FlashLips paper reports 52 channels):
    # LATENT_CHANNELS + REF_PROJ_CHANNELS + Z_LIPS_SPATIAL_CHANNELS
    # = 4 + 16 + 32 = 52 ✓
    
    # Training defaults
    DEFAULT_LEARNING_RATE: float = 1e-4
    DEFAULT_WEIGHT_DECAY: float = 1e-4
    DEFAULT_BATCH_SIZE: int = 8
    
    # ColorJitter augmentation for lips encoder input
    # ═══════════════════════════════════════════════════════════════════
    # CRITICAL for single-character training to prevent z_lips → color mapping.
    #
    # FlashLips uses multi-identity training (100k+ videos), so same mouth shape
    # appears with different skin tones/colors naturally. For single-character,
    # we MUST augment colors to achieve the same effect.
    #
    # HOW IT WORKS:
    # ──────────────
    # 1. Apply ColorJitter to target BEFORE encoding z_lips
    # 2. Compare output to ORIGINAL target (not augmented!)
    # 3. Same mouth shape → different colors in z_lips
    # 4. Model learns: "z_lips = shape, get colors from reference/context"
    #
    # From FlashLips paper (Appendix A.1):
    # "ColorJitter with coefficient of 0.4 for hue, brightness, and contrast,
    #  3.2 for saturation, and application probability of 0.9"
    # ═══════════════════════════════════════════════════════════════════
    COLOR_JITTER_ENABLED: bool = True
    COLOR_JITTER_PROBABILITY: float = 0.9  # 90% of samples get augmented
    COLOR_JITTER_BRIGHTNESS: float = 0.4
    COLOR_JITTER_CONTRAST: float = 0.4
    COLOR_JITTER_SATURATION: float = 3.2   # High saturation jitter per FlashLips
    COLOR_JITTER_HUE: float = 0.4
    
    # Lips mask threshold τ_lips (FlashLips Equation 6)
    # ═══════════════════════════════════════════════════════════════════
    # The lips loss applies to a sample only when its lips mask covers at least
    # this many pixels; MaskGenerator returns an empty lips mask below it
    # ═══════════════════════════════════════════════════════════════════
    LIPS_MASK_THRESHOLD: int = 200

    # Gradients of the editor's trainable parts (Stage 1 and LipsChange) are clipped to
    # this global norm before each optimizer step
    GRAD_CLIP_NORM: float = 1.0

    # Training strategy
    # Self-reconstruction with optional reference mouth corruption.
    # Corruption blurs the reference mouth with σ ~ Uniform(0, sigma_max) each batch,
    # making ref_proj unreliable for mouth shape and forcing the model to use z_lips.
    # sigma_max=0 or corrupt_probability=0 gives pure self-reconstruction (paper default).
    TRAINING_STRATEGY: str = "self_recon"
    REF_CORRUPT_SIGMA_MAX: float = 15.0   # max blur sigma in pixels; 0 = disabled
    REF_CORRUPT_PROBABILITY: float = 0.8  # fraction of batches that apply corruption

    # Loss weights (from FlashLips paper - Equation 9)
    # ═══════════════════════════════════════════════════════════════════
    # From FlashLips paper:
    # Ltotal = 0.1·L1_lat + 0.1·L1m_lat + 10·L1M_pix + 100·L1lips_pix + 50·VGG + 5·VGGface
    #
    # Heavy pixel losses (10, 100) work because ColorJitter augmentation
    # prevents z_lips from encoding color/lighting information.
    # ═══════════════════════════════════════════════════════════════════
    LOSS_WEIGHT_L1_LATENT: float = 0.1           # Non-mouth latent (FlashLips: 0.1)
    LOSS_WEIGHT_L1_LATENT_MASKED: float = 0.1    # Mouth latent (FlashLips: 0.1)
    LOSS_WEIGHT_L1_PIXEL_MASKED: float = 10.0    # Mouth pixels (FlashLips: 10)
    LOSS_WEIGHT_L1_PIXEL_LIPS: float = 100.0     # Lips pixels (FlashLips: 100)
    LOSS_WEIGHT_VGG: float = 50.0                # Perceptual (FlashLips: 50)
    LOSS_WEIGHT_VGGFACE: float = 5.0             # Identity (FlashLips: 5)
    # The mouth's shape in the hole of a cross-reconstruction sample with
    # training.cross_targets=shape: L1 between a frozen lips encoder's mouth-crop features of
    # the output and of the frame z_lips came from (VisualEditorLoss.compute_cross_shape_losses).
    # Not in the paper. Chosen so that its gradient on the output latent's hole is within a
    # factor of 2 of that of the in-hole L1 terms it stands in for, both on fresh models and
    # on a trained pair (docs/tickets/experiments/tickets/
    # EX-19-a-seamless-face-without-a-muted-mouth, variant 2).
    LOSS_WEIGHT_LIPS_SHAPE: float = 25.0

    # ═══════════════════════════════════════════════════════════════════
    # Controls warmup and scheduler patience as percentage of total epochs.
    # This ensures LR schedule scales proportionally with training duration.
    #
    # WARMUP: Linear ramp from 0 to full LR over (LR_SCHEDULE_PERCENTAGE * total_epochs)
    # PATIENCE: Wait (LR_SCHEDULE_PERCENTAGE * total_epochs) before reducing LR
    #
    # Example with 5%:
    # - 20 epochs: warmup=1, patience=1
    # - 100 epochs: warmup=5, patience=5
    # - 1000 epochs: warmup=50, patience=50
    #
    # RECOMMENDED: 0.05 (5%) - good balance for various training lengths
    # ═══════════════════════════════════════════════════════════════════
    LR_SCHEDULE_PERCENTAGE: float = 0.05
    
    # Checkpoint naming
    CHECKPOINT_FILENAME: str = "visual_editor_checkpoint.pt"
    

@dataclass(frozen=True)
class AudioPredictorConfig:
    """Configuration for the Audio-to-Lips Predictor (Stage 2) model."""
    
    # Audio input configuration
    SAMPLE_RATE: int = 16000
    N_MELS: int = 80
    N_FFT: int = 1024
    HOP_LENGTH: int = 160  # 10ms at 16kHz (results in 100 Hz feature rate)
    
    # Mel spectrogram normalization (dB scale)
    MEL_MIN_DB: float = -80.0  # Typical minimum dB value
    MEL_MAX_DB: float = 0.0    # Typical maximum dB value
    
    # CNN encoder configuration
    AUDIO_CNN_HIDDEN_DIM: int = 256
    AUDIO_CNN_OUT_DIM: int = 256
    AUDIO_FPS: int = 100  # 10ms hop = 100 Hz
    VIDEO_FPS: int = 25
    
    # Temporal model (TCN) configuration
    HIDDEN_DIM: int = 256
    N_LAYERS: int = 6
    KERNEL_SIZE: int = 3
    DROPOUT: float = 0.1

    # Look-ahead of Stage 2, in video frames: the z_lips of frame k depends on no audio
    # after the first 10 ms of frame k + LOOKAHEAD_FRAMES. The mel window reaches
    # N_FFT / 2 samples past its centre and the audio encoder's convolutions are
    # symmetric; the TCN is causal and every normalisation is per time step. The last
    # of the three frames enters only through the tail of the mel window (a relative
    # effect near 1e-5), so in practice the look-ahead is about two frames (80 ms).
    LOOKAHEAD_FRAMES: int = 3
    
    # Flow matching configuration
    N_INFERENCE_STEPS: int = 10  # ODE integration steps
    # Stage 2's validation scores every chunk at these flow-matching times, with noise
    # from a seeded generator, so that two validations of one model agree
    VAL_FLOW_TIMES: Tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9)
    
    # Training defaults
    DEFAULT_LEARNING_RATE: float = 1e-4
    DEFAULT_WEIGHT_DECAY: float = 1e-4
    DEFAULT_BATCH_SIZE: int = 16
    
    # Checkpoint naming
    CHECKPOINT_FILENAME: str = "audio_predictor_checkpoint.pt"
    
    # Note: Z_LIPS_DIM is defined in FlashLipsEncoderConfig.
    # AudioPredictor should reference FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM.


# Global singleton instances
FLASHLIPS_ENCODER_CONFIG = FlashLipsEncoderConfig()
VISUAL_EDITOR_CONFIG = VisualEditorConfig()
AUDIO_PREDICTOR_CONFIG = AudioPredictorConfig()

# Helper to get z_lips dimension (FlashLips architecture: M=32)
def get_z_lips_dim() -> int:
    """Return z_lips dimension for FlashLips encoder."""
    return FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM  # 32

