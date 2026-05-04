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
    INPUT_SIZE: Tuple[int, int] = (256, 256)
    INPUT_CHANNELS: int = 3
    
    # Architecture (FlashLips paper Figure 4, §3.1.1)
    # M=32 from channel arithmetic: 52 total = 4 (z_masked) + 16 (z̄_ref) + 32 (z_lips tiled)
    # z_lips = z_main + z_add (SUM, not concat) — both branches operate in same M-dim space
    Z_MAIN_DIM: int = 32     # Output from expression backbone + MLP (= M per paper)
    Z_ADD_DIM: int = 32      # Output from mouth-crop CNN (must equal Z_MAIN_DIM: sum not concat)
    Z_LIPS_DIM: int = 32     # M=32 — z_main and z_add are summed, result is still M-dim (D1/D4 fix)
    
    # Blendshape MLP (replaces frozen neural backbone)
    # Path 1 input: 52 pre-extracted MediaPipe ARKit blendshape coefficients per frame
    # (jawOpen, mouthPucker, mouthFunnel, mouthSmileLeft, … — geometry-only, identity-invariant)
    BLENDSHAPE_DIM: int = 52          # MediaPipe FaceMesh outputs 52 blendshape coefficients
    BLENDSHAPE_HIDDEN_DIM: int = 128  # MLP hidden dimension (52 → 128 → M)

    # Mouth crop CNN (Path 2 — unchanged)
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
    
    # Input configuration
    INPUT_SIZE: Tuple[int, int] = (256, 256)
    INPUT_CHANNELS: int = 3
    
    # VAE configuration
    VAE_MODEL_ID: str = "stabilityai/sdxl-vae"
    FREEZE_VAE: bool = True
    LATENT_CHANNELS: int = 4  # SDXL VAE latent channels
    LATENT_SIZE: Tuple[int, int] = (32, 32)  # Latent spatial dimensions
    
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
    
    # Lips mask threshold (FlashLips Equation 6)
    # ═══════════════════════════════════════════════════════════════════
    # Lips loss only applied when valid lips mask found and area ≥ τ_lips
    # Prevents gradient issues with tiny/invalid lip masks
    # ═══════════════════════════════════════════════════════════════════
    LIPS_MASK_THRESHOLD: int = 100  # Minimum pixels for lips mask to be valid
    
    # Training strategy
    # ═══════════════════════════════════════════════════════════════════
    # Controls how self-reconstruction and cross-reconstruction are combined.
    #
    # AVAILABLE STRATEGIES:
    # ────────────────────
    # - "self_only": Self-reconstruction only (fastest, may ignore z_lips)
    #                Implemented as RatioStrategy(ratio=0.0) → 0% cross
    # - "alternate": Alternates self/cross per batch (good balance, fast)
    #                Implemented as RatioStrategy(ratio=0.5) → 50% cross
    # - "ratio": Percentage-based cross-recon (0.0 to 1.0 range)
    #            Pass ratio parameter: strategy="ratio" with ratio=0.3 → 30% cross
    # - "both": Both self+cross every batch (best quality, ~2x slower)
    #           Separate implementation using CROSS_RECON_WEIGHT for blending
    #
    # RECOMMENDED (with ColorJitter enabled):
    # ───────────────────────────────────────
    # ColorJitter augmentation (see ADR-005) breaks z_lips → color associations,
    # making self-reconstruction viable. Cross-recon is now optional insurance.
    #
    # - For FlashLips-aligned training: "self_only" (0% cross, ColorJitter handles disentanglement)
    # - For conservative approach: "ratio" with ratio=0.3 (30% cross as safety net)
    # - For debugging (no augmentation): "alternate" (50% cross)
    # - For best quality (if you have time): "both" (computes both per batch)
    #
    # DEFAULT: "self_only" (FlashLips approach: self-recon + ColorJitter)
    TRAINING_STRATEGY: str = "self_only"
    
    # Used when TRAINING_STRATEGY == "ratio"
    # Percentage (0.0 to 1.0) of batches that use cross-reconstruction
    # - 0.0: self-only (0% cross, fastest)
    # - 0.3: conservative (30% cross, 70% self)
    # - 0.5: balanced (50% cross, same as "alternate")
    # - 0.7: aggressive (70% cross, 30% self)
    # - 1.0: cross-only (100% cross, may be unstable)
    TRAINING_STRATEGY_RATIO: float = 0.5
    
    # Reference masking in cross-reconstruction
    # Cross-reconstruction training ratio
    # ═══════════════════════════════════════════════════════════════════
    # Controls balance between self-reconstruction and cross-reconstruction.
    # This is CRITICAL for teaching z_lips to control mouth shape.
    #
    # FREEZE LIPS ENCODER DURING SELF-RECONSTRUCTION:
    # ──────────────────────────────────────────────────
    # When True: lips_encoder only receives gradients from cross-reconstruction.
    #
    # NOTE: With ColorJitter enabled (ADR-005), this is now OPTIONAL.
    # ──────────────────────────────────────────────────────────────────
    # ColorJitter breaks the z_lips → color association by showing the same
    # mouth shape with random colors. The encoder learns shape-only because
    # predicting color is impossible when input colors are randomized.
    #
    # This setting provides an additional safety layer, but is no longer
    # strictly required when COLOR_JITTER_ENABLED=True.
    #
    # LEGACY BEHAVIOR (when ColorJitter disabled):
    # Self-recon: Pixel losses would reward encoding color/lighting
    # Cross-recon: Only latent losses apply (shape, not color)
    # By freezing during self-recon, lips_encoder learned ONLY from cross-recon.
    FREEZE_LIPS_ENCODER_SELF_RECON: bool = False  # Not needed with ColorJitter
    
    # CROSS-RECONSTRUCTION (now optional with ColorJitter):
    # ──────────────────────────────────────────────────────
    # With ColorJitter (ADR-005), cross-reconstruction is no longer required
    # for z_lips disentanglement. Self-reconstruction + ColorJitter is the
    # FlashLips-aligned approach.
    #
    # Cross-recon can still be useful as an additional training signal, but
    # the primary mechanism is now ColorJitter breaking color associations.
    #
    # See ADR-002 for historical cross-reconstruction details.
    # See ADR-005 for the ColorJitter solution.
    #
    # RECOMMENDED VALUES:
    # ──────────────────
    # - 0.0 = self-reconstruction only (BROKEN - z_lips ignored)
    # - 0.3 = 70% self, 30% cross (conservative, use if training unstable)
    # - 0.5 = balanced (DEFAULT - good starting point)
    # - 0.7 = 30% self, 70% cross (aggressive, use if z_lips still ignored)
    # - 1.0 = cross-reconstruction only (too aggressive, may not converge)
    #
    # NOTE: FlashLips paper doesn't explicitly mention this because they train
    # on 100k+ videos with cross-identity pairs (Person A's mouth on Person B).
    # For character-specific (single identity), cross-reconstruction is our
    # equivalent mechanism to enforce disentanglement.
    CROSS_RECON_WEIGHT: float = 0.5
    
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
    
    
    # Cross-reconstruction loss weights
    # ═══════════════════════════════════════════════════════════════════
    # FlashLips uses SAME weights for self-recon and cross-recon.
    # Cross-recon works because:
    # - ColorJitter prevents z_lips from encoding color/lighting
    # - Latent space comparisons provide shape supervision
    # - Pixel losses compare pred to different frames (mouth vs identity)
    # ═══════════════════════════════════════════════════════════════════
    CROSS_LOSS_WEIGHT_L1_LATENT: float = 0.1          # Non-mouth latent (FlashLips: 0.1)
    CROSS_LOSS_WEIGHT_L1_LATENT_MASKED: float = 0.1   # Mouth latent (FlashLips: 0.1)
    CROSS_LOSS_WEIGHT_L1_PIXEL_MASKED: float = 10.0   # Mouth pixels (FlashLips: 10)
    CROSS_LOSS_WEIGHT_L1_PIXEL_LIPS: float = 100.0    # Lips pixels (FlashLips: 100)
    CROSS_LOSS_WEIGHT_VGG: float = 50.0               # Perceptual (FlashLips: 50)
    CROSS_LOSS_WEIGHT_VGGFACE: float = 5.0            # Identity (FlashLips: 5)
    CROSS_LOSS_WEIGHT_VGG_MOUTH: float = 0.0          # Not used (FlashLips doesn't have separate mouth VGG)
    # Learning rate schedule percentage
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
    
    # Flow matching configuration
    N_INFERENCE_STEPS: int = 10  # ODE integration steps
    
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

# Helper to get z_lips dimension (FlashLips architecture: 12D)
def get_z_lips_dim() -> int:
    """Return z_lips dimension for FlashLips encoder."""
    return FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM  # 12

