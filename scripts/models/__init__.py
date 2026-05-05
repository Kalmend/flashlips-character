"""
Models for character-specific lip-sync system.

This package contains neural network models for the FlashLips-style
character-specific lip-sync architecture:

- FlashLipsEncoder: Lips encoder producing 32D z_lips
    Expression branch: trainable MLP on 52 pre-extracted MediaPipe blendshapes -> z_main (32D)
    Detail branch:     trainable mouth-crop CNN -> z_add residual (32D)
    Output:            z_lips = z_main + z_add (sum, paper §3.1.1)
- VisualEditor: Stage 1 reconstruction model (C1-3)
- AudioPredictor: Stage 2 audio-to-lips model (C1-4)
"""

from .audio_encoder import AudioCNNEncoder, AudioEncoder, MelSpectrogramEncoder
from .character_loader import CharacterModels, load_character_models
from .audio_predictor import AudioPipeline, AudioToLipsPredictor, TemporalConvBlock
from .checkpoint_types import LipsEncoderCheckpoint, VisualEditorCheckpoint
from .flashlips_encoder import (
    FlashLipsEncoder,
    MouthCropCNN,
    create_flashlips_encoder,
    load_flashlips_encoder,
    save_flashlips_encoder,
)
from .flashlips_unet import FlashLipsUNet, ResNet2DBlock
from .reference_backbone import ReferenceBackbone
from .small_unet import ResBlock, SmallUNet
from .visual_editor import VisualEditor, VisualEditorOutput
from .visual_editor import (
    create_model as create_visual_editor,
    load_checkpoint as load_visual_editor,
    save_checkpoint as save_visual_editor,
)

__all__ = [
    # Stage 1 Models - FlashLips-aligned
    "FlashLipsEncoder",
    "MouthCropCNN",
    "FlashLipsUNet",
    "ResNet2DBlock",
    "ReferenceBackbone",
    "ResBlock",
    "SmallUNet",
    "VisualEditor",
    "VisualEditorOutput",
    # Stage 2 Models (Audio-to-Lips)
    "MelSpectrogramEncoder",
    "AudioCNNEncoder",
    "AudioEncoder",
    "TemporalConvBlock",
    "AudioToLipsPredictor",
    "AudioPipeline",
    # Character model loader
    "CharacterModels",
    "load_character_models",
    # Checkpoint types
    "LipsEncoderCheckpoint",
    "VisualEditorCheckpoint",
    # FlashLips encoder functions
    "create_flashlips_encoder",
    "load_flashlips_encoder",
    "save_flashlips_encoder",
    # Visual editor functions
    "create_visual_editor",
    "load_visual_editor",
    "save_visual_editor",
]
