"""
Training modules for character-specific lip-sync system.

This package contains training scripts, loss functions, and utilities
for training the Visual Editor and Audio Predictor models.
"""

from .losses import (
    VGGFaceIdentityLoss,
    VGGPerceptualLoss,
    VisualEditorLoss,
)
from .mask_generator import MaskGenerator
from .stage1_trainer import Stage1Trainer

__all__ = [
    # Loss functions
    "VGGPerceptualLoss",
    "VGGFaceIdentityLoss",
    "VisualEditorLoss",
    # Utilities
    "MaskGenerator",
    # Trainer
    "Stage1Trainer",
]
