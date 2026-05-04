"""
Type definitions for model checkpoints.

Provides type-safe interfaces for checkpoint saving and loading.

Ticket: C1-3 (ticket_charspec_003_visual_editor.md) - Code quality improvements
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch


@dataclass
class CheckpointMetadata:
    """Metadata stored in checkpoint."""
    
    checkpoint_version: int
    epoch: int
    model_config: Dict[str, Any]
    extra_state: Optional[Dict[str, Any]] = None


@dataclass
class LipsEncoderCheckpoint:
    """
    Result of loading a Lips Encoder checkpoint.
    
    Attributes:
        model: Loaded LipsEncoder model
        optimizer_state: Optimizer state dict (None if not loaded)
        metadata: Checkpoint metadata (epoch, config, etc.)
    """
    
    model: "torch.nn.Module"  # LipsEncoder
    optimizer_state: Optional[Dict[str, Any]]
    metadata: Dict[str, Any]


@dataclass
class VisualEditorCheckpoint:
    """
    Result of loading a Visual Editor checkpoint.
    
    Attributes:
        model: Loaded VisualEditor model
        optimizer_state: Optimizer state dict (None if not loaded)
        metadata: Checkpoint metadata (epoch, config, etc.)
    """
    
    model: "torch.nn.Module"  # VisualEditor
    optimizer_state: Optional[Dict[str, Any]]
    metadata: Dict[str, Any]
