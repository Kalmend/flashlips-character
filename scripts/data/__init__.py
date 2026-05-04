"""
Data preparation pipeline for character-specific lip-sync.

This package provides tools for:
- Face extraction and alignment
- Audio feature extraction (mel spectrograms)
- Reference frame selection
- Train/val/test split creation

Lazy imports are used to avoid loading heavy dependencies (insightface, librosa)
when the module is just imported for type checking or documentation.

Usage:
    from flash_lips.scripts.data import FaceExtractor, MelExtractor
    from flash_lips.scripts.data import CharacterDataPipeline
    from flash_lips.scripts.data import CONFIG, FILES
"""

# Configuration is lightweight, import directly
from .config import CONFIG, FILES, VIDEO_EXTENSIONS, AUDIO_EXTENSIONS

__all__ = [
    # Configuration
    "CONFIG",
    "FILES",
    "VIDEO_EXTENSIONS",
    "AUDIO_EXTENSIONS",
    # Face extraction
    "FaceExtractor",
    "extract_aligned_face",
    # Audio features
    "MelExtractor",
    "extract_mel_features",
    # Reference selection
    "select_diverse_references",
    # Pipeline
    "CharacterDataPipeline",
]


# Lazy imports to avoid loading heavy dependencies when module is just referenced
def __getattr__(name):
    if name == "FaceExtractor":
        from .face_extraction import FaceExtractor
        return FaceExtractor
    elif name == "extract_aligned_face":
        from .face_extraction import extract_aligned_face
        return extract_aligned_face
    elif name == "MelExtractor":
        from .audio_features import MelExtractor
        return MelExtractor
    elif name == "extract_mel_features":
        from .audio_features import extract_mel_features
        return extract_mel_features
    elif name == "select_diverse_references":
        from .reference_selection import select_diverse_references
        return select_diverse_references
    elif name == "CharacterDataPipeline":
        from .character_data_pipeline import CharacterDataPipeline
        return CharacterDataPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
