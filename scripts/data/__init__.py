"""
Runtime data package — imported by training code.

Contains:
    VisualEditorDataset     Per-frame dataset for Stage 1 training
    AudioPredictorDataset   Chunk-based dataset for Stage 2 training
    CONFIG, FILES           Shared pipeline configuration constants

For data preparation (run once before training), see scripts.preprocessing.
"""

from .config import CONFIG, FILES, VIDEO_EXTENSIONS, AUDIO_EXTENSIONS
from .visual_editor_dataset import VisualEditorDataset
from .audio_predictor_dataset import AudioPredictorDataset

__all__ = [
    "CONFIG",
    "FILES",
    "VIDEO_EXTENSIONS",
    "AUDIO_EXTENSIONS",
    "VisualEditorDataset",
    "AudioPredictorDataset",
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
