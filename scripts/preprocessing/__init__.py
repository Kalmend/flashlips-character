"""
Preprocessing scripts — run once before training to prepare character data.

These tools read raw video and write processed artifacts to disk. They are
not imported at training time; training code imports only from scripts.data.

Typical run order:
    1. python -m flash_lips.scripts.preprocessing.prepare_character --video <path> --name <name>
    2. python -m flash_lips.scripts.preprocessing.extract_blendshapes --name <name>
    3. python -m flash_lips.scripts.preprocessing.precompute_latents --name <name>

Entry points:
    CharacterDataPipeline   Core pipeline: video → frames, landmarks, audio, references
    AudioSequencePipeline   Phase 2: audio-aware temporal splitting and VAD
    FaceExtractor           Face detection, alignment, cropping
    MelExtractor            Mel spectrogram extraction
    select_diverse_references  Reference frame selection
"""

from .character_data_pipeline import CharacterDataPipeline
from .audio_sequence_pipeline import AudioSequencePipeline
from .face_extraction import FaceExtractor
from .audio_features import MelExtractor
from .reference_selection import select_diverse_references

__all__ = [
    "CharacterDataPipeline",
    "AudioSequencePipeline",
    "FaceExtractor",
    "MelExtractor",
    "select_diverse_references",
]
