"""
Audio feature extraction module for character-specific lip-sync.

Provides audio decoding (``load_audio``) and mel spectrogram extraction aligned to
video frames.

Usage:
    from flash_lips.scripts.preprocessing.audio_features import MelExtractor, load_audio

    extractor = MelExtractor(n_mels=80, sample_rate=16000)
    mel_features = extractor.extract_from_video(video_path, target_fps=25.0)
    waveform = load_audio(video_path, sample_rate=16000)
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import numpy as np

from ..data.config import CONFIG, VIDEO_EXTENSIONS

logger = logging.getLogger(__name__)


def load_audio(path: Union[str, Path], sample_rate: int) -> np.ndarray:
    """Mono float32 samples of the first audio stream of *path* at *sample_rate* Hz.

    *path* may be an audio file or a video file (MP4, MKV, ...). The stream is decoded
    with PyAV, which bundles FFmpeg's libraries in its wheels, so no system ffmpeg is
    needed. The channels are then averaged and the result resampled with librosa's
    default resampler (soxr_hq): the same steps as ``librosa.load(path, sr=sample_rate,
    mono=True)``, which gives the same samples for a WAV file.

    Raises:
        FileNotFoundError: *path* does not exist.
        ValueError: the file has no audio stream, or its audio stream has no samples.
        RuntimeError: FFmpeg cannot open or decode the file; FFmpeg's error is chained.
    """
    import av
    import librosa

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio source not found: {path}")

    planes = []
    native_rate = None
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise ValueError(f"{path} has no audio stream")
            stream = container.streams.audio[0]
            # Converts the sample format only (to float planar); layout and rate are kept.
            to_float = av.AudioResampler(format="fltp")
            for frame in container.decode(stream):
                if native_rate is None:
                    native_rate = frame.sample_rate
                planes.extend(f.to_ndarray() for f in to_float.resample(frame))
            planes.extend(f.to_ndarray() for f in to_float.resample(None))
    except av.error.FFmpegError as exc:
        raise RuntimeError(f"FFmpeg cannot decode the audio of {path}: {exc}") from exc

    if not planes or native_rate is None:
        raise ValueError(f"The audio stream of {path} has no samples")

    y = librosa.to_mono(np.concatenate(planes, axis=1))  # (channels, samples) -> (samples,)
    if native_rate != sample_rate:
        y = librosa.resample(y, orig_sr=native_rate, target_sr=sample_rate)
    return y.astype(np.float32, copy=False)


def _handle_audio_extraction(
    extraction_fn: Callable[[], 'AudioExtractionResult'],
    context: str,
) -> 'AudioExtractionResult':
    """
    Common error handling wrapper for audio extraction methods.

    Args:
        extraction_fn: Function that performs the extraction
        context: Description for error messages (e.g., "file path/to/audio.wav")

    Returns:
        AudioExtractionResult with success or error information
    """
    try:
        return extraction_fn()
    except Exception as e:
        logger.error(f"Failed to extract audio from {context}: {e}")
        return AudioExtractionResult(
            mel_features=np.array([]),
            sample_rate=0,
            n_frames=0,
            duration_seconds=0.0,
            success=False,
            error_message=str(e)
        )


@dataclass
class AudioExtractionResult:
    """Result of audio feature extraction."""
    mel_features: np.ndarray  # Shape: (n_frames, n_mels)
    sample_rate: int
    n_frames: int
    duration_seconds: float
    success: bool
    error_message: Optional[str] = None


class MelExtractor:
    """Mel spectrogram extractor for lip-sync training.
    
    Extracts mel spectrograms from audio files or video audio tracks,
    aligned to video frame rate for training.
    """
    
    def __init__(
        self,
        n_mels: int = CONFIG.DEFAULT_N_MELS,
        sample_rate: int = CONFIG.DEFAULT_SAMPLE_RATE,
        n_fft: int = CONFIG.DEFAULT_N_FFT,
        hop_length: int = CONFIG.DEFAULT_HOP_LENGTH,
        win_length: Optional[int] = None,
        fmin: float = CONFIG.DEFAULT_FMIN,
        fmax: Optional[float] = CONFIG.DEFAULT_FMAX,
        normalize: bool = True,
        db_scale: bool = True,
        min_db: float = CONFIG.DEFAULT_MIN_DB,
    ):
        """
        Initialize mel extractor.
        
        Args:
            n_mels: Number of mel frequency bins
            sample_rate: Target sample rate (will resample if different)
            n_fft: FFT size
            hop_length: Hop length in samples (determines temporal resolution)
            win_length: Window length (defaults to n_fft)
            fmin: Minimum frequency for mel filterbank
            fmax: Maximum frequency for mel filterbank
            normalize: Whether to normalize mel features to [0, 1]
            db_scale: Whether to convert to dB scale
            min_db: Minimum dB level (clips below this)
        """
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.fmin = fmin
        self.fmax = fmax
        self.normalize = normalize
        self.db_scale = db_scale
        self.min_db = min_db
        
        # Feature rate: sample_rate / hop_length features per second
        self.feature_rate = sample_rate / hop_length  # e.g., 100 Hz at 16kHz/160
        
        logger.info(f"MelExtractor initialized: n_mels={n_mels}, sr={sample_rate}, "
                    f"feature_rate={self.feature_rate:.1f}Hz")
    
    def extract_from_file(
        self,
        audio_path: str,
    ) -> AudioExtractionResult:
        """
        Extract mel features from an audio file.
        
        Args:
            audio_path: Path to audio file (wav, mp3, etc.)

        Returns:
            AudioExtractionResult with mel features
        """
        def _extract():
            y = load_audio(audio_path, self.sample_rate)
            return self._extract_mel(y, self.sample_rate)
        
        return _handle_audio_extraction(_extract, f"file {audio_path}")
    
    def extract_from_video(
        self,
        video_path: str,
        target_fps: float = CONFIG.DEFAULT_TARGET_FPS,
    ) -> AudioExtractionResult:
        """
        Extract mel features from a video file's audio track.
        
        The features are aligned to video frames at the specified FPS.
        
        Args:
            video_path: Path to video file
            target_fps: Video frame rate to align features to
            
        Returns:
            AudioExtractionResult with mel features aligned to video frames
        """
        def _extract():
            y = load_audio(video_path, self.sample_rate)
            result = self._extract_mel(y, self.sample_rate)
            
            if not result.success:
                return result
            
            # Align to video FPS
            aligned_features = self._align_to_video_fps(
                result.mel_features, 
                target_fps
            )
            
            return AudioExtractionResult(
                mel_features=aligned_features,
                sample_rate=self.sample_rate,
                n_frames=len(aligned_features),
                duration_seconds=result.duration_seconds,
                success=True
            )
        
        return _handle_audio_extraction(_extract, f"video {video_path}")
    
    def extract_from_waveform(
        self,
        waveform: np.ndarray,
        sample_rate: int,
    ) -> AudioExtractionResult:
        """
        Extract mel features from a waveform array.
        
        Args:
            waveform: Audio waveform (1D array)
            sample_rate: Sample rate of the waveform
            
        Returns:
            AudioExtractionResult with mel features
        """
        def _extract():
            import librosa
            
            # Resample if necessary
            resampled = waveform
            if sample_rate != self.sample_rate:
                resampled = librosa.resample(
                    waveform, 
                    orig_sr=sample_rate, 
                    target_sr=self.sample_rate
                )
            
            return self._extract_mel(resampled, self.sample_rate)
        
        return _handle_audio_extraction(_extract, "waveform")
    
    def _extract_mel(
        self,
        y: np.ndarray,
        sr: int,
    ) -> AudioExtractionResult:
        """
        Internal method to compute mel spectrogram from waveform.
        
        Args:
            y: Audio waveform
            sr: Sample rate
            
        Returns:
            AudioExtractionResult with mel features
        """
        import librosa
        
        duration_seconds = len(y) / sr
        
        # Compute mel spectrogram
        mel = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            fmin=self.fmin,
            fmax=self.fmax,
        )
        
        # Convert to dB scale
        if self.db_scale:
            mel_db = librosa.power_to_db(mel, ref=np.max)
            
            # Clip to minimum dB
            mel_db = np.clip(mel_db, self.min_db, 0)
            
            # Normalize to [0, 1] range
            if self.normalize:
                mel_db = (mel_db - self.min_db) / (-self.min_db)
            
            mel_features = mel_db.T  # Shape: (n_frames, n_mels)
        else:
            mel_features = mel.T
            
            if self.normalize:
                mel_features = mel_features / (np.max(mel_features) + 1e-8)
        
        return AudioExtractionResult(
            mel_features=mel_features.astype(np.float32),
            sample_rate=sr,
            n_frames=mel_features.shape[0],
            duration_seconds=duration_seconds,
            success=True
        )
    
    def _align_to_video_fps(
        self,
        mel_features: np.ndarray,
        target_fps: float,
    ) -> np.ndarray:
        """
        Align mel features to video frame rate.
        
        Args:
            mel_features: Shape (n_mel_frames, n_mels)
            target_fps: Target video frame rate
            
        Returns:
            Aligned features shape (n_video_frames, n_mels)
        """
        features_per_frame = self.feature_rate / target_fps
        n_video_frames = int(len(mel_features) / features_per_frame)
        
        if n_video_frames == 0:
            logger.warning("Audio too short for alignment")
            return mel_features
        
        aligned_features = np.zeros((n_video_frames, self.n_mels), dtype=np.float32)
        
        for i in range(n_video_frames):
            start_idx = int(i * features_per_frame)
            end_idx = min(int((i + 1) * features_per_frame), len(mel_features))
            
            if start_idx >= len(mel_features):
                # Pad remaining with last valid feature
                aligned_features[i:] = aligned_features[i - 1] if i > 0 else 0
                break
            
            # Average features in this window
            aligned_features[i] = mel_features[start_idx:end_idx].mean(axis=0)
        
        return aligned_features


def extract_mel_features(
    audio_path: str,
    video_fps: float = CONFIG.DEFAULT_TARGET_FPS,
    n_mels: int = CONFIG.DEFAULT_N_MELS,
    sr: int = CONFIG.DEFAULT_SAMPLE_RATE,
    extractor: Optional[MelExtractor] = None,
) -> np.ndarray:
    """
    Convenience function to extract mel spectrogram aligned to video frames.
    
    Args:
        audio_path: Path to audio or video file
        video_fps: Video frame rate to align features to
        n_mels: Number of mel frequency bins (ignored if extractor provided)
        sr: Sample rate (ignored if extractor provided)
        extractor: Optional pre-initialized MelExtractor for reuse
        
    Returns:
        mel_features: Shape (n_frames, n_mels)
    """
    if extractor is None:
        extractor = MelExtractor(n_mels=n_mels, sample_rate=sr)
    
    # Determine if this is a video or audio file
    path = Path(audio_path)
    is_video = path.suffix.lower() in VIDEO_EXTENSIONS
    
    if is_video:
        result = extractor.extract_from_video(audio_path, target_fps=video_fps)
    else:
        result = extractor.extract_from_file(audio_path)
        # Align to video FPS
        if result.success:
            aligned_features = extractor._align_to_video_fps(result.mel_features, video_fps)
            result = AudioExtractionResult(
                mel_features=aligned_features,
                sample_rate=result.sample_rate,
                n_frames=len(aligned_features),
                duration_seconds=result.duration_seconds,
                success=True
            )
    
    if not result.success:
        raise RuntimeError(f"Failed to extract mel features: {result.error_message}")
    
    return result.mel_features


def extract_audio_from_video(
    video_path: str,
    output_path: str,
    sample_rate: int = CONFIG.DEFAULT_SAMPLE_RATE,
) -> bool:
    """
    Extract audio track from video file and save as WAV.
    
    Args:
        video_path: Path to video file
        output_path: Path to save audio file
        sample_rate: Target sample rate
        
    Returns:
        True if successful
    """
    try:
        import subprocess
        
        cmd = [
            'ffmpeg', '-y',
            '-i', video_path,
            '-vn',  # No video
            '-acodec', 'pcm_s16le',
            '-ar', str(sample_rate),
            '-ac', '1',  # Mono
            output_path
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            logger.error(f"FFmpeg error: {result.stderr}")
            return False
        
        return True
        
    except FileNotFoundError:
        logger.error("FFmpeg not found. Please install FFmpeg.")
        return False
    except Exception as e:
        logger.error(f"Failed to extract audio: {e}")
        return False


def get_audio_duration(audio_path: str) -> Optional[float]:
    """
    Get duration of audio file in seconds.
    
    Args:
        audio_path: Path to audio file
        
    Returns:
        Duration in seconds, or None if failed
    """
    try:
        import librosa
        duration = librosa.get_duration(path=audio_path)
        return duration
    except Exception as e:
        logger.error(f"Failed to get audio duration: {e}")
        return None


def validate_audio_video_sync(
    audio_duration: float,
    video_duration: float,
    tolerance: float = 0.5,
) -> Tuple[bool, float]:
    """
    Validate that audio and video durations are approximately equal.
    
    Args:
        audio_duration: Audio duration in seconds
        video_duration: Video duration in seconds
        tolerance: Maximum allowed difference in seconds
        
    Returns:
        Tuple of (is_valid, difference_seconds)
    """
    diff = abs(audio_duration - video_duration)
    is_valid = diff <= tolerance
    
    if not is_valid:
        logger.warning(f"Audio-video sync issue: diff={diff:.2f}s (tolerance={tolerance}s)")
    
    return is_valid, diff


if __name__ == "__main__":
    # Quick test
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python audio_features.py <audio_or_video_path>")
        sys.exit(1)
    
    logging.basicConfig(level=logging.INFO)
    
    input_path = sys.argv[1]
    
    try:
        mel_features = extract_mel_features(input_path)
        print(f"Extracted mel features: shape={mel_features.shape}")
        print(f"  Min: {mel_features.min():.4f}")
        print(f"  Max: {mel_features.max():.4f}")
        print(f"  Mean: {mel_features.mean():.4f}")
        
        # Save to file
        output_path = Path(input_path).stem + "_mel.npy"
        np.save(output_path, mel_features)
        print(f"  Saved to: {output_path}")
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
