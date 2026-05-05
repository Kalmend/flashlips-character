"""
Audio quality detection utilities for Stage 2 data splitting.

Detects speech vs silence using WebRTC VAD (Voice Activity Detection) to enable
audio-aware temporal sequence creation. Ensures training chunks contain speech data.
"""

from typing import List, Tuple, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)


def detect_audio_presence_webrtc(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    aggressiveness: int = 2,
    frame_duration_ms: int = 30,
    fps: float = 25.0
) -> np.ndarray:
    """
    Detect audio presence (speech vs silence) using WebRTC VAD.
    
    WebRTC VAD is a production-grade voice activity detector used in Chrome/Firefox.
    It analyzes audio frames and classifies them as speech (True) or silence (False).
    
    Args:
        waveform: Audio waveform as float32 array, shape (N_samples,) or (N_frames, samples_per_frame).
                 Values should be in range [-1, 1]. Will be converted to int16 for WebRTC.
        sample_rate: Audio sample rate in Hz. Must be 8000, 16000, 32000, or 48000.
        aggressiveness: VAD aggressiveness (0-3). Higher = more aggressive at filtering.
                       0 = least aggressive (more likely to detect as speech)
                       3 = most aggressive (more likely to detect as silence)
                       Recommended: 2 for balanced detection
        frame_duration_ms: Frame duration in milliseconds. Must be 10, 20, or 30.
                          Longer frames = more context for detection but less temporal resolution.
        fps: Video frame rate. Only used for 1D waveforms to determine frame boundaries.
            For 2D waveforms (typical pipeline output), this is ignored.
    
    Returns:
        Boolean array of shape (N_frames,) where True = speech, False = silence.
        Each boolean corresponds to one video frame's worth of audio.
    
    Raises:
        ValueError: If sample_rate or frame_duration_ms are invalid for WebRTC VAD.
        ValueError: If waveform has unexpected shape or audio data doesn't align with frame count.
    
    Example:
        >>> waveform = np.load("audio/waveform_16khz.npy")  # Shape: (1000, 640)
        >>> audio_presence = detect_audio_presence_webrtc(waveform, sample_rate=16000)
        >>> audio_presence.shape
        (1000,)
        >>> audio_presence[:5]
        array([False, False, True, True, True])  # Silence then speech
    """
    # Validate inputs
    valid_sample_rates = [8000, 16000, 32000, 48000]
    if sample_rate not in valid_sample_rates:
        raise ValueError(
            f"Invalid sample_rate={sample_rate}. WebRTC VAD requires one of {valid_sample_rates}"
        )
    
    valid_frame_durations = [10, 20, 30]
    if frame_duration_ms not in valid_frame_durations:
        raise ValueError(
            f"Invalid frame_duration_ms={frame_duration_ms}. WebRTC VAD requires one of {valid_frame_durations}"
        )
    
    if aggressiveness not in [0, 1, 2, 3]:
        raise ValueError(f"Invalid aggressiveness={aggressiveness}. Must be 0, 1, 2, or 3")
    
    # Handle input shape
    if waveform.ndim == 2:
        # Shape: (N_frames, samples_per_frame) - already frame-aligned
        n_frames = waveform.shape[0]
        samples_per_frame = waveform.shape[1]
        waveform_flat = waveform.reshape(-1)
    elif waveform.ndim == 1:
        # Shape: (N_samples,) - need to determine frame count
        # Use fps parameter to align samples to video frames
        samples_per_frame = int(sample_rate / fps)
        n_frames = len(waveform) // samples_per_frame
        waveform_flat = waveform[:n_frames * samples_per_frame]
    else:
        raise ValueError(f"Expected waveform with 1 or 2 dimensions, got shape {waveform.shape}")
    
    # Convert float32 [-1, 1] to int16 for WebRTC
    waveform_int16 = (np.clip(waveform_flat, -1.0, 1.0) * 32767).astype(np.int16)
    
    # Initialize WebRTC VAD (lazy import — only needed at call time)
    try:
        import webrtcvad
    except ImportError:
        raise ImportError(
            "webrtcvad is required for audio quality detection. "
            "Install with: pip install webrtcvad-wheels"
        )
    vad = webrtcvad.Vad(aggressiveness)
    
    # Process audio in WebRTC frames (10/20/30ms chunks)
    webrtc_samples_per_frame = (sample_rate * frame_duration_ms) // 1000
    
    # How many WebRTC frames per video frame?
    video_frame_duration_ms = 1000.0 / fps
    webrtc_frames_per_video_frame = int(video_frame_duration_ms / frame_duration_ms)
    
    audio_presence = np.zeros(n_frames, dtype=bool)
    
    for video_frame_idx in range(n_frames):
        # Get audio samples for this video frame
        start_sample = video_frame_idx * samples_per_frame
        end_sample = start_sample + samples_per_frame
        frame_audio = waveform_int16[start_sample:end_sample]
        
        # Split into WebRTC-sized chunks and process each
        speech_votes = 0
        total_votes = 0
        
        for i in range(0, len(frame_audio), webrtc_samples_per_frame):
            chunk = frame_audio[i:i + webrtc_samples_per_frame]
            
            # WebRTC requires exact frame size
            if len(chunk) < webrtc_samples_per_frame:
                # Pad with zeros if last chunk is short
                chunk = np.pad(chunk, (0, webrtc_samples_per_frame - len(chunk)), mode='constant')
            
            # VAD expects bytes
            chunk_bytes = chunk.tobytes()
            
            try:
                is_speech = vad.is_speech(chunk_bytes, sample_rate)
                speech_votes += int(is_speech)
                total_votes += 1
            except Exception as e:
                logger.warning(f"WebRTC VAD failed for frame {video_frame_idx} chunk {i}: {e}")
                # Default to silence on error - frame will be excluded from training sequences
                total_votes += 1
        
        # Majority voting: if >50% of WebRTC chunks detected speech, mark as speech
        if total_votes > 0:
            audio_presence[video_frame_idx] = (speech_votes / total_votes) > 0.5
    
    return audio_presence


def detect_silence_gaps(
    audio_presence: np.ndarray,
    max_gap_frames: int = 10
) -> List[Tuple[int, int]]:
    """
    Detect prolonged silence gaps suitable for sequence boundaries.
    
    Finds continuous regions of silence (False values) that exceed the threshold.
    These gaps can be used to split long sequences at natural boundaries.
    
    Args:
        audio_presence: Boolean array where True = speech, False = silence.
                       Shape: (N_frames,)
        max_gap_frames: Maximum gap length to tolerate within a sequence (frames).
                       Gaps longer than this are returned as split boundaries.
                       At 25fps: 10 frames ≈ 0.4 seconds
    
    Returns:
        List of (start_idx, end_idx) tuples for each prolonged silence gap.
        Indices are inclusive: gap spans [start_idx, end_idx].
        Empty list if no gaps exceed threshold.
    
    Example:
        >>> audio_presence = np.array([True, True, False, False, False, False, True, True])
        >>> detect_silence_gaps(audio_presence, max_gap_frames=2)
        [(2, 5)]  # Gap of 4 frames exceeds threshold of 2
        
        >>> audio_presence = np.array([True, False, True, False, False, True])
        >>> detect_silence_gaps(audio_presence, max_gap_frames=2)
        []  # All gaps are ≤2 frames
    """
    if len(audio_presence) == 0:
        return []
    
    silence_gaps = []
    in_gap = False
    gap_start = None
    
    for i, has_speech in enumerate(audio_presence):
        if not has_speech:  # Silence
            if not in_gap:
                # Start new gap
                in_gap = True
                gap_start = i
        else:  # Speech
            if in_gap:
                # End current gap
                gap_end = i - 1
                gap_length = gap_end - gap_start + 1
                
                if gap_length > max_gap_frames:
                    silence_gaps.append((gap_start, gap_end))
                
                in_gap = False
                gap_start = None
    
    # Handle gap that extends to end of audio
    if in_gap:
        gap_end = len(audio_presence) - 1
        gap_length = gap_end - gap_start + 1
        if gap_length > max_gap_frames:
            silence_gaps.append((gap_start, gap_end))
    
    return silence_gaps


def validate_audio_video_sync(
    waveform: np.ndarray,
    source_indices: np.ndarray,
    fps: float = 25.0,
    sample_rate: int = 16000
) -> Tuple[bool, str]:
    """
    Validate that audio and video data are properly synchronized.
    
    Performs sanity checks to ensure audio frames align with video frames.
    Catches common preprocessing errors (wrong sample rate, frame misalignment, etc).
    
    Args:
        waveform: Audio waveform array, shape (N_frames, samples_per_frame) or (N_samples,).
        source_indices: Frame indices from Stage 1, shape (N_frames,).
                       Maps each Stage 1 frame to its original video frame number.
        fps: Video frame rate (frames per second).
        sample_rate: Audio sample rate in Hz.
    
    Returns:
        Tuple of (is_valid, error_message).
        - is_valid: True if validation passes, False otherwise.
        - error_message: Description of validation failure, or empty string if valid.
    
    Example:
        >>> waveform = np.load("audio/waveform_16khz.npy")  # (1000, 640)
        >>> source_indices = np.load("landmarks/source_indices.npy")  # (1000,)
        >>> is_valid, error = validate_audio_video_sync(waveform, source_indices)
        >>> if not is_valid:
        ...     print(f"Validation failed: {error}")
    """
    # Check waveform shape
    if waveform.ndim == 2:
        n_audio_frames, samples_per_frame = waveform.shape
        expected_samples_per_frame = int(sample_rate / fps)
        
        if abs(samples_per_frame - expected_samples_per_frame) > 2:
            return False, (
                f"Audio samples per frame mismatch: expected {expected_samples_per_frame} "
                f"for {fps}fps at {sample_rate}Hz, got {samples_per_frame}"
            )
    elif waveform.ndim == 1:
        expected_samples_per_frame = int(sample_rate / fps)
        n_audio_frames = len(waveform) // expected_samples_per_frame
    else:
        return False, f"Invalid waveform shape: {waveform.shape}. Expected 1D or 2D array"
    
    # Check source_indices shape
    if source_indices.ndim != 1:
        return False, f"Invalid source_indices shape: {source_indices.shape}. Expected 1D array"
    
    n_video_frames = len(source_indices)
    
    # Check frame count alignment
    if n_audio_frames != n_video_frames:
        return False, (
            f"Audio/video frame count mismatch: audio has {n_audio_frames} frames, "
            f"video has {n_video_frames} frames"
        )
    
    # Check source_indices are reasonable (non-negative, sorted)
    if np.any(source_indices < 0):
        return False, "source_indices contains negative values"
    
    # Note: source_indices don't need to be contiguous (Stage 1 filters bad frames)
    # but they should be monotonically increasing
    if not np.all(np.diff(source_indices) >= 0):
        return False, "source_indices are not monotonically increasing"
    
    return True, ""


def get_audio_statistics(
    audio_presence: np.ndarray,
    fps: float = 25.0
) -> dict:
    """
    Compute statistics about audio presence for debugging/logging.
    
    Args:
        audio_presence: Boolean array where True = speech, False = silence.
        fps: Video frame rate for time conversions.
    
    Returns:
        Dictionary with statistics:
        - total_frames: Total number of frames
        - speech_frames: Number of frames with speech
        - silence_frames: Number of frames with silence
        - speech_ratio: Fraction of frames with speech (0-1)
        - total_duration_sec: Total duration in seconds
        - speech_duration_sec: Duration of speech in seconds
    
    Example:
        >>> audio_presence = np.array([True, True, False, True, False])
        >>> stats = get_audio_statistics(audio_presence, fps=25.0)
        >>> stats['speech_ratio']
        0.6
    """
    total_frames = len(audio_presence)
    speech_frames = np.sum(audio_presence)
    silence_frames = total_frames - speech_frames
    
    return {
        'total_frames': total_frames,
        'speech_frames': int(speech_frames),
        'silence_frames': int(silence_frames),
        'speech_ratio': float(speech_frames / total_frames) if total_frames > 0 else 0.0,
        'total_duration_sec': total_frames / fps,
        'speech_duration_sec': speech_frames / fps,
    }
