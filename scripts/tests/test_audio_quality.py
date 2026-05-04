"""
Unit tests for audio quality detection utilities.

Tests WebRTC VAD integration, silence gap detection, and audio-video sync validation.
"""

import pytest
import numpy as np

from flash_lips.scripts.utils.audio_quality import (
    detect_audio_presence_webrtc,
    detect_silence_gaps,
    validate_audio_video_sync,
    get_audio_statistics
)


class TestDetectAudioPresenceWebRTC:
    """Test WebRTC VAD audio presence detection."""
    
    def test_basic_detection_2d_array(self):
        """Test detection with 2D waveform array (frame-aligned)."""
        # Create mock audio: 100 frames, 640 samples per frame (25fps, 16kHz)
        n_frames = 100
        samples_per_frame = 640
        
        # First 50 frames: silence (low amplitude)
        # Last 50 frames: speech (higher amplitude with variation)
        silence = np.random.randn(50, samples_per_frame) * 0.01
        speech = np.sin(2 * np.pi * 440 * np.linspace(0, 2, 50 * samples_per_frame)).reshape(50, -1) * 0.5
        
        waveform = np.vstack([silence, speech]).astype(np.float32)
        
        audio_presence = detect_audio_presence_webrtc(waveform, sample_rate=16000)
        
        assert audio_presence.shape == (n_frames,)
        assert audio_presence.dtype == bool
        # Expect speech detection in latter half
        assert audio_presence[60:].sum() > audio_presence[:40].sum()
    
    def test_basic_detection_1d_array(self):
        """Test detection with 1D waveform array."""
        # Create mock audio: 2 seconds at 16kHz
        sample_rate = 16000
        duration_sec = 2.0
        n_samples = int(sample_rate * duration_sec)
        
        # Silence then speech
        silence = np.random.randn(n_samples // 2) * 0.01
        speech = np.sin(2 * np.pi * 440 * np.linspace(0, 1, n_samples // 2)) * 0.5
        waveform = np.concatenate([silence, speech]).astype(np.float32)
        
        audio_presence = detect_audio_presence_webrtc(waveform, sample_rate=16000)
        
        # At 25fps, 2 seconds = 50 frames
        assert audio_presence.shape == (50,)
        assert audio_presence.dtype == bool
    
    def test_invalid_sample_rate(self):
        """Test that invalid sample rates raise ValueError."""
        waveform = np.random.randn(100, 640).astype(np.float32)
        
        with pytest.raises(ValueError, match="Invalid sample_rate"):
            detect_audio_presence_webrtc(waveform, sample_rate=22050)
    
    def test_invalid_frame_duration(self):
        """Test that invalid frame durations raise ValueError."""
        waveform = np.random.randn(100, 640).astype(np.float32)
        
        with pytest.raises(ValueError, match="Invalid frame_duration_ms"):
            detect_audio_presence_webrtc(waveform, sample_rate=16000, frame_duration_ms=15)
    
    def test_invalid_aggressiveness(self):
        """Test that invalid aggressiveness values raise ValueError."""
        waveform = np.random.randn(100, 640).astype(np.float32)
        
        with pytest.raises(ValueError, match="Invalid aggressiveness"):
            detect_audio_presence_webrtc(waveform, sample_rate=16000, aggressiveness=5)
    
    def test_different_aggressiveness_levels(self):
        """Test that different aggressiveness levels affect detection."""
        # Create borderline audio (low amplitude speech)
        n_frames = 100
        samples_per_frame = 640
        waveform = np.sin(2 * np.pi * 300 * np.linspace(0, 4, n_frames * samples_per_frame))
        waveform = waveform.reshape(n_frames, -1).astype(np.float32) * 0.1  # Low amplitude
        
        # More aggressive should detect less speech
        result_low = detect_audio_presence_webrtc(waveform, aggressiveness=0)
        result_high = detect_audio_presence_webrtc(waveform, aggressiveness=3)
        
        assert result_low.sum() >= result_high.sum()
    
    def test_empty_waveform(self):
        """Test handling of empty waveform."""
        waveform = np.array([], dtype=np.float32)
        
        # Should return empty array without crashing
        audio_presence = detect_audio_presence_webrtc(waveform, sample_rate=16000)
        assert len(audio_presence) == 0
    
    def test_clipping_handling(self):
        """Test that values outside [-1, 1] are clipped properly."""
        # Create waveform with values outside valid range
        waveform = np.random.randn(100, 640).astype(np.float32) * 2.0  # Values in [-2, 2]
        
        # Should not raise error (values are clipped internally)
        audio_presence = detect_audio_presence_webrtc(waveform, sample_rate=16000)
        assert audio_presence.shape == (100,)


class TestDetectSilenceGaps:
    """Test silence gap detection."""
    
    def test_single_gap(self):
        """Test detection of a single prolonged silence gap."""
        # Pattern: speech - long silence - speech
        audio_presence = np.array(
            [True] * 10 + [False] * 15 + [True] * 10,
            dtype=bool
        )
        
        gaps = detect_silence_gaps(audio_presence, max_gap_frames=10)
        
        assert len(gaps) == 1
        assert gaps[0] == (10, 24)  # 15-frame gap from index 10-24
    
    def test_multiple_gaps(self):
        """Test detection of multiple gaps."""
        audio_presence = np.array(
            [True] * 5 + [False] * 11 + [True] * 5 + [False] * 12 + [True] * 5,
            dtype=bool
        )
        
        gaps = detect_silence_gaps(audio_presence, max_gap_frames=10)
        
        assert len(gaps) == 2
        assert gaps[0] == (5, 15)   # 11-frame gap
        assert gaps[1] == (21, 32)  # 12-frame gap
    
    def test_no_gaps(self):
        """Test when all gaps are below threshold."""
        audio_presence = np.array(
            [True] * 5 + [False] * 5 + [True] * 5 + [False] * 3 + [True] * 5,
            dtype=bool
        )
        
        gaps = detect_silence_gaps(audio_presence, max_gap_frames=10)
        
        assert len(gaps) == 0
    
    def test_edge_silence(self):
        """Test silence at the beginning and end."""
        # Start with silence
        audio_presence = np.array([False] * 15 + [True] * 10, dtype=bool)
        gaps = detect_silence_gaps(audio_presence, max_gap_frames=10)
        assert len(gaps) == 1
        assert gaps[0] == (0, 14)
        
        # End with silence
        audio_presence = np.array([True] * 10 + [False] * 15, dtype=bool)
        gaps = detect_silence_gaps(audio_presence, max_gap_frames=10)
        assert len(gaps) == 1
        assert gaps[0] == (10, 24)
    
    def test_empty_array(self):
        """Test handling of empty audio presence array."""
        audio_presence = np.array([], dtype=bool)
        gaps = detect_silence_gaps(audio_presence, max_gap_frames=10)
        assert len(gaps) == 0
    
    def test_all_silence(self):
        """Test when entire audio is silence."""
        audio_presence = np.array([False] * 100, dtype=bool)
        gaps = detect_silence_gaps(audio_presence, max_gap_frames=10)
        
        assert len(gaps) == 1
        assert gaps[0] == (0, 99)
    
    def test_all_speech(self):
        """Test when entire audio is speech."""
        audio_presence = np.array([True] * 100, dtype=bool)
        gaps = detect_silence_gaps(audio_presence, max_gap_frames=10)
        
        assert len(gaps) == 0


class TestValidateAudioVideoSync:
    """Test audio-video synchronization validation."""
    
    def test_valid_sync_2d_waveform(self):
        """Test validation with properly aligned 2D waveform."""
        n_frames = 100
        samples_per_frame = 640  # 16kHz / 25fps
        
        waveform = np.random.randn(n_frames, samples_per_frame).astype(np.float32)
        source_indices = np.arange(n_frames)
        
        is_valid, error_msg = validate_audio_video_sync(
            waveform, source_indices, fps=25.0, sample_rate=16000
        )
        
        assert is_valid
        assert error_msg == ""
    
    def test_valid_sync_1d_waveform(self):
        """Test validation with 1D waveform."""
        n_frames = 100
        sample_rate = 16000
        fps = 25.0
        samples_per_frame = int(sample_rate / fps)
        
        waveform = np.random.randn(n_frames * samples_per_frame).astype(np.float32)
        source_indices = np.arange(n_frames)
        
        is_valid, error_msg = validate_audio_video_sync(
            waveform, source_indices, fps=fps, sample_rate=sample_rate
        )
        
        assert is_valid
        assert error_msg == ""
    
    def test_frame_count_mismatch(self):
        """Test detection of audio/video frame count mismatch."""
        waveform = np.random.randn(100, 640).astype(np.float32)
        source_indices = np.arange(50)  # Only 50 frames
        
        is_valid, error_msg = validate_audio_video_sync(
            waveform, source_indices, fps=25.0, sample_rate=16000
        )
        
        assert not is_valid
        assert "frame count mismatch" in error_msg.lower()
    
    def test_wrong_samples_per_frame(self):
        """Test detection of incorrect samples per frame."""
        n_frames = 100
        wrong_samples = 800  # Should be 640 for 16kHz/25fps
        
        waveform = np.random.randn(n_frames, wrong_samples).astype(np.float32)
        source_indices = np.arange(n_frames)
        
        is_valid, error_msg = validate_audio_video_sync(
            waveform, source_indices, fps=25.0, sample_rate=16000
        )
        
        assert not is_valid
        assert "samples per frame mismatch" in error_msg.lower()
    
    def test_negative_source_indices(self):
        """Test detection of negative source indices."""
        waveform = np.random.randn(100, 640).astype(np.float32)
        source_indices = np.arange(100)
        source_indices[50] = -1  # Invalid
        
        is_valid, error_msg = validate_audio_video_sync(
            waveform, source_indices, fps=25.0, sample_rate=16000
        )
        
        assert not is_valid
        assert "negative" in error_msg.lower()
    
    def test_non_monotonic_indices(self):
        """Test detection of non-monotonic source indices."""
        waveform = np.random.randn(100, 640).astype(np.float32)
        source_indices = np.arange(100)
        source_indices[50], source_indices[51] = source_indices[51], source_indices[50]  # Swap
        
        is_valid, error_msg = validate_audio_video_sync(
            waveform, source_indices, fps=25.0, sample_rate=16000
        )
        
        assert not is_valid
        assert "not monotonically increasing" in error_msg.lower()
    
    def test_invalid_waveform_shape(self):
        """Test detection of invalid waveform dimensions."""
        waveform = np.random.randn(100, 640, 2).astype(np.float32)  # 3D array
        source_indices = np.arange(100)
        
        is_valid, error_msg = validate_audio_video_sync(
            waveform, source_indices, fps=25.0, sample_rate=16000
        )
        
        assert not is_valid
        assert "invalid waveform shape" in error_msg.lower()


class TestGetAudioStatistics:
    """Test audio statistics computation."""
    
    def test_basic_statistics(self):
        """Test computation of basic audio statistics."""
        # 100 frames: 60 speech, 40 silence
        audio_presence = np.array([True] * 60 + [False] * 40, dtype=bool)
        
        stats = get_audio_statistics(audio_presence, fps=25.0)
        
        assert stats['total_frames'] == 100
        assert stats['speech_frames'] == 60
        assert stats['silence_frames'] == 40
        assert stats['speech_ratio'] == 0.6
        assert stats['total_duration_sec'] == 100 / 25.0  # 4 seconds
        assert stats['speech_duration_sec'] == 60 / 25.0  # 2.4 seconds
    
    def test_all_speech(self):
        """Test statistics when all frames have speech."""
        audio_presence = np.array([True] * 100, dtype=bool)
        
        stats = get_audio_statistics(audio_presence, fps=25.0)
        
        assert stats['speech_ratio'] == 1.0
        assert stats['speech_frames'] == 100
        assert stats['silence_frames'] == 0
    
    def test_all_silence(self):
        """Test statistics when all frames are silence."""
        audio_presence = np.array([False] * 100, dtype=bool)
        
        stats = get_audio_statistics(audio_presence, fps=25.0)
        
        assert stats['speech_ratio'] == 0.0
        assert stats['speech_frames'] == 0
        assert stats['silence_frames'] == 100
    
    def test_empty_array(self):
        """Test statistics with empty array."""
        audio_presence = np.array([], dtype=bool)
        
        stats = get_audio_statistics(audio_presence, fps=25.0)
        
        assert stats['total_frames'] == 0
        assert stats['speech_ratio'] == 0.0
    
    def test_different_fps(self):
        """Test that fps affects duration calculations."""
        audio_presence = np.array([True] * 50, dtype=bool)
        
        stats_25fps = get_audio_statistics(audio_presence, fps=25.0)
        stats_30fps = get_audio_statistics(audio_presence, fps=30.0)
        
        assert stats_25fps['total_duration_sec'] > stats_30fps['total_duration_sec']
        assert stats_25fps['speech_duration_sec'] > stats_30fps['speech_duration_sec']
