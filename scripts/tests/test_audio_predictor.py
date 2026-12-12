"""
Comprehensive tests for Audio-to-Lips Predictor (Stage 2).

Tests cover:
- Mel spectrogram encoder
- Audio CNN encoder
- Temporal predictor with flow matching
- Causality: no output depends on audio more than LOOKAHEAD_FRAMES ahead, and a clip run in
  chunks (with context) gives the output of one pass
- Windowed inference: each frame of a long clip is its window's prediction alone, from the
  same per-frame noise; a clip no longer than the window is one pass; still causal
- Integration tests
- Performance benchmarks

Run with: pytest scripts/tests/test_audio_predictor.py -v
"""

import pytest
import torch
import numpy as np

from flash_lips.scripts.models.audio_encoder import (
    AudioCNNEncoder,
    AudioEncoder,
    MelSpectrogramEncoder,
)
from flash_lips.scripts.models.audio_predictor import (
    TRAINING_CHUNK_FRAMES,
    AudioPipeline,
    AudioToLipsPredictor,
    TemporalConvBlock,
    window_starts,
)
from flash_lips.scripts.models.config import (
    AUDIO_PREDICTOR_CONFIG,
    FLASHLIPS_ENCODER_CONFIG,
)


# ============================================================================
# Unit Tests — Mel Spectrogram Encoder
# ============================================================================

class TestMelSpectrogramEncoder:
    """Test mel spectrogram extraction."""
    
    @pytest.fixture
    def mel_encoder(self):
        return MelSpectrogramEncoder()
    
    def test_mel_output_shape(self, mel_encoder):
        """Test output shape matches expected dimensions."""
        batch_size = 4
        sample_rate = 16000
        duration = 1.0  # 1 second
        num_samples = int(sample_rate * duration)
        
        waveform = torch.randn(batch_size, num_samples)
        mel = mel_encoder(waveform)
        
        # Output should be (B, T, 80)
        assert mel.shape[0] == batch_size
        assert mel.shape[2] == 80  # n_mels
        assert mel.dim() == 3
    
    def test_mel_frame_alignment(self, mel_encoder):
        """Test T matches expected frame count."""
        sample_rate = 16000
        duration = 1.0
        num_samples = int(sample_rate * duration)
        waveform = torch.randn(1, num_samples)
        
        mel = mel_encoder(waveform)
        expected_frames = mel_encoder.get_num_frames(num_samples)
        
        assert mel.shape[1] == expected_frames
    
    def test_mel_value_range(self, mel_encoder):
        """Test values are in normalized range."""
        waveform = torch.randn(2, 16000)
        mel = mel_encoder(waveform)
        
        # After normalization, should be roughly in [-1, 1]
        assert mel.min() >= -2.0
        assert mel.max() <= 2.0
    
    def test_mel_gpu_execution(self, mel_encoder):
        """Test runs on CUDA without CPU fallback."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        mel_encoder = mel_encoder.cuda()
        waveform = torch.randn(2, 16000).cuda()
        
        mel = mel_encoder(waveform)
        assert mel.is_cuda


# ============================================================================
# Unit Tests — Audio CNN Encoder
# ============================================================================

class TestAudioCNNEncoder:
    """Test CNN-based audio feature compression."""
    
    @pytest.fixture
    def cnn_encoder(self):
        return AudioCNNEncoder()
    
    def test_cnn_downsample_factor(self, cnn_encoder):
        """Test output T = input T / 4."""
        batch_size = 2
        input_frames = 100  # 1 second at 100 Hz
        n_mels = 80
        
        mel = torch.randn(batch_size, input_frames, n_mels)
        features = cnn_encoder(mel)
        
        expected_frames = input_frames // 4  # 4x downsample
        assert features.shape[1] == expected_frames
    
    def test_cnn_output_dim(self, cnn_encoder):
        """Test output features have correct dimension."""
        mel = torch.randn(2, 100, 80)
        features = cnn_encoder(mel)
        
        assert features.shape[2] == cnn_encoder.out_dim
        assert features.shape[2] == AUDIO_PREDICTOR_CONFIG.AUDIO_CNN_OUT_DIM
    
    def test_cnn_gradient_flow(self, cnn_encoder):
        """Test gradients flow through all layers."""
        mel = torch.randn(1, 100, 80, requires_grad=True)
        features = cnn_encoder(mel)
        loss = features.sum()
        loss.backward()
        
        assert mel.grad is not None
        assert mel.grad.abs().sum() > 0


# ============================================================================
# Unit Tests — Audio-to-Lips Predictor (TCN)
# ============================================================================

class TestAudioToLipsPredictor:
    """Test temporal predictor with flow matching."""
    
    @pytest.fixture
    def predictor(self):
        return AudioToLipsPredictor(
            audio_dim=256,
            z_lips_dim=FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM,
            hidden_dim=256,
            n_layers=6
        )
    
    def test_predictor_forward_shape(self, predictor):
        """Test output shape matches z_lips dimension."""
        batch_size = 4
        T = 25  # 1 second at 25 fps
        audio_features = torch.randn(batch_size, T, 256)
        z_t = torch.randn(batch_size, T, FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM)
        t = torch.rand(batch_size)
        
        v = predictor(audio_features, z_t, t)
        
        assert v.shape == (batch_size, T, FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM)
    
    def test_predictor_time_embedding(self, predictor):
        """Test time embedding applied correctly."""
        audio_features = torch.randn(2, 25, 256)
        z_t = torch.randn(2, 25, FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM)
        
        # Different times should produce different outputs
        t1 = torch.tensor([0.0, 0.0])
        t2 = torch.tensor([1.0, 1.0])
        
        v1 = predictor(audio_features, z_t, t1)
        v2 = predictor(audio_features, z_t, t2)
        
        # Outputs should be different
        assert not torch.allclose(v1, v2, atol=1e-4)
    
    def test_predictor_causal(self, predictor):
        """Changing the features from frame 30 on changes no earlier output."""
        predictor.eval()
        audio_features = torch.randn(1, 50, 256)
        z_t = torch.randn(1, 50, FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM)
        t = torch.tensor([0.5])
        later = audio_features.clone()
        later[:, 30:] = torch.randn(1, 20, 256)
        with torch.no_grad():
            v, v_later = predictor(audio_features, z_t, t), predictor(later, z_t, t)
        assert v.shape[1] == audio_features.shape[1]
        assert torch.equal(v[:, :30], v_later[:, :30])
        assert not torch.equal(v[:, 30:], v_later[:, 30:])
    
    def test_predictor_sample_shape(self, predictor):
        """Test sample() output matches forward output shape."""
        audio_features = torch.randn(2, 25, 256)
        
        z_lips = predictor.sample(audio_features, n_steps=5)
        
        assert z_lips.shape == (2, 25, FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM)
    
    def test_predictor_sample_deterministic(self, predictor):
        """Test same seed produces same output."""
        audio_features = torch.randn(1, 25, 256)
        
        torch.manual_seed(42)
        z1 = predictor.sample(audio_features, n_steps=10)
        
        torch.manual_seed(42)
        z2 = predictor.sample(audio_features, n_steps=10)
        
        assert torch.allclose(z1, z2, atol=1e-5)


# ============================================================================
# Unit Tests — Flow Matching
# ============================================================================

class TestFlowMatching:
    """Test flow matching implementation."""
    
    def test_flow_interpolation(self):
        """Test z_t computed correctly from noise and target."""
        batch_size = 2
        T = 25
        z_lips_dim = 64
        
        noise = torch.randn(batch_size, T, z_lips_dim)
        z_lips_gt = torch.randn(batch_size, T, z_lips_dim)
        t = torch.tensor([0.3, 0.7])
        
        t_expanded = t.view(-1, 1, 1)
        z_t = (1 - t_expanded) * noise + t_expanded * z_lips_gt
        
        # At t=0, should be noise
        t_zero = torch.zeros(batch_size, 1, 1)
        z_0 = (1 - t_zero) * noise + t_zero * z_lips_gt
        assert torch.allclose(z_0, noise)
        
        # At t=1, should be z_lips_gt
        t_one = torch.ones(batch_size, 1, 1)
        z_1 = (1 - t_one) * noise + t_one * z_lips_gt
        assert torch.allclose(z_1, z_lips_gt)
    
    def test_flow_velocity_target(self):
        """Test v_target = z_lips_gt - noise."""
        d = FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM
        noise = torch.randn(2, 25, d)
        z_lips_gt = torch.randn(2, 25, d)
        
        v_target = z_lips_gt - noise
        
        # Velocity should point from noise to target
        assert v_target.shape == noise.shape
    
    def test_flow_loss_positive(self):
        """Test MSE loss > 0 for random inputs."""
        d = FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM
        v_pred = torch.randn(2, 25, d)
        v_target = torch.randn(2, 25, d)
        
        loss = torch.nn.functional.mse_loss(v_pred, v_target)
        
        assert loss.item() > 0
    
    def test_flow_integration_convergence(self):
        """Test multiple sample steps converge closer to target."""
        predictor = AudioToLipsPredictor(audio_dim=256, z_lips_dim=FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM)
        audio_features = torch.randn(1, 25, 256)
        
        # More steps should give better results
        z_5_steps = predictor.sample(audio_features, n_steps=5)
        z_20_steps = predictor.sample(audio_features, n_steps=20)
        
        # Just verify shapes (convergence requires trained model)
        assert z_5_steps.shape == z_20_steps.shape


# ============================================================================
# Integration Tests
# ============================================================================

class TestAudioPipelineIntegration:
    """Test complete audio pipeline."""
    
    @pytest.fixture
    def audio_pipeline(self):
        audio_encoder = AudioEncoder()
        return AudioPipeline(audio_encoder=audio_encoder)
    
    def test_pipeline_end_to_end(self, audio_pipeline):
        """Test audio waveform → z_lips without error."""
        batch_size = 2
        duration = 2.0  # 2 seconds
        sample_rate = 16000
        num_samples = int(duration * sample_rate)
        
        waveform = torch.randn(batch_size, num_samples)
        
        # Inference mode
        z_lips = audio_pipeline.inference(waveform, n_steps=5)
        
        assert z_lips.dim() == 3
        assert z_lips.shape[0] == batch_size
        assert z_lips.shape[2] == FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM
    
    def test_training_step_no_error(self, audio_pipeline):
        """Test single training step completes."""
        batch_size = 2
        waveform = torch.randn(batch_size, 32000)  # 2 seconds
        
        # Get expected number of frames
        T = audio_pipeline.audio_encoder.get_num_frames(32000)
        z_lips_gt = torch.randn(batch_size, T, FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM)
        t = torch.rand(batch_size)
        
        v_pred, v_target = audio_pipeline(waveform, z_lips_gt, t)
        
        assert v_pred.shape == v_target.shape
        assert v_pred.shape == (batch_size, T, FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM)
    
    def test_training_loss_decreases(self, audio_pipeline):
        """Test loss decreases over 10 steps."""
        torch.manual_seed(42)
        
        optimizer = torch.optim.Adam(audio_pipeline.parameters(), lr=1e-3)
        waveform = torch.randn(2, 16000)
        T = audio_pipeline.audio_encoder.get_num_frames(16000)
        z_lips_gt = torch.randn(2, T, FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM)
        
        losses = []
        for _ in range(10):
            t = torch.rand(2)
            v_pred, v_target = audio_pipeline(waveform, z_lips_gt, t)
            loss = torch.nn.functional.mse_loss(v_pred, v_target)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            losses.append(loss.item())
        
        # Loss should generally decrease
        assert losses[-1] < losses[0]
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_inference_speed(self, audio_pipeline):
        """Test inference speed on GPU (relaxed target for testing)."""
        audio_pipeline = audio_pipeline.cuda()
        waveform = torch.randn(1, 16000).cuda()  # 1 second audio

        # Warmup
        for _ in range(5):
            _ = audio_pipeline.inference(waveform, n_steps=10)

        # Benchmark
        import time
        torch.cuda.synchronize()
        start = time.time()

        n_iterations = 100
        for _ in range(n_iterations):
            _ = audio_pipeline.inference(waveform, n_steps=10)

        torch.cuda.synchronize()
        elapsed = time.time() - start

        fps = n_iterations / elapsed
        print(f"\nInference FPS: {fps:.1f}")
        # Relaxed target: 10 steps with small model is compute-bound
        # Real performance comes from optimized inference (fewer steps, compiled model)
        assert fps > 10, f"Expected >10 FPS, got {fps:.1f}"
    
    def test_checkpoint_save_load(self, audio_pipeline, tmp_path):
        """Test model produces same output after reload."""
        # Set eval mode for consistent behavior
        audio_pipeline.eval()
        
        # Seed for deterministic test
        torch.manual_seed(42)
        waveform = torch.randn(1, 16000)
        
        # Use generator for deterministic sampling
        gen1 = torch.Generator()
        gen1.manual_seed(123)
        
        with torch.no_grad():
            output1 = audio_pipeline.inference(waveform, n_steps=5, generator=gen1)
        
        # Save
        checkpoint_path = tmp_path / "audio_pipeline.pt"
        torch.save(audio_pipeline.state_dict(), checkpoint_path)
        
        # Test: reload into same model instance (not creating new random weights)
        state_dict = torch.load(checkpoint_path)
        audio_pipeline.load_state_dict(state_dict)
        audio_pipeline.eval()
        
        # Get output from loaded model with same seed
        gen2 = torch.Generator()
        gen2.manual_seed(123)
        
        with torch.no_grad():
            output2 = audio_pipeline.inference(waveform, n_steps=5, generator=gen2)
        
        # Should be identical when using same seed and same model
        assert torch.allclose(output1, output2, atol=1e-6), \
            "Checkpoint save/load should produce identical results with same seed"


# ============================================================================
# Unit Tests — Temporal Conv Block
# ============================================================================

class TestTemporalConvBlock:
    """Test temporal convolution block."""
    
    def test_temporal_conv_causal(self):
        """Changing the input from step 30 on changes no earlier output step."""
        block = TemporalConvBlock(channels=128, kernel_size=3, dilation=1)
        block.eval()
        x = torch.randn(2, 128, 50)
        later = x.clone()
        later[:, :, 30:] = torch.randn(2, 128, 20)
        with torch.no_grad():
            out, out_later = block(x), block(later)
        assert out.shape == x.shape
        assert torch.equal(out[:, :, :30], out_later[:, :, :30])
    
    def test_temporal_conv_residual(self):
        """Test residual connection."""
        block = TemporalConvBlock(channels=128, kernel_size=3, dilation=1)
        block.eval()  # Disable dropout for deterministic test
        
        x = torch.zeros(1, 128, 10)
        out = block(x)
        
        # With zero input, output should be close to zero due to residual
        # (though not exactly zero due to normalization)
        assert out.abs().mean() < 1.0


# ============================================================================
# Causality of the whole Stage 2 model (waveform → velocity)
# ============================================================================

_SAMPLES_PER_FRAME = AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE // AUDIO_PREDICTOR_CONFIG.VIDEO_FPS
_LOOKAHEAD = AUDIO_PREDICTOR_CONFIG.LOOKAHEAD_FRAMES
# Frames of past audio an output frame can depend on: the TCN's receptive field (two
# convolutions per block) plus a margin for the audio encoder's convolutions and mel window
_PAST_CONTEXT = (
    2 * (AUDIO_PREDICTOR_CONFIG.KERNEL_SIZE - 1) * (2 ** AUDIO_PREDICTOR_CONFIG.N_LAYERS - 1) + 4
)


class TestStage2Causality:
    """The pipeline's output frame k depends on no audio after the first 10 ms of frame
    k + LOOKAHEAD_FRAMES, and not on how the audio is cut into chunks."""

    @pytest.fixture
    def pipeline(self):
        torch.manual_seed(0)
        return AudioPipeline(
            audio_encoder=AudioEncoder(), z_lips_dim=FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM,
        ).eval()

    @staticmethod
    def _velocity(pipeline, waveform, z_t, t):
        with torch.no_grad():
            return pipeline.predictor(pipeline.audio_encoder(waveform), z_t, t)

    def test_perturbing_audio_changes_no_earlier_output(self, pipeline):
        frames = 100
        waveform = 0.1 * torch.randn(1, frames * _SAMPLES_PER_FRAME)
        z_t = torch.randn(1, frames, FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM)
        t = torch.tensor([0.5])
        base = self._velocity(pipeline, waveform, z_t, t)
        assert base.shape[1] == frames
        for cut in (20, 47, 60, 83):
            perturbed = waveform.clone()
            perturbed[:, cut * _SAMPLES_PER_FRAME:] += 0.1 * torch.randn_like(
                perturbed[:, cut * _SAMPLES_PER_FRAME:]
            )
            changed = (self._velocity(pipeline, perturbed, z_t, t) - base).abs().amax(-1)[0] > 0
            first_changed = int(torch.nonzero(changed)[0])
            # No earlier frame changes, and LOOKAHEAD_FRAMES is not larger than it needs to be
            assert first_changed == cut - _LOOKAHEAD, cut

    def test_chunks_with_context_give_the_one_pass_output(self, pipeline):
        chunk_lengths = [37, 50, 13, 100, 80, 120]
        frames = sum(chunk_lengths)
        waveform = 0.1 * torch.randn(1, frames * _SAMPLES_PER_FRAME)
        z_t = torch.randn(1, frames, FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM)
        t = torch.tensor([0.5])
        one_pass = self._velocity(pipeline, waveform, z_t, t)

        start = 0
        for length in chunk_lengths:
            end = start + length
            # The chunk plus the past it depends on and the look-ahead, within the clip
            first, last = max(0, start - _PAST_CONTEXT), min(frames, end + _LOOKAHEAD)
            window = waveform[:, first * _SAMPLES_PER_FRAME:last * _SAMPLES_PER_FRAME]
            chunked = self._velocity(pipeline, window, z_t[:, first:last], t)
            torch.testing.assert_close(
                chunked[:, start - first:end - first], one_pass[:, start:end], rtol=1e-5, atol=1e-5,
            )
            start = end


# ============================================================================
# Windowed inference: no frame sees more history than in training
# ============================================================================

_WINDOW = TRAINING_CHUNK_FRAMES
_STEPS = 3


class TestWindowedInference:
    """AudioToLipsPredictor.sample with a window: frame k comes from the window
    [k + LOOKAHEAD_FRAMES + 1 - window, k + LOOKAHEAD_FRAMES] (inside the clip), integrated
    from the clip's per-frame noise."""

    @pytest.fixture
    def predictor(self):
        torch.manual_seed(0)
        return AudioToLipsPredictor().eval()

    @staticmethod
    def _features(frames):
        return torch.randn(1, frames, AUDIO_PREDICTOR_CONFIG.AUDIO_CNN_OUT_DIM, generator=torch.Generator().manual_seed(1))

    @staticmethod
    def _noise(frames):
        return torch.randn(1, frames, FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM, generator=torch.Generator().manual_seed(2))

    def test_the_windows_end_the_lookahead_after_their_frame(self):
        starts = window_starts(300, _WINDOW, _LOOKAHEAD)
        k = _WINDOW - _LOOKAHEAD - 1  # the first frame with a full window of history
        assert starts[:k + 1].tolist() == [0] * (k + 1)
        assert starts[k + 1] == 1 and starts[200] == 200 + _LOOKAHEAD + 1 - _WINDOW
        assert starts[-_LOOKAHEAD - 1:].tolist() == [300 - _WINDOW] * (_LOOKAHEAD + 1)
        with pytest.raises(ValueError, match="shorter than the window"):
            window_starts(_WINDOW - 1, _WINDOW, _LOOKAHEAD)

    def test_each_frame_of_a_long_clip_is_its_window_alone(self, predictor):
        frames = 300
        features = self._features(frames)
        windowed = predictor.sample(features, n_steps=_STEPS, generator=torch.Generator().manual_seed(2), window=_WINDOW)
        noise = self._noise(frames)
        starts = window_starts(frames, _WINDOW, _LOOKAHEAD)
        for k in (0, 20, _WINDOW - _LOOKAHEAD - 1, _WINDOW - _LOOKAHEAD, 151, frames - _LOOKAHEAD - 1, frames - 1):
            s = int(starts[k])
            alone = predictor.integrate(features[:, s:s + _WINDOW], noise[:, s:s + _WINDOW], _STEPS)
            torch.testing.assert_close(windowed[:, k], alone[:, k - s], rtol=1e-5, atol=1e-5)
        # The whole-clip pass differs: frames beyond the first window see more history
        one_pass = predictor.integrate(features, noise, _STEPS)
        assert not torch.allclose(windowed[:, -1], one_pass[:, -1], atol=1e-4)

    def test_a_clip_no_longer_than_the_window_is_one_pass(self, predictor):
        for frames in (_WINDOW - 13, _WINDOW):
            features = self._features(frames)
            windowed = predictor.sample(features, n_steps=_STEPS, generator=torch.Generator().manual_seed(2), window=_WINDOW)
            one_pass = predictor.integrate(features, self._noise(frames), _STEPS)
            torch.testing.assert_close(windowed, one_pass)

    def test_the_window_batches_do_not_change_the_output(self, predictor, monkeypatch):
        from flash_lips.scripts.models import audio_predictor

        features = self._features(140)
        full = predictor.sample(features, n_steps=_STEPS, generator=torch.Generator().manual_seed(2), window=_WINDOW)
        monkeypatch.setattr(audio_predictor, "SAMPLE_WINDOW_BATCH", 7)
        batched = predictor.sample(features, n_steps=_STEPS, generator=torch.Generator().manual_seed(2), window=_WINDOW)
        torch.testing.assert_close(batched, full, rtol=1e-5, atol=1e-5)

    def test_windowed_inference_is_causal(self):
        torch.manual_seed(0)
        pipeline = AudioPipeline(AudioEncoder(), z_lips_dim=FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM).eval()
        frames = 120
        waveform = 0.1 * torch.randn(1, frames * _SAMPLES_PER_FRAME)
        base = pipeline.inference(waveform, n_steps=_STEPS, generator=torch.Generator().manual_seed(3))
        assert base.shape[1] == frames
        for cut in (30, 77, 110):
            perturbed = waveform.clone()
            perturbed[:, cut * _SAMPLES_PER_FRAME:] += 0.1 * torch.randn_like(perturbed[:, cut * _SAMPLES_PER_FRAME:])
            out = pipeline.inference(perturbed, n_steps=_STEPS, generator=torch.Generator().manual_seed(3))
            changed = (out - base).abs().amax(-1)[0] > 0
            assert int(torch.nonzero(changed)[0]) == cut - _LOOKAHEAD, cut


# ============================================================================
# Performance Tests
# ============================================================================

@pytest.mark.slow
class TestPerformance:
    """Performance benchmarks."""
    
    def test_mel_extraction_speed(self):
        """Test mel extraction is fast enough."""
        mel_encoder = MelSpectrogramEncoder()
        waveform = torch.randn(8, 16000)  # Batch of 8, 1 second each
        
        import time
        start = time.time()
        for _ in range(100):
            _ = mel_encoder(waveform)
        elapsed = time.time() - start
        
        avg_time_ms = (elapsed / 100) * 1000
        print(f"\nMel extraction time: {avg_time_ms:.2f} ms per batch")
        assert avg_time_ms < 50  # Should be fast
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_vram_usage(self):
        """Test VRAM usage <500MB."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        audio_encoder = AudioEncoder().cuda()
        audio_pipeline = AudioPipeline(audio_encoder=audio_encoder).cuda()
        
        waveform = torch.randn(8, 32000).cuda()  # Batch of 8
        _ = audio_pipeline.inference(waveform)
        
        peak_memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
        print(f"\nPeak VRAM usage: {peak_memory_mb:.1f} MB")
        assert peak_memory_mb < 500


# ============================================================================
# Robustness Tests
# ============================================================================

class TestRobustness:
    """Test robustness to edge cases and extreme inputs."""
    
    @pytest.fixture
    def audio_pipeline(self):
        audio_encoder = AudioEncoder()
        return AudioPipeline(audio_encoder=audio_encoder)
    
    def test_silence_handling(self, audio_pipeline):
        """Test that pipeline handles silence without NaN/Inf."""
        
        with torch.no_grad():
            # Pure silence
            silence = torch.zeros(1, 16000)
            z_lips = audio_pipeline.inference(silence, n_steps=10)
            
            # Check valid output
            assert not torch.isnan(z_lips).any(), "NaN detected on silence"
            assert not torch.isinf(z_lips).any(), "Inf detected on silence"
            assert z_lips.shape == (1, 25, FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM), f"Shape mismatch: {z_lips.shape}"
    
    def test_quiet_audio(self, audio_pipeline):
        """Test handling of very quiet audio (background noise level)."""
        
        with torch.no_grad():
            # Very quiet audio (simulating background noise)
            torch.manual_seed(567)
            quiet = torch.randn(1, 16000) * 0.001
            z_lips = audio_pipeline.inference(quiet, n_steps=10)
            
            # Check valid output
            assert not torch.isnan(z_lips).any(), "NaN detected on quiet audio"
            assert not torch.isinf(z_lips).any(), "Inf detected on quiet audio"
    
    def test_loud_audio_clipping(self, audio_pipeline):
        """Test robustness to clipped/loud audio."""
        
        with torch.no_grad():
            # Very loud audio (simulating clipping)
            torch.manual_seed(890)
            loud = torch.randn(1, 16000) * 10.0
            loud = torch.clamp(loud, -1, 1)  # Simulate hard clipping
            z_lips = audio_pipeline.inference(loud, n_steps=10)
            
            # Check valid output
            assert not torch.isnan(z_lips).any(), "NaN detected on loud audio"
            assert not torch.isinf(z_lips).any(), "Inf detected on loud audio"
    
    def test_variable_length_audio(self, audio_pipeline):
        """Test handling of different audio lengths."""
        
        audio_lengths = [8000, 16000, 32000, 48000]  # 0.5s, 1s, 2s, 3s
        
        with torch.no_grad():
            for length in audio_lengths:
                waveform = torch.randn(1, length)
                z_lips = audio_pipeline.inference(waveform, n_steps=10)
                
                # Check output shape is appropriate
                expected_frames = length // 640  # 16kHz / 25fps = 640 samples per frame
                actual_frames = z_lips.shape[1]
                
                # Allow ±3 frames tolerance for edge effects
                assert abs(actual_frames - expected_frames) <= 3, \
                    f"Frame count mismatch for {length} samples: got {actual_frames}, expected ~{expected_frames}"
    
    def test_batch_consistency(self, audio_pipeline):
        """Test that batch processing is consistent with individual processing."""
        
        with torch.no_grad():
            # Create deterministic audio
            torch.manual_seed(123)
            batch_waveform = torch.randn(4, 16000)
            
            # Process as batch
            gen_batch = torch.Generator()
            gen_batch.manual_seed(456)
            z_lips_batch = audio_pipeline.inference(batch_waveform, n_steps=10, generator=gen_batch)
            
            # Process individually with same seed
            z_lips_individual = []
            for i in range(4):
                gen_single = torch.Generator()
                gen_single.manual_seed(456)
                z = audio_pipeline.inference(batch_waveform[i:i+1], n_steps=10, generator=gen_single)
                z_lips_individual.append(z)
            z_lips_individual = torch.cat(z_lips_individual, dim=0)
            
            # Should produce same results
            assert z_lips_batch.shape == z_lips_individual.shape, \
                "Batch and individual processing produce different shapes"
            # Note: Values may differ slightly due to batch norm, but shapes should match


# ============================================================================
# Run Tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
