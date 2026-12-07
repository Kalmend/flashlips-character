# Stage 2: Audio-to-Lips Predictor - Testing Guide

## Overview

This guide covers testing procedures for the Stage 2 Audio-to-Lips Predictor model, which predicts lip-sync latent codes (`z_lips`) from raw audio waveforms using flow matching.

**Model**: [`AudioPipeline`](../../../flash_lips/scripts/models/audio_predictor.py:228)  
**Training Script**: [`train_stage2.py`](../../../flash_lips/scripts/training/train_stage2.py:1)  
**Test Suite**: [`test_audio_predictor.py`](../../../flash_lips/scripts/tests/test_audio_predictor.py:1)

## Architecture Summary

```
Audio Waveform (16kHz mono)
    ↓
MelSpectrogramEncoder (GPU-based, differentiable)
    → 80 mel bins, 10ms hop, 25ms window
    ↓
AudioCNNEncoder (1D CNN, 4x downsampling)
    → 100Hz → 25Hz temporal resolution
    ↓
AudioEncoder Output: (B, T/4, 256)
    ↓
AudioToLipsPredictor (Flow Matching + TCN)
    → Temporal Convolutions with exponential dilation
    → Flow Matching: z_t = t·z_1 + (1-t)·z_0
    ↓
z_lips prediction: (B, T/4, 64)
```

## Component Structure

### 1. [`MelSpectrogramEncoder`](../../../flash_lips/scripts/models/audio_encoder.py:16)
- **GPU-accelerated** mel spectrogram extraction using `torchaudio.transforms.MelSpectrogram`
- **Differentiable** - gradients flow through the entire pipeline
- Normalization: mel values mapped to `[-1, 1]` using config constants `MEL_MIN_DB` and `MEL_MAX_DB`

### 2. [`AudioCNNEncoder`](../../../flash_lips/scripts/models/audio_encoder.py:101)
- 1D CNN with 4 layers: 256 → 256 → 256 → 256 channels
- 4x temporal downsampling: 100Hz (10ms hop) → 25Hz (40ms frames)
- Aligns audio features with video frame rate

### 3. [`AudioToLipsPredictor`](../../../flash_lips/scripts/models/audio_predictor.py:81)
- **Flow Matching** for smooth temporal predictions
- **Temporal Convolutional Network** with exponential dilation [1, 2, 4, 8, 16, 32]
- Causal padding to prevent future information leakage

### 4. [`AudioPipeline`](../../../flash_lips/scripts/models/audio_predictor.py:228)
- End-to-end pipeline combining all components
- Training: Uses flow matching loss
- Inference: Euler ODE integration (10 steps default)

## Automated Testing

### Running Tests

```bash
# Run all Stage 2 tests
pytest flash_lips/scripts/tests/test_audio_predictor.py -v

# Run specific test categories
pytest flash_lips/scripts/tests/test_audio_predictor.py -k "mel" -v
pytest flash_lips/scripts/tests/test_audio_predictor.py -k "flow" -v
pytest flash_lips/scripts/tests/test_audio_predictor.py -k "pipeline" -v
```

### Test Coverage

The test suite includes 33+ tests covering:

1. **Mel Spectrogram Extraction**
   - Shape validation: `(B, 80, T_mel)` where `T_mel = num_samples // hop_length`
   - Normalization to `[-1, 1]` range
   - Edge case: Audio shorter than `n_fft` (512 samples)
   - Frame count calculation accuracy

2. **Audio CNN Encoder**
   - 4x temporal downsampling
   - Output channel dimension (256)
   - Gradient flow verification

3. **Temporal Convolutions**
   - Causal padding (no future information)
   - Exponential dilation pattern
   - Receptive field coverage

4. **Flow Matching**
   - Interpolation path: `z_t = t·z_1 + (1-t)·z_0`
   - Velocity field prediction
   - Time conditioning

5. **End-to-End Pipeline**
   - Audio → z_lips prediction
   - Training mode: Flow matching loss
   - Inference mode: ODE integration
   - Batch processing
   - Different audio lengths

## Manual Testing Checklist

### 1. Data Loading & Preprocessing

- [ ] **Dataset Initialization**
  ```python
  from flash_lips.scripts.training.train_stage2 import CharacterAudioVideoDataset
  
  dataset = CharacterAudioVideoDataset(
      character_name="test_character",
      split="train",
      chunk_duration=2.0,
      cache_frames_in_memory=False
  )
  print(f"Dataset size: {len(dataset)} chunks")
  print(f"Chunk samples: {dataset.chunk_samples} (should be 32000 for 2s @ 16kHz)")
  print(f"Chunk frames: {dataset.chunk_frames} (should be 50 for 2s @ 25fps)")
  ```

- [ ] **Audio Loading from Source Videos**
  ```python
  # Test single sample
  sample = dataset[0]
  print(f"Audio shape: {sample['audio'].shape}")  # Should be (32000,)
  print(f"Frames shape: {sample['frames'].shape}")  # Should be (50, H, W, 3)
  print(f"Audio range: [{sample['audio'].min():.3f}, {sample['audio'].max():.3f}]")
  
  # Verify audio is not all zeros (real audio loaded)
  assert sample['audio'].abs().sum() > 0, "Audio is all zeros!"
  ```

- [ ] **Frame-Audio Synchronization**
  ```python
  # Check source_indices mapping
  print(f"Source indices shape: {dataset.source_indices.shape}")
  print(f"First chunk source frames: {dataset.source_indices[dataset.chunks[0]]}")
  ```

### 2. Model Architecture

- [ ] **Model Initialization**
  ```python
  from flash_lips.scripts.models.audio_predictor import AudioPipeline
  from flash_lips.scripts.models.audio_encoder import AudioEncoder
  from flash_lips.scripts.models.config import LIPS_ENCODER_CONFIG
  
  audio_encoder = AudioEncoder()
  pipeline = AudioPipeline(audio_encoder, z_lips_dim=LIPS_ENCODER_CONFIG.Z_LIPS_DIM)
  
  print(f"Total parameters: {sum(p.numel() for p in pipeline.parameters()):,}")
  ```

- [ ] **Forward Pass (Training)**
  ```python
  import torch
  
  B, T_audio = 4, 32000  # 4 samples, 2 seconds
  T_video = 50  # 2 seconds @ 25fps
  
  audio = torch.randn(B, T_audio)
  z_lips_gt = torch.randn(B, T_video, 64)
  t = torch.rand(B)
  
  pipeline.train()
  v_pred, v_target = pipeline(audio, z_lips_gt, t)
  
  print(f"v_pred shape: {v_pred.shape}")  # Should be (B, T_video, 64)
  print(f"v_target shape: {v_target.shape}")  # Should match v_pred
  ```

- [ ] **Inference (ODE Integration)**
  ```python
  pipeline.eval()
  with torch.no_grad():
      z_lips_pred = pipeline.inference(audio, n_steps=10)
  
  print(f"z_lips_pred shape: {z_lips_pred.shape}")  # Should be (B, T_video, 64)
  ```

### 3. Training Loop

- [ ] **Start Training**
  ```bash
  python -m flash_lips.scripts.training.train_stage2 \
      --character_name test_character \
      --lips_encoder_checkpoint checkpoints/lips_encoder/best_model.pt \
      --epochs 2 \
      --batch_size 4 \
      --val_interval 1
  ```

- [ ] **Monitor Logs**
  - Check TensorBoard: `tensorboard --logdir checkpoints/audio_pipeline/test_character/logs`
  - Verify training loss decreases
  - Verify validation loss correlates with training loss

- [ ] **Checkpoint Saving**
  ```python
  import torch
  
  checkpoint = torch.load("checkpoints/audio_pipeline/test_character/best_model.pt")
  print("Checkpoint keys:", checkpoint.keys())
  print(f"Epoch: {checkpoint['epoch']}")
  print(f"Val loss: {checkpoint['val_loss']:.6f}")
  ```

### 4. Inference & Benchmarking

- [ ] **Performance Benchmark**
  ```bash
  python -m flash_lips.scripts.inference.benchmark_audio \
      --duration 10.0 \
      --batch_sizes 1 4 8 16
  ```
  - Target: **> 200 FPS** for audio → z_lips prediction
  - Check latency for different batch sizes

- [ ] **Audio-to-Lips Quality**
  ```python
  # Load trained model
  checkpoint = torch.load("checkpoints/audio_pipeline/test_character/best_model.pt")
  pipeline.load_state_dict(checkpoint['audio_pipeline_state_dict'])
  pipeline.eval()
  
  # Test on validation sample
  sample = val_dataset[0]
  audio = sample['audio'].unsqueeze(0).to(device)
  
  with torch.no_grad():
      z_lips_pred = pipeline.inference(audio, n_steps=10)
  
  print(f"Predicted z_lips range: [{z_lips_pred.min():.3f}, {z_lips_pred.max():.3f}]")
  ```

### 5. Integration Testing

- [ ] **With Frozen Lips Encoder**
  ```python
  from flash_lips.scripts.models import load_lips_encoder
  
  lips_encoder, _, _ = load_lips_encoder(
      "checkpoints/lips_encoder/best_model.pt",
      device="cuda"
  )
  lips_encoder.eval()
  
  # Get ground truth from frames
  frames = sample['frames'].unsqueeze(0).to(device)
  B, T, H, W, C = frames.shape
  frames = frames.permute(0, 1, 4, 2, 3).reshape(B * T, C, H, W)
  
  with torch.no_grad():
      z_lips_gt = lips_encoder(frames).view(B, T, -1)
      z_lips_pred = pipeline.inference(audio, n_steps=10)
  
  # Compare prediction vs ground truth
  mse = torch.nn.functional.mse_loss(z_lips_pred, z_lips_gt)
  print(f"Prediction MSE: {mse.item():.6f}")
  ```

## Performance Targets

| Metric | Target | Notes |
|--------|--------|-------|
| **Throughput** | > 200 FPS | Audio → z_lips on RTX 3090 |
| **Latency** | < 50ms | Single sample (2s audio) |
| **Training Loss** | < 0.01 | Flow matching MSE loss |
| **Validation Loss** | < 0.02 | Should track training loss |

## Common Issues & Solutions

### Issue: Audio is all zeros

**Symptom**: Dataset returns silent audio, training loss doesn't decrease

**Solutions**:
1. Check `metadata.json` has correct `video_sources` paths
2. Verify source videos exist at specified paths
3. Install `librosa`: `pip install librosa`
4. Check `source_indices.npy` exists in `landmarks/` directory

### Issue: Shape mismatch errors

**Symptom**: `RuntimeError: shape mismatch` during training

**Solutions**:
1. Verify chunk_duration matches: audio samples = 16000 * duration, frames = 25 * duration
2. Check frame preprocessing: should be (B, T, H, W, C) from dataset
3. Ensure proper permutation to (B, T, C, H, W) before passing to lips encoder

### Issue: Training loss not decreasing

**Solutions**:
1. Verify lips encoder is frozen: `lips_encoder.requires_grad_(False)`
2. Check audio normalization: should be in reasonable range `[-1, 1]`
3. Reduce learning rate or increase batch size
4. Verify flow matching implementation: `v_target = z_1 - z_0`

### Issue: Out of memory (OOM)

**Solutions**:
1. Reduce batch size
2. Reduce chunk_duration (e.g., 1.5s instead of 2.0s)
3. Disable `cache_frames_in_memory` option
4. Use gradient checkpointing (not yet implemented)

## Next Steps

After Stage 2 testing:
1. **C1-5: Integration** - Combine all three stages into unified pipeline
2. **C1-6: Input Preprocessing** - Real-time audio buffering for streaming
3. **SyncNet Evaluation** - Measure lip-sync accuracy vs ground truth

## References

- Ticket: [`ticket_charspec_004_audio_predictor.md`](../../Tickets/ticket_charspec_004_audio_predictor.md)
- Stage 1 Testing: [`stage1_testing.md`](./stage1_testing.md)
- FlashLips Paper: Audio-to-lips prediction using temporal CNNs
- Flow Matching: "Flow Matching for Generative Modeling" (Lipman et al., 2023)
