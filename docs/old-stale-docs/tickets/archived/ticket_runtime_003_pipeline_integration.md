## Ticket: End-to-End Runtime Pipeline Integration

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Planned

### Objective

Integrate all runtime components (audio encoder, coefficient predictor, mouth reconstructor, compositor) into a unified, real-time capable pipeline that replaces LatentSync.

### Background

Individual components have been built:
- Mel spectrogram audio encoder (librosa-based)
- Coefficient predictor TCN (1D Temporal Convolutional Network)
- PCA mouth reconstructor (LAB color space → RGB)
- Frame compositor

This ticket combines them into a production-ready pipeline.

### Scope

1. **Pipeline Class**
   
   ```python
   class BlendshapeLipsyncPipeline:
       """
       Real-time lip-sync pipeline using basis blendshapes.
       
       Replaces LatentSync diffusion-based approach with:
       Audio → Coefficients → Linear Reconstruction → Compositing
       """
       
       def __init__(
           self,
           assets_path: str,
           predictor_path: str,
           device: str = "cuda"
       ):
           """
           Initialize pipeline.
           
           Args:
               assets_path: Path to BlendshapeVideoAssets pickle
               predictor_path: Path to trained coefficient predictor
               device: Computation device
           """
           self.device = device
           
           # Load precomputed assets
           self.assets = BlendshapeVideoAssets.load(assets_path)
           
          # Initialize components
          self.audio_encoder = MelFeatureExtractor(
              n_mels=80,
              sr=16000,
              fps=self.assets.fps
          )
          
          self.predictor = self._load_predictor(predictor_path)
          
          self.reconstructor = MouthReconstructor(
              mean=self.assets.mouth_mean,  # LAB normalized
              basis=self.assets.mouth_basis,  # LAB normalized
              device=device  # Handles LAB→RGB conversion
          )
           
           self.compositor = MouthCompositor(
               roi_config=MouthROIConfig(),
               canonical_resolution=self.assets.canonical_resolution
           )
           
           # Preload video for frame access
           self.video_frames = None
           self._video_path = None
       
      def _load_predictor(self, path: str) -> CoefficientPredictorTCN:
          """Load trained coefficient predictor (TCN model)."""
          checkpoint = torch.load(path, map_location=self.device)
          config = checkpoint['config']
          
          model = CoefficientPredictorTCN(
              audio_dim=config['audio_dim'],
              n_coefficients=config['n_coefficients'],
              hidden_channels=config.get('hidden_channels', 128),
              num_layers=config.get('num_layers', 4)
          )
          model.load_state_dict(checkpoint['model_state_dict'])
          model.to(self.device)
          model.eval()
          
          return model
   ```

2. **Inference Methods**
   
   ```python
   def process_audio(self, audio_path: str) -> np.ndarray:
       """Extract mel spectrogram features from file."""
       mel_features = self.audio_encoder.extract(audio_path)
       # Shape: (n_frames, n_mels)
       return mel_features
   
   def predict_coefficients(
       self, 
       mel_features: np.ndarray
   ) -> np.ndarray:
       """Predict coefficients for all frames using TCN."""
       # TCN handles temporal context natively via dilated convolutions
       with torch.no_grad():
           audio_tensor = torch.from_numpy(mel_features).unsqueeze(0).to(self.device)
           # Shape: (1, n_frames, n_mels)
           coefficients = self.predictor(audio_tensor)
           # Shape: (1, n_frames, n_coefficients)
       
       return coefficients.squeeze(0).cpu().numpy()
   
   def generate_frame(
       self,
       frame_idx: int,
       coefficients: np.ndarray
   ) -> np.ndarray:
       """Generate single output frame."""
       # Get original frame
       original_frame = self._get_video_frame(frame_idx)
       
       # Get face data
       face_data = self.assets.frame_face_data[frame_idx % len(self.assets.frame_face_data)]
       
       # Reconstruct mouth
       coeff_tensor = torch.from_numpy(coefficients).to(self.device)
       mouth = self.reconstructor.reconstruct(coeff_tensor)
       mouth_np = mouth.cpu().numpy()
       
       # Composite into frame
       output_frame = self.compositor.composite_frame(
           original_frame, mouth_np, face_data, blend_mode="feather"
       )
       
       return output_frame
   ```

3. **Full Video Processing**
   
   ```python
   def process_video(
       self,
       video_path: str,
       audio_path: str,
       output_path: str,
       progress_callback: Optional[Callable[[int, int], None]] = None
   ) -> str:
       """
       Process entire video with new audio.
       
       Args:
           video_path: Path to source video
           audio_path: Path to driving audio
           output_path: Path for output video
           progress_callback: Optional callback(current_frame, total_frames)
       
       Returns:
           Path to output video
       """
       import time
       
       # Load video
       self._load_video(video_path)
       
       # Process audio
       print("Processing audio...")
       audio_chunks = self.process_audio(audio_path)
       num_frames = len(audio_chunks)
       
       # Predict all coefficients
       print("Predicting coefficients...")
       start_time = time.time()
       all_coefficients = self.predict_coefficients(audio_chunks)
       coeff_time = time.time() - start_time
       print(f"Coefficient prediction: {coeff_time:.2f}s ({num_frames/coeff_time:.1f} FPS)")
       
       # Generate frames
       print("Generating frames...")
       output_frames = []
       start_time = time.time()
       
       for i in range(num_frames):
           frame = self.generate_frame(i, all_coefficients[i])
           output_frames.append(frame)
           
           if progress_callback:
               progress_callback(i + 1, num_frames)
       
       gen_time = time.time() - start_time
       print(f"Frame generation: {gen_time:.2f}s ({num_frames/gen_time:.1f} FPS)")
       
       # Write output video
       print("Writing output video...")
       self._write_video_with_audio(output_frames, audio_path, output_path)
       
       return output_path
   ```

4. **Real-Time Streaming Interface**
   
   ```python
   def stream_init(self, video_path: str) -> None:
       """Initialize for streaming mode."""
       self._load_video(video_path)
       self._frame_buffer = []
       self._coeff_buffer = []
   
   def stream_process_audio_chunk(
       self, 
       audio_samples: np.ndarray,
       sample_rate: int = 16000
   ) -> np.ndarray:
       """
       Process audio chunk and return generated frame.
       For real-time streaming use.
       
       Args:
           audio_samples: Raw audio samples
           sample_rate: Audio sample rate
       
       Returns:
           Generated video frame
       """
       # Convert audio to mel spectrogram (fast, no neural network)
       mel_frame = self.audio_encoder.extract_frame(audio_samples)
       self._mel_buffer.append(mel_frame)
       
       # Ensure buffer covers TCN receptive field
       if len(self._mel_buffer) < self.predictor.receptive_field:
           return self._get_video_frame(0)  # Return first frame while warming up
       
       # Predict coefficient using TCN
       mel_input = np.stack(list(self._mel_buffer)[-self.predictor.receptive_field:])
       with torch.no_grad():
           mel_tensor = torch.from_numpy(mel_input).unsqueeze(0).to(self.device)
           coeff = self.predictor.predict_frame(mel_tensor)
       
       # Generate and return frame
       return self.generate_frame(self._current_frame_idx, coeff.cpu().numpy())
   
   def get_latency_budget(self) -> Dict[str, float]:
       """Return timing breakdown for optimization."""
       return {
           'target_fps': self.assets.fps,
           'frame_budget_ms': 1000.0 / self.assets.fps,
           'audio_processing_ms': 5.0,  # estimated
           'coefficient_prediction_ms': 2.0,  # estimated
           'reconstruction_ms': 1.0,  # estimated
           'compositing_ms': 5.0,  # estimated
           'available_margin_ms': 27.0,  # for 25fps
       }
   ```

5. **CLI Interface**
   
   ```python
   def main():
       parser = argparse.ArgumentParser(
           description="Basis-blendshape lip-sync pipeline"
       )
       parser.add_argument('--video', required=True, help="Source video path")
       parser.add_argument('--audio', required=True, help="Driving audio path")
       parser.add_argument('--output', required=True, help="Output video path")
       parser.add_argument('--assets', required=True, help="Video assets path")
       parser.add_argument('--predictor', required=True, help="Coefficient predictor path")
       parser.add_argument('--device', default="cuda", help="Computation device")
       parser.add_argument('--benchmark', action='store_true', help="Run benchmarks")
       
       args = parser.parse_args()
       
       pipeline = BlendshapeLipsyncPipeline(
           assets_path=args.assets,
           predictor_path=args.predictor,
           device=args.device
       )
       
       if args.benchmark:
           benchmark_results = pipeline.benchmark()
           print(json.dumps(benchmark_results, indent=2))
       
       output = pipeline.process_video(
           args.video, args.audio, args.output,
           progress_callback=lambda cur, tot: print(f"\rProgress: {cur}/{tot}", end="")
       )
       
       print(f"\nOutput saved to: {output}")
   ```

6. **Automated Tests** ⚠️ Required
   - `BlendshapeLipsyncPipeline.__init__()`:
     - Loads all components correctly
     - Handles missing files gracefully
   - `process_audio()`:
     - Returns correct number of chunks
   - `predict_coefficients()`:
     - Output shape matches audio length
   - `generate_frame()`:
     - Returns valid frame
   - `process_video()`:
     - End-to-end produces playable video
     - Audio is synced

### Out of Scope

- Web API / REST interface
- Multi-GPU distribution
- Model hot-swapping

### Deliverables

All paths relative to `flash_lips/` project folder:

- `scripts/runtime/pipeline.py` — Main pipeline class
- `scripts/runtime/__main__.py` — CLI entrypoint
- `scripts/tests/test_pipeline.py` — Integration tests
- Example usage documentation

### Acceptance Criteria

- [ ] End-to-end pipeline produces output video
- [ ] Total processing achieves ≥25 FPS
- [ ] Audio-video sync is correct
- [ ] Memory usage stays <2GB VRAM
- [ ] CLI interface works
- [ ] Integration tests pass

### Technical Notes

**Performance Profiling**
```python
import torch.profiler

def profile_pipeline(pipeline, video_path, audio_path):
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
    ) as prof:
        pipeline.process_video(video_path, audio_path, "temp_output.mp4")
    
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

**Video I/O Optimization**
```python
# Use ffmpeg-python for efficient video writing
# Avoid frame-by-frame cv2.VideoWriter if possible

import ffmpeg

def write_video_fast(frames, audio_path, output_path, fps=25):
    process = (
        ffmpeg
        .input('pipe:', format='rawvideo', pix_fmt='rgb24', s=f'{W}x{H}', r=fps)
        .output(ffmpeg.input(audio_path), output_path, vcodec='libx264', acodec='aac')
        .run_async(pipe_stdin=True)
    )
    
    for frame in frames:
        process.stdin.write(frame.tobytes())
    
    process.stdin.close()
    process.wait()
```

### Dependencies

- `ticket_audio_002_tcn_model.md` — TCN coefficient predictor
- `ticket_runtime_001_reconstruction.md` — PCA mouth reconstructor
- `ticket_runtime_002_compositing.md` — Frame compositor
- librosa for mel spectrogram extraction
- ffmpeg for video I/O

### References

- LatentSync pipeline (reference): `latent_sync_condense/scripts/inference/optimized_lipsync_pipeline.py`
- `epic_flash_lips.md`

---

## Implementation Notes

<!-- Fill this section when complete -->

