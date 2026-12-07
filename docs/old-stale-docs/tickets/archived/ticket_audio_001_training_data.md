## Ticket: Audio→Coefficient Training Data Generation

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Planned

### Objective

Generate paired training data (mel spectrogram features, PCA coefficients) by projecting the source video's mouth shapes onto the PCA basis. This data trains the coefficient predictor TCN.

### Background

The source video provides ground-truth lip movements synchronized with audio. By projecting each frame's mouth onto the PCA basis, we get the "correct" coefficients for each audio frame. This creates supervised training pairs.

### Scope

1. **Coefficient Extraction from Source Video**
   - Load PCA basis and source video
   - For each frame with a face, extract mouth and project to coefficients
   - Store coefficients aligned with audio features
   
   ```python
   def extract_ground_truth_coefficients(
       video_path: str,
       assets: BlendshapeVideoAssets,
       fps: float = 25.0
   ) -> np.ndarray:
       """
       Extract PCA coefficients for each frame.
       
       Returns:
           coefficients: Shape (N_frames, K) where K is basis size
       """
       extractor = MouthExtractor(MouthROIConfig())
       coefficients = []
       
       for frame_idx, face_data in enumerate(assets.frame_face_data):
           if not face_data.has_face:
               # Interpolate or use neutral (zeros)
               if coefficients:
                   coefficients.append(coefficients[-1])  # Hold previous
               else:
                   coefficients.append(np.zeros(assets.mouth_basis.shape[0]))
               continue
           
           # Extract mouth
           frame = read_frame(video_path, frame_idx)
           mouth = extractor.extract_mouth(frame, face_data.affine_to_canonical)
           mouth_flat = mouth.astype(np.float32).flatten() / 255.0
           
           # Project to PCA space
           mean_flat = assets.mouth_mean.flatten()
           basis_flat = assets.mouth_basis.reshape(assets.mouth_basis.shape[0], -1)
           coeff = (mouth_flat - mean_flat) @ basis_flat.T
           coefficients.append(coeff)
       
       return np.stack(coefficients)
   ```

2. **Audio Feature Alignment**
   - Extract mel spectrogram using librosa (no Whisper dependency)
   - Align to video frame rate (hop_length calculated from fps)
   - Simple, fast, directly correlates with lip shape
   
   ```python
   def extract_aligned_audio_features(
       video_path: str,  # Use video's audio track
       fps: float = 25.0,
       n_mels: int = 80,
       sr: int = 16000
   ) -> np.ndarray:
       """
       Extract mel spectrogram features aligned to video frames.
       
       Returns:
           audio_features: Shape (N_frames, n_mels)
       """
       import librosa
       import subprocess
       import tempfile
       
       # Extract audio from video using ffmpeg
       with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
           audio_path = f.name
       subprocess.run([
           'ffmpeg', '-y', '-i', video_path,
           '-ar', str(sr), '-ac', '1', audio_path
       ], capture_output=True)
       
       # Load audio
       y, _ = librosa.load(audio_path, sr=sr)
       
       # Calculate hop_length for target fps
       # hop_length = samples between frames = sr / fps
       hop_length = int(sr / fps)
       
       # Extract mel spectrogram
       mel = librosa.feature.melspectrogram(
           y=y, sr=sr, n_mels=n_mels, hop_length=hop_length
       )
       mel_db = librosa.power_to_db(mel, ref=np.max)
       
       # Transpose to (n_frames, n_mels)
       audio_features = mel_db.T
       
       # Normalize to [-1, 1] range
       audio_features = (audio_features + 80) / 80  # Typical mel_db range is [-80, 0]
       
       return audio_features
   ```

3. **Training Dataset Creation**
   - Pair audio features with coefficients (frame-aligned)
   - TCN handles temporal context natively via dilated convolutions
   - Split into train/validation **sequences** (not individual frames)
   
   ```python
   @dataclass
   class CoefficientTrainingData:
       """Training data for coefficient predictor TCN."""
       
       # Input features - full sequences for TCN
       audio_features: np.ndarray  # (N_total_frames, audio_dim)
       
       # Target coefficients - aligned with audio
       target_coefficients: np.ndarray  # (N_total_frames, K)
       
       # Metadata
       video_source: str
       fps: float
       audio_dim: int
       n_coefficients: int
       
       def to_sequence_dataset(
           self, 
           sequence_length: int = 64
       ) -> torch.utils.data.Dataset:
           """
           Convert to PyTorch dataset with fixed-length sequences.
           TCN processes sequences, not individual frames.
           """
           return SequenceDataset(
               self.audio_features,
               self.target_coefficients,
               sequence_length=sequence_length
           )
       
       def split(self, val_ratio: float = 0.1) -> Tuple['CoefficientTrainingData', 'CoefficientTrainingData']:
           """
           Split into train/validation sets.
           Split at sequence boundaries to avoid leakage.
           """
           n_frames = len(self.audio_features)
           split_idx = int(n_frames * (1 - val_ratio))
           
           train = CoefficientTrainingData(
               audio_features=self.audio_features[:split_idx],
               target_coefficients=self.target_coefficients[:split_idx],
               video_source=self.video_source,
               fps=self.fps,
               audio_dim=self.audio_dim,
               n_coefficients=self.n_coefficients
           )
           val = CoefficientTrainingData(
               audio_features=self.audio_features[split_idx:],
               target_coefficients=self.target_coefficients[split_idx:],
               video_source=self.video_source,
               fps=self.fps,
               audio_dim=self.audio_dim,
               n_coefficients=self.n_coefficients
           )
           return train, val
   ```

4. **Sequence Dataset for TCN**
   - TCN processes fixed-length sequences
   - Dilated convolutions provide implicit temporal context
   - No explicit context windowing needed
   
   ```python
   class SequenceDataset(torch.utils.data.Dataset):
       """Dataset that returns fixed-length sequences for TCN training."""
       
       def __init__(
           self,
           mel_features: np.ndarray,  # (total_frames, mel_dim)
           coefficients: np.ndarray,   # (total_frames, n_coeffs)
           sequence_length: int = 64
       ):
           self.mel = torch.from_numpy(mel_features).float()
           self.coeffs = torch.from_numpy(coefficients).float()
           self.seq_len = sequence_length
           self.n_sequences = max(1, len(mel_features) - sequence_length + 1)
       
       def __len__(self):
           return self.n_sequences
       
       def __getitem__(self, idx):
           # Return a sequence of frames, not a single frame
           mel_seq = self.mel[idx:idx + self.seq_len]      # (seq_len, mel_dim)
           coeff_seq = self.coeffs[idx:idx + self.seq_len]  # (seq_len, n_coeffs)
           return mel_seq, coeff_seq
   ```

5. **Data Augmentation**
   - Time stretching (speed variations)
   - Noise injection in audio features
   - Coefficient smoothing variations
   
   ```python
   def augment_training_data(
       audio_features: np.ndarray,
       coefficients: np.ndarray,
       augmentation_factor: int = 3
   ) -> Tuple[np.ndarray, np.ndarray]:
       """Apply data augmentation."""
       augmented_audio = [audio_features]
       augmented_coeff = [coefficients]
       
       for _ in range(augmentation_factor - 1):
           # Add small noise to audio features
           noise = np.random.randn(*audio_features.shape) * 0.01
           augmented_audio.append(audio_features + noise)
           augmented_coeff.append(coefficients)
       
       return np.vstack(augmented_audio), np.vstack(augmented_coeff)
   ```

6. **Automated Tests** ⚠️ Required
   - `extract_ground_truth_coefficients()`:
     - Output shape matches (N_frames, K)
     - Handles missing faces
   - `extract_aligned_audio_features()`:
     - Shape matches video frame count (approximately)
     - Audio dimension is correct
   - `add_temporal_context()`:
     - Output shape is correct
     - Boundary handling works

### Out of Scope

- Multi-video training data (single video per model)
- Cross-speaker training
- Online data loading during training

### Deliverables

All paths relative to `flash_lips/` project folder:

- `scripts/training/data_generator.py` — Main data generation
- `scripts/training/audio_alignment.py` — Audio feature alignment
- `scripts/training/dataset.py` — PyTorch dataset class
- `scripts/tests/test_training_data.py` — Unit tests
- CLI: `python -m scripts.training.data_generator --assets <path> --output <path>`

### Acceptance Criteria

- [ ] Audio features aligned to video frames (±1 frame)
- [ ] Coefficients correctly project mouths to PCA space
- [ ] Temporal context windowing works
- [ ] Train/val split is deterministic
- [ ] Data augmentation increases dataset 3x
- [ ] Output compatible with PyTorch DataLoader
- [ ] Unit tests pass

### Technical Notes

**Audio-Video Sync Verification**
```python
# Verify alignment by reconstructing and checking lip-sync
# Use SyncNet or manual inspection
def verify_alignment(audio_features, coefficients, basis):
    # Reconstruct a few frames
    # Check visually that mouths match audio
    pass
```

**Handling Variable-Length Videos**
```python
# Pad or truncate to common length, or use sequence models
# For MVP, assume coefficient predictor handles variable length
```

### Dependencies

- `ticket_basis_002_pca_construction.md` — Provides PCA basis
- `ticket_precompute_002_metadata_storage.md` — Provides asset storage
- `ticket_research_002_audio_encoder.md` — Validates audio feature choice
- librosa for mel spectrogram extraction

### References

- librosa documentation: https://librosa.org/doc/
- `ticket_research_002_audio_encoder.md` — Validates mel spectrogram choice
- `epic_flash_lips.md`

---

## Implementation Notes

<!-- Fill this section when complete -->

