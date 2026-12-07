## Ticket: Coefficient Predictor TCN Training

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Planned

### Objective

Design, train, and validate a **1D Temporal Convolutional Network (TCN)** that predicts PCA coefficients from mel spectrogram audio features. This model is the core of the runtime inference pipeline.

### Background

The coefficient predictor maps audio features to mouth shape coefficients:
- Input: Mel spectrogram features (80-128 dim) over time
- Output: PCA coefficients (16-32 values) per frame

**Why TCN instead of MLP:**
- Proper temporal modeling (MLP with context window is a hack)
- Causal convolutions ensure no future information leakage
- Natural handling of variable-length sequences
- Smooth output without explicit smoothness loss
- As fast as MLP, but better quality

### Scope

1. **TCN Architecture**
   
   ```python
   class TemporalBlock(nn.Module):
       """Single TCN block with dilated causal convolution."""
       
       def __init__(
           self,
           in_channels: int,
           out_channels: int,
           kernel_size: int,
           dilation: int,
           dropout: float = 0.1
       ):
           super().__init__()
           padding = (kernel_size - 1) * dilation  # Causal padding
           
           self.conv1 = nn.Conv1d(
               in_channels, out_channels, kernel_size,
               padding=padding, dilation=dilation
           )
           self.conv2 = nn.Conv1d(
               out_channels, out_channels, kernel_size,
               padding=padding, dilation=dilation
           )
           self.dropout = nn.Dropout(dropout)
           self.relu = nn.ReLU()
           
           # Residual connection
           self.downsample = nn.Conv1d(in_channels, out_channels, 1) \
               if in_channels != out_channels else None
       
       def forward(self, x):
           # x: (batch, channels, time)
           residual = x
           
           out = self.conv1(x)
           out = out[:, :, :-self.conv1.padding[0]]  # Remove future padding
           out = self.relu(out)
           out = self.dropout(out)
           
           out = self.conv2(out)
           out = out[:, :, :-self.conv2.padding[0]]
           out = self.relu(out)
           out = self.dropout(out)
           
           if self.downsample is not None:
               residual = self.downsample(residual)
           
           return self.relu(out + residual)
   
   
   class CoefficientPredictorTCN(nn.Module):
       """TCN for audio → PCA coefficient prediction."""
       
       def __init__(
           self,
           audio_dim: int = 80,          # Mel spectrogram bins
           n_coefficients: int = 24,      # PCA basis size
           hidden_channels: int = 128,
           num_layers: int = 4,
           kernel_size: int = 3,
           dropout: float = 0.1
       ):
           super().__init__()
           self.audio_dim = audio_dim
           self.n_coefficients = n_coefficients
           
           # Input projection
           self.input_proj = nn.Conv1d(audio_dim, hidden_channels, 1)
           
           # TCN layers with exponentially increasing dilation
           layers = []
           for i in range(num_layers):
               dilation = 2 ** i
               layers.append(TemporalBlock(
                   hidden_channels, hidden_channels,
                   kernel_size, dilation, dropout
               ))
           self.tcn = nn.Sequential(*layers)
           
           # Output projection
           self.output_proj = nn.Conv1d(hidden_channels, n_coefficients, 1)
           
           # Parameter count
           self.n_params = sum(p.numel() for p in self.parameters())
       
       def forward(self, mel_features: torch.Tensor) -> torch.Tensor:
           """
           Args:
               mel_features: (batch, time, audio_dim) mel spectrogram
           
           Returns:
               coefficients: (batch, time, n_coefficients)
           """
           # Transpose for Conv1d: (batch, audio_dim, time)
           x = mel_features.transpose(1, 2)
           
           x = self.input_proj(x)
           x = self.tcn(x)
           x = self.output_proj(x)
           
           # Transpose back: (batch, time, n_coefficients)
           return x.transpose(1, 2)
       
       def predict_frame(self, mel_history: torch.Tensor) -> torch.Tensor:
           """
           Predict coefficients for the last frame given history.
           For streaming/real-time inference.
           
           Args:
               mel_history: (1, history_length, audio_dim)
           
           Returns:
               coefficients: (n_coefficients,) for last frame
           """
           with torch.no_grad():
               output = self.forward(mel_history)
               return output[0, -1, :]  # Last frame coefficients
   ```

2. **Receptive Field Calculation**
   
   ```python
   def calculate_receptive_field(num_layers: int, kernel_size: int) -> int:
       """Calculate TCN receptive field in frames."""
       # Receptive field = 1 + sum(dilation * (kernel_size - 1))
       # With exponential dilation: 2^0, 2^1, ..., 2^(n-1)
       rf = 1
       for i in range(num_layers):
           rf += (2 ** i) * (kernel_size - 1)
       return rf
   
   # Example: 4 layers, kernel_size=3
   # RF = 1 + 1*2 + 2*2 + 4*2 + 8*2 = 1 + 2 + 4 + 8 + 16 = 31 frames
   # At 25 FPS, this is 1.24 seconds of context
   ```

3. **Training Loop**
   - MSE loss on coefficients
   - Optional: velocity loss for smoothness
   
   ```python
   class TCNTrainer:
       def __init__(
           self,
           model: CoefficientPredictorTCN,
           learning_rate: float = 1e-3,
           velocity_weight: float = 0.1
       ):
           self.model = model
           self.optimizer = torch.optim.AdamW(
               model.parameters(), lr=learning_rate, weight_decay=1e-4
           )
           self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
               self.optimizer, T_max=100
           )
           self.velocity_weight = velocity_weight
       
       def compute_loss(
           self,
           pred_coeffs: torch.Tensor,  # (batch, time, K)
           target_coeffs: torch.Tensor
       ) -> torch.Tensor:
           # MSE loss
           mse_loss = F.mse_loss(pred_coeffs, target_coeffs)
           
           # Velocity loss: penalize different velocity than target
           if self.velocity_weight > 0:
               pred_vel = pred_coeffs[:, 1:] - pred_coeffs[:, :-1]
               target_vel = target_coeffs[:, 1:] - target_coeffs[:, :-1]
               vel_loss = F.mse_loss(pred_vel, target_vel)
               return mse_loss + self.velocity_weight * vel_loss
           
           return mse_loss
   ```

4. **Data Loading for Sequences**
   
   ```python
   class SequenceDataset(torch.utils.data.Dataset):
       """Dataset that returns fixed-length sequences."""
       
       def __init__(
           self,
           mel_features: np.ndarray,  # (total_frames, mel_dim)
           coefficients: np.ndarray,   # (total_frames, n_coeffs)
           sequence_length: int = 64
       ):
           self.mel = torch.from_numpy(mel_features).float()
           self.coeffs = torch.from_numpy(coefficients).float()
           self.seq_len = sequence_length
           self.n_sequences = len(mel_features) - sequence_length + 1
       
       def __len__(self):
           return self.n_sequences
       
       def __getitem__(self, idx):
           mel_seq = self.mel[idx:idx + self.seq_len]
           coeff_seq = self.coeffs[idx:idx + self.seq_len]
           return mel_seq, coeff_seq
   ```

5. **Model Export**
   
   ```python
   def export_tcn_model(
       model: CoefficientPredictorTCN,
       output_dir: str,
       sequence_length: int = 64
   ):
       """Export for deployment."""
       os.makedirs(output_dir, exist_ok=True)
       
       # PyTorch checkpoint
       torch.save({
           'model_state_dict': model.state_dict(),
           'config': {
               'audio_dim': model.audio_dim,
               'n_coefficients': model.n_coefficients,
               'n_params': model.n_params,
           }
       }, f"{output_dir}/coefficient_tcn.pt")
       
       # ONNX export
       model.eval()
       dummy_input = torch.randn(1, sequence_length, model.audio_dim)
       torch.onnx.export(
           model, dummy_input,
           f"{output_dir}/coefficient_tcn.onnx",
           input_names=['mel_features'],
           output_names=['coefficients'],
           dynamic_axes={
               'mel_features': {0: 'batch', 1: 'time'},
               'coefficients': {0: 'batch', 1: 'time'}
           },
           opset_version=14
       )
   ```

6. **Automated Tests** ⚠️ Required
   - `CoefficientPredictorTCN.forward()`:
     - Output shape matches input time dimension
     - Causality: output at time t doesn't depend on input at t+1
   - `TCNTrainer`:
     - Loss decreases over epochs
     - Velocity loss helps smoothness
   - `export_tcn_model()`:
     - ONNX export works
     - Loaded model matches PyTorch output

### Out of Scope

- Attention/Transformer (evaluate in future if TCN insufficient)
- Multi-scale TCN
- WaveNet-style gated activations

### Deliverables

All paths relative to `flash_lips/` project folder:

- `scripts/audio/tcn_model.py` — TCN architecture
- `scripts/audio/trainer.py` — Training loop
- `scripts/audio/train_tcn.py` — CLI training script
- `scripts/tests/test_tcn.py` — Unit tests
- Trained checkpoint: `checkpoints/predictor/coefficient_tcn.pt`

### Acceptance Criteria

- [ ] Model has <500k parameters (~2MB)
- [ ] Inference time <5ms per frame on CPU
- [ ] Coefficient MSE <0.01 on validation set
- [ ] Reconstruction PSNR ≥28dB
- [ ] Output is temporally smooth (no jitter)
- [ ] ONNX export successful
- [ ] Training converges in <100 epochs
- [ ] Unit tests pass

### Technical Notes

**Why TCN over alternatives:**

| Model | Temporal | Causal | Speed | Complexity |
|-------|----------|--------|-------|------------|
| MLP + window | ❌ Hack | ✅ | Fast | Low |
| **TCN** | ✅ Native | ✅ | Fast | Low |
| LSTM/GRU | ✅ Native | ✅ | Slower | Medium |
| Transformer | ✅ Native | Needs mask | Slowest | High |

**Hyperparameter Guidelines:**
```python
# Start with these, tune if needed:
config = {
    'hidden_channels': 128,  # 64-256 range
    'num_layers': 4,         # 3-6 range
    'kernel_size': 3,        # 3-5 range
    'dropout': 0.1,          # 0.0-0.2 range
}
# This gives ~100k params and 31-frame receptive field
```

**Streaming Inference:**
```python
# For real-time, maintain a buffer of mel features
class StreamingTCN:
    def __init__(self, model, receptive_field):
        self.model = model
        self.buffer = []
        self.rf = receptive_field
    
    def process_frame(self, mel_frame):
        self.buffer.append(mel_frame)
        if len(self.buffer) > self.rf:
            self.buffer.pop(0)
        
        if len(self.buffer) >= self.rf:
            input_tensor = torch.stack(self.buffer).unsqueeze(0)
            return self.model.predict_frame(input_tensor)
        return None  # Not enough context yet
```

### Dependencies

- `ticket_audio_001_training_data.md` — Provides training data
- `ticket_research_002_audio_encoder.md` — Determines audio feature format
- PyTorch for model training
- ONNX for export

### References

- TCN paper: [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271)
- FlashLips — uses similar temporal modeling
- `epic_flash_lips.md`

---

## Implementation Notes

<!-- Fill this section when complete -->

