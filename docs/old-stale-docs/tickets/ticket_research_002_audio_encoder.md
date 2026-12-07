## Ticket: Audio Encoder Comparison Benchmark

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Planned

### Objective

Benchmark different audio feature extraction approaches to determine the optimal encoder for our lip-sync coefficient predictor. Compare speed, feature quality, and lip-sync correlation.

### Background

The original plan used Whisper (from LatentSync), but Whisper is designed for speech recognition (ASR), not lip-sync. Better alternatives may exist:

| Encoder | Designed For | Output Dim | Speed | Relevance to Lip Shape |
|---------|-------------|------------|-------|------------------------|
| Whisper tiny | ASR | 384 | ~10ms | Indirect (text-focused) |
| Mel spectrogram | Acoustic | 80-128 | ~1ms | Direct (formants) |
| HuBERT | Speech repr. | 768 | ~5ms | Good (phonetic) |
| Wav2Vec2 | Phonemes | 768 | ~5ms | Good (phonetic) |
| MFCC | Classical | 13-40 | <1ms | Moderate |

### Scope

1. **Implement Feature Extractors**
   
   ```python
   # All extractors should have same interface:
   class AudioFeatureExtractor:
       def extract(self, audio_path: str, fps: float) -> np.ndarray:
           """
           Extract features aligned to video frame rate.
           Returns: (n_frames, feature_dim)
           """
           pass
   ```

2. **Speed Benchmark**
   - Measure extraction time per second of audio
   - Measure memory usage
   - Test on 1min, 5min, 10min audio clips

3. **Feature Quality Assessment**
   - Visualize features across phonemes
   - Check temporal resolution (do features change with mouth movement?)
   - Correlation with known mouth shapes

4. **Lip-Sync Correlation Test**
   - Train simple linear regressor: audio features → PCA coefficients
   - Compare reconstruction quality across encoders
   - Use same training data, vary only audio encoder

5. **Benchmark Results Table**
   
   | Encoder | Extract Time (1min) | Memory | Recon MSE | Recon PSNR | Recommend? |
   |---------|--------------------:|-------:|----------:|-----------:|------------|
   | Mel + CNN | _TBD_ | _TBD_ | _TBD_ | _TBD_ | ? |
   | Whisper tiny | _TBD_ | _TBD_ | _TBD_ | _TBD_ | ? |
   | HuBERT | _TBD_ | _TBD_ | _TBD_ | _TBD_ | ? |
   | Wav2Vec2 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | ? |

### Deliverables

All paths relative to `flash_lips/`:

- `scripts/research/audio_encoders/mel_extractor.py` — Mel spectrogram implementation
- `scripts/research/audio_encoders/whisper_extractor.py` — Whisper wrapper (for comparison)
- `scripts/research/audio_encoders/hubert_extractor.py` — HuBERT wrapper
- `scripts/research/benchmark_audio_encoders.py` — Benchmark script
- `scripts/research/audio_encoder_results.md` — Results documentation

### Acceptance Criteria

- [ ] All encoders implemented with same interface
- [ ] Speed benchmarks completed
- [ ] Reconstruction quality compared
- [ ] Clear winner identified with rationale
- [ ] Recommendation integrated into E3 tickets

### Technical Notes

**Mel Spectrogram Implementation**
```python
import librosa

def extract_mel_features(
    audio_path: str,
    sr: int = 16000,
    n_mels: int = 80,
    hop_length: int = 640,  # 40ms at 16kHz = 25fps
) -> np.ndarray:
    y, _ = librosa.load(audio_path, sr=sr)
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, hop_length=hop_length
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db.T  # (n_frames, n_mels)
```

**Why Mel Might Be Better:**
- Formants (F1, F2) directly correlate with mouth shape
- Much faster than neural encoders
- No pretrained model dependency
- Deterministic

**Why Whisper Might Be Worse:**
- Optimized for word recognition, not articulation
- Hidden states may not capture lip-relevant info
- Slower inference

### Dependencies

- `librosa` for mel spectrogram
- `transformers` for HuBERT/Wav2Vec2
- Whisper from LatentSync (for comparison only)

### References

- librosa documentation: https://librosa.org/doc/
- HuBERT paper: https://arxiv.org/abs/2106.07447
- `epic_flash_lips.md`

---

## Findings

<!-- Fill this section as research progresses -->

**Completed:** _Not yet_

### Summary

_To be filled after benchmarking_

### Decision

**Chosen encoder:** _TBD_

**Rationale:**
1. _TBD_

