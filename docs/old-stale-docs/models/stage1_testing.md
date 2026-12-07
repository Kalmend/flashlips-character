# Testing Guide for C1-2 Models Module

This guide covers automated tests and manual testing procedures for the LipsEncoder model.

> **See also:** [[dev guide]] for architecture, API usage, and checkpoint management.

## Prerequisites

1. Install dependencies:
```bash
cd flash_lips
pip install -r requirements.txt
```

2. Activate CUDA environment (optional, for GPU tests):
```bash
source flash_lips/scripts/activate_cuda.sh
```

---

## Quick Validation

### Verify Import and Basic Functionality

```bash
cd /path/to/ai-streamer
PYTHONPATH="." python -c "
from flash_lips.scripts.models import LipsEncoder
import torch

model = LipsEncoder(z_dim=64, pretrained=False)
x = torch.randn(2, 3, 256, 256)
z = model(x)
print(f'Output shape: {z.shape}')
print(f'Parameters: {model.get_param_summary()}')
"
```

Expected output:
```
Output shape: torch.Size([2, 64])
Parameters: {'trainable': 11239744, 'frozen': 0, 'total': 11239744}
```

---

## Running Automated Tests

From the **project root** (not flash_lips/):

```bash
# Run all model tests
PYTHONPATH="." pytest flash_lips/scripts/tests/test_lips_encoder.py -v

# Run with coverage
PYTHONPATH="." pytest flash_lips/scripts/tests/test_lips_encoder.py \
    --cov=flash_lips/scripts/models \
    --cov-report=html -v

# Run including slow tests (memory, speed benchmarks)
PYTHONPATH="." pytest flash_lips/scripts/tests/test_lips_encoder.py -v --slow

# Run tests requiring real models (downloads InsightFace)
PYTHONPATH="." pytest flash_lips/scripts/tests/test_lips_encoder.py -v --with-models
```

### Test Categories

| Category | Command | What's Tested |
|----------|---------|---------------|
| Unit tests | `pytest ... -v` | Forward pass, initialization, freezing, gradients |
| Integration | `pytest ... --with-models` | Real face crops from test_character data |
| Performance | `pytest ... --slow` | Memory usage, inference speed |

---

## Test Suite Overview

### Unit Tests

| Test Class | Coverage |
|------------|----------|
| `TestForwardPass` | Output shapes, determinism, NaN/Inf checks, different batch sizes |
| `TestModelInitialization` | Pretrained weights, custom z_dim, model attributes |
| `TestLayerFreezing` | Freeze levels 0-4, parameter counts, invalid values |
| `TestGradientFlow` | Gradient computation, frozen layer handling |
| `TestCheckpointSaveLoad` | Save/load roundtrip, optimizer state, extra state |
| `TestParameterSummary` | Parameter counting utilities |
| `TestIntegration` | Real face crops, memory usage, inference speed |
| `TestFactoryFunction` | `create_model()` with various configs |
| `TestConfig` | Config values, immutability |

### Key Tests

```python
# Output shape verification
def test_forward_output_shape():
    """Output is (B, 64) for input (B, 3, 256, 256)"""

# Deterministic inference
def test_forward_deterministic():
    """Same input → same output in eval mode"""

# Layer freezing
def test_freeze_layers_4():
    """Freeze up to layer3, only layer4 + head trainable"""

# Checkpoint roundtrip
def test_checkpoint_save_load():
    """Model produces same output after save/reload"""

# Memory budget
def test_memory_usage():
    """VRAM < 500MB for batch_size=8"""

# Speed requirement
def test_inference_speed():
    """GPU: >100 FPS, CPU: >10 FPS"""
```

---

## Manual Testing Checklist

### Phase 1: Standalone Model Tests (Before C1-3)

These verify the model architecture works correctly:

- [ ] **Model initialization**: Pretrained ResNet-18 weights load without errors
- [ ] **Output sanity check**: Feed 10 random face crops
  - All z_lips values are finite (no NaN/Inf)
  - Values in reasonable range (magnitude ~1-10 after LayerNorm)
- [ ] **Differentiation check**: Feed 5 visually different inputs
  - z_lips vectors are measurably different (L2 distance > 0.5)
- [ ] **Speed sanity**: Single forward pass < 10ms on GPU

### Phase 2: After Joint Training with C1-3

These verify z_lips learns meaningful representations:

- [ ] **Clustering visualization**: Run t-SNE/UMAP on z_lips for 1000 frames
  - Similar mouth shapes should cluster together
  - Open/closed mouth clearly separated
  - Save to `output/z_lips_clustering.png`

- [ ] **Interpolation test**:
  1. Take z_lips from closed mouth (A) and open mouth (B)
  2. Interpolate: z = (1-t)*A + t*B for t ∈ [0, 0.25, 0.5, 0.75, 1.0]
  3. Reconstruct faces using Stage 1
  4. Verify smooth mouth opening transition
  5. Save to `output/z_lips_interpolation.png`

- [ ] **Identity invariance**: Same mouth shape, different head poses
  - Find 3 frames with similar mouth but different pose
  - z_lips L2 distance should be < 1.0

- [ ] **Phoneme discrimination**: Different phonemes have distinct z_lips
  - Label ~5 frames per phoneme (A, E, I, O, U, M, P)
  - Inter-class distance > intra-class distance

---

## Test Fixtures

### Available in `conftest.py`

| Fixture | Description |
|---------|-------------|
| `device` | Best available device (CUDA/CPU) |
| `sample_face_crop` | Single (1, 3, 256, 256) tensor |
| `sample_face_batch` | Batch (8, 3, 256, 256) tensor |
| `lips_encoder` | LipsEncoder with pretrained=True |
| `lips_encoder_no_pretrained` | LipsEncoder with pretrained=False |

### Test Character Data

If `data/characters/test_character/` exists (created by C1-1):

```python
@pytest.mark.requires_models
def test_with_real_face_crop(lips_encoder, device):
    """Test with real face crop from test_character data."""
    test_frame_path = Path(
        "flash_lips/data/characters/test_character/frames/000000.png"
    )
    # ... loads and processes real face crop
```

Run with: `pytest ... --with-models`

---

## Performance Benchmarks

### Memory Usage Test

```bash
PYTHONPATH="." pytest flash_lips/scripts/tests/test_lips_encoder.py \
    -v --slow -k "test_memory_usage"
```

Expected: Peak VRAM < 500MB for batch_size=8

### Inference Speed Test

```bash
PYTHONPATH="." pytest flash_lips/scripts/tests/test_lips_encoder.py \
    -v --slow -k "test_inference_speed"
```

Expected:
- GPU: > 100 FPS (single image)
- CPU: > 10 FPS (single image)

---

## Definition of Done (Testing)

### For C1-2 Standalone

- [ ] All automated tests pass (`pytest` exits 0)
- [ ] Phase 1 manual tests pass
- [ ] Test coverage > 80% for `scripts/models/`

### For C1-2 Complete (After C1-3)

- [ ] Phase 2 manual tests pass
- [ ] Clustering visualization shows meaningful separation
- [ ] Interpolation produces smooth transitions

---

## Troubleshooting

### Import Error: No module named 'flash_lips'

Run from project root with PYTHONPATH:
```bash
cd /path/to/ai-streamer
PYTHONPATH="." pytest flash_lips/scripts/tests/test_lips_encoder.py -v
```

### CUDA Out of Memory

Reduce batch size in tests or run CPU-only:
```bash
CUDA_VISIBLE_DEVICES="" pytest ...
```

### Pretrained Weight Download Issues

If ImageNet weights fail to download:
```python
# Pre-download weights
from torchvision.models import resnet18, ResNet18_Weights
resnet18(weights=ResNet18_Weights.DEFAULT)
```

### Tests Hang on GPU Sync

Ensure CUDA is properly installed:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

---

---

## Stage 1 (Visual Editor) Manual Testing

For Stage 1 Visual Editor testing, use the dedicated interactive test runner:

```bash
python -m flash_lips.scripts.tests.manual_test_runner_stage1 --name character_name --checkpoint path/to/checkpoint
```

This runner provides:
- **Self-reconstruction tests**: Verify the model can reconstruct faces with their own z_lips
- **Cross-reconstruction tests**: Verify mouth shape transfer while preserving identity
- **Artifact inspection**: Check for mask boundary seams and color shifts
- **Quantitative metrics**: Compute PSNR in mouth region (target: >25 dB)

### Options

```bash
# Full interactive test with trained checkpoint
python -m flash_lips.scripts.tests.manual_test_runner_stage1 \
    --name my_character \
    --checkpoint checkpoints/visual_editor_best.pt

# Test with checkpoint directory (auto-finds best/final)
python -m flash_lips.scripts.tests.manual_test_runner_stage1 \
    --name my_character \
    --checkpoint checkpoints/my_training_run/

# Skip visual tests (metrics only)
python -m flash_lips.scripts.tests.manual_test_runner_stage1 \
    --name my_character \
    --checkpoint checkpoints/visual_editor_best.pt \
    --no-visual

# Adjust number of test samples
python -m flash_lips.scripts.tests.manual_test_runner_stage1 \
    --name my_character \
    --checkpoint checkpoints/visual_editor_best.pt \
    --n-samples 20
```

### What Gets Tested

| Section | Tests | Output |
|---------|-------|--------|
| **Model Architecture** | Loading, forward pass, shape validation | Console logs |
| **Self-Reconstruction** | Face + own z_lips → should match original | Comparison images saved to `test_output/` |
| **Cross-Reconstruction** | Fixed reference + different z_lips → mouth transfer | Side-by-side comparisons |
| **Visual Artifacts** | Mask boundaries, color shifts, identity preservation | Manual review of saved images |
| **Quantitative Metrics** | PSNR in mouth region (target: >25 dB) | Console + JSON report |

### Example Output

```
============================================================
MANUAL TEST RUNNER - C1-3 Visual Editor (Stage 1)
============================================================
Character: test_character
Data path: flash_lips/data/characters/test_character
Output path: flash_lips/test_output/stage1_test_character
Device: cuda
Visual tests: Enabled
Checkpoint: checkpoints/visual_editor_best.pt
============================================================

📦 Loading models on cuda...
  Loading Visual Editor from visual_editor_best.pt
  Loading Lips Encoder from lips_encoder_best.pt
  ✅ Models loaded successfully

============================================================
SECTION 1: MODEL ARCHITECTURE VALIDATION
============================================================

[Test] Model Loading...
  ✅ PASS: Models loaded
         Visual Editor: 19,234,567 trainable params
         Lips Encoder: 11,239,744 total params

[Test] Forward Pass...
  ✅ PASS: Forward pass
         Output shape: (1, 3, 256, 256), range: [0.012, 0.987]

...

============================================================
FINAL TEST REPORT
============================================================
Character: test_character
Timestamp: 2026-01-22T...
Checkpoint: checkpoints/visual_editor_best.pt
------------------------------------------------------------
Passed:  8
Failed:  0
Skipped: 0
------------------------------------------------------------
✅ ALL TESTS PASSED
============================================================

Report saved to: flash_lips/test_output/stage1_test_character/test_report.json
Visual outputs saved to: flash_lips/test_output/stage1_test_character
```

---

## Related Documentation

- [[dev guide]] — Model architecture and API
- [[Blendshape lipsync/data pipeline/testing|Data Pipeline Testing]] — Testing data preparation
- [[Tickets/ticket_charspec_002_lips_encoder|Ticket C1-2]] — Acceptance criteria
- [[Tickets/ticket_charspec_003_visual_editor|Ticket C1-3]] — Visual Editor acceptance criteria
