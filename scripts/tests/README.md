# Tests

This folder contains all tests and manual diagnostic tools for the FlashLips implementation. There are three categories: **pytest unit/integration tests**, **manual interactive runners**, and **debug/diagnostic scripts**.

## Output Convention

All file output (images, plots, reports) goes to:
```
flash_lips/output/tests/<file_name_without_extension>/<character_name>/
```

The `flash_lips/output/` directory is gitignored. Never write output into the data directory (`flash_lips/data/`).

---

## Pytest Tests

Run the full fast suite:
```bash
pytest flash_lips/scripts/tests/ -v
```

Add `--slow` to include GPU-heavy and download-dependent tests. Add `--with-models` to include tests that load real character data from disk.

---

### `conftest.py`
Shared pytest fixtures and markers used across all test files. Provides: synthetic face frames, 106-point landmarks, sample videos, audio waveforms, and temp directories. Defines the `--slow` and `--with-models` CLI flags.

---

### `test_flashlips_unet.py`
Verifies the `FlashLipsUNet` backbone matches the paper's Table A.1 architecture (31 ResNet2D blocks, 384→512→640 channels, 52-channel input → 4-channel output). Also compares it against the lighter `SmallUNet` and checks both integrate correctly into `VisualEditor`.

**Run:** `python flash_lips/scripts/tests/test_flashlips_unet.py` (standalone) or via pytest.

---

### `test_flashlips_vggface2.py`
Verifies the `FlashLipsEncoder` (lips-pose encoder). Checks that: `facenet-pytorch` is installed, the VGGFace2 `InceptionResnetV1` backbone is frozen, the MLP projection and mouth CNN are trainable, and the output is the 12D `z_lips` vector (8D + 4D residual) described in the paper. Also validates the config no longer exposes legacy symbols (`LipsEncoder`, `USE_FLASHLIPS_ENCODER`).

**Run:** `python flash_lips/scripts/tests/test_flashlips_vggface2.py` (standalone) or via pytest.

---

### `test_flashlips_architecture.py`
End-to-end architecture verification for Stage 1. Checks that the UNet conditioning input is exactly 52 channels (matching FlashLips paper Section A.3): `4 (masked VAE latent) + ref_proj_channels + z_lips_spatial_channels`. Logs a breakdown of parameter counts and compares against the old RefBackbone design.

**Note:** Uses a `sys.path` insert — designed to be run as a standalone script directly from the project root.

---

### `test_visual_editor.py`
The main unit test suite for Stage 1. Covers:
- `ReferenceBackbone`: output shape, gradient flow, distinctness of outputs
- `SmallUNet`: shape, skip connections, parameter count (10–40M range), gradients
- `VisualEditor`: forward pass shape, frozen VAE, encode/decode roundtrip, VRAM limit (batch 8 < 12GB), inference speed (>30 FPS on GPU), checkpoint save/load
- Loss functions: `VGGPerceptualLoss`, `VGGFaceIdentityLoss`, `VisualEditorLoss` weights
- `Stage1Trainer`: device placement of criterion, gradient accumulation with non-divisible batch sizes

Most `VisualEditor` tests are marked `@pytest.mark.slow` and require `diffusers` (SDXL VAE download ~335MB).

---

### `test_lips_encoder.py`
Comprehensive unit tests for the older `LipsEncoder` (ResNet-18 backbone). Covers: forward pass shapes across batch sizes 1–32, determinism in eval mode, NaN/Inf checks, backbone layer freezing (0–4 layers), gradient flow to trainable/frozen params, checkpoint save/load (weights, optimizer state, extra metadata, version), parameter count utilities, and the `create_model` factory. Also includes VRAM (<500MB) and speed (>100 FPS on GPU) integration tests.

**Note:** This tests the *legacy* `LipsEncoder`, not the current `FlashLipsEncoder`. May be partially outdated.

---

### `test_data_pipeline.py`
Unit tests for the character data preparation pipeline (`scripts/data/`). Tests face extraction, landmark detection, audio mel extraction, and the full `prepare_character` flow using mocked InsightFace and librosa — no real models required. Fixtures from `conftest.py`.

---

### `test_chunking.py`
Tests the Stage 2 sequence chunking utilities (`scripts/utils/chunking.py`). Validates that training chunks are always contiguous (no frame-index gaps), which is critical for temporal consistency in the audio-to-lips predictor. Covers `find_continuous_sequences`, `create_non_overlapping_chunks`, `create_continuous_chunks`, and `verify_chunks_are_continuous`.

---

### `test_audio_predictor.py`
Tests for Stage 2 audio models (`scripts/models/audio_encoder.py` and `audio_predictor.py`). Covers: `MelSpectrogramEncoder` output shapes, `AudioCNNEncoder` forward pass, `AudioToLipsPredictor` (flow-matching temporal predictor) shape/gradient tests, and the `AudioPipeline` integration. Includes performance benchmarks.

---

### `test_audio_quality.py`
Unit tests for the audio quality utilities (`scripts/utils/audio_quality.py`). Tests WebRTC VAD-based speech detection, silence gap detection, and audio-video sync validation. Uses synthetic waveforms — no real audio files needed.

---

### `test_real_data.py`
End-to-end integration test that runs the full data pipeline on a **real video file** without any mocking. Uses actual InsightFace face detection and librosa audio. Intended for manual verification after pipeline changes.

**Run:** `python -m flash_lips.scripts.tests.test_real_data path/to/video.mp4 [--max-frames N] [--keep-output]`  
**Output:** `flash_lips/output/tests/test_real_data/face_extraction_sample.png` (sample crop; full pipeline data goes to `flash_lips/data/characters/` and is cleaned up unless `--keep-output`)

---

## Manual Interactive Runners

These are not pytest tests — they load real trained checkpoints and produce visual output for human inspection.

---

### `manual_test_runner_stage1.py`
Interactive Stage 1 quality checker. Loads a trained `VisualEditor` checkpoint for a named character and runs a structured set of checks: self-reconstruction quality, z_lips influence on output, mask coverage, identity preservation, and inference speed. Saves image grids to `test_output/`.

**Run:** `python -m flash_lips.scripts.tests.manual_test_runner_stage1 --name <character_name>`  
**Output:** `flash_lips/output/tests/manual_test_runner_stage1/<character_name>/`

---

### `manual_test_runner_stage2.py`
Interactive Stage 2 quality checker. Loads a trained `AudioToLipsPredictor` checkpoint and evaluates: audio-to-z_lips prediction quality, temporal smoothness of predicted lip sequences, cross-identity transfer, and audio sync alignment.

**Run:** `python -m flash_lips.scripts.tests.manual_test_runner_stage2 --name <character_name>`  
**Output:** `flash_lips/output/tests/manual_test_runner_stage2/<character_name>/`

---

### `manual_test_runner_data_pipeline.py`
Interactive data pipeline inspector. Walks through the prepared character data directory and lets you visually verify: frame quality, landmark accuracy, audio alignment, and split sizes. Shows pass/fail for each check with prompts for manual visual verification.

**Run:** `python -m flash_lips.scripts.tests.manual_test_runner --name <character_name>`  
**Output:** `flash_lips/output/tests/manual_test_runner_data_pipeline/<character_name>/test_report.json`

---

### `manual_test_runner_stage2_data_prep.py`
Interactive viewer for Stage 2 audio-aware sequences. Opens a CV2 window that lets you click through the prepared training sequences, play back the corresponding audio, and verify sequence boundaries. Requires `sounddevice`. Needs `stage2/sequences_debug.json` to exist (generated by Stage 2 preprocessing).

**Run:** `python -m flash_lips.scripts.tests.manual_test_runner_stage2_data_prep --name <character_name>`  
**Output:** None (display only)

---

### `manual_test_masks.py`
Visual mask inspector. Opens a CV2 window showing random training frames with mouth mask and lips mask overlays. Useful for checking mask dilation, offset, and landmark accuracy. Navigate with `n`/`p`, save with `s`, quit with `q`.

**Run:** `python -m flash_lips.scripts.tests.manual_test_masks --name <character_name>`  
**Output:** `flash_lips/output/tests/manual_test_masks/<character_name>/` (on `s` keypress)

---

## Debug Scripts

### `debug_zlips_usage.py`
Diagnostic script written to investigate a specific training issue where the model appeared to be ignoring the `z_lips` conditioning signal. Runs five checks: train/val/test data split overlap, mouth mask coverage (is the mouth actually hidden?), gradient flow to the z_lips pathway, reference backbone exposure to mouth region, and training progress logs. Useful if z_lips influence seems weak.

**Run:** `python -m flash_lips.scripts.tests.debug_zlips_usage --name <character_name>`  
**Output:** `flash_lips/output/tests/debug_zlips_usage/` (subdirs: `debug_masks/`, `debug_zlips_sensitivity/`, `debug_reference/`, `debug_training_inputs/`)
