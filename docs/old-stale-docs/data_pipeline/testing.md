# Testing Guide for C1-1 Data Preparation Pipeline

This guide covers automated tests and manual testing procedures for the character data preparation pipeline.

> **See also:** [[dev guide]] for architecture, API usage, and CLI reference.

## Prerequisites

1. Install dependencies:
```bash
cd flash_lips
pip install -r requirements.txt
```

2. Prepare a test video:
   - Duration: 10+ seconds recommended, minimum 5 seconds
   - Format: MP4 (H.264 codec)
   - Resolution: 720p or higher
   - Content: Clear face visibility, speech audio

---

## Quick Validation

### Process a Video
```bash
python -m flash_lips.scripts.data.prepare_character \
    --video path/to/your/video.mp4 \
    --name test_character
```

### Validate Existing Output
```bash
python -m flash_lips.scripts.data.prepare_character \
    --name test_character \
    --validate-only
```

---

## Running Automated Tests

From the **project root** (not flash_lips/):

```bash
# Run all unit/integration tests
pytest flash_lips/scripts/tests/test_data_pipeline.py -v

# Run with coverage
pytest flash_lips/scripts/tests/test_data_pipeline.py --cov=flash_lips/scripts/data --cov-report=html -v

# Run including slow tests
pytest flash_lips/scripts/tests/test_data_pipeline.py -v --slow
```

### Real Data Integration Test

Tests the full pipeline on actual video with real models (no mocking):

```bash
python -m flash_lips.scripts.tests.test_real_data path/to/video.mp4

# With visual outputs
python -m flash_lips.scripts.tests.test_real_data path/to/video.mp4 \
    --max-frames 200 \
    --keep-output \
    --visual
```

---

## Interactive Manual Testing

The **recommended way** to perform manual testing is using the interactive test runner:

```bash
python -m flash_lips.scripts.tests.manual_test_runner_data_pipeline --name character_name
```

This script:
1. **Automatically** validates output structure, file counts, and data integrity
2. **Interactively** guides you through visual quality checks
3. **Generates** a test report saved to `data/characters/{name}/test_report.json`

### Options

```bash
# Full interactive test with visual checks
python -m flash_lips.scripts.tests.manual_test_runner_data_pipeline --name my_character

# Skip visual tests (headless/CI mode)
python -m flash_lips.scripts.tests.manual_test_runner_data_pipeline --name my_character --no-visual
```

### What the Script Tests

| Section | Tests | Manual? |
|---------|-------|---------|
| **Output Structure** | Required files, frame count alignment, source indices | Automated |
| **Data Integrity** | Frame numbering, file sizes, metadata validation | Automated |
| **Visual Quality** | Face alignment, reference diversity, cropping artifacts | Manual (visual) |
| **Audio-Video Sync** | Mel energy analysis, sync verification | Manual (verification) |
| **Processing Stats** | Success rate, failure analysis | Automated |

### Example Output

```
============================================================
MANUAL TEST RUNNER - C1-1 Data Preparation Pipeline
============================================================
Character: test_character
Data path: flash_lips/data/characters/test_character
Visual tests: Enabled
============================================================

============================================================
SECTION 1: OUTPUT STRUCTURE VALIDATION
============================================================

[Test] Required Files...
  ✅ PASS: Required files exist
         All 10 required files/directories present

[Test] Frame Count Alignment...
  ✅ PASS: Frame count alignment
         All counts match: 769
         frames: 769
         mel: 769
         landmarks: 769
         source_indices: 769
         confidences: 769

...

============================================================
FINAL TEST REPORT
============================================================
Character: test_character
Timestamp: 2026-01-10T...
------------------------------------------------------------
Passed:  12
Failed:  0
Skipped: 0
------------------------------------------------------------
✅ ALL TESTS PASSED
============================================================

Report saved to: flash_lips/data/characters/test_character/test_report.json
```

---

## Manual Checklist (Reference)

If you prefer to run checks manually, here's the checklist:

### Visual Quality
- [ ] Face crops aligned (eyes horizontal, centered)
- [ ] Reference pool shows diversity (pose, expression, mouth position)
- [ ] No cropping artifacts (black borders, distortion)

### Data Integrity  
- [ ] All required files exist
- [ ] Frame count == Mel count == Landmark count == Source indices count
- [ ] No gaps in frame numbering
- [ ] File sizes reasonable (20-50KB per 256x256 PNG)

### Audio-Video Sync
- [ ] High mel energy correlates with speech
- [ ] Low mel energy correlates with silence
- [ ] Source indices correctly map frames to video timestamps

### Processing Stats
- [ ] Success rate ≥95% for good quality video
- [ ] Failed frames logged in metadata

---

## Definition of Done (Testing)

- [ ] All automated tests pass (`pytest` exits 0)
- [ ] Interactive manual test runner passes (`manual_test_runner_data_pipeline.py` exits 0)
- [ ] Test coverage >80% for core functions
- [ ] Test report saved and reviewed

---

## Troubleshooting

### Import Error: No module named 'flash_lips'
Run from the project root, not from inside flash_lips/:
```bash
cd /path/to/ai-streamer  # Project root
pytest flash_lips/scripts/tests/test_data_pipeline.py -v
```

### InsightFace Model Download Issues
```bash
pip install insightface
python -c "from insightface.app import FaceAnalysis; FaceAnalysis(name='buffalo_l').prepare(ctx_id=0)"
```

### CUDA/GPU Issues
```bash
# Check CUDA availability
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Force CPU for testing
export CUDA_VISIBLE_DEVICES=""
```

### Audio Extraction Issues
```bash
# Ensure FFmpeg is installed
ffmpeg -version

# Test audio extraction manually
ffmpeg -i video.mp4 -vn -acodec pcm_s16le -ar 16000 -ac 1 test_audio.wav
```
