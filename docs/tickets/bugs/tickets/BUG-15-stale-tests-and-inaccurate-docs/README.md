# BUG-15: Stale tests and inaccurate docs

| | |
|---|---|
| **Type** | Bug (hygiene: tests and docs) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §5 items 12 and 14, §6 |
| **Affects** | The `--slow` test tier; readers of the docs |
| **Depends on** | |
| **Related** | [SU-01](../../../setup/tickets/SU-01-a-fresh-checkout-runs-its-tests/README.md) |
| **Estimate** | Half a day |
| **Status** | Open |

## Motivation

`pytest --slow` fails 6 tests (AUDIT §6). Five test code that no longer exists: `test_visual_editor_trainable_params` reads the removed `lips_proj`, and four tests import the removed `LipsEncoder` (`test_training_step_no_error`, `test_vram_under_limit`, `test_stage1_trainer_device_placement`, `test_stage1_trainer_gradient_accumulation`). The sixth, `test_inference_speed`, asserts more than 30 fps, which a laptop GPU cannot reach (5.3 fps here). `test_lips_encoder.py` tests the removed legacy encoder as a whole. The `requires_models` marker behind `--with-models` is registered but no test uses it. Four tests return a value instead of asserting (`PytestReturnNotNoneWarning`).

Found by SU-02 (2026-12-07):
- `scripts/data/__init__.py:29-38` lazily imports `face_extraction`, `audio_features`, `reference_selection` and `character_data_pipeline` from `scripts/data`, but those modules are in `scripts/preprocessing`. `from flash_lips.scripts.data import MelExtractor` fails.
- `audio_features.get_audio_duration` (librosa, which cannot read MP4) and `extract_audio_from_video` (a system ffmpeg; returns False on failure) are unused.

Found on 2026-12-11, in the selection-clip scoring logs: **the Stage 1 scoring never closes MediaPipe's face landmarker.** `Scorers.mediapipe` (`evaluation/score.py`) opens it when first used, and nothing on the `stage1` path closes it; only the matrix command does (`evaluation/cli.py:350`). Python then closes it while the interpreter shuts down, and MediaPipe fails there. Every scoring log ends with `Exception ignored in: <function FaceLandmarker.__del__ ...>` and `AttributeError: 'NoneType' object has no attribute 'SHUTTING_DOWN'`. The report is written before that, so no reading is lost, but each log reads as if the scoring had failed.

Two docs are wrong: the U-Net docstring says 31 blocks where the code (and Table A.1) has 33, and "52 MediaPipe ARKit blendshapes" is inaccurate: MediaPipe 1.3.0 returns 52 names including `_neutral` and without `tongueOut` (E04).

**Example.** A fix that breaks the trainer's gradient accumulation goes unnoticed, because the test that would catch it fails on an import first.

## What changes

1. Rewrite the five stale tests against `FlashLipsEncoder` and the current editor, or delete the ones that only test removed code (`test_lips_encoder.py`).
2. The speed test reads its threshold from a config per GPU tier, or skips on GPUs below a stated class. The same goes for `test_audio_predictor.py::test_inference_speed` in the default tier: it asserts more than 10 fps and failed at 5.4 fps on 2026-12-07 while the laptop's GPU was busy, after passing earlier the same day. A speed check that depends on the machine's load belongs in a benchmark, not in the unit suite.
3. Use or remove the `requires_models` marker; make the four tests assert.
4. Fix the two docstrings.
5. `training_strategy.py:308`, `:387` and `:392` cite "ADR-006", which exists nowhere (the old records in `docs/old-stale-docs/design_decisions/`, deleted after commit 29519cd stop at ADR-005). Point them at [EX-19](../../../experiments/tickets/EX-19-a-seamless-face-without-a-muted-mouth/README.md) and [D3](../../../research/DECISIONS.md#d3-the-whole-image-perceptual-term-in-cross-reconstruction-is-deliberate-and-undecided), or drop the reference (AGENTS.md: a ticket reference only where it explains a current design choice).
6. Point `scripts/data/__init__.py`'s lazy imports at `scripts/preprocessing`, or remove them; delete the two unused audio helpers.
7. The `stage1` scoring closes the landmarker when it is done, as the matrix command does, so the logs end without a traceback.

## Tests

- `pytest --slow` passes on this machine apart from tests skipped for the GPU, with the skip reason shown.

## Done when

- [ ] `--slow` is green (with stated skips); the two docs are accurate.
