# BUG-13: There is no working audio-to-video path

| | |
|---|---|
| **Type** | Bug (broken scripts) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §2 "Compositing", §5 item 13; re-read by the main session |
| **Affects** | Every audio-driven test of the whole system; [EX-01](../../../experiments/tickets/EX-01-an-evaluation-harness/README.md) needs this path |
| **Depends on** | [BUG-02](../BUG-02-inference-crops-the-mouth-with-a-different-box/README.md), [BUG-11](../BUG-11-stage-2-crashes-on-its-final-save/README.md) |
| **Related** | [EX-07](../../../experiments/tickets/EX-07-compositing-where-the-seam-sits/README.md) (paste-back into the full frame) |
| **Estimate** | 1 day |
| **Status** | Done (2026-12-07); the run with trained checkpoints waits for Stage 2's retraining |

## Motivation

The only script that drives the editor from audio, `scripts/tests/manual_test_runner_stage2.py`, imports `LipsEncoder` from `flash_lips.scripts.models` (`:117`, `:148`), which no longer exists (the package exports `FlashLipsEncoder`), and calls the encoder with the wrong arguments (`:476`). `scripts/tests/debug_zlips_usage.py` passes a `mouth_mask=` keyword that does not exist (`:188`, `:291`). So nothing in the repo turns audio into video: an audio-driven muted mouth cannot be reproduced, let alone measured.

**Example.** Running the Stage 2 runner stops at the import with `ImportError: cannot import name 'LipsEncoder'`.

## What changes

1. One inference entry point (a module under `scripts/inference/`, not a test runner) that takes a checkpoint directory, a character and an audio file, and writes the edited 256-px crops as a video with the audio: audio → Stage 2 → z_lips → editor → decode. EX-07 adds the paste-back into the full frame.
2. The Stage 2 runner and `debug_zlips_usage.py` either call that entry point or go.

## Tests

- With randomly initialised models, the entry point runs end to end on a two-second clip and writes a video with as many frames as the audio has at 25 fps.

## Done when

- [ ] The test passes; one command makes a video from audio with trained checkpoints. The test passes and the command exists. There are no trained checkpoints to run it on yet: Stage 2 has to be retrained since [BUG-04](../BUG-04-the-causal-tcn-is-not-causal/README.md).

## What was done

**The entry point:** `scripts/inference/audio_to_video.py`.

```python
audio_to_video(
    checkpoint_dir: Path, character: str, audio_path: Path, output_path: Path,
    data_root: Path = <repo>/data/characters,
    visual_editor_file: Optional[str] = None,          # None: character_loader's best
    audio_pipeline_file: str = "audio_pipeline_best.pt",
    frame_indices: Optional[Sequence[int]] = None,
    reference_index: Optional[int] = None,
    device: Optional[torch.device] = None,
    batch_size: int = 16, seed: int = 0, n_steps: int = 10,
) -> np.ndarray   # (T, 256, 256, 3) uint8 RGB, the frames written
```

```
python -m flash_lips.scripts.inference.audio_to_video --checkpoint-dir checkpoints/<trained> --character <name> --audio speech.wav --output out.mp4
```

- **The path:**
  - The audio is read at 16 kHz (`load_audio`, any file FFmpeg reads).
  - Stage 2 (`AudioPipeline.inference`, with seeded noise) gives one z_lips per 40 ms. T is what the Stage 2 audio encoder counts: 50 for 2 s.
  - Each output frame edits one of the character's crops:
    - a Stage 1 editor gets the crop with its mouth zeroed by the `MaskGenerator` mask, as in training;
    - a LipsChange editor gets the whole crop.
  - The reference is unmasked: by default the first frame of the character's reference pool, or `reference_index`.
  - The editor decodes the edited crops.
- **The frames:** by default, the character's crops in order, going back and forth when the audio is longer. `frame_indices` chooses them. For a self-driven evaluation, `landmarks/source_indices.npy` gives each crop's time, because crops are missing where face detection failed.
- **The output:**
  - `.mp4` is H.264 at CRF 18 with AAC, to watch.
  - `.mkv` is lossless, to measure: H.264 in RGB at qp 0 with 16-bit PCM, so the decoded frames are the frames returned.
  - The output is the 256-px crop only; EX-07 adds the paste-back.
- **Building blocks**, for callers with models already in memory (for example a validation hook): `load_models`, `InferenceModels`, `render`, `predict_z_lips`, `edit_frames`, `write_video` and `bounce_indices`.
- `scripts/models/character_loader.py`: `pick_visual_editor` is public. It was private; the entry point uses it.
- **Removed** (`git rm`): `scripts/tests/manual_test_runner_stage2.py` and `scripts/tests/debug_zlips_usage.py`, and their entries in `scripts/tests/README.md`. The ticket allowed either calling the entry point or removing them:
  - The runner's checks (prediction quality, smoothness, sync) are EX-01's metrics.
  - `debug_zlips_usage.py` is a Stage 1 diagnostic, not an audio path. Besides the `mouth_mask=` keyword, its gradient check reads the `.grad` of a non-leaf tensor, which is always `None`.
- **Tests:** `scripts/tests/test_audio_to_video.py` (3), with randomly initialised models written as the trainers write them and a tiny VAE with the SDXL VAE's latent shape:
  - 2 s of audio give a 50-frame `.mp4` at 25 fps with 2 s of audio;
  - the `.mkv` decodes to exactly the frames returned;
  - the default frames go back and forth over a 30-frame character, and `frame_indices` of the wrong length raise.
