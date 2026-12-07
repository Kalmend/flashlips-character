# BUG-13: There is no working audio-to-video path

| | |
|---|---|
| **Type** | Bug (broken scripts) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §2 "Compositing", §5 item 13; re-read by the main session |
| **Affects** | Every audio-driven test of the whole system; [EX-01](../../../experiments/tickets/EX-01-an-evaluation-harness/README.md) needs this path |
| **Depends on** | [BUG-02](../BUG-02-inference-crops-the-mouth-with-a-different-box/README.md), [BUG-11](../BUG-11-stage-2-crashes-on-its-final-save/README.md) |
| **Related** | [EX-07](../../../experiments/tickets/EX-07-compositing-where-the-seam-sits/README.md) (paste-back into the full frame) |
| **Estimate** | 1 day |
| **Status** | Open |

## Motivation

The only script that drives the editor from audio, `scripts/tests/manual_test_runner_stage2.py`, imports `LipsEncoder` from `flash_lips.scripts.models` (`:117`, `:148`), which no longer exists (the package exports `FlashLipsEncoder`), and calls the encoder with the wrong arguments (`:476`). `scripts/tests/debug_zlips_usage.py` passes a `mouth_mask=` keyword that does not exist (`:188`, `:291`). So nothing in the repo turns audio into video: an audio-driven muted mouth cannot be reproduced, let alone measured.

**Example.** Running the Stage 2 runner stops at the import with `ImportError: cannot import name 'LipsEncoder'`.

## What changes

1. One inference entry point (a module under `scripts/inference/`, not a test runner) that takes a checkpoint directory, a character and an audio file, and writes the edited 256-px crops as a video with the audio: audio → Stage 2 → z_lips → editor → decode. EX-07 adds the paste-back into the full frame.
2. The Stage 2 runner and `debug_zlips_usage.py` either call that entry point or go.

## Tests

- With randomly initialised models, the entry point runs end to end on a two-second clip and writes a video with as many frames as the audio has at 25 fps.

## Done when

- [ ] The test passes; one command makes a video from audio with trained checkpoints.
