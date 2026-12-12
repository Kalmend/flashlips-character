# BUG-24: Stage 2's splits ignore Stage 1's, and its validation follows noise

| | |
|---|---|
| **Type** | Bug (held-out frames trained on; checkpoint choice by chance) |
| **Found in** | The Stage 2 audit (2026-12-12) |
| **Affects** | Every Stage 2 run |
| **Depends on** | |
| **Related** | [BUG-07](../BUG-07-validation-is-neither-fixed-nor-held-out/README.md) (the same, fixed for Stage 1), [BUG-14](../BUG-14-silent-fallbacks-against-agents-md/README.md) |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-12) |

## Motivation

1. **Stage 2's splits are drawn on their own** (`audio_sequence_pipeline.create_stage2_splits`).
   - **How:** it shuffles the speech sequences and deals them out by count. Nothing follows Stage 1's held-out segments, and nothing keeps `SPLIT_GAP_SECONDS` between them.
   - **On `obama_bench_train`:**
     - Stage 2's train split holds 429 frames of Stage 1's val split and 160 of its test split.
     - Stage 2's test split (132 frames) lies wholly inside Stage 1's train split.
   - **Why it matters:** the end-to-end pipeline cannot be measured on frames that neither stage trained on. Stage 2's val targets come from an encoder that trained on those frames.
2. **Validation draws new noise every time.**
   - **How:** each validation pass draws a fresh flow-matching time `t` and noise for every chunk (`train_stage2.py:276-277`, no generator).
   - **What follows it:** `audio_pipeline_best.pt` and the `ReduceLROnPlateau` schedule both follow that noise.
   - **On `obama_bench_train`:** validation is 6 chunks, so the noise is large against any real change.
3. **Without Stage 2 splits the dataset uses Stage 1's, with a warning** (`audio_predictor_dataset.py:133-138`). `prepare_character --audio-only` deletes `stage2/`, so a run after redoing the audio, without making the splits again, trains on Stage 1's random splits.
4. **`create_stage2_splits` reads its options with `or`** (`audio_sequence_pipeline.py:477-479`): a validation share of 0 becomes 0.1 and seed 0 becomes 42.
5. **No seed.** Two runs of the same command differ.

## What changed (2026-12-12)

1. **Stage 2's splits follow Stage 1's** (`AudioSequencePipeline.create_temporal_splits`).
   - Each Stage 2 sequence is cut where the Stage 1 split of its frames changes. Its frames in no Stage 1 split (the gaps) are dropped.
   - Each piece goes to its frames' split. Pieces shorter than `MIN_SEQUENCE_LENGTH_STAGE2` are dropped.
   - Without Stage 1's splits, Stage 2's are refused.
   - The split files keep one sequence per line.
2. **Validation is fixed** (`train_stage2.validation_loss`).
   - **What it scores:** every chunk at each time of `AUDIO_PREDICTOR_CONFIG.VAL_FLOW_TIMES` (0.1, 0.3, 0.5, 0.7, 0.9).
   - **The noise:** drawn from a CPU generator seeded with the run's seed (`AudioPipeline.forward(..., generator=)`).
   - **So:** the best checkpoint and `ReduceLROnPlateau` follow the model, not the draw.
3. **A character without Stage 2 splits is refused** by `AudioPredictorDataset`, which names the command that makes them. The fallback to Stage 1's splits is gone.
   - **The command:** `prepare_character --name <name> --stage2-splits-only` (new). It makes only `stage2/`, from the character's audio and Stage 1 splits; `--audio-only` would also redo the audio from the source videos.
4. **The options read with `or` are gone.** The validation share and the shuffle seed have no use once the splits follow Stage 1's.
5. **`--seed`** (default: the training config's `run.seed`) seeds the run and is recorded in every checkpoint (BUG-22).

**On `obama_bench_train`** (a dry run on the laptop's copy; the 48 speech sequences, 4,244 frames, of today's Stage 2 splits):

| Split | Stage 1 frames | Stage 2 before | Stage 2 now |
|---|---|---|---|
| train | 5,688 | 3,730 (589 of them in Stage 1's val or test) | 3,171 in 38 sequences |
| val | 750 | 382 | 540 in 6 sequences |
| test | 354 | 132 (all in Stage 1's train) | 116 in 2 sequences |

417 frames go: the gaps and the pieces too short to keep. Stage 2's split of a speech-only character is smaller than Stage 1's because it keeps only the speech sequences (EX-30 asks whether silences should stay).

**Before a Stage 2 run**, each character's Stage 2 splits must be made again (`prepare_character --name <name> --stage2-splits-only`), on every host that trains.

## Tests

- **Splits** (`test_stage2_data.py`, `TestStage2SplitsFollowStage1`):
  - On a synthetic character, every Stage 2 frame is in the split Stage 1 puts it in, and none is in a gap.
  - Pieces shorter than the minimum are dropped.
  - Without Stage 1's splits, Stage 2's are refused.
- **No splits:** the dataset refuses a character without Stage 2 splits.
- **`--stage2-splits-only`** runs the split step alone, and refuses `--clean`, `--audio-only`, `--validate-only`, `--same-frames-as` and videos.
- **Validation** (`test_train_stage2.py`): two passes over the same model give the same loss, even after the global generator moves; another seed gives another loss.

## Done when

- [x] The tests pass.
