# BUG-24: Stage 2's splits ignore Stage 1's, and its validation follows noise

| | |
|---|---|
| **Type** | Bug (held-out frames trained on; checkpoint choice by chance) |
| **Found in** | The Stage 2 audit (2026-12-12) |
| **Affects** | Every Stage 2 run |
| **Depends on** | |
| **Related** | [BUG-07](../BUG-07-validation-is-neither-fixed-nor-held-out/README.md) (the same, fixed for Stage 1), [BUG-14](../BUG-14-silent-fallbacks-against-agents-md/README.md) |
| **Estimate** | Half a day |
| **Status** | Open (2026-12-12) |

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

## What changes

1. **Stage 2's splits follow Stage 1's.**
   - Each Stage 2 sequence is cut where the Stage 1 split of its frames changes, and its frames in no Stage 1 split (the gaps) are dropped.
   - Each piece goes to its frames' split. Pieces shorter than the minimum sequence length are dropped, as today.
2. **Validation is fixed:** for each chunk, the same grid of times `t` and the same noise from a seeded generator. The best checkpoint and the schedule follow the model, not the draw.
3. **A character without Stage 2 splits is refused**, with the command that makes them.
4. **`is None`** where `or` was.
5. **`--seed`**, recorded in the checkpoint.

## Tests

- **Splits:** on a synthetic character, no Stage 2 frame is in another split than Stage 1 puts it in, and none is in a gap.
- **Validation:** two passes over the same model give the same loss.
- **No splits:** a character without Stage 2 splits is refused.
- **Options:** a validation share of 0 and seed 0 are kept.

## Done when

- [ ] The tests pass.
