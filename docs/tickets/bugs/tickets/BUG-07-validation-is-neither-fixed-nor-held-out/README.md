# BUG-07: Validation is neither fixed nor held out

| | |
|---|---|
| **Type** | Bug (measurement) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §5 items 5 and 16 |
| **Affects** | Every number a training run reports, and best-checkpoint selection |
| **Depends on** | |
| **Related** | [EX-01](../../../experiments/tickets/EX-01-an-evaluation-harness/README.md), [EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md), [RS-04](../../../research/tickets/RS-04-a-training-dataset-with-a-quality-bar/README.md) (its held-out split) |
| **Estimate** | 1 day |
| **Status** | Done (2026-12-07) |

## Motivation

Two defects make the validation loss a poor guide:

1. **It is random.** The flip, the ColorJitter and the reference blur run on the validation split as on the training split: the dataset has no split check (`visual_editor_dataset.py:212`). Each validation epoch sees different inputs, so the loss moves for reasons unrelated to the model, and the "best" checkpoint is partly chance.
2. **It is not held out.** The split is random at the level of single frames, so every validation frame has near-identical neighbours one frame away in the training set, and the reference pool draws from all splits. Validation then measures memorisation of the character's footage, not generalisation to new footage, which is what the muted mouth is about.

**Example.** A validation frame at t = 1000 with training frames at t = 999 and 1001 is nearly a training frame: the validation loss can keep falling while the model gets worse on a new clip.

## What changes

1. No random augmentation on the validation split; the validation reference for each frame is fixed (seeded once).
2. Split by contiguous segments (or whole source clips), with a gap of at least a second between training and validation segments; the reference pool comes from the training split only.
3. RS-04's held-out clips, when chosen, are a third split that no training or validation step touches.

## Tests

- Two validation passes over the same model give identical losses.
- No validation frame lies within the gap of a training frame; no reference comes from outside the training split.

## Done when

- [x] Both tests pass; preprocessing writes the segment split.

## What was done

**Validation is not augmented** (item 1).
- `scripts/data/visual_editor_dataset.py`: only the `train` split is augmented.
  - The `val` and `test` splits are never flipped.
  - Each of their frames keeps one reference, drawn once from `rng_seed`. `make_datasets` gives the validation dataset the same seed on every rank, so the samples do not depend on the number of workers or on the rank.
- `scripts/training/training_strategy.py`: `compute_losses` takes `augment`, and `compute_validation_losses` passes `augment=False`. Validation therefore runs without ColorJitter on the z_lips source and without the reference-mouth blur. For the alternating strategy, both halves run this way.

**Split by segments with a gap** (item 2).
- `scripts/preprocessing/character_data_pipeline.py`:
  - `segment_split` cuts the frames into segments of `CONFIG.SPLIT_SEGMENT_SECONDS` (5 s, 125 frames). A seeded draw gives `round(ratio × segments)` whole segments to val and to test.
  - Every training frame closer than `CONFIG.SPLIT_GAP_SECONDS` (1 s, 25 frames) to a val or test frame is left out of every split.
  - The gap is counted in output frames. Frames without a face are skipped in the output, so the gap in the source is at least as long.
  - A clip too short for val, test and a training segment raises `ValueError`.
- `create_train_val_split` uses `segment_split`.
- `select_reference_pool` selects from the training split only. It raises `FileNotFoundError` when the split does not exist yet, and it removes an earlier pool's PNGs.
- `scripts/preprocessing/prepare_character.py` creates the split before it selects the references (applied by the main session as a patch, in `3919081`). `scripts/tests/test_real_data.py` and the pipeline's `__main__` run the steps in the same order.
- Sizes on DA-01's `obama_bench_train` (7,104 frames, with the default 10%/5% ratios):

  | | train | val | test | in the gaps |
  |---|---|---|---|---|
  | Random split | 6,039 | 710 | 355 | 0 |
  | Segment split | 5,688 | 750 (6 segments) | 354 | 312 |

**Held-out clips** (item 3). DA-01's held-out clip is a separate character, `obama_bench_test`, and no training or validation step reads a character's `test` split. No code change was needed.

**Tests:**
- `test_stage1_trainer.py::TestFixedValidation` (3):
  - the val split is not flipped, keeps its references, and gives the same samples in a worker whatever the worker's seed;
  - the val split is the same on every rank;
  - two validation passes of the alternating strategy give identical losses, with the blur and ColorJitter on and different torch seeds, while two training computations of the same batch differ.
- `test_data_pipeline.py` (5 new, 2 changed):
  - no training frame lies within the gap of a val or test frame;
  - val and test are whole segments;
  - the only frames in no split are the ones in the gaps;
  - too few frames raise;
  - the reference pool comes from the training split, and raises before a split exists.

**To redo on a prepared character** (the split and the reference pool; the latents do not depend on the split):

```
python -c "from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline as P; p = P('<name>', output_dir='<data>/characters'); p.create_train_val_split(); p.select_reference_pool()"
python -m flash_lips.scripts.preprocessing.prepare_character --name <name> --output-dir <data>/characters --validate-only
```

**Decided (Oliver, 2026-12-07):** the 5 s segments are accepted.

**Validation cost.** Each epoch validates 750 frames. With EMA, that is two passes, and with the alternating strategy each pass runs both halves: up to four forward passes per frame. Oliver decided to make the interval a setting:
- `training.val_every_n_epochs` in `base.yaml`, default 1 (every epoch). EX-02 sets it; `l40s.yaml` leaves it at 1.
- `Stage1Trainer` validates every N-th epoch and always the last one. The best and EMA-best checkpoints are chosen among the validated epochs only. The periodic checkpoints (every 10% of the epochs) are still saved; on an epoch that was not validated, their `val_losses` is `None`.
- Tests: `test_stage1_trainer.py::TestValidateEveryN` (6): with N = 3 over 7 epochs, epochs 2, 5 and 6 are validated (live and EMA); N = 1 validates every epoch; the bests come from validated epochs only; the periodic checkpoints are kept; N < 1 raises; `base.yaml` gives 1.
