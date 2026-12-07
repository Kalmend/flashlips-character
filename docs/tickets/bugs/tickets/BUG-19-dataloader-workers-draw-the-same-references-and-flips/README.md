# BUG-19: Every DataLoader worker draws the same references and flips

| | |
|---|---|
| **Type** | Bug |
| **Found in** | [COHESION.md](../../../research/COHESION.md) §7 (RS-05); re-read by the main session |
| **Affects** | Stage 1 training: less variety in reference frames and flips than intended |
| **Depends on** | |
| **Related** | [BUG-07](../BUG-07-validation-is-neither-fixed-nor-held-out/README.md) (validation is random too), [EX-10](../../../experiments/tickets/EX-10-the-reference-must-not-supply-the-mouth/README.md) (which reference the editor sees) |
| **Estimate** | 1 hour |
| **Status** | Done (2026-12-07) |

## Motivation

`VisualEditorDataset` creates one `np.random.RandomState(42)` in `__init__` (`visual_editor_dataset.py:75`). It uses it for each sample's reference frame (`:204`) and flip (`:212`). The DataLoader (`train_stage1.py:120-128`) has no `worker_init_fn`. Each worker process therefore starts with an identical copy of that state and draws the identical sequence. The comment at `:72-74` says the workers "advance independently"; they advance in lockstep.

**Example.** With 6 workers, the k-th sample of every worker gets the same reference frame index from the pool and the same flip decision. Over an epoch the "random" draws repeat six times. The samples still differ, because the frame order is shuffled, so the effect is probably small, but the augmentation is less varied than the config says.

## What changes

1. Seed each worker differently: a `worker_init_fn` using `torch.utils.data.get_worker_info()`, or draws from torch's per-worker generator, which PyTorch already seeds per worker. Runs stay reproducible from the base seed.
2. Fix the comment.

## Tests

- Two workers return different reference indices and flip patterns for their first N samples. Re-running with the same seed reproduces both.

## Done when

- [x] The test passes.

## What was done

- `scripts/data/visual_editor_dataset.py`: the reference and flip draws come from `_draws()`.
  - In a DataLoader worker, it reseeds the dataset's RNG once from `SeedSequence([worker torch seed, rng_seed])`.
  - The worker's torch seed is the loader's base seed plus the worker id. The base seed is drawn from the main process's torch generator, which `seed_everything(cfg.run.seed + rank)` seeds.
  - The training dataset's `rng_seed` is `DEFAULT_RNG_SEED + rank`.
- What this gives:
  - Workers and ranks draw different sequences.
  - A non-persistent loader draws anew each epoch.
  - A persistent loader continues its workers' sequences.
  - A run is reproducible from its seeds.
  - Outside a worker, the draws come from `rng_seed` as before.
- The comment that said the workers "advance independently" is replaced by the class docstring.
- The validation split draws nothing ([BUG-07](../BUG-07-validation-is-neither-fixed-nor-held-out/README.md)), so it is independent of the worker count and the rank.
- Tests in `test_stage1_trainer.py::TestWorkerDraws`:
  - Workers are simulated by a copy of the dataset per worker and its seed. The first 12 draws differ between two workers; the same base seed reproduces them, and another base seed (the next pass of a non-persistent loader) gives new ones.
  - Two ranks draw differently even from the same worker seed.
  - One test, marked `slow` (about 40 s on Windows, where workers are spawned), runs a real loader with two workers and finds different draws.
