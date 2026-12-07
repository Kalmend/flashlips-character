# BUG-19: Every DataLoader worker draws the same references and flips

| | |
|---|---|
| **Type** | Bug |
| **Found in** | [COHESION.md](../../../research/COHESION.md) §7 (RS-05); re-read by the main session |
| **Affects** | Stage 1 training: less variety in reference frames and flips than intended |
| **Depends on** | |
| **Related** | [BUG-07](../BUG-07-validation-is-neither-fixed-nor-held-out/README.md) (validation is random too), [EX-10](../../../experiments/tickets/EX-10-the-reference-must-not-supply-the-mouth/README.md) (which reference the editor sees) |
| **Estimate** | 1 hour |
| **Status** | Open |

## Motivation

`VisualEditorDataset` creates one `np.random.RandomState(42)` in `__init__` (`visual_editor_dataset.py:75`). It uses it for each sample's reference frame (`:204`) and flip (`:212`). The DataLoader (`train_stage1.py:120-128`) has no `worker_init_fn`. Each worker process therefore starts with an identical copy of that state and draws the identical sequence. The comment at `:72-74` says the workers "advance independently"; they advance in lockstep.

**Example.** With 6 workers, the k-th sample of every worker gets the same reference frame index from the pool and the same flip decision. Over an epoch the "random" draws repeat six times. The samples still differ, because the frame order is shuffled, so the effect is probably small, but the augmentation is less varied than the config says.

## What changes

1. Seed each worker differently: a `worker_init_fn` using `torch.utils.data.get_worker_info()`, or draws from torch's per-worker generator, which PyTorch already seeds per worker. Runs stay reproducible from the base seed.
2. Fix the comment.

## Tests

- Two workers return different reference indices and flip patterns for their first N samples. Re-running with the same seed reproduces both.

## Done when

- [ ] The test passes.
