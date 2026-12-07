# BUG-07: Validation is neither fixed nor held out

| | |
|---|---|
| **Type** | Bug (measurement) |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §5 items 5 and 16 |
| **Affects** | Every number a training run reports, and best-checkpoint selection |
| **Depends on** | |
| **Related** | [EX-01](../../../experiments/tickets/EX-01-an-evaluation-harness/README.md), [EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md), [RS-04](../../../research/tickets/RS-04-a-training-dataset-with-a-quality-bar/README.md) (its held-out split) |
| **Estimate** | 1 day |
| **Status** | Open |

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

- [ ] Both tests pass; preprocessing writes the segment split.
