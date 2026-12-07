# BUG-09: Wrong landmark indices for the eyes and nose, and an undefined one

| | |
|---|---|
| **Type** | Bug |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §5 item 9; re-read by the main session |
| **Affects** | Reference selection (which frames make up the reference pool) |
| **Depends on** | |
| **Related** | [EX-10](../../../experiments/tickets/EX-10-the-reference-must-not-supply-the-mouth/README.md) (the reference pool) |
| **Estimate** | Half a day |
| **Status** | Open |

## Motivation

`scripts/data/config.py` sets the eye corners to landmarks 60 and 72 and the nose tip to 54 (`:28-32`), and in the same file says landmarks 52–71 are the mouth (`:37-38`). An eye corner and the nose tip cannot be mouth points. Reference selection normalises landmarks with them (`reference_selection.py:150-156`), so the "diversity" it maximises is measured in a frame that moves with the mouth. `reference_selection.py:461` also reads `CONFIG.UPPER_LIP_CENTER_IDX`, which is not defined anywhere, so that function raises if called.

**Example.** If the normalising distance is measured between two mouth points, a wide-open mouth looks like a small face, and the reference pool's spread of poses is wrong.

## What changes

1. Correct indices for InsightFace's 106-point layout, checked by drawing the points on a face (`scripts/tests/visualize_masks.py` does similar drawing).
2. Define `UPPER_LIP_CENTER_IDX` or remove the code that uses it, whichever the function's callers need.

## Tests

- On a real face image, the eye corners lie above the nose tip, which lies above the mouth points.
- The function at `reference_selection.py:461` runs.

## Done when

- [ ] Both tests pass; the indices are drawn on a face and checked by eye once.
