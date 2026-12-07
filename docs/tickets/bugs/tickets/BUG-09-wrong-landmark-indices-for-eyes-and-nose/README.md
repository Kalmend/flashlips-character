# BUG-09: Wrong landmark indices for the eyes and nose, and an undefined one

| | |
|---|---|
| **Type** | Bug |
| **Found in** | [AUDIT.md](../../../research/AUDIT.md) §5 item 9; re-read by the main session |
| **Affects** | Reference selection (which frames make up the reference pool) |
| **Depends on** | |
| **Related** | [EX-10](../../../experiments/tickets/EX-10-the-reference-must-not-supply-the-mouth/README.md) (the reference pool) |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-07) |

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

- [x] Both tests pass; the indices are drawn on a face and checked by eye once.

## What was done

- `scripts/data/config.py`: the indices, read from InsightFace's 106-point layout drawn on public faces:
  - `LEFT_EYE_OUTER_IDX = 35` and `RIGHT_EYE_OUTER_IDX = 93`, the outer corners of the eyes on the image's left and right;
  - `NOSE_TIP_IDX = 86`;
  - `UPPER_LIP_CENTER_IDX = 62` and `LOWER_LIP_CENTER_IDX = 60`, the centres of the lips' inner edges.
  - The old indices, 60, 72 and 54, were two mouth points and the top of the nose bridge.
- `UPPER_LIP_CENTER_IDX` was defined rather than removed: `analyze_reference_diversity` uses it for mouth openness. Its only caller is the module's demo.
- Checked by eye on E01's faces: skimage's astronaut, and the faces of insightface's `t1.jpg`. The drawings are in `output/bug09/` (gitignored): `idx_astronaut.png` and `idx_t1_1.png`.
- The landmarks of those six public faces are in `scripts/tests/data/insightface_106_landmarks.json`, with their source.
- Tests in `test_data_pipeline.py::TestLandmarkIndices`:
  - on each face, the eye corners lie above the nose tip, which lies above every mouth point, and the nose lies between the eyes;
  - the lip centres are mouth points, upper above lower;
  - `analyze_reference_diversity` runs.
- Effect: reference selection now normalises the landmarks by the distance between the outer eye corners. Every character's reference pool has to be selected again; the commands are under BUG-07.
