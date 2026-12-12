# EX-28: The hole's shape

| | |
|---|---|
| **Type** | Experiment (Stage 1 runs with fixed holes of other shapes) |
| **Category** | Lips representation and expressiveness |
| **Source** | Oliver (2026-12-12): many published editors use a "half-moon" hole, flat on top and round below (LatentSync's, for one), where ours is curved on top; the round bottom may keep background out. Further mask experiments come after the full pipeline, in this ticket. The research: RS-06 (in progress); [COHESION.md](../../../research/COHESION.md) §2-3 (the masks of about 20 editors) |
| **Depends on** | The larger hole ([EX-25](../EX-25-a-larger-hole/README.md): arm D's result and the arm adopted), RS-06, and the full pipeline (Stage 1, 1.5 and 2) running end to end |
| **Related** | The fixed mask ([EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md)), the alignment ([EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md)), compositing ([EX-07](../EX-07-compositing-where-the-seam-sits/README.md): where the seam sits in the full frame) |
| **Baseline** | The arm EX-25 adopts, at its picked checkpoint |
| **Estimate** | Code: a shape is one more entry in `models/editor_mask.FIXED_REGIONS` and its latents (EX-25's code). Then a Stage 1 run per shape, about 10 h |
| **Status** | Parked (2026-12-12). Decided by Oliver: finish EX-19's, EX-24's and EX-25's runs, then the full pipeline (Stage 1, 1.5 and 2), optimised; then come back to the hole's shape here |

## Motivation

**Two things set a hole's shape, and the half-moon differs from ours in both.**
- **The top edge.** The half-moon's is flat across the face. Fixed mask #1's sits under the nose in the middle (row 146 of the 256-row crop) and slopes down over the cheeks to row 209 at its sides ([EX-25](../EX-25-a-larger-hole/README.md), Motivation).
- **The bottom.** The half-moon rounds off above the crop's bottom and leaves out its corners (background, neck, collar). Ours runs to the crop's bottom between columns 28 and 227.

**What EX-25 has measured about the top edge.**
- In Step 2 the band just above the hole carried most of the edited frame's mouth (the leak): the nose's base and tip, which move with the opening. The cheeks beside the hole carried none of it, on either clip.
- Raised hole (arm B) lifts the top edge by 16 rows, to row 130 in the middle, and hides the nose's base. It halved the leak and raised cross-driven Sync-C (test clip 6.59 → 7.05). Lip colour, seam and self-driven image got worse, most on the selection clip.
- Arm D, the rectangle from row 130 down, is a flat top: it also hides the cheeks beside the sloping sides. Its result, against B's, says whether a flat top adds anything once the nose's base is hidden.

**What the bottom may change.** A round bottom leaves the corners to the real frame, so there is less to generate and to learn. Oliver expects better fidelity from it. The risk is the chin: the hole must contain it at the widest opening, or the chin's outline outside the hole tells the editor how open the edited frame's mouth is.

**The mask Oliver sent** (said to be LatentSync's, 256 × 256): a half disc, 19.3% of the crop, rows 128-217 (50-85% of the height), columns 39-217. COHESION.md records LatentSync 1.6's mask as 40.7% of its crop, rows at 37-95% of the height. RS-06 reconciles the two and maps the published masks into this project's crop; heights in two crops compare only through their alignments.

## For now (Oliver, 2026-12-12)

Arm D's result stands in for a half-moon's: on this footage the two share the flat top, and they differ in the bottom corners. The caveat: a half-moon has less to generate than the rectangle, so it will probably have better fidelity.

## What to try (when it is picked up)

1. **A half-moon in this crop.** A flat top at the adopted arm's top row; a round bottom that still contains every training frame's chin and jaw, so that the bottom corners stay real. Read it against the adopted arm and arm D.
2. **What RS-06 proposes,** once it is reviewed.

Each shape is measured as EX-25's arms are: the leak and Sync-C cross-driven, the spread ratio, DA-03's rule on the selection clip, the image cost by region (`evaluation/hole_cost.py`: the band each shape adds, the hole they share, the face outside both), and the seam.

## Done when

- Each shape's leak, sync and image cost are read on both clips, beside the adopted arm's.
- Oliver has chosen the shape, or kept the adopted arm's.
