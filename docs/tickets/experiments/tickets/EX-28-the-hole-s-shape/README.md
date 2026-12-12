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

## Oliver's proposal: a half-oval fitted to the character (2026-12-12)

One character means the hole can be fitted to its landmarks once: a flat top line, and a half-oval below it just large enough to contain the jaw and chin in every frame. It stays static, and it knows the character.

**The fixed region is already half of this.** It is the union of every training frame's mouth-and-jaw hull (InsightFace points 52-71, 0, 4-8 and 20-24), grown by 20 px and mirrored (`mask_generator.fixed_region`). Its curved top is the mouth's hull; the proposal replaces it with a fitted simple shape.

**Fitted on today's crop** (2026-12-12, laptop, CPU; the 5,688 training frames of `obama_bench_train`; a half-ellipse centred on the crop with its flat top at row 130, the smallest that contains each set; picture: `output/evaluation/ex28/half_oval_fits.png`, gitignored):

| What the half-oval must contain | Its share of the crop | Its bottom row |
|---|---|---|
| The fixed region (the hulls grown by 20 px) | 39.0% | columns 28-227 |
| The hulls grown by 10 px | 34.9% | columns 38-217 |
| The hulls, not grown | 31.0% | columns 49-206 |

Arm D's rectangle is 38.5%, Raised hole 33.1%.

- **In this crop the half-oval turns into the rectangle.** The chin point lies below the crop's bottom edge in every training frame (rows 256-314 of 256; [EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md) found the same on every clip), and the face is still wide at that edge. A half-ellipse that contains the jaw there needs nearly vertical sides: the best fits are 500-600 rows tall, so their curve lies far below the crop. V
- **What shrinks it is the margin, not the shape:** 39.0% with today's 20 px, 31.0% with none. V
- **So the half-moon's advantage needs the chin inside the crop.** A crop with room below the chin (a smaller face scale in the alignment, EX-09's step 3, set aside there because it changes every latent) would let the half-oval round off under the chin and leave the corners real. I
- **The same edge matters for the full pipeline.** The hole runs to the crop's bottom edge, which crosses the chin. Pasted back into the full frame, the jaw below the crop stays the edited frame's; where the new mouth opens wider or less than the old one, the chin may not meet at that edge ([EX-07](../EX-07-compositing-where-the-seam-sits/README.md), compositing; not measured). I

## What to try (when it is picked up)

1. **The crop with the chin inside it** (EX-09, step 3), if the full pipeline's compositing has not already made that change.
2. **Oliver's fitted half-oval on that crop:** a flat top at the adopted arm's top row, or at a row read from the nose's base landmarks; the smallest half-oval that contains every training frame's mouth-and-jaw hull with a margin; read at two margins. Read against the adopted arm and arm D.
3. **What RS-06 proposes,** once it is reviewed.

Each shape is measured as EX-25's arms are: the leak and Sync-C cross-driven, the spread ratio, DA-03's rule on the selection clip, the image cost by region (`evaluation/hole_cost.py`: the band each shape adds, the hole they share, the face outside both), and the seam.

## Done when

- Each shape's leak, sync and image cost are read on both clips, beside the adopted arm's.
- Oliver has chosen the shape, or kept the adopted arm's.
