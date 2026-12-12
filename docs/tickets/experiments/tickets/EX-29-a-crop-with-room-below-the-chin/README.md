# EX-29: A crop with room below the chin

| | |
|---|---|
| **Type** | Experiment (the data prepared again at two crop framings, and a Stage 1 run on each) |
| **Category** | Data and the crop |
| **Source** | [EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md), step 2 (the chin is below the crop on every clip) and step 3 (more margin below the chin, set aside); [EX-28](../EX-28-the-hole-s-shape/README.md) ("Why the chin is not in the crop"); [RS-06](../../../research/tickets/RS-06-the-hole-s-shape/README.md) §2 (LatentSync's crop leaves room below the chin); Oliver (2026-12-12): rework the crop soon. At the right moment, lock in the best choices with the current crop, then change only the crop, both ways, check the quality and choose; the leaderboard resets after that and is no longer comparable |
| **Depends on** | The choices locked in on today's crop: the seamless face ([EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md)), the alignment ([EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md)), the hole ([EX-25](../EX-25-a-larger-hole/README.md)); the pick rule ([DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md)) |
| **Related** | The hole's shape ([EX-28](../EX-28-the-hole-s-shape/README.md): a hole that closes around the chin needs this crop), compositing ([EX-07](../EX-07-compositing-where-the-seam-sits/README.md)), more footage ([EX-27](../EX-27-stage-1-on-more-footage-of-the-same-character/README.md): another re-preparation) |
| **Baseline** | The model locked in on today's crop |
| **Estimate** | Code: the template's placement as a setting, and the crop size through preparation, latents and the models (to check). Then, per framing: the training character, the selection and test clips and DA-04's clips prepared again, and a Stage 1 run (about 10 h); both framings at once on Trainer-3 |
| **Status** | Agreed (2026-12-12). When: once today's crop's best choices are locked in, before Stage 2's data |

## Motivation

**The chin is below the crop in every frame.** The five-point alignment (`face_extraction.CANONICAL_LANDMARKS_5_NORMALIZED`, in the code since its first commit) puts the eyes at 35% of the crop's height, the nose's tip at 55% and the mouth's corners at 75%. That leaves 64 px below the corners. In `obama_bench_train`'s training frames the chin is a median 79 px below them and up to 120 px when the mouth is wide open (rows 256-314 of 256). V. EX-24's stable-points alignment keeps the same placement on average. V

**What that costs:**
- The editor never generates the chin's bottom, so a wider opening shows only down to the crop's edge. I
- Pasted back into the full frame, the jaw below the crop stays the edited frame's. Where the new mouth opens wider or less than the old one, the chin may not meet at the crop's edge (not measured; [EX-07](../EX-07-compositing-where-the-seam-sits/README.md)). I
- No hole can close around the chin, so the hole's shape below the mouth cannot be chosen ([EX-28](../EX-28-the-hole-s-shape/README.md)). V

**Others leave room.** LatentSync anchors on the eyebrows and the nose and puts them at 20% and 40% of its crop's height; for this face its crop ends about 7% of its height below the chin ([RS-06](../../../research/tickets/RS-06-the-hole-s-shape/README.md) §2). V

## The two framings (Oliver, 2026-12-12: both are tried)

Only the crop changes. The alignment, the hole's rule and the recipe are the ones locked in; the fixed region is made again from the landmarks in the new crop by the same rule.

| Framing | The face | What it costs |
|---|---|---|
| **A: 256 crop, smaller face** | about 0.8 of today's size, moved up, so that the chin at its lowest sits about 10 px above the bottom edge | the mouth gets about 20% fewer pixels across |
| **B: 320 crop, today's face** | today's size; the crop grows below the chin (and to the sides, to stay square) | the latent grid grows from 32 × 32 to 40 × 40: every model's input changes size (`models/config.py` `INPUT_SIZE`, `LATENT_SIZE`), and the compute per sample by about 56% |

**Centred on the face's outline, on average** (Oliver, 2026-12-12: "why can't we centre properly if we fix the cropping?"). Over the training frames the alignment holds the nose's base at column 129.5 (sd 2.3 px), while the face's outline is centred at column 120 (median; sd 5.3 px). The outline's centre follows the head's turn (r 0.98 with the share of the face's width on each side of the nose), and the head is turned a little on average: one cheek about 10% wider than the other. V (computed)
- **The constant part a better crop removes:** place the template so that the outline is centred on average. The mirrored hole for flipped samples then costs little. The placement is this character's, as EX-24's stable-points template already is. I
- **The part no crop removes:** a similarity transform cannot undo a turn of the head. When the head turns, the features and the face's edges move against each other, so the crop can hold one of them still, not both. It holds the features: the editor and the fixed hole need the mouth in one place, and the jaw's outline also moves with the opening, which is the leak EX-24 removes. So the hole still covers the outline's spread over the turns (EX-28: a quantile, or the mirrored hole for flipped samples). I

The sizes are estimates (I) from the training frames' chin; the exact placement is fitted on the training split's landmarks, with a margin, since the chin's landmarks lie on the chin line only roughly (Oliver, 2026-12-12, from `output/evaluation/ex28/lower_head.png`).

## When (Oliver, 2026-12-12)

Once the best choices on today's crop are locked in (EX-19, EX-24, EX-25), change only the crop, both ways, check the quality and choose. **The leaderboard resets then:** scores from two crops are not comparable, so the new crop starts its own.

**Before Stage 2's data** (proposed by Claude, agreed by Oliver, 2026-12-12). Stage 2 learns z_lips, which Stage 1's encoder reads from the crop, so Stage 2 trained on today's crop would be trained again on the new one. Work on the pipeline's code does not wait for it.

## How to compare the two framings

- Each against the other on its own selection and test clips, by DA-03's rule, and by eye.
- Against the locked-in model on today's crop only where the reading does not depend on the crop: Sync-C (SyncNet crops the face itself), the mouth's range and the leak against the driver. Image fidelity is read inside each crop and does not compare across crops, until compositing reads it in the full frame. I

## Done when

- Both framings are prepared, trained, picked and read on both clips, and looked at.
- Oliver has chosen the framing, and the leaderboard restarts on it.
