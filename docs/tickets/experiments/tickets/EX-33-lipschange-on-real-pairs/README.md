# EX-33: LipsChange on real pairs from the character's own footage

| | |
|---|---|
| **Type** | Experiment (a training change behind a flag, and a Stage 1.5 run) |
| **Category** | Stage 1.5 (LipsChange) |
| **Source** | [RS-08](../../../research/tickets/RS-08-why-our-lipschange-moves-the-mouth-less/README.md) §3 variant 1 and §4; Oliver (2026-12-13): "i like the idea, lets try it" |
| **Depends on** | The combined model's picks ([EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md)) |
| **Related** | [BUG-21](../../../bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md) (the 10-epoch rehearsal), [EX-32](../EX-32-lipschange-trained-longer/README.md) (set aside for this one), [RS-07](../../../research/tickets/RS-07-what-lipschange-is-for/README.md), [DECISIONS.md](../../../research/DECISIONS.md) (which model runs at inference: undecided) |
| **Baseline** | Its base, without Stage 1.5: Stable rectangle, Shape-judged 15% #1, EMA epoch 49 (DA-03's pick of `combined-rect-stable-sj15-s42`) |
| **Estimate** | Code: about a day. Then about 1.5 GPU hours a seed, and about 1.3 of scoring |
| **Status** | In progress (2026-12-13): the pair mode is committed (`9ce082d`); seed 42 trains on Trainer-3 since 15:37 UTC, its scoring chained |

## Motivation

Today's LipsChange trains on pairs its frozen base makes. On two thirds of them the target is the base's own output, so it learns to imitate the base, muted mouth and leak included; and it sees the real mouth in its input, which it first learns to copy. The rehearsal came close to its base's motion from below and never reached it (RS-08 §1-2).

**Real pairs remove both causes.** For a training frame A, the input is A with the base's hole region taken from another real frame B of the same person, in almost the same head pose, with an unrelated mouth. The mouth code is A's and the target is A itself:
- every target is a real mouth, so nothing caps the motion at the base's;
- the visible mouth is never the answer, so copying it is penalised from the first step;
- the donor is the same person in the same light, so taking colour and texture from the visible lower face is still rewarded.

**Only one character makes this possible.** With many identities, as in the paper, no real frame shows one person making another frame's mouth in that pose, so the base has to synthesise it. One person in one setting gives thousands of real candidates (RS-08 §3).

**What it decides:** whether an editor without a hole can move the mouth as well as the masked one. If it can, it is the candidate to run at inference (DECISIONS.md: undecided), with LipsChange's image benefits: no hole edge, the collar and background untouched. If it cannot, Stage 1.5 is parked: the version with the best mechanism will have failed.

## The design (RS-08 §3, notes on variant 1)

- **Donors:** for each training frame A, B's opening fifth is drawn at random, then B is the nearest pose within it by the upper-face landmarks that do not move with the mouth, at least 1 s from A, from the training split only. Stratifying by opening keeps the mouths independent (r 0.06 against 0.61 for the nearest pose alone, on five-point crops); the poses stay within about a pixel.
- **Input:** A with the base's hole region (its fixed editor mask, the Rectangle hole on stable-point crops) taken from B, with a feathered edge. The pasted region is at least the hole, so that nothing outside it shows A's mouth.
- **Mouth code:** A's. **Target:** A. The base only initialises LipsChange; it is not run to make targets.
- **Losses, reference, schedule:** as the rehearsal (BUG-21): the same objective, a frame of the curated pool as the reference, 10 epochs, `--keep-ema-every 2`.
- **Validation:** the same pairs with seeded donors, so every pass sees the same inputs.
- **Risks:** the paste edge exists only in training and may become a cue; a donor's head turn may leave a step at the region's edge.

## Adoption rule (set before the runs)

- **The first test, seed 42,** from Stable rectangle, Shape-judged 15% #1, EMA epoch 49. Scored on `obama_bench_select_stable` with its base. **If none of its checkpoints places above its base by DA-03's rule, pooled with the combined runs' checkpoints, Stage 1.5 is parked.**
- **If one does,** seed 43 runs from Stable rectangle, Shape-judged 15% #2 at its DA-03 pick. **Adopted only if both its seeds place above both incumbent seeds (the two bases) by DA-03's rule on the selection clip, and the test clip does not reverse it.** Adopted means it is the model that runs at inference, which is Oliver's to confirm.
- Read alongside: cross Sync-C, the spread ratio, MediaPipe closures, the leak against the edited frame, lip ΔE (which LipsChange can flatter by copying the lips it sees, RS-08 §1.2) and the seam; and a comparison video.

## Runs

| Name | Run | Base | Seed | Commit | Host | Status |
|---|---|---|---|---|---|---|
| LipsChange on real pairs #1 | `ex33-real-sj15-s42` | Stable rectangle, Shape-judged 15% #1, EMA epoch 49 | 42 | `9ce082d` | Trainer-3 | Finished (2026-12-13 16:56 UTC): 10 epochs of 1,422 steps at batch 4, about 8 min each. Scoring since 16:56 UTC. Scoring chained (`da03-score-t3-ex33-s42`: the base and every kept editor on `obama_bench_select_stable`) |

- `train_lipschange --pairs real --config l40s --character obama_bench_train_stable --keep-ema-every 2 --seed 42 --allow-unrecorded-crop`. The base predates crop records; it was trained on these stable-point crops at the default placement.
- A first launch under `ex33-lc-real-sj15-s42` stopped at that crop check before training; its folder holds only the log.
- **The donors on stable-point crops:** pose distance median 0.16 px, p90 0.26 px (validation split). The crop pins the stable points, so the distance reads only what the fit leaves: the head's turn and tilt.

## The code (`9ce082d`)

- `data/real_pairs.py`: the donor table (training split, at least 25 frames away, five opening groups by the inner-lip gap, the nearest pose by the stable landmarks within the drawn group), the paste (the hole all B, blended into A over 4 px outside its edge), `RealPairDataset` (training draws the group on every load; validation once, from the dataset's seed).
- `training/lipschange_trainer.py`: `pair_mode` (`synthetic` default, `real`); R_φ is not run or kept in real mode; every checkpoint records the mode, and real runs record the donors' and the paste's settings.
- The masked losses cover the hole, as in the synthetic mode. Checked on the five-point `obama_bench_train`: donor pose median 0.65 px, p90 1.09 px, A-B opening r 0.044 (RS-08: 0.66 / 1.17 and 0.03-0.06).

## Done when

- [ ] The pair mode is coded and tested, and committed.
- [ ] Seed 42 is trained, scored and compared with its base; the rule above applied.
- [ ] If it passes: seed 43, both clips, and Oliver's decision.
