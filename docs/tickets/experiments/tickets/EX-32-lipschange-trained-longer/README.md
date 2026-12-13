# EX-32: LipsChange trained longer

| | |
|---|---|
| **Type** | Experiment |
| **Category** | Stage 1.5 (LipsChange) |
| **Source** | The PAPER.md addendum (2026-12-13): v3 trains LipsChange for 200k iterations (its batch is stated for Stage 1 only: 32); ours trained about 14k steps at batch 4 |
| **Depends on** | [RS-08](../../../research/tickets/RS-08-why-our-lipschange-moves-the-mouth-less/README.md) (a bug it finds comes first, D2) |
| **Related** | [BUG-21](../../../bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md) (the 10-epoch rehearsal), [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) Step 2 (the first LipsChange run), [RS-07](../../../research/tickets/RS-07-what-lipschange-is-for/README.md) (what LipsChange is for) |
| **Baseline** | LipsChange as the rehearsal ran it: 10 epochs, batch 4, learning rate 5e-5 cosine (`lipschange-uh1-ema29`, `1eba2e2`) |
| **Estimate** | No code; about 9 GPU hours a run |
| **Status** | Set aside (2026-12-13): Oliver chose RS-08's single-character form instead ([EX-33](../EX-33-lipschange-on-real-pairs/README.md)). RS-07 and RS-08 both expect a longer run of today's LipsChange cannot beat its base |

## Motivation

In v3, LipsChange is the model that runs at inference; the masked reconstruction editor is used only to train it. Ours runs the masked editor, because LipsChange has twice moved the mouth less than the editor it starts from ([EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md), [BUG-21](../../../bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md)). Both runs were short: about 14k steps at batch 4, some 56k samples, against v3's 200k iterations (6.4M samples if LipsChange keeps Stage 1's batch of 32, which v3 does not say; [RS-09](../../../research/tickets/RS-09-paper-md-s-addendum-checked/README.md)). The rehearsal's validation loss was still falling at its last epoch (EMA model: 63.51 after the first epoch, 58.15 at the last).

Oliver (2026-12-13), on whether LipsChange is for us: he expected it to improve the mouth's motion, and wants a model fit for real time, which in v3's design means running LipsChange rather than the masked editor. Whether the short budget is why ours loses motion "should test".

## Why it is on hold (2026-12-13)

Both research tickets reported after the agreement, and both expect the adoption rule below to fail:
- **[RS-08](../../../research/tickets/RS-08-why-our-lipschange-moves-the-mouth-less/README.md):** two thirds of LipsChange's pairs take its base's own cross-driven output as the target, on exactly the input cross-driven scoring gives it. Longer training can bring it closer to its base's motion, not past it. Over the rehearsal the motion fell at once (EMA epoch 1: closures 0.45, Sync-C 5.24) and recovered only partly (EMA epoch 9: 0.63, 6.04; the base 0.83, 6.34). RS-08 ranks a longer schedule fourth, as a diagnostic.
- **[RS-07](../../../research/tickets/RS-07-what-lipschange-is-for/README.md):** at v3's full budget, LipsChange's cross-audio LipScore is equal to the masked editor's or 0.01-0.03 lower (Table C.5). The paper does not claim it improves sync or motion.

RS-08's proposed test instead is a single-character LipsChange: real pairs from the character's own footage (a frame with a pose-matched donor's lower face pasted in as input, the real frame as target), one seed from the rehearsal's base, about a day of code and 1.5 GPU hours.

## What changes

The budget alone: 50 epochs instead of 10, every other setting as the rehearsal (batch 4, learning rate 5e-5 cosine over the run, the same pairs). About 70k steps, 280k samples: five times the rehearsal, still a third of v3's steps. The EMA of every 5th epoch is kept, so the readings can be followed over the run.

| Arm | Base editor | Seed | Epochs |
|---|---|---|---|
| Incumbent | Union hole #1, EMA epoch 29 | 42 | (the base itself, scored) |
| Incumbent | Union hole #2, EMA epoch 34 | 43 | (the base itself, scored) |
| LipsChange, 50 epochs #1 | Union hole #1, EMA epoch 29 | 42 | 50 |
| LipsChange, 50 epochs #2 | Union hole #2, EMA epoch 34 | 43 | 50 |

The bases are those of the rehearsal and its seed-43 counterpart (Union hole #2's best by DA-03's rule), so the result compares with the rehearsal. Union hole #1 is no longer the newest Stage 1 model; if the budget recovers the motion, LipsChange is then tried on the adopted Stage 1 model.

## Adoption rule

Written before the runs (proposed 2026-12-13; Oliver may change it before the launch):

- **LipsChange at 50 epochs replaces the masked editor at inference** only if both its seeds place above both bases by DA-03's rule on the selection clip, and the test clip does not reverse it.
- **The budget explains the lost motion** if, cross-driven on the selection clip, both seeds' Sync-C, spread ratio and MediaPipe closure recall are at least their base's, within the floor. If they rise over the run but stay below, a longer run is the next step; if they fall with training, the budget is not the cause (RS-08's other mechanisms are).

## Out of scope

Changing the pairs, the losses or the input (RS-08's variants), and the combined Stage 1 model as base.

## Done when

- [ ] Both runs end, from a committed revision recorded here.
- [ ] Their EMA epochs are scored on the selection clip, and the pick on the test clip.
- [ ] The readings over the run, against the rehearsal and the bases, and the verdict by the rule above.
