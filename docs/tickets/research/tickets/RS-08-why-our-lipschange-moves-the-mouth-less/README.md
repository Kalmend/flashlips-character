# RS-08: Why our LipsChange moves the mouth less, and what a single-character LipsChange would change

| | |
|---|---|
| **Type** | Research |
| **Depends on** | |
| **Related** | [BUG-21](../../../bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md) (the rehearsal), [EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) Step 2 (the first LipsChange run and why it could not do better), [RS-07](../RS-07-what-lipschange-is-for/README.md) (the paper and the literature), [AUDIT.md](../../AUDIT.md) E4 and C5 (LipsChange inherits R_φ's muting and colour), [RECIPE.md](../../../RECIPE.md) (the LipsChange row) |
| **Baseline** | `dev` @ `da37653` |
| **Estimate** | Half a day |
| **Status** | In progress (2026-12-13): Opus subagent |

## Motivation

Oliver (2026-12-13), on the rehearsal's result: "If LipsChange's goal was to bridge the gap from self-driven to cross-driven in original paper, maybe it doesnt make sense for us. Or at least it should improve the cross driven sync scores and motion. The colour win is very little in my book. Or perhaps our lipschange should differ in some way because we have a single character."

The rehearsal, `lipschange-uh1-ema29` ([BUG-21](../../../bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md)), fine-tuned Union hole #1, EMA epoch 29 for 10 epochs. LipsChange's lips are the closest in colour to the real ones of 417 scored checkpoints (lip ΔE 3.59 to 1.44), but cross-driven its mouth closes less often (63% of the driver's closures against 83%), its range is smaller (spread ratio 0.822 to 0.781), Sync-C falls (6.34 to 6.08) and it follows the edited frame's mouth more (leak r 0.148 to 0.181-0.188). By DA-03's rule it places 181st of 417, its base 43rd.

## What is asked

1. **The mechanisms in our implementation** that could cost motion and raise the leak, each with its evidence in the code (file and line) and, where the data allows, in the scores or logs:
   - the pair directions and their targets: two thirds take the frozen R_φ's cross-driven output as the target;
   - what the input shows: the whole frame, the edited frame's own mouth included, against R_φ's hole;
   - where the pair's z_lips come from (permuted within a batch of 4, from the same speech);
   - the losses, what they judge and where;
   - the budget: 10 epochs, batch 4, learning rate 5e-5 cosine, about 14k steps, against v3's 200k iterations at batch 32 under OneCycle from 1e-4;
   - validation (the S̃ → S direction only), the EMA, the start from R_φ.
2. **What the scores and logs say**: how each reading moves from the base through LipsChange's EMA epochs 1, 3, 5, 7 and 9. Does the motion fall at once or with training? Does the leak? How do self-driven and cross-driven differ? The training and validation curves.
3. **Variants for one character**: for each, what it changes, the mechanism it targets, its expected effect on sync, motion, leak and appearance, its cost in code and GPU hours, and an adoption rule in the form AGENTS.md asks for ("adopted only if both its seeds place above both incumbent seeds by DA-03's rule on the selection clip, and the test clip does not reverse it"). Rank them.
4. **A recommendation**: whether Stage 1.5 is worth pursuing for this project, now or after Stage 1's motion improves, and the cheapest test that would decide it.

## Out of scope

Training, anything on a GPU, changing code. The paper's purpose and the literature (RS-07).

## Where things are

- Code: `scripts/training/train_lipschange.py`, `scripts/training/lipschange_trainer.py`, the losses they use, `scripts/data/visual_editor_dataset.py`.
- The rehearsal's scores: `output/evaluation/da03/scores_lipschange-uh1-ema29.json` (the base, `base_ema_epoch029`, and the nine LipsChange checkpoints); its pick among them, `pick_lipschange-uh1-ema29.md`; the pooled pick, `pick_all_with_lc.md`. Every other scored run: `docs/tickets/leaderboard_runs.json` names its score file.
- The rehearsal's training log and TensorBoard events: `output/ec2/trainer-2/lipschange-uh1-ema29/` (`train.log`, `output/logs/`).
- The first LipsChange run: [EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) Step 2, `output/ec2/trainer-2/ex02-lipschange/`.
- The metrics' definitions: [DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md), `scripts/evaluation/`.

## How to read this

- **V**: verified in the code at the baseline commit (file and line), or computed here from the files above. **I**: inferred; the basis is given. **?**: not determinable from what is on disk.

## Done when

- [ ] Each mechanism, with its evidence (1).
- [ ] The readings across the base and the EMA epochs, and the curves (2).
- [ ] The variants, ranked, each with an adoption rule (3).
- [ ] The recommendation and the cheapest deciding test (4).

## What was found
