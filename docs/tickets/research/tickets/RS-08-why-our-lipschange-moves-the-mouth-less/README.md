# RS-08: Why our LipsChange moves the mouth less, and what a single-character LipsChange would change

| | |
|---|---|
| **Type** | Research |
| **Depends on** | |
| **Related** | [BUG-21](../../../bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md) (the rehearsal), [EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) Step 2 (the first LipsChange run and why it could not do better), [RS-07](../RS-07-what-lipschange-is-for/README.md) (the paper and the literature), [AUDIT.md](../../AUDIT.md) E4 and C5 (LipsChange inherits R_φ's muting and colour), [RECIPE.md](../../../RECIPE.md) (the LipsChange row) |
| **Baseline** | `dev` @ `da37653` |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-13), Opus subagent: two thirds of LipsChange's targets are its base's own cross-driven output, so it can approach its base's motion but not pass it; and with no hole it sees the mouth it should replace and copies it first. Motion falls at once and recovers only partly by epoch 9. Recommends keeping the paper's LipsChange out of the recipe and one test of a single-character form: real pairs from the character's own footage |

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

- [x] Each mechanism, with its evidence (1).
- [x] The readings across the base and the EMA epochs, and the curves (2).
- [x] The variants, ranked, each with an adoption rule (3).
- [x] The recommendation and the cheapest deciding test (4).

## What was found

### Summary

1. **Why it moves the mouth less.** Two mechanisms in the code explain what the scores show. Two more limit how far training got.
   - **Its target is its base.** Cross-driven, the scoring gives LipsChange a real frame and another moment's z_lips. Two thirds of its training pairs are exactly that, and their target is the frozen Stage 1 editor's own output for that z_lips. On that input, LipsChange is trained to reproduce Union hole #1, EMA epoch 29, with its muting and its leak. It can come close to its base's motion. Nothing in its training asks for more. **I** (from the code); every checkpoint stays below the base on every motion reading. **V**
   - **It sees the mouth it should replace, and copying that mouth is its default.** The editor adds a correction to the latent of its input. With no hole, the input holds the edited frame's real mouth. LipsChange starts from an editor that never saw anything inside its hole. It first copies (EMA epoch 1: the leak doubles and the motion is at its worst), then slowly learns to erase. **V** (code and scores) The colour and seam gains come from the same copying. The lip colour is measured against the edited frame's own lips, which LipsChange can see. **V**
   - **The budget ran out while the readings were still recovering.** There were 14,220 steps. The last three epochs trained at a fifth to a fortieth of the peak learning rate. **V**
   - **The validation could not see any of this.** It measures only the synthetic-input direction, and 95% of it is the whole-image perceptual term. It fell every epoch, while no cross-driven reading ever reached the base. **V**
2. **What the scores say.** The motion falls at once and recovers with training, but never back to the base.
   - At EMA epoch 1: leak r 0.311, spread 0.723, MediaPipe closures 0.45, Sync-C 5.24.
   - At EMA epoch 9: leak r 0.185, spread 0.780, closures 0.63, Sync-C 6.04.
   - The base: leak r 0.148, spread 0.822, closures 0.83, Sync-C 6.34.
   - The lip colour is at its best at once and holds (ΔE 1.40, then 1.43). The seam, the sharpness and the self-driven image drift back toward the base. **V**
   - Self-driven, LipsChange scores better on every image reading, because its input already is the answer. The gap between self- and cross-driven Sync-C widens from 1.48 to 1.82. **V**
3. **Variants, ranked:**
   1. Real pairs from the character's own footage (a single-character LipsChange).
   2. Targets made with a widened z_lips.
   3. The asymmetric loss, already in the code.
   4. A longer schedule.
   5. The paper's LipsChange on a better Stage 1, later.

   Only the first removes both mechanisms. The third and fourth are diagnostics: by the first mechanism, neither can beat the base. **I**
4. **Recommendation.**
   - **Keep the paper's LipsChange out of the recipe, now and after Stage 1's motion improves.** On a real frame its target is its base's output, so it can only trade motion for colour. That colour can be sought at inference ([EX-04](../../../experiments/tickets/EX-04-lab-colour-harmonisation-after-decoding/README.md), [EX-05](../../../experiments/tickets/EX-05-source-latents-outside-the-mouth/README.md)), which leaves the motion alone. **I**
   - **Stage 1.5 deserves one more test, in the single-character form (variant 1).** One seed, from the rehearsal's base. It costs about a day of code, about 1.5 GPU-hours of training and about an hour of scoring.
   - If none of its checkpoints places above Union hole #1, EMA epoch 29 by DA-03's rule, park Stage 1.5.

Code is cited at `da37653`. The LipsChange code is the same at the rehearsal's commit `1eba2e2`:
- `git diff 1eba2e2 da37653` changes nothing in `lipschange_trainer.py`, `train_lipschange.py`, `visual_editor_dataset.py`, `losses.py` or `visual_editor.py`.
- At the scoring commit `ac98840`, `scripts/evaluation/` differs from `da37653` only in `leaderboard.py`.

**V** Numbers come from:
- `output/evaluation/da03/scores_lipschange-uh1-ema29.json`;
- the pooled pick, `pick_all_with_lc.md`;
- the run's `train.log` and TensorBoard events, read with tensorboard's `EventAccumulator`;
- for one check in section 3, the laptop's `data/characters/obama_bench_train` landmarks.

**Names.** The checkpoint tags are 0-based: `lipschange_ema_epoch001` is the EMA after the second epoch (`lipschange_trainer.py:446-448`; the run used `--keep-ema-every 2`, `run.json`). In the tables:
- **Base**: Union hole #1, EMA epoch 29.
- **EMA 1 … EMA 9**: LipsChange on Union hole #1, EMA 29, EMA epoch 1 … 9.
- **Live 9**: LipsChange on Union hole #1, EMA 29, epoch 9 (lowest validation loss, final). `lipschange_best` and `lipschange_ema_best` are the same weights as live 9 and EMA 9 (BUG-21).

### 1. The mechanisms in our implementation

#### 1.1 The pair directions and their targets

- **The directions.** Each sample draws its direction independently: S → S̃ with probability 2/3, S̃ → S otherwise (`lipschange_trainer.py:52`, `:271`).
  - S → S̃: the real frame S is the input, and R_φ's edit S̃ is the target (`:279-281`).
  - S̃ = R_φ(S with R_φ's hole zeroed, reference, the other sample's z_lips), made by the frozen R_φ (`:209-210`, `:126-130`).
  - **V**
- **This is the scoring's input.** Cross-driven, a LipsChange checkpoint gets the whole real frame and the driver's z_lips (`scripts/evaluation/stage1.py:282`, `:292-294`). So on two thirds of training pairs, the input is of the scored kind and the target is R_φ's cross-driven output. **V**
- **The ceiling.** Where the target is R_φ's output, the loss is lowest when L_θ's output equals it. So the S → S̃ pairs pull L_θ's cross-driven motion toward R_φ's, not past it. Two things follow:
  - **The leak.** R_φ's target carries R_φ's own leak (r 0.148 with the edited frame). L_θ is rewarded for reproducing it. It can do so more easily, because it sees the mouth that R_φ had to guess from the jaw and the crop. **I**
  - **The real targets do not lift it.** The other third has real targets but synthetic inputs. **I**
    - R_φ's outputs are easy to tell from real frames. The base's lips differ in colour from the edited frame's by ΔE 3.59. Inside the hole's edge the colour shifts by ΔE 2.95. Its mouth reads as the edited frame blurred by σ 0.99 px. **V**
    - So L_θ can learn two behaviours: imitate R_φ on a real frame, and restore the real mouth on a synthetic one. **I**
    - The validation loss (synthetic input, real target) fell throughout (section 2). Yet no checkpoint's cross-driven motion reached the base's. This fits only partial transfer from the synthetic-input direction to real frames. **I**
- **The same direction on another base.** LipsChange #1 on Landmark-mask baseline #1 ([EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) Step 3, test clip, older harness) lost range too: cross spread 0.740 to 0.705, Sync-C 4.24 to 4.16. Its leak stayed at 0.28, its base's level. **V**

#### 1.2 What the input shows

- **The whole frame.** L_θ's input is the whole frame, unmasked, for training and validation (`lipschange_trainer.py:297-305`) and for scoring (`stage1.py:292`). **V**
- **A correction to the input.** The editor's output is the decoded latent of its input plus a correction: `z_out = z_masked + delta_z` (`visual_editor.py:327`, `:352-355`). So a zero correction copies the input, the edited frame's mouth included. Everything else has to be learnt. **V**
- **The start had never seen a mouth in its hole.** R_φ was trained only on frames with its hole zeroed (`visual_editor_dataset.py:311-312`; `training_strategy.py:386-389`). L_θ starts as a copy of R_φ (`lipschange_trainer.py:515-518`). **V**
  - So L_θ's first steps on whole frames are outside anything R_φ learnt. Shrinking the correction, that is copying the input, is the fastest way down from there. **I**
  - The EMA's validation loss after the first epoch, which still holds 24% of the starting weights, is above the live model's: 63.51 against 61.15. **V**
- **The scores show the copying, and its fading.** At EMA epoch 1 (2,844 steps), the readings that reward copying the input are at their best:
  - self-driven mouth PSNR 31.1 dB;
  - lip ΔE 1.40;
  - seam ΔE inside 1.48;
  - the sharpest mouth (σ 0.83 px).

  The readings that punish it are at their worst: leak 0.311, spread 0.723, closures 0.45. Both groups then move back toward the base together (section 2). **V**
- **Colour and motion are one mechanism.** Lip ΔE compares the output's lips with the lips of the frame it edits (`scripts/evaluation/mouth_metrics.py:55-56`, `:295-301`). LipsChange sees those lips and keeps them. Leak and closures read the same keeping as a mouth that follows the edited frame. **V** (definitions) / **I** (one cause)
- **Why closures suffer most.** A seal needs both lips to meet. A little of an open input mouth (teeth, dark cavity) left in the output breaks the seal, while it moves the average opening only a little. MediaPipe closures fall by 0.20, three tie thresholds (0.067). The spread falls by 0.042, 4.7 thresholds of 0.009 but a 5% change. **V** (numbers) / **I** (why)
- **The weights of the two mouths.** A two-variable fit on the reported FAN correlations reads LipsChange as following the driver less and the edited frame more:
  - at EMA epoch 9: about 0.69 × driver + 0.22 × edited frame, in the driver's opening units;
  - for the base: 0.73 × driver + 0.20 × edited frame;
  - at EMA epoch 1: 0.60 × driver + 0.29 × edited frame.

  The fit uses r with the driver, r with the edited frame, the driver's r with the edited frame (−0.10) and the spread ratio. **V** (computed here) It is a reading of summaries, not a fit per frame (Gaps).

#### 1.3 Where the pair's z_lips come from

- **The draw.** Each sample takes the z_lips of another sample of its batch of 4, by a cyclic shift of 1 to 3 (`lipschange_trainer.py:55-68`, `:257-258`). The training loader shuffles (`train_lipschange.py:125`). So the partner is a random moment of the same 4.7 minutes. **V**
  - On the laptop's copy, random training pairs have uncorrelated openings: r 0.007 over 20,000 pairs at least 1 s apart, InsightFace lip points. **V** (computed here)
  - The scoring's driver is also another moment of the same speaker. **V**
- **The encoder.** z_lips come from the frozen lips encoder in eval mode, without colour jitter (`:133-135`, `:254`), as at scoring. **V**
- **No mismatch.** The pairs are drawn like the scoring's. This is not a cause of the lost motion. **I**
- **Closures are a minority lesson.** On the selection clip, MediaPipe reads 252 of 1,485 frames as sealed (17%). **V** So about one pair in six asks for a seal. Two thirds of those take R_φ's seal as their target, and R_φ seals 83% of the time. **I**
- **The paper.** v3 borrows the "random mouth" from another identity and does not say how it is drawn (RS-09). With one character, ours cannot borrow across identities. **V** (RS-09)

#### 1.4 The losses: what they judge and where

The loss is Stage 1's (`lipschange_trainer.py:523`; `losses.py:383-425`; weights `models/config.py:133-138`). For each pair it compares L_θ's output with the pair's target: R_φ's output for S → S̃, the real frame for S̃ → S (`:307-309`). The shares below are from the last epoch's logged terms, which are already weighted.

| Term | Weight | Where | Share of training loss | Share of validation loss |
|---|---|---|---|---|
| Latent L1 | 0.1 | the whole latent | 0.06% | 0.04% |
| Masked latent L1 | 0.1 | R_φ's hole, in the latent | 0.12% | 0.07% |
| Masked pixel L1 | 10 | R_φ's hole (28.2% of the crop) | 0.3% | 0.3% |
| Lips pixel L1 | 100 | The lips: for a synthetic target, S's and those of the frame its z_lips came from (`:277`) | 3.9% | 3.9% |
| VGG perceptual | 50 | The whole image | **95.5%** | **95.5%** |
| VGGFace | 5 | The whole image | 0.2% | 0.2% |

- **Only imitation asks the mouth to follow z_lips.** On a real frame, no term asks the mouth to follow z_lips except by imitating R_φ's output. There is no sync, landmark or shape term. **V**
- **Where z_lips does not fix the mouth, L1 picks the middle.** In the real-target direction, a 32-D z_lips does not fix every pixel of the mouth. The L1 terms then favour the median mouth, the same pull toward muting that Stage 1 has. **I**
- **The asymmetric option (`--asymmetric-loss`, off in the rehearsal) leaves most of the imitation in place.** It zeroes only the masked and lips terms of the synthetic targets (`:311-317`). The VGG term (95% of the loss) and the latent L1 still compare the whole output, mouth included, with R_φ's. **V**
- **Why validation runs higher than training.** Validation is all real targets. Training is two thirds synthetic, and a synthetic target is a decoded latent, like L_θ's own output. A real target holds detail no VAE round trip keeps. **I**
  - If the real-target pairs score on training frames as on validation frames, the split is as below. **I**
    - The synthetic-target pairs' loss fell from 32.9 to 22.1 (−33%), and their lips term from 2.47 to 0.84 (−66%).
    - The real-target loss fell from 61.2 to 58.2 (−5%), and its lips term from 2.97 to 2.27 (−24%).
  - So most of what training learnt was to imitate R_φ.

#### 1.5 The budget

| | Ours (the rehearsal) | v3's LipsChange |
|---|---|---|
| Steps | 10 epochs × 1,422 = 14,220 (5,688 frames, batch 4, last short batch dropped) | 200k iterations |
| Batch | 4 (`train_lipschange.py:201`; `run.json`) | not stated for LipsChange (RS-09; v3 gives batch 32 for reconstruction only) |
| Samples | 56,880, 10 passes over the frames | at batch 32 it would be 6.4M (113× ours) |
| Learning rate | 5e-5, cosine to 0, stepped once per epoch (`lipschange_trainer.py:167-169`, `:413`) | OneCycle from 1e-4 (§4.2, shared with Stage 1) |
| Start | Union hole #1, EMA epoch 29: about 30 epochs at batch 16 | R_φ after 1M iterations |

**V** (ours; the paper as PAPER.md and RS-09 read it)

- **The step count.** Our fine-tune is 7% of the paper's steps. In samples, it is a third of what made its own base (56,880 against about 170,000). **V** (arithmetic)
- **The learning rate.** Per epoch (TensorBoard logs it after each step of the schedule): 5.0e-5, 4.9e-5, 4.5e-5, 4.0e-5, 3.3e-5, 2.5e-5, 1.7e-5, 1.0e-5, 4.8e-6, 1.2e-6. **V**
- **The plateau is the schedule's end.** The last two epochs moved the cross readings by at most one tie threshold (section 2). Their learning rate was under a tenth of the peak. So the plateau is the schedule ending, not training converging. **I**

#### 1.6 Validation, the EMA and the start

- **Validation measures one direction only.** It takes the S̃ → S direction with each sample's own z_lips (`:268-269`, `:387`). That measures how well an editor restores the real mouth on a synthetic frame. It never measures a real frame driven by another frame's z_lips, which is what the scoring measures and what fell. **V**
  - It was the right fix for picking by loss (BUG-21). Since BUG-21 the checkpoint is picked by DA-03's scores instead, so its blindness costs nothing at the pick. It also cannot warn while training. **V**
- **The EMA.** Its decay is 0.999 per step (`base.yaml:107`): a time constant of 1,000 steps, 0.7 epoch. **V**
  - At EMA epoch 1 the starting weights still count for 6%. **V** (arithmetic)
  - At epoch 9 the EMA and the live weights agree within the tie thresholds on spread (0.780 and 0.780), leak (0.185 and 0.181) and closures (0.627 and 0.631). They place 186th and 181st. The EMA is not a factor. **V**
- **The start from R_φ.** See 1.2: R_φ never saw pixels in its hole, so the first epochs learn to copy, and the rest of the run unlearns it. **V** (code) / **I** (order)
- **The reference.** LipsChange gives R_φ and L_θ the pool reference unblurred (`:209-210`, `:303`). Stage 1 blurred the reference's mouth in 80% of batches (`base.yaml:37-38`, `training_strategy.py:375-377`). The comment there says this keeps the editor from learning "clear reference → copy".
  - v3's Fig. 3 appears to use the lip-altered frame itself as LipsChange's reference (RS-09, **I**).
  - Whether L_θ leans on the reference's mouth (a third, unrelated mouth) cannot be read from the scores: the harness has no leak reading toward the reference. **?**

### 2. What the scores and logs say

Cross-driven unless marked, on the selection clip (1,485 frames; the real footage reads Sync-C 7.95). "Tie" is DA-03's tie threshold. Sync-C, seam and image readings are reported beside DA-03's rule, not ranked.

| Reading | Base | EMA 1 | EMA 3 | EMA 5 | EMA 7 | EMA 9 | Live 9 | Tie |
|---|---|---|---|---|---|---|---|---|
| **Place of 417, DA-03 pooled** | **43** | 344 | 235 | 213 | 193 | 186 | 181 | |
| Sync-C | **6.34** | 5.24 | 5.95 | 6.03 | 6.06 | 6.04 | 6.07 | |
| Spread ratio (FAN; 1 = the driver's range) | **0.822** | 0.723 | 0.766 | 0.767 | 0.775 | 0.780 | 0.780 | 0.009 |
| r with the driver (FAN) | **0.858** | 0.785 | 0.838 | 0.845 | 0.848 | 0.853 | 0.855 | 0.009 |
| Leak: r with the edited frame (FAN) | **0.148** | 0.311 | 0.206 | 0.195 | 0.196 | 0.185 | 0.181 | 0.009 |
| Closures made, of the driver's (MediaPipe) | **0.83** | 0.45 | 0.53 | 0.57 | 0.62 | 0.63 | 0.63 | 0.067 |
| Velocity spread (FAN) | **0.898** | 0.793 | 0.833 | 0.835 | 0.841 | 0.842 | 0.839 | 0.015 |
| Blendshapes: r with the driver / with the edited frame | **0.572 / 0.165** | 0.411 / 0.334 | 0.480 / 0.244 | 0.502 / 0.223 | 0.508 / 0.214 | 0.511 / 0.209 | 0.513 / 0.209 | 0.006 |
| Weights of driver / edited frame (fit, 1.2) | 0.73 / 0.20 | 0.60 / 0.29 | 0.67 / 0.23 | 0.67 / 0.22 | 0.68 / 0.22 | 0.69 / 0.22 | 0.69 / 0.21 | |
| Lip colour ΔE against the edited frame | 3.59 | **1.40** | 1.44 | 1.44 | 1.43 | 1.43 | 1.43 | 0.125 |
| Seam ΔE inside the hole | 2.95 | **1.48** | 1.60 | 1.64 | 1.68 | 1.70 | 1.69 | |
| Teeth ratio / cavity ratio (1 = the driver's) | 0.62 / **0.91** | 0.63 / 0.81 | 0.65 / 0.83 | 0.66 / 0.83 | 0.68 / 0.82 | 0.68 / 0.81 | **0.69** / 0.79 | 0.003 / 0.007 |
| Mouth blur, as σ (px) | 0.99 | **0.83** | 0.85 | 0.86 | 0.88 | 0.88 | 0.88 | |
| Self: Sync-C | 7.81 | 7.86 | 7.90 | 7.87 | 7.87 | 7.86 | 7.87 | |
| Self: spread ratio | 0.974 | 0.955 | 0.967 | 0.968 | 0.963 | 0.963 | 0.964 | |
| Self: closures (MediaPipe) | **0.96** | 0.92 | 0.89 | 0.89 | 0.87 | 0.88 | 0.88 | |
| Self: mouth PSNR (dB) | 27.4 | **31.1** | 30.7 | 30.5 | 30.4 | 30.2 | 30.2 | |
| Self: lip ΔE | 3.57 | **0.92** | 1.03 | 1.04 | 1.05 | 1.07 | 1.07 | |
| Self minus cross Sync-C | **1.48** | 2.62 | 1.95 | 1.84 | 1.81 | 1.82 | 1.80 | |

**V** (the score file; the places from `pick_all_with_lc.md`; the fit computed here)

- **The motion falls at once, then recovers with training, never to the base.**
  - EMA epoch 1 is the worst checkpoint on every motion and leak reading, 344th of 417. Every later one is better, to 181st-186th.
  - By EMA epoch 9 the readings have come back part of the way from EMA epoch 1 toward the base:
    - r with the driver: 93%;
    - leak: 77%;
    - Sync-C and SyncNet's distance: 73%;
    - blendshape r: 62%;
    - spread: 57%;
    - MediaPipe spread, closures and velocity spread: 46%.
  - At EMA epoch 9 the base still leads by:
    - 4.7 tie thresholds on spread;
    - 4.2 on the leak;
    - 3 on closures;
    - 3.8 on velocity spread.

  **V**
- **The last epochs hardly move.** From EMA epoch 7 to 9, the spread moves 0.005, the leak 0.011 and closures 0.012: about one threshold or less, at the end of the learning-rate schedule. **V**
- **The leak follows the motion.** It doubles at once (0.148 to 0.311) and falls back to 0.185. Every `*_edited` reading moves the same way: blendshapes, width, area, teeth and cavity. **V**
- **The appearance gains arrive at once and then partly give way.** Each reading's move back toward the base by EMA epoch 9:
  - lip ΔE: 1%;
  - self-driven lip ΔE: 6%;
  - seam ΔE: 15%;
  - self-driven mouth PSNR: 24%;
  - blur: 36%.

  **V**
  - The motion recovers faster than the appearance gives way. **V**
  - Why the lip colour does not move at all is not settled. A colour shift is a small pixel error next to a wrong mouth shape, so the loss may barely push it. **?**
- **DA-03 counts LipsChange worse on the appearance family as well** (91.4 against 74.4).
  - It gains on lip ΔE, teeth ratio and teeth r.
  - It loses on cavity ratio (0.91 to 0.79) and cavity r (0.68 to 0.64), which follow the mouth's opening.
  - Part of the extra teeth is the edited frame's: teeth r with the edited frame rises from 0.22 to 0.26.
  - The seam is not ranked.

  **V**
- **Self-driven against cross-driven.**
  - Self-driven, the input already shows the right mouth, so copying it is right. LipsChange gains 2.8 dB of mouth PSNR and 2.5 ΔE of lip colour, with Sync-C unchanged (7.81 to 7.86). **V**
  - Cross-driven, the same copying costs motion. The self/cross Sync-C gap widens from 1.48 to 1.82; at EMA epoch 1 it is 2.62. **V**
  - In our implementation LipsChange widens the gap between self- and cross-driven. Self-driven image scores cannot judge it: they rank its worst cross-driven checkpoint (EMA epoch 1) best. **V**
  - Self-driven closures also fall (0.96 to 0.88). Why is not known. **?**
- **The training and validation curves.** From `train.log` and the TensorBoard events; validation is the S̃ → S pairs of the 750 validation frames, the same every epoch. **V**

| Epoch (0-based) | Learning rate | Train total | Train lips | Validation, live | Validation, EMA | Validation lips, EMA |
|---|---|---|---|---|---|---|
| 0 | 5.0e-5 | 42.33 | 2.64 | 61.15 | 63.51 | 3.42 |
| 1 | 4.9e-5 | 39.04 | 1.96 | 60.11 | 59.89 | 2.53 |
| 2 | 4.5e-5 | 38.54 | 1.85 | 59.49 | 59.16 | 2.41 |
| 3 | 4.0e-5 | 37.55 | 1.73 | 59.20 | 58.84 | 2.37 |
| 4 | 3.3e-5 | 37.02 | 1.63 | 58.93 | 58.60 | 2.33 |
| 5 | 2.5e-5 | 35.96 | 1.52 | 58.61 | 58.41 | 2.30 |
| 6 | 1.7e-5 | 35.37 | 1.45 | 58.40 | 58.29 | 2.29 |
| 7 | 1.0e-5 | 34.51 | 1.38 | 58.34 | 58.21 | 2.28 |
| 8 | 4.8e-6 | 34.10 | 1.33 | 58.20 | 58.17 | 2.28 |
| 9 | 1.2e-6 | 34.15 | 1.32 | 58.17 | 58.15 | 2.27 |

- **Training loss.** It falls every epoch but the last, by 19% in all. Its lips term halves. Most of the fall is in imitating R_φ (1.4). **V** / **I**
- **Validation.** It falls 5% for the live model and 8% for the EMA. Two thirds of the EMA's fall comes in the first epoch (63.51 to 59.89; lips term 3.42 to 2.53). After that it falls 0.7 an epoch at first and 0.02 at the end. **V**
- **Validation cannot compare with the base.** After EMA epoch 1, validation and the cross-driven readings improve together. But validation reached its lowest while every checkpoint stayed below the base cross-driven, and it has no reading for the base. It cannot tell a LipsChange that beats its base from one that does not. **V**

### 3. Variants for one character

**Costs.**
- The rehearsal trained for 1 h 49 min on one L40S (`started_at`, `finished_at`). **V**
- Scoring takes about 11 minutes per checkpoint per process (DA-03). A run's six checkpoints and its base take about 1.3 GPU-hours in one process. **I**

**Adoption rule, the same for each variant (AGENTS.md's form).** For Stage 1.5, the incumbent is the Stage 1 checkpoint without Stage 1.5.
- Seed 42 starts from Union hole #1, EMA epoch 29; seed 43 from Union hole #2, EMA epoch 34 (that run's best by DA-03's rule, 92nd of 417).
- **Adopted only if both its seeds place above both incumbent seeds, Union hole #1, EMA epoch 29 and Union hole #2, EMA epoch 34, by DA-03's rule on the selection clip, pooled with every scored checkpoint, and the test clip does not reverse it.**
- On the recipe's Stage 1 once it is locked, the same rule holds with Stable rectangle #1 and #2 as the incumbents.

| Rank | Variant | What it changes | Mechanism it targets | Expected effect (I) | Cost |
|---|---|---|---|---|---|
| 1 | **Real pairs from the character's own footage** | Replaces R_φ's synthesis. For each frame A, a donor frame B (below) lends the hole region. The input is A with R_φ's hole region taken from B, with a feathered edge. z_lips is A's, and the target is A itself, a real frame. R_φ only initialises L_θ. Validation uses the same pairs, with seeded donors | Both. Every target is real, so nothing caps the motion at R_φ's (1.1). The visible mouth is never the target's, so copying it is penalised from the first step (1.2). The donor is the same person in the same light, so taking colour and texture from the visible lower face is still rewarded | Sync-C and motion at or above the base's: the targets are real mouths, as in Stage 1's self-reconstruction. Leak below the rehearsal's, perhaps below the base's. Lip colour between the two. **?** The paste edge exists only in training and may become a cue | Code: about a day (donor table from the landmarks, the dataset item, a trainer path without R_φ's forward, tests). GPU: about 1.5 h per seed (no R_φ forward), plus scoring |
| 2 | **Targets made with a widened z_lips** | S̃ is made with z̄ + g(z − z̄), g = 1.5, z̄ the mean z_lips over the training frames (EX-09's gain). Everything else as the rehearsal | The ceiling (1.1): the targets move more than R_φ does ungained. On Union hole #1 at its lowest validation loss, z_lips ×1.5 raised cross spread from 0.78 to 0.90, Sync-C from 6.48 to 6.97, and cut the leak from 0.161 to 0.146 (EX-09, test clip) **V** | Spread and Sync-C above the rehearsal's; the leak about the rehearsal's (copying remains); colour as the rehearsal's. It may pass the base on shape and motion, not on leakage | Code: a few hours. GPU: as the rehearsal |
| 3 | **The asymmetric loss** (`--asymmetric-loss`) | Synthetic targets lose their masked and lips L1 terms | Part of the ceiling: the pixel terms stop pulling toward R_φ's mouth. VGG (95%) still pulls | Motion a little above the rehearsal's; unlikely to pass the base. Mainly a diagnostic: it shows how much of the ceiling acts through the pixel terms | Code: none. GPU: as the rehearsal |
| 4 | **A longer schedule** (30 epochs, cosine) | Three times the steps, with the learning rate above 1e-5 for longer | The budget (1.5) | Motion and leak closer to the base, from below (1.1). The seam and sharpness drift further back toward the base. A diagnostic for 1.5, not a candidate | Code: none. GPU: about 5.5 h per seed, plus scoring |
| 5 | **The paper's LipsChange on a better Stage 1** | The rehearsal on the recipe's Stage 1 | None of its own: a better base raises the ceiling | Trails its base by about what the rehearsal trailed its own; the same colour gain. Worth it only if lip colour outweighs motion | Code: none. GPU: as the rehearsal |

**Notes on variant 1.**
- **Why it is the single-character change.** With many identities, as in the paper, no real frame shows person X making mouth B in A's pose, so R_φ has to synthesise one. One person in one setting gives thousands of real candidates.
- **The donors exist.** Checked on the laptop's `obama_bench_train` (five-point crops; training split of 5,688 frames; InsightFace eye, brow and nose points; donors at least 1 s away). **V** (computed here)

  | How B is chosen | Upper-face difference from A (RMS px, median / p90) | r of B's opening with A's |
  |---|---|---|
  | At random (the rehearsal's draw) | 3.77 / 6.15 | 0.007 |
  | The nearest pose | 0.84 / 1.21 | **0.61** |
  | One of the 100 nearest poses | 1.38 / 2.08 | 0.43 |
  | **B's opening fifth drawn at random, then the nearest pose within it** | **1.06 / 1.67** (eyes, brows, nose); **0.66 / 1.17** (eyes and the bridge top) | **0.06 / 0.03** |

- **The donor must be stratified by opening.** Without it, on five-point crops, the nearest pose picks a similar mouth (r 0.61). That would teach the copying this variant is meant to remove. On these crops, the face's scale follows the opening (EX-24). **V** (numbers) / **I** (why)
- **Stratified donors work.** Drawing the donor's opening fifth first keeps the poses within about a pixel and the mouths independent. **V**
- **The crops.** The upper face is A's own, so on five-point crops it still carries A's opening, as it does for Stage 1 (EX-24). On stable-point crops that cue is gone. **I**
- **A precedent.** OmniSync built its pairs from frames with "nearly identical head poses" that "differ in lip configurations" (as quoted in [COHESION.md](../../COHESION.md) §1.5). That section proposes such pairs for Stage 1's region split, where the target does not exist. Here the target is the real frame A, so no split is needed. **V** (citation) / **I** (fit)
- **Whole-frame variant.** The whole donor frame B can be the input instead of a paste. That gives no edge, but L_θ cannot know A's eyes and brows, so the loss outside the mouth becomes noise. The paste keeps A's upper face exact. **I**
- **Not ranked: the reference.** The pool reference, unblurred, could be replaced by the input frame itself, as v3's figure appears to do (RS-09, **I**). Its effect on the leak is unknown (**?**). It is a one-axis arm for later.

**The alternative for the colour, outside Stage 1.5.** LipsChange's one gain, the lip colour, is also the target of [EX-04](../../../experiments/tickets/EX-04-lab-colour-harmonisation-after-decoding/README.md) and [EX-05](../../../experiments/tickets/EX-05-source-latents-outside-the-mouth/README.md). EX-04 is LAB harmonisation from a ring of skin; EX-05 keeps the source's latents outside the mouth. Neither has run. Both work at inference and do not touch the motion. **I**

### 4. Recommendation

- **The paper's LipsChange: not now, and not after Stage 1's motion improves.**
  - Its objective on a real frame is its base's output (1.1). The rehearsal approaches that base from below on every motion reading and never reaches it. **V**
  - A better Stage 1 would raise both together. LipsChange would still trail it, with a colour gain that inference-time fixes may give without the cost. **I**
  - Longer training (variant 4) closes part of the gap at three times the GPU, but cannot pass the base. **I**
- **A single-character Stage 1.5 (variant 1): worth one test, now.** It is the only version whose targets are real frames on the scored kind of input. It uses what one character offers: real frames of every mouth in almost the same pose. It does not depend on Stage 1 improving first, because Stage 1 only initialises it. **I**
- **The cheapest deciding test.**
  - Run variant 1 with seed 42 from Union hole #1, EMA epoch 29, the rehearsal's base. The pairs are then its only difference from the rehearsal.
  - Use 10 epochs with `--keep-ema-every 2`, and score on the selection clip with the base.
  - It costs about a day of code, about 1.5 GPU-hours of training and about 1.3 of scoring.
  - **If none of its checkpoints places above Union hole #1, EMA epoch 29 by DA-03's rule, pooled, park Stage 1.5.** The version with the best mechanism will have failed.
  - If one does, run seed 43 from Union hole #2, EMA epoch 34 and apply the rule in section 3. If it is adopted, repeat it on the recipe's Stage 1.
- **No zero-code run is needed first.** Variants 3 and 4 would only confirm what the code and the trajectory already show: a ceiling at the base. **I**

## Gaps

- **No reading before EMA epoch 1.** Nothing scores L_θ at step 0 (R_φ given whole frames), and the EMA of epochs 0, 2, 4, 6 and 8 was not kept. How deep the copying went before EMA epoch 1 is unknown. **?**
- **No test clip.** The rehearsal was scored on the selection clip only. Every number here is the selection clip's.
- **Only summaries are on the laptop.** The driver and edited-frame weights (1.2) are computed from the reported correlations, not fitted frame by frame.
- **The run cannot tell which direction drives the recovery** from EMA epoch 1 to 9. The two directions were not run apart. Variant 3 would separate part of it.
- **No reading of leak toward the reference.** Whether the unblurred reference adds to the muting is not measurable from the scores.
- **The training loss's split by direction is an estimate.** It assumes the real-target pairs score on training frames as on validation frames.
- **The donor check is partial.**
  - It ran on the laptop's five-point crops. The stable-point characters are on the hosts only.
  - Poses were matched on landmarks; lighting and colour matches were not checked.
  - Whether the paste edge becomes a cue only training can show.
- **No frames or videos were looked at.** The base-against-LipsChange comparison video and its frame browser are in `output/ec2/trainer-2/compare-t2-lipschange-uh1/output/`.
- **The paper's side is elsewhere.** v3 does not state LipsChange's batch (RS-09). What the paper's LipsChange gains, and for what, is RS-07's.
