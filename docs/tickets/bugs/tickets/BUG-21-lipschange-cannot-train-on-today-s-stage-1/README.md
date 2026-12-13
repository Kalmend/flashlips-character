# BUG-21: LipsChange cannot train on today's Stage 1, and its pairs and validation are wrong

| | |
|---|---|
| **Type** | Bug (a refusal, and silently wrong training and checkpoint choice) |
| **Found in** | An audit of Stage 1.5 before its rehearsal on the combined model (2026-12-12, Oliver: "use the wait time to improve stage 1.5 and stage 2") |
| **Affects** | Every LipsChange run on a fixed-mask Stage 1: every Stage 1 run since [EX-22](../../../experiments/tickets/EX-22-the-mask-must-not-tell-the-mouth/README.md) |
| **Depends on** | |
| **Related** | [BUG-22](../BUG-22-nothing-ties-an-editor-to-its-lips-encoder/README.md) (which encoder goes with which editor), [BUG-14](../BUG-14-silent-fallbacks-against-agents-md/README.md) items 1 and 2, [EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) (LipsChange #1) |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-13): the rehearsal on Union hole #1, EMA 29 trained and scored. LipsChange fixes the lips' colour (ΔE 3.59 to 1.44) but moves the mouth less and leaks more; by DA-03's rule it places 181st of 417 against its base's 43rd |

## Motivation

LipsChange (`train_lipschange.py`, `lipschange_trainer.py`) was written for the landmark-mask Stage 1 and trained once, as LipsChange #1 ([EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md)). Since then Stage 1 has a fixed hole, EMA checkpoints every 5th epoch, and stable-point characters. Read against that:

1. **It cannot start on today's data.**
   - **Cause:** it builds its dataset without an editor mask, so the dataset takes the landmark mask and looks for that mask's latents.
   - **Example:** `obama_bench_train_stable` has only the fixed holes' latents, so the run stops at once: `FileNotFoundError: Incomplete pre-computed latents ... missing ['latents_masked.npy', 'latents_masked_flipped.npy']`.
   - **Do not follow the error's advice:** its command (`precompute_latents --overwrite`) rewrites the `latents.npy` that running jobs read.
2. **It takes the wrong lips encoder.**
   - Without `--lips-encoder-checkpoint` it takes `lips_encoder_best.pt`, whichever editor it fine-tunes.
   - **Example:** given `visual_editor_ema_epoch039.pt`, it pairs that editor with the live encoder of the lowest-loss epoch, and the z_lips it gives R_φ are not the ones R_φ learned.
   - Without that file it takes an encoder with random weights and logs a warning ([BUG-14](../BUG-14-silent-fallbacks-against-agents-md/README.md) item 1).
3. **A quarter of its pairs change nothing at batch 4.**
   - It permutes z_lips within the batch, and a random permutation leaves each sample its own with probability 1/B.
   - Those pairs teach L_θ to copy R_φ's self-reconstruction, softness and colour included.
4. **Its validation never measures a lip change, and picks the best imitator of R_φ.**
   - **Neighbouring frames:** the validation loader is not shuffled, so a batch of 4 holds neighbouring frames. Each sample's z_lips comes from a frame 40 to 120 ms away, and S̃ is almost S.
   - **Different every epoch:** the pairs and directions are drawn afresh each epoch.
   - **Synthetic targets:** two thirds of the targets are R_φ's outputs.
   - **EMA:** the EMA model is never validated. `lipschange_ema_best.pt` was saved whenever the live model improved.
5. **The lips term of a synthetic target looks at the wrong lips.** In the S → S̃ direction the target's lips are shaped by the other frame's z_lips, but the lips mask (weight 100, the heaviest pixel term) was S's.
6. **Smaller things:**
   - **Blendshapes:** zero blendshapes when the batch has none ([BUG-14](../BUG-14-silent-fallbacks-against-agents-md/README.md) item 2).
   - **No seed.**
   - **Output into the Stage 1 run's folder:** it writes there by default, and overwrites an earlier LipsChange run's `lipschange_best.pt`.
   - **Copies:** the EMA model copied the frozen VAE a third time.
   - **Constants written in place:** the weight decay, EMA decay, gradient clip and DataLoader workers. The workers were 4, against `l40s.yaml`'s 3 on a 4-vCPU host.

## What changes

1. **The dataset takes R_φ's editor mask** (`read_editor_mask`), and the run refuses a character whose region differs from the one R_φ records. A five-point character with a stable-point Stage 1 is refused, because the refitted holes differ (rows 127-255 against 130-255 for the rectangle).
2. **The lips encoder is R_φ's own:** `lips_encoder_<tag>.pt` beside `visual_editor_<tag>.pt` (`models/provenance.paired_lips_encoder`). It is required, and the option to give another is gone. A copy goes into the output folder, and every LipsChange checkpoint records its name and SHA-256 ([BUG-22](../BUG-22-nothing-ties-an-editor-to-its-lips-encoder/README.md)).
3. **Each sample takes another sample's z_lips:** a cyclic shift of the batch by 1 to B−1 (`batch_derangement`). The batch must be at least 2, and both loaders drop a last short batch.
4. **Validation:**
   - Every validation sample takes the S̃ → S direction, so every target is a real frame. It measures how well an editor turns a lip-altered frame back into the real one.
   - The frames are in one fixed random order, so a batch holds frames far apart.
   - The z_lips draws come from a generator seeded with the run's seed, so the pairs are the same every epoch.
   - L_θ and its EMA are both validated; each one's best is kept by its own loss.
5. **A synthetic target's lips term** covers the union of S's lips and those of the frame its z_lips came from (the same character, in aligned crops).
6. **The EMA of every epoch is kept** (`--keep-ema-every`, default 1; `lipschange_ema_epochNNN.pt`), so that the checkpoint is picked by DA-03's scores on the selection clip, as Stage 1's are, not by this loss.
7. **Settings:**
   - **Required:** an output folder (refused if it already holds LipsChange checkpoints) and a config profile (`--config l40s`). The profile supplies the weight decay, EMA decay, AMP, DataLoader settings and seed.
   - **New option:** `--seed`.
   - **Gradient clip:** `VISUAL_EDITOR_CONFIG.GRAD_CLIP_NORM`, which Stage 1 now reads too.
   - **Copies:** L_θ and its EMA are copies of R_φ that share its frozen VAE.
   - **Missing blendshapes or lips masks** raise instead of being replaced.
8. **The loaders give each editor its own encoder** ([BUG-22](../BUG-22-nothing-ties-an-editor-to-its-lips-encoder/README.md)).

**Unchanged, as the paper's design or this project's incumbent ([D1](../../../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)):**
- the pseudo-pairs, two thirds with R_φ's output as the target (paper §A.2);
- the loss and its weights;
- the frozen R_φ, VAE and lips encoder;
- the learning rate, 5e-5 cosine over 10 epochs at batch 4 (the paper: OneCycle from 1e-4, 200k iterations; its batch, 32, is stated for Stage 1 only);
- the in-batch draw of z_lips (the paper samples lips vectors across identities; this character has one).

## Tests

`scripts/tests/test_lipschange.py` (21 tests). They check:
- **The draw:** every sample takes another's z_lips at batch 2, 3, 4 and 16, and a batch of one is refused.
- **Validation pairs:** they have real targets and their own z_lips; a synthetic target's lips term covers both frames' lips; two thirds of training pairs are synthetic.
- **The asymmetric loss:** it zeroes only the synthetic targets' masks.
- **Validation:** it gives the same losses twice, for L_θ and the EMA.
- **The EMA:** it starts as L_θ and shares its VAE; it refuses to start without its decay.
- **The loop:** it keeps the best, the EMA best and the EMA of every Nth epoch and the last, each recording the provenance.
- **The run:**
  - it refuses an output folder with LipsChange checkpoints;
  - it builds both datasets with R_φ's mask and takes R_φ's encoder, copies it and records it;
  - it refuses a character whose region differs.
- **Pairing:** see BUG-22.

`test_paper_alignment_track_b.py`'s LipsChange tests follow the split of the step into `_pseudo_pairs` and `_losses`.

## The rehearsal (2026-12-12 and 13)

Run on Union hole #1, EMA epoch 29 rather than the combined model, which was still training: the code path is the same.

- **Training:** `lipschange-uh1-ema29`, from `1eba2e2`, on Trainer-2: 10 epochs, about 11 min each, ended 23:26 UTC. Validation loss, EMA model: 63.51 after the first epoch, 58.15 at the last, still falling. The best checkpoints are the last epoch's: `lipschange_best` holds the same weights as `lipschange_latest_epoch009`, and `lipschange_ema_best` as `lipschange_ema_epoch009` (compared tensor by tensor).
- **Scoring:** `da03-score-t2-lipschange-uh1`, from `ac98840`: the base editor and the nine kept editors on the selection clip, each with its lips encoder. On the leaderboard as LipsChange on Union hole #1, EMA 29 (`lc-uh1-ema29`); the base's report from this job matches its own leaderboard scoring to the third decimal, and is left out as a duplicate.

**By DA-03's rule, pooled with every scored checkpoint, LipsChange does not beat its base.** Its best place is 181st of 417 (the latest epoch's live weights), against 43rd for Union hole #1, EMA epoch 29:

| Cross-driven, selection clip | Union hole #1, EMA 29 | LipsChange, live best | LipsChange, EMA best |
|---|---|---|---|
| Lip colour ΔE (lower better) | 3.59 | **1.44** (1st of 417) | 1.43 |
| Seam ΔE inside the hole | 2.95 | **1.69** | 1.70 |
| Teeth shown, against the driver's | 0.62 | **0.69** | 0.68 |
| Sync-C (the real footage: 7.95) | **6.34** | 6.08 | 6.05 |
| Spread ratio (1 = the driver's range) | **0.822** | 0.781 | 0.778 |
| Closures the mouth makes, of the driver's (MediaPipe) | **0.83** | 0.63 | |
| Leak: r with the edited frame (lower better) | **0.148** | 0.181 | 0.188 |
| Self-driven: mouth PSNR (dB) | 27.4 | **30.2** | 30.2 |

- **What it fixes:** the colour. Its lips are the closest to the real ones of any scored checkpoint, the seam is softer, and more teeth show.
- **What it costs:** motion. The mouth closes less often, its range is smaller, and it follows the edited frame's mouth more: the muted-mouth symptom, a little worse.
- **A trap in reading it:** ranked among its own run's nine checkpoints alone, LipsChange's live best places first and the base sixth. A rank counts the checkpoints better than one, so a single base among eight LipsChange checkpoints ranks behind all eight where it is worse, and they rank behind it by one place where it is better. Only the pooled ranking compares like with like.
- **What it suggests:** LipsChange sees the whole frame, the edited frame's mouth included, which may explain the larger leak. Its loss was still falling at its last epoch, so 10 epochs may be short.

### 2026-12-13: the lips' colour looked at again

Oliver, on the comparison video: the colour difference shows, but LipsChange's lips do not look clearly better than Union hole #1's, and the real lips look redder; perhaps blur washes out the generated lips' colour.

Blur does not explain it. Blurred to the generated mouth's sharpness (σ 1 px), the real lips' mean colour moves by ΔE 0.2 (a* −0.03; 300 frames of the selection clip) and looks the same. Measured against the edited frame's own lips, LipsChange's lips are the real colour (shift L* −0.4, a* +0.1, b* +0.6), and the base's are darker and more purple (L* −2.7, a* +1.7, b* −1.0). The driver is another moment: its open mouth shows the wet inner lip and the tongue, pinker than the outer lips, and the generated mouths show the shape without that pink interior, which no metric reads. Picture: `output/evaluation/lip_colour/lips_blur_check.png` (four frames: the edited frame, it blurred, the driver, Union hole #1, EMA 29 and LipsChange, EMA best).

## Done when

- [x] The tests pass.
- [x] A rehearsal runs to its end, and its checkpoints are scored on the selection clip (on Union hole #1, EMA 29, 2026-12-13: above).
