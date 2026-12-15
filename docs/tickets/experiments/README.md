# Experiments

| | |
|---|---|
| **Baseline** | `main` @ `ef8f068` |
| **Status** | In progress (2026-12-10): EX-21 and EX-22 done; EX-01, EX-02, EX-09 and EX-23 in progress; EX-18's seed 42 done; EX-19 running; EX-20 agreed; the rest proposed. Where things stand, and every trained model: [OVERVIEW.md](../OVERVIEW.md). Every design choice, tried and open: [RECIPE.md](../RECIPE.md) |
| **Sources** | [LANDSCAPE.md](../research/LANDSCAPE.md) (RS-02, §1 and §7), [PAPER.md](../research/PAPER.md) (RS-01, §3 and §4), [AUDIT.md](../research/AUDIT.md) (RS-03, §2 to §4), [DECISIONS.md](../research/DECISIONS.md) (D3), the old design records in `docs/old-stale-docs/design_decisions/` |
| **Owner** | Oliver |

## Summary

The ideas the research suggested trying against the two symptoms: a muted mouth, and a generated region whose colour does not match the face around it. Each ticket is one experiment: what to change, how to measure it, and what result would count. None is a fix yet: a ticket that works becomes a change to the code through its own ticket.

Two things come before any of them:

1. **A way to measure** ([EX-01](tickets/EX-01-an-evaluation-harness/README.md)). Without numbers for lip sync, mouth opening and seam colour, no experiment can show it helped. Its metrics are checked against known changes of real footage ([EX-21](tickets/EX-21-do-the-metrics-measure-what-they-claim/README.md)) before any baseline number is trusted (Oliver, 2026-12-08).
2. **A baseline** ([EX-02](tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md)): the current code trained on the dataset RS-04 picks, measured by EX-01. The earlier footage and models are lost, so every experiment compares against this run.

**Bugs first** ([D2](../research/DECISIONS.md#d2-fix-the-bugs-before-any-architectural-experiment)). The bugs RS-03 found are their own epic, [bugs](../bugs/README.md), and are fixed before EX-02, so the baseline measures the design and not those bugs.

**A deviation is not a defect** ([D1](../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)). Several experiments here test a part of this code that differs from the paper on purpose: the ColorJitter scope (EX-06), the shape of z_lips (EX-08), the reference pool and blur (EX-10), the mel + TCN Stage 2 (EX-12), the training budget (EX-17), cross-reconstruction (EX-18) and the whole-image perceptual term of a cross sample (EX-19). In each, the repo's choice is the **incumbent**: it stays unless the alternative wins on the experiment's metrics without losing on the others, speed included. Where the research names one of these as a likely cause, read it as a hypothesis, and where a cheap test can rule the hypothesis out (EX-06 step 1, EX-10 step 1), it runs first.

## Order

```
bugs (groups 1-3) ─┐
RS-04 (dataset) ───┼-> EX-01 (harness) -> EX-21 (the metrics checked) -> EX-02 (baseline) -> EX-03 (other editors on the same footage)
                                                           \-> the cheap ones first, no retraining: EX-09, EX-04, EX-05, EX-06's, EX-10's and EX-22's first steps
                                                           \-> EX-19 step 1 (measure the A/B gap, no training)
                                                           \-> then retraining: EX-22, EX-19, EX-06, EX-17, EX-18, EX-08, EX-10, EX-11
                                                           \-> Stage 2: EX-12, EX-13, EX-14, then EX-15
```

The cheap experiments run on the baseline's checkpoints at inference, so they cost minutes. The others each need a Stage 1 or Stage 2 training run.

## Tickets

### Measurement and baselines

| Ticket | What | Depends on | Estimate | Status |
|---|---|---|---|---|
| [EX-01](tickets/EX-01-an-evaluation-harness/README.md) | An evaluation harness: lip sync, mouth opening, seam colour and speed; checkpoints chosen by sync score | RS-04 | 2-3 days | In progress: the harness, its tests and the Stage 1 hook done; the Stage 2 hook and the audio-to-first-frame latency left |
| [EX-02](tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) | The baseline: the current code, its bugs fixed, trained on the new dataset | RS-04, EX-01, bugs groups 1-3 | 2 days + training | In progress: Stage 1 (two seeds) and Stage 1.5 trained and measured; cross-driven both mute the mouth, and the mask's outline is a cause (EX-22); the landmark-mask checkpoints are deleted; Stage 2's data (310 addresses) is being measured |
| [EX-23](tickets/EX-23-the-mouth-against-the-drivers-by-more-than-its-opening/README.md) | The mouth against the driver's, by more than its opening: blendshapes, width, aligned lip shape, velocity, lag, peaks, closures, teeth, lip colour, SyncNet's visual distance; validated by EX-21's runner; ranked by family to pick checkpoints | EX-01, EX-21 | 2 days + scoring | Validated on both clips (Done-when met); proposed amendments wait for Oliver's decision |
| [EX-03](tickets/EX-03-other-editors-on-the-same-footage/README.md) | Other editors on the same footage: ComplexSync and MuseTalk 1.5 | EX-01 | 2 days | Proposed |
| [EX-21](tickets/EX-21-do-the-metrics-measure-what-they-claim/README.md) | Do the metrics measure what they claim? Known changes to the held-out clip (warp, colour, audio, blur, JPEG, freeze), each metric's calibration, cross-sensitivity and noise floor | EX-01 | 1 day + a few hours of scoring | Done: the opening ratio fails (FAN doubles a geometric change and reads blur as a closing mouth); the spread ratio passes under its amended criterion; Sync-C, Sync-D, the opening correlation, LMD and the inside seam ΔE pass with stated biases. The harness adds a blur-matched and a MediaPipe opening beside FAN's |

### Seam against expressiveness

The trade-off that stopped the project in June 2026 ([D3](../research/DECISIONS.md#d3-the-whole-image-perceptual-term-in-cross-reconstruction-is-deliberate-and-undecided)): a cross-reconstruction sample judges the mouth region against one frame and the face against another, so the output either shows a seam or a muted mouth. [RS-05](../research/tickets/RS-05-a-cohesive-face-without-a-muted-mouth/README.md) researches alternatives.

| Ticket | What | Depends on | Estimate | Status |
|---|---|---|---|---|
| [EX-19](tickets/EX-19-a-seamless-face-without-a-muted-mouth/README.md) | A seamless face without a muted mouth: the whole-image perceptual term against near pairs, a colour-matched target, a gradient-domain or a shape-only mouth loss ([visual](tickets/EX-19-a-seamless-face-without-a-muted-mouth/visual.html)) | EX-01, EX-02, BUG-06 | 1 day for step 1; 1 day + training per variant | In progress (2026-12-14): Shape-judged 15% adopted for the combined model by Oliver (2026-12-13). The rule set before the runs is met on both seeds (2026-12-14): the 15% seeds place 1st and 3rd of 100 on the selection clip, the self-only seeds 9th and 30th, and the test clip does not reverse it. Variants 3-7 untested |

### Colour seam

| Ticket | What | Depends on | Estimate | Status |
|---|---|---|---|---|
| [EX-04](tickets/EX-04-lab-colour-harmonisation-after-decoding/README.md) | LAB colour harmonisation from a skin ring, after decoding (no retraining) | EX-02 | 1-2 days | Proposed |
| [EX-05](tickets/EX-05-source-latents-outside-the-mouth/README.md) | Source latents outside the mouth before decoding (no retraining) | EX-02 | 1 day | Proposed |
| [EX-06](tickets/EX-06-colour-augmentation-of-the-whole-stage-1-sample/README.md) | Colour augmentation of the whole Stage 1 sample, against the current lips-encoder-only scope. A cheap shift test runs first and may close it | EX-02 | Half a day; 1 day + training if needed | Proposed |
| [EX-07](tickets/EX-07-compositing-where-the-seam-sits/README.md) | Compositing: the seam away from the lips, and no switch between generated and original frames | EX-02, RS-03 | 1-2 days | Proposed |

### Lips representation and expressiveness

| Ticket | What | Depends on | Estimate | Status |
|---|---|---|---|---|
| [EX-08](tickets/EX-08-z-lips-as-in-v3/README.md) | The shape of z_lips: the current 32-D sum against v3's 12-D concatenation, and blendshapes alone without the RGB mouth-crop branch (first: what the crop adds, at inference) | EX-02 | 1-2 days + training | Proposed |
| [EX-09](tickets/EX-09-can-the-editor-open-the-mouth-wider/README.md) | Can the editor open the mouth wider? A gain on the mouth blendshapes, and the mask at full jaw-open (no retraining) | EX-02 | 1 day | In progress: on seed 43 the editor renders the driver's full range when z_lips is widened (×2: cross spread 0.79 to 1.00, Sync-C 6.60 to 7.18); the chin is below the crop on every frame, the lips never; seed 42 and a visual check follow |
| [EX-10](tickets/EX-10-the-reference-must-not-supply-the-mouth/README.md) | The reference must not supply the mouth: one random or perturbed reference | EX-02 | 1 day + training | Proposed. The reference blur was never shown to help (2026-12-13). Oliver (2026-12-14) doubts step 1 on one session's footage: the reference may matter only once the look changes from day to day. Waits on a model trained on more footage (EX-27) |
| [EX-11](tickets/EX-11-a-sync-or-lip-reading-loss/README.md) | A sync or lip-reading loss on the editor's output | EX-01, EX-02 | 2-3 days + training | Proposed |
| [EX-22](tickets/EX-22-the-mask-must-not-tell-the-mouth/README.md) | The mask must not tell the mouth: the landmark mask's outline follows the edited frame's jaw, and cross-driven the editor follows it; one fixed region for every frame instead | EX-01, EX-02 | 1 day + training | Done: the fixed mask is the default (cross-driven Sync-C +2.1 to 2.2 in both seeds); the landmark mask is closed |
| [EX-24](tickets/EX-24-an-alignment-that-ignores-the-mouth/README.md) | An alignment that ignores the mouth: the crop is fitted on five points, two of them the mouth corners, so the face's scale in the crop follows the edited frame's opening (eye spacing against `jawOpen`: r −0.51 on the test clip); measure it, then the current model on crops aligned without the mouth, then a Stage 1 run | EX-01, EX-22, DA-03 | 1 day, then 2 days + training | **Adopted by Oliver (2026-12-12)**; EX-29's crops are fitted on these points. On the test clip the leak (FAN) halves and cross Sync-C rises by 0.82 over Union hole #1, at no cost in colour or seam. The second seed repeats the first on both clips (2026-12-13): on the test clip Sync-C 7.29 and FAN leak 0.081, within seed noise |
| [EX-25](tickets/EX-25-a-larger-hole/README.md) | A larger hole: which visible part of the face carries the edited frame's mouth (a probe, then swapping one part at a time), then holes of 32.6-38.5% of the crop against the fixed mask's 28.2% | EX-01, EX-22, DA-03 | 1.5 days, then training per arm | **Rectangle hole is the default on today's crop (Oliver, 2026-12-12).** Both arms lower the leak beyond seed noise and raise cross Sync-C (test clip 6.59 → 7.05-7.33); Rectangle hole's seam and lip colour are better. Both second seeds repeat their first (2026-12-13): by DA-03's rule Rectangle hole's seeds place 1st and 7th of 467, Raised hole's 10th and 11th. On the test clip the second seeds are closer: Rectangle hole #2 places below both Raised hole seeds, its seam still the lower |
| [EX-26](tickets/EX-26-comparison-videos-that-show-where-models-differ/README.md) | Comparison videos that show where models differ: 2-4 renders cut to the seconds where they disagree most, the mouth enlarged, the difference as a heat map, a plot of the disagreement over the clip (a tool) | EX-01, DA-03 | Half a day | Built (2026-12-11), with a lips measure as an option and three examples. Between Union hole #1 and #2 the hole's disagreement is even across the clip, half of it at the collar and jaw. On the lips the windows reach 1.26-1.32 times the median and hold the two moments where A opens the mouth and B does not. Oliver to choose between the examples |
| [EX-27](tickets/EX-27-stage-1-on-more-footage-of-the-same-character/README.md) | Stage 1 on more footage of the same character: about an hour and all 310 training addresses against today's 4.7 minutes, which every model memorises from about epoch 33; variants with a warm-up on other faces or a rendered face | DA-01, DA-04, EX-02, DA-03 | Preparation shared with Stage 2, then a pair of runs per training set | In progress (2026-12-15): Oliver chose 2009-2011 against all years, one seed each at today's budget, sampled from the larger set, the reference drawn from the frame's own address (D7). Code in (`232f7f7`, `98b92bd`); screened and identity-checked: 296 addresses prepared, six of them another speaker's throughout (rejected by frame), so 105 addresses with frames in 2009-2011 and 290 in all. Prepared and built (1,408,193 frames). Addresses 2009-2011 #1 and All addresses #1 trained from 11:49 UTC and were stopped at 16:48 UTC after 32 and 31 of 100 epochs (Oliver: the hosts halt to save costs); both are to be rerun from scratch |
| [EX-29](tickets/EX-29-a-crop-with-room-below-the-chin/README.md) | A crop with room below the chin: today's template leaves the chin below the crop in every frame; a 256 crop with a smaller face against a 320 crop with today's face, once today's choices are locked in; the leaderboard resets | EX-19, EX-24, EX-25, DA-03 | Re-preparation and a Stage 1 run per framing | Decided (2026-12-14): Framing A, the 256 crop with a smaller face, for its speed (Oliver); the two are level within seed noise on the test clip. On the held-out addresses its pick also reads the higher sync of the two. Framing A #2 is scored (2026-12-15): its pick, EMA 44, places 26th of 58 with #1 (whose pick is 5th); the leaderboard restarted on the two |
| [EX-28](tickets/EX-28-the-hole-s-shape/README.md) | The hole's shape: a half-moon (flat top, round bottom that leaves the crop's corners real), as many published editors use, against the arm EX-25 adopts; arm D's rectangle stands in for it until then | EX-25, RS-06, the full pipeline | A Stage 1 run per shape, about 10 h | Done for now (2026-12-15): the nose cut out of Framing A's lower-head hole is not adopted. Its two seeds place 33rd and 45th of 100 against Framing A #1 and #2 (1st and 14th) and leak more of the edited frame's mouth (FAN r 0.031-0.038 against 0.007-0.009); sync and seam level. The lower head stays; the pose-following hole is unlikely to pay after this |
| [EX-31](tickets/EX-31-the-distilled-lips-encoder/README.md) | The distilled lips encoder (v3 §4.2): a student that predicts z_lips from the image, so inference needs no blendshape extraction or mouth crop. A speed-up, no quality gain expected | The locked-in Stage 1 recipe (EX-29, EX-27) | A day + one fine-tune | Parked (2026-12-13): the first end-to-end pass runs without it |
| [EX-34](tickets/EX-34-a-cheaper-crop-at-inference/README.md) | A cheaper crop at inference: today the detector and the 106-point network run on every frame for the crop alone; a crop from the detector's own eye points, or Oliver's route (a cheap detector crops, the 106 points place a moving hole in training, LipsChange drops them at inference) | A measured baseline of the inference path (D6); EX-33 for Oliver's route | A profile (an hour), then days per route | Parked (2026-12-13): speed work, after quality (D6). Ideas written down, nothing measured |

### Audio (Stage 2)

| Ticket | What | Depends on | Estimate | Status |
|---|---|---|---|---|
| [EX-12](tickets/EX-12-pretrained-streaming-speech-features/README.md) | Pretrained streaming speech features against the current mel + causal TCN | BUG-04, EX-02 | 2-3 days + training | Proposed |
| [EX-13](tickets/EX-13-stage-2-conditioning-from-v3/README.md) | Stage 2 conditioning from v3: K = 4 reference lips vectors and an audio emotion class | EX-12 | 2 days + training | Proposed |
| [EX-14](tickets/EX-14-audio2face-3d-drives-the-blendshape-branch/README.md) | NVIDIA Audio2Face-3D drives the blendshape branch | EX-02 | 3-4 days | Proposed |
| [EX-15](tickets/EX-15-cross-audio-supervision-end-to-end/README.md) | Cross-audio supervision in an end-to-end fine-tune of Stage 2 and the editor | EX-11, EX-12 | 3 days + training | Proposed |
| [EX-30](tickets/EX-30-stage-2-s-training-data/README.md) | Stage 2's training data: pauses kept in the sequences, chunks at a random offset each epoch, the length in steps; today 40% of the speech reaches a training chunk and none of the pauses | BUG-22, BUG-23, BUG-24, Stage 2's data | A day + a Stage 2 run per arm | Agreed, for later (2026-12-13): Stage 2 should train with pauses, at least some (Oliver). Its baseline on the new base, Stage 2 on Framing A #1, EMA 29, trains since 2026-12-14 20:22 UTC |

### Training recipe

| Ticket | What | Depends on | Estimate | Status |
|---|---|---|---|---|
| [EX-17](tickets/EX-17-train-as-long-as-the-paper/README.md) | Train as long as the paper: about 35k steps here against 1M | EX-01, EX-02 | Half a day + a long run | Proposed |
| [EX-32](tickets/EX-32-lipschange-trained-longer/README.md) | LipsChange trained longer: 50 epochs against the rehearsal's 10 (v3: 200k iterations), on Union hole #1 and #2 | RS-08 | Two 9-hour runs | Set aside (2026-12-13): Oliver chose RS-08's single-character form instead (EX-33) |
| [EX-33](tickets/EX-33-lipschange-on-real-pairs/README.md) | LipsChange on real pairs from the character's own footage: a donor frame's lower face pasted into the input, the real frame as the target (RS-08's variant 1) | EX-19's picks | About a day of code; 1.5 GPU hours a seed | Done (2026-12-15), decided by Oliver: LipsChange is re-run from each new best base, and whichever of the two ranks first by DA-03's rule runs (D8). Today that is LipsChange on real pairs on Framing A #1, EMA 29 (1st of 66 on the selection clip); seed 43, from Framing A #2, placed 12th, above its own base. Each seed beats its base with a better seam and sharpness, at a little more leak |
| [EX-18](tickets/EX-18-self-reconstruction-against-cross-reconstruction/README.md) | Self-reconstruction, cross-reconstruction and alternating, compared once their bugs are fixed: a sweep over the share of cross-reconstruction batches, 0 to 1 | BUG-06, EX-02, EX-22 | 1 day + training | Seed 42 done: no share of cross-reconstruction beats self-only (0.75 comes closest); the 1 arm copies the reference's mouth. DA-03's rule agrees: every arm 105th or lower of 284 checkpoints. Seed 43 on hold for EX-19 |
| [EX-20](tickets/EX-20-an-fp16-vae/README.md) | An fp16 VAE (sdxl-vae-fp16-fix): the fp32 decoder is 67% of a T4 training step; same quality at about twice the speed? | DA-01 (step 1), EX-02 | Half a day; a Stage 1 run | Agreed by Oliver: steps 1-2 run once DA-01 has real frames; he decides on the baseline from them. Incumbent: the SDXL VAE in fp32 |

### Temporal stability

| Ticket | What | Depends on | Estimate | Status |
|---|---|---|---|---|
| [EX-16](tickets/EX-16-smoothed-face-alignment/README.md) | Smoothed face alignment across frames | EX-02, EX-07 | 1 day | Proposed |

## Not tickets here

Ideas from the research that are deliberately left out:

- **Per-identity NeRF and Gaussian heads.** They assume a static camera and background, and the character moves between scenes (LANDSCAPE §4).
- **Image-to-video animators** (FlashHead, AURA, AVTR-1). They generate the head from one still image, so the character's own motion and scenes are lost.
- **One-step distillation recipes** (LANDSCAPE §7.4). flash-lips is one step by construction; these matter only if a diffusion editor replaces it.
- **Lip Forcing 1.3B.** A candidate for EX-03 once its weights are released; nothing to try before then.
