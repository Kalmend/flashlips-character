# The recipe: every design choice, tried and open

As of 2026-12-15.

One row per design choice in the pipeline. Each row gives what the recipe uses today, what lost to it, what is running or agreed, and what nobody has tried yet. The detail of each is in its ticket. The trained models and their numbers are in [OVERVIEW.md](OVERVIEW.md); every scored checkpoint is in [the leaderboard](leaderboard.html).

**The recipe today.** Stage 1 trains on Framing A's crops (256 px, fitted on stable points, the chin inside; Oliver, 2026-12-14), with the lower-head hole, on self-reconstruction with 15% shape-judged cross samples (Oliver, 2026-12-13), for 100 epochs. On the old crop, which cut off the chin, the hole was the Rectangle hole. Its checkpoint is picked by DA-03's rule on the selection clip.
- Stable rectangle #1 (`combined-rect-stable-s42`) trains with exactly this recipe. On its own crops of the selection clip it beats both its parts: cross Sync-C 7.13-7.17 and a FAN leak of 0.022, against 7.01 and 0.035 for the stable-point crops with the union hole ([EX-19][ex19], 2026-12-13). With 15% of shape-judged cross batches (seed 42), its checkpoints take the first 12 places against self-reconstruction alone's: cross Sync-C 7.27-7.31, spread ratio 0.90-0.91 against 0.88. On the test clip the two read cross Sync-C 7.39-7.46 and 7.54-7.58, the highest of any model there. Oliver adopted the 15% mix on that lead (2026-12-13: "it's always ahead"). Seed 43 confirms it on the selection clip: with the four runs ranked together, the 15% seeds place 1st and 3rd, the self-only seeds 9th and 30th; on seed 43 the mix wins on the leak (FAN 0.004-0.006 against 0.016-0.019) more than on the range, and the test clip does not reverse it (Sync-C 7.54-7.56 against 7.45-7.51), so the rule set before the runs is met (2026-12-14).
- On Framing A's leaderboard (116 checkpoints of 6 runs), the best Stage 1 checkpoint is Framing A #1, EMA epoch 29 (6th), below its LipsChange fine-tune (1st). The five-point crop's runs are in `leaderboard_five_point.html`, where Rectangle hole, EMA epoch 39 led.
- **Stage 1.5:** LipsChange on real pairs is fine-tuned from each new best base, and whichever of the two ranks first runs (Oliver, 2026-12-15, D8). On Framing A #1, EMA 29 it ranks first of 66 (EX-33).
- Stage 2 is not in the recipe yet: from audio it syncs but rarely closes the mouth (its row below).

**How to read a row.** "Lost" means a run measured it and it did worse; the ticket has the numbers. "Not tried" means it is an idea with a ticket, and nothing has run.

## Stage 1: the editor

| Choice | In the recipe | Tried and lost | Running or agreed | Not tried | Tickets |
|---|---|---|---|---|---|
| **The hole** the editor fills | Rectangle hole, rows 130-255 (Oliver, 2026-12-12), on today's crop. On EX-29's framings, which hold the chin, the lower head below the same top line: every training frame's face outline, united, with a 10 px margin (`fixed_lower_head10_raised16`, Oliver's pick, 2026-12-13); there the rectangle would also cover the neck, collar and shoulders | Each frame's landmark mask: it follows the edited frame's jaw and leaks its mouth (cross Sync-C 4.3-4.5 against 6.5-6.6 for the union hole). Union hole: Rectangle hole ranks above it. **The nose cut out of the lower head** (`fixed_lower_head10_raised16_nose`, 32.8% of the crop; Nose cut #1 and #2): its seeds place 33rd and 45th of 100 against Framing A #1 and #2 (1st and 14th), and it leaks more of the edited frame's mouth (FAN r 0.031-0.038 against 0.007-0.009) (2026-12-15) | The test clip on both second seeds (queued). The second seeds repeat the first: by DA-03's rule Rectangle hole's place 1st and 7th of 467, Raised hole's 10th and 11th (2026-12-13). On footage from other days Rectangle hole is 5th and last of 8 on two of three clips ([DA-04][da04]). | A hole that follows the head's pose but not the jaw (about 30% of the crop; proposed 2026-12-15; unlikely to pay now that the nose cut raised the leak); a smaller hole on turned heads, a trade-off of leak against quality (Oliver, 2026-12-13) | [EX-22][ex22], [EX-25][ex25], [EX-28][ex28] |
| **Crop alignment** | Fitted on seven points that do not move with the mouth (Oliver, 2026-12-12) | Five points with the mouth corners: the face shrinks about 3% as the mouth opens, and the editor can read the opening from it (leak 0.189 against 0.099 on the test clip) | Aligned on stable points #2, the second seed | Smoothing the alignment across frames. At inference, a cheaper crop with no landmark network: the face detector's eye and nose points alone, smoothed over time; or a larger, simpler crop with LipsChange, which needs no hole (Oliver's idea, 2026-12-13; speed work, after quality, D6; [EX-34][ex34]) | [EX-24][ex24], [EX-16][ex16] |
| **Crop framing** | Framing A: a 256 crop with the face at 0.8 of its old size, the chin and collar inside it (Oliver, 2026-12-14, for its speed) | The old 256 crop, the chin below it in every frame. Framing B, a 320 crop with the face at the old size: level within seed noise on the test clip, a little more lip detail, 56% more compute per training epoch | Framing A #2 (seed 43); the leaderboard restarts on Framing A | Framing B again once Stage 1 trains on more footage | [EX-29][ex29] |
| **Training mix** | Self-reconstruction with 15% shape-judged cross samples (Oliver, 2026-12-13) | Cross samples judged against both frames, 25-100% (every arm 155th or lower). B's mouth blanked in the reference, 50% and 100% (leans to the edited frame). Shape-judged cross samples at 20% and above (a lower share placed higher) | None: the rule is met on both seeds (2026-12-14). Selection clip: the 15% seeds place 1st and 3rd of 100, the self-only seeds 9th and 30th; the test clip does not reverse it on either seed | Near pairs; the region split with colour fixed at compositing; a colour-matched target; a discriminator; a gradient-domain mouth loss | [EX-18][ex18], [EX-19][ex19] |
| **Training footage** | 4.7 minutes of one address (`obama_bench_train`), so that every model compares | | Agreed (Oliver, 2026-12-15): the addresses of 2009-2011 (110) against all years (306), one seed each, at today's budget sampled from the larger set; code first | About an hour of addresses; a longer budget once a run stops memorising; a warm-up on other faces or a rendered face (parked) | [EX-27][ex27] |
| **Training length** | 100 epochs, about 35k steps; every model memorises from about epoch 33 | | | The paper's budget, about 1M steps | [EX-17][ex17] |
| **Optimiser** | Batch 16, learning rate 1e-4 (`l40s.yaml`) | Learning rate 2e-4 (10-epoch check) | | Our own search over batch size, learning rate and schedule, once the recipe's structure is settled ([D5](research/DECISIONS.md#d5-hyperparameters-are-ours-to-find-not-the-papers-to-copy)) | [EX-02][ex02] |
| **The mouth code, z_lips** | 32-D, the sum of the blendshape branch and the mouth-crop branch | | | v3's 12-D concatenation; blendshapes alone, without the mouth crop | [EX-08][ex08] |
| **z_lips strength** | Gain 1. A gain is a per-model setting at inference if a model still needs one, never a default | | | The gain test on any model since Union hole #1 and #2 | [EX-09][ex09] |
| **The reference frame** | A frame from a curated pool, its mouth sometimes masked or blurred. The pool is drawn from the frame's own video ([D7](research/DECISIONS.md#d7-the-reference-comes-from-the-frames-own-video), Oliver, 2026-12-15; the same on one video) | | | One random frame from the whole training set; a reference whose mouth is always masked | [EX-10][ex10] |
| **Colour augmentation** | On the lips encoder's input only | | | On the whole Stage 1 sample (a cheap shift test first) | [EX-06][ex06] |
| **A sync loss** on the output | None | | | A SyncNet or lip-reading loss | [EX-11][ex11] |
| **The VAE** | SDXL's, in fp32 | | Agreed: the fp16-fix VAE, perhaps twice as fast | | [EX-20][ex20] |
| **The distilled lips encoder** | None: inference runs the teacher (blendshapes, an MLP, the mouth crop). The paper distils it for speed only | | | A student that predicts z_lips from the image, once the recipe is locked in | [EX-31][ex31] |
| **The checkpoint pick** | DA-03's rule on the selection clip; results reported on the test clip | | The held-out addresses scored as more test clips | | [DA-03][da03], [DA-04][da04] |

## At inference: colour and compositing

| Choice | In the recipe | Tried and lost | Running or agreed | Not tried | Tickets |
|---|---|---|---|---|---|
| **Colour match** of the generated region | None | | | LAB harmonisation from a ring of skin; the source's latents outside the mouth | [EX-04][ex04], [EX-05][ex05] |
| **Pasting into the full frame** | Not built: the seam in a full frame is not measured | | | The seam away from the lips, no switching between generated and original frames | [EX-07][ex07] |

## Stage 1.5: the LipsChange fine-tune

| Choice | In the recipe | Tried and lost | Running or agreed | Not tried | Tickets |
|---|---|---|---|---|---|
| **LipsChange** | **In the recipe as a fine-tune of each new best base** (Oliver, 2026-12-15, [D8](research/DECISIONS.md#d8-the-model-that-runs-is-whichever-ranks-first-base-or-lipschange)): LipsChange on real pairs, 10 epochs, from the adopted Stage 1 base's pick. The model that runs is whichever ranks first by DA-03's rule, the base or its LipsChange: today LipsChange on real pairs on Framing A #1, EMA 29 (1st of 66). Both are the same U-Net with the same lips encoder, so the choice changes neither the speed nor Stage 2 | 10 epochs, on Landmark-mask baseline #1: no better cross-driven than its base. 10 epochs, on Union hole #1, EMA 29 (2026-12-13): lip colour ΔE 3.59 to 1.44, but the mouth closes less and leaks more; 181st of 417 against its base's 43rd | Real pairs from the character's own footage ([EX-33](experiments/tickets/EX-33-lipschange-on-real-pairs/README.md)), seed 42 (2026-12-13): 28th of 59 against its base's 1st, so parked by its rule. Far closer to its base than the synthetic pairs (Sync-C 7.23 against 7.27, spread 0.888 against 0.903, leak r 0.036 against 0.020), and the seam's colour error halved (ΔE 1.30 against 3.04). Oliver (2026-12-14): repeat it on EX-29's chosen framing, where the base changes. On Framing A (2026-12-15): seed 42 1st of 66 (its base 5th), the test clip not reversed; seed 43 12th, above its own base (26th-29th) but below Framing A #1's pick; on the test clip both seeds above both bases. Each seed beats its own base, with a better seam, lip colour and sharpness and a little more leak. Oliver (2026-12-15) dropped the choice between the two: LipsChange is re-run from each new best base, and whichever ranks first runs (D8). 50 epochs of today's form (EX-32) set aside | Targets from a widened z_lips | [EX-02][ex02], [BUG-21][bug21], [EX-32][ex32], [RS-07][rs07], [RS-08][rs08] |

## Stage 2: audio to z_lips

| Choice | In the recipe | Tried and lost | Running or agreed | Not tried | Tickets |
|---|---|---|---|---|---|
| **The audio model** | Mel spectrogram, a CNN and a causal TCN, trained by flow matching | | The first run on this dataset (2026-12-13, BUG-23): from audio, Sync-C 6.43 on the selection clip, as cross-driven with real codes (6.34), but a quarter of the closures; it overfits after 360 steps on 2.8 minutes of speech | Pretrained streaming speech features; our own search over its learning rate and window ([D5](research/DECISIONS.md#d5-hyperparameters-are-ours-to-find-not-the-papers-to-copy)) | [EX-12][ex12] |
| **Inference** | Each frame predicted from a 2-second window, as in training | One pass over the whole clip: frames after the first 2 seconds see more history than training gave | | | [BUG-23][bug23] |
| **Training data** | 2-second chunks cut along Stage 1's splits: 47 chunks; every pause over 0.4 s cut out | | Agreed, for later: train with pauses (Oliver, 2026-12-13); silences kept against pauses capped at about 1 s | Chunks at a random offset each epoch; the step budget | [EX-30][ex30] |
| **Conditioning** | Audio alone | | | Four reference lips vectors and an emotion class, as in v3 | [EX-13][ex13] |
| **Other drivers** | | | | Audio2Face-3D driving the blendshape branch; a fine-tune of Stage 2 and the editor together, with cross-audio supervision | [EX-14][ex14], [EX-15][ex15] |

## Combinations nobody has tried

- **The gain test** is the check every training fix gets: a fix that works moves the best gain toward 1 ([EX-09][ex09]). On Stable rectangle #1 the z_lips gain adds 0.15 Sync-C at most (at ×1.25), on its Shape-judged 15% mix 0.12; Rectangle hole gained 0.50 and Union hole #1 0.57 ([EX-19][ex19], 2026-12-13).
- **LipsChange and Stage 2** are trained only on Union hole #1. A combined model gets them once its recipe is locked in.
- **No choice above has trained on more than the 4.7 minutes** ([EX-27][ex27]).
- **No colour fix** has run on any model ([EX-04][ex04], [EX-05][ex05], [EX-07][ex07]).
- **Other editors on our footage** (ComplexSync, MuseTalk 1.5) have not been measured, so nothing places our numbers against theirs ([EX-03][ex03]).

[ex02]: experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md
[ex03]: experiments/tickets/EX-03-other-editors-on-the-same-footage/README.md
[ex04]: experiments/tickets/EX-04-lab-colour-harmonisation-after-decoding/README.md
[ex05]: experiments/tickets/EX-05-source-latents-outside-the-mouth/README.md
[ex06]: experiments/tickets/EX-06-colour-augmentation-of-the-whole-stage-1-sample/README.md
[ex07]: experiments/tickets/EX-07-compositing-where-the-seam-sits/README.md
[ex08]: experiments/tickets/EX-08-z-lips-as-in-v3/README.md
[ex09]: experiments/tickets/EX-09-can-the-editor-open-the-mouth-wider/README.md
[ex10]: experiments/tickets/EX-10-the-reference-must-not-supply-the-mouth/README.md
[ex11]: experiments/tickets/EX-11-a-sync-or-lip-reading-loss/README.md
[ex12]: experiments/tickets/EX-12-pretrained-streaming-speech-features/README.md
[ex13]: experiments/tickets/EX-13-stage-2-conditioning-from-v3/README.md
[ex14]: experiments/tickets/EX-14-audio2face-3d-drives-the-blendshape-branch/README.md
[ex15]: experiments/tickets/EX-15-cross-audio-supervision-end-to-end/README.md
[ex16]: experiments/tickets/EX-16-smoothed-face-alignment/README.md
[ex17]: experiments/tickets/EX-17-train-as-long-as-the-paper/README.md
[ex18]: experiments/tickets/EX-18-self-reconstruction-against-cross-reconstruction/README.md
[ex19]: experiments/tickets/EX-19-a-seamless-face-without-a-muted-mouth/README.md
[ex20]: experiments/tickets/EX-20-an-fp16-vae/README.md
[ex22]: experiments/tickets/EX-22-the-mask-must-not-tell-the-mouth/README.md
[ex24]: experiments/tickets/EX-24-an-alignment-that-ignores-the-mouth/README.md
[ex25]: experiments/tickets/EX-25-a-larger-hole/README.md
[ex27]: experiments/tickets/EX-27-stage-1-on-more-footage-of-the-same-character/README.md
[ex28]: experiments/tickets/EX-28-the-hole-s-shape/README.md
[ex29]: experiments/tickets/EX-29-a-crop-with-room-below-the-chin/README.md
[ex31]: experiments/tickets/EX-31-the-distilled-lips-encoder/README.md
[ex32]: experiments/tickets/EX-32-lipschange-trained-longer/README.md
[ex34]: experiments/tickets/EX-34-a-cheaper-crop-at-inference/README.md
[rs07]: research/tickets/RS-07-what-lipschange-is-for/README.md
[rs08]: research/tickets/RS-08-why-our-lipschange-moves-the-mouth-less/README.md
[ex30]: experiments/tickets/EX-30-stage-2-s-training-data/README.md
[da03]: data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md
[da04]: data/tickets/DA-04-held-out-addresses-as-test-clips/README.md
[bug21]: bugs/tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md
[bug23]: bugs/tickets/BUG-23-stage-2-sees-more-history-at-inference-than-in-training/README.md
