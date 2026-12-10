# EX-19: A seamless face without a muted mouth: the targets of cross-reconstruction

| | |
|---|---|
| **Type** | Experiment (a deliberate design choice against alternatives) |
| **Category** | Seam against expressiveness |
| **Source** | Oliver (2026-12-07, [D3](../../../research/DECISIONS.md#d3-the-whole-image-perceptual-term-in-cross-reconstruction-is-deliberate-and-undecided)); [AUDIT.md](../../../research/AUDIT.md) §3 E3, §4 C3; `docs/old-stale-docs/design_decisions/` ADR-002 and ADR-005. Filed first as BUG-05 |
| **Visual** | [visual.html](visual.html): the two training samples, the masks, the loss map, the trade-off and the ways out |
| **Depends on** | [EX-01](../EX-01-an-evaluation-harness/README.md) (seam and mouth metrics), [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md), [BUG-06](../../../bugs/tickets/BUG-06-the-alternating-strategy-ignores-its-config/README.md) (the alternating strategy must follow its config) |
| **Related** | [RS-05](../../../research/tickets/RS-05-a-cohesive-face-without-a-muted-mouth/README.md) and its [COHESION.md](../../../research/COHESION.md) (the alternatives, ranked), [EX-18](../EX-18-self-reconstruction-against-cross-reconstruction/README.md) (the strategies compared), [EX-10](../EX-10-the-reference-must-not-supply-the-mouth/README.md), [EX-04](../EX-04-lab-colour-harmonisation-after-decoding/README.md), [EX-07](../EX-07-compositing-where-the-seam-sits/README.md), [EX-11](../EX-11-a-sync-or-lip-reading-loss/README.md) |
| **Estimate** | 1 day for step 1; then 1 day and a Stage 1 run per variant |
| **Status** | Running (2026-12-10: variant 1's arms done; variant 2's four arms run on Trainer-3). Incumbent: the whole-image perceptual term |

## Motivation

In a cross-reconstruction sample the editor gets frame B with its lower face blanked out, frame B again as the reference, and z_lips from another frame A. There is no real frame showing B's face with A's mouth, so the output is judged against two frames: inside the blanked region against A (latent, pixel and lips L1), outside against B (latent L1), and as a whole against B (VGG and VGGFace, `losses.py:494-505`).

That last choice is deliberate. Oliver's reason: judging the mouth region against A alone fits the region to A and nothing ties it to the face around it, so the output shows a seam; comparing the whole image with B drives a cohesive face. The comment that came with it in May 2026 (`5889be0`) gave another: VGG and VGGFace features are "mostly independent of mouth shape". Its cost is that B's mouth is a target too, so the mouth is pulled toward a blend of A and B. It produces normal faces without a seam, but the motion is muted and overfits easily to an almost motionless animation. This trade-off is one of the main reasons the project stopped in June 2026.

**Example.** A has the mouth wide open, B has it closed. Inside the blanked region the L1 terms ask for A's open mouth, and the perceptual terms ask for an image that looks like B, closed mouth included; the reference shows B's closed mouth as well. A half-open mouth satisfies both partly. If the region were judged against A only, the mouth would open fully, but the region is B's whole lower face (mouth, jaw and chin landmarks, grown by about 20 px: `mask_generator.py:80-110`), so it would also be painted in A's head pose and A's lighting, and wherever those differ from B the edge of the region shows.

## Why the targets disagree

Each frame supplies its mouth shape, head pose and lighting together. The output needs **A's shape with B's pose and lighting**, and no frame has that. Every term in the loss asks for all of one frame, so inside the blanked region they disagree whenever A and B differ in more than the mouth.

| Region | Term | Weight | Target |
|---|---|---|---|
| Inside B's mouth mask | L1 latent | 0.1 | A |
| Inside B's mouth mask | L1 pixel | 10 | A |
| A's lips mask | L1 pixel | 100 | A |
| Outside B's mouth mask | L1 latent | 0.1 | B |
| Whole image | VGG | 50 | B |
| Whole image | VGGFace | 5 | B |
| (input) | Reference | | B, its mouth visible to `ref_proj` |

The weights are not comparable across terms (each has its own scale); which side wins is an empirical question, and the muted mouth suggests B does.

**B's mouth is pulled on three ways, not one** (COHESION §1):
- the perceptual terms;
- the reference, which is B with its mouth visible;
- possibly the hole itself, whose outline is drawn from B's own jaw landmarks, so its shape tells the editor how far B's jaw is open (`mask_generator.py:80-110`).

A variant that changes only the loss leaves the other two.

**No published editor does this.** None of the 20 editors RS-05 read judges different regions of one sample against different frames. When the mouth and the face must come from different sources, they keep one real frame as the target and put the mismatch on the input side (X-Dub, TBDub, LiveSync, FlashLips' own synthetic-to-real pairs). Or they drop the mouth's reconstruction loss on that sample and let a sync expert judge it (VidDub).

ColorJitter on the lips encoder's input (ADR-005) stops z_lips carrying colour. It does not change the L1 target, which is A's real pixels, so it does not remove A's lighting from cross samples. I

**The masks.** The mouth mask is B's: it is the region blanked out of the editor's input, the hole the editor fills. The lips mask is A's: the tight outline of A's lips, used to judge them against A. Both are drawn in the same aligned 256² crop, where the mouth corners sit at the same height, and B's mask covers the whole lower face, so A's lips nearly always fall inside it. The edge case is a large difference in jaw opening or head turn: where A's lips fall outside B's mask, the lips term asks for A and the outside term asks for B.

## History

From `docs/old-stale-docs/design_decisions/` and git:
- **ADR-002 (January 2026).** Cross-reconstruction was added because, with self-reconstruction alone, the editor ignored z_lips. The first version compared the whole latent and the whole image (VGG) with B; z_lips was still ignored ("zlips_gradients 0.000000"), and on 2026-01-23 the losses were made region-specific: VGG on the non-mouth region against B, the mouth against A. A second bug, the target frame fed as the reference, was fixed the same day by feeding B **with its mouth masked** as the reference. The current code feeds B unmasked, on purpose (`training_strategy.py:315-318`).
- **ADR-005 (February 2026).** Cross-reconstruction then showed "persistent color/lighting leakage from the mouth source frame", and with cross-reconstruction alone the editor "ignored z_lips entirely and generated default faces". ColorJitter on the lips encoder's input was the answer.
- **May 2026** (`5889be0`, the current repository's history starts on 2026-05-04). The whole-image perceptual term against B came back, deliberately; the latent L1 stayed split by region.
- **June 2026** (`2ddfe9b`). The alternating strategy (`exp_c`).

## What to try

Cross samples run today only as half of the `alternating` strategy (`create_strategy` has no cross-only name), so the variants train with `alternating` ([BUG-06](../../../bugs/tickets/BUG-06-the-alternating-strategy-ignores-its-config/README.md) first).

1. **Measure first, no training.** On the RS-04 data:
   - **The A/B gap:** for random cross pairs as the dataset draws them, the colour difference (ΔE in LAB) between A and B in a ring of skin around B's mouth mask, and their pose difference from the landmarks. Split it by whether A and B come from the same video.
   - **The mask leak** (COHESION §1.4, with [EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md)): how well B's jaw opening can be predicted from the outline of B's hole alone.
2. **Variants.** Each is a Stage 1 run with the same data, steps and seed. They are in RS-05's order ([COHESION.md](../../../research/COHESION.md) §1, where each has its evidence and risks):
   - **0. Incumbent:** the whole-image perceptual term against B, with B unmasked as the reference.
   - **1. B's mouth out of the reference:** pass the cross sample's reference through `corrupt_reference_mouth` with B's mask (as self samples do), or as B·(1 − mask) (ADR-002's January form). About 5 lines. Run it as "0b", the incumbent with this change alone, to separate this cause from the loss; if it helps, apply it to every arm.
   - **2. Shape-only mouth on cross samples** (VidDub's recipe):
     - on cross samples only, drop every appearance target inside the hole (the in-hole latent, pixel and lips L1);
     - restrict VGG and VGGFace to outside the hole;
     - judge the mouth by shape: a **frozen** copy of the lips encoder on the output against z_lips of A, a lip-opening regressor, or a sync expert ([EX-11](../EX-11-a-sync-or-lip-reading-loss/README.md));
     - the hole's appearance is learned from the self samples.
   - **3. A hole that does not follow B's jaw:** a template mask, if step 1 finds a leak. It needs new masked latents.
   - **4. Near or matched pairs, with the region split.** A and B are close in pose and skin colour but differ at the lips: from the same video, seconds apart, or matched by a pair table.
   - **5. Region split, with the colour step removed at compositing** ([EX-04](../EX-04-lab-colour-harmonisation-after-decoding/README.md)). This removes the colour step, but not the pose step.
   - **6. Colour-matched target, fitted on skin only.** Move A's colour to B's using statistics from the skin, not the lips. A low-pass form like A + blur(B) − blur(A) would carry B's mouth into the target at low frequency.
   - **7. A discriminator (PatchGAN) as the cohesion term,** in place of VGG against B inside the hole. ADR-002 rejected discriminators without a test; most editors RS-05 read use one.
   - **8. Gradient-domain mouth loss:** match A's gradients inside the hole and let B's pixels at its edge set the colour. No lip-sync paper uses one.

   Not worth a run: tuning the VGG weight on cross samples (it only moves between seam and mute), and a perceptual term that skips only the lips (the chin, which moves with the jaw, would still be pulled toward B's).

   Self-reconstruction alone, with a reference that cannot supply the mouth and a shape term, is the literature's default and [EX-18](../EX-18-self-reconstruction-against-cross-reconstruction/README.md)'s arm.

## How to measure

EX-01's mouth-opening ratio (output against the frame z_lips came from), seam ΔE at the mask edge, Sync-C on audio-driven output, identity similarity to the character, and LPIPS on held-out self-driven frames. Report cross-driven results split by the A/B colour difference from step 1, so a seam that follows lighting differences shows up.

## Out of scope

- A new editor architecture. Stage 2.

## Done when

- [ ] Step 1's numbers on the RS-04 data are recorded here.
- [ ] Each variant against the incumbent on the metrics above.
- [ ] The outcome is recorded here and in D3. The incumbent stays unless a variant opens the mouth more without a worse seam or identity.

## Progress

### 2026-12-09: evidence from EX-18's cross-only arm

EX-18's arm at cross fraction 1 trains on the incumbent cross sample (variant 0) alone, with EX-22's fixed mask. It learned no lip sync in 100 epochs. Its sync-check numbers match a mouth copied from the reference: the mouth moves as much as a real one and follows neither the driver nor the edited frame. Its cross samples' in-hole loss against A is no higher than that of the 0.5 arm, which does follow z_lips. The numbers are in [EX-18](../EX-18-self-reconstruction-against-cross-reconstruction/README.md#progress) ("The 1 arm learned no lip sync"). This is evidence for variant 1 (B's mouth out of the reference), not a test of it.

### 2026-12-09: variant 1, implemented

**The switch** is `training.cross_reference` (`base.yaml`). It sets the editor's reference in the cross samples of `mixed` and `alternating`, in training and in validation's cross half:
- `visible`, the default: B unmasked, the incumbent. Its calls and random draws are unchanged.
- `blanked`: B with its editor mask zeroed, B·(1 − mask), ADR-002's January form. The editor gets it as the reference image, and its latent as `z_ref`.

The blanked reference is the cross sample's editor input itself. Its latent is the input's stored latent (`z_reference_masked`, from the masked latent files of the run's editor mask), so it costs no VAE encode. The loss targets are unchanged: the hole against A, the rest and the whole image against B unmasked. Self samples are unchanged.

`blanked` is refused with `self_recon` and with `mixed` at cross fraction 0. Neither trains on a cross sample: at 0 the switch would change only validation's cross half, and with it which epoch is kept as `*_best.pt`. An unknown value is refused too.

Validation's cross half of a blanked run scores the blanked sample, so its validation losses do not compare with EX-18's arms. The sync check is the same for every run, so it does.

**The arms**, the second on trainer-1:

```
python -m scripts.deployment.ec2 train trainer-2 --run ex19-v1-p100-s42 -- --config l40s run.character=obama_bench_train training.strategy=mixed training.cross_fraction=1 training.cross_reference=blanked training.editor_mask=fixed "training.sync_val_clip={data}/characters/obama_bench_test" training.keep_ema_every_n_epochs=5
python -m scripts.deployment.ec2 train trainer-1 --run ex19-v1-p050-s42 -- --config l40s run.character=obama_bench_train training.strategy=mixed training.cross_fraction=0.5 training.cross_reference=blanked training.editor_mask=fixed "training.sync_val_clip={data}/characters/obama_bench_test" training.keep_ema_every_n_epochs=5
```

**The limits of this diagnostic.** At p = 1 the editor never sees an unmasked reference in training, but always does at inference and in the sync check, so a weak sync check at p = 1 can come from that shift as well. At p = 0.5 it sees both: unmasked in the self samples, blanked in the cross samples. It could learn "a hole in the reference: follow z_lips; no hole: copy". So p = 1 is the clean test of the cause: does the cross sample teach the mouth to follow z_lips once B's mouth cannot be copied? The form kept for production is a later choice. The alternatives are B's mouth blurred as the self samples blur it (`corrupt_reference_mouth`, listed with this form under variant 1), and another frame of the pool as the reference, which would match inference best.

### 2026-12-09: variant 1's arms

| Run | Host | Seed | Cross fraction | Cross reference | Mask | Commit | Started (UTC) | Ended (UTC) |
|---|---|---|---|---|---|---|---|---|
| `ex19-v1-p100-s42` | Trainer-1 | 42 | 1 | blanked | fixed | `a5a8cde` | 2026-12-09 18:33 | 2026-12-10 04:34 (exit 0) |
| `ex19-v1-p050-s42` | Trainer-2 | 42 | 0.5 | blanked | fixed | `b428133` | 2026-12-10 01:00 | 2026-12-10 11:41 (exit 1: the disk filled at the final save, below) |

The commands are the two above. The 1 arm went to Trainer-1, the first GPU free: EX-18's 0.25 arm was stopped there once it levelled off. The 0.5 arm follows on Trainer-2 when EX-18's 0.75 arm ends. `a5a8cde` includes the sync check's reading of the reference (`e032267`), so both arms log the output's opening against its reference's from the first epoch, as `r with reference=` in the `Sync:` lines. On `obama_bench_test`, a mouth that follows its driver reads 0.125 self-driven and 0.005 cross-driven. A mouth copied from the reference reads 1.

The early-stop alert of EX-18 watches the arms from epoch 20, not 10, as this variant may start slowly. It only alerts.

### 2026-12-09: the 1 arm's alert at epoch 20, and the check with the reference blanked

**The alert fired** at epoch 20 (20:45 UTC). The last three live readings were self Sync-C 2.23, 2.15, 2.03 and cross r 0.00, 0.05, −0.01. The EMA readings at epoch 20, beside EX-18's 1 arm at the same epoch, which trains on the cross sample with B unmasked as the reference:

| Epoch 20, EMA | Self Sync-C | Cross Sync-C | Spread ratio | r | r with edited frame | r with reference (self / cross) |
|---|---|---|---|---|---|---|
| EX-18, 1 arm (reference visible) | 2.985 | 2.26 | 0.965 | 0.107 | 0.112 | not logged |
| `ex19-v1-p100-s42` (reference blanked) | 2.41 | 1.00 | 0.740 | −0.020 | 0.114 | 0.280 / 0.312 |

The EMA cross r has stayed between −0.10 and 0.16 since epoch 1. The EMA output's opening against its reference's was at or below 0 for the first seven epochs and rose to 0.28 self-driven and 0.31 cross-driven by epoch 20. A mouth that follows its driver reads 0.125 and 0.005; a copied one reads 1. The arm never sees a reference with a mouth in training, and the sync check always gives it one.

**Not stopped.** The readings that trip the alert are taken with the pool's reference, the shift named under "The limits of this diagnostic": they cannot tell whether the cross sample teaches the mouth to follow z_lips. Trainer-1 has no other job waiting. The arm runs its 100 epochs, to about 05:00 UTC on 2026-12-10.

**The check with the reference blanked** (`ea7f530`). The sync check takes the editor's reference as an option: the pool's, as at inference and in the trainer's check, or blanked, the editor's input itself with its editor mask zeroed, as this arm's cross samples take it. With the blanked reference the readings against the reference's opening are left out. The command builds the check once and scores many checkpoint pairs with one or both references (`--encoder` and `--editor` paired in order, `--reference pool blanked`). The trainer's check is unchanged. When the arm ends, every kept EMA checkpoint (epochs 5 to 100, every 5; files `*_ema_epoch004.pt` to `*_ema_epoch099.pt`) is scored on Trainer-1 with both references. The blanked readings answer this arm's question; the pool's readings at the same epochs tie them to the trainer's log.

**The 0.5 arm** started on Trainer-2 at 01:00 UTC on 2026-12-10, once EX-18's 0.75 arm ended, from `b428133`: the trainer is the same as `a5a8cde`'s (the commits between change the offline check and the tickets). The early-stop alert watches it from epoch 20.

**Before it, the check on EX-18's finished arms** ([EX-18](../EX-18-self-reconstruction-against-cross-reconstruction/README.md#2026-12-10-the-075-arm-and-the-copy-measured-on-the-finished-arms)): EX-18's 1 arm, with B unmasked as the reference, copies the reference's mouth (r 0.90 with its opening) and, with the reference blanked, keeps its mouth almost shut and still. That is the shortcut variant 1 removes. Arm 0 hardly changes when the reference is blanked.

### 2026-12-10: the 1 arm ended: without B's mouth in the reference it learns some sync, and its mouth leans to B

The arm ended at 04:34 UTC (exit 0). Its kept EMA checkpoints (epochs 5 to 100, every 5) and its `*_ema_best_sync.pt` were scored with both references on Trainer-1: job `ex19-p100-sweep`, from `b428133`, 42 records in 18 min, on `obama_bench_test` with `obama_bench_train`'s pool. EX-18's arms come from the same check of their EMA best_sync checkpoints (the entry above). The columns are those of EX-18's copy check: opening and spread are the output's mean and spread of mouth opening over the driver's, cross-driven.

| Checkpoint | Reference | Self Sync-C | Cross Sync-C | Opening | Spread | r | r with edited frame | r with reference |
|---|---|---|---|---|---|---|---|---|
| EX-18 arm 0, self only (epoch 20) | blanked | 8.03 | 6.51 | 0.945 | 0.761 | 0.896 | 0.158 | |
| EX-18 1 arm, reference visible (epoch 48) | blanked | 0.63 | 0.25 | 0.090 | 0.206 | −0.086 | −0.068 | |
| `ex19-v1-p100-s42`, epoch 20 | blanked | 6.13 | 4.19 | 0.948 | 0.429 | 0.247 | 0.425 | |
| epoch 50 | blanked | 6.24 | 4.20 | 0.958 | 0.436 | 0.275 | 0.310 | |
| epoch 100 | blanked | 6.40 | 4.07 | 0.945 | 0.414 | 0.254 | 0.325 | |
| best_sync (epoch 6) | blanked | 5.61 | 3.13 | 0.918 | 0.417 | 0.286 | 0.422 | |
| epoch 20 | pool | 2.39 | 1.10 | 0.835 | 0.738 | −0.023 | 0.109 | 0.307 |
| epoch 100 | pool | 1.32 | 0.46 | 0.612 | 0.769 | 0.030 | 0.152 | 0.264 |

**With the reference blanked, the arm levelled off by epoch 20.** From epoch 20 to 100 its blanked readings hold at cross Sync-C 4.0 to 4.2, spread 0.41 to 0.44 and r with the driver 0.24 to 0.28, and self Sync-C climbs from 6.13 to 6.40. With the pool's reference, the readings fall for the whole run (self Sync-C 2.68 at epoch 5, 1.32 at epoch 100), as in the trainer's log, and the output's opening follows the reference's at r 0.26 to 0.34 cross-driven from epoch 20. So the trainer's log and its `*_ema_best_sync.pt` measure the shift to a reference this arm never trained with, not what it learns. That best_sync, epoch 6, has a lower Sync-C, self- and cross-driven, than every kept checkpoint from epoch 10 on, read with the blanked reference.

**The answer to the arm's question is "partly".** With B's mouth out of the reference, the cross sample teaches the mouth some sync with the driver: 4.1 cross-driven, against 0.25 for EX-18's 1 arm read the same way, which learned to copy the reference's mouth instead. But the mouth leans to B, not A:
- **It follows the edited frame more than the driver:** r 0.33 with the edited frame against 0.25 with the driver, where arm 0 reads 0.16 and 0.90.
- **It moves less than half as much as the driver:** spread 0.41, where arm 0 reads 0.76.

The hole's outline cannot carry B's opening: the fixed mask is one region for every frame ([EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md)). Of the three pulls toward B's mouth named under "Why the targets disagree", the one this arm keeps is the perceptual terms, which judge the whole image, B's mouth included, against B. The face outside the hole may carry some of B's opening too: arm 0, which trains on no cross sample, reads 0.16 with the edited frame. Variant 2 takes the perceptual terms and every appearance target out of the hole on cross samples.

**Self-reconstruction alone is better on every reading, with either reference.** Cross-only training is not a candidate in this form. What variant 1 can still give production is the mix, and the 0.5 arm measures that.

**The 0.5 arm so far.** EMA readings averaged over epochs 25 to 32. The check uses the pool's reference, which this arm's self samples train with:

| Epochs 25 to 32, EMA | Self Sync-C | Cross Sync-C | Spread | r | r with edited frame |
|---|---|---|---|---|---|
| EX-18 arm 0, self only | 7.87 | 6.56 | 0.784 | 0.894 | 0.153 |
| EX-18 0.5 arm (reference visible) | 7.85 | 5.40 | 0.567 | 0.678 | 0.298 |
| `ex19-v1-p050-s42` (reference blanked) | 7.80 | 5.91 | 0.673 | 0.848 | 0.159 |

With B's mouth blanked from the cross samples' reference, the 0.5 arm follows the edited frame no more than arm 0 does. Its cross Sync-C is 0.5 above EX-18's 0.5 arm at the same epochs and 0.65 under arm 0's. It ends at about 11:00 UTC, and its kept checkpoints get the same sweep with both references.

### 2026-12-10: the 0.5 arm ended: in use it follows the driver; with its own cross sample's reference it takes the edited frame's mouth

**The run.** It trained all 100 epochs and ended at 11:41 UTC with exit code 1. Trainer-2's disk filled while the trainer saved `visual_editor_final.pt` after the last epoch, and the file was cut short. It was deleted. Every kept EMA checkpoint, the best checkpoints and `*_latest_epoch099.pt` were saved before that, and `*_latest_epoch099.pt` holds the last epoch's weights. Its logs are fetched to `output/ec2/trainer-2/ex19-v1-p050-s42/` (gitignored).

**The trainer's check** (pool reference, as in use), EMA, averaged over epochs 91 to 100:

| Epochs 91 to 100, EMA | Self Sync-C | Cross Sync-C | Spread | r | r with edited frame |
|---|---|---|---|---|---|
| EX-18 arm 0, self only (`ex22-stage1-fixed`) | 7.81 | 6.33 | 0.738 | 0.880 | 0.142 |
| EX-18 0.5 arm (reference visible) | 7.63 | 5.35 | 0.627 | 0.773 | 0.224 |
| `ex19-v1-p050-s42` (reference blanked) | 7.80 | 5.82 | 0.705 | 0.827 | 0.184 |

As at epochs 25 to 32: with B's mouth blanked from its cross samples' reference, the mix beats EX-18's 0.5 arm, but not self-reconstruction alone.

**Both references.** Its kept EMA checkpoints (epochs 5 to 100, every 5) and `*_ema_best_sync.pt` (epoch 70) were scored with both references: job `ex19-v1-p050-s42-sync` on Trainer-2, from `315afff`, 42 records in 18 min, on `obama_bench_test` with `obama_bench_train`'s pool. Output: `output/ec2/trainer-2/ex19-v1-p050-s42-sync/output/sync_check.json` (gitignored). EX-18's arm 0 and the 1 arm's rows are from the entries above.

| Checkpoint | Reference | Self Sync-C | Cross Sync-C | Opening | Spread | r | r with edited frame | r with reference |
|---|---|---|---|---|---|---|---|---|
| EX-18 arm 0, self only (epoch 20) | blanked | 8.03 | 6.51 | 0.945 | 0.761 | 0.896 | 0.158 | |
| `ex19-v1-p100-s42`, epoch 100 | blanked | 6.40 | 4.07 | 0.945 | 0.414 | 0.254 | 0.325 | |
| `ex19-v1-p050-s42`, epoch 5 | blanked | 5.62 | 3.36 | 0.852 | 0.413 | 0.468 | 0.241 | |
| epoch 20 | blanked | 6.88 | 4.10 | 0.990 | 0.514 | 0.197 | 0.644 | |
| epoch 50 | blanked | 6.80 | 4.01 | 0.998 | 0.481 | 0.170 | 0.599 | |
| epoch 100 | blanked | 6.83 | 3.83 | 0.981 | 0.495 | 0.163 | 0.593 | |
| epoch 20 | pool | 7.82 | 5.86 | 0.904 | 0.701 | 0.824 | 0.202 | 0.062 |
| epoch 100 | pool | 7.80 | 5.79 | 0.921 | 0.704 | 0.826 | 0.177 | 0.050 |
| best_sync (epoch 70) | pool | 7.89 | 5.97 | 0.929 | 0.705 | 0.838 | 0.197 | 0.055 |

**With the pool's reference, as in use, it follows the driver.** From epoch 15 on, r with the driver holds at 0.83 to 0.85 and r with the edited frame at 0.14 to 0.20, close to arm 0's.

**With the reference blanked, as its cross samples are built, it follows the edited frame.** From epoch 15 on:
- r with the edited frame is 0.59 to 0.66, and r with the driver 0.14 to 0.18;
- cross Sync-C is 3.8 to 4.2.

Arm 0, read the same way, follows the driver (r 0.90, 0.16 with the edited frame). The 1 arm leans to B less (0.33 with the edited frame).

**What this says.** Neither the blanked reference nor the fixed hole's outline shows B's mouth, so the editor reads B's opening from the face outside the hole. The cross samples' pull to B, the perceptual terms, teaches it to do that. The self samples teach reading the mouth from the face around the hole, which may be why the 0.5 arm leans to B more than the 1 arm.

The editor tells the two kinds of sample apart by the reference:
- a reference with a hole gets B's mouth;
- a full face gets z_lips.

That is the split named under "The limits of this diagnostic", but not the one it guessed ("a hole in the reference: follow z_lips; no hole: copy").

**For variant 2.** Variant 2 takes the B targets out of the hole on cross samples. The checkpoints are scored with both references as here.
- If it still leans to the edited frame with the reference blanked, the pull comes from the input, the face outside the hole, and not from the loss. That is the edited frame's remaining share that EX-22 left for a ticket of its own.
- If it doesn't, the perceptual terms were the cause.

### 2026-12-10: variant 2, implemented

**The switch** is `training.cross_targets` (`base.yaml`), next to `cross_reference`. It sets the loss targets of the cross samples of `mixed` and `alternating`, in training and in validation's cross half. Self samples are unchanged.
- `appearance`, the default: the incumbent's targets (the table under "Why the targets disagree"). Its calls and random draws are unchanged.
- `shape`: on cross samples,
  - no appearance target in the hole: the in-hole latent L1, pixel L1 and lips L1 against A are gone (logged as 0, so both settings log the same keys);
  - the latent L1 outside the hole against B stays;
  - VGG and VGGFace compare with B the output with B's own pixels in the hole, pred·(1 − m) + B·m;
  - the mouth in the hole is judged by its shape, `lips_shape` (below).

The hole's appearance is learned from the self samples alone.

**Why the perceptual terms see a composite.** With B's pixels pasted into the hole, no gradient of VGG or VGGFace reaches the hole, and both networks still see a whole face. Zeroing the hole on both sides would also keep the gradient out, but FaceNet would read a face with no lower face, far from what it was trained on. Masking the feature maps instead would not keep it out: the receptive fields of the features outside the hole reach into it. What the composite judges at the hole's edge is how the output's surroundings meet B's mouth, not its own; the seam between the hole and its surroundings is judged on the self samples only.

**The shape judge** is the run's EMA lips encoder, read through its mouth-crop branch alone (`FlashLipsEncoder.mouth_features`, the z_add half of z_lips), in A's crop box (from A's landmark mouth mask) on both sides:
- the target: A·m + B·(1 − m), the image the incumbent's in-hole L1 terms ask for, read without gradient;
- the output: pred·m + B·(1 − m).

`lips_shape` is the L1 between the two 32-D readings, times `LOSS_WEIGHT_LIPS_SHAPE`. The judge is in eval mode and none of its weights takes a gradient. The gradient reaches the editor through the output's pixels in the hole, and the live lips encoder through z_lips of A, which the editor is conditioned on. Both inputs have B's pixels outside the hole, so the term reaches the hole alone, and it is 0 when the hole holds A's pixels.

Why the mouth-crop branch alone: z_lips is the sum of the blendshape branch and the mouth-crop branch. The output's blendshapes cannot be computed in the loss (MediaPipe runs offline and is not differentiable). Given A's blendshapes on both sides, the blendshape branch adds the same vector to both readings, which cancels in their difference; so comparing whole z_lips that way is comparing z_add. Why the EMA copy: the trainer keeps it anyway, it follows what the live encoder learns from the self samples, and it moves slowly enough that the editor is not chasing a target that changes every step. Its BatchNorm statistics are the live encoder's, copied at every step, as in the EMA models the trainer saves. In a distributed run every rank keeps it, not rank 0 alone.

**What the judge can and cannot read.** It reads what the self samples train the mouth-crop branch to carry, with colour jitter on its input: the mouth as seen in a 64² crop, with little colour. Three caveats:
- **Early on it is close to the encoder's random start.** With an EMA decay of 0.999 it lags the live encoder by about 1,000 optimizer steps. Until then it compares random conv features of the two mouths, which carry texture as well as shape.
- **z_add may carry little of the shape.** The blendshapes already describe the jaw's opening and the lips' width and rounding, and z_add is trained only alongside them: it need carry no more than they miss. What it leaves to the blendshapes the judge cannot read. In EX-22's trained encoder, z_add varies over the frames about half as much as z_main (spread 0.19 against 0.40), so it carries a fair share of z_lips, but not necessarily of the shape.
- **Nothing on a cross sample judges the hole's appearance.** The editor is much larger than the judge, and can tell a cross sample from a self sample by the blanked reference (variant 1's limit), so it could learn to paint, on cross samples only, whatever reads as A's mouth to the judge.

**The weight**, `LOSS_WEIGHT_LIPS_SHAPE` in `models/config.py` beside the other loss weights, is 25. It was chosen on 16 cross samples of `obama_bench_train` (8 batches of 2, seed 0; the blanked reference, the fixed region of EX-22's editor; fp32, no colour jitter; on the laptop's GPU), from each term's gradient on the editor's output latent in the hole. Every trainable weight of the editor gets its gradient through that latent; the VAE decoder is frozen.

| Models | In-hole L1 terms: loss | their gradient in the hole | Shape term at weight 1: loss | its gradient in the hole | Ratio of the gradients |
|---|---|---|---|---|---|
| Fresh; the judge a copy of the fresh encoder | 33.9 | 0.45 | 0.26 | 0.0092 | 49 |
| EX-22's self-recon EMA best_sync pair; the judge its encoder | 4.49 | 1.79 | 0.17 | 0.139 | 13 |

The judge reads more as its encoder trains: z_add's spread over the frames grows from 0.02 to 0.19. A weight matched on fresh models (49) would make the term about four times the replaced terms' with a trained pair, and one matched on the trained pair (13) a quarter of them at the start. 25 is within a factor of 2 of the replaced terms at both ends. With the trained pair, its gradient into z_lips is 1.5 times theirs (0.96 against 0.63); on fresh models nothing reaches z_lips, as the UNet's output convolution starts at zero.

For scale: the perceptual terms' gradient on the same latent cells is larger than either, 10 to 25 on fresh models and 3 to 7 with the trained pair, for the whole image and for the composite alike. Their gradient on the hole's pixels is 0 with the composite, but the decoder spreads each latent cell over pixels on both sides of the hole's edge, so the hole's latent cells still get one. With the trained pair, the perceptual terms' gradient into z_lips falls from 1.40 on the whole image to 0.22 on the composite.

**The refusals.** `shape` is refused:
- with `self_recon`, which has no cross sample;
- with `mixed` at cross fraction 0: no training batch is a cross sample, so the switch would change only validation's cross half and with it which epoch is kept as `*_best.pt`;
- with `mixed` at cross fraction 1: no self sample after the warmup would teach the hole's appearance;
- with `cross_reference=visible`: with B's mouth in the reference the editor can copy it, and the shape targets take the loss's pulls toward B's mouth out of the hole. So `alternating` needs `cross_reference=blanked` for it;
- with `performance.ema=false`: the judge is the EMA lips encoder.

An unknown value is refused, and so is any of `cross_fraction`, `cross_reference` and `cross_targets` set on a strategy passed to the trainer already built.

**Validation** scores the cross half with the same targets as training, with the EMA lips encoder as the judge when the live models are validated too. Its cross half has no in-hole appearance term, so a shape run's validation losses and its `*_best.pt` do not compare with variant 1's or EX-18's arms. The self half is unchanged. The sync check is the same for every run, so it compares.

**Logging.** The shape term is logged as `lips_shape`: `train/cross_lips_shape`, `val/cross_lips_shape` and `val_ema/cross_lips_shape`. `mixed` and `alternating` log each training batch's losses under its kind as well, `train/self_*` and `train/cross_*`, with either value of the switch, as validation does. These keys are added; the unprefixed ones, the totals included, are as before.

**What the arm cannot tell us.**
- **The recipe or this judge.** VidDub's recipe has a sync expert judge the mouth; this arm has the lips encoder's crop branch. A weak result may come from the judge (the caveats above), not from leaving the hole's appearance to the self samples.
- **The editor's cross mode.** As in variant 1's 0.5 arm, the editor can tell the two kinds of sample apart by the reference. What it learns from cross samples it may use only when the reference has a hole, which it never has at inference. The sync check with the reference blanked reads that mode; the pool's reference reads the mode inference uses.
- **Where a seam comes from.** On a cross sample nothing judges how the output's hole meets its own surroundings: the perceptual terms see B's pixels in the hole. The edge is taught by the self samples alone, so a seam in this arm cannot be put down to the shape term or to the perceptual terms leaving the hole.
- **Resumed runs.** A resumed run rebuilds the EMA models from the live ones (`Stage1Trainer.from_checkpoints`), and with them the judge, which then jumps to the live weights.
- One seed.

**The arms**, on Trainer-3's four GPUs at once (Oliver, 2026-12-10: use the host fully). The 0.5 arm at two seeds, and 0.25 and 0.75 at seed 42, as EX-18 swept the cross fraction:

```
python -m scripts.deployment.ec2 train trainer-3 --run ex19-v2-p050-s42 -- --config l40s run.character=obama_bench_train training.strategy=mixed training.cross_fraction=0.5 training.cross_reference=blanked training.cross_targets=shape training.editor_mask=fixed "training.sync_val_clip={data}/characters/obama_bench_test" training.keep_ema_every_n_epochs=5
python -m scripts.deployment.ec2 train trainer-3 --run ex19-v2-p050-s43 -- <the same> run.seed=43
python -m scripts.deployment.ec2 train trainer-3 --run ex19-v2-p025-s42 -- <the same, training.cross_fraction=0.25>
python -m scripts.deployment.ec2 train trainer-3 --run ex19-v2-p075-s42 -- <the same, training.cross_fraction=0.75>
```

The 0.5 arm at seed 42 differs from variant 1's 0.5 arm (`ex19-v1-p050-s42`) in the cross targets alone. Every kept checkpoint gets the sweep with both references when the arms end.
