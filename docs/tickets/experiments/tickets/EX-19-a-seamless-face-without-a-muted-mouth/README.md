# EX-19: A seamless face without a muted mouth: the targets of cross-reconstruction

| | |
|---|---|
| **Type** | Experiment (a deliberate design choice against alternatives) |
| **Category** | Seam against expressiveness |
| **Source** | Oliver (2026-12-07, [D3](../../../research/DECISIONS.md#d3-the-whole-image-perceptual-term-in-cross-reconstruction-is-deliberate-and-undecided)); [AUDIT.md](../../../research/AUDIT.md) §3 E3, §4 C3; `docs/old-stale-docs/design_decisions/`, deleted after commit 29519cd ADR-002 and ADR-005. Filed first as BUG-05 |
| **Visual** | [visual.html](visual.html): the two training samples, the masks, the loss map, the trade-off and the ways out |
| **Depends on** | [EX-01](../EX-01-an-evaluation-harness/README.md) (seam and mouth metrics), [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md), [BUG-06](../../../bugs/tickets/BUG-06-the-alternating-strategy-ignores-its-config/README.md) (the alternating strategy must follow its config) |
| **Related** | [RS-05](../../../research/tickets/RS-05-a-cohesive-face-without-a-muted-mouth/README.md) and its [COHESION.md](../../../research/COHESION.md) (the alternatives, ranked), [EX-18](../EX-18-self-reconstruction-against-cross-reconstruction/README.md) (the strategies compared), [EX-10](../EX-10-the-reference-must-not-supply-the-mouth/README.md), [EX-04](../EX-04-lab-colour-harmonisation-after-decoding/README.md), [EX-07](../EX-07-compositing-where-the-seam-sits/README.md), [EX-11](../EX-11-a-sync-or-lip-reading-loss/README.md) |
| **Estimate** | 1 day for step 1; then 1 day and a Stage 1 run per variant |
| **Status** | In progress (2026-12-13): **Shape-judged 15% is adopted for the combined model** (Oliver, 2026-12-13), ahead of the rule's second seed; seed 43 of both mixes, scored tonight, checks it. Seed 42: Shape-judged 15% #1's checkpoints take the first 12 places against Stable rectangle #1's on the selection clip (Sync-C 7.27-7.31 against 7.13-7.17, spread ratio 0.90-0.91 against 0.88), and lead on the test clip (Sync-C 7.54-7.58 against 7.39-7.46). On the union hole no arm beats self-reconstruction alone by more than seed noise, though 15% and 20% place first among those runs on both clips. Variants 3-7 untested; whether to run them is Oliver's call |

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

From `docs/old-stale-docs/design_decisions/` (deleted after commit 29519cd) and git:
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

### 2026-12-11: variant 2's arms scored: the incumbent stays

**DA-03's pick on the selection clip.**
- Jobs `da03-score-t3-<arm>` on Trainer-3, from `0eb7d55`, 00:18-02:43 UTC.
- Each arm's 26 checkpoints, scored as DA-03 scored EX-22's.
- The epoch-4 EMA models of all four arms render no teeth, so their teeth r cannot be computed. They are left out, as EX-22's degenerate epoch-4 models ranked last.
- The result: `output/evaluation/da03/pick_ex19-v2.md` and `pick_fixed_vs_v2.md` (gitignored).
- Each arm alone picks:
  - 25%: EMA epoch 29;
  - 50% #1: EMA epoch 44;
  - 50% #2: EMA epoch 39;
  - 75%: EMA epoch 69.
- **Pooled with Union hole #1 and #2** (148 checkpoints, 51 metrics), each run's best place:

| Place | Checkpoint | Final | Shape / motion / appearance / leakage |
|---|---|---|---|
| 1 | Union hole #1, EMA epoch 29 (the pick) | 14.04 | 6.70 / 6.00 / 18.80 / 24.67 |
| 2 | Shape-judged 25%, EMA epoch 29 | 14.98 | 8.60 / 11.45 / 25.80 / 14.07 |
| 15 | Union hole #2, EMA epoch 44 | 21.67 | 21.65 / 9.09 / 39.80 / 16.13 |
| 26 | Shape-judged 50% #2, EMA epoch 39 | 27.05 | 25.95 / 13.45 / 46.40 / 22.40 |
| 31 | Shape-judged 50% #1, EMA epoch 44 | 28.19 | 27.70 / 23.00 / 28.60 / 33.47 |
| 121 | Shape-judged 75%, `best` (epoch 90) | 69.34 | 80.55 / 38.27 / 95.80 / 62.73 |

- **The more cross samples, the worse.** The Shape-judged arms rank 25%, then 50%, then 75%.
- **Shape-judged 25% is 0.94 behind the pick.**
  - Head to head, it is better on 15 metrics and worse on 11. It wins leakage 8 to 1 and appearance 2 to 1; it loses motion 0 to 3 and shape 5 to 6.
  - Its cross Sync-C on this clip is 6.52 against 6.35.
  - Every variant of the rule keeps the pick first, except plain ranks without a threshold, which put the 25% arm first.
- **The seeds differ more than the arms.** Union hole #1 and #2 place 1st and 15th, so a single-seed 25% arm in 2nd place does not separate from the incumbent.

**On `obama_bench_test`.**
- Jobs `ex19-v2-follow-<arm>` on Trainer-3, from `0eb7d55`. Each arm's pick is scored as DA-03 scored Union hole #1, EMA epoch 29, on all 698 frames.
- Seed noise: cross Sync-C 0.27, spread ratio 0.031, r with the edited frame 0.005-0.007.

| Checkpoint | Self Sync-C | Self PSNR / LPIPS | Cross Sync-C / Sync-D | Cross opening | Cross spread, FAN / MediaPipe | Cross r | r with the edited frame, FAN / MediaPipe | Seam ΔE in / out | Lip ΔE |
|---|---|---|---|---|---|---|---|---|---|
| Union hole #1, EMA epoch 29 | 8.09 | 32.53 / 0.0288 | 6.59 / 8.48 | 0.954 | 0.830 / 0.874 | 0.886 | 0.189 / 0.222 | 1.24 / 0.85 | 1.56 |
| Shape-judged 25%, EMA 29 | 7.87 | 32.63 / 0.0294 | 6.77 / 8.28 | 0.957 | 0.815 / 0.835 | 0.877 | 0.210 / 0.239 | 1.28 / 0.94 | 1.59 |
| Shape-judged 50% #1, EMA 44 | 7.85 | 32.89 / 0.0293 | 6.49 / 8.53 | 0.939 | 0.833 / 0.847 | 0.875 | 0.193 / 0.263 | 1.16 / 0.86 | 1.68 |
| Shape-judged 50% #2, EMA 39 | 7.99 | 32.84 / 0.0298 | 6.75 / 8.24 | 0.934 | 0.804 / 0.835 | 0.861 | 0.207 / 0.247 | 1.26 / 0.90 | 1.60 |
| Shape-judged 75%, EMA 69 | 7.75 | 32.69 / 0.0300 | 5.96 / 9.04 | 0.944 | 0.757 / 0.804 | 0.832 | 0.231 / 0.289 | 1.10 / 0.82 | 1.52 |

- **Every Shape-judged pick leaks a little more than the incumbent:** r with the edited frame 0.193-0.231 against 0.189, and 0.239-0.289 against 0.222 by MediaPipe.
- **None opens the mouth more.** Spread is 0.757-0.833 against 0.830.
- **The 25% arm's cross Sync-C is 0.18 higher,** within the seed noise. Its self Sync-C is 0.22 lower.
- **The 75% arm is worse on every sync reading.**

**Both references.**
- The sync check ran on every kept EMA checkpoint and `ema_best_sync`, 21 per arm.
- It reads the first 250 frames, as every sweep above did; the trainer's check reads the same.
- Union hole #1, EMA epoch 29, was read the same way. Below, the picks:

| Checkpoint | Reference | Self Sync-C | Cross Sync-C | Opening | Spread | r | r with edited frame | r with reference |
|---|---|---|---|---|---|---|---|---|
| Union hole #1, EMA epoch 29 | pool | 7.84 | 6.71 | 0.944 | 0.801 | 0.894 | 0.152 | 0.055 |
| | blanked | 7.90 | 6.64 | 0.944 | 0.791 | 0.892 | 0.156 | |
| Shape-judged 25%, EMA 29 | pool | 7.81 | 6.56 | 0.953 | 0.764 | 0.899 | 0.136 | 0.039 |
| | blanked | 5.20 | 4.61 | 0.719 | 1.044 | 0.761 | 0.028 | |
| Shape-judged 50% #1, EMA 44 | pool | 7.91 | 6.52 | 0.933 | 0.750 | 0.881 | 0.146 | 0.006 |
| | blanked | 4.15 | 3.71 | 0.380 | 0.745 | 0.133 | −0.034 | |
| Shape-judged 50% #2, EMA 39 | pool | 8.11 | 6.60 | 0.917 | 0.729 | 0.879 | 0.155 | 0.040 |
| | blanked | 5.11 | 4.74 | 0.223 | 0.240 | −0.043 | 0.018 | |
| Shape-judged 75%, EMA 69 | pool | 7.68 | 6.05 | 0.954 | 0.712 | 0.833 | 0.171 | 0.053 |
| | blanked | 1.91 | 1.08 | 0.246 | 0.217 | 0.027 | −0.131 | |

- **With the reference blanked, no arm leans to the edited frame.**
  - From epoch 15 to 100, r with the edited frame stays between −0.16 and 0.20. Variant 1's 0.5 arm read 0.59-0.66 the same way.
  - So, by the test the entry on variant 1's 0.5 arm set, the perceptual terms caused variant 1's lean.
- **With the reference blanked, only the 25% arm follows the driver** (r 0.59-0.79 from epoch 15).
  - The 50% arms keep the mouth almost shut and still: opening 0.18-0.46 of the driver's, r −0.12 to 0.27.
  - The 75% arm does the same: opening 0.22-0.26, spread 0.21-0.26.
  - This is the caveat named under variant 2: nothing on a cross sample judges the hole's appearance, so the editor may paint whatever reads as A's mouth to the judge. Not checked: what the judge reads from those outputs.
- **With the pool's reference, as in use, every arm follows the driver like the incumbent.**
- **Its first 250 frames favour the 25% arm.** There its r with the edited frame is below the incumbent's, 0.136 against 0.152. Over all 698 frames it is above, 0.210 against 0.189. The trainer's check reads those 250 frames; the whole clip decides.

**The gain sweep.** EX-09's sweep on each pick and on Union hole #1, EMA epoch 29, all 698 frames, pool reference:

| Checkpoint | Gain | Self Sync-C | Self spread | Cross Sync-C | Cross spread | Cross peaks | r | r with edited frame |
|---|---|---|---|---|---|---|---|---|
| Union hole #1, EMA epoch 29 | none | 8.06 | 1.009 | 6.66 | 0.825 | 0.884 | 0.884 | 0.191 |
| | z_lips ×1.5 | 8.17 | 1.107 | 7.01 | 0.938 | 0.936 | 0.901 | 0.162 |
| | z_lips ×2 | 8.19 | 1.151 | 7.23 | 0.989 | 0.968 | 0.903 | 0.148 |
| Shape-judged 25%, EMA 29 | none | 7.93 | 0.979 | 6.79 | 0.807 | 0.871 | 0.890 | 0.204 |
| | z_lips ×1.5 | 8.05 | 1.071 | 7.06 | 0.901 | 0.912 | 0.897 | 0.183 |
| | z_lips ×2 | 8.06 | 1.119 | 7.22 | 0.959 | 0.957 | 0.900 | 0.167 |
| Shape-judged 50% #1, EMA 44 | none | 7.91 | 0.987 | 6.53 | 0.826 | 0.884 | 0.875 | 0.193 |
| | z_lips ×2 | 8.03 | 1.126 | 7.11 | 0.962 | 0.931 | 0.893 | 0.161 |
| Shape-judged 50% #2, EMA 39 | none | 7.96 | 0.974 | 6.76 | 0.799 | 0.858 | 0.870 | 0.209 |
| | z_lips ×2 | 8.08 | 1.110 | 7.03 | 0.930 | 0.963 | 0.880 | 0.181 |
| Shape-judged 75%, EMA 69 | none | 7.81 | 0.961 | 6.05 | 0.765 | 0.847 | 0.834 | 0.216 |
| | z_lips ×2 | 7.89 | 1.095 | 6.67 | 0.913 | 0.899 | 0.843 | 0.181 |

- **No arm needs less gain than the incumbent.** At z_lips ×2 the arms' cross spreads are 0.91-0.96, against 0.99, so the shape term did not widen the mouth's range.
- The full sweeps (mouth and jawOpen gains too) are in `output/ec2/trainer-3/ex19-v2-follow-<arm>/output/` (gitignored).

**What it says.**
- **The incumbent stays.** DA-03's rule puts Union hole #1, EMA epoch 29, first among 148 checkpoints, and no variant opens the mouth more (this ticket's "Done when").
- **The leak in use does not come from the loss.**
  - With the pool's reference, every arm of both variants leaks about as much as the incumbent: 0.19-0.23 on the test clip.
  - It comes from the face around the hole, which EX-24 and EX-25 measured on 2026-12-11. Without training, about half of it comes from the band just above the hole, and the crop's alignment carries part of it.
- **Variants 3-7 are untested.** Whether to run them is Oliver's call.
- **For the eye:** EX-26's comparison of Union hole #1, EMA epoch 29 and Shape-judged 25%, EMA epoch 29, cross-driven on the test clip, cut to the five 3-second windows where they differ most in the hole: `output/evaluation/compare/fixed1-ema29_vs_sj25-ema29_cross_hole-3s.mp4` (gitignored). Their mean difference in the hole is 2.36 levels of 255. By the same measure, Union hole #1, EMA epoch 29 and Union hole #2, epoch 15 differ by 2.73 (DA-03).

### 2026-12-11: variant 1's arms by DA-03's rule, and every run pooled

Variant 1's two arms were scored on the selection clip like variant 2's, and pooled with variant 2's four runs, EX-18's four and Union hole #1 and #2: 284 checkpoints. Scoring and the full result: [DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md), "Every scored run, pooled".

- **The pick stays Union hole #1, EMA epoch 29**, and Shape-judged 25%, EMA epoch 29 stays second, 2.26 behind.
- **Variant 1's best places:**
  - Blanked reference 50%, EMA epoch 54: 127th. Cross Sync-C 5.70, spread ratio 0.746, r with the edited frame 0.167.
  - Blanked reference 100%, `best_sync` (epoch 8): 235th. Its outputs are degenerate: the mouth is blurred (harness σ 1.6-1.8 px), shows no teeth and does not follow the driver (r 0.09).
- **At the same share, the targets order the runs at 25% and 50%, not at 75%.** Best places:

| Share | Incumbent targets (EX-18's Cross-share) | Variant 1 (reference blanked) | Variant 2 (reference blanked, shape targets) |
|---|---|---|---|
| 25% | 246th | | 2nd |
| 50% | 216th | 127th | 23rd and 28th |
| 75% | 105th | | 133rd |
| 100% | 186th | 235th | |

- **No run with cross samples places above Union hole #1.** Shape-judged 25% places between the two seeds of self-reconstruction alone (1st and 15th), so one seed of it does not separate from them.

### 2026-12-12: Shape-judged 25%, the second seed

Shape-judged 25% placed between the two seeds of Union hole, so Oliver had it run at a second seed (2026-12-11). Seed 42 is now Shape-judged 25% #1, seed 43 #2 (OVERVIEW's naming).

**The run.** `ex19-v2-p025-s43` on Trainer-2, from `1a9fb6f`, 2026-12-11 12:33 to 23:27 UTC, 100 epochs, exit code 0. Seed 42's recipe; the seed is the only difference.

**Scoring.** Job `da03-score-t2-p025-s43` on Trainer-2, from `0edb0e8`, 00:01 to 02:19 UTC: its 26 kept checkpoints on the selection clip. Its epoch-4 EMA model renders no teeth and is left out, as #1's was. Reports: `output/evaluation/da03/scores_ex19-v2-p025-s43{,-no4}.json`; the pooled result `pick_pooled14.md` (gitignored).

**By DA-03's rule.**
- **Alone,** it picks EMA epoch 49 (4.54), with EMA epoch 44 next (4.64).
- **Pooled with the other 13 scored runs** (334 checkpoints), its best place is EMA epoch 44, 37th. #1's EMA epoch 29 is 18th, Union hole #1's 14th and Union hole #2's best 44th. Raised hole (EX-25) takes the first 12 places.
- **The two seeds of each recipe are further apart than the recipes:** Union hole 14th and 44th, Shape-judged 25% 18th and 37th. Shape-judged 25% does not separate from self-reconstruction alone.

**The readings,** cross-driven on the selection clip:

| Reading | Union hole #1, EMA 29 | Union hole #2, EMA 34 | Shape-judged 25% #1, EMA 29 | Shape-judged 25% #2, EMA 49 |
|---|---|---|---|---|
| Opening r with the edited frame (the leak) | 0.150 | 0.148 | 0.134 | 0.108 |
| Sync-C | 6.35 | 6.36 | 6.52 | 6.37 |
| Spread ratio | 0.824 | 0.801 | 0.811 | 0.783 |
| Lip ΔE | 3.59 | 3.79 | 3.58 | 3.53 |
| Seam ΔE inside | 2.95 | 2.96 | 3.05 | 3.00 |

#2 leaks less than any of the other three and keeps the colour, with a narrower range (spread ratio 0.783).

**Next.** Job `ex19-v2-follow-p025-s43` on Trainer-2, from `0edb0e8` (started 02:40 UTC, about 40 min):
- EMA epochs 49 (its own pick) and 44 (its best pooled place) on `obama_bench_test`, with videos;
- the sync check with both references on every kept EMA checkpoint;
- EX-09's gain sweep on EMA epoch 49.

Then Shape-judged 15% and 20% on Trainer-2, Oliver's request.

**On the test clip** (job `ex19-v2-follow-p025-s43`, Trainer-2, from `0edb0e8`, 02:40 to 03:12 UTC; outputs in `output/ec2/trainer-2/ex19-v2-follow-p025-s43/output/ex19-v2-p025-s43/`, gitignored). Cross-driven, all 698 frames:

| Reading | Union hole #1, EMA 29 | Shape-judged 25% #1, EMA 29 | Shape-judged 25% #2, EMA 49 | Shape-judged 25% #2, EMA 44 |
|---|---|---|---|---|
| Sync-C | 6.59 | 6.77 | 6.62 | 6.67 |
| Spread ratio, FAN / MediaPipe | 0.830 / 0.874 | 0.815 / 0.835 | 0.812 / 0.842 | 0.809 / 0.840 |
| Opening r with the edited frame, FAN / MediaPipe | 0.189 / 0.222 | 0.210 / 0.240 | 0.188 / 0.225 | 0.204 / 0.235 |
| Lip ΔE | 1.56 | 1.59 | 1.61 | 1.63 |
| Seam ΔE inside | 1.24 | 1.28 | 1.21 | 1.23 |

- **#2 reads as #1 does,** within seed noise of Union hole #1 on every reading. Its lower leak on the selection clip (0.108) does not hold here (0.188).
- **DA-03's rule, read on this clip** (22 reports): #1's EMA 29 6th, #2's EMA 49 7th and EMA 44 8th, behind Raised hole (EX-25) and Union hole #1.
- **With the reference blanked** (the sync check, the first 250 frames), #2's EMA models do not lean to the edited frame either: r −0.09 to 0.13, against 0.11-0.15 with the pool's reference.
- **The gain sweep** on EMA 49 matches #1's: z_lips ×2 gives Sync-C 6.96, spread ratio 0.962, r with the edited frame 0.156.
- **Verdict:** with two seeds, Shape-judged 25% does not separate from self-reconstruction alone on either clip.

### 2026-12-12: Shape-judged 15% and 20% started

Variant 2 with a smaller cross share, Oliver's request; the command of the 25% arm (above) with `training.cross_fraction` changed:

| Run | Cross share | Host | Commit | Started (UTC) |
|---|---|---|---|---|
| Shape-judged 15% (`ex19-v2-p015-s42`) | 0.15 | Trainer-2 | `297927e` | 03:16 |
| Shape-judged 20% (`ex19-v2-p020-s42`) | 0.2 | Trainer-3 | `598f133` | 04:44 |

- Each log reads its `cross_fraction`, `cross_reference: blanked`, `cross_targets: shape` and `editor_mask: fixed`.
- 20% went to Trainer-3, which started at 04:42 UTC: Trainer-2 has disk for one run at a time.
- **When each ends:** DA-03's rule on `obama_bench_select`, pooled with every scored run, then the follow-up the 25% arms had (the test clip, the sync check with both references, the gain sweep).

### 2026-12-12: Shape-judged 20% and 15% ended: within seed noise of Union hole #1

Both runs and their jobs ended with exit code 0. The epoch-4 EMA models render no teeth and are left out, as for the other arms.

| Run | Trained | Scored on the selection clip | Follow-up |
|---|---|---|---|
| Shape-judged 20% (`ex19-v2-p020-s42`) | Trainer-3, `598f133`, 04:44 to 15:51 UTC | `da03-score-t3-p020-s42`, `598f133`, 15:53 to 18:10 | `ex19-v2-follow-p020-s42`, `598f133`, 18:22 to 18:53 |
| Shape-judged 15% (`ex19-v2-p015-s42`) | Trainer-2, `297927e`, 03:16 to 16:46 UTC | `da03-score-t2-p015-s42`, `598f133`, 16:47 to 19:04 | `ex19-v2-follow-p015-s42`, `805f564`, 19:13 to 19:43 |

Reports: `output/evaluation/da03/scores_ex19-v2-p0{20,15}-s42{,-no4}.json` and `pick_pooled17.md`; the follow-ups in `output/ec2/trainer-{3,2}/ex19-v2-follow-p0{20,15}-s42/` (gitignored).

**By DA-03's rule, on the selection clip.**
- **Alone,** 20% picks EMA epoch 39 (then 34 and 29) and 15% EMA epoch 34 (then 29 and 44).
- **Pooled with every scored run** (409 checkpoints, 17 runs): 15%'s EMA 34 is 33rd and 20%'s EMA 39 35th. Union hole #1's EMA 29 is 43rd, Shape-judged 25% #1 50th and #2 83rd, Union hole #2 92nd. Rectangle hole (EX-25) is 1st and Raised hole's best 11th.
- The two seeds of Union hole lie 43rd and 92nd, so the smaller shares fall inside one recipe's seed spread.

**The readings,** cross-driven on the selection clip:

| Reading | Union hole #1, EMA 29 | Shape-judged 25% #1, EMA 29 | Shape-judged 25% #2, EMA 49 | Shape-judged 20%, EMA 39 | Shape-judged 15%, EMA 34 |
|---|---|---|---|---|---|
| Opening r with the edited frame (the leak) | 0.150 | 0.134 | 0.108 | 0.129 | 0.125 |
| Sync-C | 6.35 | 6.52 | 6.37 | 6.45 | 6.44 |
| Spread ratio | 0.824 | 0.811 | 0.783 | 0.803 | 0.802 |
| Lip ΔE | 3.59 | 3.58 | 3.53 | 3.65 | 3.69 |
| Seam ΔE inside | 2.95 | 3.05 | 3.00 | 2.92 | 2.99 |

**On the test clip** (`obama_bench_test`, cross-driven, all 698 frames):

| Reading | Union hole #1, EMA 29 | Shape-judged 25% #1, EMA 29 | Shape-judged 25% #2, EMA 49 | Shape-judged 20%, EMA 39 | Shape-judged 15%, EMA 34 |
|---|---|---|---|---|---|
| Sync-C | 6.59 | 6.77 | 6.62 | 6.63 | 6.70 |
| Spread ratio, FAN / MediaPipe | 0.830 / 0.874 | 0.815 / 0.835 | 0.812 / 0.842 | 0.820 / 0.857 | 0.837 / 0.849 |
| Opening r with the driver | 0.886 | 0.877 | 0.873 | 0.888 | 0.891 |
| Opening r with the edited frame, FAN / MediaPipe | 0.189 / 0.222 | 0.210 / 0.239 | 0.188 / 0.225 | 0.185 / 0.223 | 0.185 / 0.221 |
| Lip ΔE | 1.56 | 1.59 | 1.61 | 1.53 | 1.57 |
| Seam ΔE inside | 1.24 | 1.28 | 1.21 | 1.21 | 1.19 |
| PSNR / LPIPS, self-driven | 32.53 / 0.0288 | 32.63 / 0.0294 | 32.70 / 0.0286 | 32.59 / 0.0289 | 32.65 / 0.0290 |

- **DA-03's rule, read on this clip** (26 reports, the leaderboard's test tab): the four EX-25 checkpoints take places 1 to 4. Then 15%'s EMA 34 is 5th (final score 5.12), 20%'s EMA 39 6th (5.22) and Union hole #1's EMA 29 7th (5.27). Shape-judged 25% #1 is 10th and #2 11th.
- **With the reference blanked** (the sync check, the first 250 frames), neither leans to the edited frame: r −0.03 to 0.16 (15%) and 0.01 to 0.17 (20%) over the kept EMA models, against 0.12 to 0.18 and 0.10 to 0.17 with the pool's reference.
- **The gain sweep** (z_lips ×1.25, ×1.5, ×2; Sync-C / spread ratio / r with the edited frame) matches the other arms:

| Arm | ×1 | ×1.25 | ×1.5 | ×2 |
|---|---|---|---|---|
| Shape-judged 20%, EMA 39 | 6.75 / 0.815 / 0.182 | 6.91 / 0.869 / 0.172 | 7.05 / 0.907 / 0.171 | 7.19 / 0.957 / 0.164 |
| Shape-judged 15%, EMA 34 | 6.68 / 0.821 / 0.184 | 6.90 / 0.877 / 0.170 | 7.05 / 0.916 / 0.161 | 7.07 / 0.966 / 0.147 |

The ×1 column is the sweep's own render, and its readings differ slightly from the table above.

**Verdict.** These runs share one fixed mask (EX-22's region) and differ only in the training mix: Union hole #1 trains on self-reconstruction alone, and the Shape-judged arms add 15-25% cross samples judged by shape. On both clips, 15% and 20% sit just ahead of Union hole #1, by less than the gap between Union hole's two seeds. So with this mask and this crop, shape-judged cross samples keep the colour and the seam and neither gain nor lose sync beyond seed noise. Self-reconstruction alone stays, as the simpler recipe.

- **Not tested:** cross samples with a larger hole (EX-25) or the stable-point crop (EX-24). Every run of those trains on self-reconstruction alone. Both lower the leak the cross samples were meant to reduce, so there is less left for them to fix, but that is a guess, not a measurement.
- A second seed of 15% or 20% would only narrow the noise, and is not run: the order Oliver set (OVERVIEW) moves on to the crop rework (EX-29) and the full pipeline.

### 2026-12-12: the fair comparison, the union-hole runs ranked alone

The verdict above was read from the leaderboard's pool, which holds EX-25's runs too (another hole). The fair comparison for the training mix holds the hole and the crop fixed: the 15 runs with the union hole and the five-point crop, Union hole #1 and #2 (self-reconstruction alone) and every cross arm of EX-18 and this ticket, ranked by DA-03's rule among themselves. Run list `output/evaluation/da03/runs_union_hole.json`, page `leaderboard_union_hole.html` (gitignored), from `5c0c4bd`.

**On the selection clip** (359 checkpoints), each run's best. Family scores are mean ranks (lower is better); the readings are cross-driven:

| Place | Run, checkpoint | Final | Shape | Motion | Appearance | Leakage | Sync-C | Spread ratio | r with the edited frame | Lip ΔE | Seam ΔE inside |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Shape-judged 15%, EMA 34 | 42.1 | 32.0 | 23.5 | 66.6 | **46.1** | 6.44 | 0.802 | 0.125 | 3.69 | 2.99 |
| 2 | Shape-judged 20%, EMA 39 | 42.9 | 35.0 | 20.6 | 64.0 | 51.9 | 6.45 | 0.803 | 0.129 | 3.65 | 2.92 |
| 8 | Union hole #1, EMA 29 | 48.2 | **26.8** | **15.4** | **54.0** | 96.5 | 6.35 | 0.824 | 0.150 | 3.59 | 2.95 |
| 11 | Shape-judged 25% #1, EMA 24 | 51.2 | 26.9 | 29.1 | 85.2 | 63.4 | 6.55 | 0.813 | 0.133 | 3.61 | 3.12 |
| 35 | Shape-judged 25% #2, EMA 49 | 64.3 | 45.4 | 28.1 | 121.2 | 62.5 | 6.37 | 0.782 | 0.107 | 3.53 | 3.00 |
| 47 | Union hole #2, EMA 29 | 66.5 | 46.0 | 28.7 | 100.8 | 90.3 | 6.32 | 0.797 | 0.156 | 3.74 | 2.96 |
| 64 | Shape-judged 50% #2, EMA 39 | 73.9 | 60.6 | 31.3 | 115.8 | 88.1 | 6.46 | 0.789 | 0.122 | 3.47 | 2.97 |
| 68 | Shape-judged 50% #1, EMA 44 | 74.9 | 61.2 | 49.9 | 81.4 | 107.1 | 6.31 | 0.800 | 0.124 | 3.47 | 2.98 |
| 181 | Cross-share 75%, EMA 64 | 129.9 | 176.7 | 127.1 | 52.4 | 163.3 | 5.88 | 0.737 | 0.145 | 3.48 | 2.91 |
| 203 | Blanked reference 50%, EMA 34 | 143.6 | 173.4 | 120.9 | 65.4 | 214.7 | 5.63 | 0.752 | 0.180 | 3.45 | 2.88 |
| 208 | Shape-judged 75%, `best` | 147.3 | 151.7 | 77.5 | 204.2 | 156.1 | 5.70 | 0.784 | 0.138 | 3.43 | 3.01 |
| 247 | Cross-share 100%, EMA 69 | 166.2 | 196.8 | 209.1 | 255.6 | 3.2 | 1.94 | 0.904 | −0.020 | 4.16 | 3.44 |
| 291 | Cross-share 50%, `ema_best` | 214.5 | 247.3 | 194.6 | 138.6 | 277.5 | 4.95 | 0.674 | 0.262 | 3.63 | 2.92 |
| 297 | Blanked reference 100%, `best_sync` | 219.2 | 301.6 | 236.5 | 282.2 | 56.5 | 0.78 | 0.724 | 0.075 | 3.53 | 5.37 |
| 337 | Cross-share 25%, latest (epoch 37) | 238.6 | 246.4 | 227.4 | 160.0 | 320.5 | 4.32 | 0.665 | 0.485 | 3.53 | 2.89 |

**On the test clip** (22 reports; Union hole #2's own pick, EMA 34, is not scored there yet: DA-04's Trainer-1 job scores it):

| Place | Run, checkpoint | Final | Shape | Motion | Appearance | Leakage |
|---|---|---|---|---|---|---|
| 1 | Shape-judged 20%, EMA 39 | 2.88 | 3.25 | 2.73 | **2.80** | 2.73 |
| 2 | Shape-judged 15%, EMA 34 | 2.99 | **2.65** | 2.36 | 4.40 | **2.53** |
| 3 | Union hole #1, EMA 29 | 3.10 | 3.80 | **1.82** | 3.00 | 3.80 |
| 5 | Union hole #2, epoch 15 (best sync) | 4.52 | 2.45 | 1.55 | 11.20 | 2.87 |
| 6 | Shape-judged 25% #1, EMA 29 | 5.10 | 5.85 | 4.27 | 4.00 | 6.27 |
| 7 | Shape-judged 25% #2, EMA 49 | 5.10 | 6.05 | 3.55 | 6.60 | 4.20 |
| 13 | Shape-judged 50% #1, EMA 44 | 6.82 | 7.45 | 4.18 | 7.20 | 8.47 |
| 20 | Shape-judged 50% #2, EMA 39 | 8.54 | 9.30 | 4.27 | 10.40 | 10.20 |
| 21 | Cross-share 75%, EMA 64 | 10.71 | 15.65 | 10.27 | 2.80 | 14.13 |
| 22 | Shape-judged 75%, EMA 69 | 12.62 | 14.25 | 9.64 | 12.40 | 14.20 |

The raw test-clip readings are in the entry above: Sync-C 6.63-6.77 for the 15-25% arms against Union hole #1's 6.59; r with the edited frame 0.185-0.210 against 0.189.

**What it shows:**
- **By share.** At 15-25%, shape-judged cross samples tie with self-reconstruction alone, and at 15% and 20% they place first on both clips. At 50% they fall back, and at 75% far back. Every other cross recipe (variant 0 at 25-100%, variant 1) is far behind, and at 100% sync collapses (Sync-C 1.94 and 0.78).
- **The trade, by family.** The low-share arms win leakage: every Shape-judged run from 15% to 50% leaks less on the selection clip than either Union hole run (r 0.107-0.133 against 0.150 and 0.156). Union hole #1 wins motion on both clips, and shape and appearance on the selection clip. On the test clip the leak advantage mostly goes (0.185 against 0.189), and shape and appearance split.
- **Sync-C** is a little higher for every Shape-judged run from 15% to 50% on the selection clip (6.31-6.55, against 6.32 and 6.35) and on the test clip, each within noise on its own.
- **The seeds.** Union hole #1 and #2 place 8th and 47th on the selection clip, and Shape-judged 25% #1 and #2 11th and 35th. 15% and 20% ran at one seed each. Their first places are not beyond seed noise, but two neighbouring shares landing first and second, with the leak lower in all six Shape-judged runs at 15-50%, is more than one lucky seed.

**Verdict, corrected.** The training mix is a near-tie, not a loss: a low share of shape-judged cross samples buys a lower leak on the selection clip at a small cost in motion. "Self-reconstruction alone stays" was a tie-break toward the simpler recipe, not a result. EX-24's crop and EX-25's holes lower the leak further than this does (test clip 0.099-0.168, against 0.185-0.189), and whether the two add up is untested. Proposed to Oliver: run the combined model (the adopted crop and hole) twice, with self-reconstruction alone and with Shape-judged 15%, so the interaction is measured before the recipe is locked in for EX-29.

### 2026-12-12: is self-reconstruction alone the same recipe at 0%? Checked

Oliver asked whether Union hole #1 is the 0% point of the Shape-judged runs, so that nothing but the cross share differs.

- **The settings.** The resolved configs in the logs of Union hole #1 (`ex22-stage1-fixed`) and Shape-judged 15% (`ex19-v2-p015-s42`) differ only in `strategy` (`self_recon` against `mixed`) and the three cross options (`cross_fraction`, `cross_reference: blanked`, `cross_targets: shape`). Both runs use the same config file (`l40s`): 100 epochs, batch 16, learning rate 1e-4 cosine, EMA 0.999, reference corruption sigma 15 at p 0.8, seed 42. They have the same hole (`fixed`, 28.2% of the crop, the same region file on Trainer-2), the same character and the same host (Trainer-2). Shape-judged 20% trained on Trainer-3, from the same character's frames.
- **The training code.** Union hole #1 trained from `46e3c31`, Shape-judged 15% from `297927e`: 69 commits, about 1,000 lines in training, models and data. None of them changes a self-reconstruction batch:
  - `SelfReconStrategy` is identical apart from an added `shape_judge=None` argument it does not use;
  - `losses.py` only gains the shape loss, as a separate method;
  - the lips encoder's forward is split into helpers with the same operations;
  - the EMA update is unchanged with EMA on (both runs);
  - the dataset's changes are renames (`kind` to `name`).
  The `mixed` strategy trains its self batches with the same `SelfReconStrategy`.
- **The scoring code.** Union hole #1 was scored at `315afff`, Shape-judged 15% and 20% at `598f133`. The changes to the metrics and the scorer between them are refactors with the same computations. `similarity_transform` moved to `utils/geometry.py` line for line. The rest are a new face-scale record and new modules the scores do not read.
- **What does differ:** at 15%, 15% of the steps are cross batches, so the self batches are 85% of the steps. The cross samples draw a second frame, so the random stream differs, as a different seed's would. `mixed` validates both kinds of batch, which changes which epoch `best.pt` and `ema_best` hold; the every-5th-epoch EMA files, where every pick above came from, are not affected.
- **"0% shape-judged" is Union hole #1's recipe.** Shape targets apply only to cross batches, and the config refuses `cross_targets: shape` at a cross share of 0 for that reason (`base.yaml`).

So the comparison is like for like, and seed noise is what it leaves open: Union hole #1 and #2 place 8th and 47th among the union-hole runs, and 15% and 20% ran at one seed each.

**Proposed to settle it:** the combined model (stable-point crops, Rectangle hole) at self-reconstruction alone and at Shape-judged 15%, two seeds each, from one commit on Trainer-3. Seed 42 of both tonight on the two free GPUs, seed 43 of both when the EX-25 seeds free theirs (about 07:30 UTC on 2026-12-13). The decision rule, set before the runs: 15% is adopted if both its seeds place above both self-only seeds by DA-03's rule on the selection clip, and the test clip does not reverse it; otherwise self-reconstruction alone stays, the simpler recipe. With two runs each, both above both happens by chance one time in six.

### 2026-12-12: the training mix on the combined model: started

**Oliver agreed to settle it with these runs** ("I would rather settle the question and do the appropriate runs"). The plan and the decision rule are those proposed above.

**The combined model** is Stable rectangle, the base for later runs if it outperforms. It uses:
- [EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md)'s stable-point crops, `obama_bench_*_stable`;
- [EX-25](../EX-25-a-larger-hole/README.md)'s Rectangle hole, `fixed_rectangle_raised16`, refitted on those crops (rows 127-255, columns 32-223, 37.79%).

The data job is in EX-25.

**The four runs** are all on Trainer-3, all from `188b03b`, the `l40s` config, 100 epochs, the EMA of every 5th epoch kept.

| Name | Run | Mix | Seed | Status |
|---|---|---|---|---|
| Stable rectangle #1 | `combined-rect-stable-s42` | self-reconstruction alone | 42 | Finished 07:22 UTC; scored and picked (below) |
| Stable rectangle, Shape-judged 15% #1 | `combined-rect-stable-sj15-s42` | 15% cross, reference blanked, shape targets | 42 | Finished 08:25 UTC; scored and picked (below) |
| Stable rectangle #2 | `combined-rect-stable-s43` | self-reconstruction alone | 43 | Finished 17:41 UTC; scored, picked and reported on the test clip (below). Non-EMA latest weights deleted |
| Stable rectangle, Shape-judged 15% #2 | `combined-rect-stable-sj15-s43` | as #1 | 43 | Finished 17:55 UTC; scored, picked and reported on the test clip (below). Non-EMA latest weights deleted |

```
python -m scripts.deployment.ec2 train trainer-3 --run combined-rect-stable-s42 -- --config l40s run.character=obama_bench_train_stable training.editor_mask=fixed_rectangle_raised16 "training.sync_val_clip={data}/characters/obama_bench_test_stable" training.keep_ema_every_n_epochs=5
python -m scripts.deployment.ec2 train trainer-3 --run combined-rect-stable-sj15-s42 -- <the same> training.strategy=mixed training.cross_fraction=0.15 training.cross_reference=blanked training.cross_targets=shape
```

Seed 43 adds `run.seed=43`. It starts 15 minutes after its EX-25 run ends, so that the EX-25 scoring chained there takes its GPU first. Until a GPU is free, it retries every 10 minutes.

Each run's scoring is chained after it, from `188b03b`: DA-03 on the stable-point selection clip (`obama_bench_select_stable`), references from `obama_bench_train_stable`. The test clip follows for the checkpoints picked. Seed 42's scorings start about 08:00-09:00 UTC on 2026-12-13, and the four runs are scored by about 21:00 UTC. The two logs read `Editor mask: fixed_rectangle_raised16 (37.8% of the 256x256 crop)`.

### 2026-12-13: Stable rectangle #1 scored: the two gains add up

**The run.** `combined-rect-stable-s42` on Trainer-3, from `188b03b`, 2026-12-12 21:11 to 2026-12-13 07:22 UTC, 100 epochs, exit code 0. Log: `output/ec2/trainer-3/combined-rect-stable-s42/` (gitignored); the checkpoints stay on Trainer-3, the non-EMA latest weights deleted.

**Scoring.** Job `da03-score-t3-combined-s42` on Trainer-3, from `188b03b`, 07:24 to 09:39 UTC: the 26 kept checkpoints on `obama_bench_select_stable` with the pool of `obama_bench_train_stable`. The epoch-4 EMA model is left out (lip ΔE 13.6). Reports: `output/evaluation/da03/scores_combined-rect-stable-s42{,-no4}.json` (gitignored). Like EX-24's runs it is scored on the stable-point crops, so it stays off the pooled leaderboard; it is ranked with the two Aligned on stable points runs, which are scored on the same images.

**DA-03's rule** (with `obama_bench_select`'s thresholds, `--thresholds-for obama_bench_select_stable`, as for EX-24):
- **Alone,** its pick is EMA epoch 29 (3.28), then `ema_best` (3.38) and EMA epoch 34 (3.42). Pick: `output/evaluation/da03/pick_combined-s42.md`.
- **Pooled with Aligned on stable points #1 and #2** (75 checkpoints): Stable rectangle #1 takes the first 14 places. First is its EMA epoch 39 (6.80), then EMA 49 and 54. The best Aligned on stable points checkpoint is 15th (#2's EMA 29, 14.17). Pick: `output/evaluation/da03/pick_stable_pool3.md`.

**The readings,** cross-driven on each run's own selection clip unless marked self. Aligned on stable points differs from Stable rectangle in the hole alone, and Rectangle hole (EX-25, on the five-point crops) in the crop alone:

| Reading | Rectangle hole, EMA 39 (five-point crops) | Aligned on stable points, EMA best | Aligned on stable points #2, EMA 29 | Stable rectangle #1, EMA 39 | Stable rectangle #1, EMA 29 |
|---|---|---|---|---|---|
| The clip's real frames, Sync-C (no model) | 7.95 | 8.04 | 8.04 | 8.04 | 8.04 |
| Sync-C / Sync-D | 6.68 / 8.56 | 7.01 / 8.35 | 7.02 / 8.39 | **7.13 / 8.29** | **7.17 / 8.24** |
| Opening r with the driver | 0.855 | 0.869 | 0.869 | 0.876 | **0.877** |
| Spread ratio | 0.822 | **0.906** | **0.904** | 0.879 | 0.876 |
| Opening r with the edited frame, FAN / MediaPipe (the leak) | 0.101 / 0.065 | 0.035 / 0.077 | 0.034 / 0.065 | **0.023 / 0.039** | **0.022 / 0.035** |
| Blendshapes' mean r with the edited frame | 0.038 | 0.085 | 0.079 | **0.013** | **0.011** |
| Closures made, of the driver's (MediaPipe) | 0.85 | 0.80 | 0.83 | **0.90** | **0.91** |
| Area ratio | 0.979 | 0.997 | 0.997 | 0.989 | 0.988 |
| Teeth ratio | 0.626 | 0.626 | 0.640 | 0.651 | 0.673 |
| Lip ΔE | 3.74 | 3.79 | **3.64** | 3.95 | 3.85 |
| Seam ΔE inside / outside, at each run's own edge | 3.01 / 1.46 | 3.08 / 1.69 | 2.98 / 1.61 | 3.09 / 1.61 | 3.12 / 1.67 |
| Self PSNR / PSNR in the mouth box / LPIPS (the five-point crops are other images) | 29.91 / 27.06 / 0.0582 | 30.76 / 27.27 / 0.0493 | 30.82 / 27.44 / 0.0491 | 30.20 / 27.12 / 0.0580 | 30.16 / 27.04 / 0.0590 |

- **The gains add up on sync and the leak.** Cross Sync-C is 7.13-7.17, above both parts (7.01-7.02 and 6.68). The leak falls below both on every reader: FAN 0.022 against 0.034 and 0.101, MediaPipe 0.035-0.039 against 0.065-0.077, the blendshapes 0.011-0.013 against 0.079-0.085 and 0.038. The mouth closes more often than with either (0.90-0.91 of the driver's closures).
- **The range gives a little back:** spread ratio 0.876-0.879 against the stable-point crops' 0.904-0.906, still above Rectangle hole's 0.822.
- **The cost is the larger hole's, as on the five-point crops:** LPIPS 0.058-0.059 against 0.049, self PSNR 0.6 dB lower; lip ΔE 0.1-0.3 higher than the stable-point runs'.
- **Footage from other days is not covered.** On DA-04's held-out clips, cut on the five points, Rectangle hole is 5th and 8th of 8 on two of the three ([DA-04](../../../data/tickets/DA-04-held-out-addresses-as-test-clips/README.md), 2026-12-13). Those clips are not prepared on the stable points, so Stable rectangle cannot be scored on them yet.

**Next.** Stable rectangle, Shape-judged 15% #1's scoring, then the two seed-43 runs (trained by about 17:40, scored by about 21:00). The mix is then decided by the rule above. The test clip follows for each run's pick.

### 2026-12-13: Stable rectangle, Shape-judged 15% #1 scored: first on every count

**The run.** `combined-rect-stable-sj15-s42` on Trainer-3, from `188b03b`, 2026-12-12 21:11 to 2026-12-13 08:25 UTC, 100 epochs, exit code 0. Log: `output/ec2/trainer-3/combined-rect-stable-sj15-s42/` (gitignored); the checkpoints stay on Trainer-3, and no non-EMA latest weights are left.

**Scoring.** Job `da03-score-t3-combined-sj15-s42` on Trainer-3, from `188b03b`, 08:28 to 10:42 UTC: the 26 kept checkpoints on `obama_bench_select_stable` with the pool of `obama_bench_train_stable`. The epoch-4 EMA model is left out (lip ΔE 13.9). Reports: `output/evaluation/da03/scores_combined-rect-stable-sj15-s42{,-no4}.json` (gitignored).

**DA-03's rule,** with `obama_bench_select`'s thresholds (`--thresholds-for obama_bench_select_stable`):
- **Alone,** its pick is EMA epoch 49 (3.35), then EMA 59 and 64 (3.88). Pick: `output/evaluation/da03/pick_combined-sj15-s42.md`.
- **With Stable rectangle #1 alone** (50 checkpoints, the two mixes on seed 42): its checkpoints take the first 12 places. First is its EMA epoch 49 (5.46), then EMA 39 (6.01) and 64 (6.12). Stable rectangle #1's best is 13th (EMA 24, 8.84). Pick: `output/evaluation/da03/pick_combined_mix_s42.md`.
- **Pooled with Stable rectangle #1 and Aligned on stable points #1 and #2** (100 checkpoints): its checkpoints take the first 10 places, EMA epoch 49 first (8.18). Stable rectangle #1's best is 11th (EMA 39, 12.88), Aligned on stable points' 39th. Pick: `output/evaluation/da03/pick_stable_pool4.md`.
- In the pool of 100, under the rule's other readings (mid-rank, plain ranks, ties dropped, EX-21's motion), the first three are always this run's checkpoints.

**The readings,** cross-driven on the stable-point selection clip unless marked self. The two runs differ in the training mix alone:

| Reading | Stable rectangle #1, EMA 29 | Stable rectangle #1, EMA 39 | Shape-judged 15% #1, EMA 29 | Shape-judged 15% #1, EMA 39 | Shape-judged 15% #1, EMA 49 (pick) |
|---|---|---|---|---|---|
| Sync-C / Sync-D (real frames: 8.04) | 7.17 / 8.24 | 7.13 / 8.29 | 7.27 / 8.20 | **7.31 / 8.14** | 7.27 / 8.15 |
| Opening r with the driver | 0.877 | 0.876 | **0.891** | 0.889 | 0.888 |
| Spread ratio | 0.876 | 0.879 | 0.908 | **0.913** | 0.900 |
| Opening r with the edited frame, FAN / MediaPipe (the leak) | 0.022 / 0.035 | 0.023 / 0.039 | **0.004 / 0.023** | 0.009 / 0.028 | 0.021 / 0.026 |
| Blendshapes' mean r with the edited frame | 0.011 | 0.013 | **0.005** | 0.006 | 0.007 |
| Closures made, of the driver's (MediaPipe) | 0.91 | 0.90 | 0.91 | 0.91 | 0.89 |
| Area ratio | 0.988 | 0.989 | 0.987 | 0.985 | 0.983 |
| Teeth ratio | 0.673 | 0.651 | 0.671 | 0.637 | 0.644 |
| Lip ΔE | **3.85** | 3.95 | 3.88 | 3.91 | 3.94 |
| Seam ΔE inside / outside | 3.12 / 1.67 | 3.09 / 1.61 | 3.08 / 1.58 | 3.03 / 1.53 | **3.04 / 1.51** |
| Self PSNR / PSNR in the mouth box / LPIPS | 30.16 / 27.04 / 0.0590 | 30.20 / 27.12 / 0.0580 | 30.18 / 27.01 / 0.0583 | **30.30 / 27.17** / 0.0574 | 30.27 / 27.18 / **0.0569** |

- **The mix gives back the range the larger hole took.** Spread ratio 0.90-0.91, against 0.88 with self-reconstruction alone and 0.90-0.91 for the stable-point crops with the union hole (above). Sync-C rises again, to 7.27-7.31, and the opening follows the driver more closely (r 0.888-0.891 against 0.876-0.877).
- **The leak stays as low or lower:** FAN 0.004-0.021, MediaPipe 0.023-0.028, the blendshapes 0.005-0.007.
- **It costs nothing measurable:** closures 0.89-0.91, lip ΔE within 0.1, the seam and the image metrics level or slightly better.
- **Its pick is later.** Its own pick is EMA epoch 49; self-reconstruction alone picked EMA 29. Its EMA 29 already reads as well on the mouth, and EMA 39-64 rank close together.
- **One seed.** The rule needs both: 15% is adopted only if both its seeds place above both self-only seeds on the selection clip, and the test clip does not reverse it. Seed 43 of both mixes is scored tonight.

**The test clip.** Jobs `combined-follow-s42` (Stable rectangle #1, EMA 29 and 39) and `combined-follow-sj15-s42` (this run, EMA 49 and 29) on Trainer-3, from `188b03b`, queued for the next free GPU at 10:55 UTC: each pick on `obama_bench_test_stable` with renders, every kept EMA checkpoint through the sync check with both references, and the gain test on the first.

### 2026-12-13: both seed-42 picks on the test clip

**The jobs,** on Trainer-3, from `188b03b`: `combined-follow-s42` (Stable rectangle #1, EMA 29 and 39), 11:21 to 11:53 UTC, and `combined-follow-sj15-s42` (Stable rectangle, Shape-judged 15% #1, EMA 49 and 29), 11:54 to 12:27 UTC. Outputs: `output/ec2/trainer-3/combined-follow{,-sj15}-s42/output/` (gitignored), each with the two test-clip reports and their renders, the gain sweep on the first and `sync_check.json`.

**All 698 frames, cross-driven unless marked self,** each model on its own crops of `Obama_test.mp4`'s frames: `obama_bench_test` for Union hole #1 and Rectangle hole, `obama_bench_test_stable` for the rest. EX-22's seed noise: Sync-C 0.27, spread ratio 0.031, r with the edited frame 0.005-0.007.

| Reading | Union hole #1, EMA 29 | Rectangle hole, EMA 39 | Aligned on stable points, EMA best | Stable rectangle #1, EMA 29 | Stable rectangle #1, EMA 39 | Shape-judged 15% #1, EMA 49 (pick) | Shape-judged 15% #1, EMA 29 |
|---|---|---|---|---|---|---|---|
| The clip's real frames, Sync-C (no model) | 8.39 | 8.38 | 8.28 | 8.28 | 8.29 | 8.28 | 8.28 |
| Sync-C / Sync-D | 6.59 / 8.48 | 7.08 / 8.06 | 7.41 / 7.69 | 7.46 / 7.76 | 7.39 / 7.81 | **7.58 / 7.62** | **7.54 / 7.66** |
| Spread ratio, FAN / MediaPipe | 0.830 / 0.874 | 0.866 / 0.868 | 0.942 / 0.902 | 0.923 / 0.925 | 0.923 / 0.915 | **0.954 / 0.945** | **0.963 / 0.947** |
| Opening r with the driver | 0.886 | 0.892 | 0.910 | **0.920** | 0.913 | 0.911 | 0.914 |
| Opening r with the edited frame, FAN / MediaPipe (the leak) | 0.189 / 0.222 | 0.168 / 0.168 | 0.099 / 0.183 | 0.089 / 0.127 | 0.076 / 0.134 | **0.075 / 0.117** | **0.072 / 0.117** |
| Blendshapes' mean r with the edited frame | 0.190 | 0.073 | 0.104 | 0.019 | 0.028 | 0.021 | **0.016** |
| Closures made, of the driver's (MediaPipe) | 0.76 | 0.73 | 0.61 | 0.70 | 0.70 | **0.80** | 0.77 |
| Area ratio | 0.965 | 0.962 | 0.966 | 0.970 | 0.962 | 0.955 | 0.951 |
| Lip ΔE | **1.56** | 1.62 | 1.57 | 1.71 | 1.67 | 1.66 | 1.71 |
| Teeth ratio | 0.721 | 0.748 | 0.820 | 0.860 | 0.841 | 0.834 | 0.851 |
| Seam ΔE inside / outside, at each run's own edge | 1.24 / 0.85 | 0.88 / 0.94 | 1.14 / 0.82 | 0.91 / 0.90 | 0.86 / 0.85 | **0.84 / 0.78** | 0.91 / 0.84 |
| Self PSNR / PSNR in the mouth box / LPIPS (the five-point crops are other images) | 32.53 / 31.02 / 0.0288 | 32.45 / 30.75 / 0.0327 | 32.78 / 30.90 / 0.0294 | 32.63 / 30.71 / 0.0333 | 32.71 / 30.71 / 0.0328 | **32.82 / 30.84** / 0.0322 | 32.72 / 30.76 / 0.0327 |

- **The selection clip's picture repeats.** Stable rectangle #1 beats both its parts on sync and the leak: cross Sync-C 7.39-7.46 against 7.41 and 7.08, the MediaPipe leak 0.127-0.134 against 0.168-0.183, the blendshapes' 0.019-0.028 against 0.073-0.104. Its lip colour is a little further off (lip ΔE 1.67-1.71 against 1.57-1.62).
- **The 15% mix reads better again, by about seed noise:** Sync-C 7.54-7.58 against 7.39-7.46 (0.08-0.19 higher, noise 0.27), the spread ratio 0.954-0.963 against 0.923 (0.03-0.04, noise 0.031), the leak a little lower on every reader, and more closures (0.77-0.80 against 0.70). Lip colour, seam and image metrics are level or a little better.
- **So the test clip does not reverse the selection clip** on seed 42, the rule's second condition. The mix is decided when seed 43 of both mixes is scored.
- These are the highest cross Sync-C and the lowest MediaPipe and blendshape leaks of any model on this clip.

**The gain sweep** (z_lips; Sync-C / spread ratio / r with the edited frame):

| z_lips gain | ×1 | ×1.25 | ×1.5 | ×2 |
|---|---|---|---|---|
| Aligned on stable points, EMA best | 7.31 / 0.928 / 0.097 | 7.41 / 1.000 / 0.083 | 7.48 / 1.051 / 0.073 | 7.52 / 1.122 / 0.065 |
| Rectangle hole, EMA 39 | 7.05 / 0.847 / 0.152 | 7.32 / 0.908 / 0.136 | 7.44 / 0.959 / 0.129 | 7.55 / 1.031 / 0.105 |
| Stable rectangle #1, EMA 29 | 7.47 / 0.913 / 0.087 | 7.62 / 0.995 / 0.066 | 7.57 / 1.043 / 0.061 | 7.59 / 1.126 / 0.051 |
| Shape-judged 15% #1, EMA 49 | **7.64 / 0.944 / 0.081** | 7.74 / 1.011 / 0.063 | 7.76 / 1.050 / 0.054 | 7.73 / 1.118 / 0.041 |

- **The best gain moves further toward 1,** the gain test's sign of a fix that works (EX-09). Stable rectangle #1 peaks at ×1.25 (+0.15 Sync-C), and the 15% mix gains 0.12 at most. Rectangle hole gained 0.50 and Union hole #1 0.57.

### 2026-12-13: Oliver adopts the 15% mix

Oliver (2026-12-13), on the seed-42 test-clip reports: "We keep seeing it as a trend, its always ahead. I think its just better."

- **Adopted:** the combined model trains with 15% shape-judged cross samples beside self-reconstruction. With the stable-point crops and the Rectangle hole it is the default and the baseline from here (Oliver, 2026-12-13).
- **The evidence it rests on:** on seed 42, 15% leads on the selection clip (the first 12 places) and on the test clip (Sync-C 7.54-7.58 against 7.39-7.46, spread ratio 0.954-0.963 against 0.923); on the union hole, 15% and 20% placed first among those runs on both clips.
- **The rule set before the runs** asked for both seeds. Seed 43 of both mixes is scored tonight and checks the adoption. If both seed-43 runs place the other way, that goes to Oliver.

### 2026-12-14: seed 43 scored: the rule's first condition holds

**Scoring.** Jobs `da03-score-t3-combined-s43` (Stable rectangle #2, 2026-12-13 17:41 to 19:58 UTC) and `da03-score-t3-combined-sj15-s43` (Stable rectangle, Shape-judged 15% #2, 17:55 to 20:11 UTC) on Trainer-3, from `188b03b`, as seed 42's: the 26 kept checkpoints of each on `obama_bench_select_stable` with the pool of `obama_bench_train_stable`. The epoch-4 EMA models are left out (lip ΔE 13.6 and 14.3). Reports: `output/evaluation/da03/scores_combined-rect-stable{,-sj15}-s43{,-no4}.json` (gitignored). Neither run holds two checkpoints with the same weights.

**DA-03's rule, the four runs together** (100 checkpoints, `obama_bench_select`'s thresholds, `--thresholds-for obama_bench_select_stable`). Pick: `output/evaluation/da03/pick_combined_mix_4.md`.

| Run | Best place | Its best checkpoint (final score) |
|---|---|---|
| Stable rectangle, Shape-judged 15% #1 | 1st | EMA epoch 49 (11.94) |
| Stable rectangle, Shape-judged 15% #2 | 3rd | EMA epoch 49 (12.95) |
| Stable rectangle #2 | 9th | EMA epoch 44 (14.77) |
| Stable rectangle #1 | 30th | EMA epoch 24 (18.80) |

- **Both 15% seeds place above both self-only seeds,** the rule's first condition. The first eight places hold six checkpoints of 15% #1 and two of 15% #2.
- **Under the rule's other readings** (mid-rank, plain ranks, ties dropped, EX-21's motion) the first five are always 15% checkpoints, of both seeds.

**The readings,** cross-driven on the stable-point selection clip (real frames: Sync-C 8.04):

| Reading | Stable rectangle #1, EMA 29 | Shape-judged 15% #1, EMA 49 | Stable rectangle #2, EMA 44 | Stable rectangle #2, EMA 29 | Shape-judged 15% #2, EMA 49 | Shape-judged 15% #2, EMA 29 |
|---|---|---|---|---|---|---|
| Sync-C / Sync-D | 7.17 / 8.24 | 7.27 / 8.15 | 7.21 / 8.17 | 7.29 / 8.17 | 7.27 / **8.12** | **7.32** / 8.15 |
| Opening r with the driver | 0.877 | 0.888 | 0.877 | 0.880 | 0.890 | **0.892** |
| Spread ratio | 0.876 | 0.900 | 0.887 | **0.901** | 0.891 | 0.889 |
| Opening r with the edited frame, FAN / MediaPipe (the leak) | 0.022 / 0.035 | 0.021 / 0.026 | 0.016 / 0.024 | 0.019 / 0.026 | **0.004** / 0.011 | 0.006 / **0.009** |
| Blendshapes' mean r with the edited frame | 0.011 | 0.007 | 0.009 | 0.007 | **0.000** | −0.003 |
| Closures made, of the driver's (MediaPipe) | 0.91 | 0.89 | 0.91 | 0.92 | 0.93 | **0.94** |
| Teeth ratio | **0.673** | 0.644 | 0.657 | 0.671 | 0.621 | 0.635 |
| Lip ΔE | **3.85** | 3.94 | 4.01 | 3.96 | 4.05 | 3.90 |
| Seam ΔE inside / outside | 3.12 / 1.67 | **3.04 / 1.51** | 3.13 / 1.58 | 3.14 / 1.63 | 3.09 / 1.51 | 3.12 / 1.56 |
| Self PSNR / LPIPS | 30.16 / 0.0590 | **30.27 / 0.0569** | 30.16 / 0.0575 | 30.18 / 0.0585 | 30.20 / 0.0570 | 30.17 / 0.0584 |

- **On seed 43 the mix wins on the leak and on following the driver,** not on the range. The leak falls to a quarter on FAN (0.004-0.006 against 0.016-0.019) and to less than half on MediaPipe; the opening follows the driver a little more closely (r 0.890-0.892 against 0.877-0.880), and the mouth closes a little more often. The spread ratio is level (0.889-0.891 against 0.887-0.901), where on seed 42 the mix had given back 0.02-0.03 of it.
- **Self-reconstruction alone varies more between seeds than the mix:** Stable rectangle #2 reads Sync-C 7.21-7.29 and spread ratio 0.89-0.90, above #1's 7.13-7.17 and 0.88. The two 15% seeds read alike (Sync-C 7.27 and 7.27-7.32).
- **The cost,** as on seed 42, is small: the teeth ratio 0.02-0.05 lower, lip ΔE level.

**The test clip,** the rule's second condition: jobs `combined-follow-s43` (Stable rectangle #2, EMA 44 and 29) and `combined-follow-sj15-s43` (Shape-judged 15% #2, EMA 49 and 29) on Trainer-3, from `188b03b` as seed 42's, since 14:17 UTC: each pick on `obama_bench_test_stable` with renders, every kept EMA checkpoint through the sync check with both references, and the gain test on the first.

### 2026-12-14: seed 43 on the test clip: the rule is met

**The jobs,** on Trainer-3, from `188b03b`: `combined-follow-s43` (Stable rectangle #2, EMA 44 and 29) and `combined-follow-sj15-s43` (Shape-judged 15% #2, EMA 49 and 29), 14:17 to about 14:50 UTC. Outputs: `output/ec2/trainer-3/combined-follow{,-sj15}-s43/output/` (gitignored).

**All 698 frames of `obama_bench_test_stable`, cross-driven unless marked self** (real frames: Sync-C 8.28). EX-22's seed noise: Sync-C 0.27, spread ratio 0.031, r with the edited frame 0.005-0.007.

| Reading | Stable rectangle #1, EMA 29 | Shape-judged 15% #1, EMA 49 | Stable rectangle #2, EMA 44 | Stable rectangle #2, EMA 29 | Shape-judged 15% #2, EMA 49 | Shape-judged 15% #2, EMA 29 |
|---|---|---|---|---|---|---|
| Sync-C / Sync-D | 7.46 / 7.76 | **7.58 / 7.62** | 7.51 / 7.72 | 7.45 / 7.76 | 7.54 / **7.60** | **7.56** / 7.67 |
| Spread ratio, FAN / MediaPipe | 0.923 / 0.925 | **0.954 / 0.945** | 0.921 / 0.932 | 0.927 / 0.921 | 0.944 / 0.923 | **0.947** / 0.926 |
| Opening r with the driver | **0.920** | 0.911 | 0.914 | 0.911 | 0.913 | 0.913 |
| Opening r with the edited frame, FAN / MediaPipe (the leak) | 0.089 / 0.127 | **0.075 / 0.117** | **0.078** / 0.132 | 0.085 / 0.131 | 0.080 / 0.132 | 0.079 / **0.116** |
| Blendshapes' mean r with the edited frame | 0.019 | 0.021 | 0.025 | 0.021 | 0.027 | **0.013** |
| Closures made, of the driver's (MediaPipe) | 0.70 | 0.80 | **0.83** | 0.76 | 0.77 | 0.80 |
| Lip ΔE | 1.71 | 1.66 | 1.62 | **1.60** | 1.65 | 1.66 |
| Teeth ratio | 0.860 | 0.834 | 0.865 | **0.876** | 0.822 | 0.857 |
| Seam ΔE inside / outside | 0.91 / 0.90 | 0.84 / **0.78** | 0.86 / 0.84 | 0.92 / 0.88 | **0.75 / 0.78** | 0.81 / 0.84 |
| Self PSNR / PSNR in the mouth box / LPIPS | 32.63 / 30.71 / 0.0333 | **32.82 / 30.84** / 0.0322 | 32.71 / 30.66 / 0.0325 | 32.71 / 30.69 / 0.0329 | 32.74 / 30.81 / 0.0323 | 32.66 / 30.72 / 0.0330 |

- **The test clip does not reverse the selection clip on seed 43.** Against Stable rectangle #2, the 15% mix reads Sync-C 7.54-7.56 against 7.45-7.51 and FAN's spread ratio 0.944-0.947 against 0.921-0.927, both within seed noise. The leak, closures, lip colour and image metrics are level, and its seam is a little lower (inside 0.75-0.81 against 0.86-0.92).
- **Stable rectangle #2 is closer to the mix than #1 was,** as on the selection clip: self-reconstruction alone varies more between seeds.

**The gain sweep** (z_lips; cross Sync-C / spread ratio / r with the edited frame):

| z_lips gain | ×1 | ×1.25 | ×1.5 | ×2 |
|---|---|---|---|---|
| Stable rectangle #2, EMA 44 | 7.49 / 0.911 / 0.075 | **7.62** / 0.997 / 0.066 | **7.62** / 1.051 / 0.063 | 7.55 / 1.125 / 0.052 |
| Shape-judged 15% #2, EMA 49 | 7.58 / 0.939 / 0.086 | 7.62 / 1.008 / 0.071 | **7.64** / 1.060 / 0.061 | 7.61 / 1.123 / 0.050 |

- The mix gains 0.06 at most, self-reconstruction alone 0.13, as on seed 42 (0.12 against 0.15): the mix leaves less for a gain to fix.

**The rule set before the runs is met:** both 15% seeds place above both self-only seeds on the selection clip (1st and 3rd against 9th and 30th of 100), and the test clip does not reverse it on either seed. Oliver's adoption of the 15% mix (2026-12-13) stands on both seeds. Self-reconstruction alone on the combined model is a ruled-out arm; its runs' checkpoints stay for now, the disks having been grown (DP-01, 2026-12-14).
