# EX-18: Self-reconstruction, cross-reconstruction and alternating, compared

| | |
|---|---|
| **Type** | Experiment (the existing strategies compared once their bugs are fixed; no new strategy) |
| **Category** | Training recipe |
| **Source** | README (cross-reconstruction and alternating are this repo's improvements); [AUDIT.md](../../../research/AUDIT.md) §3 E3 and §4 C3 |
| **Depends on** | [BUG-06](../../../bugs/tickets/BUG-06-the-alternating-strategy-ignores-its-config/README.md) (each strategy must do what it says before it is compared), [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md), [EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md) (the editor mask, which is the cross sample's mouth region) |
| **Related** | [EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md) (the targets of a cross sample, tested on their own), [EX-10](../EX-10-the-reference-must-not-supply-the-mouth/README.md) (the same worry, the reference's mouth, handled another way), [D1](../../../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse) |
| **Estimate** | 1 day, plus a Stage 1 run per strategy |
| **Status** | Seed 42 done (2026-12-10): no share of this cross sample beats self-reconstruction alone; the 0.75 arm comes closest, the 1 arm copies the reference's mouth (r 0.90 with it, measured). DA-03's rule agrees (2026-12-11): every arm places 105th or lower of 284 checkpoints, arm 0 1st and 15th. Seed 43's arms are on hold until [EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md) says whether the cross sample can be fixed |

## Motivation

The paper trains Stage 1 by self-reconstruction only. This repo added cross-reconstruction (z_lips from frame A painted onto frame B, the mouth judged against A and the rest against B) and an alternating strategy, to stop a single-character editor from copying the reference's mouth (README). They are deliberate improvements and stay available unless shown worse ([D1](../../../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)). They have never been compared fairly: the alternating strategy ignores its own config ([BUG-06](../../../bugs/tickets/BUG-06-the-alternating-strategy-ignores-its-config/README.md)). How a cross sample is judged, the whole image against frame B, is a separate question with its own experiment ([EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md)); this one runs the cross strategy with the incumbent loss, or with EX-19's winner if that is done first.

**Example.** The default config (`base.yaml`) trains with `self_recon`; `exp_c` trained with the others. If the first attempt's muted mouth came from the `exp_c` runs, it may have been that bug or the cross sample's targets (EX-19), not the strategies themselves.

## What to try

Three Stage 1 runs on the same data, steps and seed, with the bugs fixed: self-reconstruction only, cross-reconstruction, alternating. Since 2026-12-08 these are three points of one sweep over the share of cross-reconstruction batches (below): `create_strategy` accepts `self_recon`, `mixed` and `alternating`, and cross-reconstruction only is `mixed` with `training.cross_fraction=1`. For the self-reconstruction arm, the literature's default form is a reference that cannot supply the mouth plus a shape term ([COHESION.md](../../../research/COHESION.md) §1.3, with EX-10 and EX-11).

## How to measure

EX-01's mouth-opening ratio, Sync-C and seam ΔE; EX-10's reference-shortcut measure (the reason cross-reconstruction exists).

## Out of scope

- New strategies. The mixed strategy below is not one: its batches are the existing self- and cross-reconstruction ones, in other proportions.

## Done when

- [ ] The arms of the sweep (cross fraction 0 to 1, below) against each other on the metrics above.
- [ ] The outcome recorded here. A strategy is removed only if it is shown worse on these metrics.

## Progress

### 2026-12-08: from self-reconstruction only to cross-reconstruction only

**Oliver's direction (2026-12-08):** sample the range from self-reconstruction only to cross-reconstruction only, rather than the three strategies alone, with runs in parallel on more hosts.

**Hosts and arms (Oliver's decision, 2026-12-08):**

- Both trainers become g6e.12xlarge (4× L40S, 48 vCPUs each; `ec2 set-type` while stopped). That gives 8 L40S GPUs, and the account's G/VT quota of 96 vCPUs is then fully used.
- The sweep is 8 runs at once, one per GPU, 4 per host: cross fractions 0.25, 0.5, 0.75 and 1, at seeds 42 and 43.
- Arm 0 (self-reconstruction only) reuses EX-22's two runs, which train exactly as cross fraction 0 does (below).
- The arms are compared at the same epochs through the EMA models kept every 5 epochs. Each arm's `*_best.pt` is reported too, with a note that arm 0's is picked by the self-reconstruction validation only.
- If a trainer cannot start as g6e.12xlarge (capacity in us-east-1b is scarce, [DP-03](../../../deployment/tickets/DP-03-a-better-gpu-for-the-money/README.md)), it goes back to g6e.2xlarge, and the arms run in two rounds.
- Cost: about $10.5/h per host (a third-party price, not checked), about $250 for the night.
- The sweep starts after EX-22's outcome, which sets the editor mask.

**The design.**

| | |
|---|---|
| Arms | Cross fraction p = 0, 0.25, 0.5, 0.75 and 1: the share of training batches that are cross-reconstruction (`training.strategy=mixed training.cross_fraction=p`; arm 0 is EX-22's `self_recon` runs, below). 0.5 is the alternating strategy, 1 is cross-reconstruction only |
| Seeds | 42 and 43 |
| Editor mask | EX-22's, whichever wins. A cross sample zeroes the reference's editor mask and judges the mouth inside it against the frame z_lips comes from, so the editor mask is the cross strategy's mouth region: the sweep waits for EX-22's outcome |
| Recipe | EX-02's otherwise: `--config l40s` (100 epochs at batch 16, learning rate 1e-4 cosine, validation every epoch), the sync validation on `obama_bench_test`, `training.keep_ema_every_n_epochs=5` |
| Measured | EX-01 on the held-out clip, cross- and self-driven, and EX-10's reference-shortcut measure, as under How to measure |
| Checkpoints | EX-22's rule. `*_best.pt` (lowest validation loss) is picked by the same criterion in every arm of the mixed strategy (below); the kept EMA epochs are scored as curves over training; no checkpoint is picked by its cross-driven numbers on `obama_bench_test` and then reported on that clip |
| Cost per run | About 12 h, as EX-02's: about $27 on a g6e.2xlarge, about $32 as a quarter of a g6e.12xlarge. A cross batch costs no more than a self batch; the mixed strategy's validation adds about 50 min (below) |

**Why arm 0 can be EX-22's runs.** At cross fraction 0 every training batch is a self-reconstruction batch, made by the same code with the same calls and the same random draws as `training.strategy=self_recon` (tested), and that code is as it was at EX-22's runs' commit `46e3c31`: this change adds only the plumbing of the fraction around it. Only the validation differs: `self_recon` validates self-reconstruction only, so arm 0's `*_best.pt` and `val/` curves are not on the same scale as the other arms'. The EMA epochs are the comparison that holds across all five arms. This holds if the fixed mask wins: EX-22's runs have the fixed mask. If EX-22 keeps the landmark mask, the self-only runs with it are EX-02's, which kept no EMA epochs (the setting came after them), so arm 0 would have no curve at the sweep's epochs without new runs. Not decided.

**The validation of the mixed strategy.** Every validation batch is measured both ways, self- and cross-reconstruction, without augmentation, and the losses are logged apart (`val/self_*`, `val/cross_*`). The unprefixed losses, `val/total` among them, from which the trainer picks `*_best.pt`, are their 1:1 mean whatever p is, in every epoch, warmup included. A mean weighted by p would follow each arm's training mix, but would pick each arm's checkpoint by a different criterion, and at p = 0 or 1 would ignore one kind altogether. 1:1 is the alternating strategy's own mix, so its validation is as it was.

**An arm's command** (EX-22's mask in place of `<mask>`; `run.seed=43` added for the second seed; `--gpu auto`, the default, takes the first free GPU, so four commands fill a host):

```
python -m scripts.deployment.ec2 train trainer-1 --run ex18-p025 -- --config l40s run.character=obama_bench_train training.strategy=mixed training.cross_fraction=0.25 training.editor_mask=<mask> training.sync_val_clip={data}/characters/obama_bench_test training.keep_ema_every_n_epochs=5
```

**What a cross batch costs.** By the code, with the stored latents the trainers have: a cross batch makes no VAE encode (the latents of the target, the reference and the masked reference are all stored) and no reference blur. A self batch blurs the reference in 80% of batches (`ref_corrupt_probability` 0.8) and then encodes the blurred reference, since the stored latent is the clean one's. Both run the lips encoder, the editor (UNet, then the VAE decode), VGG19 and FaceNet once each, with the same backward. So a cross batch costs a little less than a self batch, never more; without stored latents both kinds would encode three images. Measured on the laptop's RTX 1000 Ada (6 GB) at batch 1, on `obama_bench_train` with its stored latents and the real models and losses, 24 batches each trained once as a self and once as a cross step, interleaved (a scratch script around `Stage1Trainer.train_epoch`, not committed; run from this change before its commit, on `f527456`): 1.51 s a self step, 1.48 s a cross step, a paired ratio of 0.98. `profile_training` puts the difference in the self step's VAE encode, 37 ms of its 1.48 s of GPU time; the VAE decoder, forward and backward, is 84-87% of either step. The card is at its memory limit at this batch (6.2 GiB reserved), so the absolute times do not carry over to the L40S; the ratio should. **A cross-only run is not slower than a self-only one**: about 2% faster here, and faster by at most 0.8 of a VAE encode per sample on any GPU.

**The mixed strategy's validation costs more than `self_recon`'s, whatever p.** It runs every validation batch twice. In EX-02's `train.log` the loss validation takes 15 s for the live and 15 s for the EMA models each epoch on the L40S (of about 6 min an epoch), so a run of the mixed strategy validates about 30 s longer an epoch: about 50 min over 100 epochs, the same in every arm but arm 0.

### 2026-12-09: the hosts, and the first arms

**The mask is EX-22's fixed mask** (see EX-22's Step 3: the cross-driven gain is well beyond seed noise, and the self-driven cost is in whole-crop image fidelity, which is the same in every arm). Chosen provisionally when the arms started; Oliver confirmed it on 2026-12-09, and it is the default since.

**No g6e.12xlarge.** Trainer-2 was stopped after EX-22's run and changed to g6e.12xlarge, but AWS had no capacity for it in us-east-1b (`InsufficientInstanceCapacity`, 21 tries every 3 min from 01:55 to 02:57 UTC). Changed back to g6e.2xlarge, it could not start either: the capacity it had freed was taken. Retried every 2 min, alternating the two types, it started as g6e.2xlarge at 03:28 UTC (13th try). Trainer-1 stays at g6e.2xlarge and is not stopped, so as not to lose its capacity. So the sweep has two GPUs, and the arms run one at a time on each, seed 42's first (cross fractions 0.5 and 1, then 0.25 and 0.75), until more capacity is found (another zone needs a new instance from an image: Oliver's decision).

**The venvs** are unchanged: torch 2.9.1+cu128, diffusers 0.43.0, numpy 2.5.5 and transformers 5.26.0 on both hosts, as in EX-22's runs (arm 0). Trainer-1's was built before EX-21 added `matplotlib`, so `ec2 train` refused this checkout until `ec2 setup` installed it; that install (`uv pip install -r`, without `--upgrade`) leaves installed packages as they are, and torch, diffusers and numpy read the same before and after.

| Run | Host | Seed | Cross fraction | Mask | Commit | Started (UTC) | Ended (UTC) |
|---|---|---|---|---|---|---|---|
| `ex22-stage1-fixed` (arm 0) | Trainer-2 | 42 | 0 (`self_recon`) | fixed | `46e3c31` | 2026-12-08 15:45 | 2026-12-09 01:44 |
| `ex22-stage1-fixed-seed43` (arm 0) | Trainer-1 | 43 | 0 (`self_recon`) | fixed | `46e3c31` | 2026-12-08 15:46 | 2026-12-09 01:54 |
| `ex18-p050-s42` | Trainer-1 | 42 | 0.5 | fixed | `bed983f` | 2026-12-09 03:03 | 2026-12-09 13:56 (exit 0) |
| `ex18-p100-s42` | Trainer-2 | 42 | 1 | fixed | `bed983f` | 2026-12-09 04:06 | 2026-12-09 14:15 (exit 0) |
| `ex18-p025-s42` | Trainer-1 | 42 | 0.25 | fixed | `bed983f` | 2026-12-09 14:02 | 2026-12-09 18:32 (stopped at epoch 38, level) |
| `ex18-p075-s42` | Trainer-2 | 42 | 0.75 | fixed | `bed983f` | 2026-12-09 14:20 | 2026-12-10 00:54 (exit 0) |

Every arm runs from `bed983f`, the commit the first arms ran from, with the trainer's sync validation on `obama_bench_test`, so that every arm of the sweep trains and logs alike; later commits change the default mask (which the arms set explicitly) and the evaluation harness. The 0.5 arm took 10 h 52 min, 6.5 min an epoch.

**A third host (2026-12-09).** A g6e.12xlarge (4× L40S, 48 vCPUs, within the G and VT quota beside the two trainers) or else a g7e.12xlarge (2× RTX PRO 6000) is tried every 2 minutes in us-east-1a and us-east-1b, the VPC's two zones, from 12:06 UTC; it will be set up from an image of Trainer-2's disk. None had capacity up to the time of writing. AWS's error names us-east-1c and us-east-1d as having capacity, but the VPC has no subnet there (its whole address range is split between the two existing ones), and adding them is a network change: Oliver's decision, keep trying the two zones.

**The 0.5 arm's last epoch** (the trainer's sync check, first 250 frames; one reading, not the comparison, which is made on the EMA curves): cross-driven Sync-C 5.46 / 5.38 (live / EMA), spread ratio 0.622 / 0.626, r with the driver 0.768 / 0.774, r with the edited frame 0.225 / 0.225. Arm 0's at seed 42 read 6.32 / 6.34, 0.733 / 0.737, 0.879 / 0.880 and 0.144 / 0.142: half cross batches follow the driver less and the edited frame more, the direction [EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md) names (a cross sample's whole image is judged against the edited frame B, its mouth included).

**The 1 arm learned no lip sync.** Its sync check is flat from the first epochs to the last. Self-driven Sync-C is 2.48 after epoch 1 and between 2.8 and 3.3 from epoch 10 on. Cross-driven Sync-C is between 2.0 and 2.5 from epoch 10 on, and the cross-driven mouth's r with the driver is between 0.06 and 0.15 in every epoch. In the last epoch these read 3.19, 2.42 and 0.101 (live), with spread ratio 0.955 and r with the edited frame 0.117. Arm 0 read 6.48 self-driven and 5.49 cross-driven after its first epoch.

The validation losses, last epoch, 1 arm against 0.5 arm:

| | 1 arm | 0.5 arm |
|---|---|---|
| Cross sample, in-hole pixel L1 | 0.612 | 0.614 |
| Cross sample, lips L1 | 4.55 | 4.65 |
| Cross sample, VGG against B | 36.3 | 36.8 |
| Self sample, in-hole pixel L1 | 0.588 | 0.191 |
| Self sample, lips L1 | 4.54 | 2.45 |
| Self sample, VGG | 83.4 | 56.0 |

The 0.5 arm follows z_lips on self samples, yet its cross sample's in-hole loss against A is no lower than the 1 arm's: following z_lips gains nothing on the cross sample's mouth targets. Its perceptual terms judge the whole image against B, and B is the cross sample's reference, unmasked, so copying the reference's mouth satisfies them.

The sync check gives each frame a reference drawn at random from the pool (`evaluation/stage1.reference_choice`). A mouth copied from the reference would therefore move as much as a real one but follow neither the driver nor the edited frame, which is what the 1 arm shows (spread 0.955, r 0.101 and 0.117).

This reading is indirect: no metric yet measures the output's opening against the reference's (EX-10's step 1). It is the shortcut that [EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md)'s variant 1 (B's mouth out of the reference) removes. Cross-reconstruction exists to stop the editor copying the reference's mouth, and in this form, alone, it teaches the copy.

### 2026-12-09: the sync check reads the reference

The trainer's sync check (`evaluation/validation.py`) now measures the copy directly. Runs started from this change log it from their first epoch. The arms already training run from `bed983f`, so they log as before.

**The reading.** The check draws each frame's reference from the pool as `run_editor` does (`reference_choice`). When the check is built, FAN reads the mouth opening of every pool frame once, each in its own face box. Each epoch, the output's opening is correlated with its reference's, frame by frame:
- `opening_corr_reference`, self-driven, and `cross_opening_corr_reference`, cross-driven;
- in TensorBoard under `sync/` and `sync_ema/`, and as `r with reference=` in both halves of the `Sync:` and `EMA sync:` log lines.

A mouth pasted from the reference reads 1. A mouth that follows its driver reads the driver's own r with the references. On `obama_bench_test`'s first 250 frames with `obama_bench_train`'s pool, that is 0.12 self-driven and 0.00 cross-driven. The check logs both when it is built.

A hint, not a test: a copied mouth's r with the edited frame would be the edited frame's own r with the references, 0.12. The 1 arm read 0.117. With the driver it read 0.10, where a copy reads 0.00.

**The pool frames** are 256-px aligned crops of `obama_bench_train`, made by the same preprocessing as the clip's. FAN's face boxes on them match the clip's: IoU with the clip's median box is 0.95 at the median, 0.76 at the lowest. FAN reads each pool frame in its own box, as it reads each output in the box of the frame it edits. In one common box, the pool's openings would move by up to 0.09 (r 0.965 with their own).

**EX-23's free readings** are in the same check, as the harness defines them: FAN's mouth width, width over height, inner area, lip contour, and the opening's velocity, lag, peaks and closures, and SyncNet's visual distance. Keys as in EX-23 (`width_corr`, `contour`, `lag`, `sync_visual`, ...), with `cross_` for the cross-driven half. Cross-driven, those that compare frame with frame are also read against the edited frame (`cross_width_corr_edited`, ...).

**What they cost.** The new readings are arithmetic on the FAN landmarks and SyncNet embeddings the check already takes. On the laptop's CPU they take 25 ms for both halves of one model, on arrays of the check's shapes (250 frames; median of 30 runs, 8 threads). That is about 50 ms an epoch for the live and EMA models, against the check's 46 s on the L40S. The audio embeddings of both drivers never change, so the check takes them once, when it is built: each half skips a pass of SyncNet's audio network. Building the check adds FAN on the 200 pool frames and SyncNet on the driver's frames, once. The cost on the L40S will show in the trainer's log once a run uses the check. The readings the check already had come out bit for bit the same, on EX-22's seed-42 `ema_best_sync`. Measured on this change before its commit, on top of `f667a61`.

**On saved checkpoints**, the same check prints the log line and every reading:

```
python -m flash_lips.scripts.evaluation.validation --encoder <run>/lips_encoder_ema_best_sync.pt --editor <run>/visual_editor_ema_best_sync.pt --clip <data>/characters/obama_bench_test --references <data>/characters/obama_bench_train --out <file>.json
```

It defaults to the trainer's settings: the clip's first 250 frames (`training.sync_val_frames`) and fp16 autocast (`performance.amp`). On a trainer, for the 1 arm:

```
python -m scripts.deployment.ec2 job trainer-2 --name ex18-p100-s42-sync --gpu auto -- {python} -m flash_lips.scripts.evaluation.validation --encoder {root}/runs/ex18-p100-s42/output/obama_bench_train/lips_encoder_ema_best_sync.pt --editor {root}/runs/ex18-p100-s42/output/obama_bench_train/visual_editor_ema_best_sync.pt --clip {data}/characters/obama_bench_test --references {data}/characters/obama_bench_train --out {out}/sync_check.json
```

The launcher refuses `--gpu auto` while an arm holds the host's only GPU.

### 2026-12-09: an early-stop alert

The 1 arm's sync check had settled at its final level by epoch 10, and the arm trained on to epoch 100: about 10 h of a GPU that showed nothing new. A watcher run from the laptop (`scripts/deployment/utils/stop_rule_watch.py` since 2026-12-13) now reads each arm's `Sync:` lines every 5 minutes. It raises an alert when three epochs in a row read live self-driven Sync-C below 4.0 and live cross-driven r with the driver below 0.3, from epoch 10 on. Epochs before epoch 10 count towards the three.

**It only alerts.** Whoever watches the runs decides whether to stop one, case by case (Oliver, 2026-12-09), so no threshold kills a slow starter. For a variant that may start slowly, such as EX-19's, the alert starts at epoch 20.

**Calibrated on the finished runs.** The 1 arm trips it at epoch 10. The 0.5 arm and both runs of arm 0 never do. The 0.75 arm shows why it only alerts: its first two epochs read self-driven Sync-C 3.55 and 4.00, near the floor, and by epoch 18 it read 7.2, with cross-driven r 0.76.

**What it can miss or misread.** It reads only the live model, on one 250-frame clip. One epoch's reading varies: the 0.25 arm's cross-driven r read 0.47, 0.32 and 0.59 in three consecutive epochs. Hence three epochs in a row. A run that learns sync late would trip it, which is why the alert leaves the stop to a person.

### 2026-12-09: the 0.25 arm, stopped once level

**Seed 42 is enough to tell.** At the same epoch, every arm with cross samples is far below self-only on the cross-driven readings, well beyond the seed difference. The two seeds of arm 0 differ by 0.14 Sync-C and 0.01 r. Cross-driven, EMA, epoch 20:

| Arm | Sync-C | Spread ratio | r with the driver | r with the edited frame |
|---|---|---|---|---|
| 0, seed 42 | 6.59 | 0.776 | 0.896 | 0.154 |
| 0, seed 43 | 6.73 | 0.788 | 0.888 | 0.142 |
| 0.25 | 4.97 | 0.536 | 0.453 | 0.546 |
| 0.5 | 5.04 | 0.555 | 0.632 | 0.358 |
| 0.75 | 5.70 | 0.587 | 0.777 | 0.255 |
| 1 | 2.26 | 0.965 | 0.107 | 0.112 |

The order of the 0.25, 0.5 and 0.75 arms is not settled by one seed: their curves cross over the epochs. Seed 43's arms of this cross sample are on hold. If EX-19 fixes the cross sample, the sweep is rerun with the fix, with two seeds where arms come out close.

**Slower, but also lower (Oliver asked whether the mixed arms only learn more slowly).** They do learn more slowly: the 0.5 arm's cross-driven Sync-C peaked between epochs 40 and 60 (5.61), arm 0's at about 25 (6.61 and 6.74). But the 0.5 arm then stayed between 5.3 and 5.6 to epoch 100, with no upward trend and the learning rate still at half its peak at epoch 50. Its r with the edited frame stayed at 0.22, against arm 0's 0.15. The share does not set the speed simply: the 0.75 arm learns fastest of the mixed arms (6.13 at epoch 26, where the 0.5 arm read 5.21), and the 1 arm not at all.

**The level-off rule.** Oliver's compromise: run the 0.25 arm until it levels off, then give its GPU to EX-19. The arm counts as level at epoch e when the means of the last 10 epochs and of the 10 before differ by less than 0.15 in cross-driven Sync-C, and by less than 0.02 in both cross-driven r readings (EMA). On the finished runs it fires close to where each run ended: arm 0 at epochs 29 and 32, then drifting about 0.3 lower by epoch 100; the 0.5 arm at 64 (mean 5.54; it ended at 5.35); the 1 arm at 35. A rule on new highs does not fit this arm, which peaked early and then fell.

**The 0.25 arm levelled off at epoch 38** and was stopped at 18:32 UTC. Over its last 10 epochs, cross-driven Sync-C averaged 5.05, r with the driver 0.47 and r with the edited frame 0.58. It reached its best early, at epoch 12 (Sync-C 5.27, r 0.77). Its mouth then turned to the edited frame, which it follows more than the driver, the strongest leak of any arm. Two readings still moved slowly when it stopped: the spread ratio (0.54 to 0.61 over epochs 20 to 38) and Sync-C (about 0.2 over the last five epochs). Both are small against its gaps to arm 0 (1.5 Sync-C, 0.4 r). Its EMA checkpoints every 5 epochs, to epoch 35, are kept on Trainer-1. The GPU went to EX-19's cross-only arm with B's mouth blanked.

### 2026-12-10: the 0.75 arm, and the copy measured on the finished arms

**The 0.75 arm** ended at 00:54 UTC (exit 0) after 100 epochs, 10 h 34 min, without tripping the early-stop alert. It levels off at epoch 42 by the rule above (last 10 epochs: cross-driven Sync-C 6.10, r with the driver 0.877, r with the edited frame 0.173) and stayed there: its best cross-driven Sync-C was 6.23 at epoch 55. Its mouth followed the edited frame most at epoch 13 (r 0.41), then less, about 0.16 from epoch 30 on.

**Seed 42, all arms**, cross-driven, EMA, the mean of the last 10 epochs (the 0.25 arm: of its last 10 before the stop at epoch 38):

| Arm | Sync-C | Spread ratio | r with the driver | r with the edited frame |
|---|---|---|---|---|
| 0, seed 42 | 6.33 | 0.738 | 0.880 | 0.142 |
| 0, seed 43 | 6.20 | 0.715 | 0.872 | 0.148 |
| 0.75 | 6.03 | 0.710 | 0.881 | 0.166 |
| 0.5 | 5.35 | 0.627 | 0.773 | 0.224 |
| 0.25 (to epoch 38) | 5.05 | | 0.47 | 0.58 |
| 1 | 2.40 | 0.957 | 0.100 | 0.121 |

No share of this cross sample does better than self-reconstruction alone. The 0.75 arm comes closest: it follows the driver as closely as arm 0 (r 0.88), with Sync-C 0.17 and 0.30 below arm 0's two seeds (which differ by 0.13) and a little more of the edited frame (0.17 against 0.14 and 0.15). At its peak it was further below (6.23 against 6.61 and 6.74).

**The copy, measured** (`ea7f530`, run as the job `ex18-copy-check` on Trainer-2 from `b428133`). The sync check on each arm's `*_ema_best_sync.pt`, with the pool's reference, as the trainer checks, and with the reference blanked (the editor's input itself, the frame with its editor mask zeroed: no mouth to copy). On `obama_bench_test`'s first 250 frames, the ground truth's opening has r 0.122 with its references' self-driven and 0.007 cross-driven; a mouth pasted from the reference reads 1.

| Arm (best-sync epoch) | Reference | Self Sync-C | Self r with reference | Cross Sync-C | Opening ratio | Spread ratio | r with the driver | r with the edited frame | Cross r with reference |
|---|---|---|---|---|---|---|---|---|---|
| 0, seed 42 (20) | pool | 7.93 | 0.087 | 6.64 | 0.938 | 0.777 | 0.896 | 0.156 | 0.060 |
| | blanked | 8.03 | | 6.51 | 0.945 | 0.761 | 0.896 | 0.158 | |
| 0.75 (32) | pool | 7.96 | 0.074 | 6.21 | 0.923 | 0.699 | 0.872 | 0.164 | 0.041 |
| | blanked | 7.03 | | 4.27 | 0.865 | 0.364 | 0.602 | 0.112 | |
| 1 (48) | pool | 3.18 | 0.899 | 2.44 | 0.929 | 0.966 | 0.081 | 0.122 | 0.902 |
| | blanked | 0.63 | | 0.25 | 0.090 | 0.206 | −0.086 | −0.068 | |

- **The 1 arm copies the reference's mouth.** Its opening follows the reference's with r 0.90, self- and cross-driven. With the reference blanked its mouth is almost shut and still (opening ratio 0.09, spread 0.2): it learned nothing from z_lips. This confirms the reading above, now directly.
- **Arm 0 does not depend on the reference's mouth.** Its r with the reference is at or below the ground truth's, and blanking the reference changes little (cross-driven Sync-C 6.51 against 6.64, r with the driver the same). Its self samples blur the reference's mouth, so it has little to take from it.
- **The 0.75 arm does not copy, but leans on a reference with a mouth.** Its r with the reference is as low as arm 0's. With the reference blanked it still follows the driver (r 0.60), with half the spread (0.36) and cross-driven Sync-C 4.27. Its cross samples always show B's mouth intact in the reference, so a blanked one is further from what it trained on than for arm 0.

At inference the reference is a frame of the pool with its mouth, so the pool rows are the ones that count for a production model; the blanked rows show what each model takes from the reference. The same check with both references scores [EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md)'s arms.

### 2026-12-11: the arms by DA-03's rule

Every kept checkpoint of the four arms was scored on the selection clip `obama_bench_select` and ranked by DA-03's rule, pooled with arm 0's two seeds and EX-19's six runs: 284 checkpoints, 51 metrics. Scoring and the full result: [DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md), "Every scored run, pooled". Each arm's best place:

| Arm | Best checkpoint | Place of 284 | Shape / motion / appearance / leakage | Cross Sync-C | Spread ratio | Opening r | r with the edited frame |
|---|---|---|---|---|---|---|---|
| 0, seed 42 (Union hole #1) | EMA epoch 29, DA-03's pick | 1 | 17.45 / 11.09 / 46.40 / 63.40 | 6.35 | 0.824 | 0.857 | 0.150 |
| 0, seed 43 (Union hole #2) | EMA epoch 44 | 15 | 33.05 / 14.91 / 86.60 / 55.00 | 6.21 | 0.789 | 0.853 | 0.139 |
| 0.75 | EMA epoch 64 | 105 | 119.40 / 81.73 / 39.20 / 116.87 | 5.88 | 0.737 | 0.848 | 0.145 |
| 1 | EMA epoch 69 | 186 | 148.75 / 161.36 / 197.60 / 3.20 | 1.94 | 0.904 | 0.121 | −0.020 |
| 0.5 | `ema_best` (epoch 62) | 216 | 181.05 / 138.09 / 102.80 / 210.00 | 4.95 | 0.674 | 0.702 | 0.262 |
| 0.25 (to epoch 38) | `ema_best` (epoch 37) | 246 | 184.75 / 168.09 / 116.80 / 250.73 | 4.30 | 0.666 | 0.486 | 0.488 |

The family scores are mean ranks, 1 best; the last four columns are cross-driven on the selection clip.

- **The rule agrees with the sync check above.** Every arm with cross samples places far below both seeds of arm 0, in the order the sync check gave: 0.75, then 0.5 and 0.25. The 1 arm places between them only because its leakage score is the best of all 284 (below).
- **The 0.75 arm** follows the driver almost as closely as arm 0 (opening r 0.848 against 0.857), but with a smaller spread (0.737 against 0.824) and Sync-C 0.47 lower.
  - Its appearance family is the best of any arm, arm 0 included: its EMA epochs 39, 44, 49 and 64 hold the four best appearance scores of all 284.
  - At epoch 64, against the pick: teeth r 0.735 against 0.684, cavity ratio 0.951 against 0.906, lip ΔE 3.48 against 3.59. Its teeth ratio is lower, 0.54 against 0.62.
  - Not followed up: whether its cross samples, judged against B as a whole image, are what improves the colour.
- **The 1 arm's leakage score is the rule missing a copy.** Its mouth copies the reference's (r 0.90, above), so it follows neither the driver (r 0.12) nor the edited frame (r −0.02). The leakage family reads only against the edited frame.
- **The 0.25 arm places last of all runs' bests.** Its mouth follows the edited frame as much as the driver (r 0.49 with each).
- **What this settles for the Done-when list:** on seed 42, no share of this cross sample beats self-reconstruction alone, on the sync check or on DA-03's rule. Whether the mixed strategy stays available is not decided here (D1: a strategy is removed only if shown worse, and Oliver decides).

**Checkpoints trimmed (approved by Oliver once DA-03 had scored them).** On Trainer-2, the 0.75 and 1 arms keep their six named checkpoints (`best`, `best_sync`, `ema_best`, `ema_best_sync`, `ema_latest_epoch099`, `final`) and their best EMA epoch by the rule (64 and 69). The other 19 EMA epochs of each were deleted on 2026-12-11, 13 GB per arm. Their scores stay in `output/evaluation/da03/` on the laptop (gitignored).

## What was done

- **The mixed strategy** (`training_strategy.MixedStrategy`, `training.strategy=mixed`): self- and cross-reconstruction batches, a share p of them cross (`training.cross_fraction`, in [0, 1]). It replaces the alternating strategy's class; `alternating` stays as a name, the mixed strategy at 0.5. It adds no new kind of sample: the batches are the existing `SelfReconStrategy` and `CrossReconStrategy` ones, in other proportions.
  - **The schedule** is fixed and exact. After the warmup, batch k = batch_idx + epoch is cross when floor((k + 1) p) − floor(k p) = 1. Each epoch of N batches has floor(N p) or ceil(N p) cross batches (N p when it is whole), spread evenly: any n consecutive batches hold floor(n p) or ceil(n p). The epoch in k shifts the pattern by one batch an epoch, so at p = a/b each batch position is cross in a of every b consecutive epochs (at 0.25, once every 4 epochs). p is taken exactly (`fractions.Fraction`), so rounding cannot move a cross batch. At 0.5 the schedule is the alternating strategy's, (batch_idx + epoch) odd.
  - `warmup_epochs` (self-reconstruction only before the mix starts) is kept, as before not set from the config (0).
  - **Refused** (`ValueError`): p outside [0, 1] or not a number; `mixed` without `training.cross_fraction`; `training.cross_fraction` set with `self_recon` or `alternating`, which have none to set; a cross fraction given to the trainer with a strategy already built.
- **The config:** `training.cross_fraction` (`base.yaml`, default null) reaches the strategy through `train_stage1.build_trainer`, `Stage1Trainer` and `Stage1Trainer.from_checkpoints` (a fresh run, a resume from the latest checkpoint and from `run.resume`), and `create_strategy`. `self_recon`, the default, is unchanged in training and validation. `profile_training` reports the fraction.
- **Both editor masks:** a self batch of the mixed strategy zeroes and scores the target's editor mask, a cross batch the reference's, with the landmark and the fixed mask; the lips encoder crops the landmark mask in both; both use the dataset's stored latents of the frames masked with that editor mask, with no VAE encode (tested on the synthetic character's batches).
- **`CrossReconStrategy`** no longer cites "ADR-006", which does not exist ([BUG-15](../../../bugs/tickets/BUG-15-stale-tests-and-inaccurate-docs/README.md) item 5; the alternating strategy's two citations went with its class).
- **Tests:** `test_training_strategy.py` (the mixed strategy's 104 cases and `create_strategy`'s 20): at 0.5 the alternating schedule, (batch_idx + epoch) odd, with and without warmup; each epoch's exact count of cross batches for nine fractions and seven epoch lengths; the even spread over every window of up to 24 batches; the rotation, a of every b epochs at every batch position; 1 cross only after the warmup, 0 self only; the warmup self only at every p; every batch routed where the schedule says; 0 trains as `self_recon` does, call for call and draw for draw, with ColorJitter and the blur on; the refusals; the stored masked latents of a cross batch; validation of both halves, unaugmented, identical for p = 0, 0.25, 0.5, 0.75 and 1, warmup 0 and 5, at any epoch and batch. `test_stage1_trainer.py` (12): the trainer's validation of every p holds both kinds on every batch and is the same in every epoch; with the real halves on the synthetic character's validation split, every p and warmup gives the same losses; a cross fraction with a built strategy is refused. `test_mixed_strategy.py` (15): the base config's default; the command line for each arm; `build_trainer` for a fresh run, a resume from the latest checkpoint and from `run.resume`, and `alternating`; its refusals; and a self and a cross batch of the synthetic character with the landmark and the fixed mask, as above. The whole suite: 870 passed, 28 skipped.
