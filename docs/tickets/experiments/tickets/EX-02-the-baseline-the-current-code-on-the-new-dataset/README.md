# EX-02: The baseline: the current code trained on the new dataset

| | |
|---|---|
| **Type** | Experiment (a training run; no design change) |
| **Category** | Measurement |
| **Source** | The experiments epic: every experiment needs a reference point, and the earlier models are lost |
| **Depends on** | [RS-04](../../../research/tickets/RS-04-a-training-dataset-with-a-quality-bar/README.md) and [DA-01](../../../data/tickets/DA-01-the-obama-addresses-on-the-trainers/README.md) (the dataset), [EX-01](../EX-01-an-evaluation-harness/README.md) (the metrics), [bugs](../../../bugs/README.md) groups 1 to 3 ([D2](../../../research/DECISIONS.md#d2-fix-the-bugs-before-any-architectural-experiment): the baseline measures the design, not the bugs) |
| **Related** | [DP-01](../../../deployment/tickets/DP-01-an-ec2-host-as-a-second-training-target/README.md) (where it trains), [DP-03](../../../deployment/tickets/DP-03-a-better-gpu-for-the-money/README.md) (the GPU and its config; chosen before this runs), [SU-02](../../../setup/tickets/SU-02-preprocessing-runs-on-the-trainers/README.md) (preprocessing on the hosts) |
| **Estimate** | 2 days of work, plus the training time of Stages 1, 1.5 and 2 |
| **Status** | In progress (2026-12-08): Stage 1 (two seeds) and Stage 1.5 trained and measured: cross-driven, both mute the mouth, and the mask's outline is a cause ([EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md)); the fixed mask is the default since 2026-12-09, and this ticket's landmark-mask checkpoints are deleted (Step 4); Stage 2's data (310 addresses) is being measured |

## Motivation

The footage and the checkpoints from the first attempt are gone, so the two symptoms exist only as a memory. Before any experiment can claim to fix them, they have to be reproduced and measured on the new dataset. If the current code does not show them on that footage, the cause was the old data, and the plan changes.

**Example.** If the baseline's mouth-opening ratio (EX-01) is 0.6 and its seam ΔE is 8, then an experiment that reaches 0.9 and 2 has fixed something. Without the baseline, those numbers mean nothing.

## What to do

1. Prepare the RS-04 character with the existing pipeline (`prepare_character`, `extract_blendshapes`, `precompute_latents`), keeping RS-04's held-out split out of training. RS-04 picked the Obama weekly addresses, measured on the last 728 frames of the AD-NeRF `Obama` clip ([DATASET.md §1](../../../research/DATASET.md#1-recommendation)): re-encode every source to constant 25 fps first ([BUG-17](../../../bugs/tickets/BUG-17-the-frame-rate-is-neither-normalised-nor-tracked-per-video/README.md)), cut the test frames into their own file, and leave out the address the clip came from.
2. Train Stage 1, Stage 1.5 (LipsChange) and Stage 2 with the configs as they are, on the GPU and config DP-03 picks. First, two short Stage 1 runs at learning rate 1e-4 and 2e-4 with that config's effective batch; the full run uses the one whose validation loss is lower (DP-02's suggestion, agreed by Oliver on 2026-12-07).
3. Measure every checkpoint stage with EX-01: Stage 1 driven by z_lips from the held-out frames (this isolates the editor), and the full pipeline driven by audio, self and cross. Read every number against [EX-21](../EX-21-do-the-metrics-measure-what-they-claim/README.md)'s noise floors and biases: a difference inside a metric's floor is not a difference, and a biased metric is read by EX-21's reading rule. On the first 250 frames the floors are Sync-C 0.18 and opening ratio 0.006; a FAN opening ratio r means a geometric opening of about (1 + r)/2 for an output as sharp as the truth, and a softer mouth reads lower for softness alone (0.96 at a blur of σ 2 px, 0.81 at 4 px).
4. Keep the checkpoints, the configs, the exact package versions and the metrics: every experiment compares against them.

## Out of scope

- Changing the design. Tuning hyperparameters beyond what is needed for a run to converge.

## Done when

- [ ] Each stage's checkpoints are stored with their config and the versions they ran on.
- [ ] EX-01's numbers for the baseline are recorded in this ticket, self-driven and cross-driven, next to RS-04's published bar.
- [ ] We know whether the two symptoms appear on the new data, and at which stage: the editor alone, or only when Stage 2 drives it.

## Progress

### The data

`obama_bench_train` and `obama_bench_test` ([DA-01](../../../data/tickets/DA-01-the-obama-addresses-on-the-trainers/README.md)) are on both trainers and in the local `data/characters/` (gitignored). Stage 1 split by segment: 5,688 train and 750 validation frames; the test character has 706 frames. The four latent files were made by run `bench-resplit-03df780` from the clean commit `03df780`, which has bug groups 1 and 2; no later commit changes what they hold. Both characters are at 25 fps, so bug group 3's Stage 2 timing changes leave their waveform segments as they were (checked: 640 samples per frame, as many segments as source indices).

### Step 2: learning rate, 1e-4 against 2e-4

Two 10-epoch Stage 1 runs from commit `fd67b80`, identical except for the learning rate:

| Run | Host | Command after `--` |
|---|---|---|
| `ex02-lr1e-4` | Trainer-1 (L40S) | `--config l40s run.character=obama_bench_train training.epochs=10 training.lr=1.0e-4 training.sync_val_clip={data}/characters/obama_bench_test` |
| `ex02-lr2e-4` | Trainer-2 (L40S) | the same with `training.lr=2.0e-4` |

Both validate every epoch, and score the first 250 frames of `obama_bench_test` with EX-01's sync validation (live and EMA). The full run takes the rate with the lower validation loss; Sync-C and the opening ratio are reported beside it. The cosine schedule runs over the 10 epochs, so both rates are compared under the same decay.

An epoch takes about 6 minutes of training and 1 minute of validation (loss, then sync for the live and the EMA models). `ex02-lr2e-4` ran from `98e24b9`, which differs from `fd67b80` only in this ticket; its first start failed because Trainer-2 lacked the clip's source video, which the sync validation reads (`data/obama/benchmark/25fps/Obama_test.mp4`).

Result (validation loss is the total of the training losses on the 750 validation frames; Sync-C and the opening ratio on the first 250 frames of `obama_bench_test`, audio not yet offset-corrected, which Sync-C's ±15-frame search absorbs):

| Epoch | Val loss 1e-4 | Val loss 2e-4 | EMA val loss 1e-4 | EMA val loss 2e-4 | Sync-C 1e-4 | Sync-C 2e-4 | EMA Sync-C 1e-4 | EMA Sync-C 2e-4 | Opening 1e-4 | Opening 2e-4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 71.71 | 74.45 | 129.75 | 129.77 | 5.98 | 5.89 | 1.83 | 1.79 | 0.85 | 0.82 |
| 2 | 64.42 | 65.31 | 113.90 | 115.45 | 6.88 | 6.73 | 2.11 | 1.97 | 0.90 | 1.00 |
| 3 | 60.33 | 61.66 | 97.32 | 100.28 | 7.18 | 6.87 | 3.66 | 2.90 | 0.89 | 0.74 |
| 4 | 59.50 | 60.17 | 83.32 | 86.31 | 7.40 | 7.34 | 5.89 | 4.82 | 0.91 | 0.93 |
| 5 | 58.11 | 59.16 | 73.05 | 75.52 | 7.41 | 7.64 | 6.63 | 6.18 | 0.89 | 0.85 |
| 6 | 57.48 | 57.33 | 66.17 | 68.05 | 7.45 | 7.51 | 7.08 | 7.02 | 0.81 | 0.90 |
| 7 | 56.36 | 56.39 | 61.78 | 63.18 | 7.15 | 7.19 | 7.29 | 7.32 | 0.93 | 0.94 |
| 8 | 55.51 | 55.79 | 58.96 | 59.95 | 7.35 | 7.41 | 7.39 | 7.41 | 0.96 | 0.92 |
| 9 | 55.15 | 55.36 | 57.18 | 57.90 | 7.34 | 7.31 | 7.47 | 7.41 | 0.94 | 0.94 |
| 10 | **54.87** | 55.01 | **56.12** | 56.63 | 7.46 | 7.33 | 7.51 | 7.47 | 0.94 | 0.95 |

**Chosen: 1e-4** (the base rate). Its validation loss is lower in 9 of 10 epochs and at the end (54.87 against 55.01; EMA 56.12 against 56.63, lower in every epoch), and its final Sync-C is higher too. The margin is small (about 0.3%) and each rate ran once with one seed.

After 10 epochs the Stage 1 editor, driven by the held-out frames' own z_lips, opens the mouth to 0.93-0.95 of the ground truth: the muted mouth barely shows at this stage.

### Step 2: the full Stage 1 runs

Both from commit `7a2b2e8`, `l40s.yaml` as it is (100 epochs, learning rate 1e-4, validation every epoch), with the sync validation on `obama_bench_test`:

| Run | Host | Seed | Started (UTC) |
|---|---|---|---|
| `ex02-stage1` | Trainer-1 | 42 (base) | 2026-12-07 21:47 |
| `ex02-stage1-seed43` | Trainer-2 | 43 | 2026-12-07 22:10 |

The second seed is Oliver's choice (2026-12-08): it measures the run-to-run spread, so that later experiments can tell a gain from seed noise. Each takes about 12 h.

Before they started, both trainers re-did the audio of the benchmark characters with DA-02 (`prepare_character --audio-only`, commit `8dee0df` on Trainer-1, `7a2b2e8` for `obama_bench_test` on Trainer-2): offset −6 for `Obama_train.mp4` and `Obama_test.mp4`, validation passed. Frames, landmarks, Stage 1 splits and latents are unchanged, so the learning-rate runs above and these runs see the same Stage 1 data; only the sync validation's audio moved, which Sync-C's offset search absorbs.

**Result.** Both ran their 100 epochs and exited 0, `ex02-stage1` at 07:10 and `ex02-stage1-seed43` at 07:21 UTC on 2026-12-08. From both `train.log`s (validation loss on the 750 validation frames; Sync-C and the FAN opening ratio on the first 250 frames of `obama_bench_test`, where the ground truth's Sync-C is 8.43):

| | Seed 42 | Seed 43 |
|---|---|---|
| Lowest validation loss (epoch) | 54.81 (33) | 54.70 (34) |
| Lowest EMA validation loss (epoch) | 54.01 (24) | 53.94 (26) |
| Validation loss, epoch 100 | 56.58 | 56.55 |
| Training loss, epoch 34 → 100 | 48.57 → 40.19 | 48.46 → 40.12 |
| Sync-C, mean of epochs 11–35 / 36–60 / 81–100 | 7.89 / 7.88 / 7.86 | 7.96 / 7.98 / 7.88 |
| EMA Sync-C, the same windows | 7.96 / 7.91 / 7.86 | 8.02 / 7.97 / 7.90 |
| Opening ratio, the same windows | 0.947 / 0.963 / 0.963 | 0.950 / 0.962 / 0.965 |
| Highest single-epoch Sync-C (epoch) | 8.12 (17) | 8.20 (14) |
| Epoch 100: Sync-C, EMA Sync-C, opening, EMA opening | 7.83, 7.86, 0.962, 0.962 | 7.90, 7.89, 0.966, 0.964 |

Read against EX-21's floors on these frames (Sync-C 0.18, opening ratio 0.0064):

- **The seeds agree.** Every Sync-C and opening ratio above differs between them by less than its floor.
- **The validation loss turns after about epoch 30; the metrics do not.** The total is lowest at epochs 33 and 34 (EMA 24 and 26) and rises by 1.8 to epoch 100, while training loss falls from 48.5 to 40.1: the editor fits its training frames better than held-out ones. Its pixel L1 term (`l1_pix`) is lowest at epochs 48 and 44 (0.1735 and 0.1727) and ends less than 1% above that, so the rise is in the other terms, which the log does not break out. The metrics do not suffer: Sync-C's 25-epoch means move by at most 0.1, inside its floor, and the opening ratio rises by about 0.015 after epoch 35. The highest single-epoch Sync-Cs are the best of 100 noisy scorings, not a better model. Changing the schedule is out of scope here; the configs stay as they are.
- **Sync-C stays about 0.5 below the ground truth's**, roughly three floors.
- **Self-driven, the editor barely mutes the mouth.** An opening ratio of 0.96 means, by EX-21's reading rule, a mouth about 2% less open than the truth if the output is as sharp; if it is softer, part of the reading is softness, and the mouth is closer still. The trainer validates self-driven only: every frame gets its own z_lips. Driven by other frames' z_lips, the mouth is muted (step 3 below).

The trainer keeps, per run, the lowest-validation-loss models (`*_best.pt`, epochs 33 and 34), the highest-Sync-C ones (`*_best_sync.pt`, epochs 17 and 14), their EMA counterparts, `*_final.pt` and the latest epoch's. Stage 1.5 (`train_lipschange --reconstruction-checkpoint`) and Stage 2 (`train_stage2`'s default) take `*_best.pt`.

### Step 3, Stage 1: EX-01 on the held-out clip

Each seed's `visual_editor_best.pt` and `lips_encoder_best.pt`, fetched to `output/ec2/<host>/<run>/` (gitignored), scored on all 698 frames of the held-out clip (`output/evaluation/characters/obama_bench_test`, offset −6 recorded), on the local GPU at commit `11d63e9`:

```
python -m scripts.evaluation stage1 --clip output/evaluation/characters/obama_bench_test --editor <run>/visual_editor_best.pt --encoder <run>/lips_encoder_best.pt --references data/characters/obama_bench_train --amp --batch-size 4 --no-speed --out output/evaluation/ex02/stage1_seed<N>_best.json --save-dir output/evaluation/ex02/stage1_seed<N>_best
```

Self-driven, every frame gets its own z_lips; cross-driven, every frame gets the z_lips and audio of the clip 349 frames later (EX-01's default driver), as in use. The floors are EX-21's on the full clip:

| Metric | Ground truth | Self, seed 42 | Self, seed 43 | Cross, seed 42 | Cross, seed 43 | Floor |
|---|---|---|---|---|---|---|
| Sync-C | 8.38 | 7.88 | 7.89 | 4.24 | 4.52 | 0.10 |
| Sync-D | 6.61 | 7.18 | 7.10 | 10.76 | 10.47 | 0.07 |
| Opening ratio (FAN) | 1 | 0.985 | 0.990 | 0.896 | 0.910 | 0.0034 |
| Spread ratio (FAN) | 1 | 0.964 | 0.956 | 0.740 | 0.709 | 0.0094 |
| Opening r | 1 | 0.955 | 0.959 | 0.690 | 0.670 | 0.010 |
| LMD (px) | 0 | 1.85 | 1.87 | 3.23 | 3.22 | 0.74 |
| Seam ΔE inside | 0 | 1.38 | 1.07 | 1.42 | 1.14 | 0.020 |
| Seam ΔE outside | 0 | 1.13 | 0.90 | 1.14 | 0.95 | 0.019 |
| PSNR (dB) | | 33.85 | 33.92 | | | |
| SSIM | 1 | 0.954 | 0.954 | | | 0.007 |
| LPIPS | 0 | 0.025 | 0.025 | | | 0.0016 |

- **Self-driven, the mouth is nearly right**, as the trainer's validation showed: by EX-21's reading rule an opening ratio of 0.985-0.990 is a mouth within 1% of the truth's.
- **Cross-driven, the muted mouth appears in Stage 1 alone, as a smaller range of motion.** FAN's spread ratio of 0.71-0.74 and MediaPipe's of 0.75 both mean a range about 22% smaller (EX-21's warp: FAN reads 0.83 and MediaPipe 0.85 for a mouth at 0.85 of its opening, 0.61 and 0.65 at 0.70). The opening follows the driver loosely (r 0.67-0.69 by FAN, 0.64-0.65 by MediaPipe, where EX-21's warp keeps both at 0.90 or above down to 0.70), and Sync-C is 4.2-4.5 against the truth's 8.38.
- **The cross-driven average opening is uncertain.** FAN reads 0.90-0.91 (about 5% less open, by its reading rule), MediaPipe 1.02 (as open as the driver's). Blur at the outputs' level (below) moves neither by more than about 1% in EX-21, so the two landmarkers disagree on these mouths themselves; EX-21's proposal to report MediaPipe's ratio beside FAN's bears on it. Self-driven they agree (FAN 0.985-0.990, MediaPipe 1.02-1.04).
- **The cross-driven mouth is blurrier, and both are soft.** Inside the tight lips mask (lips, teeth, inner mouth), the high-frequency energy (mean squared Laplacian) of the self-driven output is 0.52-0.54 of the truth's, and of the cross-driven output 0.47 of the driver's; EX-21's mouth blur gives the ground truth these ratios at σ 0.73-0.75 and 0.80 px. Over the whole mouth mask the two differ less (0.66-0.69 and 0.63-0.66 of the truth's). At σ 1 px EX-21 found FAN's opening and spread at 0.987 and Sync-C within its floor, so this blur does not explain the numbers above; it is a symptom of its own.
- **Part of the cross-driven mouth comes from the frame being edited, not from z_lips.** The FAN openings of the edited frames and of the driver are uncorrelated (r 0.008: the clip against itself half its length later), so the two influences separate. The cross-driven output's opening correlates 0.69 and 0.67 (seeds 42, 43) with the driver's and 0.28 and 0.35 with the edited frame's own; a least-squares fit on the standardised openings gives about 0.68 × driver + 0.3 × edited frame. By MediaPipe the edited-frame correlation is 0.56-0.60, but MediaPipe fits a whole-face mesh and may read the jaw itself, so FAN's figure is the safer one. Self-driven the two agree, so the trainer's validation cannot see this. The editor reads part of the mouth from what the mask leaves of the edited frame (jaw, chin, cheeks).
- **One reading of all four:** where z_lips and what the mask leaves visible disagree, the editor, trained by self-reconstruction with L1 and perceptual losses, averages: a smaller range, a softer mouth, and part of the edited frame's own. (Computed from the saved outputs with the harness's FAN, `mouth_opening`, `mediapipe_mouth_opening` and `masks_of`; the FAN means and spreads match EX-01's report.)
- **The seeds differ cross-driven.** Cross-driven Sync-C differs by 0.27 (about 3 floors), the opening ratio by 0.014 and the spread ratio by 0.031 (each about 3-4 floors). An experiment's cross-driven gain smaller than these is within seed noise.
- **The colour mismatch does not show at this stage.** The seam ΔE is near 1 inside and outside the mask, in both modes (a slight darkening and loss of saturation: Lab shift about −0.6, −0.8, −0.9 inside for seed 42, cross-driven); seed 43 is 0.2-0.3 lower, 12-15 floors.

Seed 42's outputs are in `output/evaluation/ex02/stage1_seed42_best/`, and side-by-side videos in `output/evaluation/ex02/compare/` (ground truth beside self-driven, with the clip's audio; the driver's frames beside cross-driven, with the driver's audio). LipsChange (Stage 1.5) fine-tunes the editor on pseudo-pairs whose z_lips are permuted within the batch: it is aimed at this self/cross gap.

### Step 2: Stage 1.5 (LipsChange)

Run `ex02-lipschange` on Trainer-2, from 2026-12-08 11:46 UTC, commit `11d63e9`, from seed 42's line (the line Stage 2 continues, since its data is on Trainer-1). `train_lipschange` as it is (10 epochs, batch 4, learning rate 5e-5, cosine, EMA 0.999, about 9 minutes an epoch):

```
python -m scripts.deployment.ec2 train trainer-2 --run ex02-lipschange --module flash_lips.scripts.training.train_lipschange -- --character obama_bench_train --data-root {data}/characters --reconstruction-checkpoint {data}/checkpoints/ex02-stage1/visual_editor_best.pt --lips-encoder-checkpoint {data}/checkpoints/ex02-stage1/lips_encoder_best.pt --output-dir {out} --log-dir {out}/logs
```

The two checkpoints were copied to Trainer-2's `data/checkpoints/ex02-stage1/` (MD5 equal to the fetched files). The lips encoder is given explicitly, and the Stage 1 dataset always supplies blendshapes, so neither of [BUG-14](../../../bugs/tickets/BUG-14-silent-fallbacks-against-agents-md/README.md)'s LipsChange fallbacks (a random-weight encoder, zero blendshapes) can fire. The trainer takes no seed, and validates by loss only; EX-01 scores its checkpoints afterwards, self- and cross-driven.

It exited 0 at 13:30 UTC. Validation loss by epoch (from 0): 39.03, 38.29, 38.75, 38.53, 37.33, 36.40, 36.17, 37.22, 36.41, 35.74, lowest at the last, so `lipschange_best.pt` and `lipschange_ema_best.pt` both hold epoch 9 (the trainer saves the EMA copy when the live loss improves; it has no EMA validation of its own). The loss still falls at the end of these 10 epochs (about 14k steps at batch 4; the paper fine-tunes for 200k iterations).

### Step 3, Stage 1.5: EX-01 on the held-out clip

Both checkpoints with seed 42's `lips_encoder_best.pt` (LipsChange keeps the lips encoder frozen), scored as Stage 1 was, on the local GPU at commit `9fc8dd4` (EX-01's `stage1` gives a LipsChange editor the whole frame, which it reads from the checkpoint's name). Against the Stage 1 editor it starts from:

| | Stage 1, seed 42 | LipsChange | LipsChange EMA | Floor |
|---|---|---|---|---|
| Self: Sync-C | 7.88 | 8.20 | 8.21 | 0.104 |
| Self: FAN opening / spread ratio | 0.985 / 0.964 | 0.960 / 0.970 | 0.963 / 0.972 | 0.0034 / 0.0094 |
| Self: PSNR / SSIM / LPIPS | 33.85 / 0.954 / 0.025 | 35.83 / 0.963 / 0.023 | 35.92 / 0.963 / 0.023 | |
| Cross: Sync-C | 4.24 | 4.16 | 4.23 | 0.104 |
| Cross: FAN opening / spread ratio | 0.896 / 0.740 | 0.878 / 0.705 | 0.879 / 0.704 | 0.0034 / 0.0094 |
| Cross: r with the driver / with the edited frame | 0.69 / 0.28 | 0.67 / 0.28 | 0.67 / 0.29 | 0.0104 |
| Cross: MediaPipe spread ratio | 0.748 | 0.732 | 0.728 | |
| Cross: seam ΔE inside / outside | 1.42 / 1.14 | 1.54 / 1.25 | 1.52 / 1.23 | 0.0199 / 0.019 |
| Sharpness over the mouth mask, as EX-21's blur σ: self / cross | 0.58 / 0.62 px | 0.76 / 0.79 px | 0.76 / 0.79 px | |

(The sharpness here is measured over the whole mouth mask; step 3's 0.73-0.80 px is over the tight lips mask, which is softer.)

- **Cross-driven, LipsChange is no better than the Stage 1 editor it starts from.** Sync-C and the correlations are within about two floors; the spread ratio is 0.035 lower (about 4 floors, but within the 0.031 by which the two Stage 1 seeds differ); its output follows the edited frame as much (0.28-0.29), although it has no mask.
- **Self-driven it scores better**, but self-driven its input is the ground-truth frame, mouth included.
- **It is softer** (0.79 against 0.62 px cross-driven) and its colour shift about 0.1 ΔE larger (5 floors).
- **Why it cannot do better:** two thirds of its pseudo-pairs (`lipschange_trainer.py`, the S → S̃ direction) take the frozen Stage 1 editor's own cross-driven output as the target, made with the edited frame's own mask; only the other third (S̃ → S) has real targets. LipsChange learns to reproduce the Stage 1 editor's muted, partly leaked mouth. The muting has to be fixed in Stage 1.

Outputs in `output/evaluation/ex02/lipschange_best/` and `lipschange_ema_best/`.

### Re-picking the Stage 1 checkpoint

The loss picks `*_best.pt`, and neither the loss nor the trainer's self-driven Sync-C sees the cross-driven muting. Each run kept six checkpoints; all were scored with EX-01's `stage1` on the hosts (jobs `ex02-stage1-candidates-seed42` on Trainer-1 and `ex02-stage1-candidates-seed43` on Trainer-2, commit `1b9f154`, `--amp --batch-size 4`, on the held-out clip pushed from the laptop with equal checksums, outputs kept on the hosts). Rescored there, each `*_best.pt` reproduces the laptop's numbers within the floors (seed 42 cross: Sync-C 4.28 against 4.24, spread 0.739 against 0.740; seed 43: 4.47 against 4.52, 0.712 against 0.709).

| Checkpoint (epoch, seed 42 / 43) | Self Sync-C | Self opening | Cross Sync-C | Cross opening | Cross spread | Cross r | Cross ΔE inside |
|---|---|---|---|---|---|---|---|
| `best` (33 / 34) | 7.87 / 7.95 | 0.985 / 0.989 | 4.28 / 4.47 | 0.899 / 0.912 | 0.739 / 0.712 | 0.693 / 0.671 | 1.42 / 1.14 |
| `best_sync` (17 / 14) | 7.95 / 8.04 | 0.982 / 0.931 | 4.50 / 4.67 | 0.890 / 0.870 | 0.735 / 0.669 | 0.705 / 0.665 | 1.48 / 1.71 |
| `final` (100) | 7.76 / 7.82 | 0.989 / 0.983 | 3.75 / 3.93 | 0.919 / 0.907 | 0.725 / 0.700 | 0.644 / 0.671 | 0.97 / 1.00 |
| `ema_best` (24 / 26) | 7.97 / 7.89 | 0.983 / 0.977 | 4.28 / 4.50 | 0.908 / 0.905 | 0.750 / 0.713 | 0.687 / 0.686 | 1.25 / 1.23 |
| `ema_best_sync` (17 / about 31) | 7.91 / 7.91 | 0.979 / 0.977 | 4.20 / 4.52 | 0.908 / 0.900 | 0.717 / 0.721 | 0.678 / 0.688 | 1.40 / 1.19 |
| `ema_latest_epoch099` (100) | 7.81 / 7.77 | 0.989 / 0.984 | 3.69 / 3.93 | 0.918 / 0.906 | 0.725 / 0.697 | 0.645 / 0.669 | 0.97 / 1.01 |

- **No kept checkpoint escapes the muting:** the cross-driven spread ratio is 0.67-0.75 in all twelve.
- **The last epoch is about 0.5 Sync-C below the loss pick cross-driven** (5 floors, both seeds), and its opening correlation is lower for seed 42: training past the validation minimum costs cross-driven sync ([EX-17](../EX-17-train-as-long-as-the-paper/README.md)).
- The Sync-C picks are slightly more in sync cross-driven (+0.2), within seed noise, and seed 43's is the least open, with the largest colour shift.

### Step 4: the mask's outline tells the mouth

Asked by Oliver (2026-12-08): does the editor take the mouth from the mask's shape? The mask is the convex hull of the edited frame's own mouth, chin and jaw landmarks, dilated about 20 px, so its outline follows that frame's mouth. Two checks, both on seed 42's `*_best.pt`:

- **Single frames, by eye** (a side conversation; its notes are not in the repository): with the same frame, reference and z_lips, swapping only the mask moves the output's mouth toward what the mask's outline implies, both ways. The mask alone, read at 32×32 by ridge regression, predicts a held-out frame's `jawOpen` with R² 0.70.
- **The whole clip, cross-driven, four masks** (a scratch script reusing the harness's scoring):

| Mask | r with the driver | r with the edited frame | Opening ratio | Spread ratio | Sync-C | LMD | ΔE inside |
|---|---|---|---|---|---|---|---|
| The edited frame's (training's) | 0.69 | 0.27 | 0.90 | 0.74 | 4.27 | 3.23 | 1.42 |
| The driver frame's | 0.92 | 0.02 | 0.93 | 0.90 | 5.63 | 2.52 | 1.48 |
| The union of both | 0.84 | 0.22 | 0.95 | 0.74 | 4.85 | 2.82 | 1.62 |
| One fixed region (the union over the clip) | 0.52 | −0.06 | 0.73 | 0.65 | 4.82 | 3.72 | 4.45 |

With the driver's mask the output stops following the edited frame (0.27 → 0.02), follows the driver at 0.92, and its range grows from 0.74 to 0.90; the driver's mask leaves none of the edited frame's lips visible. So the mask's outline carries most of what the editor takes from the edited frame. It is not all of the muting: with the driver's mask the range is still about 10% short and Sync-C 2.7 below the truth's. The fixed region removes the following entirely, but a model trained on landmark masks renders smaller, off-colour mouths in a hole larger than any it saw. The driver's mask is not available at inference (Stage 2 gives z_lips, not a frame), so the fix is a mask that does not depend on the frame's mouth, trained with: [EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md).

Video: `output/evaluation/ex02/mask_diag_seed42/side_by_side.mp4` (driver | edited frame | the output under the edited frame's mask, the driver's, the fixed one; the driver's audio).

**Decided (Oliver, 2026-12-08): retrain Stage 1 with the fixed mask tonight**, seeds 42 and 43, one on each trainer (EX-22).

**Closed (Oliver, 2026-12-09): the fixed mask is the default** (EX-22's Decision). This ticket's landmark-mask Stage 1 checkpoints (both seeds), its Stage 1.5 run built on them and the copy of seed 42's editor on Trainer-2 were deleted from the trainers and the laptop. The numbers above, the runs' logs and the score jobs' videos are kept. Stage 1.5 and Stage 2 build on a fixed-mask Stage 1.

### Stage 2's data

On the protocol split, Stage 2 gets 42 training sequences and about 86 chunks of 2 s from `obama_bench_train` (about 3 minutes of speech), and `obama_bench_test` 5. A Stage 2 trained on that little may look muted for want of data, not because of its design. DA-01 left it to this ticket whether to add the weekly addresses (DATASET.md §1, the use-case run).

**Decided (Oliver, 2026-12-08): add them.** DA-01's split (`manifest.json`, seed 0) holds out 77 whole addresses and leaves 310 for training, about 15 h at 25 fps, roughly 1.4M frames. Stage 2 needs frames, landmarks, blendshapes and the offset-corrected audio, not latents.

First a pilot on three training addresses (the first, middle and last of the sorted split), to time each step (DA-02's offset, face extraction, audio, blendshapes) and the disk per frame before preparing all 310 on one or both trainers. The pilot waits until the Stage 1 runs above finish (Oliver, 2026-12-08: the baselines keep their GPUs; each run holds its GPU's lock). Its job, from the repository root:

```
python -m scripts.deployment.ec2 job <host> --name addr-pilot --gpu auto -- bash -c '<script>'
```

where the script picks the three videos from `{data}/obama/manifest.json` and `{data}/obama/25fps/`, then runs `prepare_character --videos ... --name obama_addr_pilot --output-dir {data}/characters --clean` and `extract_blendshapes --name obama_addr_pilot --data-root {data}/characters`, printing each step's seconds, the frame count and `du` of the result.

Run `addr-pilot` on Trainer-1, 2026-12-08 from 11:05 UTC, commit `ae7fee8`, after both Stage 1 runs had finished. It exited 0:

| Address | Length | Frames kept | Offset (confident windows) |
|---|---|---|---|
| `010111_WeeklyAddress` (720p) | 180 s | 3,820 of 4,489 (85%) | −1 (22 of 22) |
| `073110_WeeklyAddress` (720p) | 331 s | 6,112 of 8,272 (74%) | −1 (16 of 26) |
| `20170114_Weekly_Address_HD` (1080p) | 224 s | 4,990 of 5,597 (89%) | −2 (22 of 22) |

The dropped frames are those without a detected face. `prepare_character` took 541 s for the 735 s of video: first the offsets of all videos (45 s for each 720p address, 2 min for the 1080p one), then the faces (314 s), then the audio, references and splits. `extract_blendshapes` took 161 s. The character takes 1.6 GB, 1.5 GB of it frames (about 100 KB a frame).

Scaled to the 310 training addresses (about 15 h of video): about 15 h on one L40S and about 117 GB, which only Trainer-1 has room for (471 GB free; Trainer-2 has 104 GB and not the addresses). Every offset is measured before any face is extracted, so an address whose offset cannot be trusted stops the job within its first hours, not at the end.

Run `addr-train` on Trainer-1, from 11:20 UTC, commit `cbb6a53`: the same steps for all 310 training addresses, as the character `obama_addr_train`. It exited 1 while measuring the offsets, at the 41st address: `021911_WeeklyAddress`'s windows disagree (12 of its 18 confident windows at −1, the others at 0 to +3: 72% within ±1, under the 80% DA-02 requires).

So the offsets are measured first, on their own, to find every untrusted address before the preparation starts. Run `addr-offsets` on Trainer-1 from 12:43 UTC, commit `c83860a` (an inline script calling `CharacterDataPipeline.measure_av_offset` in 4 worker processes, one JSON record per address): 57 addresses by 14:40 UTC, when it was stopped for the checkpoint scoring above. About 2 minutes an address with 4 workers on one GPU, far slower than the pilot's 45 s inside `prepare_character`; all 310 would take about 10 h. Of the first 55: offsets −4 (1), −3 (5), −2 (16), −1 (29), 0 (2), and one untrusted, `021911_WeeklyAddress`.

**Decided (Oliver, 2026-12-08): leave out every address whose offset cannot be trusted.** A guessed offset is what DA-02 exists to prevent: a wrong one teaches Stage 2 mouths early or late. At the rate so far, about 6 of the 310 (2%).

The pass continues as run `addr-offsets-2` (Trainer-1, from 15:18 UTC, commit `95dac0a`) with DA-02's committed `measure_av_offsets`, which takes the same measurement and record format and skips the 57 addresses already recorded. It was stopped at 15:44 UTC with 70 records for EX-22's run on Trainer-1, and resumes after it, skipping them. Then `prepare_character --av-offsets-dir` prepares the trusted addresses with these offsets, recorded as measured, without measuring them again.

It resumed on 2026-12-11 as run `addr-offsets-3` (Trainer-1, from 04:32 UTC, commit `cfe4c10`), when Trainer-1 was free. It carries the 69 records the two earlier runs wrote (one fewer than counted above) and measures the other 241, about 8 h. It stops and resumes without loss, so it can make way for a short GPU job.

**The pass is complete** (2026-12-11): `addr-offsets-3` exited 0 at 12:07 UTC, after 7 h 35 min for 241 addresses (1.9 min each). Every one of the 310 training addresses has a record. The records are in `output/ec2/trainer-1/addr-offsets-3/output/offsets/` (gitignored; `summary.json` beside them) and in the run's folder on Trainer-1.

| Offset (frames; negative: the audio is late) | 0 | −1 | −2 | −3 | −4 | −5 | −6 | Untrusted |
|---|---|---|---|---|---|---|---|---|
| Addresses | 8 | 168 | 80 | 40 | 8 | 1 | 1 | 4 |

- **306 are trusted.** Their confident windows agree within ±1 frame of the median in 82-100% of cases (median 100%). In 24 of them the two halves of the address read different offsets, each within the agreement.
- **4 are untrusted** and are left out, as Oliver decided: `021911_WeeklyAddress` (72% of 18 confident windows within ±1 of −1), `052811_WeeklyAddress` (73% of 22, median −1), `081112_WeeklyAddress` (45% of 22: windows at −6, −4, −2 and −1) and `110511_WeeklyAddress` (77% of 22, median −1). That is 1.3%, under the 2% the first 55 suggested.
- **Almost every address's audio is late:** 298 of 306 by 1 to 6 frames (40-240 ms), most by one frame. Unshifted, Stage 2 would learn that lag.

**Next for Stage 2's data:** `prepare_character --av-offsets-dir` on the 306 trusted addresses, which reads these records instead of measuring again: about 15 h on one L40S and 117 GB on Trainer-1 (the pilot's estimate). It waits for Oliver's decision on more footage for Stage 1 ([EX-27](../EX-27-stage-1-on-more-footage-of-the-same-character/README.md)), which would use the same preparation.

### Before Stage 2

EX-01 found that SyncNet places the AD-NeRF clip's audio 6 frames (240 ms) behind its video, in the part the benchmark trains on as well as in the test part. Stage 1 does not use audio, but Stage 2 learns z_lips from it: trained on audio 240 ms late, it learns that lag. Settled by [DA-02](../../../data/tickets/DA-02-each-videos-audio-video-offset/README.md): preprocessing measures each video's offset and cuts every frame's audio with it applied, and the harness reads the recorded offset. Before Stage 2 trains (and before any run with `sync_val_clip`), the audio of `obama_bench_train` and `obama_bench_test` must be re-done on the host with DA-02's `prepare_character --audio-only`; the Stage 2 dataset and the harness refuse a character whose offsets are not recorded.
