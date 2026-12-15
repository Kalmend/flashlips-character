# EX-30: Stage 2's training data: silences, chunk offsets, and how long it trains

| | |
|---|---|
| **Type** | Experiment (how Stage 2's sequences and chunks are made, and its training length) |
| **Category** | Audio (Stage 2) |
| **Source** | The Stage 2 audit (2026-12-12) |
| **Depends on** | [BUG-22](../../../bugs/tickets/BUG-22-nothing-ties-an-editor-to-its-lips-encoder/README.md), [BUG-23](../../../bugs/tickets/BUG-23-stage-2-sees-more-history-at-inference-than-in-training/README.md), [BUG-24](../../../bugs/tickets/BUG-24-stage-2-s-splits-ignore-stage-1-s-and-its-validation-follows-noise/README.md); Stage 2's data on the training addresses ([EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md), "Stage 2's data") |
| **Related** | [EX-12](../EX-12-pretrained-streaming-speech-features/README.md) (the audio features) |
| **Baseline** | The first Stage 2 model, trained on the data as `prepare_character` makes it today |
| **Estimate** | A day of code; a Stage 2 run per arm |
| **Status** | Agreed, for later (2026-12-13): Oliver wants Stage 2 to train with pauses, at least some, so that the mouth learns to rest when no speech comes, and is content to address it later: it is off the critical path |

## Motivation

On `obama_bench_train`, of 7,098 frames with audio, 4,244 end up in Stage 2's sequences and 2,850 in its training chunks: 114 s of the 290 s. Three causes:
- 82 gaps where no face was found.
- Every silence over 0.4 s is cut out, and the sequences between them must be at least 50 frames (`find_audio_aware_sequences`, `audio_sequence_pipeline.py:272`).
- Each sequence's last partial chunk is dropped.

That is 57 fixed chunks. The default 50 epochs at batch 16 make about 200 optimizer steps.

**Since the splits follow Stage 1's (BUG-24, 2026-12-13)**, the training split is 3,171 frames in 38 sequences, and 47 chunks (the default overlap is 0: `PIPELINE_CONFIG.DEFAULT_CHUNK_OVERLAP`).
- **Steps:** 3 optimizer steps an epoch at batch 16. The default 50 epochs are 150 steps.
- **The schedule:** `ReduceLROnPlateau` (patience 5) counts validations. With validation every epoch, it halves the rate after 15 steps without improvement.
- **The first run** (`stage2-uh1-ema29-s42`, on Union hole #1's EMA 29 encoder) therefore runs 1,000 epochs (3,000 steps), validated every 10 (patience 150 steps). That is a budget to see whether Stage 2 learns at all, not this experiment's answer.

**Two of these are choices of this code, not of the paper:**
1. **The model never trains on a pause.** No training chunk holds a silence over 0.4 s, so the mouth during a pause at inference comes from inputs it never saw. It may drift or keep moving.
2. **The chunks are fixed.** They are cut at the same frames every epoch. A chunk's first frames always see padding before them, and frames near a cut never appear with their neighbours across it.

Training on the 306 training addresses (about 15 h, EX-02) gives about 180 times the frames. That does not change either choice.

## Oliver's direction (2026-12-13)

"We should be training with some pauses at least - otherwise if no audio is coming in the mouth will have a difficult time being still."

- **The order:** later (Oliver: "this could just be a problem we address later"). When it runs, the two silence arms (kept, capped) go against a Stage 2 run that cuts the silences out as the code does today, such as the first one (`stage2-uh1-ema29-s42`). The better arm becomes the default for Stage 2's data.
- **The data is prepared once either way.** The crops, latents and blendshapes cover every frame; the silences are cut only when the sequences are built (`create_stage2_splits`, the `--stage2-splits-only` step), which takes seconds. So the choice does not hold up the preparation of the training addresses.

## The first Stage 2 model (2026-12-13)

Trained on today's chunks: 48 stretches of speech, about 4,200 frames of the 7,104 (2.8 minutes), with no pause longer than 0.4 s inside a chunk. Driven from audio, the editor makes a quarter of the closures the real mouth makes (0.25 on both clips, against 0.83 cross-driven with real codes), while its sync matches cross-driven ([BUG-23](../../../bugs/tickets/BUG-23-stage-2-sees-more-history-at-inference-than-in-training/README.md)). Whether the missing closures fall in the pauses, as Oliver expected, is not measured: the closures' frames against `audio_quality.npy`'s silent frames would say. **V** (numbers); **I** (the cause)

## Stage 2 on Framing A (2026-12-14)

**Oliver (2026-12-14):** go. Stage 2 trains again on the new base, so that this ticket's runs compare against a Stage 2 of Framing A.

- **Run:** Stage 2 on Framing A #1, EMA 29 (`stage2-ex29a-ema29-s42`), on Trainer-1, from `8c9ac1d`, since 20:22 UTC.
- **What it is:** the repo's `train_stage2.sh`. It makes the Stage 2 splits of `obama_bench_train_stable_a` again, then trains 1000 epochs at batch 16, seed 42, with Framing A #1, EMA epoch 29's lips encoder giving the target codes.
- **The data:** the same speech as the first model's (`obama_bench_train`'s frames on Framing A's crop), cut into chunks the same way. This run is the baseline for the pauses, not a change of data.
- **Scoring, in the same job:** `score_stage2.sh`, audio-driven through Framing A #1, EMA epoch 29's editor, on `obama_bench_select_stable_a` and `obama_bench_test_stable_a`, references from `obama_bench_train_stable_a`.
- **Read against the first model's numbers:** sync, the closures (0.25 of the real mouth's on both clips) and the spread.

**Seed 42's result (2026-12-14).**

The run: trained 20:22-21:02 UTC and scored by 21:10 UTC (exit code 0). It used the same 48 stretches and the same splits as the first model: 3,171 training frames, 540 validation frames. The validation loss was lowest at epoch 140 (0.685), against epoch 120 for the first model; the scored model is that epoch's. Reports: `output/ec2/trainer-1/stage2-ex29a-ema29-s42/output/score_{select,test}/a1-ema29.json` (gitignored). **V**

| Selection clip | Framing A #1, EMA 29 | Union hole #1, EMA 29 (first model) |
|---|---|---|
| Sync-C of the real footage, on each crop | 8.15 | 7.95 |
| Sync-C, the editor given its own codes | 7.92 | 7.81 |
| Sync-C, another moment's real codes (cross-driven) | 7.44 | 6.34 |
| **Sync-C, codes from audio (Stage 2)** | **5.53** | **6.43** |
| LSE-D from audio (lower better) | 9.65 | 8.81 |
| Spread ratio from audio (FAN) | 0.810 | 0.807 |
| Opening r with the real mouth, from audio (FAN) | 0.61 | 0.72 |
| Closures made, of the real mouth's, from audio (MediaPipe) | 0.21 | 0.25 |
| Mouth PSNR from audio (dB) | 23.9 | 25.0 |

| Test clip, codes from audio | Sync-C (real: 8.47 / 8.38) | Spread ratio | Opening r | Closures |
|---|---|---|---|---|
| Framing A #1, EMA 29 | 5.62 (own codes 7.91, cross-driven 7.58) | 0.807 | 0.64 | 0.31 |
| Union hole #1, EMA 29 | 6.23 (cross-driven 6.59) | 0.829 | 0.72 | 0.25 |

- **The new editor is better with real codes, and the Stage 2 path is worse with codes from audio.** From audio, Sync-C is 0.68 of the real footage's on the selection clip, against 0.81 for the first model. The test clip shows the same. **V**
- **No mismatch found** between the two runs:
  - the same audio file and offset (−6 frames on both training characters);
  - the same stretches, splits and training curve shape;
  - the same scoring script, clip length and audio file. **V**
- **Seed 43 repeats it, lower** (`stage2-ex29a-ema29-s43`, Trainer-1, from `212ee29`, 21:20-22:05 UTC; lowest validation loss at epoch 120, 0.703). **V**

  | Codes from audio | Selection Sync-C | Test Sync-C | Selection closures (MediaPipe) | Selection spread ratio |
  |---|---|---|---|---|
  | Stage 2 on Framing A #1, EMA 29, seed 42 | 5.53 | 5.62 | 0.21 | 0.810 |
  | Stage 2 on Framing A #1, EMA 29, seed 43 | 5.09 | 5.36 | 0.17 | 0.769 |
  | Stage 2 on Union hole #1, EMA 29 (first model) | 6.43 | 6.23 | 0.25 | 0.807 |

  The two seeds differ by 0.3-0.4 in Sync-C, and both lie 0.6-1.3 below the first model: the drop is beyond Stage 2's seed noise. **V**
- **What differs between the two bases:** Framing A #1 differs from Union hole #1 in the crop (stable points, the face at 0.8), the hole (the lower head), and the training mix (Shape-judged 15%). The mix trains the lips encoder to carry a mouth that another frame's editor input must follow, which may change what its codes hold. **I**
- **Separating them:** Stage 2 on Stable rectangle, Shape-judged 15% #1, EMA epoch 49. It has the same mix and stable points, with the face at today's size and the rectangle hole, and is scored on `obama_bench_{select,test}_stable`. Run `stage2-sj15st-ema49-s42-r2`, Trainer-3, from `c44d7ad`, since 22:12 UTC. Its encoder records no crop, so the run uses `--allow-unrecorded-crop`. Two launches before it stopped at once and were deleted (logs only): the first at that crop check, the second on a script with Windows line endings.
  - If it reads like the first model, the framing or the hole costs Stage 2.
  - If it reads like Framing A, the mix does. **I**
- **It reads like Framing A** (trained 22:12-22:56 UTC, scored by 22:59 UTC; reports in `output/ec2/trainer-3/stage2-sj15st-ema49-s42-r2/output/`). So the crop with the chin and the lower head are not the cause. **V**

  | Codes from audio | Selection Sync-C | Test Sync-C | Selection closures | Selection spread ratio |
  |---|---|---|---|---|
  | Union hole #1, EMA 29: five-point crop, union hole, self only | 6.43 | 6.23 | 0.25 | 0.807 |
  | Stable rectangle, Shape-judged 15% #1, EMA 49: stable points, rectangle, 15% mix | 5.37 | 5.14 | 0.14 | 0.749 |
  | Framing A #1, EMA 29, seeds 42 / 43: stable points at 0.8, lower head, 15% mix | 5.53 / 5.09 | 5.62 / 5.36 | 0.21 / 0.17 | 0.810 / 0.769 |

  With real codes the combined model reads 7.72 (its own) and 7.27 (another moment's) on its selection clip.
- **What is left:** between Union hole #1 and the combined model, the alignment and hole changed, and so did the mix. Stable rectangle #1, EMA epoch 29 has stable points and the rectangle but trains self only. Stage 2 on it (`stage2-strect-ema29-s42`, Trainer-3, from `909f61f`, since 23:04 UTC) separates the two.
  - If it reads like Union hole #1, the mix makes the codes harder to predict from audio.
  - If it reads like the combined model, the alignment or the hole does. **I**
- **It reads like the combined model** (trained to 23:52 UTC with its scoring; reports in `output/ec2/trainer-3/stage2-strect-ema29-s42/output/`). So the 15% mix is not the cause. **V**

  | Codes from audio | Selection Sync-C | Test Sync-C | Selection closures | Selection spread ratio |
  |---|---|---|---|---|
  | Union hole #1, EMA 29: five-point crop, union hole, self only | 6.43 | 6.23 | 0.25 | 0.807 |
  | Stable rectangle #1, EMA 29: stable points, rectangle, self only | 5.35 | 5.26 | 0.17 | 0.737 |
  | Stable rectangle, Shape-judged 15% #1, EMA 49: stable points, rectangle, 15% mix | 5.37 | 5.14 | 0.14 | 0.749 |

- **What is left: the alignment or the larger hole.** Every base that drops has both the stable-point crop and a hole larger than the union (the rectangle or the lower head). Each is tested alone, self only, at EMA epoch 29, both from `e88bc1d` (the scoring code of the runs above):
  - Stage 2 on Rectangle hole #1 (`stage2-rect-ema29-s42`: five-point crop, the rectangle; Trainer-3, since 03:52 UTC);
  - Stage 2 on Aligned on stable points #1 (`stage2-stalign-ema29-s42`: stable points, the union hole; Trainer-1, since 03:52 UTC).
  - Whichever reads like the combined model carries the cause. Possible mechanisms, untested: with a larger hole the editor needs more from the codes (the jaw and cheeks as well as the lips), so they may carry more that audio does not predict; with the stable-point crop the mouth moves within the crop with the head, and the codes may carry its position. **I**
- **Both cost sync from audio, and their costs about add up** (Rectangle hole's Stage 2 trained to 04:41 UTC, Aligned on stable points' to 04:49 UTC, each with its scoring; reports in `output/ec2/trainer-3/stage2-rect-ema29-s42/output/` and `output/ec2/trainer-1/stage2-stalign-ema29-s42/output/`). **V**

  | Codes from audio, Stage 2 seed 42 on each base's EMA epoch 29 | Crop | Hole | Selection Sync-C | Test Sync-C | Selection closures | Selection spread ratio | Selection opening r |
  |---|---|---|---|---|---|---|---|
  | Union hole #1 | five-point | union | 6.43 | 6.23 | 0.25 | 0.807 | |
  | Rectangle hole #1 | five-point | rectangle | 6.04 | 5.87 | 0.19 | 0.787 | 0.684 |
  | Aligned on stable points #1 | stable points | union | 5.78 | 5.72 | 0.19 | 0.773 | 0.647 |
  | Stable rectangle #1 | stable points | rectangle | 5.35 | 5.26 | 0.17 | 0.737 | 0.633 |

  - Against Union hole #1: the rectangle costs 0.39 and 0.36; the stable-point crop 0.65 and 0.51; both 1.08 and 0.97, about the sum.
  - Real footage reads 7.95-8.04 on the selection clip and 8.28-8.36 on the test clip on both crops, so the crops do not explain it.
  - **Seed noise:** Stage 2's two seeds on Framing A #1 differ by 0.3-0.4. Each change alone is one seed and lies near that noise (the hole's within it); their sum lies well beyond it, and so do Framing A's seeds and the combined model. **V**
- **What it means, untested.** Both changes were adopted because the editor leaks less of the edited frame's mouth (EX-24, EX-25), and with real codes it is better. But the codes become harder to predict from audio. A plausible reading: with the mouth corners in the crop's fit, the crop follows the mouth, and the lips code needs to say little about where the mouth sits; with the stable points, the mouth moves within the crop with the head and the jaw, and a larger hole makes the editor draw the jaw line and cheeks too. Either way the code carries more that audio cannot tell (head pose, the jaw's place), and Stage 2, which hears only audio, averages it out: lower sync, smaller spread, fewer closures. **I**
- **Ways to test or fix it** (none started; Oliver's call):
  1. **A diagnostic, no training:** how much of each base's lips code is predicted by the head's pose and the face's place in the crop (a linear fit over the training frames). If the reading above holds, Stable rectangle's and Framing A's codes depend on the pose more than Union hole #1's.
  2. **Stage 2 given the edited frame's own code** ([EX-13](../EX-13-stage-2-conditioning-from-v3/README.md), v3's reference lips vectors): the part of the code that audio cannot tell comes from the frame being edited.
  3. **More footage for Stage 2** (the addresses, EX-27's preparation): helps if Stage 2 is short of data, not if the code holds pose.
- **Oliver (2026-12-15): the diagnostic waits for models trained on more footage** ("I dont trust the results from one training video only models will hold after the swap to more data"). It runs on EX-27's models.

## What to try

Against the baseline (the data as made today), each arm on the same data:
- **Silences kept:** the sequences split only where frames are missing (no face, or a cut between videos), not at silences.
- **Pauses capped:** each pause kept up to about 1 s on either side of speech, so that the model learns the mouth at rest without long silences outweighing speech. A muted mouth is the project's main symptom, and a training set heavy in silence could pull toward it.
- **Random offsets:** each epoch draws its chunks at a random offset within each sequence, so every frame appears at every position of a chunk.
- **The length in steps:** the run's length set in optimizer steps, not epochs, the same for every arm.

## Measured by

The audio-driven evaluation on the test clip and the selection clip (`evaluation audio`): Sync-C and the mouth-opening correlation with the ground truth. Also the mouth during pauses: the lips-closed share in the silent frames against the ground truth's, and the silent frames' share of the training chunks in each arm.

## Done when

- [ ] Each arm is trained and scored; the better recipe is adopted by Oliver.
