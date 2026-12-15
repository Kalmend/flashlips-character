# flash-lips: status at the halt (December 2026)

Written on 2026-12-15 (UTC) and completed when the last host stopped, at 18:05 UTC. Read this first when
work resumes; then [OVERVIEW](tickets/OVERVIEW.md) for the detail and [AGENTS.md](../AGENTS.md)
for the working rules.

**Why the halt.** Oliver (2026-12-15): "we are running up costs too much and should finish up the
currently running work and then halt", then "we can only finish scoring. the two runs must be
cancelled, unfortunately they take too long".
- No new run was started after that.
- The scoring in flight (EX-28's nose cut) was finished and read: **not adopted** (section 3).
- **EX-27's two training runs were stopped part-way and must be rerun from scratch when work
  resumes** (section 3). Do not resume them: "do not rely on resume, its broken currently".
- Then every host was stopped.

**The halt itself:**

| Host | Stopped | Last work |
|---|---|---|
| Trainer-1 (1× L40S) | 2026-12-15, 16:22 UTC | Idle since about 12:00 UTC |
| Trainer-2 (1× L40S) | 2026-12-15, about 16:35 UTC | Idle since 12:14 UTC |
| Trainer-3 (4× L40S) | 2026-12-15, 18:05 UTC, by `sudo shutdown -h` over SSH (the AWS login had expired; the instances' shutdown behaviour is "stop"). Confirm with `ec2 status` at the next login | EX-27's two runs, stopped at 16:48 UTC; EX-28's scoring, ended 17:40 UTC |

### After the halt (2026-12-15, evening)

Oliver asked to keep the models needed going forward on the laptop, terminate Trainer-2 and
Trainer-3, and keep Trainer-1 (it also serves another project) on the cheaper g4dn.xlarge.
- **Trainer-2 and Trainer-3 are terminated** (22:45 UTC), their disks with them. Trainer-3's machine
  image (`flash-lips-trainer-2026-12-09`) is kept.
- **Trainer-1 is a g4dn.xlarge** (1× T4 16 GB, 4 vCPU, 16 GiB). Training needs
  `ec2 set-type trainer-1 g6e.2xlarge` (or a larger g6e) while it is stopped, then
  `ec2 setup trainer-1`, and the type set back afterwards for the other project.
- **Moved to Trainer-1 before the termination**, through a temporary S3 bucket, deleted after use.
  The hosts' network reaches S3 through a gateway endpoint, so the transfer cost nothing. Checked
  file by file against Trainer-3's inventory:
  - the prepared addresses, `{data}/characters/obama_addr296_stable_a`: 1,408,193 frames, 193 GB
    (the sparse latent files are written out in full);
  - the preparation's records, `{data}/from-trainer-3/obama/`: A/V offsets, the identity pass, the
    screen, the address lists, the manifest;
  - Trainer-2's and Trainer-3's run folders, without checkpoints and scoring videos:
    `{root}/archive/trainer-2/runs/` and `{root}/archive/trainer-3/runs/`;
  - from Trainer-3, today's LipsChange model and Framing A #2's pick, in those archived run folders.
- **The checkpoints kept on the laptop**: the models needed going forward, in their run folders
  under `output/ec2/`. Each folder holds its `run.json` (commit, command) and `train.log`.

  | Model | Files | Folder under `output/ec2/` |
  |---|---|---|
  | Framing A #1, EMA epoch 29 | `visual_editor_ema_epoch029.pt`, `lips_encoder_ema_epoch029.pt` | `trainer-1/ex29-a-lowerhead-sj15-s42/output/obama_bench_train_stable_a/` |
  | Framing A #2, EMA epoch 44 | `visual_editor_ema_epoch044.pt`, `lips_encoder_ema_epoch044.pt` | `trainer-3/ex29-a-lowerhead-sj15-s43/output/obama_bench_train_stable_a/` |
  | Today's model: LipsChange on real pairs on Framing A #1, EMA 29 | `lipschange_latest_epoch009.pt`, `lips_encoder_ema_epoch029.pt` | `trainer-3/ex33-real-a1-ema29-s42/output/` |
  | Stage 2 on Framing A #1, EMA 29 (seed 42) | `audio_pipeline_best.pt` | `trainer-1/stage2-ex29a-ema29-s42/output/stage2/` |

- **Gone with Trainer-2 and Trainer-3** (Oliver: only what is needed going forward is kept):
  - every other checkpoint there: ruled-out arms, the older recipes' models, the second seeds,
    EX-27's stopped runs;
  - the scoring videos;
  - Framing B's prepared characters (their file list is in [docs/data](data/README.md));
  - Trainer-3's own copies of the address videos (Trainer-1 has its own) and the quarters.
- **The laptop's `output/` folder was lost** (20:20 UTC) and restored in part.
  - Cause: removing the worktree `../flashlips-character-wt` with `git worktree remove` followed a
    junction inside it (`output` → the main checkout's `output/`) and deleted the target's contents.
  - **Rule:** never link the main checkout's folders into a worktree. If one exists, delete the
    link itself (`rmdir <link>` in cmd) before removing the worktree.
  - **Restored:** Trainer-2's and Trainer-3's run folders without checkpoints and videos, and part
    of Trainer-1's (all of them are on Trainer-1). DA-03's between-process file and both Framing A
    matrices are back at the paths section 6 uses.
  - **Still to rebuild:** the merged score files in `output/evaluation/da03/`, from the scoring
    runs with `scripts/deployment/utils/merge_scores.py`; the picks; the comparison videos.
  - **Gone for good:** the raw logs of runs no host held any more: the early baselines
    (`ex02-stage1`, `ex02-stage1-seed43`), DP-02/DP-03's profiling runs, the SU-02 preparation
    jobs and smoke tests. Their numbers stay in the tickets.

---

## 1. In one page

- **What it is.** A lip-sync editor in the style of FlashLips for one character (Obama, from the weekly
  addresses). Stage 1 (the editor) paints a mouth into a frame from a mouth code, z_lips. Stage 1.5
  (LipsChange) is a fine-tune of the editor. Stage 2 predicts z_lips from audio. The pipeline runs
  end to end ([PIPELINE](PIPELINE.md)).
- **The two symptoms that stopped the project in June 2026 are largely solved in the editor.**
  - **The muted mouth.** Cross-driven (a code from another moment), the editor now reaches Sync-C
    7.5-7.6 on the test clip, against 4.3-4.5 for the first baseline. The real footage scores 8.38.
    The spread ratio is 0.92-0.94, where 1 is the driver's full range.
  - **The colour mismatch.** Seam ΔE is 1.3-1.7, about the threshold of notice. LipsChange
    corrects the lips' colour.
- **The open problem is Stage 2, the mouth driven from audio.** With today's editor, Stage 2
  reaches Sync-C 5.5-5.6, against 6.2-6.4 with the older editor. Both Stage 1 changes that made the
  editor better (the stable-point crop, the larger hole) made its codes harder to predict from audio,
  and their costs add up ([EX-30](tickets/experiments/tickets/EX-30-stage-2-s-training-data/README.md)).
  Audio-driven quality is Oliver's priority (D6).
- **The models generalise less to other days' footage.** On three held-out addresses, colour and
  sync fall ([DA-04](tickets/data/tickets/DA-04-held-out-addresses-as-test-clips/README.md)). Every
  model so far trains on one session's 4.7 minutes. **More footage** (EX-27, 290 addresses, 1.27 M
  frames) is prepared, but its two runs were stopped at the halt after 31-32 of 100 epochs. **They
  must be rerun from scratch: that is where the work left off.**
- **Today's model** (D8: whichever checkpoint ranks first by DA-03's rule, editor or LipsChange):
  **LipsChange on real pairs on Framing A #1, EMA 29** (`ex33-real-a1-ema29-s42`), driven from audio
  by **Stage 2 on Framing A #1, EMA 29** (`stage2-ex29a-ema29-s42`). Its files are listed in section 5.

---

## 2. Where we stand

### The recipe

One row per design choice is in [RECIPE.md](tickets/RECIPE.md). In short:

| Choice | Today | Decided |
|---|---|---|
| Crop | **Framing A:** a 256 px crop, fitted on seven points that do not move with the mouth (`stable_points`), the face at 0.8 of the older crop's size, the chin and collar inside | EX-24, EX-29 (Oliver, 2026-12-12 and 12-14) |
| Hole (what the editor fills) | **The lower head:** one fixed region for every frame, the united face outline of the training frames below the Rectangle hole's top line, with a 10 px margin (`fixed_lower_head10_raised16`, 35.6% of the crop). The nose cut out of it lost (EX-28, 2026-12-15) | EX-22, EX-25, EX-29, EX-28 |
| Training mix | Self-reconstruction with **15% shape-judged cross samples** | EX-19 (Oliver, 2026-12-13) |
| Reference | A frame of the **frame's own video** | D7 |
| Schedule | `l40s.yaml`: 100 epochs, batch 16, learning rate 1e-4, EMA kept every 5th epoch | EX-02 |
| Checkpoint pick | **DA-03's rule** (version 2026-12-14) on the selection clip, reported on the test clip | DA-03 |
| Stage 1.5 | **LipsChange on real pairs,** fine-tuned from each new best base; the model that runs is whichever ranks first | EX-33, D8 |
| Stage 2 | Trained on the benchmark's speech with the editor's lips encoder (1000 epochs, batch 16) | BUG-23, EX-30 |

### The leaderboard

[leaderboard.html](tickets/leaderboard.html): every scored checkpoint on Framing A, 116 of 6 runs on the selection clip and 20 on the test clip (open it from the disk).
- On the selection clip, LipsChange on real pairs on Framing A #1 is 1st, and its base (Framing A #1, EMA epoch 29) is 6th. The nose cut's runs place from 45th down.
- On the test clip, LipsChange on Framing A #2 is 1st-3rd and on #1 4th; the bases are 11th-16th.
- The five-point crop's runs are in `leaderboard_five_point.html`.

### Today's model on the test clip (cross-driven)

| | LipsChange on real pairs on Framing A #1, EMA 29 | Its base: Framing A #1, EMA 29 |
|---|---|---|
| Sync-C (real footage 8.38) | 7.56 | 7.58 |
| Spread ratio (FAN / MediaPipe) | 0.918 / 0.938 | |
| r with the driver | 0.929 | |
| r with the edited frame: the leak (FAN / MediaPipe) | 0.056 / 0.126 | |
| Seam ΔE inside | 1.34 | 1.73 |

From audio (Stage 2 on Framing A #1, EMA 29): Sync-C 5.53 on the selection clip and 5.62 on the test
clip. Seed 43 of Stage 2 reads 5.09 and 5.36. The first Stage 2 model, on Union hole #1, read 6.43
and 6.23.

### Decisions in force

Oliver's project-wide decisions are D1-D8 in [DECISIONS.md](tickets/research/DECISIONS.md):
- D1: a deviation from the paper is not a defect; the incumbent stays until a run shows better.
- D2: bugs before experiments.
- D5: hyperparameters are ours to find.
- D6: quality before speed.
- D7: the reference comes from the frame's own video.
- D8: the model that runs is whichever ranks first, base or LipsChange.

Per-ticket decisions are in OVERVIEW's "Decided by Oliver" lists. The ones that shape the restart:
- **Framing A is the framing** (2026-12-14). Framing B is looked at again once Stage 1 trains on more footage.
- **EX-27 compares 2009-2011 against all years, one seed each, at Framing A's budget** (2026-12-15).
- **The mouth-code diagnostic for Stage 2's drop waits for models trained on the addresses** (2026-12-15): "I dont trust the results from one training video only models will hold after the swap to more data."
- **EX-10's first step (does the editor copy the reference's mouth?) waits for the same models** (2026-12-14).
- **Stage 2 trains on the addresses too** (2026-12-08, EX-02's "Stage 2's data"). This waited for the addresses' preparation, which is done.
- **LipsChange is fine-tuned again only from a new best base,** one adopted base against base (D8).
- **Stage 2 should train with pauses,** so that the mouth learns to rest (EX-30, agreed for later).
- **Speed work is written down, not pursued** (EX-34, EX-20, EX-31; D6).

---

## 3. What was in flight at the halt, and how it ended

### EX-28: the nose cut out of the lower head

The hole without the nose: `fixed_lower_head10_raised16_nose`, 32.8% of the crop against 35.6%.
Approved as drawn by Oliver on 2026-12-15 ([EX-28](tickets/experiments/tickets/EX-28-the-hole-s-shape/README.md)).

| Name | Run | Commit | Host | Status |
|---|---|---|---|---|
| Nose cut #1 | `ex28-a-nose-sj15-s42` | `e88bc1d` | Trainer-3 | Trained 03:50-15:32 UTC; scored on the selection clip 15:32-17:40 UTC (`da03-score-t3-ex28-s42`) |
| Nose cut #2 | `ex28-a-nose-sj15-s43` | `e88bc1d` | Trainer-3 | Trained 03:50-15:16 UTC; scored 15:18-17:24 UTC (`da03-score-t3-ex28-s43`) |

**The rule, set before the runs:** the cut is adopted only if both its seeds place above both
Framing A seeds by DA-03's rule on the selection clip, and the test clip does not reverse it.

**Result: not adopted.** The rule fails at its first step. Ranked with the two Framing A seeds,
the four runs give 100 checkpoints:

| Run | Its best checkpoint | Place | Cross Sync-C | Leak: r with the edited frame (FAN / MediaPipe) | Closures (MediaPipe) | Seam ΔE | Lip ΔE |
|---|---|---|---|---|---|---|---|
| Framing A #1 | EMA epoch 29 | 1st | 7.44 | 0.007 / 0.058 | 0.76 | 4.04 | 4.27 |
| Framing A #2 | EMA epoch 44 | 14th | 7.36 | 0.009 / 0.067 | 0.55 | 3.89 | 4.30 |
| Nose cut #1 | EMA epoch 29 | 33rd | 7.39 | 0.038 / 0.093 | 0.51 | 3.97 | 3.87 |
| Nose cut #2 | EMA epoch 44 | 45th | 7.29 | 0.031 / 0.089 | 0.52 | 4.11 | 3.87 |

- **It leaks more of the edited frame's mouth,** as EX-25's probe predicted: the band at the nose's
  base carried most of the leak, and the cut gives it back to the input.
- It closes the mouth less often. Sync and the seam are level; lip colour is better.
- The test clip was not read, since the rule had already failed.
- The lower head stays Framing A's hole.
- Both runs are on the leaderboard (116 checkpoints of 6 runs): their best checkpoints place 45th
  and 57th. Today's model stays 1st, and Framing A #1, EMA 29 is 6th.
- The detail is in EX-28's "2026-12-15: the nose cut's result".

### EX-27: more footage (the weekly addresses)

[EX-27](tickets/experiments/tickets/EX-27-stage-1-on-more-footage-of-the-same-character/README.md) is Framing A #1's recipe with the training footage alone changed.

**The data.** `obama_addr296_stable_a`:
- 1,408,193 prepared frames of 296 addresses;
- 1,267,646 training frames of 274 addresses; 67,960 val frames of 16 addresses, held out whole;
- of the 306 trusted addresses, ten were left out whole by the screen (the Vice President's, and those with two people throughout), and six more by the identity check (someone else throughout);
- on Trainer-1, `{data}/characters/obama_addr296_stable_a` (moved from Trainer-3 on 2026-12-15).

| Name | Run | Training footage | Commit | Status at the halt |
|---|---|---|---|---|
| Addresses 2009-2011 #1 | `ex27-a-2009-2011-s42` | 99 addresses of 2009-2011, 524,880 frames (`train_2009_2011.txt`) | `68a9a5d` | **Stopped at 16:48 UTC after 32 of 100 epochs. Rerun from scratch.** |
| All addresses #1 | `ex27-b-all-s42` | All 274 training addresses | `68a9a5d` | **Stopped at 16:48 UTC after 31 of 100 epochs. Rerun from scratch.** |

- Both sample 5,688 samples an epoch (Framing A's budget, `training.epoch_samples`).
- Both are validated on 800 val samples, with the sync check on the benchmark test clip.
- Latents are encoded on first use into a shared latent cache.
- They ran at about 9.5 minutes an epoch (Framing A #1: about 6), so 100 epochs take about 16 h
  each. The latent cache they filled (6.8 GB) stays in the character's folder, so the rerun encodes
  less on the fly and should run a little faster.
- **Their checkpoints** (EMA epochs 4-29, unscored) went with Trainer-3. They were not resume
  points: resume is broken (Oliver), and a resumed run would not match an uninterrupted one anyway,
  since `Stage1Trainer.from_checkpoints` starts the EMA and the shape judge from the live weights.
  Their logs are in `{root}/archive/trainer-3/runs/` on Trainer-1 and on the laptop.

**The rule** (EX-27, decided 2026-12-15): a training set is adopted only if
- its run places above both Framing A seeds on the selection clip,
- the test clip does not reverse it,
- and DA-04's held-out addresses read at least as well on sync and the seam.

**Result:** none: the runs were stopped before the end, and nothing was scored. **Rerunning both
from scratch is the first item of the queue** (section 4).

**The launch, as before** (from a committed revision, via the worktree), on Trainer-1, once it is a
g6e again (section 6). On a g6e.2xlarge (one L40S) the two runs go one after the other, about 16 h
each. A g6e.12xlarge runs them side by side. Which type is Oliver's call. Trainer-1 had 238 GB free
on 2026-12-15:
```bash
git -C ../flashlips-character-wt checkout --detach <rev>   # a committed revision; record it in EX-27
cd ../flashlips-character-wt
PY=../flashlips-character/.venv/Scripts/python.exe         # the venv lives in the main checkout
COMMON=(--config l40s run.character=obama_addr296_stable_a run.seed=42
  training.editor_mask=fixed_lower_head10_raised16
  "training.sync_val_clip={data}/characters/obama_bench_test_stable_a"
  "training.sync_val_references={data}/characters/obama_bench_train_stable_a"
  training.keep_ema_every_n_epochs=5 training.strategy=mixed training.cross_fraction=0.15
  training.cross_reference=blanked training.cross_targets=shape
  training.latent_cache=true training.epoch_samples=5688 training.val_samples=800)
$PY -m scripts.deployment.ec2 train trainer-1 --run ex27-a-2009-2011-s42-r2 --gpu auto -- \
  "${COMMON[@]}" training.train_split=train_2009_2011.txt
$PY -m scripts.deployment.ec2 train trainer-1 --run ex27-b-all-s42-r2 --gpu auto -- "${COMMON[@]}"
```
`ec2 train` uploads the working tree it runs in, so it runs from the worktree, never from the
main checkout. Give the reruns new run folders (`-r2` above), since the stopped runs keep theirs;
their plain names stay Addresses 2009-2011 #1 and All addresses #1. Check `df -h /` first: about 30 GB a run. Then chain each run's
scoring with `chain_job.sh` and `score_stage1_run.sh` (section 6).

---

## 4. The work queue on return, in order

Oliver's order (2026-12-15): finish the runs in flight; audio-driven quality first, speed later
(D6); Framing A is the framing; then masks (EX-28).

**Start here.** Each item names what it needs.

1. **Rerun EX-27's two runs from scratch: this is where the work left off.** Use the command in
   section 3. They take about 16 h each on an L40S; Trainer-1 must first become a g6e. Then:
   - score each on the selection clip;
   - pick against both Framing A seeds;
   - if one passes, the test-clip reading (`follow_framing.sh`) and DA-04's three held-out addresses.

   The procedure is in section 6. On a four-GPU type, the two other GPUs are free meanwhile for
   other decided work on the addresses.
2. **If an EX-27 run is adopted** (the new best base):
   - **LipsChange on real pairs from its pick** (D8). The code is ready (`96f2a8c`): donors come from the frame's own address.
     - Run EX-33's command with the new character: `train_lipschange --pairs real --config l40s --character obama_addr296_stable_a --reconstruction-checkpoint <the pick's visual_editor_*.pt> --keep-ema-every 2 --seed 42`.
     - Add `--train-split <the run's split> --epoch-samples 5688 --val-samples 750`. That keeps EX-33's budget: 10 epochs of 1,422 steps at batch 4, validated on as many frames as the benchmark's val split.
     - Score it beside its base. Whichever ranks first is the model that runs.
   - **The mouth-code diagnostic** (EX-30, option 1; no training). How much of the base's lips code do head pose and the face's place in the crop predict? A linear fit over the training frames.
   - **Stage 2 on the addresses** with the new base's lips encoder. Decided on 2026-12-08; the data is prepared. It needs Stage 2's splits on `obama_addr296_stable_a` (`prepare_character --stage2-splits-only`) and a training length set for about 220 times more speech. This tests whether Stage 2's drop is a shortage of data (EX-30, option 3).
   - **EX-10's first step** (does the editor copy the reference's mouth?; about a GPU hour), then Framing B looked at again (EX-29).
3. **If neither EX-27 run is adopted:**
   - the same diagnostic and Stage 2 on the addresses still apply to Framing A #1;
   - write down why more footage did not help, from the curves and DA-04.
4. **Stage 2's audio-driven drop** ([EX-30](tickets/experiments/tickets/EX-30-stage-2-s-training-data/README.md)), the open problem. The options listed, none started, are Oliver's call:
   - the diagnostic above;
   - Stage 2 given the edited frame's own code ([EX-13](tickets/experiments/tickets/EX-13-stage-2-conditioning-from-v3/README.md));
   - more footage for Stage 2;
   - and EX-30's own arms: pauses kept or capped, chunks at a random offset, the length in steps.
5. **The hole's shape** ([EX-28](tickets/experiments/tickets/EX-28-the-hole-s-shape/README.md)). The nose cut is not adopted, and no next shape is set. The hole that follows the head's pose but not the jaw (about 30% of the crop) was conditioned on the nose cut not raising the leak; it did, so that hole is unlikely to pay.
6. **Older items, no order set:**
   - the colour experiments at inference ([EX-04](tickets/experiments/tickets/EX-04-lab-colour-harmonisation-after-decoding/README.md), [EX-05](tickets/experiments/tickets/EX-05-source-latents-outside-the-mouth/README.md), [EX-07](tickets/experiments/tickets/EX-07-compositing-where-the-seam-sits/README.md));
   - the gain test on new models ([EX-09](tickets/experiments/tickets/EX-09-can-the-editor-open-the-mouth-wider/README.md));
   - the fp16 VAE ([EX-20](tickets/experiments/tickets/EX-20-an-fp16-vae/README.md), agreed);
   - the open hygiene bugs BUG-14, BUG-15 and BUG-18 ([bugs](tickets/bugs/README.md)).
7. **For Oliver to look at:**
   - EX-33's comparison video: `output/evaluation/ex33/ex33_lipschange_test_cross.mp4`, both LipsChange seeds against their bases on the test clip, cross-driven. The numbers are in EX-33's README.
   - The older videos listed in OVERVIEW's "Open questions".

**Settled (2026-12-15):** the addresses' data was moved to Trainer-1, the one host left.

---

## 5. Where everything is

### The hosts

Usage is in [scripts/deployment/README.md](../scripts/deployment/README.md). Host IDs, addresses and
the SSH key live in the gitignored `.env` (keys listed in `.env.example`), never in the repository.

| Host | Type | Cost (estimate) | Disk free | What lives there |
|---|---|---|---|---|
| Trainer-1 | g4dn.xlarge: 1× T4, 4 vCPU (since 2026-12-15 evening; g6e.2xlarge before) | about $0.53/h | 238 GB of 726 | The address videos (`{data}/obama/25fps`, `raw`); **the addresses prepared on Framing A** (`{data}/characters/obama_addr296_stable_a`) and their records (`{data}/from-trainer-3/obama/`); the benchmark clips and characters; DA-04's held-out addresses; Framing A #1 (`ex29-a-lowerhead-sj15-s42`) and Stage 2 on it (`stage2-ex29a-ema29-s42`, `-s43`); Trainer-2's and Trainer-3's run folders in `{root}/archive/` |

Trainer-2 and Trainer-3 were terminated on 2026-12-15. A new host can be launched from Trainer-3's
machine image (`flash-lips-trainer-2026-12-09`); that is an infrastructure change, Oliver's call.

**Today's model's files,** on the laptop (section "After the halt") and on Trainer-1 in
`{root}/archive/trainer-3/runs/ex33-real-a1-ema29-s42/output/`:
- `lipschange_latest_epoch009.pt` (the same weights as `lipschange_best.pt`);
- `lips_encoder_ema_epoch029.pt`, its base's lips encoder.

Stage 2's checkpoint is in Trainer-1's `stage2-ex29a-ema29-s42`, and on the laptop. `inference/audio_to_video.py` takes them as they are.

**Host facts to know:**
- Capacity is scarce for g6e in the hosts' zone. A stopped host can fail to start with `InsufficientInstanceCapacity` for minutes or, on 2026-12-10, a day. Retry; Oliver wants weekend retries when a host will not start.
- Every host runs an idle watchdog: it stops the host after `EC2_IDLE_STOP_MINUTES` (one day) with no run, job, GPU process or SSH login. A short-lived override goes in `/run/flash-lips/idle-watchdog.override` and ends at the next stop.
- A root disk at gp3's default throughput writes about 130 MB/s. Two address runs at once kept Trainer-3's 99.5% busy, and checkpoint saves took up to 3 minutes of an 11-minute epoch. Raising a disk's throughput is an infrastructure change, Oliver's call.
- Uploading through the VPN runs at about 2.5 MB/s and downloading at 7-14 MB/s. Big data is downloaded or prepared on the hosts themselves.
- Only `EC2_REMOTE_ROOT` and the watchdog's files are ours on a host. `~/.cache` is not ours.
- Runs listed as "NOT FETCHED" in `ec2 status` are old runs whose results the tickets already hold, or failed launches. Their files stay on the hosts' disks.
- Hosts cannot reach each other: the security group admits SSH only from outside ranges. Big copies between hosts go through S3 instead: a temporary bucket of ours, with a bucket policy letting the hosts' instance role use it, deleted afterwards. The network's S3 endpoint makes it free (2026-12-15: 205 GB in about 80 minutes).

### The training data

[docs/data/README.md](data/README.md) is the file list:
- every prepared character, from what it was built and which models trained on it;
- the split files' checksums;
- for the weekly addresses (`obama_addr296_stable_a`), the small files that record their
  construction: the address manifest, the A/V offsets, the screen's rejects, the split by address.

The frames themselves are on the hosts.

### The laptop

- `output/ec2/<host>/<run>/`: fetched logs and reports, and the kept checkpoints (section "After the halt").
- `output/evaluation/da03/scores_*.json`: the merged scores the leaderboard reads (to be rebuilt, section "After the halt").
- `output/evaluation/<ticket>/`: pictures and videos.

All of it is gitignored. The GPU is a 6 GB card for tests and small experiments only.

### The record

- [OVERVIEW](tickets/OVERVIEW.md): every model (name, run folder, commit, host, status, checkpoints kept).
- The tickets: [experiments](tickets/experiments/README.md), [data](tickets/data/README.md), [bugs](tickets/bugs/README.md), [research](tickets/research/README.md).
- [RECIPE](tickets/RECIPE.md), [PIPELINE](PIPELINE.md), [DECISIONS](tickets/research/DECISIONS.md).
- `leaderboard_runs.json`, from which the leaderboard is built.

---

## 6. How to restart

1. **Read** this page, then OVERVIEW's "Running" and "Decided by Oliver" sections and EX-27's
   ticket (its two runs are the first to rerun).
2. **Connect.**
   - Start the VPN.
   - Log in to AWS with `aws-azure-login` (one-hour sessions; there is no AWS CLI, the tool uses boto3).
   - Check `.env` against `.env.example`.
3. **Start only the hosts the first job needs,** from the repository root:
   ```bash
   .venv/Scripts/python.exe -m scripts.deployment.ec2 set-type trainer-1 g6e.2xlarge   # while stopped; Oliver picks the size
   .venv/Scripts/python.exe -m scripts.deployment.ec2 start trainer-1   # retries are manual on InsufficientInstanceCapacity
   .venv/Scripts/python.exe -m scripts.deployment.ec2 status            # GPUs, runs, disk
   .venv/Scripts/python.exe -m scripts.deployment.ec2 setup trainer-1   # after a type change: checks the driver and torch's kernels
   ```
   Trainer-1 is the only host, and it also serves another project's gradio: leave that alone, and
   set it back to g4dn.xlarge when the work is done.
4. **Launch from a committed revision.**
   - Create the worktree once: `git worktree add --detach ../flashlips-character-wt <rev>`. Never edit in it.
   - Launch with `ec2 train` / `ec2 job` from the worktree, or with `scripts/deployment/utils/chain_job.sh` and `chain_train.sh`, which check the revision out there themselves.
   - Record the commit in the ticket and in OVERVIEW's models table when the run launches.
5. **Score a Stage 1 run** on the selection clip (job body `score_stage1_run.sh`; Framing A's clips):
   ```bash
   bash scripts/deployment/utils/chain_job.sh trainer-1 <run> <run>-score <commit> scripts/deployment/utils/score_stage1_run.sh \
       score {out} {python} {data} {root} {data}/characters/obama_bench_select_stable_a \
       {data}/obama/benchmark/25fps/Obama_select.mp4 {data}/characters/obama_bench_train_stable_a <run>
   ```
   Then on the laptop:
   - **Merge.** `bash scripts/deployment/utils/add_scored_run.sh trainer-1 <run>-score <run>` writes `output/evaluation/da03/scores_<run>-no4.json`.
   - **Same weights.** Find the checkpoint files that hold the same weights with `weights_md5.py` on the host.
   - **Add the run.** Add an entry to `docs/tickets/leaderboard_runs.json` (label, plain name, folder, recipe, seed, scores file, `same` pairs). Commit it.
   - **Pick.** Run DA-03's pick pooled with the runs it is compared against:
     ```bash
     .venv/Scripts/python.exe -m flash_lips.scripts.evaluation.pick --runs docs/tickets/leaderboard_runs.json --rule 2026-12-14 \
       --between-process output/ec2/trainer-1/da03-between-a/output/between_process.json \
       --select-matrix output/ec2/trainer-3/da03-matrix-select-a/output/matrix_obama_bench_select_stable_a/matrix.json \
       --test-matrix output/ec2/trainer-3/da03-matrix-test-a/output/matrix_obama_bench_test_stable_a/matrix.json \
       --out <pick>.md --json <pick>.json
     ```
     For a test-clip reading, swap the two matrices and give `label=scores.json` pairs instead of `--runs`.
   - **Rebuild the leaderboard** with the same four inputs and commit it separately:
     `python -m flash_lips.scripts.evaluation.leaderboard --rule 2026-12-14 --select-matrix ... --test-matrix ... --between-process ...`
   - **The test-clip follow-up** of a pick is the job body `follow_framing.sh` (`<run> "<pick> <other tags>" a`).
6. **Keep the record current** as AGENTS.md's table says: launch, end, scores, decisions,
   deletions. Date every status.
7. **Stop the hosts when the work is done.** Run `ec2 stop <host>`; `--force` is needed when old
   unfetched runs remain. The disks persist across a stop, so nothing is lost; the watchdog
   otherwise stops a host after a day idle.

**Rules that bite on restart** (all in AGENTS.md):
- Two seeds (42 and 43) for any arm a decision rests on, with the adoption rule written before the runs.
- Pick on the selection clip, report on the test clip.
- Early-stop rules only alert.
- One heavy job at a time on the laptop, threads capped at 8.
- Never `git stash`, `reset`, `checkout --` or `clean` in the shared tree.
- No instance IDs, IP addresses or key names in committed files.

---

## 7. Housekeeping left for the restart

- **The merged scores** in `output/evaluation/da03/` (lost with the laptop's `output/`): rebuild them
  from the scoring runs before the next pick (section "After the halt").
- **Resume is broken** (Oliver, 2026-12-15). One thing seen while checking it: `Stage1Trainer.from_checkpoints`
  starts the EMA models and the shape judge from the live weights rather than reading the EMA
  checkpoints. No ticket yet.
- **The scripts this work used** are in `scripts/deployment/utils/` (`9440532`), so the work
  restarts from the repository alone. The session's scratch copies were temporary.
