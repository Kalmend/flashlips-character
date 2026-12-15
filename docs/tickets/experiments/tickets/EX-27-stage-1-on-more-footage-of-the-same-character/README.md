# EX-27: Stage 1 on more footage of the same character

| | |
|---|---|
| **Type** | Experiment (Stage 1 runs on a larger training set; variants with a warm-up on other faces) |
| **Category** | Data and generalisation |
| **Source** | Oliver (2026-12-11): one character per model was meant to be the project's advantage; could it cause the leak through overfitting, or slow learning, and would a second character or a simulated face rig help as a warm-up? The evidence below; [COHESION.md](../../../research/COHESION.md) §6 (StyleSync's personalised model, KeySync's leak across published models); [PAPER.md](../../../research/PAPER.md) (the paper's §5 borrows lips poses "across identities"); [DATASET.md](../../../research/DATASET.md) (MEAD, HDTF); [LANDSCAPE.md](../../../research/LANDSCAPE.md) §3.4 and [COHESION.md](../../../research/COHESION.md) §6 (a lip-sync model fine-tuned on one rendered character) |
| **Depends on** | The addresses ([DA-01](../../../data/tickets/DA-01-the-obama-addresses-on-the-trainers/README.md)), held-out addresses as test clips ([DA-04](../../../data/tickets/DA-04-held-out-addresses-as-test-clips/README.md)), the preparation of the 310 training addresses for Stage 2 ([EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md)), the pick rule ([DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md)) |
| **Related** | The fixed mask ([EX-22](../EX-22-the-mask-must-not-tell-the-mouth/README.md)), the alignment ([EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md)) and the larger hole ([EX-25](../EX-25-a-larger-hole/README.md)), whose Stage 1 runs are the next training batch; the seamless face ([EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md)); comparison videos ([EX-26](../EX-26-comparison-videos-that-show-where-models-differ/README.md)) |
| **Baseline** | Union hole #1 and #2 (`ex22-stage1-fixed`, `ex22-stage1-fixed-seed43`), trained on `obama_bench_train` |
| **Estimate** | The preparation is shared with Stage 2 (about 15 h on one L40S and about 117 GB on Trainer-1, by EX-02's estimate). Then a pair of Stage 1 runs per training set, about 10 h each at Union hole #1's length |
| **Status** | In progress (2026-12-15): Oliver chose the training sets: 2009-2011 against all years, one seed each, at today's budget, sampled from the larger set. The reference comes from the frame's own address. The addresses are screened, identity-checked and prepared (`obama_addr296_stable_a`: 1,408,193 frames of 296 addresses; 99 training addresses in 2009-2011, 290 in all). Addresses 2009-2011 #1 and All addresses #1 trained on Trainer-3 from 11:49 UTC (`68a9a5d`) and **were stopped at 16:48 UTC after 32 and 31 of 100 epochs, by Oliver: the hosts halt to save costs. Both are to be rerun from scratch when work resumes** ([the status at the halt](../../../../STATUS_AT_HALT.md)) |

## Motivation

**The footage is small, and the models memorise it.** Every Stage 1 model trains on `obama_bench_train`: 7,104 frames, about 4.7 minutes of one speech. Union hole #1's log (`output/ec2/trainer-2/ex22-stage1-fixed/train.log`):

| Epoch | Training loss | Validation loss |
|---|---|---|
| 0 | 91.8 | 75.1 |
| 33 | 50.7 | 57.1 (the lowest) |
| 99 | 41.7 | 59.1 |

After epoch 33 the training loss falls by 18% more, and the validation loss rises by 3.5%. That is the model memorising its training frames. It is also why every checkpoint the pick ranks high comes from epochs 27 to 39 ([DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md)). The validation frames, the test clip and the selection clip all come from the same speech, with the same room, light, suit and camera. So these numbers cannot show how far a model has fitted that one session.

**The leak comes from the training task, not from the single character.** In self-reconstruction, the face around the hole always belongs to the same frame as the mouth, so any cue in it is a free answer. Models trained on many people leak too: KeySync's LipLeak, the share of frames that open the mouth on silent audio, is 0.16 to 0.66 across six published editors ([COHESION.md](../../../research/COHESION.md) §6). One character makes such a cue more exact (for one face, a given cheek shading always goes with the same mouth), so it may strengthen the leak. By how much is not measured.

**The muted mouth has one published parallel.** After personalised training on one video, StyleSync's mouth opens less than its general model's: Syncconf 8.25 → 7.26, with lip landmarks closer (LMD 1.47 → 1.15) ([COHESION.md](../../../research/COHESION.md) §6). The paper does not say why.

**The model's size does not depend on its training set.** The architecture sets it. A model warmed up on other faces and fine-tuned on the character is as small, and as single-character, as one trained on the character alone. The FlashLips paper trains across identities: its §5 borrows lips poses "across identities" ([PAPER.md](../../../research/PAPER.md)); training on one character is this project's own choice, and it stays until an experiment shows it is worse.

**More footage costs less training time than it seems.** A run's compute depends on its length, not on the size of the training set. Union hole #1's 100 epochs are about 570,000 samples (356 batches of 16 per epoch), about 10 h on Trainer-2. The same run on more footage sees fewer repeats, not more work. The costs are the preparation, the disk, and possibly longer runs, since a model that does not start memorising at epoch 30 can keep improving.

## Why it is parked (Oliver, 2026-12-11)

The experiments in flight and the next ones on the roadmap are about the training task (the mask, the alignment, the hole, the cross samples, the gain). They are fast on 4.7 minutes, and each changes one thing against the same baselines. Switching the footage now would break the comparison with every model trained so far.

**When to decide:** before the next batch of training runs (the Stage 1 runs of EX-24 and EX-25). The inference-only diagnostics that come before them do not depend on the training footage. The signal to switch is that the experiments stop beating Union hole #1, EMA epoch 29: then the footage is the limit.

**What the cost is then:** a pair of baseline runs on the new footage, and the preparation, which Stage 2 needs anyway.

**What carries over from the experiments on 4.7 minutes:** the mask's shape, the alignment, the hole's size, the cross samples and the gain change the training task, so their conclusions should hold on more footage. The best epoch (about 30) and anything that mainly fights memorising may not. So their tickets record why a change works, not only its tuned numbers.

## What changes (when it is taken up)

1. **The training sets:**
   - about an hour of the training addresses (about 15 of the 310) with the 4.7 minutes;
   - all 310 training addresses (20.1 h) with the 4.7 minutes.

   With the current 4.7 minutes, that gives three points on how much footage matters. The 77 held-out addresses stay out of both.
2. **Runs:** the recipe of the model current at that time, at two seeds per training set. They start at Union hole #1's length in samples, and run longer if the validation loss is still falling at the end. The split must not let neighbouring frames of one address fall on both sides of training and validation ([BUG-20](../../../bugs/tickets/BUG-20-the-videos-of-a-character-run-into-each-other/README.md) tracks which video a frame comes from).
3. **Scoring** with the pick rule on the selection clip, and reported on the test clip and on DA-04's held-out addresses. Both kinds are needed: the speech's own clips favour models trained on that speech, and the held-out addresses favour models trained on many sessions.
4. **Variants, chosen when the ticket is taken up:**
   - **A warm-up on other faces, then a fine-tune on the character:** HDTF, or one MEAD actor (about 39 minutes per camera view and 8 emotions, so more extreme mouth shapes; [DATASET.md](../../../research/DATASET.md)). Their licences need checking; MEAD states none. The deployed model keeps its size.
   - **A warm-up on a second character or a simulated face** (Oliver's idea). Another real face adds a general sense of mouths, but not a fix for the leak. A rendered face can add something real footage never has: the same frame with a different mouth, so the cross-driven case gets a correct answer to train against. Today the cross samples either copy the reference's mouth (Cross-share 100%) or are judged by the mouth's shape alone (the Shape-judged runs, [EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md)). The risks:
     - Rendered skin, teeth and mouth interiors look different from video. A model fine-tuned on one rendered character produced nearly black mouth interiors ([COHESION.md](../../../research/COHESION.md) §6; [LANDSCAPE.md](../../../research/LANDSCAPE.md) §3.4).
     - When the jaw opens, the chin and cheeks move outside the hole too.
     - A convincing rig is a project of its own.

     So a rendered face would only be used for the warm-up or as a small share of the data, and it needs a research ticket first.

## Done when

- [x] Oliver decides, before the next batch of training runs, whether and when to switch: not yet. That batch (EX-24's and EX-25's Stage 1 runs) trains on `obama_bench_train`, so that it compares with every model so far (2026-12-11).
- [ ] If taken up: a baseline pair on each new training set, scored with the pick rule and reported on the test clip and on the held-out addresses, against Union hole #1 and #2.
- [ ] The result says whether the footage is what limits the model, and whether the experiments' conclusions held on it.

## 2026-12-14: does it come now? (Oliver)

**Oliver (2026-12-14):** "Since we are already altering the frame, would now be a good time to introduce more training data from different addresses?" His reason is EX-10's: on one session's footage the model can memorise the look and has no need of the reference image.

**Proposed: yes, right after the framing pick, not in the same runs.**
- **The preparation is the same work as Stage 2's data,** which has to be prepared on the chosen framing anyway: the 310 training addresses (20.1 h), about 15 h on one L40S and 117 GB at the 256 crop by EX-02's estimate, more at 320. Done once, on the chosen framing, it serves both. Preparing it on both framings would double it.
- **One change at a time:** the two framings are trained on the 4.7 minutes, so they compare with each other. The footage then becomes its own axis: the chosen framing's recipe on the 310 addresses against its 4.7-minute run, two seeds each. The hour-long middle set is optional.
- **Training costs no more per run:** a run's length is counted in samples (Union hole #1's 100 epochs are about 570,000), not in passes over the footage. It may run longer if the validation loss still falls.
- **What it fixes beyond Stage 1:** Stage 2 trained on 2.8 minutes with almost no pauses, and its mouth closes a quarter as often as the real one ([EX-30](../EX-30-stage-2-s-training-data/README.md)). The addresses have the pauses.
- **What changes in the evaluation:** the benchmark clips come from the session the 4.7 minutes are cut from, so they favour models trained on it. DA-04's view of the other days' clips becomes the one that shows what the footage buys. The 77 held-out addresses, DA-04's three among them, stay out of training.
- **Code to check before it runs:** the trainer counts epochs and keeps the EMA of every 5th epoch, so a step budget and step-based checkpoints are likely needed at 256 times the footage; the split by video (BUG-20, done) at 310 videos; the data loader at that size.

## 2026-12-14: scope and cost on Framing A

**Oliver (2026-12-14):** go, "4 is important for diversity". His questions:
- Are all 310 addresses needed?
- Footage from 2009 to 2016 shows him at different ages. Could that make the task too complex and lose what a single-character model gains?
- What would a run's training time be with all 310?

**The footage by year** (the training addresses; 306 of them have trusted audio offsets, EX-02):

| Year | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 |
|---|---|---|---|---|---|---|---|---|---|
| Addresses | 31 | 40 | 39 | 45 | 36 | 36 | 44 | 38 | 1 |
| Hours | 2.6 | 3.1 | 2.4 | 2.7 | 2.2 | 2.1 | 2.6 | 2.3 | 0.1 |

The benchmark clips come from 2010-06-15. DA-04's held-out addresses are from 2010, 2013 and 2016. V

**The years.**
- The model still learns one person: one face, one voice. 
- It generates only the lower face inside the hole. The hair, the eyes and the forehead are the frame's own.
- Across the years the lower face changes a little: greying stubble and deeper lines beside the mouth. The light, the room, the camera and the grade change more. I
- One session teaches the model to paint that session's look. That is DA-04's failure on other days: the mouth "looks like from the training data and is badly blended in" (Oliver).
- Varied sessions force the model to take the look from the reference frame (EX-10). I
- **That needs a code change.** Training draws each frame's reference from one pool for the whole character (`visual_editor_dataset.py`), not from the frame's own address. Across the years, a 2016 frame could get a 2009 reference, and the model would learn to ignore the reference again. The reference must come from the frame's own address, as it does at inference, where it comes from the clip being edited. V (code read)
- **His concern can be tested directly.** Train on the years near the benchmark's, 2009-2011 (110 addresses, 8.1 h), and on all years (306 addresses, about 20 h), at the same budget. The 2010 clips (the benchmark's and DA-04's 2010 address) say whether the spread costs anything near 2010. The 2013 and 2016 addresses say what it buys.

**Training time** (Framing A on one L40S: Framing A #1's 100 epochs, 35,600 steps of 16, took 11.3 h, about 50,000 samples an hour):

| Budget | One L40S | Each frame seen |
|---|---|---|
| Today's, 570,000 samples | 11 h, whatever the footage | 100 times on the 4.7 minutes; 0.8 on 2009-2011; 0.3 on all years |
| One pass over 2009-2011 (0.73 M frames) | about 15 h | once |
| One pass over all years (1.81 M frames) | about 36 h | once |

- **The first runs keep today's budget,** so they compare with Framing A #1 and #2 on the same budget (D1).
- **A longer run may pay.** A model that no longer memorises may keep improving past the budget. The validation loss at the end of the first runs says whether to try 2-3 times the budget.
- **Several GPUs:** `ec2 train --gpus N` runs the Stage 1 trainer under DistributedDataParallel. On Trainer-3's four GPUs a run takes about a quarter of the time if the loader keeps up. But four batches of 16 change the effective batch, so this is a recipe change to test first, or the batch per GPU drops to 4.

**Preparation** (EX-02's estimate at 256 for the 310: about 15 GPU hours and 117 GB):
- The 2009-2011 subset is about 40% of that.
- On Trainer-3's four GPUs at once (711 GB free), all of it takes about 4 h of wall time.
- Stage 2 needs it too, for the pauses (EX-30).

**Before it runs** (about a day of code):
1. **The reference from the frame's own address** (above).
2. **A step budget and step-based checkpoints and EMA saves.** One epoch over all years is 113,000 steps, about 36 h.
3. **The loader and the latent cache at 1.81 M frames.**
4. **The validation split by address at 306 videos** (BUG-20's split by video, done).
5. **A screening pass** over the addresses for cutaways and other faces, as DA-04's: 56 min of CPU for 79 videos, so about 3.7 h for 306.

## 2026-12-15: decided (Oliver)

- **The training sets** (the recommendation, "agree"): 2009-2011 (110 addresses, 8.1 h) against all years (306 addresses, about 20 h), one seed (42) each, at the same budget. All 306 are prepared once; the 2009-2011 set is a list of addresses drawn from it.
- **The budget samples the larger set, it does not use all of it** ("we will sample from the larger set, not use everything"). The first runs keep today's 570,000 samples (35,600 steps of 16), about 11 h on one L40S, so they compare with Framing A #1 and #2. Each frame is then seen about 0.8 times on 2009-2011 and 0.3 times on all years.
- **The reference comes from the frame's own address** ("in final actual use the reference frame will be the actual mouth position and the driver will be audio so it makes sense for reference frames to be from the same video"). At inference the reference is a frame of the clip being edited, so in training it is drawn from the same video as the frame. The age, the light and the room then come from the reference, which the model must read, instead of being averaged out. Recorded in [DECISIONS.md](../../../research/DECISIONS.md).

**Adoption rule (set before the runs).** The incumbent is Framing A's 4.7 minutes (#1, #2). A training set is adopted only if its run places above both Framing A seeds by DA-03's rule (version 2026-12-14, Framing A's thresholds) on the selection clip, the test clip does not reverse it, and on DA-04's held-out addresses (2010, 2013, 2016) it reads at least as well on sync and the seam. Both kinds of clip are read: the benchmark clips come from the 4.7 minutes' own session, so they favour today's models; the held-out addresses favour the varied ones. If one seed is ahead, a second seed (43) is run before adopting.

**Order:**
1. The code: the reference from the frame's own address; a step budget with checkpoints and EMA saves by step; the loader and the latent cache at 1.81 M frames; the validation split by address at 306 videos. With tests.
2. The screening pass over the 306 addresses for cutaways and other faces, as DA-04's.
3. The preparation of all 306 on Framing A, on Trainer-3's four GPUs at once.
4. The two runs, from a committed revision.

## 2026-12-15: the screen

**The addresses with trusted offsets, by year** (EX-02's records, `output/ec2/trainer-1/addr-offsets-3/output/offsets/`; the four untrusted ones left out):

| Year | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 |
|---|---|---|---|---|---|---|---|---|---|
| Trusted addresses | 31 | 40 | 36 | 44 | 36 | 36 | 45 | 37 | 1 |

So the 2009-2011 set is 107 addresses, not 110: three of 2011's are untrusted. **V**

**Four addresses are the Vice President's,** by their names: `20160709_VPOTUS_Weekly_Address_HD`, `20160730_VPOTUS_...`, `20161029_VPOTUS_...` and `20161119_VPOTUS_...`. Their offsets are trusted, so they are among the 306. The screen counts faces, it does not tell whose they are, so their contact sheets are checked by eye; if another person speaks, they leave the training set (302 addresses). One more, `20160702_Weekly_Address_w_B_roll_HD`, has cutaways by its name; the screen's shot detection should find them. **I**

**The run:** `ex27-screen` on Trainer-1, CPU only, from `e88bc1d`, 03:56-07:40 UTC (13,427 s): `obama_dataset screen --ids <the 306>`, as DA-04's screen (shots, faces once a second, a clean sample: one large frontal face). Records, table and contact sheets in the job's output on Trainer-1 (401 MB); the table and the flagged addresses' sheets are on the laptop (scratch).

**What it found** (71,329 samples, one a second):

| | Frames | Hours |
|---|---|---|
| The 306 addresses | 1,779,504 | 19.77 |
| In clean stretches (one large frontal face, within one shot) | 87.6% | 17.32 |

- Samples that are not clean, by the first reason: no face 4,886 (title cards, b-roll), a cut or fade 1,754, two or more large faces 1,669, the head turned too far 132, a small face 5.
- The share of an address's frames in clean stretches: median 90%, the 10th percentile 85%.
- **Seven addresses have no clean stretch to speak of** (0-1% clean): two people in every sample. The four Christmas addresses (`122212`, `122510`, `122513`, `122515`: the President and the First Lady), `20161224_Weekly_Address_HD`, `20160514_Weekly_Address_HD` and the Vice President's `20160730_VPOTUS_Weekly_Address_HD`.
- **The Vice President's other three addresses** (`20160709_`, `20161029_`, `20161119_VPOTUS_Weekly_Address_HD`) read 86-93% clean: one large frontal face, which their contact sheets show to be his. **V**
- **The screen does not tell whose face it is.** `041313_WeeklyAddress` reads 61% clean, and its contact sheet shows a woman speaking alone for much of it (a guest speaker). Any address with a guest would pass the same way. **V**

**Decided by the main session (data cleaning within the agreed screen):**
- **Ten addresses are left out whole** (`quarters/excluded.txt`): the Vice President's four and the six other addresses with no clean stretch. **296 addresses, 1,715,788 frames (19.06 h), are prepared.** Left out before preparation rather than by frame, so their frames are never cropped and stored.
- **Every other frame outside a clean stretch is left out by frame:** `address_splits rejects` (`603b9c7`) lists them for `address_splits split --exclude-frames`, matched to the character's frames by their source index.
- **An identity pass before the splits:** each clean stretch's sampled faces compared with Obama's (InsightFace's recognition model, cosine similarity with the mean of the benchmark clip's faces); a stretch whose median is below a threshold is left out whole. Its results are in "the identity pass" below.
- DA-04's three held-out addresses (2010-04-10, 2013-07-27, 2016-11-24) are not among the 306, nor any of the 77 held-out addresses (the screen records mark none as held out).

## 2026-12-15: the code (`232f7f7`)

Written by a subagent, reviewed and tested by the main session (the affected test files: 282 passed, 10 skipped; the subagent's full suite: 1621 passed, 32 skipped).

- **The reference from the frame's own video** (D7). The dataset groups the reference pool by video (`character_metadata.frame_videos`) and draws each frame's reference from its own video's references. The pool is selected per video (200 per address). A character prepared from one video draws exactly the references it drew before: checked on `obama_bench_train`, `_select` and `_test`, all splits, and in a test. The cross samples' partner frame is the sample's reference, so it comes from the same video too. A validation address held out whole has no training frames, so its references are its own frames, at least 1 s from the frame they serve.
- **Fixed-length epochs:** `training.epoch_samples=5688` draws 5,688 samples of the training split per epoch (356 steps of 16, as Framing A's epochs), none twice within an epoch, afresh each epoch from the seed and the epoch's number. The cosine schedule, validation, the EMA saves and the epoch-named checkpoints keep their meaning, so "EMA epoch 29" is the same budget as Framing A's. `training.val_samples` validates on a fixed subset spread over the validation addresses.
- **The splits by address** (`tools/address_splits.py`): whole addresses held out for validation, the same for both runs; `subset --years 2009 2011` writes run (a)'s training split (`training.train_split=train_2009_2011.txt`).
- **Framing A's hole kept:** `preprocessing/borrow_editor_mask.py` gives the new character `obama_bench_train_stable_a`'s exact region. The frames whose mouth-and-jaw hull leaves it are listed and left out of every split (`--exclude-frames`); the dataset refuses them otherwise. Their count is known after preparation.
- **Scale:** frame lists as arrays, landmarks and blendshapes memory-mapped across the loader's workers (each held 3.5 GB before), the latents written to memory-mapped files (they needed about 59 GB of RAM before), landmarks and audio appended in place.

**Decided by the main session (engineering, not Oliver's):**
- **No precomputed latents for these two runs.** Measured on Trainer-2's L40S (job `ex27-vae-bench`, from `e88bc1d`): the VAE encodes 135-139 images a second in fp32 at 256 px, at any batch size. Precomputing all 1.81 M frames (plain, masked, and both flipped: 7.2 M encodes) would take 15-26 h of GPU and 59 GB. A run samples only 570,000 frames (0.3 per frame), so encoding on the fly (target, masked target, reference: about 50 images a step) costs about 0.37 s more per step: a run takes about 17 h instead of 11 h, run side by side. The latents are the same (the VAE's mean in fp32; precomputed ones are that rounded to fp16). If the addresses become the training set, precomputing pays from about the fourth run.
- **Validation:** two addresses per year held out (16 addresses), `training.val_samples=800` (50 per address), about Framing A's 750 frames. Run (a) trains on the 99 training addresses of 2009-2011 (106 prepared, one of them the Vice President's, six held out; "the identity pass" below).
- **Where:** the 25 fps copies are on Trainer-1 only, which has one GPU; the two runs train side by side on Trainer-3, which gets its own copies (below) and the offset records. Preparation on one GPU would take about 15 h for the faces, 5.4 h for the blendshapes and 2.4 h for the per-address pools.

**Left open:**
- **Parallel preparation:** `prepare_character` appends videos one after another, so it uses one GPU. Preparing four quarters on four GPUs and merging them would take about 6 h instead of about 23 h, but needs a merge tool (written since, below).
- **The screen's findings:** stretches with other faces (b-roll) or the Vice President are left out by frame (`--exclude-frames`) or by address, once the screen's table and sheets are read.
- **LipsChange at this scale:** its real-pair donor table was all against all (hours at 1.5 M frames) and drew donors from any address. Done in `96f2a8c` (2026-12-15): a frame's donors are frames of its own video, the table is built video by video (about 0.4 s per 4,300-frame address on the laptop), and `train_lipschange` takes `--train-split`, `--epoch-samples` and `--val-samples`, so it can run on the addresses at the benchmark's budget. With one video the donors are bit-identical to before. EX-27's runs do not use it.

**Decided by Oliver (2026-12-15):**
- **A latent cache filled on first use** ("we can just cache them on first encounter, no?"): each latent the training encodes is kept on disk, per character, and read back the next time the frame comes up, in this run or a later one. It pays mostly through the references: the pool's 61,000 frames are each drawn about 9 times per run, so after the first epochs they come from the cache. The targets rarely repeat within the all-years run (0.3 times per frame), so these two runs take about 15 h instead of 17 h; later runs on the same data find more in the cache and come closer to 11 h. Written in `98b92bd` (`training.latent_cache=true`).
- **The merge tool, so that preparation uses four GPUs** ("yes why not. New tool we can use later"): the 306 addresses are prepared as four quarters at once, then merged into one character. The quarters are ordinary preparations, so they start once the videos are on Trainer-3 and the screen is read; the tool is needed only at the end. Written in `98b92bd` (`preprocessing/merge_characters.py`).

## 2026-12-15: the videos on Trainer-3

The copy through the laptop was too slow: about 200 KiB/s host to host, 2.0 of 33.5 GB after 2.5 h. It was stopped. The 21 copies that had arrived whole were kept (MD5 equal to Trainer-1's), the partial ones deleted.

Trainer-3 makes its own copies instead, as DA-01 made Trainer-1's: it downloads the 306 addresses from the White House archive (all 306 came from there, none from YouTube) and re-encodes them to 25 fps with the same settings (libx264 `veryfast`, CRF 18, 4 threads a file) and the same ffmpeg build (n8.1.4-4-g49be4137df-20261206; the `ffmpeg` and `ffprobe` binaries have the same SHA-256 on both hosts). The archive index came from Trainer-1. Job `ex27-addr-get` on Trainer-3, CPU only, from `98b92bd`, 07:14-07:57 UTC: the download in about 4 min (43 GB), the encode in 2,479 s, 306 ok, none failed.

**The check against Trainer-1's copies:**
- The downloaded originals are the same files (MD5), and both hosts have the same CPU (AMD EPYC 7R13).
- **Every one of the 306 copies has the same frame count and duration on both hosts** (ffprobe), so the screen's frame numbers, read from Trainer-1's copies, hold for Trainer-3's. The audio streams are the same bit for bit.
- **The video streams differ** for the 289 copies Trainer-3 encoded (the 17 that came through the laptop are Trainer-1's). The encodes are reproducible: a full re-encode of `011913_WeeklyAddress` on Trainer-3 gives its copy's stream exactly, and a 20 s test encode gives the same stream on both hosts. The x264 settings written into the files are the same, so the difference lies in how Trainer-1's copies were made on 2026-12-07, which is not recorded. The difference is at the level of compression (the file sizes differ by 0.002%); every frame of EX-27's character comes from Trainer-3's copies. **V**

## 2026-12-15: the preparation

**Four quarters, two at a time per GPU** (`prep_quarters.sh` in this folder; the address lists in `quarters/`): each quarter is `prepare_character` on its addresses' 25 fps copies with Framing A's crop (stable points, 256 px, scale 0.8, offset (0.021882, -0.063805)) and the addresses' audio-video offsets, without splits or a reference pool, then `extract_blendshapes`. The quarters are consecutive runs of the 296 addresses in sorted order, each about 4.75 h of video (76, 76, 72 and 72 addresses), so that the merge equals one preparation (the merge tool's assessment).

| Job | Quarters | GPU | Commit | Status |
|---|---|---|---|---|
| `ex27-prep-q12` | 1, 2 | Trainer-3, GPU 3 | `e90c46b` | Finished 08:07-11:18 UTC, exit code 0 (about 54 frames a second per quarter once both ran) |
| `ex27-prep-q34` | 3, 4 | Trainer-3, GPU 0 | `e90c46b` | Finished 08:26-11:39 UTC, exit code 0 |

Each quarter takes about 5 h for the faces and audio, then its blendshapes. Next, one CPU job, `build_character.sh` in this folder (`93a1cdc`; each step skipped if its output exists): the merge (`merge_characters --move` into `obama_addr296_stable_a`), the hole borrowed from `obama_bench_train_stable_a`, the screen's and the identity pass's rejects (`address_splits rejects`), the splits by address (two per year for validation, seed 42, no test addresses, a random reference pool), the 2009-2011 subset and `prepare_character --validate-only`; then the two runs. No Stage 2 splits: EX-27's runs are Stage 1 only.

## 2026-12-15: the identity pass (`c8c8458`)

**What it is:** `obama_dataset identity` (`tools/video_identity.py`, written by a subagent, reviewed and tested by the main session: 85 passed). For each clean sample of the screen, InsightFace's recognition model (`buffalo_l`, `w600k_r50`) embeds the face that overlaps the screen's box, and takes its cosine similarity with a reference: the mean embedding of `Obama_train.mp4`'s faces, one frame in 25 (291 frames). A clean stretch's median similarity says whose it is; `address_splits rejects --identity-dir` leaves out every stretch whose median is below `video_identity.MIN_SIMILARITY` (0.35). Job `ex27-identity` on Trainer-1's GPU, from `c8c8458`, 08:29-08:54 UTC, over the 306 addresses; the records are copied to Trainer-3 (`{data}/obama/identity`).

**What it found** (the 1,260 clean stretches, 17.32 h):
- **The medians fall into two groups with an empty gap between them:** 51 stretches below 0.1, none from 0.1 to 0.4, and 1,207 from 0.72 up (1% of them at 0.77 or below, the median 0.84). The two stretches in between are graphics over Obama's face (below). The threshold, 0.35, lies in the gap. **V**
- **The 51 low stretches are other people:**
  - the Vice President's four named addresses (left out whole already);
  - **four more of the Vice President's addresses whose names do not say so:** `120410` (2010; its title names him), and `010315`, `041115` and `090614` (2015, 2015 and 2014; their titles name the subject only; their contact sheets show him); **V**
  - `051014`, the First Lady (by its title);
  - `041313`, the Sandy Hook victim's mother (by its title and its contact sheet); **V**
  - two stretches of `20090314_Weekly_Address`, 10 s (not checked by eye).
- So **six of the 296 prepared addresses are someone else's throughout** (their medians between -0.02 and 0.03). They stay in the character, and all their frames are rejected: 1,617 s, with 20090314's 10 s about 40,700 frames, or 2.4% of the 296. One of them, `120410`, is from 2010: run (a)'s set has 105 addresses with frames, run (b)'s 290.
- **The splits draw validation addresses only among those with frames left** (`46861d8`, `address_splits split`). Before, an address whose every frame was rejected could be drawn for validation, and its year would have had one validation address short. Such an address now has the role `none` and is listed in the record's `videos_without_frames`.

**Graphics over the face, which neither the screen nor the identity pass removes:** some addresses lay a translucent chart or text card over the President while he speaks, faded in without a cut. The face is still found under the graphic, so the screen counts the samples clean. Seen on the contact sheets:
- `20160604`: 54-57 s (its own stretch, median 0.49), 76-82 s and 88-89 s (inside a longer stretch);
- `20161008`: 34-41 s (inside a stretch) and 112-119 s (its own stretch, median 0.68). **V**

Under a heavy graphic the similarity drops to 0.42-0.69, but a turned head of Obama's reads 0.72 (`021316`, 97-99 s, yaw +24, by eye), so no threshold on the similarity separates them. **V**

**Their extent:** 41 samples of the clean stretches read between 0.35 and 0.7, 39 of them in 2016's addresses, in nine addresses in all. That is about 40 s of 17.3 h, under 0.1% of the frames, and none in 2009-2011 but one sample in 2010. A lighter graphic may read above 0.7 and is not counted. **I**

**Decided by the main session:** the graphics are kept and the threshold stays at 0.35, which is set for other speakers. Run (b)'s training set carries this ~0.1% and run (a)'s does not, far below the difference the two runs test. If the addresses become the training set, a detector for change across the frame outside the face, within a shot, would remove them.

## 2026-12-15: the build

**The job:** `ex27-build` on Trainer-3, CPU only, from `d26cbf8`, 11:39-11:46 UTC, exit code 0. It ran `build_character.sh`: the merge, the borrowed hole, the rejects, the splits, the 2009-2011 subset and `--validate-only`, which passed. The outputs of the screen (`ex27-screen`) and the identity pass (`ex27-identity`) are on the laptop, in `output/ec2/trainer-1/` (gitignored). **V**

| `obama_addr296_stable_a` | Frames | Addresses |
|---|---|---|
| Prepared | 1,408,193 (15.6 h) | 296 |
| Rejected by the screen and the identity pass | 72,017 (5.1%), 32,137 of them for identity alone (36 stretches in 7 videos) | |
| Whose mouth-and-jaw hull leaves the borrowed hole | 2,663 | |
| Training split, all years | 1,267,646 | 274 with frames (290 with frames, less 16 for validation) |
| Validation split | 67,960 (800 drawn: `training.val_samples`) | 16, two per year |
| Training split, 2009-2011 (`train_2009_2011.txt`) | 524,880 | 99 |
| The reference pool | 58,000 frames, 200 per address with frames | 290 |

**Preparation keeps 82% of the 296 addresses' 1,715,788 frames,** and 88.9% of the 1,539,365 frames in the screen's clean stretches (the median address keeps 91%, the worst 57%). **V**
- **The cause is preparation's detection threshold:** a frame whose face is detected with a score below 0.8 (`MIN_FACE_CONFIDENCE`) is not prepared. The screen counts such a sample as clean, and records its score. 11.1% of the clean samples score below 0.8, which matches the 11.1% of clean frames lost, address by address (`071010`: 34% of its clean samples weak, 34% of its clean frames lost; `061315`: 39% and 38%). Resolution does not explain it (720p and 1080p addresses alike). The benchmark's characters lost none of their frames. **V**
- **The addresses' detection scores sit at the threshold:** median 0.847, the 10th percentile 0.798. Weak samples come in short runs scattered through the stretches, not whole shots, and a little more often with the head turned (10% at yaw below 5°, 16% at 15-25°). **V**
- **The loss does not favour any mouth:** job `ex27-score-mouth` (Trainer-3, CPU, from `68a9a5d`, 11:51-11:57 UTC, scratch script) ran preparation's detector on every 15th clean frame of six addresses (2,602 frames, four of them among the worst): the score's correlation with the mouth's opening is -0.03, the median opening of weak and kept frames 0.110 and 0.109, and the weak share flat across the opening's quintiles (25-31%). So the runs lose about one clean frame in nine, nearly at random, and no change is made. **V**

## 2026-12-15: the runs

Framing A #1's flags (`--config l40s`, the lower head, Shape-judged 15%, the EMA of every 5th epoch kept, the sync check on `obama_bench_test_stable_a`) with `run.character=obama_addr296_stable_a`, `training.latent_cache=true`, `training.epoch_samples=5688`, `training.val_samples=800`, and the sync check's references from `obama_bench_train_stable_a` (`training.sync_val_references`), both from `68a9a5d` on Trainer-3, `--gpu auto`. Trainer-3 had 419 GB free.

| Name | Run | Training split | Seed | Started | Status |
|---|---|---|---|---|---|
| Addresses 2009-2011 #1 | `ex27-a-2009-2011-s42` | `training.train_split=train_2009_2011.txt` (99 addresses, 524,880 frames) | 42 | 11:49 UTC | **Stopped (2026-12-15, 16:48 UTC) after 32 of 100 epochs, by Oliver: the hosts halt to save costs, and the runs take too long. To be rerun from scratch** (not resumed). It ran at about 1.0 s a step (Framing A #1: 0.72 s; the encoding on the fly), about 9.5 min an epoch with validation and saves |
| All addresses #1 | `ex27-b-all-s42` | `train.txt` (274 addresses, 1,267,646 frames) | 42 | 11:49 UTC | **Stopped (2026-12-15, 16:48 UTC) after 31 of 100 epochs, by Oliver, as above. To be rerun from scratch** |

**Stopped (Oliver, 2026-12-15, 16:48 UTC):** "the two runs must be cancelled, unfortunately they take too long"; the hosts halt to save costs. They are to be **rerun from scratch** with the same command, not resumed (Oliver: resume is broken). Their checkpoints (EMA epochs 4-29 and the latest epoch, 17 GB a run) stay on Trainer-3 unscored; the latent cache they filled (`obama_addr296_stable_a/latents`, 6.8 GB) stays too, so the rerun encodes less on the fly. **V**

**The saves are slow because Trainer-3's root disk is at its write limit** while four runs share it: 131 MB/s written, 99.5% busy, nothing read (the frames come from memory), measured at 12:19 UTC. A 730 MB checkpoint took up to 67 s to save. A faster volume is an infrastructure change, Oliver's to make. **V**

The adoption rule is above (2026-12-15: decided): a training set is adopted only if its run places above both Framing A seeds on the selection clip, the test clip does not reverse it, and DA-04's held-out addresses read at least as well on sync and the seam. If one is adopted, LipsChange on real pairs is fine-tuned from its pick and scored beside it, and whichever ranks first runs ([D8](../../../research/DECISIONS.md#d8-the-model-that-runs-is-whichever-ranks-first-base-or-lipschange)). On these runs' footage the real pairs' donors come from the frame's own address (D7; `96f2a8c`), and the run takes the benchmark's budget: EX-33's 10 epochs of 5,688 samples (`--epoch-samples 5688`), validated on 750 frames (`--val-samples 750`).
