# EX-29: A crop with room below the chin

| | |
|---|---|
| **Type** | Experiment (the data prepared again at two crop framings, and a Stage 1 run on each) |
| **Category** | Data and the crop |
| **Source** | [EX-09](../EX-09-can-the-editor-open-the-mouth-wider/README.md), step 2 (the chin is below the crop on every clip) and step 3 (more margin below the chin, set aside); [EX-28](../EX-28-the-hole-s-shape/README.md) ("Why the chin is not in the crop"); [RS-06](../../../research/tickets/RS-06-the-hole-s-shape/README.md) §2 (LatentSync's crop leaves room below the chin); Oliver (2026-12-12): rework the crop soon. At the right moment, lock in the best choices with the current crop, then change only the crop, both ways, check the quality and choose; the leaderboard resets after that and is no longer comparable |
| **Depends on** | The choices locked in on today's crop: the seamless face ([EX-19](../EX-19-a-seamless-face-without-a-muted-mouth/README.md)), the alignment ([EX-24](../EX-24-an-alignment-that-ignores-the-mouth/README.md)), the hole ([EX-25](../EX-25-a-larger-hole/README.md)); the pick rule ([DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md)) |
| **Related** | The hole's shape ([EX-28](../EX-28-the-hole-s-shape/README.md): a hole that closes around the chin needs this crop), compositing ([EX-07](../EX-07-compositing-where-the-seam-sits/README.md)), more footage ([EX-27](../EX-27-stage-1-on-more-footage-of-the-same-character/README.md): another re-preparation) |
| **Baseline** | The model locked in on today's crop |
| **Estimate** | Code: the template's placement as a setting, and the crop size through preparation, latents and the models (to check). Then, per framing: the training character, the selection and test clips and DA-04's clips prepared again, and a Stage 1 run (about 10 h); both framings at once on Trainer-3 |
| **Status** | Agreed (2026-12-12). When: once today's crop's best choices are locked in, before Stage 2's data. Both crops are fitted on EX-24's stable points (Oliver, 2026-12-12). The data of both framings is prepared. Both train with a hole made from the face outline, not the Rectangle hole (Oliver, 2026-12-13): the half-oval and the lower head are coded and measured (`d5b51af`). Oliver picked the lower head (`fixed_lower_head10_raised16`, 2026-12-13). Both framings trained (seed 42), scored on the selection clip and followed up on the test clip. **Decided (Oliver, 2026-12-14): Framing A is the framing, for its speed**; on the held-out addresses its pick also reads the higher sync of the two. Framing A #2 (seed 43) is trained and scored (2026-12-15): DA-03's pick is EMA epoch 44; ranked with Framing A #1 it places lower (its best checkpoint 21st of 58, Framing A #1's 5th-20th), at level sync; the test clip agrees, by less, and shows it closing the mouth less often (MediaPipe: 62% of the driver's closures against 79%). The leaderboard restarts on the two seeds |

## Motivation

**The chin is below the crop in every frame.** The five-point alignment (`face_extraction.CANONICAL_LANDMARKS_5_NORMALIZED`, in the code since its first commit) puts the eyes at 35% of the crop's height, the nose's tip at 55% and the mouth's corners at 75%. That leaves 64 px below the corners. In `obama_bench_train`'s training frames the chin is a median 79 px below them and up to 120 px when the mouth is wide open (rows 256-314 of 256). V. EX-24's stable-points alignment keeps the same placement on average. V

**What that costs:**
- The editor never generates the chin's bottom, so a wider opening shows only down to the crop's edge. I
- Pasted back into the full frame, the jaw below the crop stays the edited frame's. Where the new mouth opens wider or less than the old one, the chin may not meet at the crop's edge (not measured; [EX-07](../EX-07-compositing-where-the-seam-sits/README.md)). I
- No hole can close around the chin, so the hole's shape below the mouth cannot be chosen ([EX-28](../EX-28-the-hole-s-shape/README.md)). V

**Others leave room.** LatentSync anchors on the eyebrows and the nose and puts them at 20% and 40% of its crop's height; for this face its crop ends about 7% of its height below the chin ([RS-06](../../../research/tickets/RS-06-the-hole-s-shape/README.md) §2). V

## The two framings (Oliver, 2026-12-12: both are tried)

Only the crop changes. The alignment, the hole's rule and the recipe are the ones locked in; the fixed region is made again from the landmarks in the new crop by the same rule.

| Framing | The face | What it costs |
|---|---|---|
| **A: 256 crop, smaller face** | about 0.8 of today's size, moved up, so that the chin at its lowest sits about 10 px above the bottom edge | the mouth gets about 20% fewer pixels across |
| **B: 320 crop, today's face** | today's size; the crop grows below the chin (and to the sides, to stay square) | the latent grid grows from 32 × 32 to 40 × 40: every model's input changes size (`models/config.py` `INPUT_SIZE`, `LATENT_SIZE`), and the compute per sample by about 56% |

**Centred on the face's outline, on average** (Oliver, 2026-12-12: "why can't we centre properly if we fix the cropping?"). Over the training frames the alignment holds the nose's base at column 129.5 (sd 2.3 px), while the face's outline is centred at column 120 (median; sd 5.3 px). The outline's centre follows the head's turn (r 0.98 with the share of the face's width on each side of the nose), and the head is turned a little on average: one cheek about 10% wider than the other. V (computed)
- **The constant part a better crop removes:** place the template so that the outline is centred on average. The mirrored hole for flipped samples then costs little. The placement is this character's, as EX-24's stable-points template already is. I
- **The part no crop removes:** a similarity transform cannot undo a turn of the head. When the head turns, the features and the face's edges move against each other, so the crop can hold one of them still, not both. It holds the features: the editor and the fixed hole need the mouth in one place, and the jaw's outline also moves with the opening, which is the leak EX-24 removes. So the hole still covers the outline's spread over the turns (EX-28: a quantile, or the mirrored hole for flipped samples). I

The sizes are estimates (I) from the training frames' chin; the exact placement is fitted on the training split's landmarks, with a margin, since the chin's landmarks lie on the chin line only roughly (Oliver, 2026-12-12, from `output/evaluation/ex28/lower_head.png`).

## When (Oliver, 2026-12-12)

Once the best choices on today's crop are locked in (EX-19, EX-24, EX-25), change only the crop, both ways, check the quality and choose. **The leaderboard resets then:** scores from two crops are not comparable, so the new crop starts its own.

**Before Stage 2's data** (proposed by Claude, agreed by Oliver, 2026-12-12). Stage 2 learns z_lips, which Stage 1's encoder reads from the crop, so Stage 2 trained on today's crop would be trained again on the new one. Work on the pipeline's code does not wait for it.

## How to compare the two framings

- Each against the other on its own selection and test clips, by DA-03's rule, and by eye.
- Against the locked-in model on today's crop only where the reading does not depend on the crop: Sync-C (SyncNet crops the face itself), the mouth's range and the leak against the driver. Image fidelity is read inside each crop and does not compare across crops, until compositing reads it in the full frame. I

## Progress

### 2026-12-12: the code map

Where the crop's placement and size live, read from `dev` at `0d9b119` (a read-only survey, the key points checked by hand).

**The template is a fraction of the crop.** `FaceExtractor` multiplies both templates by the crop's size (`face_extraction.py:145-146`). So `--face-size 320` alone scales the face up 1.25 times and adds no room below the chin. **Both framings need a placement setting:** a scale and an offset applied to the template (about 0.8 and a shift up for A; about 256/320 and a shift for B).

**The placement today:**
- `CANONICAL_LANDMARKS_5_NORMALIZED` (`face_extraction.py:49-55`) and EX-24's `STABLE_LANDMARKS_NORMALIZED` (`data/config.py:60-68`) are module constants. The stable template was fitted by `evaluation/alignment.py target` on `obama_bench_train` and pasted into the config.
- `prepare_character --alignment` chooses between them. No setting carries a scale or an offset.
- `metadata.json` records `face_size` and the alignment's name only. Checkpoints record no crop.

**The size, 256 crop and 32 × 32 latents:**
- Read from one constant (`DEFAULT_FACE_SIZE`): preparation, the audio predictor's dataset, inference.
- Written as literals: the latents' shape (`precompute_latents.py:64-67`), the editor mask's size in the latents, the dataset and the harness (`MaskGenerator((256, 256))`: `precompute_latents.py:161`, `visual_editor_dataset.py:272`, `evaluation/stage1.py:139, 318`), and the editor's input check (`visual_editor.py:307-314`). `models/config.py`'s `INPUT_SIZE` is read nowhere; `LATENT_SIZE` is read once, into unused variables.
- Taken from the tensors: the U-Net (fully convolutional, two 2× pools, no attention, so 40 × 40 works), the lips encoder's mouth crop (resized to 64), the losses, the harness's metrics.
- In pixels, so they shift with the face's scale under A: the mask dilations, the hole's grow and raise (8 and 16 px), `LIPS_MASK_THRESHOLD`, the reference corruption's sigma, the seam bands, and the harness's `CONTACT_ROWS`, `CONTACT_COLUMNS` and `JAW_ROW`.
- No paste-back into the full frame exists yet (`transforms.npy` is saved; `stage1.py` reports `paste_back_ms: None`).

**What fails silently, and what must be avoided:**
- **Fixed:** a frame that could not be read or masked left its latents as zeros, with a warning (`85b664a`). Checked on all three trainers: no character's latents have a zero row for an existing frame.
- **Re-preparing a character in place keeps the old framing's latents and region.** `--clean` leaves `latents/`, `precompute_latents` skips files that exist, and `load_editor_mask` checks the region's digest and the split's, not the crop. So each framing is prepared into a **new character directory**, as EX-24's `obama_bench_*_stable` were.
- `--same-frames-as` refuses another `face_size` (`prepare_character.py:209-211`), which blocks framing B's preparation from today's frame list until relaxed.

**The changes, in order:**
1. **Both framings:** a placement (scale, offset) for the template, as a `prepare_character` setting passed to `FaceExtractor`. Record the template in `metadata.json`. Fit the placement with `alignment.py target`, extended with the outline's centre and the chin's margin.
2. **Both framings:** decide which pixel constants follow the face's scale (the list above).
3. **B only:** the literal sizes read from the frames or the recorded `face_size`; latents of `size // 8`; the editor's check against the recorded size; `--same-frames-as` relaxed for the size; the tests that assert 256.
4. **Optional:** the crop's record in the checkpoint, checked against a clip's by the harness.

### 2026-12-13: the code

All four changes are in the working tree. With no placement given, every crop is today's, bit for bit, and is recorded as such.

**The crop** (`scripts/data/crop.py`):
- A crop is the alignment, a placement (scale, offset), the placed template and the size. The placement moves a template point u to 0.5 + scale · (u − 0.5) + offset, in fractions of the crop's side.
- `prepare_character --placement-scale S --placement-offset X Y` passes it to `FaceExtractor`. `metadata.json` records the crop under `"crop"`.
- A `metadata.json` without `"crop"` reads as the default placement of its alignment at its `face_size`.
- A character takes one crop: appending or saving metadata with another crop is an error.
- `--audio-only`, `--validate-only` and `--stage2-splits-only` take the recorded crop and refuse a crop flag that disagrees with it.
- `face_scale` is the face's size relative to today's crop: 0.8 for A, 1.0 for B.

**The fit** (`evaluation/alignment.py placement`):
- The scale is face_scale · 256 / size.
- The offset puts the face outline's centre (halfway between its leftmost and rightmost points) on the crop's centre column, (S − 1)/2, on average over the training frames.
- It also puts the outline's lowest row at its maximum (or `--chin-quantile`) `--chin-margin` rows above the last row, S − 1.
- It prints the `prepare_character` flags, the placed template and where the face lands. `--out` writes the report as JSON.
- The landmarks move between crops exactly: the least-squares fit commutes with the placement's similarity.

**Pixel sizes measured on the face are scaled by `face_scale`, rounded half up** (unchanged at 1):
- The mouth mask's dilation, 20 px (one 41 × 41 square equals the 5 × 5 kernel dilated 10 times; checked bit for bit on 300 frames). Also its vertical offset.
- The lips mask's dilation, 6 px, and `LIPS_MASK_THRESHOLD`, scaled by face_scale², since it is an area.
- The fixed hole's grow and raise (`FixedRegionShape.scaled`). Under A, `fixed_rectangle_raised16` raises by 13 px. The region's record stores the scaled shape and the crop, and `load_editor_mask` refuses a region made in another crop.
- The reference blur's `sigma_max`, 15 px.

Properties of the image keep their pixels:
- The seam band (the VAE's 8 px bleed).
- `JAW_ROW`, now `JAW_ROWS_ABOVE_EDGE` = 6 rows above the crop's last row at any size.

Not decided:
- `LIPS_MARGIN_PX`, part face and part VAE.
- EX-21's `CONTACT_ROWS` and `CONTACT_COLUMNS`. They should map through the placement (`Crop.from_default_pixels`), and that window would then go into the reports.

**The size:**
- The latents are size // 8 (`VISUAL_EDITOR_CONFIG.VAE_DOWNSAMPLING`). `INPUT_SIZE` and `LATENT_SIZE` are removed from `models/config.py`.
- Every 256 is read from the character's crop. This covers:
  - precompute_latents, which also refuses frames of another size;
  - the Stage 1 dataset, which refuses latents of another size;
  - the audio dataset;
  - the harness;
  - `audio_to_video`.
- The editor takes `input_size` (recorded in its checkpoint; a checkpoint without it is 256) and checks its input against it.
- `--same-frames-as` no longer compares the size.

**The crop in every checkpoint:**
- Stage 1's editor and encoder (EMA included), LipsChange and Stage 2 record the crop in `extra_state`.
- Each of these refuses a checkpoint of another crop:
  - resuming Stage 1;
  - LipsChange's base;
  - Stage 2's lips encoder;
  - the sync validation clip;
  - `evaluation stage1` and `evaluation audio` (the editor, the references, the clip);
  - `audio_to_video`.
- **Every checkpoint trained before this records no crop, and is refused** unless the run says it was trained on the clip's crop:
  - `--allow-unrecorded-crop` for `evaluation stage1`, `evaluation audio`, `audio_to_video`, `train_lipschange` and `train_stage2`;
  - `run.allow_unrecorded_crop=true` to resume a Stage 1 run.

  The scoring scripts in `scripts/deployment/utils/` need the flag to score today's runs.

Tests: `scripts/tests/test_crop.py`.

**Commands** (the fit and the preparation run where `obama_bench_*_stable` are; `{data}` is the host's data root):

1. The fits, on the training split of the stable-points character. The fit prints the line of flags for step 2. B's margin, 12.5, is A's 10 px at B's face scale, so B's crop is A's at 1.25 times the resolution.
   ```
   python -m flash_lips.scripts.evaluation.alignment placement --train {data}/characters/obama_bench_train_stable --crop-size 256 --face-scale 0.8 --chin-margin 10 --out {out}/placement_a.json
   python -m flash_lips.scripts.evaluation.alignment placement --train {data}/characters/obama_bench_train_stable --crop-size 320 --face-scale 1.0 --chin-margin 12.5 --out {out}/placement_b.json
   ```
2. Each framing (`_stable_a` with A's flags, `_stable_b` with B's), for clip in test, select, train, as EX-24's `step3_data_job.sh`, into new directories:
   ```
   python -m flash_lips.scripts.preprocessing.prepare_character --video {data}/obama/benchmark/25fps/Obama_<clip>.mp4 --name obama_bench_<clip>_stable_a --output-dir {data}/characters --alignment stable_points --face-size 256 --placement-scale <scale> --placement-offset <x> <y> --same-frames-as {data}/characters/obama_bench_<clip>
   python -m flash_lips.scripts.preprocessing.extract_blendshapes --name obama_bench_<clip>_stable_a --data-root {data}/characters
   python -m flash_lips.scripts.preprocessing.precompute_latents --name obama_bench_train_stable_a --data-root {data}/characters --editor-mask fixed_rectangle_raised16   # train only
   python -m flash_lips.scripts.preprocessing.prepare_character --name obama_bench_<clip>_stable_a --output-dir {data}/characters --validate-only
   ```
   For B: `--face-size 320` and B's placement, names `_stable_b`. DA-04's clips go the same way.
3. Each run's `training.sync_val_clip` must be a clip of its own framing.

**Checkpoints that record no crop** (reviewed 2026-12-13): every checkpoint trained before the crop was recorded. Stage 1 checkpoints do not record their alignment either, so their crop cannot be inferred: five-point and stable-point editors both exist at 256 px. They are refused unless the caller says they were trained on the frames' crop: `--allow-unrecorded-crop` for the evaluation's `stage1` and `audio`, `train_lipschange`, `train_stage2` and `audio_to_video`, and `run.allow_unrecorded_crop=true` to resume a Stage 1 run. The scoring job bodies in `scripts/deployment/utils/` pass the flag; a checkpoint that records a crop is still checked against the clip's.

### 2026-12-13: the placement fits

Job `ex29-placement-fit` on Trainer-3, from `5902a1a`, on the 5688 training frames of `obama_bench_train_stable` (stable-point crops, 256 px). Reports in `output/ec2/trainer-3/ex29-placement-fit/output/` (`placement_a.json`, `placement_b.json`). **V**

| | A: 256 crop, face at 0.8 | B: 320 crop, today's face | Today's crop (stable points, 256) |
|---|---|---|---|
| `prepare_character` flags | `--face-size 256 --placement-scale 0.800000 --placement-offset 0.021882 -0.063805` | `--face-size 320 --placement-scale 0.800000 --placement-offset 0.022272 -0.063024` | none |
| The outline's centre, mean (sd) | column 127.5 (3.8) | column 159.5 (4.8) | |
| The outline's lowest row: max, p99, median | 245.0, 239.8, 227.2 (last row 255) | 306.5, 300.0, 284.2 (last row 319) | below the last row in every frame |
| Frames with the outline past an edge | 0 | 0 | |
| The highest landmark | row 52.0 | row 65.3 | |
| Mouth width, median | 60.2 px | 75.2 px | 75.2 px |
| Today's crop inside this one | rows 9.3-213.3, columns 31.2-235.2 | rows 11.8-266.8, columns 39.1-294.1 | |

B's placement scale is 0.8 as well: the scale is a fraction of the crop's side, and the face at 256 px in a 320 px crop is 0.8 of it. B is A's field of view at 1.25 times the resolution (A's offset and B's differ by under 0.0008 of the side). The data of each framing is prepared with the commands above.

**The data job:** `data_job.sh` in this folder, one framing per call: for test, select, then train, `prepare_character` with the stable points and the framing's placement `--same-frames-as` the five-point original, `extract_blendshapes`, for the training character `precompute_latents --editor-mask fixed_rectangle_raised16`, then `--validate-only` and the same-frames check. It refuses to overwrite a `_stable_<framing>` character.

### 2026-12-13: the data of both framings

Job `ex29-data` on Trainer-2, from `0c9e480`, 02:58 to 03:20 UTC: `data_job.sh` for framing A, then B. Every clip passed `--validate-only` and has the same frames, Stage 1 splits and reference pool as its five-point original. On Trainer-2: `obama_bench_{test,select,train}_stable_a` and `_stable_b`. The job's outputs (metadata, landmarks, validations, the hole's records) are in `output/ec2/trainer-2/ex29-data/output/`. **V**

| | A | B |
|---|---|---|
| The Rectangle hole (`fixed_rectangle_raised16`), share of the crop | 35.2% | 34.8% |
| Its raise above the mouth's region | 13 px | 16 px |

**Looked at** (`output/ec2/trainer-2/ex29-data/output/check/framings.png`: today's five-point crop, A and B, test-clip frames 100 and 505, the hole outlined). In A and B the whole face shows: the chin, with the collar below it, and the face centred; in today's crop the chin is cut off. The two framings look the same but for the resolution. **V** (by eye)

One consequence to weigh before training: with room below the chin, the Rectangle hole runs from the nose's base to the bottom edge, so it now covers the neck and the shirt's collar under the chin as well as the jaw. The rule is unchanged (the bounding box of the jaw's region over the training frames, which reaches the bottom edge); what it covers has grown. The hole's shape is [EX-28](../EX-28-the-hole-s-shape/README.md)'s question. **V** (by eye); **I** (the consequence)

Training waits for the locked-in recipe (the combined runs, EX-19) and Oliver's order: the full pipeline first.

### 2026-12-13: the hole on the new framings (Oliver)

Oliver (2026-12-13): "Since we zoomed out the framing, we now capture more of the head, as a result the rectangle is no longer a good fit in my opinion. It captures too much of the shirt and shoulders and background. To the point im not sure its worth running the rectangle as a separate experiment. It should be enough to have the lower part be an oval that we can programmatically ensure always includes the face and bottom of the chin. [...] This is more equivalent to our earlier rectangle experiments, where the clip didnt have the lower chin at all in it, so rectangle worked well. The other masks we need to experiment as a followup after that is cutting out the nose from the mask."

- **No Rectangle hole arm on the new framings.** No training had started on them, so nothing is stopped.
- **The hole on both framings:** the top line stays where the Rectangle hole's top sits; below it, a half-oval, the smallest that contains every training frame's face outline and chin (InsightFace points 0-32) with a margin, mirrored for flipped samples. It is fitted once per framing from the training split's landmarks, so it is fixed for every frame, as every hole since EX-22. This is EX-28's lower-head hole in a simple shape.
- **The comparison stays one axis between the framings:** A and B train with the same rule. Against today's crop both the crop and the hole differ; readings compare across crops only where they do not depend on the crop (above).
- **Next:** fit the half-oval on both framings' training landmarks and look at it before any training. The training latents were pre-computed with the Rectangle hole, so the half-oval's are made again (`precompute_latents --editor-mask <the half-oval>`).
- **After it:** the nose cut out of the hole ([EX-28](../EX-28-the-hole-s-shape/README.md)).

### 2026-12-13: the holes made from the face outline

Code at `d5b51af` (laptop, CPU; the 5,688 training frames of `obama_bench_train_stable_a` and `_b`). Picture: `output/evaluation/ex29/oval_hole.png`, numbers in `oval_hole.json` beside it (gitignored). **V** (computed)

- **A first fit was wrong, and is removed:** the smallest half-oval holding the fixed region (the mouth-and-jaw hulls grown by 20 px). That region is widest at the jaw and runs off the bottom edge, so the half-oval came out wider than the face at its top, out to the ears: 40.1% of the crop. Oliver: "clearly too large, it should fit to the face outline".
- **Two shapes from the face outline** (InsightFace points 0-32), below the Rectangle hole's flat top, each grown by a 10 px margin (8 px in A, scaled with the face) and mirrored:
  - `fixed_oval_outline10_raised16`: the smallest half-ellipse that holds every frame's outline;
  - `fixed_lower_head10_raised16`: every frame's outline polygon, united (EX-28's lower head).

| A / B | Rectangle hole | Half-oval around the outline | Lower head |
|---|---|---|---|
| Share of the crop | 35.2 / 34.8% | 36.5 / 36.2% | 35.6 / 35.5% |
| Share outside every frame's face (neck, collar, background) | 7.2 / 7.1% | 5.5 / 5.4% | 4.6 / 4.7% |
| Width at the top row | 158 / 196 px | 212 / 264 px | 212 / 264 px |
| Bottom | the crop's edge | row 253 / 316 | row 253 / 316 |
| The chin's smallest margin | runs to the edge | 8.1 / 11.0 px | 8.5 / 10.8 px |
| Frames with outline points outside the hole | 82 / 87% | 0 | 0 |

- **On these framings the rectangle leaves the jaw line visible** beside it in most frames: the face is smaller in the crop, and the rectangle's width comes from the mouth-and-jaw hulls, not the outline. The jaw line moves with the opening, so it may leak it. **I**
- **The two outline shapes nearly coincide** (0.9% of the crop apart): the outline over every frame, with the margin, is already close to an ellipse. Neither is smaller than the rectangle; they trade the jaw's sides for the bottom corners.
- **What covering every frame costs:** the outline is 159 px wide at the top row in a median frame (A), 190 px over every frame and 196 px mirrored; at mouth level 140, 169 and 176 px. The head's turns add 30-37 px, the mirror 6-9 px. A hole that moves with the turn would save most of it ([EX-28](../EX-28-the-hole-s-shape/README.md)).
- **Oliver's pick (2026-12-13): the lower head, `fixed_lower_head10_raised16`,** on both framings. Its training latents are made again with it, and A and B train with the combined recipe (stable-point crops, Shape-judged 15% mix) in place of the Rectangle hole.
- **Later, a trade-off of leak against quality (Oliver):** on turned heads, not all of the turned jaw may need covering; the hole could be brought in a bit. This is [EX-28](../EX-28-the-hole-s-shape/README.md)'s, after the framings train.

### 2026-12-13: the runs

**The lower head's latents:** job `ex29-lower-head-latents` on Trainer-2, from `9ca1ba0`, 16:19-16:24 UTC: `precompute_latents --editor-mask fixed_lower_head10_raised16` for `obama_bench_train_stable_a` and `_b`. The full latents are reused; only the masked ones are new. The hole made on the host is 35.61% of crop A and 35.46% of crop B, as on the laptop. **V**

**Framing A's data moved to Trainer-1** so that both framings train at once: the three `_stable_a` characters packed on Trainer-2 (job `ex29-pack-a`), fetched, pushed and unpacked, with the same MD5 at both ends. The pack was deleted from that job's output on Trainer-2 afterwards (Oliver, 2026-12-13); the job's log stays.

**The two runs**, seed 42, both from `9ca1ba0`, the `l40s` config (batch 16), 100 epochs, the EMA of every 5th epoch kept. The recipe is the combined model's (EX-19: stable points, Shape-judged 15%); only the crop and the hole differ from it. Their names follow OVERVIEW's scheme.

| Name | Run | Host | Crop | Started | Time per epoch | Status |
|---|---|---|---|---|---|---|
| Framing A #1 | `ex29-a-lowerhead-sj15-s42` | Trainer-1 | 256, the face at 0.8 | 16:31 UTC | about 6 min, about 10 h in all | Finished 2026-12-14 03:49 UTC, exit code 0; scoring since 14:05 UTC. Non-EMA latest weights deleted |
| Framing B #1 | `ex29-b-lowerhead-sj15-s42` | Trainer-2 | 320, the face at 1.0 | 16:25 UTC | about 10.5 min, about 17-18 h in all | Finished 2026-12-14 09:08 UTC, exit code 0; scoring since 14:05 UTC. Non-EMA latest weights deleted |

```
python -m scripts.deployment.ec2 train trainer-1 --run ex29-a-lowerhead-sj15-s42 -- --config l40s run.character=obama_bench_train_stable_a training.editor_mask=fixed_lower_head10_raised16 "training.sync_val_clip={data}/characters/obama_bench_test_stable_a" training.keep_ema_every_n_epochs=5 training.strategy=mixed training.cross_fraction=0.15 training.cross_reference=blanked training.cross_targets=shape
python -m scripts.deployment.ec2 train trainer-2 --run ex29-b-lowerhead-sj15-s42 -- <the same with _stable_b> performance.gradient_checkpointing=true
```

- **B runs with gradient checkpointing** on the U-Net. A 256 crop at batch 16 peaks at 30.8 GiB of the L40S's 44.4 usable (`l40s.yaml`), and a 320 crop has 1.56 times the pixels, so batch 16 would not fit. Checkpointing recomputes activations instead of storing them: the same arithmetic at the same batch, slower. Halving the batch and accumulating two steps would change the mouth-crop network's BatchNorm statistics. B uses 44.6 GB with it. **V**
- **The logs read** `fixed_lower_head10_raised16 (35.6% of the 256x256 crop)` for A and `(35.5% of the 320x320 crop)` for B, `batch=16, accum=1`. Both passed their first epoch's validation.
- **Scoring:** each run's DA-03 scoring on its own framing's crops of the selection clip (`obama_bench_select_stable_a` / `_b`, references from its training character) is chained after it, from `8a44498`. That commit holds FAN's cuDNN benchmark mode off on every call (Oliver, 2026-12-13; [DA-04](../../../data/tickets/DA-04-held-out-addresses-as-test-clips/README.md)), so these scores do not pool with earlier ones: the leaderboard restarts here anyway.
- **DA-04's held-out addresses on both framings:** `heldout_job.sh` in this folder (`520743a`) prepares the three addresses from other days again with each framing's placement, the same frames as their five-point originals. It is chained on Trainer-1 after Framing A #1's scoring (job `ex29-heldout-data`), where the videos are. Framing B's clips then go to Trainer-2 for B's checkpoints. The picks are read on DA-04's three views: the training session's clips, the other days' clips, both together.
- **Not run:** seed 43 of each, and the test clip, until the selection clip has been read.

## Done when

- Both framings are prepared, trained, picked and read on both clips, and looked at.
- Oliver has chosen the framing, and the leaderboard restarts on it.

### 2026-12-14: both framings trained

- **Framing A #1** finished at 03:49 UTC and **Framing B #1** at 09:08 UTC, both with exit code 0. Their scorings started only at 14:05 UTC: the laptop lost its connection to the hosts from 00:51 to 14:05 UTC, so the chains could not see the runs end. Trainer-1 sat idle about 10 h and Trainer-2 about 5 h.
- **Their last epoch's check** in training, on each framing's own crops of the test clip, cross-driven, EMA: A Sync-C 7.30, spread ratio 0.861, r with the edited frame 0.049; B 7.16, 0.934 and 0.047. Each framing reads its own crops, so these do not compare with each other or with earlier runs; the selection clip decides.
- **Non-EMA latest weights deleted** on both hosts, the final weights being there (Trainer-1 440 GB free, Trainer-2 61 GB).
- **Scoring:** `da03-score-t1-ex29-a` and `da03-score-t2-ex29-b`, from `8a44498`, since 14:05 UTC, about 2 h on A's crops and longer on B's. The held-out preparation follows A's on Trainer-1.

### 2026-12-14: Framing A #1 scored

**Scoring.** Job `da03-score-t1-ex29-a` on Trainer-1, from `8a44498` (FAN's cuDNN benchmark mode off), 14:05 to 16:14 UTC: the 26 kept checkpoints on `obama_bench_select_stable_a` with the pool of `obama_bench_train_stable_a`. The epoch-4 EMA model is left out (lip ΔE 14.3). Reports: `output/evaluation/da03/scores_ex29-a-lowerhead-sj15-s42{,-no4}.json` (gitignored). No two checkpoints hold the same weights. These scores stay off the leaderboard, which restarts on the framing Oliver picks.

**DA-03's rule,** as set on 2026-12-09, with `obama_bench_select`'s thresholds (`--thresholds-for obama_bench_select_stable_a`) and `--image-trial`: its pick is **EMA epoch 29** (2.42), then EMA 39 (2.97) and 44 (3.29). Pick: `output/evaluation/da03/pick_ex29-a-s42.md`.

**Against the combined model on today's crop,** on the readings that do not depend on the crop (cross-driven, each on its own crops of the selection clip):

| Reading | Shape-judged 15% #1, EMA 49 (today's crop) | Shape-judged 15% #2, EMA 49 (today's crop) | Framing A #1, EMA 29 (pick) | Framing A #1, EMA 39 |
|---|---|---|---|---|
| The clip's real frames, Sync-C | 8.04 | 8.04 | 8.15 | 8.15 |
| Sync-C / Sync-D | 7.27 / 8.15 | 7.27 / 8.12 | **7.44 / 8.06** | 7.43 / **8.02** |
| Opening r with the driver | 0.888 | 0.890 | **0.899** | 0.895 |
| Spread ratio, FAN / MediaPipe | **0.900 / 0.929** | 0.891 / 0.925 | 0.890 / 0.919 | 0.892 / 0.927 |
| Opening r with the edited frame, FAN / MediaPipe (the leak) | 0.021 / 0.026 | **0.004 / 0.011** | 0.007 / 0.058 | 0.008 / 0.055 |
| Blendshapes' mean r with the edited frame | 0.007 | **0.000** | 0.026 | 0.023 |
| Closures made, of the driver's (MediaPipe) | 0.89 | **0.93** | 0.76 | 0.76 |

- **Sync is higher** (Sync-C 7.44 against 7.27, 91% of the real frames' against 90%), and the opening follows the driver a little more closely.
- **The mouth closes less often:** 0.76 of the driver's closures against 0.89-0.93.
- **The leak is mixed:** lower or level on FAN, higher on MediaPipe (0.055-0.058 against 0.011-0.026) and on the blendshapes (0.023-0.026 against 0.000-0.007).
- The image readings (lip ΔE 4.27, seam ΔE inside 4.04, sharpness ratio 0.23) are read inside each crop and its hole, so they do not compare with today's crop (How to compare the two framings).
- **Next:** Framing B #1's scoring (Trainer-2, about 17:10 UTC); both picks on their own test clips with renders (A's, `ex29-a-follow-s42`, chained after `ex29-heldout-data` on Trainer-1, from `8a44498`); DA-04's held-out clips on both framings (being prepared since 16:16 UTC).

### 2026-12-14: DA-04's held-out clips on both framings

- **Prepared** on Trainer-1 by `heldout_job.sh`, in three jobs:
  - `ex29-heldout-data` (from `520743a`, 16:16-16:21 UTC) cut 2010 and 2013 on framing A and passed them. On 2016 it stopped: DA-04 had moved frames 1632-1634 out of the five-point original (2026-12-12, the crop's jump), so the new clip held 4,576 frame files against 4,573.
  - `ex29-heldout-data2` (`256c4f8`) moves the same frames out of each new clip, into `{data}/excluded_frames/<clip>_stable_<f>/frames`, after validating it, as the original was validated before. It passed 2016 on A and 2010 and 2013 on B, then stopped on 2016 on B: `prepare_character`'s own same-frames check exits 1 while those frames are still there.
  - `ex29-heldout-data3` (`93af32e`) goes on past that exit when the original has excluded frames. It passed 2016 on B, 16:36 UTC.
- **All six clips pass validation and hold the same frames, Stage 1 splits and reference pool as their five-point originals:** 2,853, 2,452 and 4,573 frame files.
- **Framing B's three clips copied to Trainer-2,** where B's checkpoints are: packed by job `ex29-pack-heldout-b` (1.6 GB), fetched, pushed and unpacked, the same MD5 at both ends. The pack stays in that job's output on Trainer-1 until Oliver says it can go.
- **Framing A's test-clip follow-up** (`ex29-a-follow-s42`, EMA 29 and 39, from `8a44498`) runs on Trainer-1 since 16:37 UTC.
- The transfer pack was deleted on Trainer-1 and on the laptop (Oliver, 2026-12-14: temporary artifacts with no further value can go).

### 2026-12-14: Framing B #1 scored

**Scoring.** Job `da03-score-t2-ex29-b` on Trainer-2, from `8a44498`, 14:05 to 17:00 UTC: the 26 kept checkpoints on `obama_bench_select_stable_b` with the pool of `obama_bench_train_stable_b`. The epoch-4 EMA model is left out (lip ΔE 14.2). Reports: `output/evaluation/da03/scores_ex29-b-lowerhead-sj15-s42{,-no4}.json` (gitignored). No two checkpoints hold the same weights.

**DA-03's rule,** as set on 2026-12-09, with `obama_bench_select`'s thresholds (`--thresholds-for obama_bench_select_stable_b`) and `--image-trial`: its pick is **EMA epoch 44** (2.98), then EMA 29 (3.38) and 34 (3.77). With the sharpness and the seam added (the trial), EMA 44 stays first (3.45). Pick: `output/evaluation/da03/pick_ex29-b-s42.md`.

**Against Framing A and the combined model,** on the readings that do not depend on the crop (cross-driven, each on its own crops of the selection clip):

| Reading | Shape-judged 15% #1, EMA 49 (today's crop) | Shape-judged 15% #2, EMA 49 (today's crop) | Framing A #1, EMA 29 (pick) | Framing B #1, EMA 44 (pick) | Framing B #1, EMA 29 |
|---|---|---|---|---|---|
| The clip's real frames, Sync-C | 8.04 | 8.04 | 8.15 | 8.19 | 8.19 |
| Sync-C / Sync-D | 7.27 / 8.15 | 7.27 / 8.12 | 7.44 / 8.06 | 7.59 / 7.87 | **7.67 / 7.86** |
| Opening r with the driver | 0.888 | 0.890 | 0.899 | 0.897 | **0.905** |
| Spread ratio, FAN / MediaPipe | **0.900 / 0.929** | 0.891 / 0.925 | 0.890 / 0.919 | 0.888 / 0.891 | 0.890 / 0.887 |
| Opening r with the edited frame, FAN / MediaPipe (the leak) | 0.021 / 0.026 | **0.004 / 0.011** | 0.007 / 0.058 | 0.018 / 0.049 | -0.006 / 0.046 |
| Blendshapes' mean r with the edited frame | 0.007 | **0.000** | 0.026 | 0.025 | 0.023 |
| Closures made, of the driver's: MediaPipe cross / self | 0.89 / 0.92 | **0.93 / 0.96** | 0.76 / 0.80 | 0.68 / 0.82 | 0.73 / 0.82 |
| Closures made, of the driver's: FAN cross | 0.28 | 0.32 | 0.35 | 0.37 | 0.34 |
| `mouthClose` blendshape's r with the driver | 0.45 | 0.41 | 0.72 | 0.72 | 0.72 |

- **Sync is highest on B:** Sync-C 7.59-7.67, 93-94% of the real frames', against A's 7.44 (91%) and the combined model's 7.27 (90%).
- **The spread is lower on B by MediaPipe** (0.89 against 0.92-0.93), level by FAN.
- **The leak is like A's:** higher than the combined model's on MediaPipe and the blendshapes.
- **The closures are not the mouth's size.** B's mouth has today's size (FAN's eye-corner distance 126 px, as on today's crop; A's 101 px), yet by MediaPipe it closes on fewer of the driver's closures than A does. Both framings also miss more self-driven, where the mouth's shape comes from the frame itself. The readings disagree, though: by FAN both framings close more often than the combined model, and the `mouthClose` blendshape follows the driver much more closely (r 0.72 against 0.41-0.45).
- **On the test clip the closure gap does not show** (Framing A's follow-up, below). So it is not settled as a defect of the new framing; the side-by-side renders are to be looked at.

**Framing A on the test clip** (`ex29-a-follow-s42`, its first stream, 16:37-16:50 UTC; 698 frames, cross-driven):

| Reading | Shape-judged 15% #1, EMA 49 | Shape-judged 15% #2, EMA 49 | Framing A #1, EMA 29 (pick) | Framing A #1, EMA 39 |
|---|---|---|---|---|
| The clip's real frames, Sync-C | 8.28 | 8.29 | 8.47 | 8.47 |
| Sync-C / Sync-D | 7.59 / 7.62 | 7.54 / 7.60 | 7.58 / 7.61 | **7.61 / 7.58** |
| Opening r with the driver | 0.911 | 0.913 | **0.921** | **0.921** |
| Spread ratio, FAN / MediaPipe | **0.954** / 0.945 | 0.944 / 0.923 | 0.922 / 0.971 | 0.923 / **0.980** |
| Opening r with the edited frame, FAN / MediaPipe | 0.075 / **0.117** | 0.080 / 0.132 | **0.034** / 0.131 | 0.038 / 0.132 |
| Closures made, MediaPipe cross / self | **0.80** / 0.88 | 0.77 / **0.94** | 0.79 / 0.86 | 0.78 / 0.88 |

- Level with the combined model: Sync-C 7.58-7.61 against 7.54-7.59. Each framing's real frames read higher on its own crops (8.47 against 8.28), so the share of the real frames' is a little lower (90% against 91-92%).
- The closures are level, cross-driven and self-driven (88-94 closure frames: a third of the selection clip's).
- Renders: `output/ec2/trainer-1/ex29-a-follow-s42/output/ex29-a-lowerhead-sj15-s42/test_ema_epoch0{29,39}/`.

**Framing B on the test clip** (`ex29-b-follow-s42`, EMA 44 and 29, from `8a44498`, on Trainer-2; its first stream 17:08-17:23 UTC):

| Reading | Shape-judged 15% #1, EMA 49 | Framing A #1, EMA 29 (pick) | Framing B #1, EMA 44 (pick) | Framing B #1, EMA 29 |
|---|---|---|---|---|
| The clip's real frames, Sync-C | 8.28 | 8.47 | 8.53 | 8.53 |
| Sync-C / Sync-D | 7.59 / 7.62 | 7.58 / 7.61 | 7.57 / **7.71** | **7.69** / 7.65 |
| Opening r with the driver | 0.911 | 0.921 | 0.922 | **0.927** |
| Spread ratio, FAN / MediaPipe | **0.954** / 0.945 | 0.922 / **0.971** | 0.928 / 0.935 | 0.929 / 0.930 |
| Opening r with the edited frame, FAN / MediaPipe | 0.075 / 0.117 | **0.034** / 0.131 | 0.051 / 0.113 | 0.049 / **0.110** |
| Blendshapes' mean r with the edited frame | **0.021** | 0.054 | 0.077 | 0.069 |
| Closures made, MediaPipe cross / self | **0.80** / **0.88** | 0.79 / 0.86 | 0.74 / 0.79 | 0.75 / 0.80 |

- **Sync is level across the three** on the test clip: Sync-C 7.57-7.69 against 7.54-7.59 for the combined model's two seeds, inside seed noise (0.27).
- **B closes a little less often here too** (0.74-0.75 against 0.79-0.80), and also self-driven (0.79-0.80 against 0.86-0.94).
- **The blendshape leak is higher on both framings** (0.054-0.077 against 0.021-0.027), on the selection clip too.
- **To look at:** `output/evaluation/ex29/framings_test_cross.mp4` (gitignored): the test clip, cross-driven, in four panels, each scaled to 384 px: the driver's real frames (today's five-point crop), the combined model (Shape-judged 15% #1, EMA 49), Framing A #1, EMA 29 and Framing B #1, EMA 44. The sound is the driver's. Made by a scratch script, not the harness's comparison tool, which compares renders of one crop only.

**Framing A's gain sweep** (z_lips, on its own crops of the test clip; cross Sync-C / spread ratio / r with the edited frame), from the follow-up's second stream (16:37-17:09 UTC):

| z_lips gain | ×1 | ×1.25 | ×1.5 | ×2 |
|---|---|---|---|---|
| Framing A #1, EMA 29 | 7.56 / 0.927 / 0.034 | **7.69** / 1.017 / 0.036 | 7.63 / 1.085 / 0.026 | 7.66 / 1.168 / 0.013 |
| Framing B #1, EMA 44 (`ex29-b-follow-s42`, 17:23-17:52 UTC) | 7.64 / 0.931 / 0.044 | **7.82** / 1.034 / 0.049 | 7.77 / 1.098 / 0.046 | 7.77 / 1.173 / 0.034 |

A gain adds 0.13 at most on A and 0.18 on B, against 0.06-0.12 on the combined model: within seed noise, so neither framing leaves clearly more for a gain to fix. B's follow-up ended at 17:54 UTC with exit code 0.

### 2026-12-14: the picks on DA-04's held-out addresses

- **The job:** `heldout_score_job.sh` in this folder scores a run's checkpoints cross-driven on the three addresses from other days, prepared on its framing, with the references of the framing's training clip, as DA-04's step 7 does on the five-point clips. The pick keeps its renders.
- **The first launch failed at once** (`ex29-heldout-score-a`, from `9d8ebfd`, 17:15 UTC): `heldout_job.sh` had not extracted the new clips' blendshapes, which every score reads. It now does (`23381c7`), and the score job checks for them before anything runs. Job `ex29-heldout-blendshapes` (Trainer-1, no GPU, 17:18-17:23 UTC) extracted them for the six clips and passed the same-frames checks again; B's three were copied to Trainer-2.
- **Framing A #1, EMA 29 and 39:** `ex29-heldout-score-a2` on Trainer-1, from `23381c7`, 17:25-19:08 UTC, exit code 0.
- **Framing B #1, EMA 44 and 29:** `ex29-heldout-score-b` on Trainer-2, from `23381c7`, 17:53-20:00 UTC, exit code 0.
- Reports: `output/ec2/trainer-1/ex29-heldout-score-a2/output/<clip>/<tag>.json` and `output/ec2/trainer-2/ex29-heldout-score-b/output/<clip>/<tag>.json` (gitignored), the picks with renders.
- The combined model cannot be scored on these clips: it is aligned on stable points on today's crop, and on today's crop the clips exist only aligned on five points (DA-04). Readings that do not depend on the crop compare with DA-04's models on the five-point clips.

### 2026-12-14: Oliver chooses Framing A

**Decided (Oliver, 2026-12-14): Framing A is the framing,** a 256 crop with the face at 0.8 of today's size. In his words: "For now Framing A seems to win out because its faster and our goal is still approaching real-time." On the video (`framings_test_cross.mp4`) "they both look pretty good - visually hard to tell which one wins out, we have to rely on metrics".
- **What it rests on:** the two framings are level within seed noise on the test clip (Sync-C 7.57-7.69), B leads on the selection clip (7.59-7.67 against 7.44) and keeps more of the lips' detail (sharpness ratio 0.45-0.50 against 0.42), and A costs today's compute where B costs 56% more per training epoch and about 1.56 times the pixels at inference. The quality gap is small, so the speed decides (D1 counts speed; D6 keeps real-time the goal).
- **Detail as a setting, later:** a higher-resolution framing could serve stronger GPUs (Oliver's hypothetical, 2026-12-14). The framing is already a preparation setting (`prepare_character --face-size --placement-scale --placement-offset`), but each framing needs its own trained Stage 1 and Stage 2.
- **B again with more footage:** Oliver wants to see the difference once Stage 1 trains on more footage ([EX-27](../EX-27-stage-1-on-more-footage-of-the-same-character/README.md)).
- **Still reported to Oliver:** both framings' scores on DA-04's held-out addresses (running).

**What follows on Framing A** (launched 2026-12-14 from `a6b5656`; no training code changed since `9ca1ba0`, Framing A #1's commit: `8a44498` changes the scorer's FAN calls only):
- **Framing A's data copied to Trainer-3:** the three `_stable_a` characters packed on Trainer-1 (job `ex29-pack-a-t3`, 1.3 GB), fetched, pushed and unpacked, the same MD5 at both ends. The pack was deleted on both ends.
- **Framing A #2** (`ex29-a-lowerhead-sj15-s43`) on Trainer-3, since 18:14 UTC, about 10 h: Framing A #1's command with `run.seed=43`. With #1 it is the reference the leaderboard restarts on.
- **DA-03's matrix on Framing A's crops** (`da03-matrix-select-a`, `da03-matrix-test-a`) on Trainer-3, since 18:15 UTC, and the between-process measurement (`da03-between-a`, Framing A #1's EMA 29 and 39) chained on Trainer-1 after the held-out scoring. They give the 2026-12-14 rule its thresholds on this framing ([DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md)).

### 2026-12-14: the held-out addresses' scores

Both framings' picks and second checkpoints, cross-driven, against DA-04's models on the same frames of the five-point clips (DA-04's step 7: Union hole #1, EMA 29, the current model then; Rectangle hole and Raised hole, EMA 39). The combined model has no scores here (above). Sync-C, opening r, the spread and the leak do not depend on the crop; the colour readings are read inside each crop and its hole, so they compare roughly.

Cross Sync-C as a share of each clip's own truth (the truth read on each crop: 8.75-8.99, 7.89-7.96, 7.77-7.89):

| Checkpoint | 2010 | 2013 | 2016 |
|---|---|---|---|
| Union hole #1, EMA 29 (old crop) | 0.68 | 0.68 | 0.67 |
| Rectangle hole, EMA 39 (old crop) | 0.64 | 0.77 | 0.53 |
| Raised hole, EMA 39 (old crop) | 0.71 | 0.78 | 0.68 |
| Union hole #2, epoch 15 (old crop) | 0.74 | 0.71 | **0.70** |
| Framing A #1, EMA 29 (pick) | **0.86** | **0.80** | 0.68 |
| Framing A #1, EMA 39 | 0.83 | 0.79 | 0.66 |
| Framing B #1, EMA 44 (pick) | 0.76 | 0.77 | 0.60 |
| Framing B #1, EMA 29 | 0.80 | **0.80** | 0.66 |

Other readings, the picks (Framing A #1, EMA 29 / Framing B #1, EMA 44 / the old crop's four):

| Reading | 2010 | 2013 | 2016 |
|---|---|---|---|
| Opening r with the driver (FAN) | **0.88** / 0.79 / 0.59-0.79 | 0.88 / **0.91** / 0.80-0.87 | 0.68 / 0.57 / 0.50-**0.79** |
| Opening r with the edited frame (FAN, the leak) | **0.025** / 0.048 / 0.09-0.16 | 0.040 / 0.052 / **0.026**-0.084 | **0.034** / 0.119 / 0.08-0.16 |
| Closures made, MediaPipe | 0.31 / 0.14 / **0.88-0.98** | 0.31 / 0.42 / **0.85-0.92** | 0.13 / 0.39 / 0.31-**0.53** |
| Lip ΔE (crop-dependent) | 6.0 / 6.1 / **4.1**-5.2 | 24.9 / 25.0 / **23.6**-24.0 | 12.0 / 12.4 / **10.3**-10.7 |
| Seam ΔE inside (crop-dependent) | 11.2 / 11.7 / **9.6**-11.9 | 22.1 / 22.8 / **18.6**-20.5 | 10.9 / 11.4 / **7.2**-9.7 |

- **The other days do not reverse the choice of Framing A.** Its pick has the higher sync of the two framings' picks on every clip (0.86, 0.80, 0.68 of the truth against B's 0.76, 0.77, 0.60) and the lower FAN leak; B's second checkpoint, EMA 29, comes level with A on 2013 and 2016.
- **Against the old crop's models, Framing A's sync is higher on 2010 and 2013** (0.86 and 0.80 against at most 0.74 and 0.78) and level on 2016 (0.68 against 0.53-0.70). The opening follows the driver more closely on 2010 and 2013 and less on 2016, and it leaks least on two of the three clips. These models differ from it in alignment, hole and mix as well, not the crop alone.
- **The colour is wrong on other days for every model,** as DA-04 found: the output keeps the training session's tone. Both framings read a little worse (lip ΔE 6.0 against 4.1-5.2 on 2010); their hole also covers the jaw and chin.
- **The closures fall far below the old models' by MediaPipe** (0.13-0.42 against 0.31-0.98), and self-driven too. By FAN, Framing A is level with them (2013: 0.32-0.34 against 0.35-0.47), and its `mouthClose` follows the driver more closely (r 0.51-0.65 against 0.06-0.44). Framing A's mouth also opens as wide as the driver's on average (MediaPipe's mean opening 0.117 against the driver's 0.112 on 2010), where the old models' stays smaller (0.074-0.092), and a mouth biased shut is credited with more closures.
- **Looked at:** `output/evaluation/ex29/closures_heldout_<clip>_mouth.png` (gitignored), for 2010 and 2013: the eight frames, 60 apart or more, where MediaPipe's `jawOpen` is lowest in the driver (cross-driven) and in the frame itself (self-driven); the mouth's region enlarged, the real frame against Framing A #1, EMA 29 and Union hole #1, EMA 29. Framing A's mouth is closed in every frame, but softer than the old model's thin closed line: the lips blur into one band, and the lower lip is often a reddish smear. A blurred seam between the lips would read as slightly parted to MediaPipe, which would explain the reading; the mouths do not show open. Made by scratch scripts (a CPU job on Trainer-1, `ex29-closure-tiles-a`, from `edb9a17`, for the driver's and A's frames; the old model's from DA-04's renders on the laptop).

### 2026-12-15: Framing A #2

**The run:** `ex29-a-lowerhead-sj15-s43` on Trainer-3, from `a6b5656`, 2026-12-14 18:14 to 2026-12-15 05:21 UTC (exit code 0, 100 epochs). Its non-EMA `*_latest_epoch099.pt` files were deleted once `*_final.pt` existed (3.7 GB).

**Scored** on the selection clip (`da03-score-t3-ex29-a2`, from `e88bc1d`, the same scoring code as Framing A #1's `8a44498`; 05:23-07:31 UTC): 26 checkpoints, EMA epoch 4 left out as before (a degenerate mouth). Files (gitignored, `output/evaluation/da03/`): `scores_ex29-a-lowerhead-sj15-s43{,-no4}.json`; the pick `pick_ex29-a-s43-rule1214.{md,json}`; both seeds and LipsChange on real pairs ranked together, `pick_framing_a_pooled.{md,json}`.

**DA-03's pick** (rule of 2026-12-14, Framing A's thresholds): **Framing A #2, EMA epoch 44**, final score 4.71 of 25. The top is flat: EMA best-sync 4.74, EMA best (the same weights as EMA epoch 64) 4.75, EMA epoch 54 4.77.

**Against Framing A #1** (the two seeds ranked together, with LipsChange on real pairs on Framing A #1, EMA 29: 58 checkpoints):

| Checkpoint | Place of 58 | Final | Cross Sync-C | Self Sync-C |
|---|---|---|---|---|
| LipsChange on real pairs on Framing A #1, EMA 29, latest epoch 9 | 1 | 6.83 | | |
| Framing A #1, EMA epoch 29 (#1's pick) | 5 | 7.96 | 7.44 | 7.92 |
| Framing A #2, EMA best-sync (#2's best here) | 21 | 13.43 | 7.42 | 7.90 |
| Framing A #2, EMA epoch 44 (#2's pick) | 26 | 14.03 | 7.36 | 7.73 |

- **Seed 43 places well below seed 42** by the rule: Framing A #1's checkpoints take places 5-20. Sync is level (cross Sync-C 7.36-7.42 against 7.44); the families that separate them are shape, appearance and the leak. The seed-to-seed spread of one recipe is therefore large on this rule, which any two-seed adoption rule on Framing A has to live with ([EX-28](../EX-28-the-hole-s-shape/README.md)'s nose cut is judged against both seeds).
- **Weights that are the same:** EMA epoch 99 and EMA latest epoch 99 on both seeds; on #2 also EMA epoch 64 and EMA best. The files' MD5s differ although the tensors are equal, so they were found by an MD5 of the tensors alone (a scratch script); the leaderboard's run list records the pairs.
**On the test clip** (`ex29-a2-follow`, Trainer-3, from `e88bc1d`, 07:52-08:24 UTC, exit code 0; 698 frames, cross-driven; the same ground truth as Framing A #1's follow-up: real-frame Sync-C 8.47, 94 MediaPipe closures):

| Reading | Framing A #1, EMA 29 (#1's pick) | Framing A #2, EMA 44 (#2's pick) | Framing A #2, EMA 29 |
|---|---|---|---|
| Sync-C / Sync-D | **7.58 / 7.61** | 7.36 / 7.78 | 7.51 / 7.71 |
| Opening r with the driver | **0.921** | 0.911 | 0.912 |
| Spread ratio, FAN / MediaPipe | **0.922 / 0.971** | 0.917 / 0.931 | 0.916 / 0.936 |
| Opening r with the edited frame, FAN / MediaPipe | 0.034 / 0.131 | 0.048 / 0.126 | **0.031 / 0.121** |
| Blendshapes' mean r with the edited frame | **0.054** | 0.061 | 0.057 |
| Closures made, MediaPipe cross / self | **0.79 / 0.86** | 0.62 / 0.61 | 0.63 / 0.64 |
| Closures made, FAN cross | **0.34** | 0.23 | 0.31 |
| DA-03's rule, place among the 12 test-clip checkpoints (final) | 6th (3.08) | 8th (3.40) | 10th (3.93) |

- **The test clip does not reverse the selection clip:** seed 43 places below seed 42 again, by less (the leaderboard's test-clip tab, a reading, not a pick). LipsChange on real pairs on Framing A #1 leads there too.
- **Sync:** EMA 44 reads 0.22 below Framing A #1's pick, within seed noise (0.27); EMA 29 0.07 below.
- **The clearest gap is the closures by MediaPipe:** seed 43 closes on about 62% of the driver's closures against 79%, and self-driven as well (0.61-0.64 against 0.86). FAN, which finds a third as many closures, sees a smaller gap on EMA 29 (0.31 against 0.34). Its mouth opens a little less wide (MediaPipe's spread ratio 0.93 against 0.97).
- **The sync check over the kept EMA checkpoints** (cross Sync-C, the pool's references): seed 43 peaks earlier (7.63 at EMA epoch 19) and falls further after epoch 40 (6.87-7.22 from epoch 49 on, against seed 42's 7.24-7.39); the mean from epoch 24 to 99 is 7.15 against 7.35. **With blanked references seed 43 reads 0.6-1.3 lower** than seed 42 from epoch 19 to 59 (5.66-6.22 against 6.60-7.26): its mouth depends more on the reference. **I**
- **The gain sweep on EMA 44** (cross Sync-C / spread ratio / r with the edited frame): z_lips ×1.25 7.47 / 1.004 / 0.042, ×1.5 7.55 / 1.066 / 0.036, ×2 7.58 / 1.149 / 0.031, against ×1 7.32 / 0.920 / 0.050. A z_lips gain lifts seed 43 by up to 0.26, twice seed 42's most (0.13), to seed 42's level; the gains on the blendshapes before the encoder (mouth, jaw) do nothing (7.20-7.36).
- Renders: `output/ec2/trainer-3/ex29-a2-follow/output/ex29-a-lowerhead-sj15-s43/test_ema_epoch0{44,29}/`. The two test reports are in the leaderboard's run list (`test_clip`).
