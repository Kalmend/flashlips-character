# DA-03: A selection clip apart from the reported one

| | |
|---|---|
| **Type** | Data |
| **Depends on** | [DA-01](../DA-01-the-obama-addresses-on-the-trainers/README.md) (the address the benchmark clip comes from, on Trainer-1), [DA-02](../DA-02-each-videos-audio-video-offset/README.md) (the clip's audio-video offset), [EX-01](../../../experiments/tickets/EX-01-an-evaluation-harness/README.md) (the harness) |
| **Related** | [EX-22](../../../experiments/tickets/EX-22-the-mask-must-not-tell-the-mouth/README.md) (no checkpoint is picked and reported on the same clip; its checkpoints wait for a pick), [EX-18](../../../experiments/tickets/EX-18-self-reconstruction-against-cross-reconstruction/README.md) (its arms' checkpoints), [BUG-07](../../../bugs/tickets/BUG-07-validation-is-neither-fixed-nor-held-out/README.md) (validation that is neither fixed nor held out) |
| **Estimate** | Half a day |
| **Status** | Open (2026-12-09) |

## Motivation

`obama_bench_test` is the clip every result is reported on, because it has published numbers to compare with. A checkpoint picked on it scores too well on it: the pick takes the best of several noisy readings. Two picks already read it:
- the trainer's sync validation (`training.sync_val_clip`) reads its first 250 frames, and picks `*_best_sync.pt`;
- choosing among the fixed-mask checkpoints by their cross-driven numbers would read all of it.

Oliver watched the cross-driven videos side by side (2026-12-09, EX-22's visual check). The fixed mask's gain is visible, but its four best checkpoints cannot be ranked by eye; the pick has to come from metrics against the driver's mouth. Those metrics need a clip of their own: the same speaker in the same setting, never trained on, and never reported.

**The source.** The AD-NeRF clip is the Oval Office address on the BP oil spill, 2010-06-15 (DA-01). The archive's 720p file, `data/obama/benchmark/source/061510_OvalOfficeAddress_720p.mp4` on Trainer-1, runs 1,019.8 s; the clip covers 25.9-345.9 s of it (the train part to 316.8 s, the test part from there). The other 11 minutes, about 26 s before the clip and 674 s after it, are the same room, light, suit and camera, and nothing has trained or been measured on them.

## What changes

1. **Cut one minute (1,500 frames) from the part after the clip.**
   - It starts at a sentence boundary at least 10 s after 345.9 s.
   - It is one shot, with the face frontal throughout. A contact sheet of every 25th frame confirms that.
   - It is re-encoded to constant 25 fps, like DA-01's copies (ffmpeg's `fps=25` filter). It is losslessly coded (qp 0), like the benchmark clip's parts, with the audio kept.
   - The file is written as `data/obama/benchmark/25fps/Obama_select.mp4` on Trainer-1, and its start and end times in the source go in this ticket.
   - One minute is twice the reported clip's length, so a pick reads less noise. Scoring a checkpoint takes about twice as long.
2. **Prepare it as `obama_bench_select`**, the way `obama_bench_test` was prepared:
   - `prepare_character`, which measures the audio-video offset with SyncNet (DA-02);
   - `extract_blendshapes`;
   - the copy under `{data}/evaluation/` that the score jobs read.

   It goes on both trainers and on the laptop (`data/characters/`, gitignored).
3. **Check it** against `obama_bench_test`, and record the numbers here:
   - The ground truth scored by EX-01's `sync`: its Sync-C, and offset 0 after the correction.
   - The face's scale in the crop: FAN's outer-eye-corner distance.
   - The mouth's sharpness, by EX-01's sharpness measure. AD-NeRF's 450 px clip and the archive's 720p frame may not crop the face at the same scale, or with the same compression.
4. **Use it.**
   - Checkpoints are picked by their cross-driven numbers on `obama_bench_select` and reported on `obama_bench_test`.
   - Runs from here on set `training.sync_val_clip` to the selection clip, so `*_best_sync.pt` is picked on it too.
   - EX-22's kept checkpoints (six per seed, and the EMA of every 5th epoch) are scored on it first, then EX-18's arms as they finish. The score jobs run on the trainers: no EMA epochs come to the laptop.

**The selection rule** (a proposal; Oliver sets it before any pick is made). The metrics are the cross-driven ones against the driver's mouth. EX-21's floors were measured on the 698-frame clip, and the longer clip's are lower; until they are re-measured, the 698-frame floors are used.
- First, LMD against the driver, lower being better. Two checkpoints within LMD's floor (0.74 px) are tied.
- Then the FAN spread ratio, nearest 1 being best: the stiffness Oliver sees.
- Then the opening's correlation with the driver.
- A checkpoint whose correlation with the edited frame is above the best's by more than its floor is not picked.
- Sync-C is reported beside these but does not pick.

## Out of scope

- Another speaker or another setting. The editor is trained on one character, and the selection clip matches the reported one.
- Audio-driven selection, for Stage 2. The same clip serves once the audio path is measured.

## Done when

- [ ] `obama_bench_select` is cut, prepared and validated. It is on both trainers and the laptop, with its times in the source recorded here.
- [ ] Its checks are recorded against `obama_bench_test`.
- [ ] The selection rule is set by Oliver.
- [ ] EX-22's checkpoints are scored on it, and the pick is recorded in EX-22.
