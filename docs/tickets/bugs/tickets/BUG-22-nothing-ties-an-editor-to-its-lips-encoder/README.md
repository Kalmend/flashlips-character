# BUG-22: Nothing ties an editor, its lips encoder and a Stage 2 model together

| | |
|---|---|
| **Type** | Bug (silently wrong results at inference and in Stage 2's training) |
| **Found in** | The audits of Stage 1.5 and Stage 2 (2026-12-12) |
| **Affects** | Every pipeline that loads more than one model: LipsChange, Stage 2's training, the evaluation harness, audio-to-video |
| **Depends on** | |
| **Related** | [BUG-21](../BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md) (LipsChange), [BUG-02](../BUG-02-inference-crops-the-mouth-with-a-different-box/README.md) (the mouth crop) |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-13): editors, lips encoders and Stage 2 are tied; the alignment is checked as part of the crop, which every checkpoint records (EX-29's code) |

## Motivation

z_lips means nothing outside the lips encoder that made it. An editor reads the z_lips of the encoder it was trained with, and Stage 2 learns to predict one encoder's z_lips. A Stage 1 run saves the two in the same step, as `visual_editor_<tag>.pt` and `lips_encoder_<tag>.pt`. Nothing kept them together after that.

1. **The loaders picked the encoder on their own.** `character_loader._pick_lips_encoder` took `lips_encoder_ema_best.pt`, then `lips_encoder_best.pt`, whichever editor `pick_visual_editor` had picked. In a LipsChange folder there was no encoder to pick.
2. **The evaluation harness took any `--encoder`** with any `--editor`.
3. **Stage 2 trains on whichever encoder it finds.**
   - It takes `lips_encoder_best.pt` (the live weights), falling back to `lips_encoder_final.pt`.
   - It records neither choice.
   - Its checkpoints have fixed names in `checkpoints/<character>`, so a second Stage 2 run on another encoder overwrites the first.
   - Audio-to-video then pairs it with the editor `pick_visual_editor` prefers, usually an EMA one.
4. **No checkpoint records the character or its alignment.** The stable-point characters (`obama_bench_*_stable`) are separate folders. A five-point character driven by a stable-point model puts a fixed hole, whose region comes from the checkpoint, in the wrong place on the face.

**Example.** Stage 2 trained on `lips_encoder_best.pt` (the live encoder at the lowest validation loss), driving `visual_editor_ema_epoch039.pt`: the editor reads z_lips of another encoder. Nothing fails. The mouth follows the audio less, and nothing says why.

## What changes

**Done (2026-12-12):**
1. **`models/provenance.py`** says which checkpoints belong together:
   - **Stage 1 editor:** `visual_editor_<tag>.pt` goes with `lips_encoder_<tag>.pt` beside it (`paired_lips_encoder`).
   - **LipsChange editor:** goes with the encoder it records, by name and SHA-256 (`lips_encoder_record`), which `train_lipschange` copies beside it.
   - **The check:** `check_lips_encoder_pair` refuses an encoder whose bytes differ from the editor's own (a copy elsewhere is accepted), and a LipsChange editor that records none.
2. **The loaders** (`character_loader.load_character_models`, `load_models`) give each editor its own encoder and refuse any other. `_pick_lips_encoder` is gone.
3. **The evaluation harness** (`evaluation stage1 --editor --encoder`) refuses a pair that does not belong together. The DA-03 and DA-04 scoring scripts pass `visual_editor_<tag>.pt` with `lips_encoder_<tag>.pt`, so they are unaffected.

**Done (2026-12-12), Stage 2:**
4. **`train_stage2` takes the lips encoder by name** (`--lips-encoder`, required); the search for `lips_encoder_best.pt` is gone.
   - **Why an encoder and not an editor:** one Stage 2 model serves every editor of that encoder. A Stage 1 EMA epoch and the LipsChange editor fine-tuned from it read the same z_lips.
   - **What every checkpoint records** (`extra_state`): the encoder (`lips_encoder_record`) and its path, the character, its face alignment and the seed.
   - **Where it writes:** into `--output-dir` itself (required), not `<dir>/<character>`. A folder that already holds Stage 2 checkpoints is refused, so a second run cannot overwrite a first.
5. **Audio-to-video** (`load_models`) refuses a Stage 2 model whose recorded encoder is not the editor's (`check_stage2_editor_pair`), and one that records none.
   - The editor's encoder is the one paired by name (Stage 1) or the one it records (LipsChange).
   - `--audio-pipeline` takes an absolute path, since Stage 2 now has its own folder. So does `evaluation audio`.

**Left: the alignment check.** Audio-to-video does not yet refuse a character whose alignment differs from the models'.
- **Why it is left:** Stage 1 checkpoints record neither their character nor its alignment, so there is nothing to compare against. The editor is the model that cares: its fixed hole is a region of the crop.
- **What it needs:** Stage 1 records its character's alignment, and the editor is checked against the edited character. Old checkpoints would need an explicit override.
- **When:** with EX-29, which changes the crop.

## Tests

- **Stage 1 editors** (`test_lipschange.py`): an editor goes with the encoder of its own tag or a byte-equal copy, and not with another. An editor without its encoder beside it is refused.
- **LipsChange editors:** an editor goes with the encoder it records, and not with another. One that records none is refused.
- **The loader:** it gives a Stage 1 folder's editor its own encoder, and a LipsChange folder's editor the encoder it records.
- **Stage 2** (`test_train_stage2.py`):
  - The latest, best and final checkpoints record the encoder's SHA-256, the character and the seed.
  - A second run into the same folder, and a missing encoder, are refused.
- **Audio-to-video** (`test_audio_to_video.py`):
  - A Stage 2 model of another encoder, and one that records none, are refused.
  - A LipsChange editor is checked against the encoder it records.

## Done when

- [x] Editors and encoders are tied, and the tests above pass.
- [x] Stage 2 and audio-to-video are tied the same way.
- [x] The alignment check (with EX-29, 2026-12-13): every trainer records the crop, the alignment included, and every entry point refuses a checkpoint of another crop. Checkpoints that record none run only with `--allow-unrecorded-crop` (`run.allow_unrecorded_crop=true` to resume Stage 1).
