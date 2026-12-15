# The training data: what it is, how it was built, what used it

Every prepared character that a model trained or was checked on, as of 2026-12-15. The data itself
stays on the training hosts. This folder holds the file list and the small files that record how each
character was built, so the data can be traced, checked and rebuilt.

## The files in this folder

| File | What it holds |
|---|---|
| `characters.json` | Per host and character: the crop settings (`metadata`), the source videos, each folder's file count and size, the split files (entries, SHA-256) and the merge's inputs. Read from the hosts on 2026-12-15; host paths are written `{data}` |
| `training_runs.json` | Per host, every run with a `run.json`: its commit, launch time, kind (`train_stage1`, `train_lipschange`, `train_stage2`, scoring...), exit code and the characters its command names |
| `obama_addr296_stable_a/` | The weekly addresses prepared on Framing A ([EX-27](../tickets/experiments/tickets/EX-27-stage-1-on-more-footage-of-the-same-character/README.md)); see below |

`obama_addr296_stable_a/`:

| File | What it holds |
|---|---|
| `addresses_manifest.json` | Every weekly address found: date, title, the archive's page and MP4 address, YouTube IDs, the raw download's size |
| `ex27_ids.txt` | The 306 addresses EX-27 screened (those with trusted audio-video offsets), one per line; 296 of them were prepared |
| `av_offsets.json` | Each address's audio-video offset in frames, measured with SyncNet (`measure_av_offsets`) |
| `metadata.json` | The preparation's record: the 296 source videos, each one's frame range (`processing_stats`), the crop |
| `merge.json` | The four quarters merged into the character: their frame counts and index shifts |
| `screen_rejects.txt` | The 72,017 frames left out by the screen and the identity pass, by frame index |
| `split_videos.json` | The split by whole address: 16 validation addresses (two a year, seed 42), the frames per split, the excluded frames and the SHA-256 of `train.txt` and `train_2009_2011.txt` |
| `editor_mask_fixed_lower_head10_raised16_source.json` | Where the hole (the lower head) was borrowed from: `obama_bench_train_stable_a` |

The frame-index split files themselves (`train.txt` 1,267,646 entries, `train_2009_2011.txt` 524,880,
`val.txt` 67,960) are not copied here. `split_videos.json` and `characters.json` hold their SHA-256, and
`address_splits` rebuilds them from the files above.

## The characters

Frames are 25 fps crops of 256 px unless noted. "Five-point" is the crop fitted on five landmarks
that move with the mouth; "stable points" is fitted on seven that do not. Framing A is stable points
with the face at 0.8 of its size.

| Character | Frames | From | Crop | Splits (train / val / test) | Trained on by |
|---|---|---|---|---|---|
| `obama_bench_train` | 7,104 | the benchmark's `Obama_train.mp4` | five-point | 5,688 / 750 / 354 | Every five-point Stage 1 model: Union hole, Raised and Rectangle hole, Shape-judged, Cross-share, Blanked reference (EX-18, EX-19, EX-22, EX-25); LipsChange on Union hole #1; Stage 2 on Union hole #1 and on Rectangle hole #1 |
| `obama_bench_select`, `_test` | 1,488 / 706 | `Obama_select.mp4`, `Obama_test.mp4` | five-point | | The selection and test clips of the five-point models; `_test` is their sync check during training |
| `obama_bench_train_stable` (+ `_select_stable`, `_test_stable`) | 7,104 | the same three clips | stable points, the face at today's size | as above | Aligned on stable points #1 and #2 (EX-24); Stable rectangle and its Shape-judged 15% arm, #1 and #2; LipsChange on real pairs #1 (`ex33-real-sj15-s42`); Stage 2 on Aligned on stable points and on both Stable rectangle models |
| `obama_bench_train_stable_a` (+ `_select_stable_a`, `_test_stable_a`) | 7,104 | the same three clips | **Framing A** | as above | Framing A #1 and #2 (EX-29), Nose cut #1 and #2 (EX-28), LipsChange on real pairs on Framing A #1 and #2 (EX-33), Stage 2 on Framing A #1 (seeds 42, 43). Also the sync check and the borrowed hole of EX-27's runs |
| `obama_bench_train_stable_b` (+ `_select_stable_b`, `_test_stable_b`) | 7,104 | the same three clips | Framing B: 320 px, the face at today's size | as above | Framing B #1 (EX-29) |
| `obama_addr296_stable_a` | 1,408,193 (15.6 h) | 296 weekly addresses, 2009-2017 | **Framing A** | 1,267,646 / 67,960 / none; `train_2009_2011.txt` 524,880 | EX-27's two runs, stopped at the halt, to be rerun |
| `obama_addr296_stable_a_q1`-`q4` | 351,377 / 355,414 / 352,114 / 349,288 | the quarters of the same 296 | Framing A | none | Merged into `obama_addr296_stable_a`; their frames moved there |
| `obama_addr_pilot` | 14,922 | 3 addresses | five-point | 12,024 / 1,500 / 750 | EX-02's pilot of the addresses |
| `synth_smoke` | 240 | synthetic | | 192 / 24 / 24 | Smoke tests |

The per-run detail (run folder, host, commit) is in `training_runs.json`. The held-out addresses of
[DA-04](../tickets/data/tickets/DA-04-held-out-addresses-as-test-clips/README.md) are scoring clips,
not characters: `{data}/evaluation/obama_addr_*` on Trainer-1, on both framings.

## How each was built

- **The benchmark's characters** (`obama_bench_*`): `prepare_character` on the benchmark's three
  clips, one character per crop. The copies on the three hosts have the same frames and splits, byte
  for byte (2026-12-15); their `metadata.json` differ only in time stamps.
- **The addresses** (`obama_addr296_stable_a`): [EX-27](../tickets/experiments/tickets/EX-27-stage-1-on-more-footage-of-the-same-character/README.md),
  sections "the screen" to "the build":
  1. The archive's MP4s re-encoded to 25 fps (`ex27-addr-get` on Trainer-3, from `98b92bd`).
  2. The screen (`ex27-screen`, Trainer-1, from `e88bc1d`) and the identity pass (`ex27-identity`, Trainer-1, from `c8c8458`). Their run folders are on Trainer-1.
  3. Ten addresses left out whole (`quarters/excluded.txt` in EX-27's folder).
  4. Four quarters prepared on four GPUs (`prep_quarters.sh`, jobs `ex27-prep-q12` and `-q34` on Trainer-3, from `e90c46b`).
  5. The build (`build_character.sh`, job `ex27-build`, from `d26cbf8`): the merge, the borrowed hole, the rejects, the splits by address, the 2009-2011 subset, and the check.

## Where the data lives

On 2026-12-15 the benchmark's characters were on all three hosts. Only Trainer-3 held the addresses
and their quarters; only Trainer-2 held Framing B's characters. [STATUS_AT_HALT](../STATUS_AT_HALT.md)
says where each is after Trainer-2 and Trainer-3 were retired.
