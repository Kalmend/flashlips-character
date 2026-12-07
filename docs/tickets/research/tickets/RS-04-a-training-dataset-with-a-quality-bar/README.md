# RS-04: A training dataset for one character, with a quality bar

| | |
|---|---|
| **Type** | Research (its output is [DATASET.md](../../DATASET.md)) |
| **Depends on** | |
| **Related** | [RS-02](../RS-02-open-source-landscape/README.md) (its benchmark against ComplexSync and MuseTalk needs held-out footage), [RS-03](../RS-03-audit-against-the-two-symptoms/README.md) (confirming a cause needs real data) |
| **Baseline** | `main` @ `ef8f068` |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-07), Opus subagent |

## Motivation

The footage the earlier models were trained on is lost. Without footage of one character there is nothing to train on, nothing to test a fix against, and no way to compare flash-lips with other editors. A public dataset is better than a new recording if other papers already report numbers on the same person: those numbers are a quality bar, so "is it good?" becomes "does it beat X on Sync-C and LPIPS on this clip?".

**Example.** Several per-identity talking-head papers (ER-NeRF, SyncTalk, TalkingGaussian and others) train and evaluate on the same few public clips of one speaker each, and report lip-sync and image metrics per clip. If one of those clips is long and varied enough for this pipeline, we get training data and a bar at once. If none is, we extract from a long public video, and set our own bar by running other editors on it.

## What is asked

1. What the pipeline needs from footage (`scripts/preprocessing/prepare_character.py`, `scripts/data/config.py`): format, frame rate, resolution, audio, one video or many.
2. Candidate datasets with long footage of **one** identity: hours of it, quality, mouth variety, pose and scene variety, a second speaker's audio for cross-driving, licence, and whether it can still be downloaded today.
3. For each, the published numbers on that identity (paper, metric, protocol), so we know the bar.
4. If nothing fits: what to look for in a source video, and a few concrete long public sources with their licences.
5. A recommendation: first choice, runner-up, the bar, and the held-out split.

## Out of scope

- Downloading datasets. Changing code.

## Done when

- [x] [DATASET.md](../../DATASET.md) covers the five items, each claim marked V, I or ?, with links.
- [x] Its first section is the recommendation.

## What was found

Details and sources in [DATASET.md](../../DATASET.md). Nothing is downloaded yet.

- **First choice: Obama.** Train on the White House weekly addresses: about 300 addresses, 17 h, HD, public domain as a US government work, all 301 listed YouTube IDs alive and the archive still serving 1080p MP4s. Measure on the AD-NeRF `Obama` clip, the only identity with a published bar on a fixed clip that includes a 2D mouth editor.
- **The bar** (self-driven, last 728 frames of `Obama.mp4`): ground truth Sync 8.448; Wav2Lip PSNR 30.94, LPIPS 0.0639, LMD 3.318, Sync 7.756; RAD-NeRF 34.00 / 0.0387 / 2.696 / 6.664. Sync-C does not carry across papers, so the harness ([EX-01](../../../experiments/tickets/EX-01-an-evaluation-harness/README.md)) recomputes ground truth and the reference editors on the same frames.
- **Split.** Protocol run: frames 0–7,271 train, 7,272–7,999 test, cut into two files before `prepare_character`. Use-case run: the addresses, with 20% of whole addresses held out.
- **Caveats.** One serious register, so little emotion; no second speaker; 29.97 fps, so re-encode to 25 first; a political figure, so research use only, no public demo (publicity rights apply even without copyright).
- **Runner-up: May** (4 min, the most published numbers, large lip movements) as a second benchmark, not training data. **Add for expressiveness:** one MEAD actor (8 emotions, same sentences across actors). **Watch:** DYNAMITE (arXiv 2612.07516), not released yet.
- **The earlier run** used about 19,800 frames (about 13 min at 25 fps), from the message of commit `713008c`.
- **Two pipeline bugs**, confirmed in code by the main session: [BUG-16](../../../bugs/tickets/BUG-16-stage-2-audio-comes-from-the-wrong-time-when-frames-are-skipped/README.md) (Stage 2's audio from the wrong time for 50/60 fps sources) and [BUG-17](../../../bugs/tickets/BUG-17-the-frame-rate-is-neither-normalised-nor-tracked-per-video/README.md) (29.97 fps stays ~30; mixed rates lose audio; Stage 2 assumes one rate).
