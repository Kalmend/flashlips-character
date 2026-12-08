# EX-01: An evaluation harness: lip sync, mouth opening, seam colour and speed

| | |
|---|---|
| **Type** | Experiment infrastructure (new code: an evaluation script and a validation hook in the trainers) |
| **Category** | Measurement |
| **Source** | [LANDSCAPE.md](../../../research/LANDSCAPE.md) §1 item 2, §7.1 item 7, §7.2 items 4-5; [PAPER.md](../../../research/PAPER.md) §4.4 (LipScore, Table 1) |
| **Depends on** | [RS-04](../../../research/tickets/RS-04-a-training-dataset-with-a-quality-bar/README.md) (the held-out footage and the published metrics to match) |
| **Related** | Every other EX ticket measures with this |
| **Estimate** | 2-3 days |
| **Status** | In progress (2026-12-07): the harness, its tests and the Stage 1 hook are done; the Stage 2 hook and the audio-to-first-frame latency are left |

## Motivation

Both symptoms were judged by eye. "The mouth looks muted" and "the colour looks off" cannot tell a better model from a worse one, or show that a change helped. The trainers also pick the best checkpoint by validation loss (`stage1_trainer.py`, `best_val_loss`), and loss is the wrong signal for the muted mouth: in a Ditto fine-tuning reproduction the loss fell to 0.002 while SyncNet confidence collapsed from 8.7 to under 5 (LANDSCAPE §7.2 item 5).

**Example.** A model that copies the reference frame's mouth can have a low reconstruction loss and a muted mouth. A mouth-opening metric against the ground truth shows it; the loss does not.

## What to build

1. **An evaluation script** that takes a model (or another editor's output video, for EX-03) and a held-out clip and reports:
   - **Lip sync:** Sync-C and Sync-D (LSE-C, LSE-D) with the public `syncnet_python` model, on self-driven audio (the clip's own) and on cross-driven audio (another speaker). If RS-04's quality bar uses another metric (LipScore, LMD), add that too.
   - **Mouth opening:** the inner-lip distance or mouth aspect ratio from landmarks on the output, against the same measure on the ground-truth frames (self-driven), as a ratio and as a per-frame correlation. Below 1 means muted.
   - **Seam colour:** the CIE ΔE between the output and the source in a skin ring just outside the mouth mask, and in a ring at the crop's edge if the crop is pasted into a larger frame. Measure skin only, never the mouth's inside: open and closed mouths have different colour statistics (LANDSCAPE §7.1 item 7).
   - **Image quality:** PSNR, SSIM and LPIPS on self-driven frames, and FID if RS-04's bar uses it.
   - **Speed:** frames per second end to end (crop, edit, decode, paste back) on the GPU it runs on, and the latency from audio arriving to the first frame.
2. **A validation hook in the trainers** that computes the mouth-opening ratio and Sync-C on a fixed validation clip every N epochs, logs them to TensorBoard, and keeps a `*_best_sync.pt` checkpoint next to the loss-based one.

## Out of scope

- Changing any model. Choosing between the two checkpoints: each experiment reports both.

## Done when

- [ ] One command reports every metric above for a checkpoint and a held-out clip, self-driven and cross-driven.
- [x] On RS-04's dataset, the ground truth scores what the published papers report for it (Sync-C of the real video), which shows the harness measures the same thing they do.
- [ ] Stage 1 and Stage 2 training logs the sync and mouth-opening metrics and keeps the best-by-sync checkpoint.

## What was done

Committed to `dev` on top of `075d71f` (bug group 3, whose `inference/audio_to_video.py` the audio path uses). The numbers below were measured on the laptop; nothing was run on a host.

### Files

- `scripts/evaluation/` (new):
  - `score.py`: the core. It scores output frames (one 256-px aligned crop per clip frame) against a held-out clip and does not care what made them: this repo's editor, the audio path, or another editor's video (EX-03).
  - `stage1.py`: the editor driven by held-out frames with training's validation inputs (the frame with its mouth mask zeroed, a reference from the trained character's pool drawn with the dataset's seed, z_lips from the lips encoder on the driving frame's blendshapes, unmasked frame and mouth mask). A LipsChange editor (Stage 1.5, `lipschange_*.pt`) gets the whole frame instead of the masked one, as at inference; `run_editor` and `measure_speed` take the kind (`editor_type`). Self-driven, and cross-driven by the clip shifted by half its length (frames, landmarks, blendshapes and audio together) or by another prepared clip. Also the speed measurement.
  - `audio_driven.py`: a thin adapter to BUG-13's `inference/audio_to_video.py` (`load_models`, `render`); it hands `render` the clip's frame numbers and audio and scores what comes back.
  - `validation.py`: `Stage1SyncValidation`, the trainer's hook (below).
  - `syncnet/`: a port of joonson/syncnet_python (MIT, licence copied in): the SyncNet model, its S3FD detector, face tracking, cropping and the LSE computation.
  - `metrics.py`, `landmarks.py` (FAN), `clip.py` (loads a prepared clip and its audio), `media.py` (PyAV video and audio; lossless `.mkv` output), `weights.py` (download with SHA-256 check), `config.py` (every constant, with its source), `cli.py`.
- `scripts/models/character_loader.py`: `EDITOR_TYPES`, the two kinds of editor, and `editor_type_of`, the kind from a checkpoint's file name (also used by `inference/audio_to_video.py`).
- `scripts/training/stage1_trainer.py`: the validation hook. `train_stage1.py` and `configs/base.yaml`: its two settings, `training.sync_val_clip` (null = off) and `training.sync_val_frames` (250).
- `requirements.txt`: `lpips==0.1.4`, `python_speech_features==0.6`, `face-alignment==1.4.1`, `scikit-image==0.26.0`. `pyproject.toml`: the two new packages.
- `scripts/deployment/ec2_transfer.py`: `ec2 fetch`'s best selections also take the best-Sync-C checkpoints (`*_best_sync.pt`).
- `scripts/tests/test_evaluation.py`.

### Command line

```
# The editor alone (Stage 1 or LipsChange), self- and cross-driven, every metric, the ground truth's row and the speed
python -m flash_lips.scripts.evaluation stage1 --checkpoint-dir checkpoints/<character> \
    --clip data/characters/obama_bench_test --references data/characters/<character> --out stage1.json
# Two given files instead of the best of a directory; the editor's kind comes from its name
python -m flash_lips.scripts.evaluation stage1 --editor lipschange_best.pt --encoder lips_encoder_best.pt \
    --clip data/characters/obama_bench_test --references data/characters/<character>

# The whole pipeline from audio (BUG-13's entry point); cross-driven with --driving-audio
python -m flash_lips.scripts.evaluation audio --checkpoint-dir checkpoints/<character> \
    --clip data/characters/obama_bench_test [--driving-audio other.wav]

# Another editor's output: a 25 fps video of aligned crops, one per clip frame
python -m flash_lips.scripts.evaluation video --video out.mkv --clip data/characters/obama_bench_test --mode self

# The clip's crops and audio as a lossless video (the input for other editors), and Sync of any video
python -m flash_lips.scripts.evaluation export --clip data/characters/obama_bench_test --out clip.mkv
python -m flash_lips.scripts.evaluation sync --video Obama_test.mp4
```

A held-out clip is a character directory made by `prepare_character` (plus `extract_blendshapes` for `stage1`) from a 25 fps video. Its audio is cut to the kept frames: each frame gets the 40 ms at its own source frame, so frames and audio stay aligned across the frames preprocessing dropped. Every report has a `ground_truth` row: the clip's own frames scored the same way, the bar for that clip.

### Metrics

| Metric | Definition | Source |
|---|---|---|
| Sync-C, Sync-D (LSE-C, LSE-D), offset | S3FD at 0.25 scale, one face track over the clip, the 224-px crop, 13 MFCCs, 5-frame windows, ±15-frame offset search; LSE-D the smallest mean distance, LSE-C the median over offsets minus it. The reference's XVID and MJPEG round trip is repeated (`--no-sync-codecs` turns it off) | syncnet_python `run_pipeline.py`, `SyncNetInstance.evaluate`; Wav2Lip `evaluation/` |
| LMD | 20 FAN mouth points (48-67), each set centred on its mean, mean point distance, in 256-crop pixels | RAD-NeRF / TalkingGaussian `LMDMeter` |
| Mouth opening | FAN inner-lip gap (pairs 61-67, 62-66, 63-65) over the outer-eye-corner distance (36-45). Reported: ratio of the means (below 1 is muted), ratio of the spreads, per-frame correlation | this ticket |
| Seam ΔE | CIE76 ΔE between the mean L\*a\*b\* of output and source in an 8-px band on each side of the editor's mouth-mask edge, inside the face hull, with the lips (grown 8 px) and non-skin (source L\* outside 35-235 of 255) left out; the signed L\*a\*b\* shift too | LANDSCAPE §7.1 item 7; VidDub's skin range |
| PSNR, SSIM, LPIPS | per frame, on the whole crop and on the mouth box (the lips encoder's `mouth_crop_box`); SSIM Gaussian σ 1.5; LPIPS AlexNet. Self-driven only | RAD-NeRF / TalkingGaussian meters |
| Speed | per-frame time at batch 1: InsightFace crop, mouth mask, editor (reference latent cached); fps and per-frame latency from their sum | this ticket |

How far each of these can be trusted on real footage (its calibration, what else moves it, its noise floor and the reading rule for a biased one) is measured in [EX-21](../EX-21-do-the-metrics-measure-what-they-claim/README.md).

Not added: FID and LipScore (RS-04's Obama bar uses neither), the ring at the crop's edge (nothing pastes the crop back yet, EX-07).

LMD is in 256-crop pixels; the published table's are 450-px frame pixels. On the benchmark clip one crop pixel is 0.93 frame pixels (FAN outer-eye-corner distance in the source frame over the crop, median of 40 frames, range 0.88-0.98), so multiply by 0.93 to compare with Wav2Lip's 3.318 and RAD-NeRF's 2.696.

### Downloads

All into the torch hub cache (`torch.hub.get_dir()/checkpoints`), never the repository:
`syncnet_v2.model` (55 MB) and `sfd_face.pth` (90 MB) from the VGG lipsync page, checked by SHA-256 in `config.py`; FAN `2DFAN4` (96 MB) and its `s3fd` (90 MB) by `face_alignment`; torchvision's AlexNet (244 MB) by `lpips`. Preparing a clip locally also needs MediaPipe's `face_landmarker.task` (3.8 MB, `MEDIAPIPE_FACE_LANDMARKER_PATH`).

### Ground truth against the published number

`sync --video Obama_test.mp4` on the whole AD-NeRF test clip (728 frames, 450 px): **Sync-C 8.546**, Sync-D 6.786, offset −6. RAD-NeRF Table 1 gives 8.448 (DATASET.md §4.1): 0.10 above, within the spread between papers (DATASET.md §4). Without the codec round trip it is 8.79, so the round trip is on by default.

Found on the way:

- **The clip's audio is 6 frames (240 ms) behind its video**, in the train part too: SyncNet's offset is −6, and the tests check the sign (audio delayed by k frames gives offset −k). Sync-C searches ±15 frames and does not mind, but an audio-driven model trained on this footage learns mouths 240 ms early, which lowers its per-frame mouth correlation and LMD. For DA-01 and EX-02: move the Obama audio 6 frames earlier when preparing the data, or confirm the offset another way first. Done in [DA-02](../../../data/tickets/DA-02-each-videos-audio-video-offset/README.md): preprocessing measures and applies each video's offset, and the harness reads it from `metadata.json`.
- **The bar for our crops is lower than the published one.** The prepared clip keeps 706 of 728 frames (8 cuts where InsightFace lost the face), and the 256-px aligned crop is tighter than S3FD's box, so SyncNet sees grey padding. Its ground truth scores 8.116. Models must be compared with that row, not with 8.448: the cuts cost about 0.25 and the padding about 0.19.

### A model through the whole Stage 1 path

No model trained on Obama exists yet, so the Stage 1 path was run end to end with a smoke checkpoint (3 epochs on a synthetic character) on the first 60 frames of the prepared clip, self-driven. Every metric came out, and they say what they should about a model that has not learned the face: Sync-C 2.14 against the ground truth's 9.98 on the same frames, opening ratio 0.20, LMD 8.7 px, seam ΔE 48 inside the mask (the generated skin is dark: L\* −39) and 3.6 outside, PSNR 15.9 (9.6 on the mouth box). Speed on this laptop's RTX 1000 Ada, fp32, batch 1: crop 50 ms, mask 0.4 ms, edit 149 ms, so 5.0 frames/s and 199 ms per frame; the trainers' L40S will differ.

### The training hook

With `training.sync_val_clip` set, rank 0 runs `Stage1SyncValidation` on the validation epochs (`_is_validation_epoch`, the same as the loss validation), for the live and the EMA models: the clip's first `sync_val_frames` frames edited twice:

- self-driven, each frame with its own z_lips: Sync-C, Sync-D and offset with the clip's audio, and the mouth-opening ratio, spread ratio and correlation against the ground truth;
- cross-driven, each frame with the z_lips and audio of the frame half the scored frames later, wrapping round (`shifted_driver`, as the `stage1` command drives the whole clip): the same numbers against the driver, prefixed `cross_`, and `cross_opening_corr_edited`, the correlation of the output's opening with the edited frame's own.

Self-driven, what the mask leaves of the frame agrees with z_lips, so a model that reads the mouth from the frame scores well; only the cross-driven numbers show whether the mouth follows z_lips. [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) found that gap: its Stage 1 editors score Sync-C 7.9 and opening ratio 0.99 self-driven, but 4.2-4.5 and a range of motion about 22% smaller cross-driven, with the output's opening partly following the edited frame (correlation 0.28-0.35). The cross-driven pass doubles the hook's editing and scoring time.

The numbers go to TensorBoard under `sync/` and `sync_ema/` (with the ground truth's Sync-C as `gt_sync_c`), the log prints both passes' main numbers, and the models of the highest self-driven Sync-C are saved as `lips_encoder_best_sync.pt` / `visual_editor_best_sync.pt` (`*_ema_best_sync.pt` for EMA), next to the loss-based ones; selection does not use the cross-driven numbers. `best_sync_c` is kept in the checkpoint for resume. SyncNet and FAN use the ground truth's face boxes for the output (the same aligned crop), so an early, blurred output is measured rather than failing face detection. The references come from the trained character's pool.

### Tests

`scripts/tests/test_evaluation.py`: 43 fast tests on synthetic inputs, no download, and 2 slow ones. The fast ones:

- identical frames give PSNR inf and SSIM 1, a known error gives its PSNR; mouth boxes follow the lips;
- the opening is the gap over the eye distance; identical mouths give ratio 1, correlation 1 and LMD 0; a mouth half shut gives ratio 0.5; LMD ignores where the mouth is but not its shape;
- seam ΔE: 0 for identical frames, the expected ΔE for a colour shift outside the mask (and 0 inside), the expected shift for a changed generated region, 0 when only the mouth changes; the bands lie in the face on each side of the edge; non-skin raises;
- sync scoring on synthetic embeddings: matching audio is confident at offset 0, a shift within ±15 is found, a shift beyond it lowers the confidence; the MFCC rate; one track bridges missed frames; small faces make no track; the crop is BGR with grey padding;
- the lossless video round trip; a clip's audio follows its kept frames across a gap; other frame rates and missing blendshapes raise;
- the editor gets training's inputs (masked frame, references by the dataset's seed, the driver's blendshapes, frame and mask); a LipsChange editor gets the whole frame; an unknown editor kind is refused; a shifted driver moves mouth and audio together;
- the audio adapter calls BUG-13's `render` with the clip's frames, in order;
- the trainer hook: runs on the validation epochs for both models, `*_best_sync.pt` follows the highest Sync-C, the numbers reach TensorBoard (the cross-driven ones too), live only without EMA, off in the base config;
- the cross-driven opening tells the driver from the edited frame: an output that copies the edited frame's opening correlates with it and not with the driver.

Slow (`--slow`, with downloads; both pass locally in 4 min): the command line on 100 frames of the benchmark clip prepared from scratch (ground truth against itself: PSNR inf, ΔE 0, ratio 1, LMD 0, its own Sync; audio 2 s late loses more than 3 Sync-C, 4 frames late moves the offset by 4), and the training validation on the prepared clip (the ground truth scores its own Sync-C and ratio 1; a still mouth loses Sync-C and correlation; cross-driven, the driver's own frames score its Sync-C and ratio 1, and the unchanged edited frames correlate with themselves, not the driver, and lose more than 2 Sync-C).

The whole suite (2026-12-08, with the cross-driven pass): 665 passed, 28 skipped.

### Left

- **The Stage 2 hook** (`train_stage2.py`): not started. That file is being changed for bug group 3; `Stage1SyncValidation.score` takes any frames, so the hook needs only the frames Stage 2's z_lips make through the editor (BUG-13's `render`).
- **Latency from audio to the first frame**: the audio path is scored but not timed. It needs Stage 2's look-ahead from BUG-13's entry point.
- **Paste-back** is not in the speed (EX-07).
- The audio path has not been run on a real Stage 2 checkpoint (none exists for Obama); its adapter is tested against a stand-in `render`. `render` takes its reference from the held-out clip's own reference pool, not the trained character's as the Stage 1 path does, so the clip must be prepared with references.
