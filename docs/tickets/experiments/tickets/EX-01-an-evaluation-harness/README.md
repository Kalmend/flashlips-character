# EX-01: An evaluation harness: lip sync, mouth opening, seam colour and speed

| | |
|---|---|
| **Type** | Experiment infrastructure (new code: an evaluation script and a validation hook in the trainers) |
| **Category** | Measurement |
| **Source** | [LANDSCAPE.md](../../../research/LANDSCAPE.md) §1 item 2, §7.1 item 7, §7.2 items 4-5; [PAPER.md](../../../research/PAPER.md) §4.4 (LipScore, Table 1) |
| **Depends on** | [RS-04](../../../research/tickets/RS-04-a-training-dataset-with-a-quality-bar/README.md) (the held-out footage and the published metrics to match) |
| **Related** | Every other EX ticket measures with this |
| **Estimate** | 2-3 days |
| **Status** | Proposed (2026-12-07) |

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
- [ ] On RS-04's dataset, the ground truth scores what the published papers report for it (Sync-C of the real video), which shows the harness measures the same thing they do.
- [ ] Stage 1 and Stage 2 training logs the sync and mouth-opening metrics and keeps the best-by-sync checkpoint.
