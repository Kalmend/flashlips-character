# EX-11: A sync or lip-reading loss on the editor's output

| | |
|---|---|
| **Type** | Experiment (a new loss term behind config) |
| **Category** | Lips representation and expressiveness |
| **Source** | [LANDSCAPE.md](../../../research/LANDSCAPE.md) §1 item 4, §7.2 items 3 and 4; [PAPER.md](../../../research/PAPER.md) §4.4 (no loss aims at mouth amplitude) |
| **Depends on** | [EX-01](../EX-01-an-evaluation-harness/README.md) (the sync model), [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) |
| **Related** | [EX-15](../EX-15-cross-audio-supervision-end-to-end/README.md) (the same loss in an end-to-end fine-tune) |
| **Estimate** | 2-3 days, plus a Stage 1 run per variant |
| **Status** | Proposed (2026-12-07) |

## Motivation

Every loss in Eq. 9 is a reconstruction loss (L1 and perceptual). A deterministic editor trained with L1 learns the average mouth first and the extremes last, and with one character and a short run it may never reach them ([AUDIT.md](../../../research/AUDIT.md) §3 E6). The paper has no loss aimed at how far the mouth moves. Other editors add a loss that rewards a mouth that matches the speech: a SyncNet loss, or a lip-reader loss.

**Example.** A December 2026 paper ([2612.05183](https://arxiv.org/abs/2612.05183)) trained a lip-reader loss on one MetaHuman character and cut AV-HuBERT's word error rate on the output from 67% to 32%, for 73 USD of GPU time. MuseTalk uses a SyncNet loss at λ = 0.05.

## What to try

1. **Variant A, SyncNet loss:** a frozen SyncNet scores the editor's output mouth crops (a 5-frame window) against the audio; add its loss at λ = 0.05 to Eq. 9. This needs windows of consecutive frames in the Stage 1 batch, and audio, which the Stage 1 dataset does not load yet.
2. **Variant B, lip-reader loss:** a frozen visual speech recogniser (AV-HuBERT or Auto-AVSR) on the output mouth crops, with the transcript as the target, as in 2612.05183. Needs a transcript (Whisper on the training audio).
3. Fine-tune from the baseline checkpoint first (cheaper than training from scratch).

Caveat from the research: SyncNet and lip-readers miss visual defects, and Wav2Lip's Sync-C beats the ground truth. Use them as losses, and keep LPIPS and EX-01's mouth-opening ratio as the judge, not Sync-C alone.

## How to measure

EX-01's mouth-opening ratio, Sync-C/D, a lip-reader word error rate on the output, and LPIPS (the loss must not buy sync with artefacts).

## Out of scope

- Supervising Stage 2 with these losses (EX-15).

## Done when

- [ ] Both variants against the baseline on the metrics above.
- [ ] A decision on which loss and weight to keep.
