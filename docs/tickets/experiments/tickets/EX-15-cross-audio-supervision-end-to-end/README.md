# EX-15: Cross-audio supervision in an end-to-end fine-tune of Stage 2 and the editor

| | |
|---|---|
| **Type** | Experiment (a new training mode) |
| **Category** | Audio (Stage 2) |
| **Source** | [LANDSCAPE.md](../../../research/LANDSCAPE.md) §1 item 4, §7.2 item 1 (VidDub's replacement-aware cross-audio supervision) |
| **Depends on** | [EX-11](../EX-11-a-sync-or-lip-reading-loss/README.md) (the sync loss), [EX-12](../EX-12-pretrained-streaming-speech-features/README.md) (the Stage 2 to fine-tune) |
| **Related** | [EX-13](../EX-13-stage-2-conditioning-from-v3/README.md) |
| **Estimate** | 3 days, plus a fine-tune run |
| **Status** | Proposed (2026-12-07) |

## Motivation

Stage 1 and Stage 2 are trained apart: the editor learns from z_lips extracted from frames, Stage 2 learns to imitate those vectors from audio. Neither ever sees the case that matters, the character's face driven by **someone else's** speech. When audio is swapped there is no ground-truth frame, so a reconstruction loss would pull the mouth back toward the source's mouth, which is wrong. VidDub's answer: when the audio is replaced, mask out the source-mouth reconstruction loss and let a sync loss supervise the mouth alone, keeping reconstruction everywhere else.

**Example.** The use case drives the character with different speakers. A model trained only on the character's own voice and frames has never been graded on how well it follows another voice.

## What to try

1. Chain Stage 2 and the editor so gradients flow from the output frames into Stage 2 (and optionally the editor).
2. For a share of batches, replace the audio with another speaker's; on those, drop the mouth-region reconstruction terms and apply EX-11's sync or lip-reader loss to the mouth, while keeping reconstruction outside the mouth.
3. Fine-tune from the best EX-11 editor and EX-12 Stage 2.

## How to measure

EX-01's cross-driven Sync-C, mouth opening and a lip-reader word error rate; self-driven LPIPS (it must not get worse).

## Out of scope

- Training from scratch end to end.

## Done when

- [ ] Cross-driven metrics before and after the fine-tune, with the self-driven ones as a check.
- [ ] A decision on whether the end-to-end fine-tune becomes part of the training recipe.
