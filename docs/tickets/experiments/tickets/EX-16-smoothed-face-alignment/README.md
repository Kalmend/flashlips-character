# EX-16: Smoothed face alignment across frames

| | |
|---|---|
| **Type** | Experiment (preprocessing and inference) |
| **Category** | Temporal stability |
| **Source** | [LANDSCAPE.md](../../../research/LANDSCAPE.md) §7.5 (smoothing the alignment fixed a "twitch" in [2612.05183](https://arxiv.org/abs/2612.05183); MuseTalk's per-frame generation is the stated cause of its jitter) |
| **Depends on** | [EX-02](../EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md), [EX-07](../EX-07-compositing-where-the-seam-sits/README.md) (the paste-back uses the same transforms) |
| **Related** | |
| **Estimate** | 1 day |
| **Status** | Proposed (2026-12-07) |

## Motivation

flash-lips edits every frame on its own, like MuseTalk, whose jitter its authors attribute to exactly that. Each frame is cropped with its own InsightFace 5-point similarity warp (`face_extraction.py`), so landmark noise moves the crop a pixel or two from frame to frame. The editor then sees, and the paste-back undoes, a face that shakes. Smoothing the alignment over time is cheap and needs no retraining at inference.

**Example.** The one-character lip-reader paper (2612.05183) reports that smoothing the per-frame face alignment removed a visible twitch.

## What to try

1. Smooth the 5-point landmarks (or the similarity transform's parameters) with a causal filter: an EMA, or a One Euro filter (adapts its smoothing to speed, so fast head turns are not delayed).
2. Apply it at inference first; then in preprocessing, so training crops match.

## How to measure

Frame-to-frame jitter of the crop transform and of mouth landmarks on the output, on still-headed held-out clips; lag of the crop on fast head turns; any change in EX-01's metrics.

## Out of scope

- Temporal losses or multi-frame models.

## Done when

- [ ] Jitter and lag with and without smoothing, and the filter chosen.
