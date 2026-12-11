# EX-26: Comparison videos that show where models differ

| | |
|---|---|
| **Type** | Tool (no training, no new metric) |
| **Category** | Measurement |
| **Source** | Oliver (2026-12-11): he compares Stage 1 models by watching their cross-driven renders side by side over the whole test clip (28 s). When two models are close, he cannot tell them apart |
| **Related** | The harness ([EX-01](../EX-01-an-evaluation-harness/README.md)), whose renders it reads; the pick ([DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md)), whose candidates it compares |
| **Estimate** | Half a day |
| **Status** | Built (2026-12-11): the tool, its tests and a first example. Oliver has not watched the example yet |

## Motivation

The harness scores a model by its numbers, and the renders show what they look like. Between
two close models, such as two of DA-03's candidates, the numbers differ a little and the renders
look alike. Watching both renders through, nobody can say where to look. The tool should:
- cut to the few seconds where the models disagree most;
- enlarge the mouth;
- show a panel that exaggerates the difference.

## What changes

1. **A command:** `python -m flash_lips.scripts.evaluation compare --spec <spec.json> --out <name>.mp4`
   (`scripts/evaluation/tools/compare_videos/`; guide: [compare-videos.md](../../../../dev/tools/compare-videos.md)).
   It takes 2 to 4 of the harness's renders of one clip (`stage1_cross.mkv` or `stage1_self.mkv`), with a title and
   label lines for each.
2. **Checks before anything is drawn:** each render must have the clip's length and frame rate. It must carry the
   driver's audio, which the harness writes into every render, so a self-driven render among cross-driven ones is
   refused. And it must match the clip above the hole, which no editor regenerates.
3. **Disagreement of a frame:** the mean absolute difference between two renders inside the editor's hole, in levels
   of 0-255; with three or four renders, the largest pair.
   - The hole is the fixed mask's region, read from the trained character's latents or from a fixed-mask checkpoint
     that records it. It is the union of the training frames' landmark masks, so it also covers a landmark-mask
     editor's hole.
   - Evaluation's own lower-face box (`ValidityConfig.CONTACT_ROWS` and `CONTACT_COLUMNS`: rows 140-255, columns
     48-207) frames EX-21's contact sheets. It is narrower than the hole (columns 28-227), and it does not follow
     what the editor generates. So the hole's own pixels are measured, and its bounding box frames the zoom.
4. **Windows:** the disagreement is averaged over each run of the window's length (3 s by default). The strongest run
   is taken, then the strongest that does not overlap it, and so on; 5 by default. They play strongest first: a
   viewer who stops after the first has seen the largest difference.
5. **The video:** before each window, a title card with its rank, where it sits in the clip and its disagreement
   against the clip's median. Then the window plays:
   - on top, the driver's mouth and each model's, enlarged 3×;
   - below, each model's difference from the first as a heat map, with the hole's outline;
   - at normal speed with the renders' audio; slowed, without sound.
6. **A plot** of the disagreement over the whole clip, with the windows marked, beside the video.
7. **The MP4 writer** of the validity preview moved to `scripts/evaluation/tools/mp4.py` for both tools, with an
   optional sound track and a thread cap. `media.py` was left alone, because the validity preview hashes it as one of
   its sources.

## Done when

- [x] The command writes the video and the plot from 2 to 4 renders, and refuses renders that do not belong together
  (`scripts/tests/test_compare_videos.py`).
- [x] A first example from the existing renders, its frames looked at for label collisions, the zoom's framing and
  the difference panel's visibility.
- [ ] Oliver has watched the example and says whether it shows him the difference, and whether the disagreement
  should be measured on the lips rather than the whole hole (below).

## Progress

### 2026-12-11: the tool and the first example

Made from `dev` @ `7d51b89` with this ticket's changes before they were committed; 37 s on the laptop.

**The example.** Fixed mask #1, EMA epoch 29 against Fixed mask #2, epoch 15 (best sync), cross-driven on
`obama_bench_test`. The files are in `output/evaluation/compare/`:
- the video, `fixed1-ema29_vs_fixed2-best-sync_cross.mp4`: 5 windows of 3 s, 27.4 s in all;
- the plot beside it, `fixed1-ema29_vs_fixed2-best-sync_cross_disagreement.png`;
- the spec, `fixed1-ema29_vs_fixed2-best-sync_cross.json`.

The hole came from Fixed mask #1's `visual_editor_ema_best_sync.pt`: rows 146-255, columns 28-227, 28.2% of the
crop. Both renders pass the checks: they are 3.4 and 3.5 levels RMS from the clip above the hole, and they carry the
driver's audio sample for sample.

**What it showed:**
- **The two models differ about equally everywhere.** The disagreement per frame has a median of 2.96 levels and a
  mean of 3.08. The five windows reach only 1.02 to 1.16 times the median: 24.9-27.9 s, 3.0-6.0 s, 10.1-13.1 s,
  14.6-17.6 s and 18.8-21.8 s.
- **The larger differences are single-frame spikes,** up to 7.49 at frame 672 (26.9 s). A 3-s window averages them
  away. With 1-s windows (`--seconds 1`) the strongest reaches 1.39 times the median, at 26.4 s.
- **Half the disagreement is at the bottom of the hole, not on the lips.** Rows 215-255 (the chin, the jaw's edge
  and the shirt collar) hold 51% of it, on 44% of the hole's pixels. The hole's two bottom corners, where the collar
  is, hold 32% on 22%. The difference panels show it: the brightest strokes are the collar's and the jaw's edges.
- **The largest spikes are at the collar.** At frames 672-673 and 653-654 the lips differ by 3.7-4.7 levels. Over
  all frames they differ by 3.9 on average, inside the edited frame's lips mask.
- **The lips differ most at other frames.** At frames 173, 174 and 299 they differ by 11.9-13.4 levels, where the
  hole's measure reads only 5.3-5.5. Per frame, the hole's measure and the lips' correlate at r 0.62. A lips-only
  measure would pick other 3-s windows: the first at 11.2 s, at 1.27 times its median. (One-off check, not in the
  tool. The lips mask is `MaskGenerator.create_lips_mask` of the edited frame; cross-driven, the output's lips take
  the driver's shape, so the edited frame's mask may miss part of them.)
- **By eye** (frames 104, 317 and 672): the driver's mouth is more open than either model's, the muted mouth. At
  frame 104 (window 2) the driver's lips part and both models keep them closed; their lip lines differ a little. At
  frame 317 (window 3) the teeth differ. At frame 672 (window 1) the collar's edge differs, and the mouths barely.

A run with three renders checked the wider layout: Fixed mask #1 at EMA epochs 29 and 34, and Fixed mask #2,
epoch 15 (best sync), one window, slowed 2×. It is 2610 px wide and has no sound track.

**Open:**
- Measure on the lips rather than the whole hole, so that the collar does not pick the windows? The lips mask would
  be the edited frame's and the driver's lips masks together, inside the hole.
- Shorter default windows, to catch the spikes?

These are Oliver's calls.
