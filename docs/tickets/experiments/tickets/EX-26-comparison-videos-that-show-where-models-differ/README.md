# EX-26: Comparison videos that show where models differ

| | |
|---|---|
| **Type** | Tool (no training, no new metric) |
| **Category** | Measurement |
| **Source** | Oliver (2026-12-11): he compares Stage 1 models by watching their cross-driven renders side by side over the whole test clip (28 s). When two models are close, he cannot tell them apart |
| **Related** | The harness ([EX-01](../EX-01-an-evaluation-harness/README.md)), whose renders it reads; the pick ([DA-03](../../../data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md)), whose candidates it compares |
| **Estimate** | Half a day |
| **Status** | Built (2026-12-11): the tool, its tests, a lips measure as an option, and three examples (the hole's measure at 3 s, the lips' at 3 s and 1.5 s). Oliver has not watched them yet |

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
3. **Disagreement of a frame:** the mean absolute difference between two renders inside the editor's hole (by
   default) or on the lips (item 8), in levels of 0-255; with three or four renders, the largest pair.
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
8. **A lips measure,** `--measure lips`. The default stays `hole` until Oliver chooses.
   - **The region:** each frame's lips region is the edited frame's lips mask together with the driver's
     (self-driven: the edited frame's alone), grown 4 px with a disc, inside the hole. The masks are
     `MaskGenerator.create_lips_mask`, the training's lips masks: the hull of InsightFace's mouth points, grown 6 px.
   - **Why the driver's mask too:** cross-driven, the output's lips take the driver's shape, so the edited frame's
     mask alone can miss them.
   - **What shows the measure:** the cards and the plot's title name it, and the difference panels outline the lips
     region in green, 1 px wide.
   - **The growth, 4 px** (`CompareSettings.LIPS_DILATION_PX`), because a model's lips can open wider than both
     frames'. It is the smallest whole growth that covers, in every frame, the outer lips MediaPipe reads on renders of
     `obama_bench_test`. Past the two masks, they reach at most:
     - 2 px for Fixed mask #1, EMA epoch 29 and Fixed mask #2, epoch 15 (best sync), cross-driven;
     - 3.0 px and 3.6 px for Fixed mask #2, epoch 33 with EX-09's gains of 2 on z_lips and on the mouth blendshapes,
       which open the mouth wider than the driver;
     - 3 px self-driven.

## Done when

- [x] The command writes the video and the plot from 2 to 4 renders, and refuses renders that do not belong together
  (`scripts/tests/test_compare_videos.py`).
- [x] A first example from the existing renders, its frames looked at for label collisions, the zoom's framing and
  the difference panel's visibility.
- [x] The lips measure as an option, with tests of its region on synthetic landmarks (cross- and self-driven, the
  growth, the hole) and of the windows it picks; two examples with it beside the hole's.
- [ ] Oliver has watched the three examples and chosen between them: the hole's or the lips' measure, 3-s or 1.5-s
  windows (below). His choice sets the defaults.

## Progress

### 2026-12-11: the tool and the first example

Made from `dev` @ `7d51b89` with this ticket's changes before they were committed; 37 s on the laptop.

**The example.** Fixed mask #1, EMA epoch 29 against Fixed mask #2, epoch 15 (best sync), cross-driven on
`obama_bench_test`. The files are in `output/evaluation/compare/`:
- the video, `fixed1-ema29_vs_fixed2-best-sync_cross_hole-3s.mp4`: 5 windows of 3 s, 27.4 s in all (re-made with
  the next step's code, so that its cards name the measure; the windows are the same);
- the plot beside it, `fixed1-ema29_vs_fixed2-best-sync_cross_hole-3s_disagreement.png`;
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

This left two questions: measure on the lips rather than the whole hole, so that the collar does not pick the
windows? And shorter windows, to catch the spikes? The next step made examples of both.

### 2026-12-11: the lips measure and two more examples

Made from `dev` @ `fbdc8ef` with this step's changes before they were committed. The commits after `44310cb` touch
no code the tool runs. 42-51 s each on the laptop.

**The examples.** The same two models and spec as the first, in `output/evaluation/compare/`; each video has its
plot beside it, `<name>_disagreement.png`:

| Video | Measure | Windows | Length |
|---|---|---|---|
| `fixed1-ema29_vs_fixed2-best-sync_cross_hole-3s.mp4` | the hole | 5 of 3 s | 27.4 s |
| `fixed1-ema29_vs_fixed2-best-sync_cross_lips-3s.mp4` | the lips | 5 of 3 s | 27.4 s |
| `fixed1-ema29_vs_fixed2-best-sync_cross_lips-1.5s.mp4` | the lips | 5 of 1.5 s | 20.0 s |

The lips region is 5064 px a frame on average, 27% of the hole.

**What they showed:**
- **The lips measure moves the windows.**
  - Its strongest 3-s window, 11.04-14.04 s, holds frames 297-299, as the hole's third does.
  - Its third, 6.44-9.44 s, holds frames 172-174, which no window of the hole's holds.
  - It drops the hole's strongest window, 24.92-27.92 s, where the collar differs (frames 653-673).
  - Its other three overlap the hole's windows by 1.6-2.8 s: 2.80-5.80, 14.08-17.08 and 20.20-23.20 s.
- **How far above the median.** On the lips the median is 3.19 levels and the mean 3.41.
  - The 3-s windows reach 1.04 to 1.26 times the median; the hole's 3-s windows reached 1.02 to 1.16.
  - The 1.5-s windows reach 1.16 to 1.32 times: 11.88-13.40, 3.12-4.64, 6.88-8.40, 4.76-6.28 and 10.08-11.60 s.
  - Single frames reach 3.08 times: 9.84 levels at frame 174 and 9.69 at frame 299, where the hole's measure reads
    5.51 and 5.26.
  - 11 frames are above twice the median on the lips, 3 in the hole.
- **The two measures go together only loosely:** per frame they correlate at r 0.64.
- **By eye** (frames 174, 299 and 95):
  - In a still at frames 174 and 299, the difference is plain. A parts the lips and shows the teeth, nearer to the
    driver's open mouth; B keeps them almost closed. The heat map is brightest between the lips, inside the green
    outline.
  - In playback it is a flicker: each moment is above twice the median for 3 frames (172-174 and 297-299, 120 ms).
    `--slow 4` would hold it for half a second (not tried).
  - At frame 95 (the 1.5-s video's second window) the driver pouts and neither model does, so they agree. The brightest
    strokes are at the collar, outside the green outline. The lips measure finds where the models differ from each
    other, not where they miss the driver.
  - The green outline is 1 px wide and hides none of the heat map.
- **A peak in no window:** frames 16-17 (0.68 s, 8.35 at most) fall in no window of either length. It is a 2-frame
  spike in an otherwise quiet second.

**Open, for Oliver:** which of the three examples shows him the difference best?
- `_hole-3s`: the default, on the whole hole. The collar and the jaw can pick the windows.
- `_lips-3s`: on the lips. Its windows hold both of the lips' largest moments.
- `_lips-1.5s`: on the lips, with shorter windows. They stand further above the median, and each plays in 1.5 s.

His choice sets the defaults of `--measure` and `--seconds`.
