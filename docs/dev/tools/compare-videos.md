# Comparison videos: where two models differ

The comparison video cuts two to four of the harness's renders of one clip to the few seconds
where they disagree most. Each model's mouth is enlarged, and a heat map exaggerates the
difference. A plot of the disagreement over the whole clip is written beside the video.
The ticket is [EX-26](../../tickets/experiments/tickets/EX-26-comparison-videos-that-show-where-models-differ/README.md).

```
python -m flash_lips.scripts.evaluation compare --spec spec.json --out output/evaluation/compare/name.mp4
```

## The spec

```json
{
  "title": ["Fixed mask #1, EMA epoch 29 against Fixed mask #2, epoch 15 (best sync)",
            "cross-driven on obama_bench_test"],
  "clip": "data/characters/obama_bench_test",
  "clip_audio": "output/ec2/trainer-1/obama-samples/output/clip/Obama_test.mp4",
  "driven": "cross",
  "hole": "output/ec2/trainer-2/ex22-stage1-fixed/output/obama_bench_train/visual_editor_ema_best_sync.pt",
  "panels": [
    {"video": "output/ec2/trainer-2/da03-score-t2-arms2/output/ex22-pick-test/ema_epoch029/stage1_cross.mkv",
     "lines": ["Fixed mask #1, EMA epoch 29", "the current model (DA-03's pick)"]},
    {"video": "output/ec2/trainer-1/ex22-score-s43/output/best_sync/stage1_cross.mkv",
     "lines": ["Fixed mask #2, epoch 15 (best sync)"]}
  ]
}
```

| Key | Meaning |
|---|---|
| `title` | Lines on each window's title card and above the plot |
| `clip` | The prepared clip the renders edit, as the harness's `--clip` |
| `clip_audio` | Optional: the clip's source video, if not at the path its `metadata.json` records (the laptop keeps `Obama_test.mp4` under `output/ec2/trainer-1/obama-samples/`) |
| `driven` | `cross` (the harness's driver: the clip half its length later) or `self` |
| `hole` | Where the editor's hole comes from: the trained character's directory (its `latents/editor_mask_fixed.npy`, written by `precompute_latents --editor-mask fixed`) or a fixed-mask `visual_editor_*.pt`, which records the region |
| `panels` | 2 to 4 renders, each with label lines. The first is A; the others are compared against it |

Relative paths are taken from the repository's root. Label models by their plain names from
[OVERVIEW.md](../../tickets/OVERVIEW.md).

## Options

| Option | Default | Meaning |
|---|---|---|
| `--windows` | 5 | How many windows. Fewer if no more fit without overlapping |
| `--seconds` | 3 | Each window's length |
| `--measure` | `hole` | Where the disagreement is measured: `hole` (the editor's whole hole) or `lips` (the lips region, below) |
| `--margin` | 8 | Pixels of the 256-px crop around the hole's bounding box |
| `--zoom` | 3 | Enlargement, a whole factor. Each pixel becomes a block, nothing is interpolated |
| `--gain` | 8 | The difference panels' gain: a mean difference of 255/gain levels is the brightest colour |
| `--slow` | 1 | Slow motion: each frame is shown this many times. Above 1 the video has no sound |
| `--threads` | 8 | The video encoder's threads |

With four renders at `--zoom 3` the video is 3264 px wide; `--zoom 2` keeps it under 2200.

## What is checked first

| Check | If it fails |
|---|---|
| The spec has its keys and 2 to 4 panels, no render twice, every render on disk | `ValueError` or `FileNotFoundError` naming the key or file |
| Every render has the clip's frame count, frame size and 25 fps | `ValueError` naming each render's length |
| Every render carries the driver's audio, which the harness writes into each render | `ValueError`: a self-driven render among cross-driven ones, or a render driven by another clip |
| Above the hole, which no editor regenerates, each render matches the clip: RMS under 5 levels (a render of its own frames is about 3.4, one frame off 7.3) | `ValueError`: a render of another clip, or of other frames |
| With `--measure lips`: every frame has a lips region inside the hole | `ValueError` naming the frames: their landmarks are missing or off the face |
| The renders differ where they are measured | `ValueError`: two panels are the same model |
| Every label and caption fits its panel | `ValueError`: shorten it, or raise `--zoom` or `--margin` |

## What the video shows

- **Disagreement of a frame:** the mean absolute difference between two renders over the measured pixels
  and the three channels, in levels of 0-255. With three or four renders it is the largest over all pairs.
  The measured pixels are:
  - `--measure hole`: the hole's. They include the chin, the jaw's edge and the collar, which can pick the
    windows when the mouths barely differ.
  - `--measure lips`: each frame's lips region. It joins the edited frame's lips mask with the driver's
    (self-driven, the edited frame's alone), grows it by `LIPS_DILATION_PX` (4 px) and keeps what is
    inside the hole. The masks are `MaskGenerator.create_lips_mask`: the hull of the lip
    landmarks, grown 6 px. The extra 4 px cover a model's lips when they open wider than both frames' lips;
    in renders of `obama_bench_test`, MediaPipe's outer lips reach at most 3.6 px past the two masks.
    The region is about a quarter of the hole.
- **Windows:** the disagreement averaged over each run of `--seconds`; the strongest run, then
  the strongest that does not overlap it, and so on. They play strongest first.
- **Title card (2.5 s) before each window:** its rank, the measure that picked it, where it sits in
  the clip, and its disagreement against the clip's median.
- **The window:** on top, the driver's mouth (self-driven: the frame itself) and each model's
  mouth, cropped to the hole's bounding box plus the margin. Below them:
  - where the frame sits in the clip, its disagreement, and a timeline;
  - the heat map's scale;
  - each model's difference from A, with the hole's outline in blue. With `--measure lips`, the
    frame's lips region is outlined too, in green, 1 px wide.
- **Sound:** at `--slow 1` the renders' audio plays, cut to the window, silent on the cards.

**Outputs:** `<name>.mp4` (H.264 and AAC), and `<name>_disagreement.png` beside it. The PNG
plots the disagreement of every frame with the windows as numbered bands, so you can see
whether the models differ everywhere or in bursts; its title names the measure. The command
prints a JSON summary: the measure, the windows, the disagreement's median, mean and maximum,
each render's RMS above the hole, and with `--measure lips` the lips region's size.

Name the videos of one pair of models after the pair and the options, such as
`fixed1-ema29_vs_fixed2-best-sync_cross_lips-3s.mp4`, so that they sort together.

**Time:** about 40 s on the laptop for two renders of `obama_bench_test`. Reading the hole
from an editor checkpoint loads it once. No GPU is needed.
