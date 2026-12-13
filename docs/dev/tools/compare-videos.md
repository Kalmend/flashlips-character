# Comparison videos: where two models differ

The comparison video cuts two to four of the harness's renders of one clip to the few seconds
where they disagree most. Each model's mouth is enlarged, and heat maps exaggerate how far
each model's lips are from the driver's and how far the models are from each other. A plot of
the disagreement over the whole clip is written beside the video. The same spec also makes a
[frame browser](#the-frame-browser): the frames where the models differ most on the lips, as
stills on a page, with a large view that flips between the models.
The ticket is [EX-26](../../tickets/experiments/tickets/EX-26-comparison-videos-that-show-where-models-differ/README.md).

```
python -m flash_lips.scripts.evaluation compare --spec spec.json --out output/evaluation/compare/name.mp4
python -m flash_lips.scripts.evaluation browse --spec spec.json --out output/evaluation/compare/name_frames
```

## The spec

```json
{
  "title": ["Union hole #1, EMA epoch 29 against Union hole #2, epoch 15 (best sync)",
            "cross-driven on obama_bench_test"],
  "clip": "data/characters/obama_bench_test",
  "clip_audio": "output/ec2/trainer-1/obama-samples/output/clip/Obama_test.mp4",
  "driven": "cross",
  "hole": "output/ec2/trainer-2/ex22-stage1-fixed/output/obama_bench_train/visual_editor_ema_best_sync.pt",
  "panels": [
    {"video": "output/ec2/trainer-2/da03-score-t2-arms2/output/ex22-pick-test/ema_epoch029/stage1_cross.mkv",
     "lines": ["Union hole #1, EMA epoch 29", "the current model (DA-03's pick)"]},
    {"video": "output/ec2/trainer-1/ex22-score-s43/output/best_sync/stage1_cross.mkv",
     "lines": ["Union hole #2, epoch 15 (best sync)"]}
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
| `--measure` | `lips` | Where the disagreement is measured: `lips` (the lips region, below) or `hole` (the editor's whole hole) |
| `--margin` | 8 | Pixels of the 256-px crop around the hole's bounding box |
| `--zoom` | 3 | Enlargement, a whole factor. Each pixel becomes a block, nothing is interpolated |
| `--gain` | 8 | The gain of the panels against A: a mean difference of 255/gain levels is the brightest colour |
| `--driver-gain` | 4 | The gain of the panels against the driver. Lower than `--gain`: a model is 8 levels from the driver on the lips on average, against 2-3 between two close models |
| `--slow` | 1 | Slow motion: each frame is shown this many times. Above 1 the video has no sound |
| `--top-rms-max` | 5 | The largest RMS difference above the hole that passes the check that a render edits the clip's frames (below). The default fits the benchmark clips. Footage from another session passes the editor with more error: on DA-04's 2016 address, renders of their own frames read 6.0-6.4. `browse` takes it too |
| `--threads` | 8 | The video encoder's threads |

With three renders at `--zoom 3` the video is 2610 × 1230 px, with four 3264 px wide; `--zoom 2` keeps four under 2200.

## What is checked first

| Check | If it fails |
|---|---|
| The spec has its keys and 2 to 4 panels, no render twice, every render on disk | `ValueError` or `FileNotFoundError` naming the key or file |
| Every render has the clip's frame count, frame size and 25 fps | `ValueError` naming each render's length |
| Every render carries the driver's audio, which the harness writes into each render | `ValueError`: a self-driven render among cross-driven ones, or a render driven by another clip |
| Above the hole, which no editor regenerates, each render matches the clip: RMS under 5 levels (a render of its own frames is about 3.4, one frame off 7.3) | `ValueError`: a render of another clip, or of other frames |
| Every frame has a lips region inside the hole (the row against the driver is drawn on it) | `ValueError` naming the frames: their landmarks are missing or off the face |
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
- **Against the driver:** each model's mean absolute difference from the driving frame over the
  frame's lips region (the region of `--measure lips`, whatever the measure), in levels of 0-255.
  Cross-driven, the driver is another moment of the clip, whose face around the mouth sits and
  moves otherwise, so only the lips region is compared: there the model's mouth should take the
  driver's shape. The reading mixes shape (where the lips and the teeth are) with appearance (their
  colour and sharpness), and it is not validated as a metric (EX-21's criteria). For scale, on
  `obama_bench_test` the edited frame left unedited reads 14.3, Union hole #1, EMA epoch 29 8.4.
- **Title card (2.5 s) before each window:** its rank, the measure that picked it, where it sits in
  the clip, its disagreement against the clip's median, and each model's distance from the driver
  in the window and over the clip.
- **The window,** in three rows of panels, cropped to the hole's bounding box plus the margin:
  - the driver's mouth (self-driven: the frame itself) and each model's mouth;
  - under the driver, where the frame sits in the clip, its disagreement, each model's distance from
    the driver in the frame and in the window, and a timeline; under each model, its difference from
    the driver on the lips region (outlined in green; outside it, the background colour);
  - the two heat maps' scales, and each model's difference from A over the whole crop. The hole is
    outlined in blue; with `--measure lips`, the lips region in green too, 1 px wide.
- **Sound:** at `--slow 1` the renders' audio plays, cut to the window, silent on the cards.

**Outputs:** `<name>.mp4` (H.264 and AAC), and `<name>_disagreement.png` beside it. The PNG
plots the disagreement of every frame with the windows as numbered bands, so you can see
whether the models differ everywhere or in bursts; its title names the measure. The command
prints a JSON summary: the measure, the windows, the disagreement's median, mean and maximum,
each render's RMS above the hole, the lips region's size, and each render's distance from the
driver (`to_driver`: mean, median, and the share of frames in which it is the closest; and per
window).

Name the videos of one pair of models after the pair and the options, such as
`fixed1-ema29_vs_fixed2-best-sync_cross_lips-3s.mp4`, so that they sort together.

**Time:** about 40 s on the laptop for two renders of `obama_bench_test`. Reading the hole
from an editor checkpoint loads it once. No GPU is needed.

## The frame browser

Between close models the differences are small and brief, and in motion they cannot be told
apart. The frame browser shows only the frames where the models differ most, as stills, and
lets you step between them and flip between the models at the same frame.

```
python -m flash_lips.scripts.evaluation browse --spec spec.json --out output/evaluation/compare/name_frames
```

It reads the same spec and makes the same checks as the video (above). Open `index.html` from
the folder in Chrome. The page holds its data, so it needs no server.

| Option | Default | Meaning |
|---|---|---|
| `--frames` | 40 | How many frames to keep |
| `--spacing` | 4 | A frame within this many frames of one already kept is skipped |
| `--neighbours` | 2 | Frames exported either side of each kept frame, to step around it |
| `--margin`, `--gain`, `--driver-gain` | 8, 8, 4 | As for the video |

**Which frames.**
- Every frame is ranked by the disagreement on the lips: the lips region of `--measure lips`,
  the largest pair with three or four renders.
- The strongest frame is kept, then the strongest more than `--spacing` frames from every kept
  frame, and so on. So a flicker of a few frames is kept once.
- Frames where the renders do not differ on the lips are never kept.
- Each kept frame brings `--neighbours` frames either side, cut at the clip's ends. With the
  defaults, the neighbourhoods of two kept frames never overlap.

**The page.**
- **The list** of kept frames, on the left: rank, time, frame and disagreement. Click a row to go there.
- **The timeline:** every frame's disagreement, with the kept frames as ticks. Click it to go to
  the nearest kept frame.
- **The large view:** the driver or one model at a time, at the same frame. Flip between two of
  them to see where they differ. Each pixel of the crop is a square of whole screen pixels,
  nothing is interpolated, and the view fills the space the window leaves.
- **The numbers** for the frame:
  - its rank, or which kept frame it neighbours;
  - its disagreement on the lips, against the clip's median and mean; with three or four
    renders, each pair's;
  - each model's distance from the driver on the lips (as in the video), in the frame and as
    the clip's mean. The nearest model is marked.
- **Around this frame:** the exported frames around the kept one, each with its disagreement.
- **The three rows of the video,** below: the mouths; each model's difference from the driver on
  the lips region; each model's difference from A. They have the video's colour map, gains and
  outlines (blue: the hole; green: the lips region).
- The page keeps the frame in its address (`index.html#299`), so a reload comes back to it.

| Key | Does |
|---|---|
| `←` `→` | Previous / next kept frame, in the list's order |
| `T` | List by rank or by time |
| `,` `.` | One frame back / forward around the kept frame, among its neighbours |
| `1`-`4` | Show model A-D in the large view |
| `0` | Show the driver |
| space | Flip between the last two shown (or click the view) |
| `O` | The outlines on the large view: the hole and the frame's lips region |

**Outputs:** `index.html` and `frames/`, which holds lossless PNGs at the crop's own size (216 × 118
px with the default margin). The page enlarges them. Per exported frame there are the driver's
and each model's mouth, each model's difference from the driver, and each model but A's
difference from A. That is six PNGs a frame with two models.
- The outlines are not in the PNGs: the page draws them over the heat maps along the pixels' edges.
- PNGs in `frames/` that the page does not show (from an earlier run) are deleted.
- The command prints a JSON summary: the kept frames with their disagreement and distances from
  the driver, the disagreement's median, mean and maximum on the lips, the folder's size, and
  the video's checks.

**Time and size:** about 70 s on the laptop for two renders of `obama_bench_test`, 40 frames:
200 frames exported, 1200 PNGs, 26 MB.
