# Validity preview: see and hear EX-21's changes

The validity preview writes one page that plays every version of the held-out clip that an
[EX-21](../../tickets/experiments/tickets/EX-21-do-the-metrics-measure-what-they-claim/README.md)
run scored, next to the clip itself, with sound. Before it writes anything, it checks that the
versions it shows are the ones the run scored.

```
python -m flash_lips.scripts.evaluation validity-preview --out-dir output/evaluation/ex21
```

Then open `output/evaluation/ex21/preview/index.html` in a browser (from PowerShell:
`start output\evaluation\ex21\preview\index.html`).

## Why it exists

EX-21 checks each metric of the evaluation harness by changing the held-out clip in known
ways (a lip warp, a colour shift, delayed or replaced audio, blur, JPEG, a frozen mouth), each
at five or six levels, and scoring every version. Its verdicts are only as good as those
changes. A warp that barely warped, a delay in the wrong direction, or a colour shift that
leaked out of the mouth would each give a wrong verdict with nothing to show it. The ticket's
figures show three frames of each change. This page shows every frame, playing, with the
audio, so you can see the changes for yourself.

## What is checked before the page is written

The page is built by making every version again with the run's own function
(`validity.apply_change`) from the inputs its `matrix.json` records. If a version came out
differently, the page would show something the run never scored, so these checks come first:

| Check | Applies to | If it fails |
|---|---|---|
| The run's levels are the ones `validity.CHANGES` lists | every change | `ValueError`: the code changed since the run |
| The clip has the frame count and gaps the run recorded, and the other speech is long enough | every change | `ValueError` naming the file |
| A level meant to leave the clip alone (warp ×1, ΔE 0, delay 0, ...) does | every change | `RuntimeError` |
| The three contact frames (closed, half open, wide open) equal the crops the run stored in `arrays.npz`, bit for bit | the 25 changes to the frames | `RuntimeError` naming the version and how many pixels differ |
| The realised amounts equal the ones in `matrix.json`: the colour shift measured on the pixels, the delay in samples, the replaced fraction of the frames | colour, delay, replacement | `RuntimeError` naming the amount |
| Each evaluation source that makes the versions hashes as the run recorded it | listed on the page | not an error; the page names the changed file |

**If a check fails**, the code or the inputs changed after the run, and the run's numbers
belong to the old versions. Run `validity` again (with `--fresh`), then the preview.

**One gap:** the run did not store the changed audio. So for the delay and the replacement
there is nothing to compare bit for bit. Their check is the realised amounts plus
`perturbations.py`, `clip.py` and `media.py` hashing as they did when the run scored.

Against the EX-21 run of 2026-12-08, all 36 versions pass and no source has changed.

## Running it

| Option | Meaning |
|---|---|
| `--out-dir` | A finished validity run: the folder holding `matrix.json` and `arrays.npz` (required) |
| `--preview-dir` | Where the page goes (default: `<out-dir>/preview`) |
| `--changes` | Only these changes, e.g. `--changes warp delay` (default: all seven: `warp colour delay replace blur jpeg freeze`) |

**Inputs.** It needs the clip folder, its source video and the other speech, at the paths
`matrix.json` records (relative to the repository). It needs no GPU and loads no model.

**Time and size.** For all 36 versions, about 13 minutes and 250 MB on the laptop: about
20 s and 8 MB per video. The output sits under `output/`, which is gitignored:

```
preview/
  index.html        the page; the data is inside it
  media/            clip.mp4 and <change>_<level>.mp4; spectrograms as PNG
  stills/           the contact frames as PNG
```

**Output.** It prints the page's path, the number of versions checked and any source that
changed since the run.

**Opening one version.** Each version has an address of the form `<change>_<level>`, as in
`index.html#warp_0.5`, `#delay_8` or `#replace_0.5`. Any current browser works, opened
straight from the disk; no server is needed.

## Reading the page

**The top box** shows the run (its date and commit) and the result of every check above.

**The buttons** choose the change (keys 1–7) and the level (↑ ↓). The level that leaves the
clip as it is is marked "(= clip)". Switching keeps the playback time, so you can compare a
version with the clip at the same moment.

**The video** shows three panels side by side, each as the whole crop on top and the lower
face enlarged below:

- **Clip:** the held-out clip.
- **Version:** the clip with the change applied.
- **Difference ×4:** each pixel's largest channel difference, times 4. The blue line is the
  edge of the mouth mask. The warp, colour shift, blur and freeze may not change anything
  outside it. JPEG changes the whole crop.

The sound is the version's audio. For changes to the frames, that is the clip's audio.

**The controls** play and pause (space), step one frame (← →), and set the speed (0.25× is
useful for the freeze). Frame numbers count from 0, as in the run and the ticket.

**The strip** under the video scrolls with playback and shows 2 s either side of the
playhead (the white line). It has four rows:

1. the clip's spectrogram;
2. the version's spectrogram. For the replacement, a white bar marks the replaced frames;
3. the audio level of each frame, in dB;
4. the lip gap of each frame, in pixels. This is the gap between the inner edges of the lips'
   centres, from the clip's InsightFace landmarks. For the warp the points are moved as the
   warp moves the pixels, and for the freeze they are held.

Grey is the clip and blue is the version, drawn only where it can differ. The time axis has
a tick for every frame (40 ms).

**The numbers table** shows what the run measured on the version, for each judged metric: the
clip's value, the version's value, the change, the noise floor, and what the ticket expects of
that metric under that change ("should move" or "should stay within its floor"). "Moved beyond
it" means a metric moved beyond its floor under a change it should ignore. That is a bias,
which the ticket states in its verdict.

**The contact frames** are the three frames the run kept, as lossless PNG. They are the frames
at the 5th, 50th and 95th percentile of the clip's mouth opening. You can show them four ways:

- **Wipe:** move the pointer across a frame; the clip is on the left, the version on the right.
- **Flicker:** the two alternate every 0.6 s.
- **Clip** or **Version:** one of the two on its own.

"Lower face only" enlarges the mouth without smoothing, so you see the actual pixels. The
overlays are:

- **FAN** (orange) and **MediaPipe** (purple): the lip points as the run read them on that
  frame.
- **For the warp, in white:** the clean frame's points moved as the warp moves the pixels,
  which is where a landmarker that followed the pixels exactly would put them.

Under each frame is the opening each landmarker gives, on the clip and on the version, and
their ratio.

## What to look for, change by change

| Change | Where to look | What a correct change shows |
|---|---|---|
| Warp | The video's middle panel; the stills with the white overlay | The mouth closes (factors below 1) or opens (1.15), and the difference stays inside the blue line. The white points follow the lips. At 0.5 and 0.7, FAN's orange inner-lip points sit inside the white ones. This is EX-21's finding: FAN reads a narrowed mouth as about twice as narrowed |
| Colour | The video; the stills in Flicker | A tint with a hard edge, inside the mask only. ΔE 1–2 is hard to see; 4 and 8 are obvious |
| Delay | Play one level, then press ↑ or ↓ to reach "(= clip)" at the same moment; the strip | The version's spectrogram is shifted right by the delay, with silence at the start, and the voice lags the lips. 20 frames (800 ms) is obvious; 1–2 frames is hard to hear, which is why SyncNet's offset measures it |
| Replacement | The white bar; listen within it | Other words in the same voice, only in the barred one-second blocks. Elsewhere the audio is the clip's, and the two level curves lie on each other |
| Blur | The stills, "Lower face only", Flicker | The lip edges soften at σ 2 px and are gone at σ 4. Nothing changes outside the mask; the blur fades in over 8 px inside its edge |
| JPEG | The stills, "Lower face only" | Blocks across the whole crop at quality 30 and 15; the shape of the mouth unchanged |
| Freeze | The video at 0.25×; the strip's lip gap | The mouth jumps every n frames and holds in between while the rest of the face moves; the lip gap is a staircase |

## Limits

- **Video compression.** The videos are H.264 (constant rate factor 16, half-resolution
  colour), so judge fine detail and exact colour from the stills, which are lossless. In the
  video, compare the panels with each other.
- **The strip's lip gap is a prediction.** It is what the change should do to the clip's own
  landmarks, not a reading of the version. Readings by FAN and MediaPipe are in the stills,
  and only for the contact frames, because those are the only frames the run kept them for.
- **FAN's points are whole pixels**, as face_alignment returns them (see EX-21, "Found in the
  harness").
- **The difference panel saturates** at a channel difference of 64 (×4 = 255).

## How it works

Use this section when changing the tool.

- `scripts/evaluation/tools/validity_preview/build.py`:
  1. `load_run` reads the run and loads its inputs again.
  2. For every change and level, `validity.apply_change` makes the version, and
     `check_version` compares it with the run.
  3. `version_video` composes the panels and `write_mp4` writes them with PyAV: libx264 in
     yuv420p and AAC at 48 kHz, interleaved per frame, with the index at the front so
     browsers can seek.
  4. The stills, spectrograms and per-frame traces go into a manifest, and `render_page` puts
     it into the template. Numbers that are not finite, such as the PSNR of identical frames,
     become null.
  5. The settings (gain, video quality, strip width) are `PreviewSettings` at the top of the
     file.
- `scripts/evaluation/tools/validity_preview/page.html`: the page. It is self-contained, needs
  no network, and the manifest drives everything on it.
- `scripts/evaluation/cli.py`: the `validity-preview` command.
- `scripts/tests/test_validity_preview.py`: the tests. A version that differs by one pixel,
  a wrong realised amount and a changed identity level must each raise; they also test the
  lip-gap traces, the audio level and spectrogram, the panels, the MP4 and the page's JSON.

If you change `perturbations.py` or `validity.py`, the preview will refuse the old run. This
is deliberate: run `validity` again, then the preview.
