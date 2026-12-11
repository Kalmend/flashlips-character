# Developer tools

Programs you run to look at results and check them by eye. They are not metrics and not part
of training. Each one has a guide here and its code in its own package.

| Tool | What it is for | Code |
|---|---|---|
| [Validity preview](validity-preview.md) | See and hear every version of the held-out clip that EX-21 scored, beside the clip, checked against the run before it is shown | `scripts/evaluation/tools/validity_preview/` |
| [Comparison videos](compare-videos.md) | Tell close models apart: their renders cut to the seconds where they disagree most, the mouth enlarged and the difference amplified; and a frame browser of the frames where they differ most on the lips, as stills to flip between (EX-26) | `scripts/evaluation/tools/compare_videos/` |
