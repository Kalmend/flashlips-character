"""
A frame browser for telling close models apart in stills: the frames where two to four of the
harness's renders of one clip differ most on the lips, each with a few neighbours, as lossless
crops on a page that a browser opens from the disk. It reads the comparison videos' spec and
checks the renders as they do (build.load_material).

Which frames (pick_frames): every frame is ranked by the models' disagreement on the lips
(build.frame_disagreement over build.lips_region; with three or four renders, the largest
pair). The strongest is kept, then the strongest farther than *spacing* frames from every
frame kept, and so on, so that a flicker of a few frames is kept once. Frames where the
renders do not differ on the lips are never kept. Each kept frame brings its neighbours,
*neighbours* frames either side within the clip, to step around it.

The images, per exported frame, are PNG at the crop's own size (the hole's bounding box grown
by the margin); the page enlarges them pixel for pixel:
- the driver's mouth and each model's;
- each model's difference from the driver on the lips region, times the driver gain, with the
  background colour outside the region (build.lips_heat, the video's middle row);
- each model's difference from A over the crop, times the gain (the video's bottom row).
The heat maps use the video's colour map. The hole's and each frame's lips region's outlines
are not drawn into the PNGs: the page draws them over the heat maps as SVG paths along the
pixels' edges (outline_path), so that each PNG holds its own pixels alone.

The page is browse.html with the data in it as JSON, so it needs no server. It shows the
video's three rows for the current frame, a large view that shows the driver or one model at a
time and flips between them by key, the frame's numbers and the list of kept frames.

    python -m flash_lips.scripts.evaluation browse --spec spec.json \\
        --out output/evaluation/compare/name_frames

docs/dev/tools/compare-videos.md explains the page and its keys.
"""

import itertools
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ...config import SYNC_CONFIG
from .build import (LETTERS, MEASURE_LIPS, SETTINGS, CompareSettings, Material, driver_summary,
                    difference_heat, disagreement_definition, driver_distance, frame_disagreement, heat_lut,
                    hole_box, lips_heat, load_material)

logger = logging.getLogger(__name__)

_TEMPLATE = Path(__file__).with_name("browse.html")
_PLACEHOLDER = "__MANIFEST__"
# The page's images, in a folder of their own beside index.html
FRAMES_DIR = "frames"
PAGE = "index.html"


@dataclass(frozen=True)
class BrowseSettings:
    # Defaults of the command's options
    FRAMES: int = 40
    # A frame within this many frames of one kept is skipped: with NEIGHBOURS either side, the
    # kept frames' neighbourhoods then never overlap
    SPACING: int = 4
    NEIGHBOURS: int = 2
    # zlib level of the PNGs: lossless at every level, smallest at 9
    PNG_COMPRESSION: int = 9


BROWSE = BrowseSettings()


@dataclass(frozen=True)
class BrowseOptions:
    """The command's options: how many frames to keep, how near to a kept frame another is
    skipped, how many neighbours either side each kept frame brings, the margin (px of the
    crop) around the hole's bounding box, and the gains of the heat maps against A and against
    the driver."""
    frames: int = BROWSE.FRAMES
    spacing: int = BROWSE.SPACING
    neighbours: int = BROWSE.NEIGHBOURS
    margin: int = SETTINGS.MARGIN_PX
    gain: float = SETTINGS.GAIN
    driver_gain: float = SETTINGS.DRIVER_GAIN

    def check(self) -> None:
        """Raises ValueError naming every option out of its range."""
        problems = [text for bad, text in (
            (self.frames < 1, f"frames must be at least 1, got {self.frames}"),
            (self.spacing < 0, f"spacing must be 0 or more, got {self.spacing}"),
            (self.neighbours < 0, f"neighbours must be 0 or more, got {self.neighbours}"),
            (self.margin < 0, f"margin must be 0 or more, got {self.margin}"),
            (not self.gain > 0, f"gain must be positive, got {self.gain}"),
            (not self.driver_gain > 0, f"driver_gain must be positive, got {self.driver_gain}"),
        ) if bad]
        if problems:
            raise ValueError("; ".join(problems))


# --------------------------------------------------------------------------- which frames

@dataclass(frozen=True)
class KeptFrame:
    """A kept frame: rank 1 differs most; its disagreement; the frames exported around it
    (itself and its neighbours inside the clip), in order."""
    rank: int
    frame: int
    disagreement: float
    around: Tuple[int, ...]


def pick_frames(disagreement: np.ndarray, count: int, spacing: int, neighbours: int) -> List[KeptFrame]:
    """Up to *count* frames, strongest first: the frame with the highest disagreement, then the
    highest farther than *spacing* frames from every frame kept, and so on. Frames of no
    disagreement are not kept, so fewer come back when fewer differ or fit; a tie goes to the
    earlier frame. Each carries its neighbours, *neighbours* frames either side, cut at the
    clip's ends.

    Raises:
        ValueError: *disagreement* is not one value per frame of a non-empty clip, *count* is
            under 1, or *spacing* or *neighbours* is negative.
    """
    d = np.asarray(disagreement, dtype=np.float64)
    if d.ndim != 1 or len(d) == 0:
        raise ValueError(f"The disagreement is one value per frame of a clip, got shape {d.shape}")
    if count < 1:
        raise ValueError(f"The frames to keep must be at least 1, got {count}")
    if spacing < 0 or neighbours < 0:
        raise ValueError(f"The spacing and the neighbours must be 0 or more, got {spacing} and {neighbours}")
    n = len(d)
    kept: List[int] = []
    for t in np.argsort(-d, kind="stable"):
        t = int(t)
        if not d[t] > 0:
            break
        if all(abs(t - k) > spacing for k in kept):
            kept.append(t)
            if len(kept) == count:
                break
    return [KeptFrame(rank, t, float(d[t]), tuple(range(max(t - neighbours, 0), min(t + neighbours, n - 1) + 1)))
            for rank, t in enumerate(kept, 1)]


# --------------------------------------------------------------------------- outlines

def _runs(line: np.ndarray) -> Iterator[Tuple[int, int]]:
    """(start, stop) of each run of True in a 1-D bool array."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], line.astype(np.int8), [0]))))
    return zip(edges[::2].tolist(), edges[1::2].tolist())


def outline_path(region: np.ndarray) -> str:
    """SVG path data of a (H, W) region's outline in its own pixels (x to the right, y down):
    every edge between a pixel inside and one outside, joined into straight runs. A region
    running off the array is left open there, as the video's outlines are."""
    r = np.pad(np.asarray(region, dtype=bool), 1, mode="edge")
    above = r[:-1, 1:-1] != r[1:, 1:-1]  # (H + 1, W): the edge above row y, along column x
    left = r[1:-1, :-1] != r[1:-1, 1:]   # (H, W + 1): the edge left of column x, along row y
    parts = [f"M{start} {y}h{stop - start}" for y, row in enumerate(above) for start, stop in _runs(row)]
    parts += [f"M{x} {start}v{stop - start}" for x, column in enumerate(left.T) for start, stop in _runs(column)]
    return "".join(parts)


# --------------------------------------------------------------------------- files

def _png(path: Path, rgb: np.ndarray, compression: int) -> None:
    Image.fromarray(np.ascontiguousarray(rgb)).save(path, format="PNG", compress_level=compression)


def _hex(lut: np.ndarray) -> List[str]:
    return ["#%02x%02x%02x" % tuple(int(c) for c in rgb) for rgb in lut]


def _css(rgb: Sequence[int]) -> str:
    return "rgb({}, {}, {})".format(*(int(c) for c in rgb))


def render_page(manifest: Dict[str, object], path: Path) -> Path:
    """The page: browse.html with the manifest in it as JSON."""
    data = json.dumps(manifest, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    template = _TEMPLATE.read_text(encoding="utf-8")
    if template.count(_PLACEHOLDER) != 1:
        raise ValueError(f"{_TEMPLATE} must hold {_PLACEHOLDER} once")
    path.write_text(template.replace(_PLACEHOLDER, data), encoding="utf-8")
    return path


def _check_out(out: Path) -> None:
    if out.exists() and not out.is_dir():
        raise ValueError(f"The frame browser is written to a folder; {out} is a file")


# --------------------------------------------------------------------------- the whole

def make_browser(material: Material, out: Path, options: BrowseOptions = BrowseOptions(),
                 inputs: Optional[Dict[str, object]] = None, s: CompareSettings = SETTINGS,
                 b: BrowseSettings = BROWSE) -> Dict[str, object]:
    """Write the frame browser of *material* to the folder *out*: index.html and the PNGs in
    out/frames/ (PNGs there that the page does not show are deleted). *inputs*, the inputs as
    load_material reports them, are named on the page. Return the kept frames and a summary.

    Raises:
        ValueError: an option is out of range, *out* is a file, the inputs disagree in count,
            length or shape, the lips region does not fit the frames or is empty in a frame,
            or the renders are identical on the lips.
    """
    options.check()
    out = Path(out)
    _check_out(out)
    renders, driver, lips, hole = material.renders, material.driver, material.lips, material.hole
    count = len(renders)
    if not s.MIN_PANELS <= count <= s.MAX_PANELS or len(material.labels) != count:
        raise ValueError(f"A comparison takes {s.MIN_PANELS} to {s.MAX_PANELS} renders, each with its labels; got "
                         f"{count} renders and {len(material.labels)} labels")
    if any(r.shape != driver.shape for r in renders):
        raise ValueError(f"The renders and the driver must have one shape: {[r.shape for r in renders]} "
                         f"and {driver.shape}")
    n = len(driver)
    if lips.shape != (n,) + hole.shape:
        raise ValueError(f"The lips region is {lips.shape}; {n} frames of {hole.shape} need one each")

    disagreement = frame_disagreement(renders, lips, s.CHUNK_FRAMES)
    if not disagreement.any():
        raise ValueError("The renders are identical on the lips: there is nothing to compare")
    kept = pick_frames(disagreement, options.frames, options.spacing, options.neighbours)
    if len(kept) < options.frames:
        logger.warning(f"Only {len(kept)} frames differ on the lips {options.spacing + 1} or more frames apart")
    pairs = list(itertools.combinations(range(count), 2))
    by_pair = ([frame_disagreement((renders[i], renders[j]), lips, s.CHUNK_FRAMES) for i, j in pairs]
               if count > 2 else [disagreement])
    to_driver = driver_distance(renders, driver, lips, s.CHUNK_FRAMES)
    y0, y1, x0, x1 = hole_box(hole, options.margin)
    lut = heat_lut(s.HEAT_MAP)
    fps = SYNC_CONFIG.FPS

    folder = out / FRAMES_DIR
    folder.mkdir(parents=True, exist_ok=True)
    written = set()

    def save(name: str, rgb: np.ndarray) -> str:
        _png(folder / name, rgb, b.PNG_COMPRESSION)
        written.add(name)
        return f"{FRAMES_DIR}/{name}"

    exported = sorted({t for k in kept for t in k.around})
    frames: Dict[str, object] = {}
    for t in exported:
        crops = [r[t, y0:y1, x0:x1] for r in renders]
        target, region = driver[t, y0:y1, x0:x1], lips[t, y0:y1, x0:x1]
        frames[str(t)] = {
            "disagreement": round(float(disagreement[t]), 3),
            "pairs": [round(float(d[t]), 3) for d in by_pair],
            "to_driver": [round(float(v), 3) for v in to_driver[:, t]],
            "lips": outline_path(region),
            "driver": save(f"{t:05d}_driver.png", target),
            "mouths": [save(f"{t:05d}_{LETTERS[i]}.png", c) for i, c in enumerate(crops)],
            "to_driver_heat": [save(f"{t:05d}_{LETTERS[i]}-driver.png",
                                    lips_heat(c, target, region, options.driver_gain, lut, s.BACKGROUND_RGB))
                               for i, c in enumerate(crops)],
            "to_a_heat": [None] + [save(f"{t:05d}_{LETTERS[i]}-A.png", difference_heat(c, crops[0], options.gain, lut))
                                   for i, c in enumerate(crops) if i > 0],
        }
    stale = [p for p in folder.glob("*.png") if p.name not in written]
    for path in stale:
        path.unlink()
    if stale:
        logger.info(f"Deleted {len(stale)} PNGs in {folder} that the page does not show")

    median = float(np.median(disagreement))
    definition = disagreement_definition(MEASURE_LIPS, material.lips_description, count)
    manifest = {
        "title": list(material.title),
        "clip": {"frames": n, "fps": fps},
        "driver_lines": list(material.driver_lines),
        "models": [{"letter": LETTERS[i], "lines": list(lines)} for i, lines in enumerate(material.labels)],
        "pairs": [f"{LETTERS[i]}–{LETTERS[j]}" for i, j in pairs],
        "crop": {"width": x1 - x0, "height": y1 - y0, "rows": [y0, y1 - 1], "columns": [x0, x1 - 1]},
        "options": asdict(options),
        "scale": {"lut": _hex(lut), "driver_top": f"{255 / options.driver_gain:.0f}+",
                  "top": f"{255 / options.gain:.0f}+"},
        "colours": {"background": _css(s.BACKGROUND_RGB), "hole_edge": _css(s.HOLE_EDGE_RGB),
                    "lips_edge": _css(s.LIPS_EDGE_RGB)},
        "definition": definition,
        "lips_description": material.lips_description,
        "disagreement": {"values": [round(float(v), 3) for v in disagreement], "median": median,
                         "mean": float(disagreement.mean()), "max": float(disagreement.max())},
        "to_driver_mean": [float(v) for v in to_driver.mean(axis=1)],
        "hole": outline_path(hole[y0:y1, x0:x1]),
        "kept": [{"rank": k.rank, "frame": k.frame, "disagreement": round(k.disagreement, 3),
                  "around": list(k.around)} for k in kept],
        "frames": frames,
        "inputs": inputs or {},
    }
    page = render_page(manifest, out / PAGE)
    size = page.stat().st_size + sum((folder / name).stat().st_size for name in written)
    return {
        "page": str(page),
        "frames": n,
        "kept": len(kept),
        "exported_frames": len(exported),
        "images": len(written),
        "bytes": size,
        "crop": {"size": [x1 - x0, y1 - y0], "rows": [y0, y1 - 1], "columns": [x0, x1 - 1]},
        "options": asdict(options),
        "disagreement": {
            "measure": MEASURE_LIPS, "definition": definition, "median": median,
            "mean": float(disagreement.mean()), "max": float(disagreement.max()),
            "max_frame": int(disagreement.argmax()),
        },
        "kept_frames": [{
            "rank": k.rank, "frame": k.frame, "time_s": k.frame / fps, "disagreement": k.disagreement,
            "over_median": k.disagreement / median if median > 0 else None,
            "to_driver": to_driver[:, k.frame].tolist(),
        } for k in kept],
        "to_driver": driver_summary(to_driver, material.lips_description),
    }


def build_browser(spec_path: Path, out: Path, options: BrowseOptions = BrowseOptions(),
                  s: CompareSettings = SETTINGS, b: BrowseSettings = BROWSE) -> Dict[str, object]:
    """The frame browser of what a spec describes (build.load_material), written to the folder
    *out* by make_browser.

    Raises:
        FileNotFoundError: the spec, a render, the clip or the hole's source is missing.
        ValueError: the spec, an option or a render fails its checks, or *out* is a file.
    """
    options.check()
    _check_out(Path(out))
    material, inputs = load_material(spec_path, s)
    report = make_browser(material, out, options, inputs, s, b)
    report.update(inputs)
    return report
