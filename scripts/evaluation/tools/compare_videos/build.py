"""
Comparison videos for telling close models apart by eye: two to four of the harness's renders
of one clip (stage1_cross.mkv or stage1_self.mkv, EX-01), cut to the few seconds where they
disagree most, each model's mouth enlarged and their difference amplified, with a plot of the
disagreement over the whole clip beside the video.

The renders are checked before anything is drawn (check_renders): each has the clip's length
and frame rate, carries the driver's audio (the harness writes the driver's audio into every
render, so a self-driven render among cross-driven ones, or one driven by another clip, is
caught), and edits the clip's own frames: above the editor's hole, which no editor
regenerates, it matches the clip.

The editor's hole is the fixed editor mask's region (models/editor_mask.py), read from the
trained character's latents (data/editor_mask_files.load_editor_mask) or from a fixed-mask
checkpoint that records it. It is the union of the training frames' landmark masks, so it
also bounds a landmark-mask editor's hole. Its bounding box, grown by a margin, frames the
enlarged mouths.

Disagreement of a frame (frame_disagreement): the mean absolute difference between two
renders over a region's pixels and the three channels, in levels of 0-255. With three or four
renders, the largest over all pairs: a frame counts as soon as any two models differ. The
region is one of MEASURES:
- "hole": the editor's hole, everything the editor generates, the chin, the jaw's edge and
  the collar included;
- "lips": the lips alone (lips_region): the edited frame's lips mask and, cross-driven, the
  driver's, grown by LIPS_DILATION_PX and kept inside the hole. A model's lips lie between
  the edited frame's and the driver's, or open a little past them.

Windows (pick_windows): the disagreement averaged over every run of a window's length; the
strongest run is taken, then the strongest that does not overlap it, and so on. The video
plays them strongest first.

Against the driver (driver_distance): each model's mean absolute difference from the driving
frame over each frame's lips region (lips_region), in levels of 0-255. Cross-driven, the
driver is another moment of the clip: its face around the mouth sits and moves otherwise, so
only the lips region is compared, where the model's mouth should take the driver's shape.
Self-driven, the driver is the frame itself.

Each window gets a title card (its rank, where it sits in the clip, its disagreement against
the clip's median, each model's distance from the driver), then plays in three rows: the
driver's mouth and each model's, enlarged; each model's difference from the driver on the
lips region, as a heat map (the mean |difference| over the channels, times the driver row's
gain); each model's difference from the first, over the whole crop (times the gain). The
heat maps carry the hole's outline and the lips region's (on the difference from the first,
only when the windows are measured on the lips). At normal speed the renders' audio plays;
slowed, the video has no sound.

    python -m flash_lips.scripts.evaluation compare --spec spec.json \\
        --out output/evaluation/compare/name.mp4

browse.py shows the same spec's renders as stills: the frames where they differ most on the
lips, on a page. docs/dev/tools/compare-videos.md explains the spec and the options.
"""

import itertools
import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ...config import SYNC_CONFIG
from ...media import read_audio, read_video
from .. import mp4

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).parents[4]

DRIVEN_CROSS = "cross"
DRIVEN_SELF = "self"
DRIVEN = (DRIVEN_CROSS, DRIVEN_SELF)
# Where the disagreement is measured (the module's docstring)
MEASURE_HOLE = "hole"
MEASURE_LIPS = "lips"
MEASURES = (MEASURE_HOLE, MEASURE_LIPS)
# The models' letters, in the spec's order: the differences are read against A
LETTERS = "ABCD"


@dataclass(frozen=True)
class CompareSettings:
    # Defaults of the command's options
    WINDOWS: int = 5
    WINDOW_SECONDS: float = 3.0
    MARGIN_PX: int = 8
    ZOOM: int = 3
    GAIN: float = 8.0
    # The row against the driver: on obama_bench_test, cross-driven, Union hole #1, EMA epoch
    # 29 differs from the driver on the lips by 18 levels at the 90th percentile of the pixels
    # and 57 at the 99th, against 3 levels between two close models (the median frame); a gain
    # of 4 keeps all but the brightest percent below the top of the scale
    DRIVER_GAIN: float = 4.0
    SLOW: int = 1
    THREADS: int = 8
    # Oliver's choice (EX-26): the lips matter more than the rest of the hole
    MEASURE: str = MEASURE_LIPS
    # The lips region: the lips masks (MaskGenerator.create_lips_mask, already grown 6 px past
    # the lip landmarks' hull) grown by this many pixels more, with a disc. Chosen as the
    # smallest whole growth that covers every frame of the outer lips MediaPipe reads on
    # renders of obama_bench_test: beyond the edited frame's and the driver's masks, Union
    # hole #1, EMA epoch 29 and Union hole #2, epoch 15 (best sync) reach at most 2 px
    # cross-driven; Union hole #2, epoch 33 with EX-09's gains of 2 on z_lips or the mouth
    # blendshapes, which open wider than the driver, at most 3.0 and 3.6 px
    LIPS_DILATION_PX: int = 4
    # Renders compared at once
    MIN_PANELS: int = 2
    MAX_PANELS: int = 4
    # Above the hole a render matches the clip it edits. The largest RMS difference (levels of
    # 0-255) of the rows above the hole, over the whole clip, that passes: on obama_bench_test
    # the cross-driven renders of Union hole #1 and #2 are 3.4-3.5 from their own frames, 7.3
    # from the next frames, 12.6 from the frames five later and 17.6 from the cross driver.
    # Footage from another session passes the editor with more error: on DA-04's 2016 address
    # the renders of Union hole #1, EMA epoch 29 and Rectangle hole, EMA epoch 39 are 6.0 and
    # 6.4 from their own frames, aligned in every frame (the commands' --top-rms-max)
    TOP_RMS_MAX: float = 5.0
    # Renders are compared this many frames at a time
    CHUNK_FRAMES: int = 64
    # The title card before each window
    CARD_SECONDS: float = 2.5
    # Text: DejaVu Sans, as matplotlib ships it
    FONT_PX: int = 20
    TITLE_FONT_PX: int = 30
    LINE_SPACING: float = 1.35
    PAD_PX: int = 8
    GAP_PX: int = 6
    CARD_MARGIN_PX: int = 48
    BACKGROUND_RGB: Tuple[int, int, int] = (18, 18, 18)
    INK_RGB: Tuple[int, int, int] = (235, 235, 235)
    INK_2_RGB: Tuple[int, int, int] = (150, 150, 150)
    TIMELINE_RGB: Tuple[int, int, int] = (60, 60, 60)
    # The hole's and the lips region's outlines on the difference panels, 1 px wide; green is
    # not in the heat map
    HOLE_EDGE_RGB: Tuple[int, int, int] = (80, 170, 220)
    LIPS_EDGE_RGB: Tuple[int, int, int] = (90, 210, 120)
    # matplotlib's colour map of the difference panels: black for no difference
    HEAT_MAP: str = "inferno"
    LEGEND_BAR_PX: int = 22
    TIMELINE_PX: int = 10
    # H.264 and AAC
    VIDEO_CRF: int = 14
    VIDEO_PRESET: str = "medium"
    AUDIO_RATE: int = 48000
    AUDIO_BITRATE: int = 128000
    # The disagreement plot beside the video
    FIGURE_INCHES: Tuple[float, float] = (10.0, 3.2)
    FIGURE_DPI: int = 150


SETTINGS = CompareSettings()


# --------------------------------------------------------------------------- the spec

@dataclass(frozen=True)
class Panel:
    video: Path
    lines: Tuple[str, ...]


@dataclass(frozen=True)
class Spec:
    """A comparison: the title, the clip (a prepared clip directory, and its source video or
    audio if not the one its metadata.json names), how the renders were driven, the hole's
    source and the renders with their labels."""
    title: Tuple[str, ...]
    clip: Path
    clip_audio: Optional[Path]
    driven: str
    hole: Path
    panels: Tuple[Panel, ...]


_SPEC_KEYS = frozenset({"title", "clip", "driven", "hole", "panels"})
_SPEC_OPTIONAL_KEYS = frozenset({"clip_audio"})
_PANEL_KEYS = frozenset({"video", "lines"})


def _lines(value, where: str) -> Tuple[str, ...]:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v.strip() for v in value):
        raise ValueError(f"{where} must be a non-empty list of non-empty strings, got {value!r}")
    return tuple(value)


def _path(value, where: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a path, got {value!r}")
    path = Path(value)
    return path if path.is_absolute() else _REPO_ROOT / path


def parse_spec(data, s: CompareSettings = SETTINGS) -> Spec:
    """A spec from its parsed JSON; relative paths are taken from the repository's root.

        {"title": ["line", ...],
         "clip": "data/characters/obama_bench_test",
         "clip_audio": "<the clip's source video>",         (optional)
         "driven": "cross" or "self",
         "hole": "<trained character directory, or fixed-mask visual_editor_*.pt>",
         "panels": [{"video": "<stage1_cross.mkv>", "lines": ["label", ...]}, ...]}

    Raises:
        ValueError: a key is missing or unknown, a value has the wrong type, *driven* is
            neither, the panels are not MIN_PANELS to MAX_PANELS, or a render repeats.
    """
    if not isinstance(data, dict):
        raise ValueError(f"The spec must be a JSON object, got {type(data).__name__}")
    missing, unknown = _SPEC_KEYS - data.keys(), data.keys() - _SPEC_KEYS - _SPEC_OPTIONAL_KEYS
    if missing:
        raise ValueError(f"The spec lacks {sorted(missing)}")
    if unknown:
        raise ValueError(f"The spec has unknown keys {sorted(unknown)}; it takes {sorted(_SPEC_KEYS | _SPEC_OPTIONAL_KEYS)}")
    if data["driven"] not in DRIVEN:
        raise ValueError(f"'driven' must be one of {DRIVEN}, got {data['driven']!r}")
    panels = data["panels"]
    if not isinstance(panels, list) or not s.MIN_PANELS <= len(panels) <= s.MAX_PANELS:
        count = len(panels) if isinstance(panels, list) else type(panels).__name__
        raise ValueError(f"'panels' must list {s.MIN_PANELS} to {s.MAX_PANELS} renders, got {count}")
    parsed = []
    for i, panel in enumerate(panels, 1):
        if not isinstance(panel, dict) or panel.keys() != _PANEL_KEYS:
            raise ValueError(f"Panel {i} must be an object with exactly {sorted(_PANEL_KEYS)}, got {panel!r}")
        parsed.append(Panel(_path(panel["video"], f"Panel {i}'s 'video'"), _lines(panel["lines"], f"Panel {i}'s 'lines'")))
    videos = [p.video.resolve() for p in parsed]
    repeated = sorted({str(v) for v in videos if videos.count(v) > 1})
    if repeated:
        raise ValueError(f"A render appears twice: {repeated}")
    clip_audio = data.get("clip_audio")
    return Spec(
        title=_lines(data["title"], "'title'"),
        clip=_path(data["clip"], "'clip'"),
        clip_audio=None if clip_audio is None else _path(clip_audio, "'clip_audio'"),
        driven=data["driven"],
        hole=_path(data["hole"], "'hole'"),
        panels=tuple(parsed),
    )


def load_spec(path: Path, s: CompareSettings = SETTINGS) -> Spec:
    """The spec in a JSON file (parse_spec), with every render present.

    Raises:
        FileNotFoundError: the spec or a render is missing.
        ValueError: the file is not JSON, or parse_spec rejects it.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Spec not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    spec = parse_spec(data, s)
    for i, panel in enumerate(spec.panels, 1):
        if not panel.video.is_file():
            raise FileNotFoundError(f"Panel {i}'s render not found: {panel.video}")
    return spec


@dataclass(frozen=True)
class Options:
    """The command's options: how many windows of how many seconds, the margin (px of the
    crop) around the hole's bounding box, the enlargement, the gains of the panels against A
    and against the driver, the slow-motion factor (each frame shown that many times), the
    encoder's threads, and where the disagreement that picks the windows is measured (one of
    MEASURES)."""
    windows: int = SETTINGS.WINDOWS
    seconds: float = SETTINGS.WINDOW_SECONDS
    margin: int = SETTINGS.MARGIN_PX
    zoom: int = SETTINGS.ZOOM
    gain: float = SETTINGS.GAIN
    driver_gain: float = SETTINGS.DRIVER_GAIN
    slow: int = SETTINGS.SLOW
    threads: int = SETTINGS.THREADS
    measure: str = SETTINGS.MEASURE

    def check(self) -> None:
        """Raises ValueError naming every option out of its range."""
        problems = [text for bad, text in (
            (self.measure not in MEASURES, f"measure must be one of {MEASURES}, got {self.measure!r}"),
            (self.windows < 1, f"windows must be at least 1, got {self.windows}"),
            (not self.seconds > 0, f"seconds must be positive, got {self.seconds}"),
            (self.margin < 0, f"margin must be 0 or more, got {self.margin}"),
            (self.zoom < 1, f"zoom must be a whole factor of 1 or more, got {self.zoom}"),
            (not self.gain > 0, f"gain must be positive, got {self.gain}"),
            (not self.driver_gain > 0, f"driver_gain must be positive, got {self.driver_gain}"),
            (self.slow < 1, f"slow must be a whole factor of 1 or more, got {self.slow}"),
            (self.threads < 1, f"threads must be at least 1, got {self.threads}"),
        ) if bad]
        if problems:
            raise ValueError("; ".join(problems))


# --------------------------------------------------------------------------- inputs and checks

def load_hole(source: Path) -> np.ndarray:
    """(H, W) bool, the fixed editor mask's region: from a trained character's directory (its
    latents/editor_mask_fixed.npy, checked against its record by
    data/editor_mask_files.load_editor_mask), from a visual editor checkpoint that records
    it (models/visual_editor.read_editor_mask), or from a region file that precompute_latents
    wrote (editor_mask_<name>.npy), checked against the record beside it
    (editor_mask_<name>.json) by its digest.

    Raises:
        FileNotFoundError: the source is missing, the character has no fixed region, or a
            region file has no record beside it.
        ValueError: the checkpoint is a landmark-mask editor's, which records no region; or
            the character's region or the region file does not match its record.
    """
    from ....data.editor_mask_files import load_editor_mask
    from ....models.editor_mask import EDITOR_MASK_FIXED, region_digest

    source = Path(source)
    if source.is_dir():
        return np.asarray(load_editor_mask(source, EDITOR_MASK_FIXED).region, dtype=bool)
    if not source.is_file():
        raise FileNotFoundError(
            f"The hole's source not found: {source}. Name the trained character's directory, a "
            "fixed-mask visual editor checkpoint or a region file (editor_mask_<name>.npy)"
        )
    if source.suffix == ".npy":
        record_file = source.with_suffix(".json")
        if not record_file.is_file():
            raise FileNotFoundError(f"{source} has no record beside it ({record_file.name})")
        region = np.load(source) > 0.5
        record = json.loads(record_file.read_text(encoding="utf-8"))
        if record.get("region_sha256") != region_digest(region):
            raise ValueError(f"{source} does not match its record ({record_file.name}): another region")
        return region
    from ....models.visual_editor import read_editor_mask

    mask = read_editor_mask(source)
    if mask.region is None:
        raise ValueError(
            f"{source} is a {mask.kind}-mask editor's checkpoint and records no fixed region. Name a "
            "fixed-mask checkpoint or the trained character's directory"
        )
    return np.asarray(mask.region, dtype=bool)


def hole_box(hole: np.ndarray, margin: int) -> Tuple[int, int, int, int]:
    """(top, bottom, left, right), bottom and right exclusive: the hole's bounding box grown
    by *margin* pixels on every side, within the frame.

    Raises:
        ValueError: the hole is empty.
    """
    rows, cols = np.flatnonzero(hole.any(axis=1)), np.flatnonzero(hole.any(axis=0))
    if rows.size == 0:
        raise ValueError("The hole is empty")
    height, width = hole.shape
    return (max(int(rows[0]) - margin, 0), min(int(rows[-1]) + 1 + margin, height),
            max(int(cols[0]) - margin, 0), min(int(cols[-1]) + 1 + margin, width))


@dataclass
class Render:
    """A render's frames, frame rate and audio (mono int16 at SyncNet's rate)."""
    path: Path
    frames: np.ndarray
    fps: float
    audio: np.ndarray


def read_render(path: Path) -> Render:
    frames, fps = read_video(path)
    return Render(Path(path), frames, fps, read_audio(path))


def _rms_above(a: np.ndarray, b: np.ndarray, rows: int, chunk: int) -> float:
    total, count = 0.0, 0
    for start in range(0, len(a), chunk):
        diff = a[start:start + chunk, :rows].astype(np.float32) - b[start:start + chunk, :rows].astype(np.float32)
        total += float(np.square(diff).sum())
        count += diff.size
    return math.sqrt(total / count)


def check_renders(renders: Sequence[Render], clip_frames: np.ndarray, driver_audio: np.ndarray, hole: np.ndarray,
                  driven: str, s: CompareSettings = SETTINGS) -> List[float]:
    """Each render's RMS difference from the clip above the hole (levels of 0-255), once all
    are checked: the clip's frame count, frame size and frame rate; the driver's audio, which
    the harness writes into every render (so it tells a cross-driven render from a
    self-driven one, and the harness's driver from another clip); and the clip's own frames
    above the hole, which no editor regenerates (within TOP_RMS_MAX).

    Raises:
        ValueError: a render fails a check, or the hole does not fit the frames or reaches
            their top row.
    """
    n = len(clip_frames)
    wrong = [f"{r.path} has {len(r.frames)}" for r in renders if len(r.frames) != n]
    if wrong:
        raise ValueError(f"Every render must have the clip's {n} frames: {'; '.join(wrong)}")
    for r in renders:
        if r.frames.shape[1:] != clip_frames.shape[1:]:
            raise ValueError(f"{r.path} holds frames of {r.frames.shape[1:]}; the clip's are {clip_frames.shape[1:]}")
        if abs(r.fps - SYNC_CONFIG.FPS) > 1e-3:
            raise ValueError(f"{r.path} runs at {r.fps:g} fps; the harness writes its renders at {SYNC_CONFIG.FPS}")
    if hole.shape != clip_frames.shape[1:3]:
        raise ValueError(f"The hole is {hole.shape}; the frames are {clip_frames.shape[1:3]}")
    other = DRIVEN_SELF if driven == DRIVEN_CROSS else DRIVEN_CROSS
    for r in renders:
        if r.audio.shape != driver_audio.shape or not np.array_equal(r.audio, driver_audio):
            raise ValueError(
                f"{r.path} does not carry the {driven}-driven driver's audio, which the harness writes into "
                f"every render: is it {other}-driven (stage1_{other}.mkv), or driven by another clip?"
            )
    top = int(np.flatnonzero(hole.any(axis=1))[0])
    if top == 0:
        raise ValueError("The hole starts at the frame's top row: no rows are left to check the renders against the clip")
    rms = [_rms_above(r.frames, clip_frames, top, s.CHUNK_FRAMES) for r in renders]
    for r, value in zip(renders, rms):
        if value > s.TOP_RMS_MAX:
            raise ValueError(
                f"{r.path} does not edit this clip's frames: above the hole (rows 0-{top - 1}), which no editor "
                f"regenerates, it differs from the clip by RMS {value:.1f}, where a render of the clip stays under "
                f"{s.TOP_RMS_MAX:g}. Is it a render of another clip, or of other frames of this one?"
            )
    return rms


# --------------------------------------------------------------------------- disagreement and windows

def lips_region(edited_landmarks: np.ndarray, driver_landmarks: Optional[np.ndarray], hole: np.ndarray,
                dilation_px: int = SETTINGS.LIPS_DILATION_PX) -> np.ndarray:
    """(T, H, W) bool, each frame's lips region: the edited frame's lips mask
    (MaskGenerator.create_lips_mask) together with the driving frame's, grown by
    *dilation_px* with a disc, inside the hole.

    Args:
        edited_landmarks: (T, 106, 2) InsightFace landmarks of the edited frames, in crop pixels.
        driver_landmarks: the driving frames' (cross-driven), or None: self-driven, the
            edited frame drives itself.
        hole: (H, W) the editor's hole.

    Raises:
        ValueError: the landmarks differ in length, the growth is negative, or a frame's
            region is empty (its lips masks fall under the masks' area threshold, or
            outside the hole).
    """
    from ....training.mask_generator import MaskGenerator

    if dilation_px < 0:
        raise ValueError(f"The lips region's growth must be 0 or more pixels, got {dilation_px}")
    landmark_sets = [edited_landmarks] if driver_landmarks is None else [edited_landmarks, driver_landmarks]
    if len({len(lm) for lm in landmark_sets}) != 1:
        raise ValueError(f"The edited and the driving frames' landmarks differ in length: {[len(lm) for lm in landmark_sets]}")
    generators = [MaskGenerator(image_size=hole.shape, landmarks=lm) for lm in landmark_sets]
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilation_px + 1, 2 * dilation_px + 1))
    out = np.empty((len(edited_landmarks),) + hole.shape, dtype=bool)
    for t in range(len(out)):
        lips = np.zeros(hole.shape, dtype=np.uint8)
        for generator in generators:
            lips |= (generator.create_lips_mask(t)[0].numpy() > 0.5).astype(np.uint8)
        out[t] = (cv2.dilate(lips, disc) > 0) & hole
    empty = np.flatnonzero(~out.any(axis=(1, 2)))
    if empty.size:
        raise ValueError(
            f"The lips region is empty in {empty.size} frames ({empty[:20].tolist()}): their lips masks fall "
            "under the masks' area threshold, or outside the hole"
        )
    return out


def frame_disagreement(renders: Sequence[np.ndarray], region: np.ndarray,
                       chunk: int = SETTINGS.CHUNK_FRAMES) -> np.ndarray:
    """(T,) float64: per frame, the mean absolute difference between two renders over the
    region's pixels and the three channels, in levels of 0-255; with more than two renders,
    the largest over all pairs.

    Args:
        region: (H, W) bool, the same in every frame (the hole), or (T, H, W), one per
            frame (lips_region).

    Raises:
        ValueError: fewer than two renders, renders of different shapes, or a region that
            does not fit the frames or is empty in a frame.
    """
    if len(renders) < 2:
        raise ValueError(f"The disagreement needs two renders or more, got {len(renders)}")
    shapes = {r.shape for r in renders}
    if len(shapes) != 1:
        raise ValueError(f"The renders differ in shape: {sorted(shapes)}")
    n, frame = len(renders[0]), renders[0].shape[1:3]
    if region.shape not in (frame, (n,) + frame):
        raise ValueError(f"The region {region.shape} does not fit {n} frames of {frame}")
    per_frame = region if region.ndim == 3 else np.broadcast_to(region, (n,) + frame)
    pixels = per_frame.sum(axis=(1, 2))
    if not pixels.all():
        raise ValueError(f"The region is empty in frames {np.flatnonzero(pixels == 0)[:20].tolist()}")
    out = np.empty(n, dtype=np.float64)
    pairs = list(itertools.combinations(range(len(renders)), 2))
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        mask = per_frame[start:stop]
        frames = [r[start:stop].astype(np.int16) for r in renders]
        out[start:stop] = np.max([
            (np.abs(frames[i] - frames[j]).mean(axis=-1) * mask).sum(axis=(1, 2)) / pixels[start:stop]
            for i, j in pairs], axis=0)
    return out


def driver_distance(renders: Sequence[np.ndarray], driver: np.ndarray, region: np.ndarray,
                    chunk: int = SETTINGS.CHUNK_FRAMES) -> np.ndarray:
    """(R, T) float64: per render and frame, the mean absolute difference from the driving
    frame over the frame's region (lips_region) and the three channels, in levels of 0-255.

    Raises:
        ValueError: a render or the region does not fit the driver's frames, or the region is
            empty in a frame.
    """
    n, frame = len(driver), driver.shape[1:3]
    wrong = [r.shape for r in renders if r.shape != driver.shape]
    if wrong:
        raise ValueError(f"The renders must have the driver's shape {driver.shape}: {wrong}")
    if region.shape != (n,) + frame:
        raise ValueError(f"The region {region.shape} does not fit {n} frames of {frame}")
    pixels = region.sum(axis=(1, 2))
    if not pixels.all():
        raise ValueError(f"The region is empty in frames {np.flatnonzero(pixels == 0)[:20].tolist()}")
    out = np.empty((len(renders), n), dtype=np.float64)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        target, mask = driver[start:stop].astype(np.int16), region[start:stop]
        for i, r in enumerate(renders):
            level = np.abs(r[start:stop].astype(np.int16) - target).mean(axis=-1)
            out[i, start:stop] = (level * mask).sum(axis=(1, 2)) / pixels[start:stop]
    return out


@dataclass(frozen=True)
class Window:
    """Frames [start, stop) of the clip; rank 1 is the strongest; disagreement: the mean
    over its frames."""
    rank: int
    start: int
    stop: int
    disagreement: float


def pick_windows(disagreement: np.ndarray, length: int, count: int) -> List[Window]:
    """Up to *count* runs of *length* frames that do not overlap, strongest first: the run
    with the highest mean disagreement, then the highest that overlaps none taken, and so on.
    Fewer when no more fit; a tie goes to the earlier run.

    Raises:
        ValueError: *disagreement* is not 1-D, *length* or *count* is under 1, or *length*
            exceeds the frames.
    """
    d = np.asarray(disagreement, dtype=np.float64)
    if d.ndim != 1:
        raise ValueError(f"The disagreement is one value per frame, got shape {d.shape}")
    if length < 1 or count < 1:
        raise ValueError(f"The window length and count must be at least 1, got {length} and {count}")
    if length > len(d):
        raise ValueError(f"A window of {length} frames is longer than the clip's {len(d)} frames")
    means = np.convolve(d, np.ones(length), mode="valid") / length
    taken: List[int] = []
    for start in np.argsort(-means, kind="stable"):
        if all(abs(int(start) - t) >= length for t in taken):
            taken.append(int(start))
            if len(taken) == count:
                break
    return [Window(rank, start, start + length, float(means[start])) for rank, start in enumerate(taken, 1)]


# --------------------------------------------------------------------------- drawing

def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """DejaVu Sans at *size* px, as matplotlib ships it (the same file on Windows and Linux),
    else Pillow's own scalable font.

    Raises:
        RuntimeError: neither is available; Pillow's bitmap fallback is too small to read.
    """
    try:
        import matplotlib

        path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    except ImportError:
        pass
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # Pillow before 10.1 has no scalable default
        font = None
    if isinstance(font, ImageFont.FreeTypeFont):
        return font
    raise RuntimeError(
        "No scalable font for the video's text: install matplotlib (it ships DejaVu Sans), or a Pillow "
        "of 10.1 or later built with FreeType"
    )


def heat_lut(name: str) -> np.ndarray:
    """(256, 3) uint8: matplotlib's colour map *name* sampled at 256 levels."""
    from matplotlib import colormaps

    return np.round(colormaps[name](np.linspace(0.0, 1.0, 256))[:, :3] * 255.0).astype(np.uint8)


def difference_heat(a: np.ndarray, b: np.ndarray, gain: float, lut: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8: the mean |a - b| over the channels of two (H, W, 3) crops, times
    *gain*, clipped to 255 and coloured through *lut*."""
    level = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean(axis=-1) * gain
    return lut[np.clip(level, 0, 255).astype(np.uint8)]


def lips_heat(crop: np.ndarray, driver: np.ndarray, lips: np.ndarray, gain: float, lut: np.ndarray,
              background: Tuple[int, int, int]) -> np.ndarray:
    """(H, W, 3) uint8: difference_heat of a crop against the driver's crop on the lips region
    (H, W) alone; the *background* colour outside it."""
    heat = difference_heat(crop, driver, gain, lut)
    heat[~lips] = background
    return heat


def _enlarge(image: np.ndarray, zoom: int) -> np.ndarray:
    """Each pixel as a zoom x zoom block: the pixels as they are, nothing interpolated."""
    return np.repeat(np.repeat(image, zoom, axis=0), zoom, axis=1)


def _ratio(value: float, median: float) -> str:
    return f"{value / median:.2f}× the clip's median" if median > 0 else "over a median of 0"


def _edge(region: np.ndarray, zoom: int) -> np.ndarray:
    """The 1-px inner outline of a region enlarged by *zoom*; a region running off the crop
    is left open there."""
    up = _enlarge(region.astype(np.uint8), zoom)
    inner = cv2.erode(up, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE)
    return (up > 0) & (inner == 0)


def measure_words(measure: str) -> str:
    """Where the disagreement is measured, as the video and the plot say it."""
    return "in the hole" if measure == MEASURE_HOLE else "on the lips"


def disagreement_definition(measure: str, lips_description: str, renders: int) -> str:
    """What the disagreement measured with *measure* is, as the cards and the summaries say it."""
    return ("the mean |difference| " + (
        "in the editor's hole" if measure == MEASURE_HOLE else f"on the lips: {lips_description}, inside the hole")
        + ", in levels of 0-255" + ("; the most different pair" if renders > 2 else ""))


class _Composer:
    """The video's frames: a title card per window, then the window's frames."""

    def __init__(self, material: "Material", disagreement: np.ndarray, windows: List[Window], options: Options,
                 s: CompareSettings):
        m = material
        self.renders, self.labels, self.driver, self.title = m.renders, m.labels, m.driver, m.title
        self.d, self.windows, self.o, self.s = disagreement, windows, options, s
        # The row against the driver is drawn on each frame's lips region; the row against A
        # outlines it only when the windows are measured on the lips
        self.lips = m.lips
        self.outline_lips = options.measure == MEASURE_LIPS
        self.to_driver = driver_distance(m.renders, m.driver, m.lips, s.CHUNK_FRAMES)
        self.where = measure_words(options.measure)
        self.definition = disagreement_definition(options.measure, m.lips_description, len(m.renders))
        self.median = float(np.median(disagreement))
        self.n = len(m.driver)
        self.fps = SYNC_CONFIG.FPS
        self.font, self.bold = load_font(s.FONT_PX), load_font(s.FONT_PX, bold=True)
        self.big = load_font(s.TITLE_FONT_PX, bold=True)
        self.line = round(s.FONT_PX * s.LINE_SPACING)
        self.lut = heat_lut(s.HEAT_MAP)

        self.box = hole_box(m.hole, options.margin)
        y0, y1, x0, x1 = self.box
        z = options.zoom
        self.pw, self.ph = (x1 - x0) * z, (y1 - y0) * z
        self.edge = _edge(m.hole[y0:y1, x0:x1], z)

        # Three rows of panels, each with its labels above it: the mouths (as many lines as
        # the longest label), each model against the driver and each against A (one line each)
        driver_lines, labels = m.driver_lines, m.labels
        top_lines = max(len(driver_lines), *(len(l) for l in labels))
        self.row0 = 2 * s.PAD_PX + self.line * top_lines
        self.header1 = self.row0 + self.ph + s.GAP_PX
        self.row1 = self.header1 + 2 * s.PAD_PX + self.line
        self.header2 = self.row1 + self.ph + s.GAP_PX
        self.row2 = self.header2 + 2 * s.PAD_PX + self.line
        cols = len(m.renders) + 1
        width, height = cols * self.pw + (cols - 1) * s.GAP_PX, self.row2 + self.ph
        self.width, self.height = width + width % 2, height + height % 2

        base = Image.new("RGB", (self.width, self.height), s.BACKGROUND_RGB)
        draw = ImageDraw.Draw(base)
        self._header(draw, 0, 0, driver_lines)
        for i, lines in enumerate(labels):
            self._header(draw, i + 1, 0, (f"{LETTERS[i]}  {lines[0]}",) + tuple(lines[1:]))
            self._header(draw, i + 1, self.header1, (f"|{LETTERS[i]} − driver| × {options.driver_gain:g}, on the lips",))
        self._header(draw, 0, self.header2, ("Scale against the driver",))
        self._header(draw, 1, self.header2, ("Scale against A",))
        for i in range(1, len(m.renders)):
            self._header(draw, i + 1, self.header2, (f"|{LETTERS[i]} − A| × {options.gain:g}",))
        self._legend(base, draw, 0, options.driver_gain,
                     ("only on the lips region (green):", "outside it, the background colour"))
        self._legend(base, draw, 1, options.gain,
                     ("blue outline: the editor's hole;", "green: the lips region, measured")
                     if self.outline_lips else ("outline: the editor's hole",))
        self.base = np.asarray(base).copy()

    # ---- text
    def _text(self, draw: ImageDraw.ImageDraw, xy: Tuple[int, int], text: str, font, fill, room: int) -> None:
        width = draw.textlength(text, font=font)
        if width > room:
            raise ValueError(
                f"The text {text!r} is {width:.0f} px wide where {room} px are free: shorten it, or enlarge "
                "the panels (--zoom, --margin)"
            )
        draw.text(xy, text, font=font, fill=fill)

    def _x(self, col: int) -> int:
        return col * (self.pw + self.s.GAP_PX)

    def _header(self, draw, col: int, top: int, lines: Sequence[str]) -> None:
        """Lines above a panel from *top* down, the first in bold."""
        y = top + self.s.PAD_PX
        for j, text in enumerate(lines):
            self._text(draw, (self._x(col) + self.s.PAD_PX, y + j * self.line), text,
                       self.bold if j == 0 else self.font, self.s.INK_RGB if j == 0 else self.s.INK_2_RGB,
                       self.pw - 2 * self.s.PAD_PX)

    def _legend(self, image: Image.Image, draw, col: int, gain: float, notes: Sequence[str]) -> None:
        """A heat map's colour scale at *gain*, in the bottom row's cell *col*."""
        s, pad = self.s, self.s.PAD_PX
        x, y, room = self._x(col) + pad, self.row2 + 2 * pad, self.pw - 2 * pad
        bar = self.lut[np.linspace(0, 255, room).astype(int)]
        image.paste(Image.fromarray(np.repeat(bar[None], s.LEGEND_BAR_PX, axis=0)), (x, y))
        y += s.LEGEND_BAR_PX + pad // 2
        top = f"{255 / gain:.0f}+"
        self._text(draw, (x, y), "0", self.font, s.INK_2_RGB, room)
        draw.text((x + room - draw.textlength(top, font=self.font), y), top, font=self.font, fill=s.INK_2_RGB)
        y += self.line + pad
        for text in ("mean |difference| over R, G and B,", "in levels of 0-255, times the gain;") + tuple(notes):
            self._text(draw, (x, y), text, self.font, s.INK_2_RGB, room)
            y += self.line
        if y > self.row2 + self.ph:
            raise ValueError("The colour scale's notes do not fit their cell: enlarge the panels (--zoom, --margin)")

    def _distances(self, values: Sequence[float]) -> str:
        return "  ".join(f"{LETTERS[i]} {v:.2f}" for i, v in enumerate(values))

    # ---- frames
    def card(self, w: Window) -> np.ndarray:
        s = self.s
        image = Image.new("RGB", (self.width, self.height), s.BACKGROUND_RGB)
        draw = ImageDraw.Draw(image)
        room = self.width - 2 * s.CARD_MARGIN_PX
        big_line = round(s.TITLE_FONT_PX * s.LINE_SPACING)
        rows: List[Tuple[str, object, Tuple[int, int, int], int]] = []
        rows += [(t, self.big, s.INK_RGB, big_line) for t in self.title]
        rows.append(("", self.font, s.INK_RGB, self.line))
        rows.append((f"Window {w.rank} of {len(self.windows)}"
                     + (f", where they differ most {self.where}" if w.rank == 1 else f", picked {self.where}"),
                     self.big, s.INK_RGB, big_line))
        rows.append((f"{w.start / self.fps:.2f} s to {w.stop / self.fps:.2f} s of the clip's {self.n / self.fps:.2f} s "
                     f"(frames {w.start} to {w.stop - 1})", self.font, s.INK_RGB, self.line))
        rows.append((f"Disagreement {self.where} {w.disagreement:.2f}, {_ratio(w.disagreement, self.median)} "
                     f"of {self.median:.2f}", self.font, s.INK_RGB, self.line))
        rows.append((self.definition, self.font, s.INK_2_RGB, self.line))
        rows.append(("Against the driver on the lips, in this window: "
                     + self._distances(self.to_driver[:, w.start:w.stop].mean(axis=1))
                     + "; over the whole clip: " + self._distances(self.to_driver.mean(axis=1)),
                     self.font, s.INK_RGB, self.line))
        rows.append((self._speed(), self.font, s.INK_2_RGB, self.line))
        rows.append(("", self.font, s.INK_RGB, self.line))
        rows += [(f"{LETTERS[i]}  {lines[0]}", self.font, s.INK_RGB, self.line) for i, lines in enumerate(self.labels)]
        height = sum(r[3] for r in rows)
        if height > self.height - 2 * s.CARD_MARGIN_PX:
            raise ValueError(f"The title card needs {height} px of height where {self.height - 2 * s.CARD_MARGIN_PX} "
                             "are free: shorten the title, or enlarge the panels (--zoom, --margin)")
        y = (self.height - height) // 2
        for text, font, fill, step in rows:
            if text:
                self._text(draw, (s.CARD_MARGIN_PX, y), text, font, fill, room)
            y += step
        return np.asarray(image)

    def _speed(self) -> str:
        if self.o.slow == 1:
            return "At normal speed, with the renders' audio (the driver's)"
        return f"Slowed {self.o.slow}×, without sound"

    def window_base(self, w: Window) -> np.ndarray:
        """The static canvas with the window's header over the information cell."""
        image = Image.fromarray(self.base)
        self._header(ImageDraw.Draw(image), 0, self.header1,
                     (f"Window {w.rank} of {len(self.windows)}, {self.o.measure}: "
                      f"{w.start / self.fps:.2f}-{w.stop / self.fps:.2f} s",))
        return np.asarray(image).copy()

    def frame(self, base: np.ndarray, t: int, w: Window) -> np.ndarray:
        s, z = self.s, self.o.zoom
        y0, y1, x0, x1 = self.box
        out = base.copy()
        crops = [r[t, y0:y1, x0:x1] for r in self.renders]
        driver = self.driver[t, y0:y1, x0:x1]
        lips = self.lips[t, y0:y1, x0:x1]
        lips_edge = _edge(lips, z)
        out[self.row0:self.row0 + self.ph, :self.pw] = _enlarge(driver, z)
        for i, crop in enumerate(crops):
            x = self._x(i + 1)
            out[self.row0:self.row0 + self.ph, x:x + self.pw] = _enlarge(crop, z)
            heat = _enlarge(lips_heat(crop, driver, lips, self.o.driver_gain, self.lut, s.BACKGROUND_RGB), z)
            heat[self.edge] = s.HOLE_EDGE_RGB
            heat[lips_edge] = s.LIPS_EDGE_RGB
            out[self.row1:self.row1 + self.ph, x:x + self.pw] = heat
            if i > 0:
                heat = _enlarge(difference_heat(crop, crops[0], self.o.gain, self.lut), z)
                heat[self.edge] = s.HOLE_EDGE_RGB
                if self.outline_lips:
                    heat[lips_edge] = s.LIPS_EDGE_RGB
                out[self.row2:self.row2 + self.ph, x:x + self.pw] = heat
        out[self.row1:self.row1 + self.ph, :self.pw] = self._info(t, w)
        return out

    def _info(self, t: int, w: Window) -> np.ndarray:
        """The cell under the driver: where the frame sits, its disagreement, each model's
        distance from the driver and the speed, over a timeline of the clip with the window
        and the frame marked."""
        s, pad = self.s, self.s.PAD_PX
        image = Image.new("RGB", (self.pw, self.ph), s.BACKGROUND_RGB)
        draw = ImageDraw.Draw(image)
        room = self.pw - 2 * pad
        lines = (
            (f"{t / self.fps:.2f} s of {self.n / self.fps:.2f} s, frame {t}", self.bold, s.INK_RGB),
            (f"Disagreement {self.where} {self.d[t]:.2f} in this frame,", self.font, s.INK_RGB),
            (f"{w.disagreement:.2f} in the window, {_ratio(w.disagreement, self.median)}", self.font, s.INK_RGB),
            ("Against the driver on the lips:", self.bold, s.INK_RGB),
            ("this frame:  " + self._distances(self.to_driver[:, t]), self.font, s.INK_RGB),
            ("the window:  " + self._distances(self.to_driver[:, w.start:w.stop].mean(axis=1)), self.font, s.INK_RGB),
            (self._speed(), self.font, s.INK_2_RGB),
        )
        for j, (text, font, fill) in enumerate(lines):
            self._text(draw, (pad, pad + j * self.line), text, font, fill, room)
        y = self.ph - pad - s.TIMELINE_PX
        if y < pad + len(lines) * self.line:
            raise ValueError("The information cell is too short for its text: enlarge the panels (--zoom, --margin)")
        scale = room / self.n
        draw.rectangle((pad, y, pad + room - 1, y + s.TIMELINE_PX - 1), fill=s.TIMELINE_RGB)
        draw.rectangle((pad + round(w.start * scale), y, pad + round(w.stop * scale) - 1, y + s.TIMELINE_PX - 1),
                       fill=s.INK_2_RGB)
        x = pad + round((t + 0.5) * scale)
        draw.rectangle((x - 1, y - 4, x + 1, y + s.TIMELINE_PX + 3), fill=s.INK_RGB)
        return np.asarray(image)


# --------------------------------------------------------------------------- the plot

def plot_disagreement(path: Path, disagreement: np.ndarray, windows: List[Window], title: Sequence[str],
                      largest_pair: bool, measure: str = SETTINGS.MEASURE, s: CompareSettings = SETTINGS) -> Path:
    """The disagreement of every frame against time, the windows as numbered bands; the title
    says where the disagreement was measured (one of MEASURES)."""
    from ...validity_figures import INK_2, RAMP, SERIES, _style

    plt = _style()
    fps = SYNC_CONFIG.FPS
    d = np.asarray(disagreement)
    median = float(np.median(d))
    top = float(d.max()) * 1.15
    fig, ax = plt.subplots(figsize=s.FIGURE_INCHES, dpi=s.FIGURE_DPI)
    for w in windows:
        ax.axvspan(w.start / fps, w.stop / fps, color=RAMP[0], lw=0, zorder=0)
        ax.text((w.start + w.stop) / 2 / fps, top * 0.98, str(w.rank), ha="center", va="top", color=INK_2)
    ax.plot(np.arange(len(d)) / fps, d, color=SERIES[0], lw=1.0, zorder=2)
    ax.axhline(median, color=INK_2, lw=0.8, zorder=1)
    # Labelled past the right end, where it covers no data
    ax.text(1.005, median, f"median\n{median:.2f}", transform=ax.get_yaxis_transform(), ha="left", va="center",
            color=INK_2)
    ax.set_xlim(0, len(d) / fps)
    ax.set_ylim(0, top)
    ax.set_xlabel("time in the clip (s)")
    where = measure_words(measure)
    ax.set_ylabel(f"mean |difference| {where}\n(levels of 0-255" + (", largest pair)" if largest_pair else ")"))
    ax.set_title("\n".join(title) + f"\nDisagreement per frame, measured {where}; the numbered bands are the video's "
                 "windows, 1 the strongest", loc="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- the whole

@dataclass
class Material:
    """What a comparison shows: the title; each render's frames (T, H, W, 3) and label
    lines, the first being A; the driver's frames and label lines; the renders' audio (mono
    int16, T frames' worth at SyncNet's rate); the editor's hole (H, W); each frame's lips
    region (T, H, W; lips_region), on which the models are compared with the driver and,
    with the lips measure, with each other, and what it is made of, as the title cards say
    it."""
    title: Tuple[str, ...]
    labels: Tuple[Tuple[str, ...], ...]
    renders: Tuple[np.ndarray, ...]
    driver: np.ndarray
    driver_lines: Tuple[str, ...]
    audio: np.ndarray
    hole: np.ndarray
    lips: np.ndarray
    lips_description: str


def summary_path(out: Path) -> Path:
    """Where the disagreement plot of a video goes: beside it, as <stem>_disagreement.png."""
    return out.with_name(f"{out.stem}_disagreement.png")


def make_comparison(material: Material, out: Path, options: Options = Options(),
                    s: CompareSettings = SETTINGS) -> Dict[str, object]:
    """Write the comparison video to *out* (.mp4) and its disagreement plot beside it; return
    the windows and the disagreement's summary.

    Raises:
        ValueError: an option is out of range, the inputs disagree in length or shape, the
            lips region does not fit the frames or is empty in a frame, the renders are
            identical where the disagreement is measured, a window is longer than the clip,
            or the text does not fit the panels.
    """
    options.check()
    out = Path(out)
    if out.suffix.lower() != ".mp4":
        raise ValueError(f"The comparison is written as MP4: use a .mp4 path, not {out}")
    n_renders = len(material.renders)
    if not s.MIN_PANELS <= n_renders <= s.MAX_PANELS or len(material.labels) != n_renders:
        raise ValueError(f"A comparison takes {s.MIN_PANELS} to {s.MAX_PANELS} renders, each with its labels; got "
                         f"{n_renders} renders and {len(material.labels)} labels")
    n = len(material.driver)
    spf = SYNC_CONFIG.SAMPLE_RATE // SYNC_CONFIG.FPS
    if any(r.shape != material.driver.shape for r in material.renders):
        raise ValueError(f"The renders and the driver must have one shape: {[r.shape for r in material.renders]} "
                         f"and {material.driver.shape}")
    if len(material.audio) != n * spf:
        raise ValueError(f"The audio holds {len(material.audio)} samples; {n} frames need {n * spf}")

    if material.lips.shape != (n,) + material.hole.shape:
        raise ValueError(f"The lips region is {material.lips.shape}; {n} frames of {material.hole.shape} need one each")
    region = material.lips if options.measure == MEASURE_LIPS else material.hole
    disagreement = frame_disagreement(material.renders, region, s.CHUNK_FRAMES)
    if not disagreement.any():
        raise ValueError(f"The renders are identical {measure_words(options.measure)}: there is nothing to compare")
    length = round(options.seconds * SYNC_CONFIG.FPS)
    windows = pick_windows(disagreement, length, options.windows)
    if len(windows) < options.windows:
        logger.warning(f"Only {len(windows)} windows of {length} frames fit in {n} frames without overlapping")
    composer = _Composer(material, disagreement, windows, options, s)

    card_frames = round(s.CARD_SECONDS * SYNC_CONFIG.FPS)

    def frames():
        for w in windows:
            card = composer.card(w)
            for _ in range(card_frames):
                yield card
            base = composer.window_base(w)
            for t in range(w.start, w.stop):
                frame = composer.frame(base, t, w)
                for _ in range(options.slow):
                    yield frame

    audio = None
    if options.slow == 1:
        silence = np.zeros(card_frames * spf, dtype=np.int16)
        audio = np.concatenate([part for w in windows for part in (silence, material.audio[w.start * spf:w.stop * spf])])
    mp4.write_mp4(out, frames(), audio, crf=s.VIDEO_CRF, preset=s.VIDEO_PRESET, audio_rate=s.AUDIO_RATE,
                  audio_bitrate=s.AUDIO_BITRATE, threads=options.threads)
    summary = plot_disagreement(summary_path(out), disagreement, windows, material.title, n_renders > 2,
                                options.measure, s)

    fps = SYNC_CONFIG.FPS
    median = float(np.median(disagreement))
    y0, y1, x0, x1 = composer.box
    return {
        "video": str(out),
        "summary": str(summary),
        "frames": n,
        "video_frames": len(windows) * (card_frames + length * options.slow),
        "size": [composer.width, composer.height],
        "zoom_box": {"rows": [y0, y1 - 1], "columns": [x0, x1 - 1]},
        "options": asdict(options),
        "disagreement": {
            "measure": options.measure,
            "definition": composer.definition,
            "median": median, "mean": float(disagreement.mean()), "max": float(disagreement.max()),
            "max_frame": int(disagreement.argmax()),
        },
        "windows": [{
            "rank": w.rank, "start_s": w.start / fps, "end_s": w.stop / fps, "frames": [w.start, w.stop - 1],
            "disagreement": w.disagreement, "over_median": w.disagreement / median if median > 0 else None,
            "to_driver": composer.to_driver[:, w.start:w.stop].mean(axis=1).tolist(),
        } for w in windows],
        "to_driver": driver_summary(composer.to_driver, material.lips_description),
    }


def driver_summary(to_driver: np.ndarray, region: str) -> Dict[str, object]:
    """Each render's distance from the driver over the clip (driver_distance), and the share
    of frames in which it is the closest (a tie counts for each render in it)."""
    closest = to_driver == to_driver.min(axis=0, keepdims=True)
    return {
        "region": region,
        "definition": "the mean |difference| from the driving frame on the lips region, in levels of 0-255",
        "renders": [{"letter": LETTERS[i], "mean": float(d.mean()), "median": float(np.median(d)),
                     "closest_share": float(closest[i].mean())} for i, d in enumerate(to_driver)],
    }


def load_material(spec_path: Path, s: CompareSettings = SETTINGS) -> Tuple[Material, Dict[str, object]]:
    """What a spec describes (load_spec), its renders checked against the clip (check_renders),
    as Material; and the inputs as the summaries report them: the spec, the clip and its
    driver, the hole, each render's RMS from the clip above the hole, and the lips region.

    Raises:
        FileNotFoundError: the spec, a render, the clip or the hole's source is missing.
        ValueError: the spec or a render fails its checks, or a frame's lips region is empty.
    """
    from ...clip import load_clip
    from ...stage1 import self_driver, shifted_driver

    spec = load_spec(spec_path, s)
    hole = load_hole(spec.hole)
    clip = load_clip(spec.clip, spec.clip_audio, with_blendshapes=True)
    if spec.driven == DRIVEN_CROSS:
        # The stage1 command's cross driver: the clip half its length later (cli.cmd_stage1)
        shift = len(clip) // 2
        driver = shifted_driver(clip, shift)
        driver_lines = ("Driver: the mouth to follow", f"the clip {shift} frames later")
    else:
        driver = self_driver(clip)
        driver_lines = ("Driver: the frame itself", "self-driven")
    renders = [read_render(p.video) for p in spec.panels]
    top_rms = check_renders(renders, clip.frames, driver.audio, hole, spec.driven, s)
    for panel, value in zip(spec.panels, top_rms):
        logger.info(f"{panel.lines[0]}: {panel.video}, RMS {value:.2f} from the clip above the hole")
    cross = spec.driven == DRIVEN_CROSS
    lips = lips_region(clip.landmarks, driver.landmarks if cross else None, hole, s.LIPS_DILATION_PX)
    lips_description = (("the edited frame's and the driver's lips masks" if cross else "the edited frame's lips mask")
                        + f", grown {s.LIPS_DILATION_PX} px")
    material = Material(
        title=spec.title, labels=tuple(p.lines for p in spec.panels), renders=tuple(r.frames for r in renders),
        driver=driver.frames, driver_lines=driver_lines, audio=driver.audio, hole=hole,
        lips=lips, lips_description=lips_description,
    )
    rows, cols = np.flatnonzero(hole.any(axis=1)), np.flatnonzero(hole.any(axis=0))
    return material, {
        "spec": str(spec_path),
        "clip": {"directory": str(clip.directory), "frames": len(clip), "driven": spec.driven,
                 "driver": driver.description},
        "hole": {"source": str(spec.hole), "rows": [int(rows[0]), int(rows[-1])],
                 "columns": [int(cols[0]), int(cols[-1])], "fraction": float(hole.mean())},
        "renders": [{"letter": LETTERS[i], "label": list(p.lines), "video": str(p.video), "top_rms": value}
                    for i, (p, value) in enumerate(zip(spec.panels, top_rms))],
        "lips": {"made_of": lips_description, "pixels_per_frame": float(lips.sum(axis=(1, 2)).mean()),
                 "fraction_of_hole": float(lips.sum() / (hole.sum() * len(lips)))},
    }


def build_comparison(spec_path: Path, out: Path, options: Options = Options(),
                     s: CompareSettings = SETTINGS) -> Dict[str, object]:
    """The comparison a spec describes (load_material), written to *out* by make_comparison.

    Raises:
        FileNotFoundError: the spec, a render, the clip or the hole's source is missing.
        ValueError: the spec, an option or a render fails its checks.
    """
    options.check()
    if Path(out).suffix.lower() != ".mp4":
        raise ValueError(f"The comparison is written as MP4: use a .mp4 path, not {out}")
    material, inputs = load_material(spec_path, s)
    report = make_comparison(material, out, options, s)
    report.update(inputs)
    return report
