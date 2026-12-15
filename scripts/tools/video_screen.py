"""
Screens a 25 fps talking-head video for a test clip: where its shots change, and once a
second the faces InsightFace finds, with the largest one's size and head pose.

A test clip is one shot of one speaker whose face is frontal throughout, as DA-03's selection
clip is (docs/tickets/data/tickets/DA-03-a-selection-clip-apart-from-the-reported-one). The
screen finds the stretches of a video that are:

- in one shot. Each frame is shrunk to a 64x36 grey thumbnail, as DA-03 checked its minute.
  A hard cut is a mean absolute difference from the frame before above the cut threshold; a
  fade or a dissolve is a difference from the frame `gradual_lag` frames before above the
  gradual threshold. The frames at a cut and the frames a gradual change spans are
  transitions; a shot is a run of frames without one.
- clean at every sample. Once a second InsightFace (its detector, and its 68-point 3D
  landmarks, which give the head pose) reads the whole frame. A sample is clean when it lies
  in a shot; its largest face has the outer eye corners at least `min_eye_px` apart; no other
  face is as large as `second_face_fraction` of it (a smaller one is a portrait or someone in
  the background); and the yaw and pitch are within bounds.

A clean stretch is a run of clean samples in one shot. It runs from its first sample's frame
to one sample interval past its last, cut short at the shot's end. Its summary counts the
samples whose detection scores below `min_confidence`: preprocessing drops such a frame.

screen_video writes, per video: <name>.json (the record), <name>.npz (the per-frame
differences and brightness, to try other thresholds without decoding again) and <name>.jpg
(a contact sheet of the samples, each framed in the colour of its verdict). write_table
gathers the records into screen.csv and screen.json.

The screen counts faces; it does not tell whose they are. video_identity.py compares each
clean stretch's faces with the speaker's.
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from flash_lips.scripts.data.config import CONFIG
from flash_lips.scripts.evaluation.config import MOUTH_CONFIG

FPS = CONFIG.DEFAULT_TARGET_FPS
# (width, height) of the grey thumbnails the shot changes are read on: DA-03's
THUMB_SIZE = (64, 36)
# InsightFace's 68-point landmarks are in the iBUG 300-W order, as FAN's
EYE_OUTER = (MOUTH_CONFIG.EYE_OUTER_LEFT, MOUTH_CONFIG.EYE_OUTER_RIGHT)
# The InsightFace models the screen loads: the detector, and the 3D landmarks that give the pose
FACE_TASKS = ("detection", "landmark_3d_68")

CLEAN = "clean"
# A sample's verdict when it is not clean, and its word on the contact sheet
FAILURES = {
    "transition": "cut",
    "no_face": "no face",
    "several_faces": "2+ faces",
    "small_face": "small",
    "yaw": "yaw",
    "pitch": "pitch",
}

# Contact sheet: thumbnail width, columns, border and label height in pixels
SHEET_WIDTH = 160
SHEET_COLUMNS = 15
SHEET_BORDER = 3
SHEET_LABEL = 13
SHEET_BACKGROUND = (24, 24, 24)
SHEET_TEXT = (235, 235, 235)
# Border colours: a sample of the longest clean stretch, another clean sample, a failed one
SHEET_COLOURS = {"longest": (0, 170, 0), "clean": (225, 175, 0), "failed": (205, 0, 0)}


@dataclass(frozen=True)
class ScreenSettings:
    """The screen's thresholds. Grey levels on a 0-255 scale, angles in degrees."""

    # One sample a second: DA-03's contact sheet showed every 25th frame
    sample_seconds: float = 1.0
    # A talking head in one shot moves by at most 1.9 grey levels from frame to frame on
    # DA-03's minute, and by 3.5 on the AD-NeRF test clip, whose face fills the frame
    cut: float = 6.0
    # Over 10 frames (0.4 s) the test clip's face moves by up to 10 grey levels. A fade over
    # about a second moves the frame by 40% of its change in that time: 30 or more for a
    # fade from or to black
    gradual_lag: int = 10
    gradual: float = 16.0
    # The benchmark clips read yaw up to 15.5 and pitch from -13 to 11 (DA-03's minute and the
    # test clip); a three-quarter view is about 45
    max_yaw: float = 25.0
    max_pitch: float = 25.0
    # A face lower than this share of the largest one's height is not a second speaker
    second_face_fraction: float = 0.5
    # Half the selection clip's 116 px. Its 256-px crop holds the outer eye corners about
    # 125 px apart, so a smaller face is enlarged more than about twice in the crop
    min_eye_px: float = 58.0
    # Preprocessing drops a frame whose face scores less, which leaves a gap in the clip; a
    # stretch counts such samples
    min_confidence: float = CONFIG.MIN_FACE_CONFIDENCE
    # Twice the selection clip's minute
    min_stretch_seconds: float = 120.0

    @property
    def sample_step(self) -> int:
        """Frames between two samples."""
        return max(1, round(self.sample_seconds * FPS))


@dataclass
class Sample:
    """One sampled frame: its number, describe_faces' record of it (with face_rgb when it
    has a face), and its RGB thumbnail for the contact sheet."""
    frame: int
    faces: Dict[str, object]
    thumbnail: np.ndarray


@dataclass
class Scan:
    """What one pass over a video gives: (T, 36, 64) uint8 grey thumbnails of every frame,
    the samples, and the video's rate and frame size."""
    thumbs: np.ndarray
    samples: List[Sample]
    fps: float
    width: int
    height: int


# --------------------------------------------------------------------------- shots

def frame_differences(thumbs: np.ndarray, lag: int) -> np.ndarray:
    """(T,) float32: the mean absolute difference, in grey levels, of each (T, H, W)
    thumbnail from the one `lag` frames before; 0 for the first `lag` frames."""
    out = np.zeros(len(thumbs), np.float32)
    if len(thumbs) > lag:
        values = thumbs.astype(np.int16)
        out[lag:] = np.abs(values[lag:] - values[:-lag]).mean(axis=(1, 2))
    return out


def transition_frames(step: np.ndarray, gradual: np.ndarray, settings: ScreenSettings) -> np.ndarray:
    """(T,) bool: the frames on both sides of a hard cut (step, frame_differences at lag 1,
    above settings.cut) and every frame a gradual change spans (gradual, at lag
    settings.gradual_lag, above settings.gradual)."""
    out = np.zeros(len(step), bool)
    for t in np.nonzero(step > settings.cut)[0]:
        out[max(t - 1, 0):t + 1] = True
    for t in np.nonzero(gradual > settings.gradual)[0]:
        out[max(t - settings.gradual_lag, 0):t + 1] = True
    return out


def runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """[start, end) of each run of True in a (T,) bool array, in order."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.nonzero(edges == 1)[0].tolist(), np.nonzero(edges == -1)[0].tolist()))


def shot_numbers(shots: Sequence[Tuple[int, int]], n_frames: int) -> np.ndarray:
    """(T,) int: each frame's shot, -1 for a transition frame."""
    out = np.full(n_frames, -1, np.int64)
    for i, (start, end) in enumerate(shots):
        out[start:end] = i
    return out


# --------------------------------------------------------------------------- faces

def describe_faces(faces: Sequence, settings: ScreenSettings) -> Dict[str, object]:
    """The record of the faces InsightFace found in one frame: how many, how many reach
    settings.second_face_fraction of the largest one's height, and the largest one's
    detection score, box (x1, y1, x2, y2), outer-eye-corner distance (px) and head pose.

    faces: InsightFace faces (bbox, det_score, landmark_3d_68 and pose, which InsightFace
        gives as pitch, yaw, roll).
    """
    if len(faces) == 0:
        return {"faces": 0, "large_faces": 0}
    heights = np.array([float(f.bbox[3] - f.bbox[1]) for f in faces])
    main = faces[int(np.argmax(heights))]
    points = np.asarray(main.landmark_3d_68, dtype=np.float64)[:, :2]
    pitch, yaw, roll = (float(v) for v in main.pose)
    return {
        "faces": len(faces),
        "large_faces": int(np.sum(heights >= settings.second_face_fraction * heights.max())),
        "score": round(float(main.det_score), 4),
        "box": [round(float(v), 1) for v in main.bbox[:4]],
        "eye_px": round(float(np.linalg.norm(points[EYE_OUTER[0]] - points[EYE_OUTER[1]])), 2),
        "yaw": round(yaw, 2),
        "pitch": round(pitch, 2),
        "roll": round(roll, 2),
    }


def face_colour(bgr: np.ndarray, box: Sequence[float]) -> List[float]:
    """Mean RGB of the middle of a face box (half its width and height, about its centre):
    the light on the face, without the hair and the background.

    Raises:
        ValueError: the box's middle lies outside the frame.
    """
    x1, y1, x2, y2 = box
    cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 4, (y2 - y1) / 4
    height, width = bgr.shape[:2]
    xa, xb = max(int(round(cx - hw)), 0), min(int(round(cx + hw)), width)
    ya, yb = max(int(round(cy - hh)), 0), min(int(round(cy + hh)), height)
    if xb <= xa or yb <= ya:
        raise ValueError(f"The face box {list(box)} has no middle inside the {width}x{height} frame")
    b, g, r = bgr[ya:yb, xa:xb].reshape(-1, 3).mean(0)
    return [round(float(r), 1), round(float(g), 1), round(float(b), 1)]


def sample_verdict(faces: Dict[str, object], in_shot: bool, settings: ScreenSettings) -> str:
    """CLEAN, or the first reason (a key of FAILURES) the sample is not."""
    if not in_shot:
        return "transition"
    if faces["faces"] == 0:
        return "no_face"
    if faces["large_faces"] > 1:
        return "several_faces"
    if faces["eye_px"] < settings.min_eye_px:
        return "small_face"
    if abs(faces["yaw"]) > settings.max_yaw:
        return "yaw"
    if abs(faces["pitch"]) > settings.max_pitch:
        return "pitch"
    return CLEAN


def clean_stretches(sample_frames: Sequence[int], verdicts: Sequence[str], shot_of: np.ndarray,
                    shots: Sequence[Tuple[int, int]], sample_step: int) -> List[Tuple[int, int]]:
    """[start, end) frames of each run of clean samples within one shot: from its first
    sample's frame to sample_step frames past its last, cut short at the shot's end.

    shot_of: shot_numbers of the video's shots.
    """
    stretches: List[Tuple[int, int]] = []
    current: Optional[List[int]] = None  # [shot, first sample's frame, last sample's frame]

    def close(run: List[int]) -> Tuple[int, int]:
        shot, first, last = run
        return first, min(last + sample_step, shots[shot][1])

    for frame, verdict in zip(sample_frames, verdicts):
        shot = int(shot_of[frame])
        if verdict == CLEAN and current is not None and current[0] == shot:
            current[2] = frame
            continue
        if current is not None:
            stretches.append(close(current))
        current = [shot, frame, frame] if verdict == CLEAN else None
    if current is not None:
        stretches.append(close(current))
    return stretches


# --------------------------------------------------------------------------- decoding

@contextmanager
def open_video(video: Path) -> Iterator[Tuple["av.container.InputContainer", "av.video.stream.VideoStream"]]:
    """The opened container of *video* and its first video stream, decoded with threads.
    Its frames, numbered in decoding order from 0, are the frame numbers of the screen.

    Raises:
        FileNotFoundError: the video does not exist.
        ValueError: it has no video stream, or it does not run at FPS: frame numbers are
            those of the 25 fps copy a test clip is cut from.
    """
    import av

    video = Path(video)
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    with av.open(str(video)) as container:
        if not container.streams.video:
            raise ValueError(f"{video} has no video stream")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        fps = float(stream.average_rate)
        if abs(fps - FPS) > 1e-3:
            raise ValueError(f"{video} runs at {fps:g} fps: read its {FPS:g} fps copy, whose frame numbers the "
                             "screen and a test clip use")
        yield container, stream


def scan_video(video: Path, sample_step: int, read_faces: Callable[[np.ndarray], Dict[str, object]]) -> Scan:
    """Decode every frame of *video* once (open_video): a grey thumbnail of each, and
    read_faces on the BGR frame of every sample_step-th frame from frame 0.

    Raises:
        FileNotFoundError: the video does not exist.
        ValueError: it has no video stream or frames, or it does not run at FPS.
    """
    from av.video.reformatter import Interpolation, VideoReformatter

    thumbs, samples = [], []
    shrink, sheet = VideoReformatter(), VideoReformatter()
    with open_video(video) as (container, stream):
        fps = float(stream.average_rate)
        width, height = stream.codec_context.width, stream.codec_context.height
        sheet_size = (SHEET_WIDTH, 2 * round(SHEET_WIDTH * height / width / 2))
        for index, frame in enumerate(container.decode(stream)):
            grey = shrink.reformat(frame, *THUMB_SIZE, "gray", interpolation=Interpolation.AREA).to_ndarray()
            thumbs.append(grey)
            if index % sample_step == 0:
                small = sheet.reformat(frame, *sheet_size, "rgb24", interpolation=Interpolation.AREA).to_ndarray()
                samples.append(Sample(index, read_faces(frame.to_ndarray(format="bgr24")), small))
    if not thumbs:
        raise ValueError(f"{video} has no video frames")
    return Scan(np.stack(thumbs), samples, fps, width, height)


class InsightFaceReader:
    """InsightFace's detector and 68-point 3D landmarks on whole BGR frames, through
    preprocessing's FaceExtractor (its provider choice and CUDA checks) with only those two
    models loaded: describe_faces of each frame, and the largest face's face_colour."""

    def __init__(self, settings: ScreenSettings = ScreenSettings()):
        from flash_lips.scripts.preprocessing.face_extraction import FaceExtractor

        self.settings = settings
        self._extractor = FaceExtractor(allowed_modules=FACE_TASKS)

    def __call__(self, bgr: np.ndarray) -> Dict[str, object]:
        record = describe_faces(self._extractor.face_analyzer.get(bgr), self.settings)
        if record["faces"]:
            record["face_rgb"] = face_colour(bgr, record["box"])
        return record


# --------------------------------------------------------------------------- the record

def _span(values: Sequence[float]) -> List[float]:
    return [round(float(min(values)), 1), round(float(max(values)), 1)]


def stretch_summary(start: int, end: int, samples: Sequence[Sample], step: np.ndarray, gradual: np.ndarray,
                    brightness: np.ndarray, n_frames: int, settings: ScreenSettings) -> Dict[str, object]:
    """A clean stretch [start, end): where it is, the largest changes within it (to compare
    with the thresholds), and its samples' face size, pose, light and colour."""
    faces = [s.faces for s in samples if start <= s.frame < end]
    lag = settings.gradual_lag
    within_step = step[start + 1:end]
    within_gradual = gradual[start + lag:end]
    summary: Dict[str, object] = {
        "start": start,
        "end": end,
        "frames": end - start,
        "seconds": round((end - start) / FPS, 2),
        "start_seconds": round(start / FPS, 2),
        "end_seconds": round(end / FPS, 2),
        "share": round((end - start) / n_frames, 4),
        "samples": len(faces),
        "largest_step": round(float(within_step.max()), 3) if len(within_step) else 0.0,
        "median_step": round(float(np.median(within_step)), 3) if len(within_step) else 0.0,
        "largest_gradual": round(float(within_gradual.max()), 3) if len(within_gradual) else 0.0,
        "yaw": _span([f["yaw"] for f in faces]),
        "pitch": _span([f["pitch"] for f in faces]),
        "roll": _span([f["roll"] for f in faces]),
        "eye_px_median": round(float(np.median([f["eye_px"] for f in faces])), 1),
        "score_min": round(float(min(f["score"] for f in faces)), 4),
        "weak_samples": int(sum(f["score"] < settings.min_confidence for f in faces)),
        "brightness_median": round(float(np.median(brightness[start:end])), 1),
    }
    colours = [f["face_rgb"] for f in faces if "face_rgb" in f]
    if colours:
        summary["face_rgb_median"] = [round(float(v), 1) for v in np.median(np.array(colours), axis=0)]
    return summary


def _label(sample: Sample, verdict: str) -> str:
    seconds = int(sample.frame // FPS)
    text = f"{seconds // 60}:{seconds % 60:02d}"
    faces = sample.faces
    if faces["faces"]:
        text += f" y{faces['yaw']:+.0f} p{faces['pitch']:+.0f}"
    if verdict != CLEAN:
        text += " " + FAILURES[verdict]
    return text


def contact_sheet(images: Sequence[np.ndarray], labels: Sequence[str], colours: Sequence[Tuple[int, int, int]],
                  boxes: Sequence[Optional[Sequence[float]]], scale: float,
                  columns: int = SHEET_COLUMNS) -> Image.Image:
    """The thumbnails in rows of `columns`, each framed in its colour, with its face box
    (in source pixels, drawn at `scale`) and its label underneath.

    Raises:
        ValueError: no thumbnails, or the lists differ in length.
    """
    if not images:
        raise ValueError("No thumbnails for a contact sheet")
    if not len(images) == len(labels) == len(colours) == len(boxes):
        raise ValueError("One label, colour and box per thumbnail")
    height, width = images[0].shape[:2]
    cell_w, cell_h = width + 2 * SHEET_BORDER, height + 2 * SHEET_BORDER + SHEET_LABEL
    rows = math.ceil(len(images) / columns)
    sheet = Image.new("RGB", (min(columns, len(images)) * cell_w, rows * cell_h), SHEET_BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, (image, label, colour, box) in enumerate(zip(images, labels, colours, boxes)):
        x, y = (i % columns) * cell_w, (i // columns) * cell_h
        draw.rectangle([x, y, x + cell_w - 1, y + height + 2 * SHEET_BORDER - 1], fill=colour)
        sheet.paste(Image.fromarray(image), (x + SHEET_BORDER, y + SHEET_BORDER))
        if box is not None:
            x0, y0 = x + SHEET_BORDER, y + SHEET_BORDER
            draw.rectangle([x0 + box[0] * scale, y0 + box[1] * scale, x0 + box[2] * scale, y0 + box[3] * scale],
                           outline=colour)
        draw.text((x + SHEET_BORDER, y + height + 2 * SHEET_BORDER), label, fill=SHEET_TEXT, font=font)
    return sheet


def write_json(path: Path, data) -> None:
    """Write *data* as JSON to *path* atomically: a reader never sees a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def screen_video(video: Path, read_faces: Callable[[np.ndarray], Dict[str, object]], out_dir: Path, name: str,
                 settings: ScreenSettings = ScreenSettings(), extra: Optional[Dict[str, object]] = None
                 ) -> Dict[str, object]:
    """Screen one video and write <name>.npz, <name>.jpg and, last, <name>.json into
    out_dir (so a JSON marks a finished video). Returns the record.

    read_faces: BGR frame -> describe_faces' record, with face_rgb when it has a face
        (InsightFaceReader).
    extra: fields the record starts with (the address's id, date and title).
    """
    scan = scan_video(Path(video), settings.sample_step, read_faces)
    n_frames = len(scan.thumbs)
    step = frame_differences(scan.thumbs, 1)
    gradual = frame_differences(scan.thumbs, settings.gradual_lag)
    brightness = scan.thumbs.reshape(n_frames, -1).mean(1).astype(np.float32)
    transitions = transition_frames(step, gradual, settings)
    shots = runs(~transitions)
    shot_of = shot_numbers(shots, n_frames)
    verdicts = [sample_verdict(s.faces, shot_of[s.frame] >= 0, settings) for s in scan.samples]
    stretches = clean_stretches([s.frame for s in scan.samples], verdicts, shot_of, shots, settings.sample_step)
    longest = max(stretches, key=lambda r: r[1] - r[0], default=None)

    record: Dict[str, object] = {
        **(extra or {}),
        "name": name,
        "video": str(video),
        "frames": n_frames,
        "fps": scan.fps,
        "width": scan.width,
        "height": scan.height,
        "seconds": round(n_frames / scan.fps, 2),
        "settings": asdict(settings),
        "hard_cuts": int(np.sum(step > settings.cut)),
        "transition_frames": int(transitions.sum()),
        "shots": [[int(a), int(b)] for a, b in shots],
        "verdicts": dict(Counter(verdicts)),
        "stretches": [{"start": a, "end": b, "seconds": round((b - a) / FPS, 2)} for a, b in stretches],
        "longest": None if longest is None else stretch_summary(*longest, scan.samples, step, gradual, brightness,
                                                                 n_frames, settings),
        "samples": [{"frame": s.frame, "verdict": v, **s.faces} for s, v in zip(scan.samples, verdicts)],
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{name}.npz", step=step, gradual=gradual, brightness=brightness)
    in_longest = (lambda f: False) if longest is None else (lambda f: longest[0] <= f < longest[1])
    colours = [SHEET_COLOURS["failed"] if v != CLEAN else
               SHEET_COLOURS["longest"] if in_longest(s.frame) else SHEET_COLOURS["clean"]
               for s, v in zip(scan.samples, verdicts)]
    sheet = contact_sheet([s.thumbnail for s in scan.samples], [_label(s, v) for s, v in zip(scan.samples, verdicts)],
                          colours, [s.faces.get("box") for s in scan.samples],
                          scale=scan.samples[0].thumbnail.shape[1] / scan.width)
    sheet.save(out_dir / f"{name}.jpg", quality=85)
    write_json(out_dir / f"{name}.json", record)
    return record


# --------------------------------------------------------------------------- the table

TABLE_FIELDS = (
    "name", "address_id", "date", "title", "held_out", "source_width", "source_height", "seconds", "shots",
    "hard_cuts", "samples", "clean_share", "longest_start", "longest_end", "longest_seconds", "longest_share",
    "long_enough", "eye_px_median", "score_min", "weak_samples", "yaw_min", "yaw_max", "pitch_min", "pitch_max", "brightness_median",
    "face_r", "face_g", "face_b", *FAILURES,
)


def table_row(record: Dict[str, object]) -> Dict[str, object]:
    """One row of the screen's table: the video, its shots, its samples' verdicts, and its
    longest clean stretch."""
    longest = record.get("longest") or {}
    counts = record["verdicts"]
    n_samples = sum(counts.values())
    source = record.get("source") or {}
    colour = longest.get("face_rgb_median") or [None, None, None]
    seconds = longest.get("seconds", 0.0)
    return {
        "name": record["name"],
        "address_id": record.get("address_id"),
        "date": record.get("date"),
        "title": record.get("title"),
        "held_out": record.get("held_out"),
        "source_width": source.get("width", record["width"]),
        "source_height": source.get("height", record["height"]),
        "seconds": record["seconds"],
        "shots": len(record["shots"]),
        "hard_cuts": record["hard_cuts"],
        "samples": n_samples,
        "clean_share": round(counts.get(CLEAN, 0) / n_samples, 3) if n_samples else 0.0,
        "longest_start": longest.get("start"),
        "longest_end": longest.get("end"),
        "longest_seconds": seconds,
        "longest_share": longest.get("share", 0.0),
        "long_enough": seconds >= record["settings"]["min_stretch_seconds"],
        "eye_px_median": longest.get("eye_px_median"),
        "score_min": longest.get("score_min"),
        "weak_samples": longest.get("weak_samples"),
        "yaw_min": longest.get("yaw", [None, None])[0],
        "yaw_max": longest.get("yaw", [None, None])[1],
        "pitch_min": longest.get("pitch", [None, None])[0],
        "pitch_max": longest.get("pitch", [None, None])[1],
        "brightness_median": longest.get("brightness_median"),
        "face_r": colour[0],
        "face_g": colour[1],
        "face_b": colour[2],
        **{reason: counts.get(reason, 0) for reason in FAILURES},
    }


def write_table(records: Sequence[Dict[str, object]], out_dir: Path) -> Tuple[Path, Path]:
    """screen.csv and screen.json in out_dir: one table_row per record, by date then name.
    Returns their paths."""
    rows = sorted((table_row(r) for r in records), key=lambda r: (r["date"] or "", r["name"]))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = out_dir / "screen.csv", out_dir / "screen.json"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=TABLE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_json(json_path, rows)
    return csv_path, json_path
