"""
EX-21's changes, shown: every version of the held-out clip that a validity run scored,
beside the clip itself, as videos with their audio and as lossless stills, on one page that
a browser opens from the disk.

The versions are made again by the run's own function (validity.apply_change) from the
inputs its matrix.json records, and are checked against the run before anything is written:

- the contact frames of every change to the frames (closed, half open and wide open) equal
  the crops the run stored in arrays.npz, bit for bit;
- the amounts the run recorded as realised (the colour shift on the pixels, the delay in
  samples, the replaced fraction of the frames) come out the same;
- the evaluation sources the versions are made with are compared with the SHA-256 the run
  recorded, and the page names any that changed since.

A version that differs from the run's raises: the page would show something other than what
was scored. The audio changes have no stored copy to compare with; for them the page rests
on the realised amounts and on the sources being unchanged.

Each version gets:

- a video (H.264 and AAC in MP4, which browsers play): the clip, the version and their
  difference (amplified, with the edge of the mouth mask), the whole crop above and the lower
  face enlarged below, with the version's audio;
- the spectrograms of the clip's and the version's audio, their level per frame and the lip
  gap per frame, for the page's strip that scrolls with the video;
- for changes to the frames, the contact frames as PNG, with FAN's and MediaPipe's landmarks
  as the run read them and the opening each gives, and, for the warp, the clean frame's
  landmarks moved as the warp moves the pixels: what a landmarker that followed the pixels
  exactly would read.

    python -m flash_lips.scripts.evaluation validity-preview --out-dir output/evaluation/ex21
"""

import hashlib
import itertools
import json
import logging
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ....data.config import CONFIG as PIPELINE_CONFIG
from ... import perturbations as P
from ... import validity as V
from ...clip import HeldOutClip, load_clip
from ...config import SYNC_CONFIG, VALIDITY_CONFIG
from ...media import read_audio
from ...metrics import masks_of, mouth_opening

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).parents[4]
_TEMPLATE = Path(__file__).with_name("page.html")


@dataclass(frozen=True)
class PreviewSettings:
    # Difference panel: the largest channel difference of each pixel, times this
    DIFF_GAIN: int = 4
    # The mouth mask's edge on the difference panel (RGB); a difference brighter shows through
    MASK_EDGE_RGB: Tuple[int, int, int] = (0, 150, 190)
    # Between the panels of a video frame
    PANEL_GAP_PX: int = 4
    GAP_RGB: Tuple[int, int, int] = (20, 20, 20)
    # H.264 constant rate factor (lower is closer to lossless); the stills are lossless
    VIDEO_CRF: int = 16
    VIDEO_PRESET: str = "fast"
    # AAC in MP4 at the rate browsers expect
    AUDIO_RATE: int = 48000
    AUDIO_BITRATE: int = 128000
    # Spectrograms: 25-ms Hann windows every 10 ms, up to 8 kHz, 80 dB below the clip's peak
    STFT_WINDOW: int = 400
    STFT_HOP: int = 160
    STFT_FFT: int = 512
    SPECTROGRAM_ROWS: int = 128
    SPECTROGRAM_RANGE_DB: float = 80.0
    # The audio level per frame is drawn down to this
    LEVEL_FLOOR_DB: float = -70.0
    # The page's strip shows this many seconds either side of the playhead
    STRIP_HALF_WINDOW_S: float = 2.0


SETTINGS = PreviewSettings()

# The evaluation sources validity.apply_change makes the versions with, as the run hashed them
VERSION_SOURCES = tuple(f"scripts/evaluation/{name}" for name in
                        ("perturbations.py", "validity.py", "clip.py", "media.py", "metrics.py", "config.py"))

_SPF = P.SAMPLES_PER_FRAME
_FAN_MOUTH = slice(48, 68)  # FAN's 68-point mouth: outer lip 48-59, inner lip 60-67
_MP_MOUTH = slice(0, 6)     # MediaPipe's kept points: three upper and three lower inner-lip points, then the eyes
_CONTACT_LABELS = ("closed", "half open", "wide open")


# --------------------------------------------------------------------------- the run's inputs

@dataclass
class RunInputs:
    """A validity run's report and arrays, and the inputs it scored, loaded again."""
    out_dir: Path
    report: Dict[str, object]
    arrays: Dict[str, np.ndarray]
    clip: HeldOutClip
    masks: np.ndarray
    other_speech: np.ndarray


def recorded_path(recorded: str) -> Path:
    """A path as matrix.json records it (perhaps with Windows separators), relative to the
    repository unless absolute."""
    path = Path(recorded.replace("\\", "/"))
    return path if path.is_absolute() else _REPO_ROOT / path


def load_run(out_dir: Path) -> RunInputs:
    """The run in *out_dir* and the clip, mouth masks and other speech it scored.

    Raises:
        FileNotFoundError: the run's matrix.json or arrays.npz is missing.
        ValueError: the clip or the other speech no longer matches what the run recorded.
    """
    matrix, arrays_path = out_dir / "matrix.json", out_dir / "arrays.npz"
    for path in (matrix, arrays_path):
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found: run `python -m flash_lips.scripts.evaluation validity` first")
    report = json.loads(matrix.read_text(encoding="utf-8"))
    with np.load(arrays_path) as data:
        arrays = {k: data[k] for k in data.files}

    recorded = report["clip"]
    clip = load_clip(recorded_path(recorded["directory"]), recorded_path(recorded["source_video"]))
    if len(clip) != recorded["frames"] or clip.gaps() != list(recorded["gaps"]):
        raise ValueError(f"{clip.directory} has {len(clip)} frames and gaps {clip.gaps()}; the run scored "
                         f"{recorded['frames']} frames with gaps {recorded['gaps']}")
    masks = masks_of(clip.landmarks, clip.frames.shape[1:3])[0]

    other = report["other_speech"]
    speech = read_audio(recorded_path(other["path"]))
    start = int(round(other["start_seconds"] * SYNC_CONFIG.SAMPLE_RATE))
    stretch = speech[start:start + len(clip.audio)]
    if len(stretch) != len(clip.audio):
        raise ValueError(f"{other['path']} from {other['start_seconds']} s holds {len(stretch)} samples; "
                         f"the clip's audio has {len(clip.audio)}")
    for change in run_changes(report):
        if list(report["settings"]["levels"][change.key]) != list(change.levels):
            raise ValueError(f"The run's {change.key} levels {report['settings']['levels'][change.key]} differ "
                             f"from validity.CHANGES' {list(change.levels)}: the code changed since the run")
    return RunInputs(out_dir, report, arrays, clip, masks, stretch)


def run_changes(report: Dict[str, object]) -> List[V.Change]:
    """The changes of validity.CHANGES the run made: a run from before a change was added
    has no levels of it."""
    return [change for change in V.CHANGES if change.key in report["settings"]["levels"]]


def source_status(report: Dict[str, object]) -> List[Dict[str, object]]:
    """Each source in VERSION_SOURCES, and whether it hashes as it did when the run scored."""
    recorded = report["revision"]["sha256"]
    rows = []
    for relative in VERSION_SOURCES:
        current = hashlib.sha256((_REPO_ROOT / relative).read_bytes()).hexdigest()
        rows.append({"file": relative, "same": recorded.get(relative) == current})
    return rows


# --------------------------------------------------------------------------- the checks

def contact_crop(frames: np.ndarray) -> np.ndarray:
    """The lower face, as the run's contact sheets crop it."""
    (r0, r1), (c0, c1) = VALIDITY_CONFIG.CONTACT_ROWS, VALIDITY_CONFIG.CONTACT_COLUMNS
    return frames[..., r0:r1, c0:c1, :]


def cell(report: Dict[str, object], name: str) -> Dict[str, object]:
    for entry in report["cells"]:
        if entry["name"] == name:
            return entry
    raise KeyError(f"The run has no version {name}")


def check_version(inputs: RunInputs, change: V.Change, level: float, frames: np.ndarray, audio: np.ndarray,
                  realised: Dict[str, object]) -> List[str]:
    """What was checked of one version made again; raises when it differs from the run's.

    Raises:
        RuntimeError: the contact frames differ from the crops the run stored, a realised
            amount differs from the one it recorded, or an identity level changed the clip.
    """
    name = f"{change.key}_{level:g}"
    done = []
    if level == change.identity:
        if not (np.array_equal(frames, inputs.clip.frames) and np.array_equal(audio, inputs.clip.audio)):
            raise RuntimeError(f"{name} should leave the clip as it is, and does not")
        done.append("leaves the clip as it is")
    if change.on_frames:
        picks = inputs.arrays["contact/frames"]
        stored = inputs.arrays[f"contact/{name}"]
        made = contact_crop(frames[picks])
        if made.shape != stored.shape or not np.array_equal(made, stored):
            differing = int((made != stored).any(-1).sum()) if made.shape == stored.shape else "all"
            raise RuntimeError(
                f"{name}: the contact frames made again differ from the ones the run scored ({differing} "
                f"pixels): the page would not show what was scored. Run validity again with --fresh."
            )
        done.append(f"{len(picks)} contact frames identical to the scored ones")
    recorded = cell(inputs.report, name)["realised"]
    for key, value in realised.items():
        if key not in recorded or not np.allclose(np.asarray(value, dtype=np.float64),
                                                  np.asarray(recorded[key], dtype=np.float64), rtol=1e-9, atol=1e-12):
            raise RuntimeError(f"{name}: realised {key} is {value} made again, {recorded.get(key)} in the run")
        done.append(f"realised {key} as recorded")
    return done


# --------------------------------------------------------------------------- per-frame traces

def lip_gap(landmarks: np.ndarray) -> np.ndarray:
    """(T,) the gap between the inner edges of the lips' centres, in pixels."""
    return landmarks[:, PIPELINE_CONFIG.LOWER_LIP_CENTER_IDX, 1] - landmarks[:, PIPELINE_CONFIG.UPPER_LIP_CENTER_IDX, 1]


def version_lip_gap(change: V.Change, level: float, clip: HeldOutClip, masks: np.ndarray) -> np.ndarray:
    """The lip gap the version shows: the clip's, moved by the warp (perturbations.warp_points),
    or held by the freeze, or taken from the frame the lag shows (the gap is the same after
    their shift)."""
    gap = lip_gap(clip.landmarks)
    if change.key == "warp" and level != 1.0:
        pair = [PIPELINE_CONFIG.UPPER_LIP_CENTER_IDX, PIPELINE_CONFIG.LOWER_LIP_CENTER_IDX]
        moved = np.stack([P.warp_points(lm[pair], lm, m, level) for lm, m in zip(clip.landmarks, masks)])
        return moved[:, 1, 1] - moved[:, 0, 1]
    if change.key == "freeze":
        period = int(level)
        return gap[(np.arange(len(gap)) // period) * period]
    if change.key == "lag":
        return gap[np.maximum(np.arange(len(gap)) - int(level), 0)]
    return gap


def frame_level_db(audio: np.ndarray, floor_db: float = SETTINGS.LEVEL_FLOOR_DB) -> np.ndarray:
    """(T,) RMS level of each frame's 640 samples, dB below full scale."""
    n = len(audio) // _SPF
    x = audio[:n * _SPF].astype(np.float64).reshape(n, _SPF) / 32768.0
    rms = np.sqrt((x ** 2).mean(axis=1))
    return np.maximum(20.0 * np.log10(np.maximum(rms, 1e-10)), floor_db)


def spectrogram_db(audio: np.ndarray, s: PreviewSettings = SETTINGS) -> np.ndarray:
    """(windows, frequencies) magnitude in dB of Hann windows every STFT_HOP samples."""
    x = audio.astype(np.float64) / 32768.0
    n = 1 + max(0, len(x) - s.STFT_WINDOW) // s.STFT_HOP
    index = np.arange(s.STFT_WINDOW)[None] + s.STFT_HOP * np.arange(n)[:, None]
    windows = x[index] * np.hanning(s.STFT_WINDOW)
    return 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(windows, n=s.STFT_FFT, axis=1)), 1e-10))


def spectrogram_image(db: np.ndarray, peak_db: float, s: PreviewSettings = SETTINGS) -> np.ndarray:
    """(SPECTROGRAM_ROWS, windows, 3) RGB, low frequencies at the bottom, SPECTROGRAM_RANGE_DB
    below *peak_db* mapped to black."""
    from matplotlib import colormaps

    norm = np.clip((db - (peak_db - s.SPECTROGRAM_RANGE_DB)) / s.SPECTROGRAM_RANGE_DB, 0.0, 1.0)
    rows = cv2.resize(norm.T.astype(np.float32), (norm.shape[0], s.SPECTROGRAM_ROWS), interpolation=cv2.INTER_AREA)
    return (colormaps["magma"](rows[::-1])[..., :3] * 255.0).round().astype(np.uint8)


# --------------------------------------------------------------------------- video

def difference_panel(version: np.ndarray, clip: np.ndarray, mask: np.ndarray, s: PreviewSettings = SETTINGS) -> np.ndarray:
    """(H, W, 3): each pixel's largest channel difference times DIFF_GAIN, grey, with the mouth
    mask's edge drawn under any brighter difference."""
    d = np.abs(version.astype(np.int16) - clip.astype(np.int16)).max(axis=-1)
    grey = np.clip(d * s.DIFF_GAIN, 0, 255).astype(np.uint8)
    panel = np.repeat(grey[..., None], 3, axis=-1)
    inside = (mask > 0.5).astype(np.uint8)
    edge = cv2.morphologyEx(inside, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    panel[edge] = np.maximum(panel[edge], np.array(s.MASK_EDGE_RGB, dtype=np.uint8))
    return panel


def zoom_height(size: int) -> int:
    """Height of the enlarged lower face when its width becomes *size*, made even for H.264."""
    (r0, r1), (c0, c1) = VALIDITY_CONFIG.CONTACT_ROWS, VALIDITY_CONFIG.CONTACT_COLUMNS
    h = int(round((r1 - r0) * size / (c1 - c0)))
    return h + (h % 2)


def compose(clip: np.ndarray, version: np.ndarray, diff: np.ndarray, s: PreviewSettings = SETTINGS) -> np.ndarray:
    """One video frame: clip, version and difference side by side, the whole crop above and
    the lower face enlarged to the crop's width below."""
    size, gap = clip.shape[1], s.PANEL_GAP_PX
    zh = zoom_height(size)
    out = np.empty((size + gap + zh, 3 * size + 2 * gap, 3), dtype=np.uint8)
    out[:] = np.array(s.GAP_RGB, dtype=np.uint8)
    for i, panel in enumerate((clip, version, diff)):
        x = i * (size + gap)
        out[:size, x:x + size] = panel
        out[size + gap:, x:x + size] = cv2.resize(contact_crop(panel), (size, zh), interpolation=cv2.INTER_CUBIC)
    return out


def write_mp4(path: Path, frames: Iterable[np.ndarray], audio: np.ndarray, fps: int = SYNC_CONFIG.FPS,
              s: PreviewSettings = SETTINGS) -> Path:
    """RGB frames and mono int16 audio at 16 kHz (640 samples a frame) as H.264 (yuv420p) and
    AAC in MP4, interleaved frame by frame, the index at the front so browsers can seek."""
    import av

    frames = iter(frames)
    first = next(frames)
    height, width = first.shape[:2]
    if height % 2 or width % 2:
        raise ValueError(f"H.264 in yuv420p needs even sizes, got {width}x{height}")
    path.parent.mkdir(parents=True, exist_ok=True)
    rate = SYNC_CONFIG.SAMPLE_RATE
    with av.open(str(path), "w", format="mp4", options={"movflags": "+faststart"}) as out:
        video = out.add_stream("libx264", rate=fps, options={"crf": str(s.VIDEO_CRF), "preset": s.VIDEO_PRESET})
        video.width, video.height, video.pix_fmt = width, height, "yuv420p"
        sound = out.add_stream("aac", rate=s.AUDIO_RATE, layout="mono")
        sound.bit_rate = s.AUDIO_BITRATE
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=s.AUDIO_RATE)
        samples = audio.astype(np.int16)

        def mux_audio(t: Optional[int]) -> None:
            if t is None:
                pieces = resampler.resample(None)
            else:
                chunk = np.ascontiguousarray(samples[t * _SPF:(t + 1) * _SPF].reshape(1, -1))
                if chunk.size == 0:
                    return
                piece = av.AudioFrame.from_ndarray(chunk, format="s16", layout="mono")
                piece.sample_rate, piece.pts, piece.time_base = rate, t * _SPF, Fraction(1, rate)
                pieces = resampler.resample(piece)
            for p in pieces:
                out.mux(sound.encode(p))

        for t, frame in enumerate(itertools.chain([first], frames)):
            out.mux(video.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")))
            mux_audio(t)
        out.mux(video.encode(None))
        mux_audio(None)
        out.mux(sound.encode(None))
    return path


def version_video(path: Path, clip: HeldOutClip, frames: np.ndarray, audio: np.ndarray, masks: np.ndarray) -> Path:
    composed = (compose(c, v, difference_panel(v, c, m)) for c, v, m in zip(clip.frames, frames, masks))
    return write_mp4(path, composed, audio)


# --------------------------------------------------------------------------- stills

def _png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"OpenCV could not write {path}")


def _points(points: np.ndarray) -> List[List[float]]:
    return [[round(float(x), 2), round(float(y), 2)] for x, y in points]


def landmarks_still(fan: np.ndarray, mp: np.ndarray) -> Dict[str, object]:
    """FAN's mouth and MediaPipe's inner-lip points of one frame, and the opening each gives
    by the harness's measures (metrics.mouth_opening, the run's MediaPipe opening)."""
    return {
        "fan": _points(fan[_FAN_MOUTH]),
        "mp": _points(mp[_MP_MOUTH]),
        "opening": {"fan": float(mouth_opening(fan[None])[0]), "mediapipe": float(V._mp_opening(mp[None])[0])},
    }


def stills(inputs: RunInputs, preview_dir: Path, name: Optional[str], frames: np.ndarray,
           change: Optional[V.Change] = None, level: Optional[float] = None) -> List[Dict[str, object]]:
    """The contact frames of the clip (name None) or of a version, as PNG, with the landmarks
    the run read on them and, for the warp, the clean landmarks moved with the pixels."""
    arrays, clip = inputs.arrays, inputs.clip
    key = "clean" if name is None else name
    out = []
    for i, pick in enumerate(arrays["contact/frames"].tolist()):
        image = f"stills/{key}_{pick}.png"
        _png(preview_dir / image, frames[pick])
        entry = {"frame": pick, "label": _CONTACT_LABELS[i] if i < len(_CONTACT_LABELS) else "", "image": image,
                 **landmarks_still(arrays[f"contact/{key}/fan"][i], arrays[f"contact/{key}/mp"][i])}
        if change is not None and change.key == "warp":
            clean_fan, clean_mp = arrays["contact/clean/fan"][i], arrays["contact/clean/mp"][i]
            moved = P.warp_points(np.concatenate([clean_fan, clean_mp]), clip.landmarks[pick], inputs.masks[pick], level)
            entry["expected"] = landmarks_still(moved[:len(clean_fan)], moved[len(clean_fan):])
        out.append(entry)
    return out


# --------------------------------------------------------------------------- the page

def _finite(value):
    """JSON for a browser: non-finite numbers (PSNR of identical frames) become null."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, np.generic):
        return _finite(value.item())
    return value


def _rounded(values: np.ndarray, digits: int = 2) -> List[float]:
    return [round(float(v), digits) for v in values]


def render_page(manifest: Dict[str, object], path: Path) -> Path:
    """The page: the template with the manifest in it."""
    data = json.dumps(_finite(manifest), allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    template = _TEMPLATE.read_text(encoding="utf-8")
    if template.count("__MANIFEST__") != 1:
        raise ValueError(f"{_TEMPLATE} must hold __MANIFEST__ once")
    path.write_text(template.replace("__MANIFEST__", data), encoding="utf-8")
    return path


def build_preview(out_dir: Path, preview_dir: Optional[Path] = None,
                  changes: Optional[Sequence[str]] = None) -> Dict[str, object]:
    """Make every version of the run in *out_dir* again, check it against the run, and write
    the page, its videos and stills to *preview_dir* (default: out_dir/preview).

    Raises:
        RuntimeError: a version differs from the one the run scored (check_version).
        ValueError: an unknown change is asked for, or the inputs no longer match the run.
    """
    unknown = sorted(set(changes or ()) - set(V.CHANGE_BY_KEY))
    if unknown:
        raise ValueError(f"Unknown changes {unknown}; known: {sorted(V.CHANGE_BY_KEY)}")
    inputs = load_run(out_dir)
    preview_dir = preview_dir or out_dir / "preview"
    report, clip, masks, s = inputs.report, inputs.clip, inputs.masks, SETTINGS
    media = preview_dir / "media"
    media.mkdir(parents=True, exist_ok=True)

    clip_db = spectrogram_db(clip.audio)
    peak = float(clip_db.max())
    _png(media / "clip_spec.png", spectrogram_image(clip_db, peak))
    logger.info("Writing the clip's video")
    version_video(media / "clip.mp4", clip, clip.frames, clip.audio, masks)
    floors = {k: v["half_width"] for k, v in report["noise_floor"]["full"]["metrics"].items()}
    manifest = {
        "run": {"out_dir": str(out_dir), "commit": report["revision"]["commit"],
                "code_uncommitted": report["revision"]["evaluation_code_changed"], "started": report["started"],
                "clip": clip.name, "frames": len(clip), "fps": SYNC_CONFIG.FPS,
                "other_speech": report["other_speech"]["description"]},
        "settings": {"diff_gain": s.DIFF_GAIN, "half_window_s": s.STRIP_HALF_WINDOW_S,
                     "spectrogram_columns_per_s": SYNC_CONFIG.SAMPLE_RATE / s.STFT_HOP,
                     "spectrogram_top_hz": SYNC_CONFIG.SAMPLE_RATE / 2, "level_floor_db": s.LEVEL_FLOOR_DB,
                     "crop": int(clip.frames.shape[1]), "contact_rows": list(VALIDITY_CONFIG.CONTACT_ROWS),
                     "contact_columns": list(VALIDITY_CONFIG.CONTACT_COLUMNS)},
        "sources": source_status(report),
        "metrics": [{"key": k, "label": m["label"]} for k, m in report["metrics"].items() if m["judged"]],
        "floors": floors,
        "clip": {"video": "media/clip.mp4", "spectrogram": "media/clip_spec.png",
                 "level": _rounded(frame_level_db(clip.audio), 1), "gap": _rounded(lip_gap(clip.landmarks)),
                 "stills": stills(inputs, preview_dir, None, clip.frames)},
        "changes": [],
    }
    checked = []
    for change in run_changes(report):
        if changes and change.key not in changes:
            continue
        entry = {"key": change.key, "label": change.label, "unit": change.unit, "identity": change.identity,
                 "on_frames": change.on_frames, "levels": []}
        for level in change.levels:
            name = f"{change.key}_{level:g}"
            frames, audio, realised = V.apply_change(change, level, clip, masks, inputs.other_speech)
            done = check_version(inputs, change, level, frames, audio, realised)
            checked.append({"name": name, "checks": done})
            recorded = cell(report, name)
            version = {"level": level, "name": name, "identity": level == change.identity,
                       "realised": recorded["realised"], "values": recorded["values"], "delta": recorded["delta"],
                       "roles": {m["key"]: V.role(change.key, m["key"]) for m in manifest["metrics"]},
                       "checks": done}
            if level == change.identity:
                version["video"] = "media/clip.mp4"
            else:
                logger.info(f"Writing {name}")
                version["video"] = f"media/{name}.mp4"
                version_video(preview_dir / version["video"], clip, frames, audio, masks)
            if change.on_frames:
                version["gap"] = _rounded(version_lip_gap(change, level, clip, masks))
                version["stills"] = stills(inputs, preview_dir, name, frames, change, level)
            elif level != change.identity:
                version["spectrogram"] = f"media/{name}_spec.png"
                _png(preview_dir / version["spectrogram"], spectrogram_image(spectrogram_db(audio), peak))
                version["level_db"] = _rounded(frame_level_db(audio), 1)
                if change.key == "replace":
                    again, replaced = P.replace_audio(clip.audio, inputs.other_speech, level)
                    if not np.array_equal(again, audio):
                        raise RuntimeError(f"{name}: replace_audio is not deterministic")
                    version["replaced"] = replaced.astype(int).tolist()
            entry["levels"].append(version)
        manifest["changes"].append(entry)
    manifest["checked"] = checked
    page = render_page(manifest, preview_dir / "index.html")
    changed = [row["file"] for row in manifest["sources"] if not row["same"]]
    return {"page": str(page), "versions": len(checked), "sources_changed_since_the_run": changed}
