"""
EX-24 and EX-25, Step 2: a fixed-mask Stage 1 editor, cross-driven, on edited frames changed
outside its hole, to find what there carries the edited frame's mouth into the output
(docs/tickets/experiments/tickets/EX-24-an-alignment-that-ignores-the-mouth and
EX-25-a-larger-hole).

The clip is cross-driven as EX-01's stage1 command drives it: by itself half its length
later (stage1.shifted_driver), with references from the trained character's pool. The
driver, and so z_lips, is always the original clip's; an arm changes only the edited frames,
and their landmarks where it moves the face:

    as_is            the stored crops: the reference reading
    aligned          EX-24 arm 1: each crop re-aligned on its stable points (alignment.aligned_clip)
    other_alignment  EX-24 arm 2: each crop warped to sit as the other moment's crop sits
    resampled        EX-24 arm 3: arm 1's warp and back again, the interpolation alone
    smoothed         EX-24 arm 4: each frame cut again from the source video with its
                     five-point transform smoothed over time (alignment.recut); it also writes
                     Step 1.3's report, source_alignment.json and .npz
    swap_beside, swap_above, swap_rest, swap_visible
                     EX-25 arms 1-4: that part of each edited frame (face_parts.visible_parts)
                     taken from the other moment's frame (face_parts.swap)
    swap_edge        EX-25 arm 5: beside and above, from the next frame (the edge control)

The other moment is the frame LEAK_CONFIG.THIRD_MOMENT_FRACTION of the driver's shift later,
rounded up (175 frames on obama_bench_test): a moment whose opening goes with neither the
edited frame's nor the driver's.

Each arm writes <out-dir>/<arm>.json:
    cross          score.score_output against the driver, with the arm's frames as the
                   edited frames (its opening_corr_edited reads them)
    other_moment   score_output again, against the frames of the moment the arm takes from
                   (the other moment; the next frame for swap_edge): its mouth.opening_corr
                   is the output's correlation with that moment
    leak           the output's opening (FAN, MediaPipe) against the stored crops' at the
                   edited frame, at the driver, at the other moment and at the next frame;
                   the least-squares fit of the standardised openings on the driver's and
                   the edited frame's (EX-02's Step 3), and on those and the other moment's
    seam_by_disagreement  the seam ΔE inside and outside the hole's edge, by quartile of how
                   far the driver's FAN opening is from the edited frame's
    geometry       the lip landmarks outside the hole; for the arms that move the face, the
                   parameters of its warp and their r with the edited frame's jawOpen
With --save-videos, <out-dir>/<arm>/output.mkv (the output with the driver's audio) and,
when the arm changes them, edited.mkv (its edited frames with the same audio). An arm that
fails writes <arm>.error.txt; the others still run, and the command exits 1 at the end.

    python -m flash_lips.scripts.evaluation.leak_arms --clip {data}/evaluation/obama_bench_test \\
        --audio {data}/obama/benchmark/25fps/Obama_test.mp4 --editor visual_editor_ema_epoch029.pt \\
        --encoder lips_encoder_ema_epoch029.pt --references {data}/characters/obama_bench_train \\
        --face-landmarker {data}/models/face_landmarker.task --amp --batch-size 4 \\
        --arms as_is aligned other_alignment --out-dir <dir> --save-videos
"""

import argparse
import dataclasses
import json
import logging
import math
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ..data.config import CONFIG as PIPELINE_CONFIG
from . import alignment, face_parts
from .clip import HeldOutClip, load_clip
from .config import LEAK_CONFIG, SYNC_CONFIG
from .gain import blendshape_names
from .metrics import seam_band_colours
from .mouth_metrics import frame_series, openings
from .score import MouthTarget, Scorers, clip_reference, mouth_target, score_output
from .stage1 import Driver, reference_pool, run_editor, shifted_driver

logger = logging.getLogger(__name__)

ALIGNMENT_ARMS = ("as_is", "aligned", "other_alignment", "resampled", "smoothed")
# The swap arms and the parts each takes from another moment
SWAP_PARTS = {
    "swap_beside": ("beside",),
    "swap_above": ("above",),
    "swap_rest": ("rest",),
    "swap_visible": ("visible",),
    "swap_edge": ("beside", "above"),
}
ARMS = ALIGNMENT_ARMS + tuple(SWAP_PARTS)
# The landmarkers whose openings the leak block reads, by their frame_series prefix
LANDMARKERS = {"fan": "fan_", "mediapipe": "mp_"}
LIP_POINTS = tuple(range(PIPELINE_CONFIG.MOUTH_ALL_START, PIPELINE_CONFIG.MOUTH_ALL_END))


def other_shift(shift: int) -> int:
    """The other moment's distance from the edited frame, for a driver `shift` frames later."""
    return int(math.ceil(LEAK_CONFIG.THIRD_MOMENT_FRACTION * shift))


@dataclass
class Arm:
    """One arm's edited frames.

    clip: the clip with the arm's frames (and landmarks).
    moment: how many frames later the moment lies that the second scoring reads.
    changed: the frames differ from the stored crops.
    warps: (T, 2, 3) the warp from the stored crop to the arm's, for the arms that move
        the face; None otherwise.
    """
    name: str
    description: str
    clip: HeldOutClip
    moment: int
    changed: bool
    warps: Optional[np.ndarray] = None


@dataclass
class Setting:
    """What every arm of a clip shares."""
    clip: HeldOutClip
    driver: Driver
    shift: int
    other: int
    target: np.ndarray
    region: np.ndarray
    source_video: Path
    out_dir: Path


def build_arm(name: str, setting: Setting) -> Arm:
    """The arm's edited frames.

    Raises:
        ValueError: an unknown arm.
    """
    clip, other = setting.clip, setting.other
    if name == "as_is":
        return Arm(name, "the stored crops", clip, other, changed=False)
    if name == "aligned":
        arm_clip, warps = alignment.aligned_clip(clip, setting.target)
        return Arm(name, "each crop re-aligned on its stable points", arm_clip, other, True, warps)
    if name == "other_alignment":
        arm_clip, warps = alignment.other_alignment_clip(clip, setting.target, other)
        return Arm(name, f"each crop warped to sit as the frame {other} later sits", arm_clip, other, True, warps)
    if name == "resampled":
        arm_clip, _ = alignment.resampled_clip(clip, setting.target)
        return Arm(name, "each crop re-aligned and warped back (resampled twice)", arm_clip, other, True)
    if name == "smoothed":
        return _smoothed_arm(setting)
    if name in SWAP_PARTS:
        moment = LEAK_CONFIG.NEXT_MOMENT if name == "swap_edge" else other
        parts = face_parts.visible_parts(setting.region)
        part = np.logical_or.reduce([parts[p] for p in SWAP_PARTS[name]])
        frames = face_parts.swap(clip.frames, np.roll(clip.frames, -moment, axis=0), part, setting.region)
        return Arm(name, f"{' and '.join(SWAP_PARTS[name])} taken from the frame {moment} later",
                   dataclasses.replace(clip, frames=frames), moment, True)
    raise ValueError(f"Unknown arm {name!r}; the arms are {ARMS}")


def _smoothed_arm(setting: Setting) -> Arm:
    """Arm 4: the frames cut again with the smoothed five-point transform; writes Step 1.3's
    report beside the arms."""
    from ..preprocessing.face_extraction import FaceExtractor

    clip = setting.clip
    frames = alignment.saved_frames(clip.directory)
    cut = alignment.recut(clip.directory, setting.source_video, FaceExtractor(target_size=frames.crop_size))
    report = alignment.recut_report(cut, frames, setting.target, frames.crop_size)
    report["npz"] = str(alignment.save_recut(cut, setting.out_dir))
    _write_json(setting.out_dir / "source_alignment.json", report)
    rows = cut.rows(clip.stems)
    warps = alignment.compose(cut.smoothed, alignment.invert(cut.transforms))[rows]
    arm_clip = dataclasses.replace(clip, frames=cut.smoothed_frames[rows],
                                   landmarks=cut.smoothed_landmarks[rows].astype(np.float32))
    return Arm("smoothed", f"cut again from the source video, the five-point transform smoothed "
               f"(moving average, weight {LEAK_CONFIG.SMOOTHING_ALPHA})", arm_clip, setting.other, True, warps)


# --------------------------------------------------------------------------- readings

def standardised_fit(y: np.ndarray, columns: Dict[str, np.ndarray]) -> Dict[str, float]:
    """The least-squares coefficients of the standardised y on the standardised columns,
    and the fit's R²."""
    def z(v):
        v = np.asarray(v, dtype=np.float64)
        return (v - v.mean()) / v.std()

    x = np.stack([z(c) for c in columns.values()], axis=1)
    zy = z(y)
    coef, *_ = np.linalg.lstsq(x, zy, rcond=None)
    out = {name: float(c) for name, c in zip(columns, coef)}
    out["r2"] = float(1.0 - ((zy - x @ coef) ** 2).sum() / (zy ** 2).sum())
    return out


def leak_block(output_series: Dict[str, np.ndarray], edited: Dict[str, np.ndarray],
               moments: Dict[str, int]) -> Dict[str, Dict[str, object]]:
    """The output's opening against the stored crops' openings at the edited frame and at
    each moment (the frame that many frames later, wrapping round as the driver does).

    Args:
        output_series: the output's frame_series (fan_opening, mp_opening).
        edited: the stored crops' openings (mouth_metrics.openings).
        moments: {name: frames later}, with "driver" and "other_moment".

    Returns:
        Per landmarker: r_edited; r_<moment> and r_<moment>_edited for each moment;
        r_other_moment_driver; fit_driver_edited and fit_driver_edited_other
        (standardised_fit).
    """
    block: Dict[str, Dict[str, object]] = {}
    for name, prefix in LANDMARKERS.items():
        out, own = output_series[prefix + "opening"], edited[prefix + "opening"]
        at = {moment: np.roll(own, -shift) for moment, shift in moments.items()}
        entry: Dict[str, object] = {"r_edited": alignment.correlation(out, own)}
        for moment, values in at.items():
            entry[f"r_{moment}"] = alignment.correlation(out, values)
            entry[f"r_{moment}_edited"] = alignment.correlation(values, own)
        entry["r_other_moment_driver"] = alignment.correlation(at["other_moment"], at["driver"])
        entry["fit_driver_edited"] = standardised_fit(out, {"driver": at["driver"], "edited": own})
        entry["fit_driver_edited_other"] = standardised_fit(
            out, {"driver": at["driver"], "edited": own, "other_moment": at["other_moment"]})
        block[name] = entry
    return block


def seam_by_disagreement(output: np.ndarray, edited: np.ndarray, landmarks: np.ndarray, editor_masks: np.ndarray,
                         lips_masks: np.ndarray, disagreement: np.ndarray) -> Dict[str, object]:
    """The seam ΔE of each frame (metrics.seam_band_colours, against the edited frames,
    with their InsightFace landmarks and masks: ClipReference's editor_masks and
    lips_masks) averaged by quartile of `disagreement`, (T,) per frame."""
    colours = seam_band_colours(output, edited, editor_masks, lips_masks, landmarks)
    inside = np.array([c.delta_e for c in colours["inside"]])
    outside = np.array([c.delta_e for c in colours["outside"]])
    edges = np.quantile(disagreement, [0.25, 0.5, 0.75])
    quartile = np.digitize(disagreement, edges)
    return {
        "disagreement": "|FAN opening of the driver - of the edited frame|, stored crops",
        "edges": [float(e) for e in edges],
        "de_inside": float(inside.mean()),
        "de_outside": float(outside.mean()),
        "quartiles": [{"frames": int((quartile == q).sum()),
                       "de_inside": float(inside[quartile == q].mean()),
                       "de_outside": float(outside[quartile == q].mean())} for q in range(4)],
    }


def lips_outside(landmarks: np.ndarray, region: np.ndarray) -> Dict[str, object]:
    """How many frames have a lip landmark outside the region (or outside the crop), and
    the lowest lip row."""
    lips = np.asarray(landmarks, dtype=np.float64)[:, list(LIP_POINTS)]
    height, width = region.shape
    cols, rows = np.round(lips[..., 0]).astype(int), np.round(lips[..., 1]).astype(int)
    inside_crop = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    inside = np.zeros_like(inside_crop)
    inside[inside_crop] = region[rows[inside_crop], cols[inside_crop]]
    return {"frames_with_lips_outside": int((~inside).any(1).sum()), "lowest_lip_row": float(lips[..., 1].max())}


def geometry(arm: Arm, region: np.ndarray, jaw_open: np.ndarray) -> Dict[str, object]:
    """The arm's lip landmarks against the hole; for an arm that moves the face, its warp's
    parameters (alignment.parameters) against the edited frame's jawOpen."""
    out: Dict[str, object] = lips_outside(arm.clip.landmarks, region)
    if arm.warps is not None:
        params = alignment.parameters(arm.warps, region.shape[0])
        out["warp"] = {name: {"sd": float(v.std()), "min": float(v.min()), "max": float(v.max()),
                              "r_jaw_open": alignment.correlation(v, jaw_open)} for name, v in params.items()}
    return out


def regated(target: MouthTarget, sealed: Dict[str, float]) -> MouthTarget:
    """The target's readings with the closure thresholds of another edited clip, which
    gate its teeth and cavity (mouth_target)."""
    series = frame_series(target.frames, target.fan, target.mediapipe, target.series["blendshapes"],
                          target.mouth_masks, sealed)
    return dataclasses.replace(target, series=series)


class Targets:
    """The MouthTargets of the clip's frames some frames later (the driver, the moments),
    read once each and re-gated for each arm's closure thresholds."""

    def __init__(self, clip: HeldOutClip, scorers: Scorers):
        self.clip, self.scorers = clip, scorers
        self._read: Dict[int, Tuple[MouthTarget, Dict[str, float]]] = {}

    def at(self, shift: int, sealed: Dict[str, float]) -> MouthTarget:
        if shift not in self._read:
            frames = np.roll(self.clip.frames, -shift, axis=0)
            landmarks = np.roll(self.clip.landmarks, -shift, axis=0)
            self._read[shift] = (mouth_target(frames, landmarks, self.scorers, sealed), dict(sealed))
        target, read_with = self._read[shift]
        return target if read_with == dict(sealed) else regated(target, sealed)


# --------------------------------------------------------------------------- running

def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not JSON serialisable: {type(value)}")


def _write_json(path: Path, report: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")


def run_arm(arm: Arm, setting: Setting, models, scorers: Scorers, targets: Targets, references: np.ndarray,
            edited: Dict[str, np.ndarray], jaw_open: np.ndarray, args) -> Dict[str, object]:
    """Edit, score and save one arm; returns its report."""
    from .media import write_video

    encoder, editor, editor_type, editor_mask = models
    clip, driver = setting.clip, setting.driver
    output = run_editor(encoder, editor, arm.clip, driver, references, editor_type, args.batch_size, args.amp)
    reference = clip_reference(arm.clip, scorers, editor_mask)
    details: Dict[str, Dict[str, np.ndarray]] = {}
    driver_target = targets.at(setting.shift, reference.sealed)
    cross = score_output(output, driver.audio, arm.clip, reference, scorers, self_driven=False,
                         driver=driver_target, details=details)
    cross["driver"] = driver.description
    other = score_output(output, driver.audio, arm.clip, reference, scorers, self_driven=False,
                         driver=targets.at(arm.moment, reference.sealed))
    other["moment"] = f"the frame {arm.moment} later"
    moments = {"driver": setting.shift, "other_moment": setting.other, "next_frame": LEAK_CONFIG.NEXT_MOMENT}
    disagreement = np.abs(np.roll(edited["fan_opening"], -setting.shift) - edited["fan_opening"])
    report = {
        "arm": arm.name,
        "description": arm.description,
        "clip": {"directory": str(clip.directory), "frames": len(clip)},
        "driver_shift": setting.shift,
        "other_moment_shift": setting.other,
        "arm_moment_shift": arm.moment,
        "cross": cross,
        "other_moment": other,
        "leak": leak_block(details["series"], edited, moments),
        "seam_by_disagreement": seam_by_disagreement(output, arm.clip.frames, arm.clip.landmarks,
                                                     reference.editor_masks, reference.lips_masks, disagreement),
        "geometry": geometry(arm, setting.region, jaw_open),
    }
    if args.save_videos:
        write_video(setting.out_dir / arm.name / "output.mkv", output, float(SYNC_CONFIG.FPS), driver.audio)
        if arm.changed:
            write_video(setting.out_dir / arm.name / "edited.mkv", arm.clip.frames, float(SYNC_CONFIG.FPS),
                        driver.audio)
    return report


def _number(value: Optional[float]) -> str:
    """A reading to three decimals; a correlation of a constant series is None and shows as '-'."""
    return "-" if value is None else f"{value:.3f}"


def summary_line(report: Dict[str, object]) -> str:
    """One line of an arm's headline readings."""
    cross, leak = report["cross"], report["leak"]
    return (f"{report['arm']}: Sync-C {_number(cross['sync']['lse_c'])}, "
            f"r driver {_number(leak['fan']['r_driver'])}, "
            f"r edited (stored) {_number(leak['fan']['r_edited'])} / "
            f"MediaPipe {_number(leak['mediapipe']['r_edited'])}, "
            f"r edited (arm's frames) {_number(cross['mouth']['opening_corr_edited'])}, "
            f"r other moment {_number(leak['fan']['r_other_moment'])}, "
            f"r arm's moment {_number(report['other_moment']['mouth']['opening_corr'])}")


def _device(name: Optional[str]) -> torch.device:
    return torch.device(name) if name else torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(argv: Optional[List[str]] = None) -> None:
    from ..models.character_loader import editor_type_of
    from ..models.editor_mask import editor_mask_of
    from ..models.flashlips_encoder import load_flashlips_encoder
    from ..models.visual_editor import load_checkpoint

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)
    device = _device(args.device)
    editor_type = editor_type_of(args.editor)
    if editor_type != "stage1":
        raise SystemExit(f"{args.editor} is a {editor_type!r} editor; the arms change what a Stage 1 editor sees "
                         "around its hole")
    editor = load_checkpoint(args.editor, device=device, load_optimizer=False).model
    encoder = load_flashlips_encoder(args.encoder, device=device, load_optimizer=False).model
    editor_mask = editor_mask_of(editor)
    if editor_mask.region is None:
        raise SystemExit(f"{args.editor} has a landmark mask; the arms are read around a fixed region")
    scorers = Scorers(device, sync_codec_round_trip=not args.no_sync_codecs, face_landmarker=args.face_landmarker)
    clip = load_clip(args.clip, args.audio, with_blendshapes=True)
    shift = len(clip) // 2
    setting = Setting(clip=clip, driver=shifted_driver(clip, shift), shift=shift, other=other_shift(shift),
                      target=alignment.training_target(args.references), region=editor_mask.region,
                      source_video=args.source_video or clip.source_video, out_dir=args.out_dir)
    references = reference_pool(args.references)
    names = blendshape_names(clip.directory)
    jaw_open = clip.blendshapes[:, names.index(alignment.JAW_OPEN)]
    logger.info("Reading the stored crops' openings (FAN, MediaPipe)")
    edited = openings(scorers.fan(clip.frames), scorers.mediapipe.read(clip.frames).points)
    targets = Targets(clip, scorers)
    models = (encoder, editor, editor_type, editor_mask)
    checkpoint = {"editor": str(args.editor), "encoder": str(args.encoder), "editor_mask": editor_mask.describe()}
    failed = []
    for name in args.arms:
        start = time.time()
        logger.info("ARM %s", name)
        try:
            arm = build_arm(name, setting)
            report = run_arm(arm, setting, models, scorers, targets, references, edited, jaw_open, args)
        except Exception:
            failed.append(name)
            text = traceback.format_exc()
            logger.error("Arm %s failed:\n%s", name, text)
            (args.out_dir / f"{name}.error.txt").parent.mkdir(parents=True, exist_ok=True)
            (args.out_dir / f"{name}.error.txt").write_text(text, encoding="utf-8")
            continue
        report["checkpoint"] = checkpoint
        report["seconds"] = time.time() - start
        _write_json(args.out_dir / f"{name}.json", report)
        logger.info("ARM DONE %s in %.0f s. %s", name, report["seconds"], summary_line(report))
    if failed:
        logger.error("Failed arms: %s", failed)
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m flash_lips.scripts.evaluation.leak_arms", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", type=Path, required=True, help="Prepared held-out clip (a character directory)")
    parser.add_argument("--audio", type=Path, help="The clip's source video or audio (default: from its metadata.json)")
    parser.add_argument("--source-video", type=Path,
                        help="The video the clip was prepared from, for the smoothed arm (default: the clip's audio source)")
    parser.add_argument("--editor", type=Path, required=True, help="A fixed-mask Stage 1 visual_editor_*.pt")
    parser.add_argument("--encoder", type=Path, required=True, help="Its lips_encoder_*.pt")
    parser.add_argument("--references", type=Path, required=True,
                        help="The trained character: its reference pool, and its training split for the stable points' target")
    parser.add_argument("--face-landmarker", type=Path,
                        help="MediaPipe's face_landmarker.task (default: MEDIAPIPE_FACE_LANDMARKER_PATH or data/models)")
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="<arm>.json (and videos) go here")
    parser.add_argument("--save-videos", action="store_true", help="Write each arm's output and edited frames as .mkv")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--amp", action="store_true", help="fp16 autocast as in training (the VAE stays fp32)")
    parser.add_argument("--device", help="cuda or cpu (default: cuda when available)")
    parser.add_argument("--no-sync-codecs", action="store_true",
                        help="Score SyncNet on the crops as they are, without the reference's XVID and JPEG steps")
    return parser


if __name__ == "__main__":
    main()
