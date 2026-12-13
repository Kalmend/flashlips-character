"""
EX-25, Step 3: what a larger hole costs, read from the stage1 command's saved renders of one
clip (cli.py's --save-dir: stage1_self.mkv and stage1_cross.mkv) by fixed-mask editors with
holes of different sizes (docs/tickets/experiments/tickets/EX-25-a-larger-hole, How to
measure).

The first render's hole is the base. Every other hole must contain it, and the band it adds
is that hole less the base. Two readings per render:

    image  self-driven: PSNR, SSIM and LPIPS against the clip's frames, in regions:
               crop          the whole crop, as the harness reads it (metrics.image_quality,
                             the stage1 command's self.image)
               base          the base hole
               band_<label>  the band each other hole adds
               kept          outside every hole: the face every editor only passes through
                             its VAE
           Inside a region, PSNR is of the region's mean squared error, and SSIM and LPIPS
           are their per-pixel maps' means (metrics.ssim_maps, Lpips.maps), per frame, then
           averaged over the frames. In a band, a render whose hole covers it generates the
           face there; one whose hole does not passes the frame's own pixels through the
           VAE. SSIM's window (sigma 1.5) reaches a few pixels past a region's edge and
           LPIPS' receptive fields tens of pixels, so a band 16 rows high is read with some
           of its neighbours.
    seam   cross-driven (the stage1 command's driver: the clip half its length later): the
           seam ΔE inside and outside the render's own hole edge, by quartile of how far the
           driver's FAN opening is from the edited frame's (leak_arms.seam_by_disagreement).

A hole comes from a fixed-mask visual editor checkpoint, from a trained character's
directory for the plain union, or from a region file with its record beside it
(compare_videos' load_hole). Which editor made a render is not
recorded beside it: name each render's own editor's hole.

    python -m flash_lips.scripts.evaluation.hole_cost --clip data/characters/obama_bench_test \\
        --audio Obama_test.mp4 --labels fixed raised16 \\
        --renders <A's save-dir> <B's save-dir> \\
        --holes data/characters/obama_bench_train <B>/visual_editor_ema_epoch039.pt \\
        --out hole_cost.json
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..models.editor_mask import EditorMask
from .clip import HeldOutClip, load_clip
from .config import IMAGE_CONFIG
from .leak_arms import seam_by_disagreement
from .media import read_video
from .metrics import Lpips, image_quality, masks_of, mouth_opening, ssim_maps
from .tools.compare_videos.build import load_hole

logger = logging.getLogger(__name__)

SELF_RENDER = "stage1_self.mkv"
CROSS_RENDER = "stage1_cross.mkv"
IMAGE_METRICS = ("psnr", "ssim", "lpips")


def regions_of(labels: Sequence[str], holes: Sequence[np.ndarray]) -> Dict[str, np.ndarray]:
    """The regions the image readings are averaged in, (H, W) bool each: "base" (the first
    hole), "band_<label>" for each other hole, and "kept" (outside every hole).

    Raises:
        ValueError: the holes differ in shape, a hole does not contain the base, or adds
            nothing to it.
    """
    base = np.asarray(holes[0], dtype=bool)
    regions = {"base": base}
    for label, hole in zip(labels[1:], holes[1:]):
        hole = np.asarray(hole, dtype=bool)
        if hole.shape != base.shape:
            raise ValueError(f"The {label} hole is {hole.shape}; the base hole ({labels[0]}) is {base.shape}")
        if (base & ~hole).any():
            raise ValueError(f"The {label} hole does not contain the base hole ({labels[0]}): "
                             f"{int((base & ~hole).sum())} of the base's pixels are outside it")
        band = hole & ~base
        if not band.any():
            raise ValueError(f"The {label} hole adds nothing to the base hole ({labels[0]})")
        regions[f"band_{label}"] = band
    regions["kept"] = ~np.logical_or.reduce([np.asarray(h, dtype=bool) for h in holes])
    return regions


def region_image_quality(output: np.ndarray, target: np.ndarray, lips_masks: np.ndarray,
                         regions: Dict[str, np.ndarray], lpips_fn: Lpips) -> Dict[str, Dict[str, float]]:
    """{"crop": metrics.image_quality, region: {psnr, ssim, lpips}} for each region (the
    module's docstring says how). A frame identical to its target in a region has PSNR inf
    there, which the mean over frames keeps."""
    per_frame: Dict[str, Dict[str, List[np.ndarray]]] = {
        name: {metric: [] for metric in IMAGE_METRICS} for name in regions}
    step = IMAGE_CONFIG.LPIPS_BATCH
    for i in range(0, len(output), step):
        o, t = output[i:i + step], target[i:i + step]
        squared = ((o.astype(np.float64) - t.astype(np.float64)) / 255.0) ** 2
        maps = {"psnr": squared.mean(-1), "ssim": ssim_maps(o, t), "lpips": lpips_fn.maps(o, t)}
        for name, region in regions.items():
            for metric, values in maps.items():
                per_frame[name][metric].append(values[:, region].mean(1))
    report: Dict[str, Dict[str, float]] = {"crop": image_quality(output, target, lips_masks, lpips_fn)}
    for name, metrics in per_frame.items():
        values = {metric: np.concatenate(v) for metric, v in metrics.items()}
        with np.errstate(divide="ignore"):
            values["psnr"] = -10.0 * np.log10(values["psnr"])
        report[name] = {metric: float(v.mean()) for metric, v in values.items()}
    return report


def _render(directory: Path, name: str, frames: int) -> np.ndarray:
    """A saved render's frames.

    Raises:
        FileNotFoundError: the render is missing.
        ValueError: it has another number of frames than the clip.
    """
    path = Path(directory) / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: the stage1 command writes it with --save-dir {directory}")
    video, _ = read_video(path)
    if len(video) != frames:
        raise ValueError(f"{path} has {len(video)} frames; the clip has {frames}. Name the clip it was rendered from")
    return video


def hole_cost(clip: HeldOutClip, labels: Sequence[str], renders: Sequence[Path], holes: Sequence[np.ndarray],
              device: torch.device) -> Dict[str, object]:
    """The report: the regions' sizes, and each render's image and seam readings (the
    module's docstring)."""
    from .landmarks import FanLandmarks

    regions = regions_of(labels, holes)
    shape = clip.frames.shape[1:3]
    shift = len(clip) // 2
    logger.info("Reading the clip's FAN openings")
    opening = mouth_opening(FanLandmarks(device)(clip.frames))
    disagreement = np.abs(np.roll(opening, -shift) - opening)
    lpips_fn = Lpips(device)
    report: Dict[str, object] = {
        "clip": {"directory": str(clip.directory), "frames": len(clip)},
        "driver_shift": shift,
        "regions": {name: {"pixels": int(r.sum()), "share": float(r.mean())} for name, r in regions.items()},
        "renders": {},
    }
    for label, directory, hole in zip(labels, renders, holes):
        logger.info("RENDER %s: %s", label, directory)
        editor_masks, lips_masks = masks_of(clip.landmarks, shape, EditorMask.fixed(hole), clip.crop.face_scale)
        own = _render(directory, SELF_RENDER, len(clip))
        image = region_image_quality(own, clip.frames, lips_masks, regions, lpips_fn)
        cross = _render(directory, CROSS_RENDER, len(clip))
        seam = seam_by_disagreement(cross, clip.frames, clip.landmarks, editor_masks, lips_masks, disagreement)
        report["renders"][label] = {"directory": str(directory), "hole_share": float(np.mean(hole)),
                                    "image": image, "seam": seam}
    return report


def summary_lines(report: Dict[str, object]) -> List[str]:
    """One line per render and region of the image readings, and one of the seam's
    quartiles."""
    lines = []
    for label, entry in report["renders"].items():
        for region, values in entry["image"].items():
            lines.append(f"{label} {region}: " + ", ".join(f"{m} {values[m]:.4f}" for m in IMAGE_METRICS))
        seam = entry["seam"]
        lines.append(f"{label} seam ΔE inside by quartile: "
                     + " / ".join(f"{q['de_inside']:.2f}" for q in seam["quartiles"])
                     + "; outside: " + " / ".join(f"{q['de_outside']:.2f}" for q in seam["quartiles"]))
    return lines


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)
    if not len(args.labels) == len(args.renders) == len(args.holes):
        raise SystemExit(f"Give one render and one hole per label: {len(args.labels)} labels, "
                         f"{len(args.renders)} renders, {len(args.holes)} holes")
    if len(args.labels) < 2:
        raise SystemExit("Give at least two renders: the base and a larger hole")
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip = load_clip(args.clip, args.audio)
    holes = [load_hole(source) for source in args.holes]
    report = hole_cost(clip, args.labels, args.renders, holes, device)
    report["holes"] = {label: str(source) for label, source in zip(args.labels, args.holes)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for line in summary_lines(report):
        logger.info(line)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m flash_lips.scripts.evaluation.hole_cost", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", type=Path, required=True, help="The prepared clip the renders were made from")
    parser.add_argument("--audio", type=Path, help="The clip's source video or audio (default: from its metadata.json)")
    parser.add_argument("--labels", nargs="+", required=True, help="A name per render; the first is the base")
    parser.add_argument("--renders", nargs="+", type=Path, required=True,
                        help="The stage1 command's --save-dir of each render (stage1_self.mkv, stage1_cross.mkv)")
    parser.add_argument("--holes", nargs="+", type=Path, required=True,
                        help="Each render's hole: its editor's checkpoint, the trained character's directory "
                             "for the plain union, or a region file (editor_mask_<name>.npy) with its record beside it")
    parser.add_argument("--out", type=Path, required=True, help="The report (JSON)")
    parser.add_argument("--device", help="cuda or cpu (default: cuda when available)")
    return parser


if __name__ == "__main__":
    main()
