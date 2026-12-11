"""
EX-25: the parts of the face a fixed-mask editor sees around its hole, the larger holes that
would hide them, a part of the edited frame swapped for another moment's (Step 2), and a
linear probe of how much of the opening each part shows (Step 1)
(docs/tickets/experiments/tickets/EX-25-a-larger-hole).

The parts of the visible face, made from the fixed region (models/editor_mask.py) with
LEAK_CONFIG's sizes:
    beside   the region's bounding rectangle less the region: the cheeks and folds beside
             the mouth, the face's edge
    above    the ABOVE_PX rows above the rectangle, over its columns: the nose's base and tip
    rest     the visible face less those two: eyes, brows, forehead, ears, background
    visible  everything outside the region: the editor's whole view of the edited frame

The larger holes (the ticket's arms):
    grown_<r>         the region dilated by a disc of radius r (arm A: 8)
    raised_<h>        each column's top edge raised by h rows (arm B: 16)
    rectangle         the region's bounding rectangle (arm C)
    rectangle_raised  the rectangle raised by ABOVE_PX rows (arm D)

The probe reads jawOpen (and the 106-point lip gap) from the grey crop at PROBE_SIZE pixels
with everything outside one part zeroed: a ridge regression fitted on the trained
character's training split, its penalty chosen on its validation split, scored (R²) on a
held-out clip. It also reads them from EX-24's alignment parameters
(alignment.realignment), so that the two suspects are read on one scale.

    python -m flash_lips.scripts.evaluation.face_parts probe --train data/characters/obama_bench_train \\
        --clip data/characters/obama_bench_test --out <dir>/probe.json
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from ..data.config import FILES
from ..training.mask_generator import fixed_region
from .alignment import SavedFrames, parameter_matrix, realignment, saved_frames, split_stems, training_target
from .config import LEAK_CONFIG
from .perturbations import feather_weight

logger = logging.getLogger(__name__)

PARTS = ("beside", "above", "rest", "visible")
# The ticket's arms among the larger holes
ARMS = {"A": f"grown_{LEAK_CONFIG.ARM_GROW_PX}", "B": f"raised_{LEAK_CONFIG.ARM_RAISE_PX}",
        "C": "rectangle", "D": "rectangle_raised"}


# --------------------------------------------------------------------------- regions

def _check(region: np.ndarray) -> np.ndarray:
    region = np.asarray(region, dtype=bool)
    if region.ndim != 2 or not region.any():
        raise ValueError(f"A region is a non-empty (H, W) mask, got shape {region.shape}")
    return region


def rectangle_bounds(region: np.ndarray) -> Tuple[int, int, int, int]:
    """(top, bottom, left, right), inclusive: the region's bounding rectangle."""
    rows, cols = np.nonzero(_check(region))
    return int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())


def bounding_rectangle(region: np.ndarray, raise_px: int = 0) -> np.ndarray:
    """(H, W) bool: the region's bounding rectangle, its top raised by raise_px rows."""
    top, bottom, left, right = rectangle_bounds(region)
    out = np.zeros(region.shape, dtype=bool)
    out[max(top - raise_px, 0):bottom + 1, left:right + 1] = True
    return out


def grown(region: np.ndarray, radius: int) -> np.ndarray:
    """(H, W) bool: the region dilated by a disc of the radius."""
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(_check(region).astype(np.uint8), disc).astype(bool)


def raised(region: np.ndarray, height: int) -> np.ndarray:
    """(H, W) bool: the region with each of its columns' top edge raised by `height` rows."""
    region = _check(region)
    out = region.copy()
    for col in np.nonzero(region.any(0))[0]:
        top = int(np.argmax(region[:, col]))
        out[max(top - height, 0):top, col] = True
    return out


def visible_parts(region: np.ndarray, above_px: int = LEAK_CONFIG.ABOVE_PX) -> Dict[str, np.ndarray]:
    """{part: (H, W) bool} of PARTS: the visible face around a fixed region, cut in parts."""
    region = _check(region)
    rectangle = bounding_rectangle(region)
    beside = rectangle & ~region
    above = bounding_rectangle(region, above_px) & ~rectangle
    visible = ~region
    return {"beside": beside, "above": above, "rest": visible & ~beside & ~above, "visible": visible}


def larger_holes(region: np.ndarray) -> Dict[str, np.ndarray]:
    """{name: (H, W) bool} of the larger holes made from a fixed region (the module's
    docstring names them)."""
    region = _check(region)
    holes = {f"grown_{r}": grown(region, r) for r in sorted({*LEAK_CONFIG.GROW_PX, LEAK_CONFIG.ARM_GROW_PX})}
    holes.update({f"raised_{h}": raised(region, h) for h in sorted({*LEAK_CONFIG.RAISE_PX, LEAK_CONFIG.ARM_RAISE_PX})})
    holes["rectangle"] = bounding_rectangle(region)
    holes["rectangle_raised"] = bounding_rectangle(region, LEAK_CONFIG.ABOVE_PX)
    return holes


def describe(mask: np.ndarray) -> Dict[str, object]:
    """A mask's share of the crop (percent) and its bounding rows and columns."""
    top, bottom, left, right = rectangle_bounds(mask)
    return {"percent": float(100.0 * mask.mean()), "rows": [top, bottom], "columns": [left, right]}


# --------------------------------------------------------------------------- Step 2: the swap

def swap(frames: np.ndarray, other: np.ndarray, part: np.ndarray, region: np.ndarray,
         feather_px: int = LEAK_CONFIG.SWAP_FEATHER_PX) -> np.ndarray:
    """(T, H, W, 3) uint8: each frame with `part` taken from the same frame of `other`,
    blended in over feather_px pixels inside the part's edge where it meets the rest of the
    visible face. Where the part meets the region (the hole, zeroed before the editor sees
    the frame) it is not blended, and the region keeps the frame's own pixels.

    Raises:
        ValueError: the frames and other differ in shape, or the part overlaps the region.
    """
    if frames.shape != other.shape:
        raise ValueError(f"The frames {frames.shape} and the other moment's {other.shape} differ")
    part, region = np.asarray(part, dtype=bool), np.asarray(region, dtype=bool)
    if (part & region).any():
        raise ValueError("A swapped part overlaps the hole: the parts are of the visible face")
    weight = (feather_weight((part | region).astype(np.float32), feather_px) * part)[None, ..., None]
    mixed = weight * other.astype(np.float32) + (1.0 - weight) * frames.astype(np.float32)
    return np.clip(np.round(mixed), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- Step 1: the probe

def grey_crops(directory: Path, stems: Sequence[int], size: int = LEAK_CONFIG.PROBE_SIZE) -> np.ndarray:
    """(T, size, size) float32 grey crops (0-255), shrunk by area averaging."""
    out = np.empty((len(stems), size, size), dtype=np.float32)
    for i, stem in enumerate(stems):
        with Image.open(Path(directory) / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(int(stem))) as image:
            grey = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
        out[i] = cv2.resize(grey.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    return out


def small_mask(mask: np.ndarray, size: int = LEAK_CONFIG.PROBE_SIZE) -> np.ndarray:
    """(size, size) bool: the pixels of the shrunk crop at least half inside the mask."""
    return cv2.resize(np.asarray(mask, dtype=np.float32), (size, size), interpolation=cv2.INTER_AREA) >= 0.5


def ridge_path(x: np.ndarray, y: np.ndarray, alphas: Sequence[float]) -> np.ndarray:
    """(len(alphas), p, k) ridge weights of (n, p) features on (n, k) targets, both
    centred, for each penalty: (XᵀX + αI)⁻¹ Xᵀy through one eigendecomposition of XᵀX."""
    eigenvalues, eigenvectors = np.linalg.eigh(x.T @ x)
    projected = eigenvectors.T @ (x.T @ y)
    return np.stack([eigenvectors @ (projected / (eigenvalues + a)[:, None]) for a in alphas])


def r2(y: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """(k,) R² of each column: 1 - SSE / SST, SST about the column's own mean."""
    return 1.0 - ((y - prediction) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def probe(train: Tuple[np.ndarray, np.ndarray], val: Tuple[np.ndarray, np.ndarray],
          test: Tuple[np.ndarray, np.ndarray], alphas: Sequence[float] = LEAK_CONFIG.PROBE_ALPHAS) -> Dict[str, object]:
    """A ridge regression of targets on features: standardised on the training frames
    (constant features left out), the penalty the one whose mean R² over the targets is
    highest on the validation frames, scored on the test frames.

    Args:
        train, val, test: ((n, p) features, (n, k) targets) each.

    Returns:
        features (kept), alpha, val_r2 and test_r2 ((k,) lists).

    Raises:
        ValueError: no feature varies over the training frames.
    """
    x, y = train
    mean, sd = x.mean(0), x.std(0)
    keep = sd > 0
    if not keep.any():
        raise ValueError("No feature varies over the training frames")

    def standardise(features):
        return ((features[:, keep] - mean[keep]) / sd[keep]).astype(np.float64)

    y_mean = y.mean(0)
    weights = ridge_path(standardise(x), y - y_mean, alphas)
    val_x, test_x = standardise(val[0]), standardise(test[0])
    val_scores = np.stack([r2(val[1], val_x @ w + y_mean) for w in weights])
    best = int(np.argmax(val_scores.mean(1)))
    return {"features": int(keep.sum()), "alpha": float(alphas[best]),
            "val_r2": val_scores[best].tolist(), "test_r2": r2(test[1], test_x @ weights[best] + y_mean).tolist()}


def probe_report(train_dir: Path, clip_dir: Path, region: Optional[np.ndarray] = None,
                 size: int = LEAK_CONFIG.PROBE_SIZE) -> Dict[str, object]:
    """EX-25's Step 1: the probe of each visible part, of what each larger hole leaves
    visible, and of EX-24's alignment parameters (all four, and the scale alone), with
    targets jawOpen and the lip gap (alignment.lip_gap).

    Args:
        region: the fixed region (default: fixed_region of the training split's landmarks).

    Returns:
        region (its share and bounds); inputs: {name: share of the crop, the probe's
        numbers}; for the larger holes also the share they add to the region, the test R²
        of jawOpen they take away from what the region leaves visible, and that per point
        of crop added.
    """
    train_stems = split_stems(train_dir, "train")
    frames = {"train": saved_frames(train_dir, train_stems), "val": saved_frames(train_dir, split_stems(train_dir, "val")),
              "test": saved_frames(clip_dir)}
    if region is None:
        all_landmarks = np.load(Path(train_dir) / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE)
        region = fixed_region(all_landmarks, train_stems, (frames["train"].crop_size,) * 2)
    logger.info("Reading the crops at %d px", size)
    grey = {name: grey_crops(f.directory, f.stems, size).reshape(len(f.stems), -1) for name, f in frames.items()}
    targets = {name: np.stack([f.jaw_open, f.lip_gap], 1) for name, f in frames.items()}

    def run(features: Dict[str, np.ndarray]) -> Dict[str, object]:
        return probe(*((features[s], targets[s]) for s in ("train", "val", "test")))

    inputs: Dict[str, Dict[str, object]] = {}
    masks = dict(visible_parts(region))
    masks.update({f"visible_under_{name}": ~hole for name, hole in larger_holes(region).items()})
    for name, mask in masks.items():
        keep = small_mask(mask, size).reshape(-1)
        logger.info("Probe: %s (%d pixels)", name, int(keep.sum()))
        inputs[name] = {"percent": float(100.0 * mask.mean()), **run({s: g[:, keep] for s, g in grey.items()})}
    target = training_target(train_dir)
    params = {s: parameter_matrix(realignment(f.landmarks, target), f.crop_size) for s, f in frames.items()}
    inputs["alignment_parameters"] = run(params)
    inputs["alignment_scale"] = run({s: p[:, :1] for s, p in params.items()})
    visible_r2 = inputs["visible"]["test_r2"][0]
    for name, hole in larger_holes(region).items():
        entry = inputs[f"visible_under_{name}"]
        entry["added_percent"] = float(100.0 * (hole.mean() - region.mean()))
        entry["r2_taken"] = float(visible_r2 - entry["test_r2"][0])
        entry["r2_taken_per_point"] = entry["r2_taken"] / entry["added_percent"]
    return {"targets": ["jaw_open", "lip_gap"], "size": size,
            "frames": {s: int(len(f.stems)) for s, f in frames.items()},
            "region": describe(region),
            "holes": {name: describe(hole) for name, hole in larger_holes(region).items()},
            "arms": ARMS, "inputs": inputs}


# --------------------------------------------------------------------------- command line

def cmd_probe(args) -> None:
    report = probe_report(args.train, args.clip)
    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m flash_lips.scripts.evaluation.face_parts", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe", help="Step 1: how much of the opening each part of the visible face shows")
    p.add_argument("--train", type=Path, required=True, help="The trained character (training and validation splits)")
    p.add_argument("--clip", type=Path, required=True, help="The held-out clip scored")
    p.add_argument("--out", type=Path, help="Write the JSON report here")
    p.set_defaults(run=cmd_probe)
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
