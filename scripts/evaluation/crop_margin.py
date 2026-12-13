"""
Does the jaw leave the aligned crop? For a character directory: the share of frames whose
jaw points lie below a row of the crop (the audit's 250 of 256: JAW_ROWS_ABOVE_EDGE above
the bottom edge, in a crop of any size) or past its bottom edge,
the rows of the lowest jaw and lip points, and the widest-open frames
(docs/tickets/experiments/tickets/EX-09-can-the-editor-open-the-mouth-wider).

The jaw points are the chin points the mouth mask is drawn from (data/config.py:
BOTTOM_CHIN_INDEX, CHIN_LANDMARKS_START to _END and RIGHT_FACE_START to _END of
InsightFace's 106): the bottom of the chin and the lower jaw on both sides. The lip points
are the mouth's 20 (MOUTH_ALL_START to _END). InsightFace places points past the crop's
edge where the face goes on, so a row at or past the crop's size is a point outside the
crop. The opening is the inner-lip gap, the row of the lower lip's inner centre
(LOWER_LIP_CENTER_IDX) minus the upper lip's (UPPER_LIP_CENTER_IDX), in crop pixels.

    python -m flash_lips.scripts.evaluation.crop_margin data/characters/obama_bench_train \\
        data/characters/obama_bench_test data/characters/obama_bench_select --out <dir>/crop_margin.json
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
from PIL import Image

from ..data.config import CONFIG as PIPELINE_CONFIG
from ..data.config import FILES
from .config import CROP_MARGIN_CONFIG as CFG

JAW_POINTS = (
    PIPELINE_CONFIG.BOTTOM_CHIN_INDEX,
    *range(PIPELINE_CONFIG.CHIN_LANDMARKS_START, PIPELINE_CONFIG.CHIN_LANDMARKS_END),
    *range(PIPELINE_CONFIG.RIGHT_FACE_START, PIPELINE_CONFIG.RIGHT_FACE_END),
)
LIP_POINTS = tuple(range(PIPELINE_CONFIG.MOUTH_ALL_START, PIPELINE_CONFIG.MOUTH_ALL_END))


def lowest_row(landmarks: np.ndarray, points: Sequence[int]) -> np.ndarray:
    """(T,) the largest row (the lowest point in the image) of the points in each frame of
    (T, 106, 2) landmarks."""
    return np.asarray(landmarks)[:, list(points), 1].max(1)


def inner_lip_gap(landmarks: np.ndarray) -> np.ndarray:
    """(T,) the inner-lip gap in pixels: the lower lip's inner centre's row minus the upper
    lip's."""
    landmarks = np.asarray(landmarks)
    return (landmarks[:, PIPELINE_CONFIG.LOWER_LIP_CENTER_IDX, 1]
            - landmarks[:, PIPELINE_CONFIG.UPPER_LIP_CENTER_IDX, 1])


def _percentiles(values: np.ndarray) -> Dict[str, float]:
    return {f"p{p:g}": float(np.percentile(values, p)) for p in CFG.PERCENTILES}


def _shares(jaw: np.ndarray, lips: np.ndarray, row: float, crop_size: int) -> Dict[str, object]:
    return {
        "jaw_below_row": float((jaw > row).mean()),
        "jaw_outside_crop": float((jaw >= crop_size).mean()),
        "lips_below_row": float((lips > row).mean()),
        "lips_outside_crop": float((lips >= crop_size).mean()),
        "jaw_lowest_row": _percentiles(jaw),
        "lips_lowest_row": _percentiles(lips),
    }


def jaw_row(crop_size: int) -> float:
    """The default row of crop_margin: JAW_ROWS_ABOVE_EDGE above the crop's bottom edge."""
    return crop_size - CFG.JAW_ROWS_ABOVE_EDGE


def crop_margin(landmarks: np.ndarray, crop_size: int, row: Optional[float] = None, widest: int = CFG.WIDEST_FRAMES,
                wide_fraction: float = CFG.WIDE_FRACTION, frames: Optional[Sequence[int]] = None) -> Dict[str, object]:
    """The jaw and lips against the bottom of the crop, over all frames and over the
    wide-open ones.

    Args:
        landmarks: (T, 106, 2) InsightFace landmarks in crop pixels.
        crop_size: the crop's height in pixels.
        row: a point is below the row when its row is larger; None: jaw_row(crop_size).
        widest: the number of widest-open frames listed one by one.
        wide_fraction: the wide-open frames read as a group: this top fraction by gap.
        frames: (T,) the frames' numbers, as listed; default 0 to T - 1.

    Returns:
        frames, crop_size, row; jaw_below_row, jaw_outside_crop, lips_below_row and
        lips_outside_crop (shares of frames with any such point) and the percentiles of
        the lowest jaw and lip rows (jaw_lowest_row, lips_lowest_row); gap_jaw_corr, the
        correlation of the inner-lip gap with the lowest jaw row (None when either is
        constant); "wide", the same shares and percentiles over the wide-open frames with
        their count and smallest gap; "widest", the widest-open frames (frame, gap, lowest
        jaw and lip rows), widest first.

    Raises:
        ValueError: no frames, landmarks not (T, 106, 2) or frames of another length,
            widest or wide_fraction out of range.
    """
    landmarks = np.asarray(landmarks, dtype=np.float64)
    if landmarks.ndim != 3 or landmarks.shape[1:] != (PIPELINE_CONFIG.N_LANDMARKS, 2) or len(landmarks) == 0:
        raise ValueError(f"Expected (T, {PIPELINE_CONFIG.N_LANDMARKS}, 2) landmarks of at least one frame, "
                         f"got {landmarks.shape}")
    numbers = np.arange(len(landmarks)) if frames is None else np.asarray(frames)
    if len(numbers) != len(landmarks):
        raise ValueError(f"{len(numbers)} frame numbers for {len(landmarks)} frames of landmarks")
    if widest < 0 or not 0 < wide_fraction <= 1:
        raise ValueError(f"widest must be at least 0 and wide_fraction in (0, 1], got {widest} and {wide_fraction}")
    row = jaw_row(crop_size) if row is None else row
    jaw, lips, gap = lowest_row(landmarks, JAW_POINTS), lowest_row(landmarks, LIP_POINTS), inner_lip_gap(landmarks)
    order = np.argsort(-gap, kind="stable")
    wide = order[:max(1, int(round(wide_fraction * len(gap))))]
    corr = float(np.corrcoef(gap, jaw)[0, 1]) if np.ptp(gap) > 0 and np.ptp(jaw) > 0 else None
    out: Dict[str, object] = {"frames": int(len(landmarks)), "crop_size": int(crop_size), "row": float(row)}
    out.update(_shares(jaw, lips, row, crop_size))
    out["gap_jaw_corr"] = corr
    out["wide"] = {"fraction": float(wide_fraction), "frames": int(len(wide)), "min_gap": float(gap[wide].min()),
                   **_shares(jaw[wide], lips[wide], row, crop_size)}
    out["widest"] = [{"frame": int(numbers[t]), "gap": float(gap[t]), "jaw_lowest_row": float(jaw[t]),
                      "lips_lowest_row": float(lips[t])} for t in order[:widest]]
    return out


def character_margin(directory: Path, row: Optional[float] = None, widest: int = CFG.WIDEST_FRAMES,
                     wide_fraction: float = CFG.WIDE_FRACTION) -> Dict[str, object]:
    """crop_margin of a character directory's frames (those in frames/, as the clip loader
    keeps them), the crop's height read off its first frame, with the directory.

    Raises:
        FileNotFoundError: no landmarks or no frames.
        ValueError: frames beyond the landmarks' rows; crop_margin's errors.
    """
    directory = Path(directory)
    path = directory / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Landmarks not found: {path}. Prepare the character first.")
    stems = np.array(sorted(int(p.stem) for p in (directory / FILES.FRAMES_DIR).glob("*.png")))
    if len(stems) == 0:
        raise FileNotFoundError(f"No frames in {directory / FILES.FRAMES_DIR}")
    landmarks = np.load(path)
    if stems[-1] >= len(landmarks):
        raise ValueError(f"{directory}: frames up to {stems[-1]} but {len(landmarks)} landmark rows. Run: python -m "
                         f"flash_lips.scripts.tools.sync_character_data --name {directory.name}")
    with Image.open(directory / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(stems[0])) as first:
        crop_size = first.size[1]
    return {"directory": str(directory), **crop_margin(landmarks[stems], crop_size, row, widest, wide_fraction, stems)}


def summary(margin: Dict[str, object]) -> str:
    """A few lines of a character's crop_margin."""
    row, size = margin["row"], margin["crop_size"]
    jaw, lips, wide = margin["jaw_lowest_row"], margin["lips_lowest_row"], margin["wide"]
    corr = "n/a" if margin["gap_jaw_corr"] is None else f"{margin['gap_jaw_corr']:.2f}"
    lines = [
        f"{margin['directory']}: {margin['frames']} frames, crop {size} px",
        f"  jaw below row {row:g}: {margin['jaw_below_row']:.1%}; outside the crop: {margin['jaw_outside_crop']:.1%}; "
        f"lowest jaw row p5/p50/p95/max {jaw['p5']:.1f}/{jaw['p50']:.1f}/{jaw['p95']:.1f}/{jaw['p100']:.1f}",
        f"  lips below row {row:g}: {margin['lips_below_row']:.1%}; outside the crop: {margin['lips_outside_crop']:.1%}; "
        f"lowest lip row p50/p95/max {lips['p50']:.1f}/{lips['p95']:.1f}/{lips['p100']:.1f}",
        f"  r(inner-lip gap, lowest jaw row) {corr}",
        f"  the widest-open {wide['fraction']:.0%} ({wide['frames']} frames, gap >= {wide['min_gap']:.1f} px): "
        f"jaw below row {wide['jaw_below_row']:.1%}, outside {wide['jaw_outside_crop']:.1%}; lowest jaw row p50 "
        f"{wide['jaw_lowest_row']['p50']:.1f}; lowest lip row p50/max {wide['lips_lowest_row']['p50']:.1f}/"
        f"{wide['lips_lowest_row']['p100']:.1f}",
        "  widest frames (frame: gap, lowest jaw row, lowest lip row): " + "; ".join(
            f"{w['frame']}: {w['gap']:.1f}, {w['jaw_lowest_row']:.1f}, {w['lips_lowest_row']:.1f}"
            for w in margin["widest"]),
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m flash_lips.scripts.evaluation.crop_margin",
        description="The jaw and lips against the bottom of the aligned crop, per character directory.",
    )
    parser.add_argument("characters", type=Path, nargs="+", help="Character directories (prepared)")
    parser.add_argument("--row", type=float, default=None,
                        help=f"A point below this row counts (default: {CFG.JAW_ROWS_ABOVE_EDGE:g} rows above the "
                             "crop's bottom edge, the audit's 250 of 256)")
    parser.add_argument("--widest", type=int, default=CFG.WIDEST_FRAMES,
                        help="Widest-open frames listed (default: %(default)s)")
    parser.add_argument("--wide-fraction", type=float, default=CFG.WIDE_FRACTION,
                        help="The wide-open frames read as a group, top fraction by gap (default: %(default)s)")
    parser.add_argument("--out", type=Path, help="Also write the readings here as JSON")
    return parser


def main(argv=None) -> None:
    """crop_margin of each character directory, printed, and written as JSON with --out."""
    args = build_parser().parse_args(argv)
    margins = [character_margin(d, args.row, args.widest, args.wide_fraction) for d in args.characters]
    for margin in margins:
        print(summary(margin))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"characters": margins}, indent=2), encoding="utf-8")
        print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
