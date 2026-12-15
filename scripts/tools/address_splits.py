"""
Stage 1 splits by whole addresses for a character prepared from many Obama weekly addresses
(one source video per address), and training subsets of its addresses by year.

    split    hold out whole addresses for val and test, the same number from each year,
             drawn from a seed: no frame of an address is on both sides. Frames listed by
             --exclude-frames (the frames whose mouth leaves a borrowed editor-mask region,
             editor_mask_files.borrow_region; a screening pass's rejects) belong to no split.
             Writes train.txt, val.txt and test.txt and split_videos.json beside them (which
             addresses, how they were drawn, what was left out), then selects each video's
             reference pool from the new splits (character_data_pipeline.select_reference_pool)
    subset   write a training split of the addresses of some years: the frames of train.txt
             whose address is dated in them (VisualEditorDataset's train_split,
             training.train_split of train_stage1), recorded in split_videos.json

An address's date comes from the dataset's manifest (tools/obama_dataset.py): a video's file
name is its address_id.

Usage:
    python -m flash_lips.scripts.tools.address_splits split --name <character> \
        --manifest <data>/obama/manifest.json --val-per-year 2 --test-per-year 0 --seed 42 \
        --exclude-frames <character dir>/latents/editor_mask_<name>_outside.txt
    python -m flash_lips.scripts.tools.address_splits subset --name <character> \
        --manifest <data>/obama/manifest.json --years 2009 2011

The Stage 2 splits follow the Stage 1 splits: make them again afterwards
(prepare_character --name <character> --stage2-splits-only).
"""

import argparse
import json
import logging
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data.character_metadata import frame_videos, source_videos
from ..data.config import CONFIG, FILES
from ..data.editor_mask_files import read_frame_list, split_digest, train_split_file, write_frame_list
from ..preprocessing.character_data_pipeline import select_reference_pool, video_split

_ROOT = Path(__file__).parents[2]  # flash_lips/

logger = logging.getLogger(__name__)


def address_dates(manifest: dict) -> Dict[str, date]:
    """address_id -> date of every address of a manifest (tools/obama_dataset.py)."""
    return {a["address_id"]: date.fromisoformat(a["date"]) for a in manifest["addresses"]}


def video_dates(character_dir: Path, dates: Dict[str, date]) -> List[date]:
    """The date of each source video of a character, in frame order: a video's file name is
    its address_id.

    Raises:
        ValueError: a video is not an address of the manifest.
    """
    names = [Path(video.name).stem for video in source_videos(character_dir)]
    unknown = [name for name in names if name not in dates]
    if unknown:
        raise ValueError(f"{len(unknown)} video(s) of {Path(character_dir).name} are not addresses of the manifest "
                         f"(e.g. {unknown[:5]}): a video's file name must be its address_id")
    return [dates[name] for name in names]


def held_out_by_year(years: Sequence[int], val_per_year: int, test_per_year: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """(val, test): the numbers of the videos held out, val_per_year and test_per_year of
    each year, drawn from a seeded permutation of the year's videos, years in ascending
    order. Every year keeps at least one training video: a year with too few videos gives
    fewer, val before test.

    Returns:
        Two (K,) int64 arrays, ascending.
    """
    years = np.asarray(years)
    rng = np.random.default_rng(seed)
    val, test = [], []
    for year in np.unique(years):
        members = np.flatnonzero(years == year)
        order = members[rng.permutation(len(members))]
        n_val = min(val_per_year, len(members) - 1)
        n_test = min(test_per_year, len(members) - 1 - n_val)
        val += order[:n_val].tolist()
        test += order[n_val:n_val + n_test].tolist()
    return np.sort(np.asarray(val, dtype=np.int64)), np.sort(np.asarray(test, dtype=np.int64))


def _record_file(character_dir: Path) -> Path:
    return Path(character_dir) / FILES.STAGE1_DIR / FILES.SPLITS_DIR / FILES.SPLIT_VIDEOS_FILE


def write_address_splits(
    character_dir: Path,
    manifest: dict,
    val_per_year: int,
    test_per_year: int,
    seed: int,
    exclude_files: Sequence[Path] = (),
    manifest_name: str = "",
) -> dict:
    """Write a character's Stage 1 splits by whole addresses (the module's docstring) and
    their record; returns the record. The reference pool is not touched: select it next.

    Raises:
        ValueError: a video is not an address of the manifest; an excluded frame is not one
            of the character's; no training frame is left.
        FileNotFoundError: an exclusion file or metadata.json is missing.
    """
    character_dir = Path(character_dir)
    videos = source_videos(character_dir)
    names = [Path(v.name).stem for v in videos]
    years = [d.year for d in video_dates(character_dir, address_dates(manifest))]
    n_frames = sum(v.n_frames for v in videos)
    excluded = {}
    for path in exclude_files:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Frames to exclude not found: {path}")
        frames = read_frame_list(path)
        beyond = frames[(frames < 0) | (frames >= n_frames)]
        if len(beyond):
            raise ValueError(f"{path} lists frames the character does not have (e.g. {beyond[:5].tolist()})")
        excluded[str(path)] = frames
    all_excluded = np.unique(np.concatenate([np.zeros(0, dtype=np.int64)] + list(excluded.values())))

    val_videos, test_videos = held_out_by_year(years, val_per_year, test_per_year, seed)
    train, val, test = video_split([v.n_frames for v in videos], val_videos, test_videos, all_excluded)
    splits_dir = character_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, frames in ((FILES.TRAIN_SPLIT, train), (FILES.VAL_SPLIT, val), (FILES.TEST_SPLIT, test)):
        write_frame_list(splits_dir / name, frames)

    role = np.full(len(videos), "train", dtype=object)
    role[val_videos], role[test_videos] = "val", "test"
    by_year = {}
    for year, r in zip(years, role):
        counts = by_year.setdefault(str(year), {"train": 0, "val": 0, "test": 0})
        counts[r] += 1
    record = {
        "split": "whole videos (tools/address_splits.py)",
        "manifest": manifest_name,
        "seed": seed,
        "val_per_year": val_per_year,
        "test_per_year": test_per_year,
        "val": [names[i] for i in val_videos],
        "test": [names[i] for i in test_videos],
        "videos_by_year": by_year,
        "frames": {"train": len(train), "val": len(val), "test": len(test), "excluded": len(all_excluded)},
        "excluded_frames": {path: len(frames) for path, frames in excluded.items()},
        "train_split_sha256": split_digest(splits_dir / FILES.TRAIN_SPLIT),
        "subsets": {},
    }
    _record_file(character_dir).write_text(json.dumps(record, indent=2))
    return record


def write_year_subset(
    character_dir: Path,
    manifest: dict,
    first_year: int,
    last_year: int,
    file_name: Optional[str] = None,
) -> Tuple[Path, np.ndarray]:
    """Write the training subset of the addresses dated from first_year to last_year: the
    frames of train.txt whose video is one of them, in train.txt's order, to file_name
    (default train_<first>_<last>.txt) beside the splits, and record it in
    split_videos.json. Returns (its path, its frames).

    Raises:
        FileNotFoundError: no train.txt or no split_videos.json (write the splits first).
        ValueError: the file name is train.txt's, val.txt's or test.txt's; a video is not an
            address of the manifest; train.txt is not the one the record was written with;
            no training frame is of those years.
    """
    character_dir = Path(character_dir)
    file_name = file_name or f"train_{first_year}_{last_year}.txt"
    if file_name in (FILES.TRAIN_SPLIT, FILES.VAL_SPLIT, FILES.TEST_SPLIT):
        raise ValueError(f"A subset is written beside the splits, not over {file_name}")
    record_file = _record_file(character_dir)
    full_split = train_split_file(character_dir)
    for path in (full_split, record_file):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: write the splits first (address_splits split)")
    record = json.loads(record_file.read_text())
    if record.get("train_split_sha256") != split_digest(full_split):
        raise ValueError(f"{full_split} is not the training split {record_file.name} records: write the splits again")
    years = np.array([d.year for d in video_dates(character_dir, address_dates(manifest))])
    train = read_frame_list(full_split)
    videos = frame_videos(character_dir)
    chosen = (years >= first_year) & (years <= last_year)
    subset = train[chosen[videos[train]]]
    if not len(subset):
        raise ValueError(f"No training frame is of an address dated {first_year}-{last_year}")
    path = train_split_file(character_dir, file_name)
    write_frame_list(path, subset)
    names = [Path(v.name).stem for v in source_videos(character_dir)]
    in_subset = sorted({names[v] for v in np.unique(videos[subset])})
    record["subsets"][file_name] = {
        "years": [first_year, last_year],
        "videos": len(in_subset),
        "frames": len(subset),
        "addresses": in_subset,
        "sha256": split_digest(path),
    }
    record_file.write_text(json.dumps(record, indent=2))
    return path, subset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("split", "subset"):
        sub = commands.add_parser(command)
        sub.add_argument("--name", required=True, help="Character name (data/characters/<name>)")
        sub.add_argument("--data-root", type=Path, default=_ROOT / "data/characters",
                         help="Root directory for character data")
        sub.add_argument("--manifest", type=Path, required=True,
                         help="The addresses' manifest.json (tools/obama_dataset.py): each address's date")
    split = commands.choices["split"]
    split.add_argument("--val-per-year", type=int, required=True, help="Addresses of each year held out for val")
    split.add_argument("--test-per-year", type=int, required=True, help="Addresses of each year held out for test")
    split.add_argument("--seed", type=int, default=CONFIG.DEFAULT_RANDOM_SEED,
                       help=f"Seed of the draw (default: {CONFIG.DEFAULT_RANDOM_SEED})")
    split.add_argument("--exclude-frames", type=Path, nargs="*", default=[],
                       help="Files of frame numbers, one per line, left out of every split")
    split.add_argument("--n-references", type=int, default=CONFIG.DEFAULT_N_REFERENCES,
                       help=f"Reference frames selected of each video (default: {CONFIG.DEFAULT_N_REFERENCES})")
    split.add_argument("--reference-method", default=CONFIG.DEFAULT_REFERENCE_METHOD,
                       choices=["kmeans", "furthest_point", "stratified", "random"],
                       help=f"Reference selection method (default: {CONFIG.DEFAULT_REFERENCE_METHOD})")
    subset = commands.choices["subset"]
    subset.add_argument("--years", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"),
                        help="The addresses dated in these years, both included")
    subset.add_argument("--out", help="The subset's file name beside the splits (default: train_<first>_<last>.txt)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    character_dir = args.data_root / args.name
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.command == "split":
        record = write_address_splits(character_dir, manifest, args.val_per_year, args.test_per_year, args.seed,
                                      args.exclude_frames, manifest_name=str(args.manifest))
        print(json.dumps({key: record[key] for key in ("frames", "excluded_frames", "videos_by_year")}, indent=2))
        print(f"Val addresses: {', '.join(record['val'])}")
        print(f"Test addresses: {', '.join(record['test']) or '(none)'}")
        refs = select_reference_pool(character_dir, args.n_references, args.reference_method)
        print(f"Reference pool: {len(refs)} frames")
        print(f"Next: python -m flash_lips.scripts.preprocessing.prepare_character --name {args.name} "
              f"--output-dir {args.data_root} --stage2-splits-only")
    else:
        path, frames = write_year_subset(character_dir, manifest, args.years[0], args.years[1], args.out)
        entry = json.loads(_record_file(character_dir).read_text())["subsets"][path.name]
        print(f"{path}: {len(frames)} frames of {entry['videos']} addresses dated {args.years[0]}-{args.years[1]}")


if __name__ == "__main__":
    main()
