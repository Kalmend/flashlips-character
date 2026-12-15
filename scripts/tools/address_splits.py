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
    rejects  list the frames a screening pass (obama_dataset screen) did not find clean: every
             frame outside its clean stretches (a cut or fade, no face, a second large face,
             a small face, the head turned too far), as a file for split's --exclude-frames.
             With --identity-dir (obama_dataset identity), also every clean stretch whose
             faces are not the speaker's: its median similarity to the speaker's reference
             embedding is below --min-similarity (video_identity.MIN_SIMILARITY)

An address's date comes from the dataset's manifest (tools/obama_dataset.py): a video's file
name is its address_id.

Usage:
    python -m flash_lips.scripts.tools.address_splits split --name <character> \
        --manifest <data>/obama/manifest.json --val-per-year 2 --test-per-year 0 --seed 42 \
        --exclude-frames <character dir>/latents/editor_mask_<name>_outside.txt
    python -m flash_lips.scripts.tools.address_splits subset --name <character> \
        --manifest <data>/obama/manifest.json --years 2009 2011
    python -m flash_lips.scripts.tools.address_splits rejects --name <character> \
        --screen-dir <the screen job's output>/screen --out <character dir>/screen_rejects.txt \
        --identity-dir <the identity job's output>/identity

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
from .video_identity import MIN_SIMILARITY, low_stretches, read_identity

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

    The addresses held out are drawn among those with a frame left after the exclusions: an
    address whose every frame is excluded (another speaker throughout) belongs to no split,
    and the record lists it under videos_without_frames.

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

    excluded_per_video = np.bincount(frame_videos(character_dir)[all_excluded], minlength=len(videos))
    with_frames = np.flatnonzero(np.array([v.n_frames for v in videos]) > excluded_per_video)
    val_drawn, test_drawn = held_out_by_year(np.asarray(years)[with_frames], val_per_year, test_per_year, seed)
    val_videos, test_videos = with_frames[val_drawn], with_frames[test_drawn]
    train, val, test = video_split([v.n_frames for v in videos], val_videos, test_videos, all_excluded)
    splits_dir = character_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, frames in ((FILES.TRAIN_SPLIT, train), (FILES.VAL_SPLIT, val), (FILES.TEST_SPLIT, test)):
        write_frame_list(splits_dir / name, frames)

    role = np.full(len(videos), "none", dtype=object)
    role[with_frames] = "train"
    role[val_videos], role[test_videos] = "val", "test"
    by_year = {}
    for year, r in zip(years, role):
        counts = by_year.setdefault(str(year), {"train": 0, "val": 0, "test": 0, "none": 0})
        counts[r] += 1
    record = {
        "split": "whole videos (tools/address_splits.py)",
        "manifest": manifest_name,
        "seed": seed,
        "val_per_year": val_per_year,
        "test_per_year": test_per_year,
        "val": [names[i] for i in val_videos],
        "test": [names[i] for i in test_videos],
        "videos_without_frames": [names[i] for i in np.flatnonzero(role == "none")],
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


def screen_rejects(character_dir: Path, screen_dir: Path, identity_dir: Optional[Path] = None,
                   min_similarity: float = MIN_SIMILARITY) -> Tuple[np.ndarray, Dict[str, Dict[str, int]]]:
    """The character's frames that no clean stretch of the screen holds, and per video its
    frames and how many of them are rejected.

    Each video's screen record is <screen_dir>/<video file stem>.json (obama_dataset screen).
    Its stretches are [start, end) frames of the screened copy; a character frame is matched
    to them by its source index (landmarks/source_indices.npy) less its video's
    source_index_offset, its frame number in that copy.

    With identity_dir, each video's identity record there (obama_dataset identity) is read
    too, and every clean stretch whose median similarity to the speaker is below
    min_similarity is rejected whole. A video's counts then say how many of its frames are
    rejected for identity alone ("identity": frames the screen kept) and in how many
    stretches ("identity_stretches").

    Raises:
        FileNotFoundError: a video has no screen record, or no identity record when
            identity_dir is given, or the character no source indices.
        ValueError: a record is another video's, or a frame's source index lies beyond the
            screened copy's frames (the record was made from another copy), or an identity
            record's stretches are not its screen record's.
    """
    character_dir, screen_dir = Path(character_dir), Path(screen_dir)
    indices_path = character_dir / FILES.LANDMARKS_DIR / FILES.SOURCE_INDICES_FILE
    if not indices_path.exists():
        raise FileNotFoundError(f"Source indices not found: {indices_path}. Prepare the character first.")
    source_indices = np.load(indices_path).astype(np.int64)
    rejected = []
    counts = {}
    for video in source_videos(character_dir):
        stem = Path(video.name).stem
        record_path = screen_dir / f"{stem}.json"
        if not record_path.exists():
            raise FileNotFoundError(f"No screen record for {stem}: {record_path}. "
                                    f"Run: python -m flash_lips.scripts.tools.obama_dataset screen --ids {stem}")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record["name"] != stem:
            raise ValueError(f"{record_path} is the screen record of {record['name']}, not of {stem}")
        local = source_indices[video.first_frame:video.first_frame + video.n_frames] - video.source_index_offset
        if local.min() < 0 or local.max() >= record["frames"]:
            raise ValueError(f"{stem}: its frames come from source frames {local.min()}-{local.max()}, "
                             f"but the screened copy has {record['frames']} frames")
        clean = np.zeros(record["frames"], dtype=bool)
        for stretch in record["stretches"]:
            clean[stretch["start"]:stretch["end"]] = True
        screen_clean = clean[local]
        low = []
        if identity_dir is not None:
            identity = read_identity(identity_dir, stem)
            bounds = [(s["start"], s["end"]) for s in record["stretches"]]
            if identity["frames"] != record["frames"] or [(s["start"], s["end"]) for s in identity["stretches"]] != bounds:
                raise ValueError(f"{stem}'s identity record in {identity_dir} is not of its screen record in {screen_dir}: "
                                 f"run: python -m flash_lips.scripts.tools.obama_dataset identity --ids {stem} --fresh ...")
            low = low_stretches(identity, min_similarity)
            for stretch in low:
                clean[stretch["start"]:stretch["end"]] = False
        kept = clean[local]
        out = np.flatnonzero(~kept) + video.first_frame
        rejected.append(out)
        counts[stem] = {"frames": video.n_frames, "rejected": len(out)}
        if identity_dir is not None:
            counts[stem].update(identity=int(np.sum(screen_clean & ~kept)), identity_stretches=len(low))
    return np.concatenate([np.zeros(0, dtype=np.int64)] + rejected), counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("split", "subset", "rejects"):
        sub = commands.add_parser(command)
        sub.add_argument("--name", required=True, help="Character name (data/characters/<name>)")
        sub.add_argument("--data-root", type=Path, default=_ROOT / "data/characters",
                         help="Root directory for character data")
        if command != "rejects":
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
    rejects = commands.choices["rejects"]
    rejects.add_argument("--screen-dir", type=Path, required=True,
                         help="The screen's records, one <address>.json per video (obama_dataset screen)")
    rejects.add_argument("--out", type=Path, required=True, help="The file of rejected frames, one per line")
    rejects.add_argument("--identity-dir", type=Path,
                         help="The identity records, one <address>.identity.json per video (obama_dataset identity): "
                              "reject whole every clean stretch whose median similarity is below --min-similarity")
    rejects.add_argument("--min-similarity", type=float,
                         help=f"With --identity-dir: the lowest median similarity of a stretch kept "
                              f"(default: {MIN_SIMILARITY}, video_identity.MIN_SIMILARITY)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    character_dir = args.data_root / args.name
    if args.command == "rejects":
        if args.min_similarity is not None and args.identity_dir is None:
            parser.error("--min-similarity needs --identity-dir")
        min_similarity = MIN_SIMILARITY if args.min_similarity is None else args.min_similarity
        frames, counts = screen_rejects(character_dir, args.screen_dir, args.identity_dir, min_similarity)
        write_frame_list(args.out, frames)
        total = sum(c["frames"] for c in counts.values())
        print(json.dumps(counts, indent=2))
        print(f"{args.out}: {len(frames)} of {total} frames rejected ({len(frames) / total:.1%}), "
              f"{len(counts)} videos")
        if args.identity_dir is not None:
            identity = sum(c["identity"] for c in counts.values())
            stretches = sum(c["identity_stretches"] for c in counts.values())
            print(f"Of them {identity} for identity alone: {stretches} clean stretches whose median similarity is "
                  f"below {min_similarity}, in {sum(bool(c['identity_stretches']) for c in counts.values())} videos")
        return
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.command == "split":
        record = write_address_splits(character_dir, manifest, args.val_per_year, args.test_per_year, args.seed,
                                      args.exclude_frames, manifest_name=str(args.manifest))
        print(json.dumps({key: record[key] for key in ("frames", "excluded_frames", "videos_without_frames",
                                                       "videos_by_year")}, indent=2))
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
