#!/usr/bin/env python3
"""
Sync character preprocessing data to match the frames that actually exist on disk.

Use this after manually deleting bad frames (wrong identity, bad quality, etc.)
from data/characters/<name>/frames/.  The tool:

  1. Reads the set of frame indices that still exist (PNG stems).
  2. Filters stage1/splits/train.txt, val.txt, test.txt and every other split file there
     (the training subsets of tools/address_splits.py) to remove missing indices.
  3. Filters stage1/reference_pool/reference_indices.txt and rebuilds the ref_NNN.png
     copies from the surviving source frames (ref PNGs are just copies keyed by ordinal,
     so they must be regenerated when the index list changes).
  4. Leaves landmarks.npy, blendshapes.npy, confidences.npy, source_indices.npy
     untouched — they are accessed by frame index directly so unused rows are harmless.

NOTE: blendshapes.npy is NOT re-extracted.  If you want to re-extract (e.g. to
recompute interpolation over the new set of frames), run:
    python -m flash_lips.scripts.preprocessing.extract_blendshapes --name <name> --overwrite

Usage:
    python -m flash_lips.scripts.tools.sync_character_data --name long_character
    python -m flash_lips.scripts.tools.sync_character_data --name long_character --dry-run
"""

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Set

_ROOT = Path(__file__).parents[2]  # flash_lips/

logger = logging.getLogger(__name__)


def _read_index_file(path: Path) -> list[int]:
    with open(path) as f:
        return [int(line.strip()) for line in f if line.strip()]


def _write_index_file(path: Path, indices: list[int]) -> None:
    path.write_text("\n".join(str(i) for i in indices) + "\n")


def sync_character_data(
    character_name: str,
    data_root: Path = _ROOT / "data" / "characters",
    dry_run: bool = False,
) -> dict:
    """
    Sync all index files for a character to match the frames on disk.

    Returns a summary dict with counts of removed indices per file.
    """
    char_dir = Path(data_root) / character_name
    frames_dir = char_dir / "frames"
    stage1_dir = char_dir / "stage1"
    splits_dir = stage1_dir / "splits"
    ref_dir = stage1_dir / "reference_pool"

    if not frames_dir.exists():
        raise FileNotFoundError(f"Frames directory not found: {frames_dir}")

    # ------------------------------------------------------------------ #
    # 1. Build the valid set from what's actually on disk                  #
    # ------------------------------------------------------------------ #
    existing: Set[int] = {int(name[:-4]) for name in os.listdir(frames_dir) if name.endswith(".png")}
    logger.info(f"Found {len(existing)} frame files on disk for '{character_name}'")

    summary = {"character": character_name, "existing_frames": len(existing)}

    # ------------------------------------------------------------------ #
    # 2. Filter split files                                                #
    # ------------------------------------------------------------------ #
    standard = ("train", "val", "test")
    others = sorted(p.stem for p in splits_dir.glob("*.txt") if p.stem not in standard)
    for split in (*standard, *others):
        split_file = splits_dir / f"{split}.txt"
        if not split_file.exists():
            logger.warning(f"Split file not found (skipping): {split_file}")
            continue

        original = _read_index_file(split_file)
        filtered = [i for i in original if i in existing]
        removed = len(original) - len(filtered)
        summary[f"{split}_removed"] = removed

        if removed == 0:
            logger.info(f"  {split}.txt — no changes ({len(original)} indices)")
        else:
            logger.info(f"  {split}.txt — removed {removed} missing indices "
                        f"({len(original)} → {len(filtered)})")
            if not dry_run:
                _write_index_file(split_file, filtered)

    # ------------------------------------------------------------------ #
    # 3. Filter + rebuild reference pool                                   #
    # ------------------------------------------------------------------ #
    ref_index_file = ref_dir / "reference_indices.txt"
    if ref_index_file.exists():
        original_refs = _read_index_file(ref_index_file)
        filtered_refs = [i for i in original_refs if i in existing]
        removed_refs = len(original_refs) - len(filtered_refs)
        summary["refs_removed"] = removed_refs

        if removed_refs == 0:
            logger.info(f"  reference_indices.txt — no changes ({len(original_refs)} refs)")
        else:
            logger.info(f"  reference_indices.txt — removed {removed_refs} missing refs "
                        f"({len(original_refs)} → {len(filtered_refs)})")

            if not dry_run:
                _write_index_file(ref_index_file, filtered_refs)

                # Rebuild ref_NNN.png files to match the new index list.
                # Delete all existing ref copies first, then re-copy.
                for old_ref in sorted(ref_dir.glob("ref_*.png")):
                    old_ref.unlink()

                for ordinal, frame_idx in enumerate(filtered_refs):
                    src = frames_dir / f"{frame_idx:06d}.png"
                    dst = ref_dir / f"ref_{ordinal:03d}.png"
                    shutil.copy2(src, dst)

                logger.info(f"  Rebuilt {len(filtered_refs)} reference pool images")
    else:
        logger.warning(f"Reference index file not found (skipping): {ref_index_file}")
        summary["refs_removed"] = 0

    # ------------------------------------------------------------------ #
    # 4. Warn if blendshapes have interpolated rows (stale after deletion) #
    # ------------------------------------------------------------------ #
    bs_path = char_dir / "landmarks" / "blendshapes.npy"
    debug_dir = _ROOT / "output" / "debug" / "extract_blendshapes"
    failed_frames_path = debug_dir / f"{character_name}_failed_frames.npy"

    if bs_path.exists():
        import numpy as np
        bs = np.load(bs_path)
        if bs.shape[0] < max(existing) + 1:
            logger.warning(
                f"blendshapes.npy has {bs.shape[0]} rows but max frame index is "
                f"{max(existing)}.  Re-run extract_blendshapes."
            )
        else:
            n_interpolated = 0
            if failed_frames_path.exists():
                failed = np.load(failed_frames_path)
                # Interpolated frames that are still in the surviving set
                n_interpolated = sum(1 for f in failed if int(f) in existing)

            if n_interpolated > 0:
                logger.warning(
                    f"  {n_interpolated} frame(s) in the surviving set had their "
                    f"blendshapes interpolated from neighbors during extraction.  "
                    f"If any of those neighbors were just deleted, their blendshapes "
                    f"are stale.  Re-run extract_blendshapes --overwrite to be safe."
                )
            else:
                logger.info(
                    f"  blendshapes.npy shape {bs.shape} — OK "
                    f"(unused rows for deleted frames are harmless)"
                )

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Sync character preprocessing data to match existing frame files."
    )
    parser.add_argument(
        "--name", required=True,
        help="Character name (subdirectory under data/characters/)",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=_ROOT / "data" / "characters",
        help="Root data directory (default: flash_lips/data/characters)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would change without writing anything.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.dry_run:
        logger.info("DRY RUN — no files will be modified")

    try:
        summary = sync_character_data(
            character_name=args.name,
            data_root=args.data_root,
            dry_run=args.dry_run,
        )
        total_removed = sum(
            v for k, v in summary.items()
            if k.endswith("_removed")
        )
        if total_removed == 0:
            print(f"Already in sync — no changes needed for '{args.name}'")
        elif args.dry_run:
            print(f"Would remove {total_removed} stale index entries across all files "
                  f"(re-run without --dry-run to apply)")
        else:
            print(f"Sync complete — removed {total_removed} stale index entries")
            print()
            print("Next step — re-extract blendshapes to ensure interpolated frames")
            print("reference only surviving neighbors (required if any deleted frame")
            print("was an interpolation source for a remaining failed frame):")
            print(f"    python -m flash_lips.scripts.preprocessing.extract_blendshapes "
                  f"--name {args.name} --overwrite")
    except Exception as exc:
        logger.error(str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
