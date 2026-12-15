"""
Give a character another prepared character's fixed editor-mask region, so that both train
with the same hole whatever their frames (data/editor_mask_files.borrow_region).

The region is copied beside the character's latents with its source record, and the
character's frames whose mouth-and-jaw hull leaves it are listed in
latents/editor_mask_<name>_outside.txt: no split may hold them (the hole would show their
mouth). The region's latents are made next, from the borrowed region:

    python -m flash_lips.scripts.preprocessing.borrow_editor_mask --name <character> \
        --from <source character> --editor-mask fixed_lower_head10_raised16
    python -m flash_lips.scripts.preprocessing.precompute_latents --name <character> \
        --editor-mask fixed_lower_head10_raised16
"""

import argparse
import logging
from pathlib import Path

from ..models.editor_mask import FIXED_REGIONS
from ..data.editor_mask_files import borrow_region, borrowed_files, precompute_command
from ..data.config import FileNames as FILES

_ROOT = Path(__file__).parents[2]  # flash_lips/

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Give a character another character's fixed editor-mask region.")
    parser.add_argument("--name", required=True, help="The character that takes the region (data/characters/<name>)")
    parser.add_argument("--from", dest="source", required=True,
                        help="The prepared character whose region it takes, of the same crop")
    parser.add_argument("--editor-mask", required=True, choices=tuple(FIXED_REGIONS),
                        help="The fixed editor mask whose region is taken (training.editor_mask)")
    parser.add_argument("--data-root", default=str(_ROOT / "data/characters"),
                        help="Root directory for character data")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    data_root = Path(args.data_root)
    outside = borrow_region(data_root / args.name, data_root / args.source, args.editor_mask)
    outside_file = borrowed_files(data_root / args.name / FILES.LATENTS_DIR, args.editor_mask)[1]
    print(f"{len(outside)} frames outside the region: {outside_file}")
    print(f"Next: {precompute_command(args.name, args.editor_mask)} --data-root {data_root}")


if __name__ == "__main__":
    main()
