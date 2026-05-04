"""
Cleanup script to remove old epoch checkpoints, keeping only best and latest.

This script removes all epoch-numbered checkpoints (e.g., *_epoch001.pt) while
preserving the important checkpoints:
- *_best.pt (best validation loss)
- *_latest.pt (for resuming training)
- *_ema_best.pt and *_ema_latest.pt (EMA versions)

Usage:
    python scripts/utils/cleanup_old_checkpoints.py --character test_character
    python scripts/utils/cleanup_old_checkpoints.py --checkpoint-dir path/to/checkpoints
    python scripts/utils/cleanup_old_checkpoints.py --character test_character --dry-run
"""

import argparse
import logging
from pathlib import Path
from typing import List

_ROOT = Path(__file__).parents[2]  # flash_lips/

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def find_epoch_checkpoints(checkpoint_dir: Path) -> List[Path]:
    """
    Find all epoch-numbered checkpoint files.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
    
    Returns:
        List of paths to epoch-numbered checkpoints
    """
    patterns = [
        "lips_encoder_epoch*.pt",
        "visual_editor_epoch*.pt",
        "lips_encoder_ema_epoch*.pt",
        "visual_editor_ema_epoch*.pt",
    ]
    
    epoch_checkpoints = []
    for pattern in patterns:
        epoch_checkpoints.extend(checkpoint_dir.glob(pattern))
    
    return sorted(epoch_checkpoints)


def get_checkpoint_size(checkpoint_path: Path) -> int:
    """Get file size in bytes."""
    return checkpoint_path.stat().st_size


def format_size(size_bytes: int) -> str:
    """Format size in human-readable format."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"


def cleanup_checkpoints(checkpoint_dir: Path, dry_run: bool = False) -> None:
    """
    Remove old epoch checkpoints.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
        dry_run: If True, only print what would be deleted without actually deleting
    """
    checkpoint_dir = Path(checkpoint_dir)
    
    if not checkpoint_dir.exists():
        logger.error(f"Checkpoint directory not found: {checkpoint_dir}")
        return
    
    # Find epoch checkpoints to delete
    epoch_checkpoints = find_epoch_checkpoints(checkpoint_dir)
    
    if not epoch_checkpoints:
        logger.info("No epoch checkpoints found to clean up")
        return
    
    # Calculate total size
    total_size = sum(get_checkpoint_size(ckpt) for ckpt in epoch_checkpoints)
    
    logger.info(f"Found {len(epoch_checkpoints)} epoch checkpoint(s)")
    logger.info(f"Total size to free: {format_size(total_size)}")
    
    if dry_run:
        logger.info("DRY RUN - files that would be deleted:")
        for ckpt in epoch_checkpoints:
            size = get_checkpoint_size(ckpt)
            logger.info(f"  - {ckpt.name} ({format_size(size)})")
        logger.info(f"Total: {format_size(total_size)}")
        logger.info("Run without --dry-run to actually delete these files")
    else:
        logger.info("Deleting epoch checkpoints...")
        deleted_count = 0
        deleted_size = 0
        
        for ckpt in epoch_checkpoints:
            try:
                size = get_checkpoint_size(ckpt)
                ckpt.unlink()
                deleted_count += 1
                deleted_size += size
                logger.info(f"  Deleted: {ckpt.name} ({format_size(size)})")
            except Exception as e:
                logger.error(f"  Failed to delete {ckpt.name}: {e}")
        
        logger.info(f"Cleanup complete: deleted {deleted_count} files, freed {format_size(deleted_size)}")
    
    # Show what's kept
    kept_checkpoints = (
        list(checkpoint_dir.glob("*_best.pt")) + 
        list(checkpoint_dir.glob("*_latest_epoch*.pt"))
    )
    if kept_checkpoints:
        logger.info(f"\nKept checkpoints ({len(kept_checkpoints)} files):")
        for ckpt in sorted(kept_checkpoints):
            size = get_checkpoint_size(ckpt)
            logger.info(f"  - {ckpt.name} ({format_size(size)})")


def main():
    parser = argparse.ArgumentParser(
        description="Cleanup old epoch checkpoints, keeping only best and latest"
    )
    parser.add_argument(
        "--character",
        type=str,
        help="Character name (uses default checkpoint directory structure)"
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Explicit checkpoint directory path (overrides --character)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be deleted without actually deleting"
    )
    
    args = parser.parse_args()
    
    # Determine checkpoint directory
    if args.checkpoint_dir:
        checkpoint_dir = args.checkpoint_dir
    elif args.character:
        checkpoint_dir = _ROOT / "checkpoints" / args.character
    else:
        parser.error("Either --character or --checkpoint-dir must be specified")
    
    cleanup_checkpoints(checkpoint_dir, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
