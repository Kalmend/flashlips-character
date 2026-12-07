"""
Pretrained weights of the evaluation models, downloaded once into torch's hub cache
(`$TORCH_HOME/hub/checkpoints`, by default `~/.cache/torch/hub/checkpoints`). Nothing is
written into the repository.
"""

import hashlib
import logging
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cached_weights(url: str, sha256: str) -> Path:
    """Local path of the file at *url*, downloaded into torch's hub cache on first use.

    Raises:
        ValueError: the cached or downloaded file does not have the expected SHA-256
            (a partial download or a changed file on the server); the bad file is removed.
    """
    cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / url.rsplit("/", 1)[-1]
    if not path.exists():
        logger.info(f"Downloading {url} to {path}")
        torch.hub.download_url_to_file(url, str(path), progress=False)
    actual = _sha256(path)
    if actual != sha256:
        path.unlink()
        raise ValueError(
            f"{path.name} from {url} has SHA-256 {actual}, expected {sha256}. The file was "
            "removed; run again to download it afresh. If it fails again, the file on the "
            "server changed and the evaluation would not match the published numbers."
        )
    return path
