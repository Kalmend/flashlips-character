"""
Loads ``.env`` settings into ``os.environ`` for the deployment tools.

``.env`` is gitignored, so a git worktree has none of its own. The loader reads the
checkout's own ``.env`` first and then the main checkout's ``.env`` (found through
``git rev-parse --git-common-dir``). Values already in the environment win over both,
and the worktree's file wins over the main checkout's.

Format: ``KEY=value`` per line; lines starting with ``#`` are comments.
"""

import os
import subprocess
from pathlib import Path

CHECKOUT_ROOT = Path(__file__).resolve().parents[2]
DOTENV_NAME = ".env"


def parse_dotenv(path: Path) -> dict[str, str]:
    """Return the ``KEY=value`` pairs of a ``.env`` file (empty if it does not exist)."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip()
    return values


def main_checkout_root(checkout_root: Path = CHECKOUT_ROOT) -> Path | None:
    """Return the main checkout's root when *checkout_root* is a linked git worktree.

    Returns None for the main checkout itself, and when *checkout_root* is not in a git
    repository (for example a code snapshot on a training host).
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(checkout_root), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True, text=True, check=False,
        )
    except FileNotFoundError:
        return None
    if result.returncode != 0:
        return None
    common_dir = Path(result.stdout.strip())
    if common_dir.name != ".git":
        return None
    main_root = common_dir.parent
    if main_root.resolve() == checkout_root.resolve():
        return None
    return main_root


def dotenv_paths(checkout_root: Path = CHECKOUT_ROOT) -> list[Path]:
    """The ``.env`` files read, in priority order (first wins)."""
    paths = [checkout_root / DOTENV_NAME]
    main_root = main_checkout_root(checkout_root)
    if main_root is not None:
        paths.append(main_root / DOTENV_NAME)
    return paths


def load_dotenv(checkout_root: Path = CHECKOUT_ROOT) -> list[Path]:
    """Load the ``.env`` files into ``os.environ`` without overriding set variables.

    Returns the files that exist and were read.
    """
    loaded = []
    for path in dotenv_paths(checkout_root):
        if not path.exists():
            continue
        for key, value in parse_dotenv(path).items():
            os.environ.setdefault(key, value)
        loaded.append(path)
    return loaded
