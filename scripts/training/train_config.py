"""
Training configuration loader using OmegaConf.

Merges:  base.yaml  <--  gpu_profile.yaml  <--  CLI overrides

Usage from Python:
    cfg = load_config(config_name="rtx_4090", overrides=["training.lr=2e-4"])

Usage from the command line (through train_stage1.py):
    python -m flash_lips.scripts.training.train_stage1 \\
        --config rtx_4090 \\
        run.character=my_char \\
        training.epochs=200
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)

_CONFIGS_DIR = Path(__file__).parent / "configs"


def _resolve_config_path(name: str) -> Path:
    """Turn a short name like ``rtx_4090`` into a YAML path."""
    candidate = _CONFIGS_DIR / f"{name}.yaml"
    if candidate.exists():
        return candidate
    candidate_direct = Path(name)
    if candidate_direct.exists():
        return candidate_direct
    raise FileNotFoundError(
        f"Config '{name}' not found.\n"
        f"  Searched: {_CONFIGS_DIR / (name + '.yaml')}\n"
        f"  Also tried: {candidate_direct.resolve()}\n"
        f"  Available configs: {list_configs()}"
    )


def list_configs() -> list[str]:
    """Return the names of all available GPU profiles."""
    return sorted(
        p.stem for p in _CONFIGS_DIR.glob("*.yaml")
        if p.stem != "base"
    )


def load_config(
    config_name: Optional[str] = None,
    overrides: Sequence[str] = (),
) -> DictConfig:
    """Load and merge training configuration.

    Merge order (last wins):
      1. ``base.yaml``  — full schema with defaults
      2. ``<config_name>.yaml`` — GPU-profile overrides (optional)
      3. ``overrides``  — CLI dot-list overrides (e.g. ``training.lr=2e-4``)

    Returns a frozen ``DictConfig``.
    """
    base = OmegaConf.load(_CONFIGS_DIR / "base.yaml")

    if config_name is not None:
        profile_path = _resolve_config_path(config_name)
        profile = OmegaConf.load(profile_path)
        cfg = OmegaConf.merge(base, profile)
        logger.info("Loaded config: base + %s", profile_path.stem)
    else:
        cfg = base
        logger.info("Loaded config: base (no GPU profile)")

    if overrides:
        cli = OmegaConf.from_dotlist(list(overrides))
        cfg = OmegaConf.merge(cfg, cli)
        logger.info("Applied %d CLI override(s)", len(overrides))

    OmegaConf.resolve(cfg)
    return cfg


def parse_args_and_load(argv: Optional[Sequence[str]] = None) -> DictConfig:
    """Parse ``sys.argv`` (or *argv*) and return a merged config.

    The CLI supports two kinds of arguments:

    - ``--config <name>``  selects a GPU profile (e.g. ``rtx_4090``, ``h100_sxm``)
    - ``--list-configs``   prints available profiles and exits
    - Any remaining ``key=value`` tokens are OmegaConf dot-list overrides

    Examples::

        python -m flash_lips.scripts.training.train_stage1 \\
            --config h100_sxm \\
            run.character=alice \\
            training.epochs=50

        python -m flash_lips.scripts.training.train_stage1 \\
            run.character=alice
    """
    if argv is None:
        argv = sys.argv[1:]

    config_name: Optional[str] = None
    overrides: list[str] = []

    it = iter(argv)
    for arg in it:
        if arg == "--config":
            config_name = next(it)
        elif arg == "--list-configs":
            for name in list_configs():
                print(name)
            sys.exit(0)
        elif arg in ("-h", "--help"):
            _print_help()
            sys.exit(0)
        elif "=" in arg:
            overrides.append(arg)
        else:
            print(f"Unknown argument: {arg}", file=sys.stderr)
            print("Use key=value for overrides, or --config <name> for a GPU profile.", file=sys.stderr)
            sys.exit(1)

    return load_config(config_name=config_name, overrides=overrides)


def _print_help() -> None:
    print(
        "flash_lips Stage 1 Training\n"
        "\n"
        "Usage:\n"
        "  python -m flash_lips.scripts.training.train_stage1 [OPTIONS] [OVERRIDES...]\n"
        "\n"
        "Options:\n"
        "  --config NAME       GPU profile to load (merged on top of base.yaml)\n"
        "  --list-configs      Print available GPU profiles and exit\n"
        "  -h, --help          Show this help message and exit\n"
        "\n"
        "Overrides:\n"
        "  Any number of key=value pairs using OmegaConf dot notation.\n"
        "  These are merged last and override everything else.\n"
        "\n"
        "Examples:\n"
        "  # Local training on RTX 4060 Ti (default profile)\n"
        "  python -m flash_lips.scripts.training.train_stage1 \\\n"
        "      run.character=my_char\n"
        "\n"
        "  # Cloud training on H100 with custom epochs\n"
        "  python -m flash_lips.scripts.training.train_stage1 \\\n"
        "      --config h100_sxm \\\n"
        "      run.character=my_char \\\n"
        "      training.epochs=200\n"
        "\n"
        f"Available configs: {', '.join(list_configs())}\n"
    )


def dump_config(cfg: DictConfig) -> str:
    """Return a human-readable YAML string of the resolved config."""
    return OmegaConf.to_yaml(cfg, resolve=True)
