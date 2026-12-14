"""
DA-03's between-process differences: how far the readings of the same weights move between
scorings in separate processes, the second part of the 2026-12-14 rule's tie thresholds
(pick.py, --between-process).

FAN, SyncNet and the editor's own GPU arithmetic do not repeat exactly between processes
(EX-21, EX-23; DA-04: FAN's cuDNN benchmark mode is held off, and its landmarks still flip on
some frames), so two checkpoints scored in two processes differ by more than the matrix's
one-process floor allows for. EX-23 measured it on obama_bench_test; each framing's clips
measure it again here.

Each group is two or more stage1 reports (`python -m flash_lips.scripts.evaluation stage1
--out`) of the same weights, each generated and scored in its own process; every pair within
a group is compared on every cross-driven reading the rule can count, and a reading's
between-process difference is its largest over the pairs.

    python -m flash_lips.scripts.evaluation.between_process \\
        a-ema049=p1/ema_epoch049.json,p2/ema_epoch049.json,p3/ema_epoch049.json \\
        a-ema039=p1/ema_epoch039.json,p2/ema_epoch039.json --out between_process.json --md between_process.md
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import mouth_metrics as MM
from . import pick as P

# The matrix keys of EX-21's readings and where a stage1 report's mode section holds them
_SYNC = {"sync_c": "lse_c", "sync_d": "lse_d", "offset": "offset"}
_EX21_MOUTH = ("opening_ratio", "opening_std_ratio", "opening_corr", "lmd")
_SEAM = ("de_inside", "de_outside")


def cross_paths() -> Dict[str, Tuple[str, str]]:
    """Every judged matrix key a cross-driven report holds: (block, key in block). The image
    metrics and SSIM in the mask are self-driven only, and the rule does not rank them."""
    paths: Dict[str, Tuple[str, str]] = {k: ("sync", name) for k, name in _SYNC.items()}
    paths.update({k: (P.EX21_BLOCK, k) for k in _EX21_MOUTH})
    paths.update({k: ("seam", k) for k in _SEAM})
    paths.update(P.IMAGE_READINGS)
    paths.update({key: (block, name) for key, block, name in MM.REPORTED if key not in P.SELF_ONLY})
    return paths


def _reading(report: dict, path: Path, block: str, name: str) -> float:
    try:
        value = float(report["cross"][block][name])
    except KeyError:
        raise KeyError(f"{path}: no cross.{block}.{name}") from None
    if not math.isfinite(value):
        raise ValueError(f"{path}: cross.{block}.{name} is {value}")
    return value


def _same_scoring(a: dict, b: dict, pa: Path, pb: Path, different_files: bool) -> None:
    """Two reports of one group: the same clip, the same driver, the same checkpoint files
    (unless different_files: the same weights under two names, as best and best_sync).

    Raises:
        ValueError: they differ.
    """
    for key in ("directory", "frames"):
        if a["clip"][key] != b["clip"][key]:
            raise ValueError(f"{pa} and {pb} are of different clips: {a['clip'][key]} / {b['clip'][key]}")
    if a["cross"].get("driver") != b["cross"].get("driver"):
        raise ValueError(f"{pa} and {pb} are cross-driven by different drivers")
    if not different_files and a.get("checkpoint") != b.get("checkpoint"):
        raise ValueError(f"{pa} and {pb} are of different checkpoint files ({a.get('checkpoint')} / "
                         f"{b.get('checkpoint')}); pass --different-files if they hold the same weights")


def measure(groups: Dict[str, Sequence[Path]], different_files: bool = False) -> dict:
    """The largest difference of every cross reading over the pairs within each group.

    Raises:
        ValueError: a group holds fewer than two reports, or two reports of a group differ in
            clip, driver or checkpoint; KeyError or ValueError: a reading is missing or not
            finite.
    """
    paths = cross_paths()
    reports = {}
    for label, files in groups.items():
        if len(files) < 2:
            raise ValueError(f"Group {label} holds {len(files)} report: a difference needs two")
        for f in files:
            reports[f] = json.loads(Path(f).read_text(encoding="utf-8"))
    differences: Dict[str, List[dict]] = {k: [] for k in paths}
    clips = set()
    for label, files in groups.items():
        for fa, fb in itertools.combinations(files, 2):
            a, b = reports[fa], reports[fb]
            _same_scoring(a, b, Path(fa), Path(fb), different_files)
            clips.add(a["clip"]["directory"])
            for key, (block, name) in paths.items():
                d = abs(_reading(a, Path(fa), block, name) - _reading(b, Path(fb), block, name))
                differences[key].append({"group": label, "a": str(fa), "b": str(fb), "difference": d})
    if len(clips) != 1:
        raise ValueError(f"The groups are of different clips: {sorted(clips)}")
    between, largest = {}, {}
    for key, rows in differences.items():
        worst = max(rows, key=lambda r: r["difference"])
        between[key] = worst["difference"]
        largest[key] = {"group": worst["group"], "a": worst["a"], "b": worst["b"]}
    return {
        "ticket": "DA-03",
        "clip": clips.pop(),
        "groups": {label: [str(f) for f in files] for label, files in groups.items()},
        "checkpoints": {label: reports[files[0]].get("checkpoint") for label, files in groups.items()},
        "pairs": sum(math.comb(len(f), 2) for f in groups.values()),
        "between": between,
        "largest_pair": largest,
        "differences": differences,
    }


def markdown(result: dict, matrix: Optional[dict] = None) -> str:
    """The differences as a table, against the matrix's floors when a matrix is given."""
    floors = matrix["noise_floor"]["full"]["metrics"] if matrix else {}
    lines = [f"# Between processes: {result['clip']}", "",
             f"{result['pairs']} pairs of scorings of the same weights in separate processes; groups: "
             + ", ".join(f"`{g}` ({len(f)} reports)" for g, f in result["groups"].items()) + ".", ""]
    header = "| Matrix key | Largest difference | Its group |" + (" Floor | x floor |" if floors else "")
    lines += [header, "|---|---|---|" + ("---|---|" if floors else "")]
    for key, value in result["between"].items():
        row = f"| `{key}` | {value:.4g} | {result['largest_pair'][key]['group']} |"
        if floors:
            floor = floors.get(key, {}).get("half_width")
            row += (f" {floor:.4g} | {value / floor:.2f} |" if floor else " - | - |")
        lines.append(row)
    return "\n".join(lines) + "\n"


def parse_groups(specs: Sequence[str]) -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Expected label=report.json,report.json[,...], got {spec}")
        label, files = spec.split("=", 1)
        if label in groups:
            raise ValueError(f"Group {label} given twice")
        groups[label] = [P.cli_path(f) for f in files.split(",") if f]
    return groups


def main(argv: Optional[Sequence[str]] = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m flash_lips.scripts.evaluation.between_process", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="+", help="label=report.json,report.json[,...]: reports of the same weights")
    ap.add_argument("--different-files", action="store_true",
                    help="the reports of a group may name different checkpoint files (the same weights under "
                         "two names, as best and best_sync)")
    ap.add_argument("--select-matrix", type=P.cli_path, help="a matrix.json whose floors the Markdown table shows")
    ap.add_argument("--out", type=Path, required=True, help="the JSON result, pick.py's --between-process")
    ap.add_argument("--md", type=Path, help="the Markdown table")
    args = ap.parse_args(argv)
    result = measure(parse_groups(args.groups), args.different_files)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    text = markdown(result, P.load_matrix(args.select_matrix) if args.select_matrix else None)
    if args.md:
        args.md.write_text(text, encoding="utf-8")
    print(f"Wrote {args.out}: {result['pairs']} pairs, {len(result['between'])} readings")


if __name__ == "__main__":
    main()
