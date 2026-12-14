"""
DA-03's selection rule: ranks Stage 1 checkpoints by their cross-driven readings on the
selection clip, `obama_bench_select` (docs/tickets/data/tickets/DA-03-a-selection-clip-apart-
from-the-reported-one, "The selection rule"; the metrics and thresholds are EX-23's).

- The metrics: the cross-driven readings against the driver's mouth, EX-21's (opening ratio,
  spread ratio, opening r, LMD) and EX-23's (mouth_metrics.py), that pass EX-21's criteria on
  both the selection clip's matrix and the test clip's, with EX-21's amendment (the spread
  ratio passes on the test clip). Sync-C, Sync-D, the offset, the seam and the image metrics
  are reported beside the pick, not ranked.
- Four families: shape, motion, appearance (mouth_metrics.METRICS assigns them) and leakage
  (the readings against the edited frame, `*_edited`, of every counted metric that has one).
- Each metric ranks the checkpoints: a ratio nearest 1 best, a correlation highest, a distance
  lowest, a leak correlation lowest and a leak distance highest (further from the edited
  frame). Two checkpoints within the metric's tie threshold are tied: the selection clip's
  floor (its matrix.json) plus the largest between-process difference (EX-23, "Between
  processes").
- Rank = 1 + the number of checkpoints better by more than the threshold. A family's score is
  its metrics' mean rank; the final score is the mean of the four family scores (lowest best).

Two versions of the rule (--rule; DA-03):
- 2026-12-09, as Oliver set it, the default: the above, with EX-23's between-process
  differences, checked against EX-23's printed tie thresholds.
- 2026-12-14 (Oliver: the lips' sharpness and the seam's colour join it): appearance also
  ranks the lips' sharpness ratio (nearest 1) and the seam ΔE inside the hole's edge
  (lowest), both judged by EX-21's matrix. Its matrices must have read the sharpness ratio
  (validity.py from the revision that added it), and the between-process differences are
  measured again with the clip's framing (--between-process, between_process.py).

Variants reported beside the rule: ranks shared within a tie (mid-rank), plain ranks without
thresholds, the metrics on which every checkpoint ties dropped, EX-21's opening r and spread
ratio counted in motion, the duplicates (--same) dropped, and a pairwise (Copeland) reading.
--blur-trial adds the mouth's blur σ to appearance at a trial threshold: not the rule (DA-03,
"Sharpness in the appearance family: a first check"). --image-trial adds the 2026-12-14
rule's two readings to the 2026-12-09 rule's metrics, the seam at its matrix threshold and the
sharpness ratio at a trial one, for matrices that have not read the sharpness: not the rule.

    # Every run in the committed list (docs/tickets/leaderboard_runs.json)
    python -m flash_lips.scripts.evaluation.pick --runs docs/tickets/leaderboard_runs.json --per-run \\
        --out pick.md --json pick.json
    # Any score files, each a {tag: stage1 report} JSON
    python -m flash_lips.scripts.evaluation.pick fixed-s42=scores_ex22-s42.json fixed-s43=scores_ex22-s43.json \\
        --same fixed-s42:best=fixed-s42:best_sync --out pick.md
    # The 2026-12-14 rule, with a framing's own matrices and between-process differences
    python -m flash_lips.scripts.evaluation.pick a1=scores_ex29-a-s42.json --rule 2026-12-14 \\
        --select-matrix <the framing's selection matrix.json> --test-matrix <its test matrix.json> \\
        --between-process <between_process.json> --out pick.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import mouth_metrics as MM

_REPO_ROOT = Path(__file__).parents[2]
SELECT_MATRIX = Path("output/evaluation/ex23-select/matrix.json")
TEST_MATRIX = Path("output/evaluation/ex23/matrix.json")
RUNS = Path("docs/tickets/leaderboard_runs.json")
FAMILIES = ("shape", "motion", "appearance", "leakage")

# The rule's versions (DA-03): as Oliver set it on 2026-12-09, and with the lips' sharpness
# and the seam's colour in appearance (Oliver, 2026-12-14). The first stays the default, so
# that every pick and leaderboard made with it can be made again.
RULE_2026_12_09 = "2026-12-09"
RULE_2026_12_14 = "2026-12-14"
RULES = (RULE_2026_12_09, RULE_2026_12_14)
# The 2026-12-14 rule's readings of the image, ranked in appearance: matrix key -> (block, key
# in block) of the cross report. The lips' sharpness ratio is the output's mouth sharpness over
# the edited frames' in their lips (score.blur_matched), nearest 1 best: it ranks as the blur σ
# does below 1 and also reads a mouth sharper than the real one, and it is defined for any
# output, where the blur σ is not beyond its calibration's last level. The seam ΔE inside is
# the colour difference between the generated skin along the hole's edge and the edited frame
# (metrics.seam_colour), lowest best: where the hole alone is pasted back, it is the step at
# the seam. The seam ΔE outside stays beside: it reads the context's change, not the step.
IMAGE_READINGS: Dict[str, Tuple[str, str]] = {
    "sharpness_ratio": ("mouth_blur_matched", "sharpness_ratio"),
    "de_inside": ("seam", "de_inside"),
}
IMAGE_FAMILY = "appearance"

# Largest of the three between-process differences, measured on obama_bench_test (EX-23,
# "Between processes": blur σ 4 read again, the same video scored again, Union hole #1's
# best and best_sync). Tie threshold = the selection clip's floor + this.
BETWEEN_PROCESS: Dict[str, float] = {
    "sync_c": 0.0211, "sync_d": 0.0103, "offset": 0.0, "opening_ratio": 0.0011,
    "opening_std_ratio": 0.0016, "opening_corr": 0.0016, "lmd": 0.0046, "de_inside": 0.0003,
    "de_outside": 0.0, "width_corr": 0.0034, "width_std_ratio": 0.0032, "aspect_corr": 0.0041,
    "aspect_std_ratio": 0.0057, "area_ratio": 0.0009, "area_std_ratio": 0.0027, "area_corr": 0.0014,
    "contour": 0.0102, "velocity_std_ratio": 0.0026, "velocity_corr": 0.0031, "lag": 0.0,
    "peak_ratio": 0.0016, "closure_recall": 0.0042, "mp_width_corr": 0.0002,
    "mp_width_std_ratio": 0.0002, "mp_aspect_corr": 0.0005, "mp_aspect_std_ratio": 0.0003,
    "mp_area_ratio": 0.0001, "mp_area_std_ratio": 0.0001, "mp_area_corr": 0.0004,
    "mp_contour": 0.0051, "mp_velocity_std_ratio": 0.0022, "mp_velocity_corr": 0.0001,
    "mp_lag": 0.0, "mp_peak_ratio": 0.0021, "mp_closure_recall": 0.0220, "bs_corr": 0.0009,
    "bs_std_ratio": 0.0001, "flicker_ratio": 0.0, "teeth_corr": 0.0001, "teeth_ratio": 0.0006,
    "cavity_corr": 0.0033, "cavity_ratio": 0.0012, "lip_de": 0.0011, "sync_visual": 0.0462,
}
# EX-23's tie-threshold column on the selection clip ("The matrix on the selection clip"), as
# printed: the computed thresholds must round to it, a check on the floors read and the table
# above.
PRINTED_TIE: Dict[str, float] = {
    "sync_c": 0.084, "sync_d": 0.062, "offset": 1.0, "opening_ratio": 0.0051,
    "opening_std_ratio": 0.0090, "opening_corr": 0.0088, "lmd": 0.648, "de_inside": 0.020,
    "de_outside": 0.019, "width_corr": 0.043, "width_std_ratio": 0.023, "aspect_corr": 0.029,
    "aspect_std_ratio": 0.028, "area_ratio": 0.0057, "area_std_ratio": 0.0097, "area_corr": 0.0090,
    "contour": 1.04, "velocity_std_ratio": 0.015, "velocity_corr": 0.035, "lag": 1.0,
    "peak_ratio": 0.024, "closure_recall": 0.295, "mp_width_corr": 0.0017,
    "mp_width_std_ratio": 0.0050, "mp_aspect_corr": 0.0013, "mp_aspect_std_ratio": 0.0068,
    "mp_area_ratio": 0.0019, "mp_area_std_ratio": 0.0026, "mp_area_corr": 0.0014,
    "mp_contour": 0.333, "mp_velocity_std_ratio": 0.0080, "mp_velocity_corr": 0.0051, "mp_lag": 1.0,
    "mp_peak_ratio": 0.013, "mp_closure_recall": 0.067, "bs_corr": 0.0063, "bs_std_ratio": 0.0097,
    "flicker_ratio": 0.030, "teeth_corr": 0.0007, "teeth_ratio": 0.0026, "cavity_corr": 0.022,
    "cavity_ratio": 0.0074, "lip_de": 0.125, "sync_visual": 1.06,
}
# The computed threshold may differ from the printed one by its rounding
PRINTED_TIE_RTOL = 0.04
PRINTED_TIE_ATOL = 5e-5
# Verdicts the matrices hold as run, read under an accepted amendment: EX-21's spread ratio
# fails the freeze on obama_bench_test as criterion 1 was written, and passes under the
# amendment (EX-21, 2026-12-08; DA-03: "So EX-21's spread ratio counts").
AMENDED_PASS = frozenset({"opening_std_ratio"})
# Judged metrics that are not readings against the driver's mouth: reported beside the pick
# (DA-03, "Reported beside it"), by rule. The 2026-12-14 rule ranks IMAGE_READINGS.
BESIDE = frozenset({"sync_c", "sync_d", "offset", "de_inside", "de_outside", "sharpness_ratio",
                    "psnr", "ssim", "lpips", "psnr_mouth", "ssim_mouth", "lpips_mouth"})
BESIDE_BY_RULE: Dict[str, frozenset] = {
    RULE_2026_12_09: BESIDE,
    RULE_2026_12_14: BESIDE - frozenset(IMAGE_READINGS),
}
# Judged on self-driven output only: the cross report has none
SELF_ONLY = frozenset({"ssim_mask"})
# Readings in whole frames: their tie threshold is at least one frame, as EX-23's table prints it
WHOLE_FRAMES = frozenset({"lag", "mp_lag", "offset"})
# EX-21's metrics are read from the report's `mouth` block (as validity.Reader.check reads them).
# They have no family in the code; they go to shape, beside the area spread, area r and contour
# distance they parallel (spread ratio ~ area spread, opening r ~ area r, LMD ~ contour).
EX21_BLOCK = "mouth"
EX21_FAMILY = "shape"
# Readings with a cross-driven *_edited twin: the opening r (score._edited puts
# opening_corr_edited in the FAN and MediaPipe blocks) and mouth_metrics.LEAK
LEAK: Tuple[str, ...] = ("opening_corr",) + tuple(MM.LEAK)

# The blur σ trial (DA-03, "Sharpness in the appearance family: a first check"): not the rule.
# EX-23's matrix does not read the mouth's blur σ, so it has no floor; the same weights scored
# twice differ by at most 0.0002 px, so the trial threshold stands in for a floor.
BLUR_TRIAL_THRESHOLD = 0.02
BLUR_BLOCK, BLUR_NAME = "mouth_blur_matched", "blur_sigma"

# Direction: (what ranks best, the "badness" each ranks on, lower better)
DIRECTIONS: Dict[str, Tuple[str, Callable[[float], float]]] = {
    "ratio": ("nearest 1", lambda x: abs(x - 1.0)),
    "corr": ("highest", lambda x: -x),
    "distance": ("lowest", lambda x: x),
    "recall": ("highest", lambda x: -x),
    "lag": ("nearest 0", lambda x: abs(x)),
    "leak_corr": ("lowest", lambda x: x),
    "leak_distance": ("highest (further from the edited frame)", lambda x: -x),
}
# Distances among the counted metrics: lowest best
DISTANCES = frozenset({"contour", "mp_contour", "lmd", "sync_visual", "lip_de", "de_inside"})

# The image trial (--image-trial): not the rule. The 2026-12-14 rule's readings added to the
# 2026-12-09 rule's metrics, with matrices that have not read the sharpness ratio. The seam
# takes its matrix threshold (its floor + EX-23's between-process difference); the sharpness
# ratio a trial one: its floor on obama_bench_select as EX-21's matrix reads it, 0.0110, read
# on the CPU (DA-03, "2026-12-14: sharpness and the seam join the rule"). Two scorings of the
# same weights differ by about 0.0001 in it, so the floor stands for the threshold.
IMAGE_TRIAL_THRESHOLD = 0.011

# The calls this module makes where DA-03 and EX-23 are silent (in every report)
METHOD = (
    "Ranks: rank = 1 + the number of checkpoints better than it by more than the metric's tie threshold "
    "(a difference equal to the threshold is a tie). Not transitive: A may tie B and B tie C while A beats C.",
    "Leakage family: the `*_edited` twin of every counted metric that has one (mouth_metrics.LEAK, and the "
    "opening r's `opening_corr_edited`). Each takes the verdict and the tie threshold of the metric it is made "
    "of (EX-23: the leak readings are not tested by the matrix and take that verdict; no threshold is given). "
    "A leak correlation ranks lowest best; a leak distance (contour, SyncNet) highest best, further from the "
    "edited frame. MediaPipe's opening r vs edited is not counted: MediaPipe's opening has no verdict.",
    "EX-21's spread ratio, opening r and LMD have no family in the code: they go to shape, beside the area "
    "spread, area r and contour distance they parallel.",
    "Directions the rule does not name: the lag nearest 0; MediaPipe's closures (a recall) highest.",
    "Metrics on which every checkpoint ties stay in their family (rank 1 for all), as the rule counts every "
    "passing metric; dropping them is one of the variants.",
)
# The calls that differ between the rule's versions
METHOD_BY_RULE: Dict[str, Tuple[str, ...]] = {
    RULE_2026_12_09: (
        "The offset, the seam ΔE, the lips' sharpness and SSIM in the mask (self-driven only) are reported beside, "
        "not ranked: the rule ranks the readings against the driver's mouth.",
        "Tie threshold: the selection matrix's floor plus EX-23's largest between-process difference, which is "
        "the printed column of EX-23's selection table without its rounding (checked against it to 4%).",
    ),
    RULE_2026_12_14: (
        "Appearance also ranks the lips' sharpness ratio (nearest 1) and the seam ΔE inside the hole's edge "
        "(lowest), the readings of the image Oliver added (2026-12-14). The offset, the seam ΔE outside and SSIM "
        "in the mask (self-driven only) are reported beside, not ranked.",
        "Tie threshold: the selection matrix's floor plus the largest difference between scorings of the same "
        "weights in separate processes, measured with this clip (between_process.py).",
    ),
}


def repo_path(path: Path) -> Path:
    """A path relative to the repository unless absolute."""
    path = Path(path)
    return path if path.is_absolute() else _REPO_ROOT / path


def cli_path(text: str) -> Path:
    """A path given on the command line: relative to the working directory."""
    return Path(text).resolve()


def direction_of(key: str) -> str:
    """The direction a counted metric ranks in, from its key."""
    if key in ("lag", "mp_lag"):
        return "lag"
    if key.endswith("closure_recall"):
        return "recall"
    if key.endswith("_corr"):
        return "corr"
    if key.endswith("ratio"):
        return "ratio"
    if key in DISTANCES:
        return "distance"
    raise ValueError(f"No direction for {key}")


@dataclass(frozen=True)
class Metric:
    key: str          # matrix key; leak readings: base + "_edited"
    label: str
    family: str
    direction: str
    block: str
    name: str         # key in the block
    floor: float      # the selection clip's floor (the base metric's, for a leak reading)
    between: float
    threshold: float

    @property
    def path(self) -> str:
        return f"cross.{self.block}.{self.name}"

    def badness(self, values: np.ndarray) -> np.ndarray:
        """The values as ranked: lower is better."""
        return np.array([DIRECTIONS[self.direction][1](x) for x in values])


def blur_trial_metric(threshold: float = BLUR_TRIAL_THRESHOLD) -> Metric:
    """The mouth's blur σ as a sixth appearance metric, at a trial tie threshold (not the rule)."""
    return Metric("blur_sigma", "mouth blur σ", "appearance", "distance", BLUR_BLOCK, BLUR_NAME,
                  threshold, 0.0, threshold)


def image_trial_metrics(select: dict, threshold: float = IMAGE_TRIAL_THRESHOLD) -> List[Metric]:
    """The 2026-12-14 rule's readings for the 2026-12-09 rule's matrices (not the rule): the
    seam ΔE inside at the selection matrix's threshold (its floor + EX-23's between-process
    difference), the lips' sharpness ratio at a trial threshold, both in appearance.

    Raises:
        ValueError: the matrix judges the seam as failing, or has no floor for it.
    """
    block, name = IMAGE_READINGS["de_inside"]
    verdict = select["verdicts"].get("de_inside", {}).get("verdict")
    floors = select["noise_floor"]["full"]["metrics"]
    if verdict is None or "de_inside" not in floors:
        raise ValueError(f"The selection matrix ({select['clip']['directory']}) has no verdict or floor for de_inside")
    if verdict == "fails":
        raise ValueError("The selection matrix fails the seam ΔE inside: it cannot be ranked")
    floor = float(floors["de_inside"]["half_width"])
    seam = Metric("de_inside", select["metrics"]["de_inside"]["label"], IMAGE_FAMILY, direction_of("de_inside"),
                  block, name, floor, BETWEEN_PROCESS["de_inside"], floor + BETWEEN_PROCESS["de_inside"])
    block, name = IMAGE_READINGS["sharpness_ratio"]
    sharp = Metric("sharpness_ratio", "lips sharpness ratio", IMAGE_FAMILY, direction_of("sharpness_ratio"),
                   block, name, threshold, 0.0, threshold)
    return [sharp, seam]


def load_matrix(path: Path) -> dict:
    path = repo_path(path)
    if not path.exists():
        raise FileNotFoundError(f"Matrix not found: {path}. Run `python -m flash_lips.scripts.evaluation validity` "
                                "(EX-23) for it.")
    return json.loads(path.read_text(encoding="utf-8"))


def _report_paths() -> Dict[str, Tuple[str, str]]:
    """Where each EX-23 metric sits in a stage1 report's mode section: (block, key)."""
    return {key: (block, name) for key, block, name in MM.REPORTED}


def load_between(path: Path) -> Dict[str, float]:
    """The between-process differences of a between_process.py report: the largest difference
    of each matrix key between two scorings of the same weights in separate processes."""
    path = repo_path(path)
    if not path.exists():
        raise FileNotFoundError(f"Between-process differences not found: {path}. Run `python -m "
                                "flash_lips.scripts.evaluation.between_process` (DA-03) for them.")
    return {k: float(v) for k, v in json.loads(path.read_text(encoding="utf-8"))["between"].items()}


def counted_metrics(select: dict, test: dict, rule: str = RULE_2026_12_09,
                    between: Optional[Dict[str, float]] = None) -> Tuple[List[Metric], Dict[str, str]]:
    """The metrics that count under a version of the rule, and why each other judged metric
    does not.

    between: the 2026-12-14 rule's between-process differences (load_between), by matrix key;
    the 2026-12-09 rule takes EX-23's (BETWEEN_PROCESS) and checks its thresholds against
    EX-23's printed ones.

    Raises:
        ValueError: an unknown rule, or between given to the 2026-12-09 rule or missing for the
            2026-12-14 one; a metric has no verdict on the test clip, no family or JSON path, no
            between-process difference, or under the 2026-12-09 rule a tie threshold that does
            not round to EX-23's printed one; the matrix's family of a metric differs from
            mouth_metrics'; or the 2026-12-14 rule's matrix has not read one of its image
            readings.
    """
    if rule not in RULES:
        raise ValueError(f"Unknown rule {rule!r}: one of {', '.join(RULES)}")
    if rule == RULE_2026_12_09 and between is not None:
        raise ValueError("The 2026-12-09 rule takes EX-23's between-process differences, not a measured file")
    if rule == RULE_2026_12_14:
        if between is None:
            raise ValueError("The 2026-12-14 rule needs the between-process differences measured with its clip "
                             "(--between-process; between_process.py)")
        unread = [k for k in IMAGE_READINGS if k not in select["verdicts"]]
        if unread:
            raise ValueError(f"The selection matrix ({select['clip']['directory']}) has not read {unread}: the "
                             "2026-12-14 rule needs a matrix from validity.py's revision that reads them")
    beside = BESIDE_BY_RULE[rule]
    floors = select["noise_floor"]["full"]["metrics"]
    paths = _report_paths()
    code_family = {key: family for key, _, family in MM.METRICS}
    out, left_out = [], {}
    for key, v in select["verdicts"].items():
        if key in beside:
            left_out[key] = "reported beside the pick (DA-03)"
            continue
        if key in SELF_ONLY:
            left_out[key] = "self-driven only: not in the cross report"
            continue
        if key not in test["verdicts"]:
            raise ValueError(f"{key} has a verdict on the selection clip and none on the test clip")
        verdicts = {"selection": v["verdict"], "test": test["verdicts"][key]["verdict"]}
        failed = [clip for clip, vd in verdicts.items() if vd == "fails" and key not in AMENDED_PASS]
        if failed:
            left_out[key] = "fails on " + " and ".join(f"the {c} clip" for c in failed)
            continue
        matrix_family = select["metrics"][key]["family"]
        if key in IMAGE_READINGS:
            if matrix_family not in ("", IMAGE_FAMILY):
                raise ValueError(f"{key}: the matrix ranks it in {matrix_family!r}; the rule in {IMAGE_FAMILY!r}")
            (block, name), family = IMAGE_READINGS[key], IMAGE_FAMILY
        elif key in paths:
            block, name = paths[key]
            if matrix_family != code_family.get(key):
                raise ValueError(f"{key}: the matrix ranks it in {matrix_family!r}, mouth_metrics in "
                                 f"{code_family.get(key)!r}")
            family = matrix_family
        else:
            if matrix_family:
                raise ValueError(f"{key} has a family in the matrix ({matrix_family}) and no path in "
                                 "mouth_metrics.REPORTED")
            block, name, family = EX21_BLOCK, key, EX21_FAMILY
        if family not in FAMILIES:
            raise ValueError(f"No family for {key}")
        floor = float(floors[key]["half_width"])
        if key in WHOLE_FRAMES:
            floor = max(floor, 1.0)
        if rule == RULE_2026_12_09:
            spread = BETWEEN_PROCESS[key]
            threshold = floor + spread
            printed = PRINTED_TIE[key]
            if not math.isclose(threshold, printed, rel_tol=PRINTED_TIE_RTOL, abs_tol=PRINTED_TIE_ATOL):
                raise ValueError(f"{key}: threshold {threshold:.5g} (floor {floor:.5g} + {spread}) does not round "
                                 f"to EX-23's printed {printed}")
        else:
            if key not in between:
                raise ValueError(f"{key}: no between-process difference in the measured file")
            spread = between[key]
            threshold = floor + spread
        out.append(Metric(key, select["metrics"][key]["label"], family, direction_of(key), block, name,
                          floor, spread, threshold))
    # The leak readings take the verdict and the threshold of the metric they are made of
    for base in LEAK:
        m = next((m for m in out if m.key == base), None)
        if m is None:
            left_out[base + "_edited"] = f"its metric ({base}) does not count"
            continue
        leak_dir = "leak_distance" if m.direction == "distance" else "leak_corr"
        out.append(replace(m, key=base + "_edited", label=m.label + " vs edited", family="leakage",
                           direction=leak_dir, name=m.name + "_edited"))
    return out, left_out


def with_floors(metrics: Sequence[Metric], matrix: dict) -> List[Metric]:
    """The metrics with another clip's tie thresholds: that clip's floor (its matrix) plus the
    metric's between-process difference, as the rule took it for the selection clip. A leak
    reading takes its base metric's floor, as on the selection clip.

    Raises:
        KeyError: the matrix has no floor for a metric.
    """
    floors = matrix["noise_floor"]["full"]["metrics"]
    out = []
    for m in metrics:
        base = m.key[:-len("_edited")] if m.family == "leakage" and m.key.endswith("_edited") else m.key
        if base not in floors:
            raise KeyError(f"{base}: no floor in the matrix of {matrix['clip']['directory']}")
        floor = float(floors[base]["half_width"])
        if base in WHOLE_FRAMES:
            floor = max(floor, 1.0)
        out.append(replace(m, floor=floor, threshold=floor + m.between))
    return out


# --------------------------------------------------------------------------- the runs and their reports

@dataclass(frozen=True)
class Run:
    """A scored run, as the committed list (docs/tickets/leaderboard_runs.json) gives it."""
    label: str                      # short label; a checkpoint is named label:tag
    name: str                       # plain name (docs/tickets/OVERVIEW.md, "How models are named")
    folder: str                     # the run folder on the trainers
    recipe: str                     # runs of one recipe differ by seed alone
    seed: int
    scores: Path                    # {tag: stage1 report} JSON on obama_bench_select
    train_log: Optional[Path]       # the run's train.log on the laptop, if fetched
    same: Tuple[Tuple[str, str], ...] = ()      # tags that hold the same weights (the second is the copy)
    left_out: Dict[str, str] = field(default_factory=dict)  # tags not in the score file: why


def load_runs(path: Path = RUNS) -> List[Run]:
    """The runs of the committed list; paths in it are relative to the repository."""
    path = repo_path(path)
    if not path.exists():
        raise FileNotFoundError(f"Run list not found: {path}")
    spec = json.loads(path.read_text(encoding="utf-8"))
    runs = []
    for r in spec["runs"]:
        same = tuple(tuple(pair) for pair in r.get("same", ()))
        if any(len(pair) != 2 for pair in same):
            raise ValueError(f"{r['label']}: each `same` entry is a pair of tags, got {same}")
        log = r.get("train_log")
        runs.append(Run(r["label"], r["name"], r["folder"], r["recipe"], int(r["seed"]), Path(r["scores"]),
                        Path(log) if log else None, same, dict(r.get("left_out", {}))))
    labels = [r.label for r in runs]
    if len(set(labels)) != len(labels):
        raise ValueError(f"{path}: run labels repeat: {labels}")
    return runs


@dataclass
class Entry:
    run: str
    tag: str
    report: dict

    @property
    def name(self) -> str:
        return f"{self.run}:{self.tag}"


def md5(path: Path) -> str:
    return hashlib.md5(repo_path(path).read_bytes()).hexdigest()


def load_scores(specs: Sequence[Tuple[str, Path]]) -> Tuple[List[Entry], Dict[str, str]]:
    """The reports of (run label, score file) pairs, and each file's path and MD5 by run."""
    entries, digests = [], {}
    for run, path in specs:
        p = repo_path(path)
        if not p.exists():
            raise FileNotFoundError(f"Score file not found: {p}")
        raw = p.read_bytes()
        digests[run] = f"{path} (MD5 {hashlib.md5(raw).hexdigest()})"
        for tag, report in json.loads(raw).items():
            entries.append(Entry(run, tag, report))
    names = [e.name for e in entries]
    if len(set(names)) != len(names):
        raise ValueError("Two reports share a run:tag")
    return entries, digests


def value(entry: Entry, block: str, name: str, mode: str = "cross") -> float:
    """A reading of a report. Raises KeyError when it is missing, ValueError when not finite:
    the rule does not say how to rank an undefined reading (DA-03)."""
    try:
        v = entry.report[mode][block][name]
    except KeyError:
        raise KeyError(f"{entry.name}: no {mode}.{block}.{name} in its report") from None
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f"{entry.name}: {mode}.{block}.{name} is {v}")
    return v


def check_entries(entries: Sequence[Entry], select: dict, read_as: Sequence[str] = ()) -> List[str]:
    """Every report is of the selection clip, cross-driven by the same driver.

    read_as: other clips whose reports are ranked with the selection clip's thresholds: the
    same frames prepared another way (another alignment), whose own matrix has not been
    run. The report says so.

    Raises:
        ValueError: a report is of another clip or length, or the drivers differ.
    """
    clip_name = Path(select["clip"]["directory"].replace("\\", "/")).name
    accepted = {clip_name, *read_as}
    seen = set()
    for e in entries:
        c = e.report["clip"]
        name = Path(c["directory"].replace("\\", "/")).name
        if name not in accepted or c["frames"] != select["clip"]["frames"]:
            raise ValueError(f"{e.name} is scored on {c['directory']} ({c['frames']} frames), not {clip_name} "
                             f"({select['clip']['frames']}): the thresholds are that clip's")
        if e.report["cross"]["frames"] != c["frames"]:
            raise ValueError(f"{e.name}: cross section has {e.report['cross']['frames']} frames")
        seen.add(name)
    drivers = {e.report["cross"].get("driver") for e in entries}
    if len(drivers) != 1:
        raise ValueError(f"Reports are cross-driven by different drivers: {drivers}")
    notes = [f"{len(entries)} reports, all of `{' / '.join(sorted(seen))}` ({select['clip']['frames']} frames), "
             f"driver: {drivers.pop()}"]
    for name in sorted(seen - {clip_name}):
        notes.append(f"`{name}` is ranked with `{clip_name}`'s thresholds: its own matrix has not been run")
    return notes


# --------------------------------------------------------------------------- the ranking

def rank(bad: np.ndarray, threshold: float, method: str) -> np.ndarray:
    """Ranks (1 best) of badness values. 'threshold': 1 + the number better by more than the
    threshold; 'midrank': that plus half the number tied within it; 'plain': average ranks of
    the values, no threshold."""
    diff = bad[None, :] - bad[:, None]          # [i, j] = bad_j - bad_i
    better = (diff < -threshold).sum(1)
    if method == "threshold":
        return 1.0 + better
    if method == "midrank":
        tied = (np.abs(diff) <= threshold).sum(1) - 1
        return 1.0 + better + 0.5 * tied
    if method == "plain":
        less = (diff < 0).sum(1)
        equal = (diff == 0).sum(1) - 1
        return 1.0 + less + 0.5 * equal
    raise ValueError(f"Unknown ranking method {method!r}")


def score(entries: Sequence[Entry], metrics: Sequence[Metric], method: str = "threshold",
          drop_all_tied: bool = False) -> dict:
    """Each checkpoint's ranks, family scores and final score, and the order (best first).

    Raises:
        ValueError: a family is left with no metric.
    """
    names = [e.name for e in entries]
    values = {m.key: np.array([value(e, m.block, m.name) for e in entries]) for m in metrics}
    ranks: Dict[str, np.ndarray] = {}
    for m in metrics:
        r = rank(m.badness(values[m.key]), m.threshold, method)
        if drop_all_tied and np.all(r == r[0]):
            continue
        ranks[m.key] = r
    fam = {}
    for f in FAMILIES:
        keys = [m.key for m in metrics if m.family == f and m.key in ranks]
        if not keys:
            raise ValueError(f"Family {f} has no metric")
        fam[f] = np.mean([ranks[k] for k in keys], axis=0)
    final = np.mean([fam[f] for f in FAMILIES], axis=0)
    order = np.argsort(final, kind="stable")
    return {"names": names, "values": values, "ranks": ranks, "family": fam, "final": final, "order": order}


def pairwise(res: dict, metrics: Sequence[Metric]) -> dict:
    """Not the rule: each pair compared head to head. A checkpoint wins a family against another
    when it is better beyond the threshold on more of the family's metrics; it wins the pair on a
    majority of families. Copeland score = pairs won - pairs lost."""
    n = len(res["names"])
    bad = {m.key: m.badness(res["values"][m.key]) for m in metrics}
    fam_wins = np.zeros((n, n), int)
    for f in FAMILIES:
        ms = [m for m in metrics if m.family == f]
        w = sum((bad[m.key][:, None] < bad[m.key][None, :] - m.threshold).astype(int) for m in ms)
        fam_wins += (w > w.T).astype(int)
    won = fam_wins > fam_wins.T
    copeland = won.sum(1) - won.T.sum(1)
    order = np.argsort(-copeland, kind="stable")
    condorcet = [res["names"][i] for i in range(n) if won[i].sum() == n - 1]
    return {"copeland": copeland, "order": order, "condorcet": condorcet}


def places(scores: np.ndarray, higher_better: bool = False) -> np.ndarray:
    """Each checkpoint's place: 1 + the number with a better score (equal scores share a place)."""
    s = -np.asarray(scores, float) if higher_better else np.asarray(scores, float)
    return 1 + (s[None, :] < s[:, None]).sum(1)


def variants(entries: Sequence[Entry], metrics: Sequence[Metric], same: Sequence[Tuple[str, str]] = (),
             without: Sequence[str] = (), blur_trial: Optional[float] = None,
             image_trial: Sequence[Metric] = ()) -> Dict[str, dict]:
    """The rule's variants (score() results by label). image_trial: image_trial_metrics(),
    added to the metrics in one more variant."""
    out = {
        "mid-rank (ties share half a place)": score(entries, metrics, "midrank"),
        "plain ranks, no threshold": score(entries, metrics, "plain"),
        "metrics on which all tie dropped": score(entries, metrics, drop_all_tied=True),
        "EX-21's opening r and spread ratio in motion": score(
            entries, [replace(m, family="motion") if m.key in ("opening_corr", "opening_std_ratio") else m
                      for m in metrics]),
    }
    if same:
        dropped = {b for _, b in same}
        kept = [e for e in entries if e.name not in dropped]
        out["duplicates dropped (" + ", ".join(sorted(dropped)) + ")"] = score(kept, metrics)
    if without:
        names = {e.name for e in entries}
        unknown = set(without) - names
        if unknown:
            raise ValueError(f"Unknown checkpoints to leave out: {unknown}")
        kept = [e for e in entries if e.name not in set(without)]
        out["without " + ", ".join(without)] = score(kept, metrics)
    if blur_trial is not None:
        out[blur_trial_label(blur_trial)] = score(entries, list(metrics) + [blur_trial_metric(blur_trial)])
    if image_trial:
        counted = {m.key for m in metrics}
        if counted & {m.key for m in image_trial}:
            raise ValueError("The image trial's readings are already counted: it is for the 2026-12-09 rule")
        out[image_trial_label(image_trial)] = score(entries, list(metrics) + list(image_trial))
    return out


def blur_trial_label(threshold: float) -> str:
    return f"blur σ in appearance, trial threshold {threshold:g} px (not the rule)"


def image_trial_label(image_trial: Sequence[Metric]) -> str:
    t = {m.key: m.threshold for m in image_trial}
    return (f"sharpness ratio (trial threshold {t['sharpness_ratio']:g}) and seam ΔE inside (threshold "
            f"{t['de_inside']:.3g}) in appearance (not the rule)")


# The readings reported beside the pick, not ranked: label -> (mode, block, key in block)
BESIDE_READINGS: Dict[str, Tuple[str, str, str]] = {
    "cross Sync-C": ("cross", "sync", "lse_c"), "cross Sync-D": ("cross", "sync", "lse_d"),
    "cross offset": ("cross", "sync", "offset"),
    "cross spread ratio": ("cross", "mouth", "opening_std_ratio"),
    "cross opening r": ("cross", "mouth", "opening_corr"),
    "cross MP spread": ("cross", "mouth_mediapipe", "opening_std_ratio"),
    "cross seam dE in": ("cross", "seam", "de_inside"),
    "self PSNR": ("self", "image", "psnr"), "self SSIM": ("self", "image", "ssim"),
    "self LPIPS": ("self", "image", "lpips"), "self PSNR mouth": ("self", "image", "psnr_mouth"),
    "self LPIPS mouth": ("self", "image", "lpips_mouth"),
    "self SSIM mask": ("self", "mouth_appearance", "ssim_mask"),
    "self Sync-C": ("self", "sync", "lse_c"),
}


def reading(report: dict, mode: str, block: str, name: str) -> Optional[float]:
    """A reading of a report, None where the report has none."""
    v = report.get(mode, {}).get(block, {}).get(name)
    return None if v is None else float(v)


def beside(entry: Entry) -> Dict[str, Optional[float]]:
    """The readings reported beside the pick, not ranked (None where the report has none)."""
    return {label: reading(entry.report, *path) for label, path in BESIDE_READINGS.items()}


# --------------------------------------------------------------------------- the report

def fmt(x, nd=3) -> str:
    if x is None:
        return "-"
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return f"{x:.{nd}f}"


def top_table(res: dict, n: int) -> List[str]:
    lines = ["| # | Checkpoint | Final | Shape | Motion | Appearance | Leakage |", "|---|---|---|---|---|---|---|"]
    for pos, i in enumerate(res["order"][:n], 1):
        lines.append(f"| {pos} | `{res['names'][i]}` | **{res['final'][i]:.2f}** | "
                     + " | ".join(f"{res['family'][f][i]:.2f}" for f in FAMILIES) + " |")
    return lines


def report(entries: Sequence[Entry], metrics: Sequence[Metric], left_out: Dict[str, str], digests: Dict[str, str],
           select: dict, test: dict, matrix_paths: Tuple[Path, Path], pairs: Sequence[Tuple[str, str]],
           main_res: dict, alts: Dict[str, dict], per_run: bool, top: int, preface: Optional[str],
           read_as: Sequence[str] = (), rule: str = RULE_2026_12_09, between_path: Optional[Path] = None) -> str:
    """The Markdown report of a pick under a version of the rule (between_path: the 2026-12-14
    rule's between-process differences)."""
    by_name = {e.name: e for e in entries}
    idx = {n: i for i, n in enumerate(main_res["names"])}
    lines: List[str] = []
    w = lines.append
    w("# DA-03's pick: " + ", ".join(digests))
    w("")
    if preface:
        w(preface.strip())
        w("")
    w("## Inputs")
    w("")
    for run, d in digests.items():
        w(f"- `{run}`: {d}")
    w(f"- Selection matrix: `{matrix_paths[0]}` (commit `{select['revision']['commit'][:7]}`, "
      f"{select['clip']['frames']} frames); test-clip matrix: `{matrix_paths[1]}` "
      f"(commit `{test['revision']['commit'][:7]}`).")
    w(f"- JSON paths and families: those of `mouth_metrics` ({Path(MM.__file__).name}).")
    w(f"- The rule as set on {rule} (DA-03)" + (f"; between-process differences: `{between_path}`." if between_path
                                               else "; between-process differences: EX-23's."))
    for n in check_entries(entries, select, read_as):
        w(f"- {n}.")
    w("")
    best = main_res["order"][0]
    w("## The pick")
    w("")
    w(f"**`{main_res['names'][best]}`**, final score {main_res['final'][best]:.2f} (mean of the four family "
      "scores; each family score is its metrics' mean rank of " + str(len(entries)) + ", 1 best).")
    w("")
    lines += top_table(main_res, top)
    w("")
    gap = main_res["final"][main_res["order"][1]] - main_res["final"][best]
    w(f"Gap from the first to the second: {gap:.2f}.")
    if pairs:
        w("")
        w("**The same weights scored twice** (generated and scored in separate processes), in the pooled ranking:")
        w("")
        w("| Pair | Final | Shape | Motion | Appearance | Leakage | Largest metric difference (x threshold) |")
        w("|---|---|---|---|---|---|---|")
        for a, b in pairs:
            ia, ib = idx[a], idx[b]
            worst = max(((abs(main_res["values"][m.key][ia] - main_res["values"][m.key][ib]) / m.threshold, m.key)
                         for m in metrics))
            w(f"| `{a}` / `{b}` | {main_res['final'][ia]:.2f} / {main_res['final'][ib]:.2f} | "
              + " | ".join(f"{main_res['family'][f][ia]:.2f} / {main_res['family'][f][ib]:.2f}" for f in FAMILIES)
              + f" | {worst[0]:.2f} ({worst[1]}) |")
    w("")
    w("**Head to head** among the first three: the metrics on which one is better than the other by more than "
      "the threshold (first / second / tied), by family.")
    w("")
    w("| Pair | " + " | ".join(FAMILIES) + " | All |")
    w("|---|" + "---|" * (len(FAMILIES) + 1))
    top3 = list(main_res["order"][:3])
    for a_pos in range(len(top3)):
        for b_pos in range(a_pos + 1, len(top3)):
            ia, ib = top3[a_pos], top3[b_pos]
            cells = []
            for f in FAMILIES + ("all",):
                c = np.zeros(3, int)
                for m in metrics:
                    if f != "all" and m.family != f:
                        continue
                    ba, bb = m.badness(main_res["values"][m.key][[ia, ib]])
                    c[0 if ba < bb - m.threshold else 1 if bb < ba - m.threshold else 2] += 1
                cells.append(f"{c[0]} / {c[1]} / {c[2]}")
            w(f"| `{main_res['names'][ia]}` vs `{main_res['names'][ib]}` | " + " | ".join(cells) + " |")
    w("")
    w("## Data notes")
    w("")
    tied_all = [m.key for m in metrics if len(set(main_res["ranks"][m.key].tolist())) == 1]
    w("- No counted reading is missing or non-finite in any report (the rule stops on one).")
    w(f"- Metrics on which every checkpoint ties (rank 1 for all): {', '.join(f'`{k}`' for k in tied_all) or 'none'}.")
    w("- The driver's own reading against the edited frame (`*_driver_edited`), the level an output reaches with "
      "no leak, over the reports (it varies only by the scoring process):")
    w("")
    w("  | Leak reading | Driver's own: min to max | Spread / threshold |")
    w("  |---|---|---|")
    for m in metrics:
        if m.family != "leakage":
            continue
        name = m.name[:-len("_edited")] + "_driver_edited"
        v = np.array([value(e, m.block, name) for e in entries])
        w(f"  | `{m.key}` | {v.min():.4f} to {v.max():.4f} | {(v.max() - v.min()) / m.threshold:.2f} |")
    sig = {e.name: e.report["cross"].get(BLUR_BLOCK, {}).get(BLUR_NAME) for e in entries}
    vals = [v for v in sig.values() if v is not None]
    if vals:
        soft = sorted((n for n, v in sig.items() if v is not None and v > 1.5), key=lambda n: -sig[n])
        w("")
        w(f"- The mouth's equivalent blur (`cross.{BLUR_BLOCK}.{BLUR_NAME}`): {min(vals):.2f} to {max(vals):.2f} px. "
          "EX-23's reading rule: the landmark and blendshape metrics move under blur of σ 2-4 px. Above 1.5 px: "
          + (", ".join(f"`{n}` ({sig[n]:.2f})" for n in soft) or "none") + ".")
    w("")
    w("## Beside the pick (not ranked)")
    w("")
    gt = entries[0].report["ground_truth"]["sync"]
    w(f"The clip's own ground truth: Sync-C {gt['lse_c']:.2f}, Sync-D {gt['lse_d']:.2f}. Cross-driven there is no "
      "image target: the image metrics are the self-driven ones, against this clip's ground truth.")
    w("")
    cols = list(beside(entries[0]).keys())
    w("| Checkpoint | " + " | ".join(cols) + " |")
    w("|---|" + "---|" * len(cols))
    for i in main_res["order"][:top]:
        b = beside(by_name[main_res["names"][i]])
        w(f"| `{main_res['names'][i]}` | " + " | ".join(fmt(b[c], 4 if "LPIPS" in c else 3) for c in cols) + " |")
    w("")
    w("## Under other readings")
    w("")
    w("| Reading | First | Second | Third | Gap 1-2 | Main pick's place |")
    w("|---|---|---|---|---|---|")
    main_name = main_res["names"][best]
    for label, res in alts.items():
        o = res["order"]
        place = [res["names"][i] for i in o].index(main_name) + 1 if main_name in res["names"] else "-"
        w(f"| {label} | " + " | ".join(f"`{res['names'][i]}` ({res['final'][i]:.2f})" for i in o[:3])
          + f" | {res['final'][o[1]] - res['final'][o[0]]:.2f} | {place} |")
    pw = pairwise(main_res, metrics)
    w("")
    w("**Not the rule: a pairwise reading.** Each pair of checkpoints is compared head to head: a family goes to "
      "the one better beyond the threshold on more of its metrics, the pair to the one with more families. "
      "Copeland score (pairs won - lost), first three: "
      + ", ".join(f"`{main_res['names'][i]}` ({pw['copeland'][i]:+d})" for i in pw["order"][:3])
      + f"; the rule's pick: {pw['copeland'][best]:+d}. "
      + (f"`{pw['condorcet'][0]}` beats every other checkpoint head to head." if pw["condorcet"]
         else "No checkpoint beats every other head to head."))
    if per_run:
        w("")
        w("## Each run alone")
        for run in dict.fromkeys(e.run for e in entries):
            sub = [e for e in entries if e.run == run]
            res = score(sub, metrics)
            w("")
            w(f"### {run} ({len(sub)} checkpoints)")
            w("")
            lines.extend(top_table(res, min(5, len(sub))))
    w("")
    w("## How the reading was made")
    w("")
    for line in METHOD + METHOD_BY_RULE[rule]:
        w(f"- {line}")
    w("")
    w("## The metrics that count")
    w("")
    w("Tie threshold = the selection clip's floor (matrix) + the largest between-process difference ("
      + ("EX-23's" if rule == RULE_2026_12_09 else "measured with this clip") + "); a leak reading takes its metric's.")
    w("")
    w("| Family | Metric | Matrix key | JSON path | Direction | Floor | Between processes | Tie threshold | "
      "Range over the checkpoints | Distinct places |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for f in FAMILIES:
        for m in (m for m in metrics if m.family == f):
            v = main_res["values"][m.key]
            r = main_res["ranks"][m.key]
            w(f"| {f} | {m.label} | `{m.key}` | `{m.path}` | {DIRECTIONS[m.direction][0]} | {m.floor:.4g} | "
              f"{m.between:.4g} | {m.threshold:.4g} | {v.min():.4g} to {v.max():.4g} | {len(set(r.tolist()))} |")
    w("")
    w("Left out:")
    w("")
    for k, why in left_out.items():
        w(f"- `{k}`: {why}")
    w("")
    w("## Every checkpoint")
    w("")
    w("| Place | Checkpoint | Final | Shape | Motion | Appearance | Leakage |")
    w("|---|---|---|---|---|---|---|")
    for pos, i in enumerate(main_res["order"], 1):
        w(f"| {pos} | `{main_res['names'][i]}` | {main_res['final'][i]:.2f} | "
          + " | ".join(f"{main_res['family'][f][i]:.2f}" for f in FAMILIES) + " |")
    return "\n".join(lines) + "\n"


def dump(metrics: Sequence[Metric], left_out: Dict[str, str], main_res: dict, alts: Dict[str, dict],
         rule: str = RULE_2026_12_09) -> dict:
    """Every value, rank and score of a pick, for --json."""
    return {
        "rule": rule,
        "metrics": [{**m.__dict__, "path": m.path} for m in metrics],
        "left_out": left_out,
        "checkpoints": {n: {"final": float(main_res["final"][i]),
                            "family": {f: float(main_res["family"][f][i]) for f in FAMILIES},
                            "ranks": {k: float(r[i]) for k, r in main_res["ranks"].items()},
                            "values": {k: float(v[i]) for k, v in main_res["values"].items()}}
                        for i, n in enumerate(main_res["names"])},
        "order": [main_res["names"][i] for i in main_res["order"]],
        "alternatives": {k: [r["names"][i] for i in r["order"][:10]] for k, r in alts.items()},
    }


# --------------------------------------------------------------------------- the command line

def parse_specs(specs: Sequence[str]) -> List[Tuple[str, Path]]:
    out = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Expected run_label=path, got {spec}")
        run, path = spec.split("=", 1)
        out.append((run, cli_path(path)))
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m flash_lips.scripts.evaluation.pick", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", nargs="*", help="run_label=path to a {tag: stage1 report} JSON")
    ap.add_argument("--runs", type=cli_path,
                    help=f"a run list (as {RUNS}): its score files and same-weight pairs, before any given")
    ap.add_argument("--select-matrix", type=cli_path, default=SELECT_MATRIX,
                    help="EX-23's matrix on the selection clip (default relative to the repository)")
    ap.add_argument("--test-matrix", type=cli_path, default=TEST_MATRIX,
                    help="EX-23's matrix on the test clip (default relative to the repository)")
    ap.add_argument("--same", action="append", default=[],
                    help="run:tag=run:tag, the same weights under two names (the second is dropped in the "
                         "deduplicated variant; the pair measures the final score's scoring noise)")
    ap.add_argument("--also-without", action="append", default=[],
                    help="run:tag to leave out in one more variant (e.g. a degenerate output)")
    ap.add_argument("--rule", choices=RULES, default=RULE_2026_12_09,
                    help=f"the version of the rule (DA-03; default {RULE_2026_12_09}, as Oliver set it). "
                         f"{RULE_2026_12_14} also ranks the lips' sharpness and the seam's colour, and needs "
                         "--between-process and matrices that read the sharpness")
    ap.add_argument("--between-process", type=cli_path,
                    help=f"the {RULE_2026_12_14} rule's between-process differences, measured with the clip "
                         "(between_process.py)")
    ap.add_argument("--blur-trial", type=float, nargs="?", const=BLUR_TRIAL_THRESHOLD, default=None, metavar="PX",
                    help="one more variant: the mouth's blur σ in appearance at this trial tie threshold "
                         f"(default {BLUR_TRIAL_THRESHOLD} px; not the rule)")
    ap.add_argument("--image-trial", type=float, nargs="?", const=IMAGE_TRIAL_THRESHOLD, default=None,
                    metavar="RATIO",
                    help=f"one more variant of the {RULE_2026_12_09} rule: the lips' sharpness ratio at this trial "
                         f"tie threshold (default {IMAGE_TRIAL_THRESHOLD}) and the seam ΔE inside at its matrix "
                         "threshold in appearance (not the rule)")
    ap.add_argument("--thresholds-for", action="append", default=[], metavar="CLIP",
                    help="also rank reports of this clip (its directory's name) with the selection clip's thresholds: "
                         "the same frames prepared another way, e.g. obama_bench_select_stable; the report says so")
    ap.add_argument("--per-run", action="store_true", help="also rank each run alone")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--preface", type=Path, help="Markdown inserted after the title (a reading of the result)")
    ap.add_argument("--out", type=Path, help="Markdown report")
    ap.add_argument("--json", type=Path, help="every value, rank and score")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    # The help and the report hold σ and Δ, which a Windows console's code page cannot print
    sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    specs: List[Tuple[str, Path]] = []
    same: List[Tuple[str, str]] = []
    if args.runs:
        for run in load_runs(args.runs):
            specs.append((run.label, run.scores))
            same += [(f"{run.label}:{a}", f"{run.label}:{b}") for a, b in run.same]
    specs += parse_specs(args.scores)
    if not specs:
        raise SystemExit("No score files: give run_label=path arguments or --runs")
    for s in args.same:
        a, b = s.split("=", 1)
        same.append((a, b))

    select, test = load_matrix(args.select_matrix), load_matrix(args.test_matrix)
    between = load_between(args.between_process) if args.between_process else None
    metrics, left_out = counted_metrics(select, test, args.rule, between)
    image_trial = image_trial_metrics(select, args.image_trial) if args.image_trial is not None else ()
    entries, digests = load_scores(specs)
    names = {e.name for e in entries}
    for a, b in same:
        if a not in names or b not in names:
            raise ValueError(f"Same weights {a}={b}: unknown checkpoint")

    main_res = score(entries, metrics)
    alts = variants(entries, metrics, same, args.also_without, args.blur_trial, image_trial)
    text = report(entries, metrics, left_out, digests, select, test, (args.select_matrix, args.test_matrix), same,
                  main_res, alts, args.per_run, args.top,
                  args.preface.read_text(encoding="utf-8") if args.preface else None, args.thresholds_for,
                  args.rule, args.between_process)
    best = main_res["order"][0]
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}: pick {main_res['names'][best]} ({main_res['final'][best]:.2f})")
    else:
        print(text)
    if args.json:
        args.json.write_text(json.dumps(dump(metrics, left_out, main_res, alts, args.rule), indent=1),
                             encoding="utf-8")


if __name__ == "__main__":
    main()
