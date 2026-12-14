"""
Every scored Stage 1 checkpoint on one page (docs/tickets/leaderboard.html), sortable by any
metric: DA-03's rule (pick.py) and the competing readings of it, the key raw readings, and any
of the counted metrics on demand. A second tab holds the checkpoints scored on the test clip.

The page is self-contained (its data in a script tag), opens from the disk, and records the
score files' MD5s and the commit of the code that made it.

The rule's version is pick.py's (--rule; DA-03): 2026-12-09, the default, or 2026-12-14, which
also ranks the lips' sharpness ratio and the seam ΔE inside the hole's edge in appearance and
takes its tie thresholds' between-process term from a between_process.py result
(--between-process). The page names the version, and the between-process file with its MD5.

    python -m flash_lips.scripts.evaluation.leaderboard
    python -m flash_lips.scripts.evaluation.leaderboard --runs docs/tickets/leaderboard_runs.json \\
        --out docs/tickets/leaderboard.html
    # The 2026-12-14 rule, with a framing's own matrices and between-process differences
    python -m flash_lips.scripts.evaluation.leaderboard --rule 2026-12-14 \\
        --select-matrix <the framing's selection matrix.json> --test-matrix <its test matrix.json> \\
        --between-process <between_process.json>

A newly scored run is one entry in the run list (docs/tickets/leaderboard_runs.json): its
{tag: stage1 report} JSON on obama_bench_select (a scoring job's per-tag reports merged), its
train.log for the named checkpoints' epochs, and the tags that hold the same weights.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import pick as P

OUT = Path("docs/tickets/leaderboard.html")
_TEMPLATE = Path(__file__).with_name("leaderboard_page.html")
_PLACEHOLDER = "__DATA__"
# The sources whose commit the page records
SOURCES = ("scripts/evaluation/leaderboard.py", "scripts/evaluation/leaderboard_page.html",
           "scripts/evaluation/pick.py", "scripts/evaluation/mouth_metrics.py")
# Significant digits of the values embedded in the page
DIGITS = 7

# Page directions: what ranks best. "one": nearest 1; "zero": nearest 0.
PAGE_DIRECTION = {"ratio": "one", "corr": "high", "distance": "low", "recall": "high", "lag": "zero",
                  "leak_corr": "low", "leak_distance": "high"}

# Named checkpoints whose epoch train.log records at their last save
_NAMED = ("best", "best_sync", "ema_best", "ema_best_sync", "final")
_EPOCH_LINE = re.compile(r"stage1_trainer - INFO - Epoch (\d+)/\d+")
_SAVED_LINE = re.compile(r"Saved Visual Editor checkpoint to .*[/\\]visual_editor_(" + "|".join(_NAMED) + r")\.pt")
_EMA_EPOCH = re.compile(r"ema_epoch(\d+)")
_LATEST = re.compile(r"(ema_)?latest_epoch(\d+)")


@dataclass(frozen=True)
class Column:
    key: str
    label: str
    group: str
    direction: str        # high, low, one, zero, text
    digits: int
    about: str            # the header's tooltip


# The raw readings shown by default: (source, key, page label, direction, digits). Source
# "beside" is pick.BESIDE_READINGS, "metric" a counted metric (its path, and its direction in
# place of the empty one here), "blur" the mouth's blur σ.
RAW: Tuple[Tuple[str, str, str, str, int], ...] = (
    ("beside", "cross Sync-C", "Sync-C", "high", 2),
    ("beside", "cross Sync-D", "Sync-D", "low", 2),
    ("beside", "cross spread ratio", "spread ratio (FAN)", "one", 3),
    ("metric", "opening_corr", "opening r (FAN)", "", 3),
    ("metric", "opening_corr_edited", "r with the edited frame (FAN)", "", 3),
    ("beside", "cross MP spread", "spread ratio (MediaPipe)", "one", 3),
    ("blur", P.BLUR_NAME, "mouth blur σ (px)", "low", 3),
    ("metric", "lip_de", "lip ΔE", "", 2),
    ("metric", "teeth_corr", "teeth r", "", 3),
    ("metric", "cavity_ratio", "cavity ratio", "", 3),
    ("beside", "cross seam dE in", "seam ΔE inside", "low", 2),
    ("beside", "self Sync-C", "self Sync-C", "high", 2),
    ("beside", "self PSNR", "self PSNR (dB)", "high", 2),
    ("beside", "self LPIPS", "self LPIPS", "low", 4),
)

SYSTEMS = (
    ("midrank", "Mid-rank", "low",
     "the rule with checkpoints tied within a metric's threshold sharing the tied places (rank + half the number "
     "tied)."),
    ("plain", "Plain ranks", "low",
     "the rule without tie thresholds: each metric ranks the raw values (equal values share a place)."),
    ("copeland", "Copeland (pairwise)", "high",
     "each pair head to head: a family goes to the checkpoint better beyond the threshold on more of its "
     "metrics, the pair to the one with more families; score = pairs won − pairs lost (highest best)."),
    ("blur", "Blur σ trial", "low",
     "the rule with the mouth's blur σ as one more appearance metric at a tie threshold of {t:g} px. A trial "
     "threshold, not the rule: EX-23's matrix gives blur σ no floor yet (DA-03)."),
)
# How the rule scores, in every version; rule_about() adds what the version ranks and where its
# tie thresholds come from (pick.METHOD_BY_RULE)
RULE_ABOUT = ("each counted metric ranks the checkpoints (rank = 1 + the number better beyond its tie threshold); "
              "a family's score is its metrics' mean rank; the final score is the mean of the four family scores "
              "(lowest best).")


def rule_about(rule: str, between_path: Optional[str] = None) -> str:
    """The rule's description on the page under a version (pick.RULES). between_path: the
    between-process file its tie thresholds take their between-process term from, as the page
    names it (the 2026-12-14 rule's)."""
    text = " ".join((RULE_ABOUT,) + P.METHOD_BY_RULE[rule])
    if between_path is not None:
        text += f" The between-process differences are read from {between_path}."
    return text


def repo_relative(path: Path) -> str:
    p = P.repo_path(path)
    try:
        return p.relative_to(P._REPO_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def named_epochs(train_log: Path) -> Dict[str, int]:
    """The epoch (0-based, as ema_epochNNN counts) of each named checkpoint's last save in a
    Stage 1 train.log."""
    epoch, named = None, {}
    with open(P.repo_path(train_log), encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _EPOCH_LINE.search(line)
            if m:
                epoch = int(m.group(1)) - 1
                continue
            m = _SAVED_LINE.search(line)
            if m:
                if epoch is None:
                    raise ValueError(f"{train_log}: {m.group(1)} saved before any epoch")
                named[m.group(1)] = epoch
    return named


def checkpoint_name(tag: str, epochs: Optional[Dict[str, int]]) -> Tuple[str, Optional[int]]:
    """A checkpoint's plain name within its run, and its epoch (0-based) where known. epochs:
    named_epochs() of the run's train.log, None without one.

    Raises:
        ValueError: a named checkpoint that the run's train.log does not record.
    """
    m = _EMA_EPOCH.fullmatch(tag)
    if m:
        return f"EMA epoch {int(m.group(1))}", int(m.group(1))
    m = _LATEST.fullmatch(tag)
    if m:
        e = int(m.group(2))
        return (f"ema_latest (EMA epoch {e})", e) if m.group(1) else (f"latest (epoch {e})", e)
    if tag not in _NAMED:
        return tag, None
    if epochs is None:
        return f"{tag} (epoch not known: no train.log on the laptop)", None
    if tag not in epochs:
        raise ValueError(f"The run's train.log records no save of {tag}")
    e = epochs[tag]
    return (f"{tag} (EMA epoch {e})" if tag.startswith("ema_") else f"{tag} (epoch {e})"), e


def check_checkpoint(report: dict, folder: str, tag: str, where: str) -> None:
    """The report is of the run's checkpoint of that tag (the path the scoring recorded): a Stage 1
    run's visual_editor_<tag>.pt, or a file named <tag>.pt, as a LipsChange run's lipschange_*.pt."""
    editor = report["checkpoint"]["editor"].replace("\\", "/")
    if f"/{folder}/" not in editor or not editor.endswith((f"/visual_editor_{tag}.pt", f"/{tag}.pt")):
        raise ValueError(f"{where}: the report scores {editor}, not {folder}'s {tag}")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=P._REPO_ROOT, capture_output=True, text=True, check=True).stdout


def revision(runs_file: Path) -> Dict[str, object]:
    """The commit of the page's code and run list, and the files among them that differ from it
    (modified or untracked)."""
    paths = list(SOURCES) + [repo_relative(runs_file)]
    changed = [line[3:] for line in git("status", "--porcelain", "--", *paths).splitlines() if line.strip()]
    return {"commit": git("rev-parse", "--short", "HEAD").strip(), "clean": not changed, "changed": changed}


def rounded(x: Optional[float]) -> Optional[float]:
    if x is None:
        return None
    x = float(x)
    if not np.isfinite(x):
        raise ValueError(f"Non-finite value {x} for the page")
    return float(f"{x:.{DIGITS}g}")


def raw_columns(metrics: Sequence[P.Metric]) -> List[Tuple[Column, Tuple[str, str, str]]]:
    """The default raw-reading columns, each with its (mode, block, key) in a report."""
    by_key = {m.key: m for m in metrics}
    out = []
    for source, key, label, direction, digits in RAW:
        if source == "beside":
            path = P.BESIDE_READINGS[key]
        elif source == "metric":
            if key not in by_key:
                raise ValueError(f"The raw column {key} is not a counted metric")
            m = by_key[key]
            path, direction = ("cross", m.block, m.name), PAGE_DIRECTION[m.direction]
        elif source == "blur":
            path = ("cross", P.BLUR_BLOCK, key)
        else:
            raise ValueError(f"Unknown source {source}")
        about = f"{'.'.join(path)}; best: {direction_words(direction)}"
        out.append((Column("raw_" + key.replace(" ", "_"), label, "Raw readings", direction, digits, about), path))
    return out


def raw_ranked(raw: Sequence[Tuple[Column, Tuple[str, str, str]]], metrics: Sequence[P.Metric]) -> List[str]:
    """The labels of the raw-reading columns that the rule ranks: those that read a counted
    metric (the seam ΔE inside, for one, under the 2026-12-14 rule)."""
    counted = {("cross", m.block, m.name) for m in metrics}
    return [c.label for c, path in raw if tuple(path) in counted]


def direction_words(direction: str) -> str:
    return {"high": "highest", "low": "lowest", "one": "nearest 1", "zero": "nearest 0"}[direction]


def metric_columns(metrics: Sequence[P.Metric]) -> List[Column]:
    """Every counted metric, as a column to add."""
    return [Column("m_" + m.key, m.label, m.family, PAGE_DIRECTION[m.direction], 3 if m.direction != "lag" else 0,
                   f"{m.path}; {m.family}; best: {P.DIRECTIONS[m.direction][0]}; tie threshold {m.threshold:.4g}")
            for m in metrics]


def table(columns: Sequence[Column], extra: Sequence[Column]) -> Tuple[List[dict], List[dict]]:
    """The columns as the page reads them: a numeric column's "i" is its place in each row's
    values (the default columns' numbers, then the addable ones); a text column reads the row's
    field of its key."""
    out, i = ([], []), 0
    for target, cols in zip(out, (columns, extra)):
        for c in cols:
            d = {"key": c.key, "label": c.label, "group": c.group, "dir": c.direction, "digits": c.digits,
                 "about": c.about}
            if c.direction != "text":
                d["i"] = i
                i += 1
            target.append(d)
    return out


def rule_and_competitors(entries: Sequence[P.Entry], metrics: Sequence[P.Metric], blur_threshold: float
                         ) -> Tuple[dict, Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray]]:
    """The rule's result (P.score), each competing system's scores by SYSTEMS' keys, the rule's
    places, and each system's places."""
    main = P.score(entries, metrics)
    alts = P.variants(entries, metrics)
    blur = P.score(entries, list(metrics) + [P.blur_trial_metric(blur_threshold)])
    systems = {"midrank": alts["mid-rank (ties share half a place)"]["final"],
               "plain": alts["plain ranks, no threshold"]["final"],
               "copeland": P.pairwise(main, metrics)["copeland"].astype(float),
               "blur": blur["final"]}
    system_place = {k: P.places(v, higher_better=(k == "copeland")) for k, v in systems.items()}
    return main, systems, P.places(main["final"]), system_place


def rule_columns(metrics: Sequence[P.Metric], blur_threshold: float, group: str, place_about: str) -> List[Column]:
    """The columns of the rule (place, final and family scores) and of its competing systems."""
    return [
        Column("place", "Place", group, "low", 0, place_about),
        Column("final", "Final", group, "low", 2, "the rule's final score: the mean of the four family scores "
                                                  "(lowest best)"),
        *(Column("fam_" + f, f.capitalize(), group, "low", 2,
                 f"{f}: the mean rank of its {sum(m.family == f for m in metrics)} metrics (lowest best)")
          for f in P.FAMILIES),
        *(Column("sys_" + key, label, "Competing readings: place, then score", direction,
                 0 if key == "copeland" else 2, about.format(t=blur_threshold))
          for key, label, direction, about in SYSTEMS),
    ]


def rule_values(main: dict, systems: Dict[str, np.ndarray], rule_place: np.ndarray, i: int) -> List[Optional[float]]:
    """Checkpoint i's values in rule_columns' order."""
    return [int(rule_place[i]), rounded(main["final"][i]),
            *(rounded(main["family"][f][i]) for f in P.FAMILIES),
            *(rounded(systems[k][i]) for k, *_ in SYSTEMS)]


def build(runs_file: Path = P.RUNS, select_matrix: Path = P.SELECT_MATRIX, test_matrix: Path = P.TEST_MATRIX,
          blur_threshold: float = P.BLUR_TRIAL_THRESHOLD, rule: str = P.RULE_2026_12_09,
          between_process: Optional[Path] = None, now: Optional[dt.datetime] = None,
          rev: Optional[Dict[str, object]] = None) -> dict:
    """The page's data: every checkpoint of the run list, ranked by a version of the rule
    (pick.RULES) and its competitors. between_process: the 2026-12-14 rule's between-process
    differences (a between_process.py result); the 2026-12-09 rule takes EX-23's.

    Raises:
        FileNotFoundError: the between-process file is missing.
        ValueError: the rule refuses its inputs (pick.counted_metrics: an unknown version, a
            between-process file missing for the 2026-12-14 rule or given to the 2026-12-09
            one, ...), a report is not of the run's checkpoint, a left-out tag is in a score
            file, a same-weight pair names a missing tag, or a named checkpoint is not in its
            run's train.log.
    """
    runs = P.load_runs(runs_file)
    spec = json.loads(P.repo_path(runs_file).read_text(encoding="utf-8"))
    select, test = P.load_matrix(select_matrix), P.load_matrix(test_matrix)
    between = P.load_between(between_process) if between_process is not None else None
    metrics, _ = P.counted_metrics(select, test, rule, between)
    between_file = ({"path": repo_relative(between_process), "md5": P.md5(between_process)}
                    if between_process is not None else None)
    entries, _ = P.load_scores([(r.label, r.scores) for r in runs])
    clip_notes = P.check_entries(entries, select)
    run_by_label = {r.label: r for r in runs}

    # Each run's checks and checkpoint names
    epochs = {r.label: (named_epochs(r.train_log) if r.train_log and P.repo_path(r.train_log).exists() else None)
              for r in runs}
    tags = {r.label: {e.tag for e in entries if e.run == r.label} for r in runs}
    same_of: Dict[str, str] = {}
    for r in runs:
        for tag in r.left_out:
            if tag in tags[r.label]:
                raise ValueError(f"{r.label}: {tag} is listed as left out and is in {r.scores}")
        for a, b in r.same:
            if a not in tags[r.label] or b not in tags[r.label]:
                raise ValueError(f"{r.label}: same weights {a}={b} names a tag not in {r.scores}")
            same_of[f"{r.label}:{a}"], same_of[f"{r.label}:{b}"] = b, a
    for e in entries:
        check_checkpoint(e.report, run_by_label[e.run].folder, e.tag, e.name)

    # The rule and its competitors
    main, systems, rule_place, system_place = rule_and_competitors(entries, metrics, blur_threshold)

    raw = raw_columns(metrics)
    columns = [
        Column("run", "Run", "Checkpoint", "text", 0, "the run's plain name (OVERVIEW.md, 'How models are named')"),
        Column("checkpoint", "Checkpoint", "Checkpoint", "text", 0,
               "EMA epoch N: the EMA model after epoch N (0-based, as the files count); a named checkpoint with "
               "its epoch from the run's train.log"),
        *rule_columns(metrics, blur_threshold, "DA-03's rule", "place by the rule (1: its pick)"),
        *(c for c, _ in raw),
    ]
    columns_out, extra_out = table(columns, metric_columns(metrics))

    best_of_run = {r.label: min((i for i, e in enumerate(entries) if e.run == r.label),
                                key=lambda i: main["final"][i]) for r in runs}
    rows = []
    for i, e in enumerate(entries):
        run = run_by_label[e.run]
        ck, epoch = checkpoint_name(e.tag, epochs[e.run])
        values = [*rule_values(main, systems, rule_place, i),
                  *(rounded(P.reading(e.report, *path)) for _, path in raw),
                  *(rounded(main["values"][m.key][i]) for m in metrics)]
        rows.append({
            "id": e.name, "run": run.name, "run_order": runs.index(run), "checkpoint": ck, "epoch": epoch,
            "best": best_of_run[e.run] == i,
            "same": checkpoint_name(same_of[e.name], epochs[e.run])[0] if e.name in same_of else None,
            "places": {k: int(system_place[k][i]) for k, *_ in SYSTEMS},
            "v": values,
        })

    # The same weights scored twice: their final scores' differences
    index = {e.name: i for i, e in enumerate(entries)}
    diffs = [abs(main["final"][index[f"{r.label}:{a}"]] - main["final"][index[f"{r.label}:{b}"]])
             for r in runs for a, b in r.same]
    same_diff = ({"min": rounded(min(diffs)), "max": rounded(max(diffs)), "median": rounded(float(np.median(diffs)))}
                 if diffs else None)

    # Runs of one recipe that differ by seed alone, by their best checkpoints
    seed_pairs = []
    for recipe in dict.fromkeys(r.recipe for r in runs):
        members = [r for r in runs if r.recipe == recipe]
        if len(members) > 1:
            seed_pairs.append({"recipe": recipe, "runs": [
                {"name": r.name, "seed": r.seed, "place": int(rule_place[best_of_run[r.label]]),
                 "checkpoint": checkpoint_name(entries[best_of_run[r.label]].tag, epochs[r.label])[0]}
                for r in members]})

    gt = entries[0].report["ground_truth"]["sync"]
    clip = select["clip"]
    return {
        "generated": (now or dt.datetime.now(dt.timezone.utc)).strftime("%Y-%m-%d %H:%M UTC"),
        "revision": rev if rev is not None else revision(runs_file),
        "runs_file": repo_relative(runs_file),
        "selection": {
            "clip": Path(clip["directory"].replace("\\", "/")).name, "frames": clip["frames"],
            "driver": entries[0].report["cross"]["driver"], "gt_sync_c": rounded(gt["lse_c"]),
            "notes": clip_notes, "checkpoints": len(entries), "runs": len(runs), "metrics": len(metrics),
            "families": {f: sum(m.family == f for m in metrics) for f in P.FAMILIES},
            "rule_about": rule_about(rule, between_file["path"] if between_file else None),
            "raw_ranked": raw_ranked(raw, metrics),
            "systems": [{"key": k, "label": label, "about": about.format(t=blur_threshold)}
                        for k, label, _, about in SYSTEMS],
            "seed_pairs": seed_pairs,
            "left_out": [{"run": r.name, "checkpoint": checkpoint_name(tag, epochs[r.label])[0], "why": why}
                         for r in runs for tag, why in r.left_out.items()],
            "same_pairs": len(diffs), "same_diff": same_diff,
            "files": [{"run": r.name, "path": repo_relative(r.scores), "md5": P.md5(r.scores)} for r in runs],
            "matrices": [{"path": repo_relative(p), "commit": m["revision"]["commit"][:7]}
                         for p, m in ((select_matrix, select), (test_matrix, test))],
            "rule": rule, "between_process": between_file,
            "columns": columns_out, "extra": extra_out, "rows": rows,
        },
        "test": test_clip(spec.get("test_clip", []), run_by_label, epochs, raw, metrics,
                          {name: int(rule_place[i]) for name, i in index.items()}, test, blur_threshold),
    }


def test_clip(items: Sequence[dict], runs: Dict[str, P.Run], epochs: Dict[str, Optional[Dict[str, int]]],
              raw: Sequence[Tuple[Column, Tuple[str, str, str]]], metrics: Sequence[P.Metric],
              select_place: Dict[str, int], matrix: dict, blur_threshold: float = P.BLUR_TRIAL_THRESHOLD
              ) -> Optional[dict]:
    """The checkpoints scored on the test clip, with the same raw readings (None for a reading
    a report does not hold), or None without any.

    The checkpoints whose reports hold every counted metric are ranked by the rule and its
    competitors among themselves, with the test clip's tie thresholds (P.with_floors over the
    test clip's *matrix*). That is a reading, not a pick: the pick stays on the selection clip
    (DA-03). The others' rule columns are None.

    Raises:
        FileNotFoundError: a report is missing.
        ValueError: the reports are of different clips or drivers, a report is not of the
            checkpoint the run list names, or the complete reports are not of the matrix's clip.
    """
    if not items:
        return None
    labels = list(runs)
    loaded, files, clips, drivers, gt = [], [], set(), set(), set()
    for item in items:
        run = runs[item["run"]]
        path = Path(item["report"])
        if not P.repo_path(path).exists():
            raise FileNotFoundError(f"Test-clip report not found: {P.repo_path(path)}")
        report = json.loads(P.repo_path(path).read_text(encoding="utf-8"))
        check_checkpoint(report, run.folder, item["tag"], str(path))
        clips.add((Path(report["clip"]["directory"].replace("\\", "/")).name, report["clip"]["frames"]))
        drivers.add(report["cross"]["driver"])
        gt.add(rounded(report["ground_truth"]["sync"]["lse_c"]))
        loaded.append(P.Entry(run.label, item["tag"], report))
        files.append({"path": repo_relative(path), "md5": P.md5(path)})
    if len(clips) != 1 or len(drivers) != 1:
        raise ValueError(f"The test-clip reports differ in clip {clips} or driver {drivers}")
    clip, frames = clips.pop()

    # The rule on the test clip, among the reports that hold every counted metric
    test_metrics = P.with_floors(metrics, matrix)
    complete = [e for e in loaded if all(P.reading(e.report, "cross", m.block, m.name) is not None
                                         for m in test_metrics)]
    ranked: Dict[str, Tuple[List[Optional[float]], Dict[str, int]]] = {}
    if len(complete) > 1:
        P.check_entries(complete, matrix)
        main, systems, rule_place, system_place = rule_and_competitors(complete, test_metrics, blur_threshold)
        for i, e in enumerate(complete):
            ranked[e.name] = (rule_values(main, systems, rule_place, i),
                              {k: int(system_place[k][i]) for k, *_ in SYSTEMS})
    unranked = ([None] * (2 + len(P.FAMILIES) + len(SYSTEMS)), {})

    rows = []
    for e in loaded:
        run = runs[e.run]
        ck, epoch = checkpoint_name(e.tag, epochs[run.label])
        values, places = ranked.get(e.name, unranked)
        rows.append({
            "id": e.name, "run": run.name, "run_order": labels.index(run.label), "checkpoint": ck, "epoch": epoch,
            "places": places,
            "v": [*values, select_place.get(e.name),
                  *(rounded(P.reading(e.report, *p)) for _, p in raw),
                  *(rounded(P.reading(e.report, "cross", m.block, m.name)) for m in metrics)],
        })
    columns = [
        Column("run", "Run", "Checkpoint", "text", 0, "the run's plain name"),
        Column("checkpoint", "Checkpoint", "Checkpoint", "text", 0, "named as on the selection clip's tab"),
        *rule_columns(test_metrics, blur_threshold, "DA-03's rule on this clip: a reading, not the pick",
                      f"place by the rule among the {len(ranked)} checkpoints whose reports hold every counted "
                      "metric, with this clip's tie thresholds"),
        Column("select_place", "Place on the selection clip", "The pick", "low", 0,
               "the checkpoint's place by the rule on the selection clip, where the pick is made"),
        *(c for c, _ in raw),
    ]
    columns_out, extra_out = table(columns, metric_columns(metrics))
    return {"clip": clip, "frames": frames, "driver": drivers.pop(), "gt_sync_c": sorted(gt),
            "ranked": len(ranked), "metrics": len(test_metrics),
            "columns": columns_out, "extra": extra_out, "rows": rows, "files": files}


def write(data: dict, out: Path) -> int:
    """Writes the page; returns its size in bytes."""
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    template = _TEMPLATE.read_text(encoding="utf-8")
    if template.count(_PLACEHOLDER) != 1:
        raise ValueError(f"{_TEMPLATE} must hold {_PLACEHOLDER} once")
    text = template.replace(_PLACEHOLDER, payload)
    out = P.repo_path(out)
    out.write_text(text, encoding="utf-8", newline="\n")
    return len(text.encode("utf-8"))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m flash_lips.scripts.evaluation.leaderboard", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=P.cli_path, default=P.RUNS, help="the run list")
    ap.add_argument("--select-matrix", type=P.cli_path, default=P.SELECT_MATRIX)
    ap.add_argument("--test-matrix", type=P.cli_path, default=P.TEST_MATRIX)
    ap.add_argument("--rule", choices=P.RULES, default=P.RULE_2026_12_09,
                    help=f"the version of the rule, as pick.py takes it (DA-03; default {P.RULE_2026_12_09}). "
                         f"{P.RULE_2026_12_14} also ranks the lips' sharpness and the seam's colour, and needs "
                         "--between-process and matrices that read the sharpness")
    ap.add_argument("--between-process", type=P.cli_path,
                    help=f"the {P.RULE_2026_12_14} rule's between-process differences, measured with the clip "
                         "(between_process.py)")
    ap.add_argument("--blur-trial", type=float, default=P.BLUR_TRIAL_THRESHOLD, metavar="PX",
                    help="the blur σ trial's tie threshold (not the rule)")
    ap.add_argument("--out", type=P.cli_path, default=OUT,
                    help="the page (default relative to the repository)")
    return ap


def main(argv: Optional[List[str]] = None) -> None:
    # The help holds σ, which a Windows console's code page cannot print
    sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    data = build(args.runs, args.select_matrix, args.test_matrix, args.blur_trial, rule=args.rule,
                 between_process=args.between_process)
    size = write(data, args.out)
    s = data["selection"]
    first = min(s["rows"], key=lambda r: r["v"][0])
    print(f"Wrote {args.out} ({size / 1024:.0f} KB): {s['checkpoints']} checkpoints of {s['runs']} runs; "
          f"first by the rule as set on {s['rule']}: {first['run']}, {first['checkpoint']}; "
          f"commit {data['revision']['commit']}{'' if data['revision']['clean'] else ' with uncommitted changes'}")


if __name__ == "__main__":
    main()
