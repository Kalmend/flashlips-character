"""
Tests of the leaderboard (scripts/evaluation/leaderboard.py): the checkpoints' names from
train.log, the checks on the run list, the rows and columns of the page's data, the test
clip's tab, the rule's versions and the page written. Synthetic score files
(scripts/tests/test_pick.py's reports and matrices).

    .venv\\Scripts\\python.exe -m pytest scripts/tests/test_leaderboard.py -q --tb=short
"""

import datetime as dt
import json
import re
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import pytest

from flash_lips.scripts.evaluation import leaderboard as L
from flash_lips.scripts.evaluation import pick as P
from flash_lips.scripts.tests.test_pick import BETWEEN, matrix, matrix_14, quality

NOW = dt.datetime(2026, 12, 11, 12, 0, tzinfo=dt.timezone.utc)
REV = {"commit": "abc1234", "clean": True, "changed": []}
LOG = """\
2026-12-08 10:00:00 - flash_lips.scripts.training.stage1_trainer - INFO - Epoch 1/3
2026-12-08 10:05:00 - flash_lips.scripts.models.visual_editor - INFO - Saved Visual Editor checkpoint to /runs/run-a/visual_editor_best.pt
2026-12-08 10:05:01 - flash_lips.scripts.models.visual_editor - INFO - Saved Visual Editor checkpoint to /runs/run-a/visual_editor_best_sync.pt
2026-12-08 10:05:02 - flash_lips.scripts.models.visual_editor - INFO - Saved Visual Editor checkpoint to /runs/run-a/visual_editor_ema_latest_epoch000.pt
2026-12-08 10:06:00 - flash_lips.scripts.training.stage1_trainer - INFO - Epoch 2/3
2026-12-08 10:10:00 - flash_lips.scripts.models.visual_editor - INFO - Saved Visual Editor checkpoint to /runs/run-a/visual_editor_best.pt
2026-12-08 10:10:01 - flash_lips.scripts.models.visual_editor - INFO - Saved Visual Editor checkpoint to /runs/run-a/visual_editor_ema_best.pt
2026-12-08 10:11:00 - flash_lips.scripts.training.stage1_trainer - INFO - Epoch 3/3
2026-12-08 10:15:00 - flash_lips.scripts.models.visual_editor - INFO - Saved Visual Editor checkpoint to /runs/run-a/visual_editor_final.pt
"""


def test_named_epochs(tmp_path):
    log = tmp_path / "train.log"
    log.write_text(LOG)
    assert L.named_epochs(log) == {"best": 1, "best_sync": 0, "ema_best": 1, "final": 2}


@pytest.mark.parametrize("tag, name, epoch", [
    ("ema_epoch029", "EMA epoch 29", 29), ("ema_epoch004", "EMA epoch 4", 4),
    ("latest_epoch037", "latest (epoch 37)", 37), ("ema_latest_epoch099", "ema_latest (EMA epoch 99)", 99),
    ("best", "best (epoch 33)", 33), ("best_sync", "best_sync (epoch 15)", 15),
    ("ema_best", "ema_best (EMA epoch 27)", 27), ("final", "final (epoch 99)", 99),
])
def test_checkpoint_name(tag, name, epoch):
    epochs = {"best": 33, "best_sync": 15, "ema_best": 27, "final": 99}
    assert L.checkpoint_name(tag, epochs) == (name, epoch)


def test_checkpoint_name_without_a_log_or_a_save():
    assert L.checkpoint_name("best", None) == ("best (epoch not known: no train.log on the laptop)", None)
    with pytest.raises(ValueError, match="ema_best_sync"):
        L.checkpoint_name("ema_best_sync", {"best": 3})


def test_check_checkpoint():
    report = quality(0.5, folder="run-a", tag="best")
    L.check_checkpoint(report, "run-a", "best", "x")
    with pytest.raises(ValueError, match="run-b"):
        L.check_checkpoint(report, "run-b", "best", "x")
    with pytest.raises(ValueError, match="final"):
        L.check_checkpoint(report, "run-a", "final", "x")


def old_report(q: float, folder: str, tag: str) -> dict:
    """A test-clip report from before EX-23's metrics: no shape, motion or appearance blocks."""
    r = clip_report(q, folder, tag)
    for block in ("mouth_shape", "mouth_motion", "mouth_appearance"):
        del r["cross"][block]
    return r


def clip_report(q: float, folder: str, tag: str) -> dict:
    r = quality(q, folder=folder, tag=tag)
    r["clip"]["directory"] = "/data/evaluation/obama_bench_test"
    r["clip"]["frames"] = r["cross"]["frames"] = 698
    r["cross"]["driver"] = "cross (obama_bench_test shifted by 349 frames)"
    r["ground_truth"]["sync"]["lse_c"] = 8.378
    return r


def matrix_of_the_test_clip(matrix_of: Callable[..., dict] = matrix) -> dict:
    """The test clip's matrix (matrix_of()): its own clip, and floors other than the selection
    clip's."""
    m = matrix_of(floors={"lip_de": 0.4, "contour": 0.05})
    m["clip"] = {"directory": "/data/evaluation/obama_bench_test", "frames": 698}
    return m


def setup(tmp: Path, matrix_of: Callable[..., dict] = matrix,
          readings: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None, **changes) -> Path:
    """Two runs of one recipe (seeds 42 and 43) and their test-clip reports under tmp; returns
    the run list. matrix_of: the matrices' maker (test_pick's matrix or matrix_14); readings:
    {run label: {tag: {matrix key: value}}} set in the selection clip's reports; changes: run
    A's entry fields to replace."""
    (tmp / "select.json").write_text(json.dumps(matrix_of()))
    (tmp / "test.json").write_text(json.dumps(matrix_of_the_test_clip(matrix_of)))
    (tmp / "a.log").write_text(LOG)
    readings = readings or {}
    q = lambda label, tag, quality_: quality(quality_, f"run-{label}", tag, **readings.get(label, {}).get(tag, {}))
    scores = {
        "a": {"best": q("a", "best", 0.9), "best_sync": q("a", "best_sync", 0.9),
              "ema_epoch002": q("a", "ema_epoch002", 0.5)},
        "b": {"best": q("b", "best", 0.3), "ema_epoch002": q("b", "ema_epoch002", 0.6)},
    }
    for label, reports in scores.items():
        (tmp / f"scores_{label}.json").write_text(json.dumps(reports))
    (tmp / "test_a_best.json").write_text(json.dumps(clip_report(0.9, "run-a", "best")))
    (tmp / "test_b_best.json").write_text(json.dumps(old_report(0.3, "run-b", "best")))
    (tmp / "test_b_ema_epoch002.json").write_text(json.dumps(clip_report(0.6, "run-b", "ema_epoch002")))
    run_a = {"label": "a", "name": "Recipe #1", "folder": "run-a", "recipe": "Recipe", "seed": 42,
             "scores": str(tmp / "scores_a.json"), "train_log": str(tmp / "a.log"), "same": [["best", "best_sync"]],
             "left_out": {"ema_epoch000": "degenerate"}}
    run_a.update(changes)
    spec = {
        "runs": [run_a,
                 {"label": "b", "name": "Recipe #2", "folder": "run-b", "recipe": "Recipe", "seed": 43,
                  "scores": str(tmp / "scores_b.json"), "train_log": None}],
        "test_clip": [{"run": "a", "tag": "best", "report": str(tmp / "test_a_best.json")},
                      {"run": "b", "tag": "best", "report": str(tmp / "test_b_best.json")},
                      {"run": "b", "tag": "ema_epoch002", "report": str(tmp / "test_b_ema_epoch002.json")}],
    }
    path = tmp / "runs.json"
    path.write_text(json.dumps(spec))
    return path


def build(tmp: Path, **changes) -> dict:
    return L.build(setup(tmp, **changes), tmp / "select.json", tmp / "test.json", now=NOW, rev=REV)


def test_build_rows_and_columns(tmp_path):
    data = build(tmp_path)
    s = data["selection"]
    assert data["generated"] == "2026-12-11 12:00 UTC" and data["revision"] == REV
    assert s["checkpoints"] == 5 and s["runs"] == 2 and s["clip"] == "obama_bench_select"
    keys = [c["key"] for c in s["columns"]]
    assert keys[:4] == ["run", "checkpoint", "place", "final"]
    assert {"fam_" + f for f in P.FAMILIES} <= set(keys)
    assert [k for k in keys if k.startswith("sys_")] == ["sys_" + k for k, *_ in L.SYSTEMS]
    assert len([k for k in keys if k.startswith("raw_")]) == len(L.RAW)
    # Numeric columns index each row's values: the default ones, then every counted metric
    numeric = [c for c in s["columns"] + s["extra"] if c["dir"] != "text"]
    assert [c["i"] for c in numeric] == list(range(len(numeric)))
    assert len(s["extra"]) == s["metrics"] == len(P.counted_metrics(matrix(), matrix())[0])
    assert all(len(r["v"]) == len(numeric) for r in s["rows"])
    # Directions as the rule ranks
    by_key = {c["key"]: c for c in s["columns"] + s["extra"]}
    assert by_key["m_cavity_ratio"]["dir"] == "one" and by_key["m_contour_edited"]["dir"] == "high"
    assert by_key["raw_opening_corr_edited"]["dir"] == "low" and by_key["sys_copeland"]["dir"] == "high"


def test_build_places_and_scores_are_the_rules(tmp_path):
    data = build(tmp_path)
    s = data["selection"]
    runs = P.load_runs(tmp_path / "runs.json")
    ms, _ = P.counted_metrics(matrix(), matrix())
    es, _ = P.load_scores([(r.label, r.scores) for r in runs])
    res = P.score(es, ms)
    i = {c["key"]: c["i"] for c in s["columns"] if "i" in c}
    rows = {r["id"]: r for r in s["rows"]}
    for n, name in enumerate(res["names"]):
        assert rows[name]["v"][i["place"]] == P.places(res["final"])[n]
        assert rows[name]["v"][i["final"]] == pytest.approx(res["final"][n])
        assert rows[name]["v"][i["fam_leakage"]] == pytest.approx(res["family"]["leakage"][n])
    copeland = P.pairwise(res, ms)["copeland"]
    assert [rows[n]["v"][i["sys_copeland"]] for n in res["names"]] == copeland.tolist()
    assert [rows[n]["places"]["copeland"] for n in res["names"]] == P.places(copeland, higher_better=True).tolist()
    # The blur trial is the rule with one more appearance metric
    blur = P.score(es, list(ms) + [P.blur_trial_metric(P.BLUR_TRIAL_THRESHOLD)])
    assert [rows[n]["v"][i["sys_blur"]] for n in res["names"]] == pytest.approx(blur["final"].tolist())


def test_build_names_bests_duplicates_and_seeds(tmp_path):
    s = build(tmp_path)["selection"]
    rows = {r["id"]: r for r in s["rows"]}
    assert rows["a:best"]["checkpoint"] == "best (epoch 1)" and rows["a:best"]["run"] == "Recipe #1"
    assert rows["a:ema_epoch002"]["checkpoint"] == "EMA epoch 2" and rows["a:ema_epoch002"]["epoch"] == 2
    assert rows["b:best"]["checkpoint"] == "best (epoch not known: no train.log on the laptop)"
    assert rows["a:best"]["same"] == "best_sync (epoch 0)" and rows["a:best_sync"]["same"] == "best (epoch 1)"
    assert rows["a:ema_epoch002"]["same"] is None
    # One best per run, by the rule
    assert sorted(r["id"] for r in s["rows"] if r["best"]) == ["a:best", "b:ema_epoch002"]
    (pair,) = s["seed_pairs"]
    assert pair["recipe"] == "Recipe" and [r["seed"] for r in pair["runs"]] == [42, 43]
    assert pair["runs"][0]["place"] == 1
    assert s["same_pairs"] == 1 and s["same_diff"]["max"] == pytest.approx(0.0)
    assert s["left_out"] == [{"run": "Recipe #1", "checkpoint": "EMA epoch 0", "why": "degenerate"}]
    assert [f["md5"] for f in s["files"]] == [P.md5(tmp_path / "scores_a.json"), P.md5(tmp_path / "scores_b.json")]


def test_build_checks_the_run_list(tmp_path):
    with pytest.raises(ValueError, match="left out"):
        build(tmp_path, left_out={"ema_epoch002": "degenerate"})
    with pytest.raises(ValueError, match="same weights"):
        build(tmp_path, same=[["best", "final"]])
    with pytest.raises(ValueError, match="not run-x's"):
        build(tmp_path, folder="run-x")


def test_test_clip_tab(tmp_path):
    t = build(tmp_path)["test"]
    assert t["clip"] == "obama_bench_test" and t["frames"] == 698 and t["gt_sync_c"] == [8.378]
    keys = [c["key"] for c in t["columns"]]
    assert keys[:4] == ["run", "checkpoint", "place", "final"]
    assert {"fam_" + f for f in P.FAMILIES} | {"sys_" + k for k, *_ in L.SYSTEMS} | {"select_place"} <= set(keys)
    i = {c["key"]: c["i"] for c in t["columns"] + t["extra"] if "i" in c}
    rows = {r["id"]: r for r in t["rows"]}
    numeric = [c for c in t["columns"] + t["extra"] if c["dir"] != "text"]
    assert all(len(r["v"]) == len(numeric) for r in t["rows"])
    assert rows["a:best"]["v"][i["select_place"]] == 1
    assert rows["a:best"]["v"][i["raw_lip_de"]] == pytest.approx(6 - 4 * 0.9)
    # The earlier harness's report: no lip ΔE or teeth r, the readings it has kept
    assert rows["b:best"]["v"][i["raw_lip_de"]] is None and rows["b:best"]["v"][i["m_teeth_corr"]] is None
    assert rows["b:best"]["v"][i["raw_opening_corr"]] == pytest.approx(0.3)
    assert len(t["files"]) == 3


def test_the_test_clip_tab_ranks_the_complete_reports_with_its_own_thresholds(tmp_path):
    t = build(tmp_path)["test"]
    assert t["ranked"] == 2 and t["metrics"] == len(P.counted_metrics(matrix(), matrix())[0])
    i = {c["key"]: c["i"] for c in t["columns"] if "i" in c}
    rows = {r["id"]: r for r in t["rows"]}
    # The rule among the two reports that hold every metric, with the test clip's floors
    ms = P.with_floors(P.counted_metrics(matrix(), matrix())[0], matrix_of_the_test_clip())
    es = [P.Entry("a", "best", clip_report(0.9, "run-a", "best")),
          P.Entry("b", "ema_epoch002", clip_report(0.6, "run-b", "ema_epoch002"))]
    res = P.score(es, ms)
    for n, name in enumerate(res["names"]):
        assert rows[name]["v"][i["place"]] == P.places(res["final"])[n]
        assert rows[name]["v"][i["final"]] == pytest.approx(res["final"][n])
        assert rows[name]["v"][i["fam_shape"]] == pytest.approx(res["family"]["shape"][n])
    assert rows["a:best"]["v"][i["place"]] == 1 and rows["b:ema_epoch002"]["v"][i["place"]] == 2
    assert set(rows["a:best"]["places"]) == {k for k, *_ in L.SYSTEMS}
    # The report without EX-23's metrics is not ranked
    assert rows["b:best"]["v"][i["place"]] is None and rows["b:best"]["v"][i["fam_leakage"]] is None
    assert rows["b:best"]["places"] == {}
    # Its place on the selection clip stays beside
    assert rows["b:ema_epoch002"]["v"][i["select_place"]] is not None


# The 2026-12-14 rule's readings of the image, set apart from the rest: run B's best, the lowest
# in every other family, has the sharpest lips and the smallest seam step
IMAGE = {"b": {"best": {"sharpness_ratio": 1.0, "de_inside": 1.0}},
         "a": {"ema_epoch002": {"sharpness_ratio": 0.5, "de_inside": 4.0}}}


def write_between(tmp: Path) -> Path:
    """A between_process.py result (test_pick's BETWEEN) under tmp."""
    path = tmp / "between_process.json"
    path.write_text(json.dumps({"between": BETWEEN}))
    return path


def build_14(tmp: Path) -> dict:
    """The page's data under the 2026-12-14 rule, with matrices that read its image readings."""
    runs = setup(tmp, matrix_of=matrix_14, readings=IMAGE)
    return L.build(runs, tmp / "select.json", tmp / "test.json", rule=P.RULE_2026_12_14,
                   between_process=write_between(tmp), now=NOW, rev=REV)


def test_the_2026_12_09_rule_is_the_default(tmp_path):
    s = build(tmp_path)["selection"]
    assert s["rule"] == P.RULE_2026_12_09 and s["between_process"] is None
    assert s["rule_about"] == L.rule_about(P.RULE_2026_12_09)
    assert s["rule_about"].startswith(L.RULE_ABOUT)
    assert all(line in s["rule_about"] for line in P.METHOD_BY_RULE[P.RULE_2026_12_09])
    assert not any(line in s["rule_about"] for line in P.METHOD_BY_RULE[P.RULE_2026_12_14])
    # The raw readings the rule ranks: the counted metrics among them, not the seam
    assert s["raw_ranked"] == [label for source, _, label, *_ in L.RAW if source == "metric"]


def test_the_2026_12_14_rule_ranks_with_the_between_process_file_and_the_image_readings(tmp_path):
    s = build_14(tmp_path)["selection"]
    test = matrix_of_the_test_clip(matrix_14)
    ms, _ = P.counted_metrics(matrix_14(), test, P.RULE_2026_12_14, BETWEEN)
    by_key = {m.key: m for m in ms}
    runs = P.load_runs(tmp_path / "runs.json")
    es, _ = P.load_scores([(r.label, r.scores) for r in runs])
    res = P.score(es, ms)
    i = {c["key"]: c["i"] for c in s["columns"] + s["extra"] if "i" in c}
    rows = {r["id"]: r for r in s["rows"]}
    for n, name in enumerate(res["names"]):
        assert rows[name]["v"][i["place"]] == P.places(res["final"])[n]
        assert rows[name]["v"][i["final"]] == pytest.approx(res["final"][n])
        assert rows[name]["v"][i["fam_appearance"]] == pytest.approx(res["family"]["appearance"][n])
    # The two readings count in appearance, with the thresholds' between-process term from the file
    old, _ = P.counted_metrics(matrix(), matrix())
    assert s["families"]["appearance"] == sum(m.family == "appearance" for m in old) + 2
    extra = {c["key"]: c for c in s["extra"]}
    for key, direction in (("sharpness_ratio", "one"), ("de_inside", "low")):
        assert extra["m_" + key]["group"] == "appearance" and extra["m_" + key]["dir"] == direction
        assert by_key[key].between == BETWEEN[key]
        assert f"tie threshold {by_key[key].threshold:.4g}" in extra["m_" + key]["about"]
    assert rows["b:best"]["v"][i["m_sharpness_ratio"]] == 1.0 and rows["b:best"]["v"][i["m_de_inside"]] == 1.0
    # They lift run B's best in appearance above where the 2026-12-09 rule puts it on the same reports
    before = P.score(es, P.counted_metrics(matrix_14(), test)[0])
    b = res["names"].index("b:best")
    assert rows["b:best"]["v"][i["fam_appearance"]] < before["family"]["appearance"][b]
    # Under this rule the seam ΔE inside is a ranked raw reading
    assert "seam ΔE inside" in s["raw_ranked"]


def test_the_page_data_records_the_rule_and_the_between_process_file(tmp_path):
    s = build_14(tmp_path)["selection"]
    between = tmp_path / "between_process.json"
    assert s["rule"] == P.RULE_2026_12_14
    assert s["between_process"] == {"path": L.repo_relative(between), "md5": P.md5(between)}
    # The description: what the version ranks, and the file its tie thresholds' between-process term comes from
    assert s["rule_about"] == L.rule_about(P.RULE_2026_12_14, L.repo_relative(between))
    assert all(line in s["rule_about"] for line in P.METHOD_BY_RULE[P.RULE_2026_12_14])
    assert "sharpness ratio (nearest 1)" in s["rule_about"]
    assert "seam ΔE inside the hole's edge (lowest)" in s["rule_about"]
    assert f"read from {L.repo_relative(between)}" in s["rule_about"]


def test_the_test_clip_tab_ranks_by_the_same_version_of_the_rule(tmp_path):
    t = build_14(tmp_path)["test"]
    test = matrix_of_the_test_clip(matrix_14)
    ms = P.with_floors(P.counted_metrics(matrix_14(), test, P.RULE_2026_12_14, BETWEEN)[0], test)
    by_key = {m.key: m for m in ms}
    assert t["metrics"] == len(ms) and t["ranked"] == 2
    # The test clip's floors plus the measured between-process differences
    assert by_key["lip_de"].threshold == pytest.approx(0.4 + BETWEEN["lip_de"])
    assert by_key["sharpness_ratio"].family == "appearance"
    es = [P.Entry("a", "best", clip_report(0.9, "run-a", "best")),
          P.Entry("b", "ema_epoch002", clip_report(0.6, "run-b", "ema_epoch002"))]
    res = P.score(es, ms)
    i = {c["key"]: c["i"] for c in t["columns"] if "i" in c}
    rows = {r["id"]: r for r in t["rows"]}
    for n, name in enumerate(res["names"]):
        assert rows[name]["v"][i["final"]] == pytest.approx(res["final"][n])
        assert rows[name]["v"][i["fam_appearance"]] == pytest.approx(res["family"]["appearance"][n])


def test_build_lets_the_rules_refusals_surface(tmp_path):
    runs = setup(tmp_path, matrix_of=matrix_14)
    between = write_between(tmp_path)
    matrices = (tmp_path / "select.json", tmp_path / "test.json")
    with pytest.raises(ValueError, match="--between-process"):
        L.build(runs, *matrices, rule=P.RULE_2026_12_14, now=NOW, rev=REV)
    with pytest.raises(ValueError, match="not a measured file"):
        L.build(runs, *matrices, between_process=between, now=NOW, rev=REV)
    with pytest.raises(FileNotFoundError, match="between_process"):
        L.build(runs, *matrices, rule=P.RULE_2026_12_14, between_process=tmp_path / "missing.json", now=NOW, rev=REV)
    # Matrices that have not read the sharpness
    runs = setup(tmp_path)
    with pytest.raises(ValueError, match="has not read"):
        L.build(runs, *matrices, rule=P.RULE_2026_12_14, between_process=between, now=NOW, rev=REV)


def test_the_page_is_self_contained(tmp_path):
    data = build(tmp_path)
    data["selection"]["rows"][0]["checkpoint"] = "</script><b>"     # must not end the data's script tag
    out = tmp_path / "page.html"
    size = L.write(data, out)
    html = out.read_text(encoding="utf-8")
    assert size == len(html.encode("utf-8"))
    assert L._PLACEHOLDER not in html
    payload = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1)
    assert json.loads(payload) == data
    assert "fetch(" not in html and "<link" not in html and 'src="http' not in html


def test_the_command_line_writes_the_page(tmp_path, monkeypatch):
    runs = setup(tmp_path)
    monkeypatch.setattr(L, "revision", lambda runs_file: REV)
    out = tmp_path / "board.html"
    L.main(["--runs", str(runs), "--select-matrix", str(tmp_path / "select.json"),
            "--test-matrix", str(tmp_path / "test.json"), "--out", str(out)])
    html = out.read_text(encoding="utf-8")
    payload = json.loads(re.search(r'id="data">(.*?)</script>', html, re.S).group(1))
    assert payload["selection"]["checkpoints"] == 5
    assert np.isclose(payload["selection"]["gt_sync_c"], 7.95)
    assert payload["selection"]["rule"] == P.RULE_2026_12_09


def test_the_command_line_takes_the_rules_version(tmp_path, monkeypatch):
    runs = setup(tmp_path, matrix_of=matrix_14, readings=IMAGE)
    between = write_between(tmp_path)
    monkeypatch.setattr(L, "revision", lambda runs_file: REV)
    out = tmp_path / "board.html"
    common = ["--runs", str(runs), "--select-matrix", str(tmp_path / "select.json"),
              "--test-matrix", str(tmp_path / "test.json"), "--out", str(out)]
    L.main(common + ["--rule", P.RULE_2026_12_14, "--between-process", str(between)])
    html = out.read_text(encoding="utf-8")
    s = json.loads(re.search(r'id="data">(.*?)</script>', html, re.S).group(1))["selection"]
    assert s["rule"] == P.RULE_2026_12_14
    assert s["between_process"] == {"path": L.repo_relative(P.cli_path(str(between))), "md5": P.md5(between)}
    assert {"m_sharpness_ratio", "m_de_inside"} <= {c["key"] for c in s["extra"]}
    # The rule's refusals surface from the command line
    with pytest.raises(ValueError, match="--between-process"):
        L.main(common + ["--rule", P.RULE_2026_12_14])
    with pytest.raises(ValueError, match="not a measured file"):
        L.main(common + ["--between-process", str(between)])
    with pytest.raises(SystemExit):
        L.main(common + ["--rule", "2026-12-31"])
