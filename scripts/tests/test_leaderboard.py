"""
Tests of the leaderboard (scripts/evaluation/leaderboard.py): the checkpoints' names from
train.log, the checks on the run list, the rows and columns of the page's data, the test
clip's tab and the page written. Synthetic score files (scripts/tests/test_pick.py's reports).

    .venv\\Scripts\\python.exe -m pytest scripts/tests/test_leaderboard.py -q --tb=short
"""

import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pytest

from flash_lips.scripts.evaluation import leaderboard as L
from flash_lips.scripts.evaluation import pick as P
from flash_lips.scripts.tests.test_pick import matrix, quality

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


def matrix_of_the_test_clip() -> dict:
    """The test clip's matrix: its own clip, and floors other than the selection clip's."""
    m = matrix(floors={"lip_de": 0.4, "contour": 0.05})
    m["clip"] = {"directory": "/data/evaluation/obama_bench_test", "frames": 698}
    return m


def setup(tmp: Path, **changes) -> Path:
    """Two runs of one recipe (seeds 42 and 43) and their test-clip reports under tmp; returns
    the run list. changes: run A's entry fields to replace."""
    (tmp / "select.json").write_text(json.dumps(matrix()))
    (tmp / "test.json").write_text(json.dumps(matrix_of_the_test_clip()))
    (tmp / "a.log").write_text(LOG)
    scores = {
        "a": {"best": quality(0.9, "run-a", "best"), "best_sync": quality(0.9, "run-a", "best_sync"),
              "ema_epoch002": quality(0.5, "run-a", "ema_epoch002")},
        "b": {"best": quality(0.3, "run-b", "best"), "ema_epoch002": quality(0.6, "run-b", "ema_epoch002")},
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
