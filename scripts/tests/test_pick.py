"""
Tests of DA-03's selection rule (scripts/evaluation/pick.py): ranks with tie thresholds, ties,
directions, the counted metrics and their families, the final score, the variants and the
command line, on small synthetic reports. A last test reproduces the pooled pick of every
scored run when the laptop's score files are present.

    .venv\\Scripts\\python.exe -m pytest scripts/tests/test_pick.py -q --tb=short
"""

import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pytest

from flash_lips.scripts.evaluation import mouth_metrics as MM
from flash_lips.scripts.evaluation import pick as P

CLIP = "obama_bench_select"
FRAMES = 1485
DRIVER = "cross (obama_bench_select shifted by 742 frames)"
CODE_FAMILY = {key: family for key, _, family in MM.METRICS}
# Judged keys of a small synthetic matrix: one beside the pick, EX-21's opening r and LMD, and
# EX-23's metrics of every family (their families as the code gives them)
EX21 = ("opening_corr", "lmd")
EX23 = ("area_corr", "contour", "velocity_corr", "lag", "teeth_corr", "cavity_ratio", "lip_de")
KEYS = ("sync_c",) + EX21 + EX23
# The image readings a matrix from validity.py's revision of 2026-12-14 judges besides
IMAGE = ("sharpness_ratio", "de_inside", "de_outside")
SHARPNESS_FLOOR = 0.011
# A between_process.py result: the same difference for every key, apart from EX-23's
BETWEEN = {k: 0.001 for k in KEYS + IMAGE}


def matrix(keys: Sequence[str] = KEYS, verdicts: Dict[str, str] = None, floors: Dict[str, float] = None,
           families: Dict[str, str] = None) -> dict:
    """A matrix.json whose floors give EX-23's printed tie thresholds."""
    verdicts, floors, families = verdicts or {}, floors or {}, families or {}
    return {
        "clip": {"directory": f"/data/evaluation/{CLIP}", "frames": FRAMES},
        "revision": {"commit": "abcdef0123"},
        "noise_floor": {"full": {"metrics": {
            k: {"half_width": floors[k] if k in floors else P.PRINTED_TIE[k] - P.BETWEEN_PROCESS[k]}
            for k in keys}}},
        "verdicts": {k: {"verdict": verdicts.get(k, "passes")} for k in keys},
        "metrics": {k: {"label": k.replace("_", " "), "family": families.get(k, CODE_FAMILY.get(k, ""))}
                    for k in keys},
    }


def matrix_14(**kwargs) -> dict:
    """A matrix that has read the 2026-12-14 rule's image readings."""
    floors = {"sharpness_ratio": SHARPNESS_FLOOR, **kwargs.pop("floors", {})}
    return matrix(KEYS + IMAGE, floors=floors, **kwargs)


def report(values: Dict[str, float], folder: str = "run-a", tag: str = "best", frames: int = FRAMES,
           clip: str = CLIP, driver: str = DRIVER) -> dict:
    """A stage1 report holding the synthetic matrix's readings; values by matrix key (a leak
    reading by key + "_edited"), the rest neutral."""
    v = lambda k, default=0.5: float(values.get(k, default))
    return {
        "checkpoint": {"editor": f"/home/u/runs/{folder}/output/train/visual_editor_{tag}.pt"},
        "clip": {"directory": f"/data/evaluation/{clip}", "frames": frames},
        "ground_truth": {"sync": {"lse_c": 7.95, "lse_d": 7.3}},
        "self": {"sync": {"lse_c": v("self_sync_c", 7.8)}, "image": {"psnr": v("psnr", 30.0), "lpips": v("lpips", 0.05)}},
        "cross": {
            "frames": frames, "driver": driver,
            "sync": {"lse_c": v("sync_c", 6.0), "lse_d": v("sync_d", 8.5), "offset": 0},
            "mouth": {"opening_corr": v("opening_corr"), "opening_corr_edited": v("opening_corr_edited", 0.1),
                      "opening_corr_driver_edited": -0.1, "lmd": v("lmd", 3.0),
                      "opening_std_ratio": v("opening_std_ratio", 0.8)},
            "mouth_mediapipe": {"opening_std_ratio": v("mp_opening_std_ratio", 0.85)},
            "mouth_blur_matched": {"blur_sigma": v("blur_sigma", 1.0), "sharpness_ratio": v("sharpness_ratio", 0.9)},
            "mouth_shape": {"area_corr": v("area_corr"), "area_corr_edited": v("area_corr_edited", 0.1),
                            "area_corr_driver_edited": -0.1, "contour": v("contour", 5.0),
                            "contour_edited": v("contour_edited", 5.0), "contour_driver_edited": 6.3},
            "mouth_motion": {"velocity_corr": v("velocity_corr"), "velocity_corr_edited": v("velocity_corr_edited", 0.1),
                             "velocity_corr_driver_edited": -0.04, "lag": v("lag", 0.0)},
            "mouth_appearance": {"teeth_corr": v("teeth_corr"), "teeth_corr_edited": v("teeth_corr_edited", 0.1),
                                 "teeth_corr_driver_edited": -0.08, "cavity_ratio": v("cavity_ratio", 0.9),
                                 "lip_de": v("lip_de", 3.5)},
            "seam": {"de_inside": v("de_inside", 3.0)},
        },
    }


def quality(q: float, folder: str = "run-a", tag: str = "best", **values: float) -> dict:
    """A report whose readings in every family improve with q in [0, 1] (the lag stays 0)."""
    return report({"opening_corr": q, "lmd": 5 - 3 * q, "area_corr": q, "contour": 8 - 5 * q, "velocity_corr": q,
                   "teeth_corr": q, "cavity_ratio": 0.2 + 0.8 * q, "lip_de": 6 - 4 * q,
                   "opening_corr_edited": 0.6 * (1 - q), "area_corr_edited": 0.6 * (1 - q),
                   "velocity_corr_edited": 0.6 * (1 - q), "teeth_corr_edited": 0.6 * (1 - q),
                   "contour_edited": 2 + 7 * q, **values}, folder=folder, tag=tag)


def entries(reports: Sequence[dict], run: str = "a") -> List[P.Entry]:
    return [P.Entry(run, f"t{i}", r) for i, r in enumerate(reports)]


def metrics() -> List[P.Metric]:
    counted, _ = P.counted_metrics(matrix(), matrix())
    return counted


# --------------------------------------------------------------------------- ranks


def test_rank_counts_only_differences_beyond_the_threshold():
    bad = np.array([0.0, 0.05, 0.2, 0.25])
    np.testing.assert_array_equal(P.rank(bad, 0.1, "threshold"), [1, 1, 3, 3])


def test_rank_difference_equal_to_the_threshold_is_a_tie():
    np.testing.assert_array_equal(P.rank(np.array([0.0, 0.25]), 0.25, "threshold"), [1, 1])


def test_rank_is_not_transitive():
    # A ties B and B ties C, while A beats C
    np.testing.assert_array_equal(P.rank(np.array([0.0, 0.08, 0.16]), 0.1, "threshold"), [1, 1, 2])


def test_midrank_shares_the_tied_places():
    np.testing.assert_array_equal(P.rank(np.array([0.0, 0.05, 0.2, 0.25]), 0.1, "midrank"), [1.5, 1.5, 3.5, 3.5])


def test_plain_rank_ignores_the_threshold():
    np.testing.assert_array_equal(P.rank(np.array([0.0, 0.05, 0.05, 0.3]), 10.0, "plain"), [1, 2.5, 2.5, 4])


def test_rank_unknown_method():
    with pytest.raises(ValueError):
        P.rank(np.zeros(2), 0.1, "borda")


@pytest.mark.parametrize("key, direction", [
    ("lag", "lag"), ("mp_lag", "lag"), ("mp_closure_recall", "recall"), ("area_corr", "corr"),
    ("area_std_ratio", "ratio"), ("opening_std_ratio", "ratio"), ("flicker_ratio", "ratio"),
    ("lip_de", "distance"), ("contour", "distance"), ("sync_visual", "distance"), ("lmd", "distance"),
])
def test_direction_of(key, direction):
    assert P.direction_of(key) == direction


def test_direction_of_an_unknown_metric():
    with pytest.raises(ValueError):
        P.direction_of("sharpness")


@pytest.mark.parametrize("direction, values, best", [
    ("ratio", [0.8, 1.05, 1.3], 1), ("corr", [0.2, 0.9, 0.5], 1), ("distance", [3.0, 2.0, 4.0], 1),
    ("recall", [0.1, 0.3, 0.2], 1), ("lag", [-2.0, 0.0, 1.0], 1), ("leak_corr", [0.3, 0.0, 0.1], 1),
    ("leak_distance", [3.0, 7.0, 5.0], 1),
])
def test_badness_puts_the_best_lowest(direction, values, best):
    m = P.Metric("x", "x", "shape", direction, "b", "x", 0.0, 0.0, 0.0)
    assert int(np.argmin(m.badness(np.array(values)))) == best


# --------------------------------------------------------------------------- the counted metrics


def test_counted_metrics_families_and_leak_readings():
    counted, left_out = P.counted_metrics(matrix(), matrix())
    by_key = {m.key: m for m in counted}
    assert "sync_c" not in by_key and "beside" in left_out["sync_c"]
    # EX-21's metrics: in shape, read from the report's mouth block
    for k in EX21:
        assert by_key[k].family == P.EX21_FAMILY and by_key[k].block == P.EX21_BLOCK
    # EX-23's: their family and JSON path from mouth_metrics
    paths = {k: (block, name) for k, block, name in MM.REPORTED}
    for k in EX23:
        assert by_key[k].family == CODE_FAMILY[k]
        assert (by_key[k].block, by_key[k].name) == paths[k]
    # A leak reading for every counted metric with an *_edited twin, with its metric's threshold
    leaks = {m.key: m for m in counted if m.family == "leakage"}
    assert set(leaks) == {k + "_edited" for k in P.LEAK if k in by_key}
    assert leaks["contour_edited"].direction == "leak_distance"
    assert leaks["area_corr_edited"].direction == "leak_corr"
    assert leaks["area_corr_edited"].threshold == by_key["area_corr"].threshold
    assert leaks["opening_corr_edited"].name == "opening_corr_edited"
    assert "does not count" in left_out["width_corr_edited"]
    # Threshold = floor + the between-process difference, at least a frame for the lag
    assert by_key["lmd"].threshold == pytest.approx(P.PRINTED_TIE["lmd"])
    assert by_key["lag"].threshold >= 1.0


def test_a_metric_that_fails_on_either_clip_does_not_count():
    keys = KEYS + ("opening_std_ratio",)
    select = matrix(keys, verdicts={"teeth_corr": "fails"})
    test = matrix(keys, verdicts={"lip_de": "fails", "opening_std_ratio": "fails"})
    counted, left_out = P.counted_metrics(select, test)
    names = {m.key for m in counted}
    assert "teeth_corr" not in names and left_out["teeth_corr"] == "fails on the selection clip"
    assert "lip_de" not in names and left_out["lip_de"] == "fails on the test clip"
    assert "teeth_corr_edited" not in names
    # EX-21's amendment: the spread ratio counts though it fails on the test clip as run
    assert "opening_std_ratio" in names


def test_another_clips_thresholds_are_its_floors_plus_the_between_process_difference():
    counted = metrics()
    other = P.with_floors(counted, matrix(floors={"lip_de": 0.4, "contour": 0.05, "lag": 0.2}))
    by_key = {m.key: m for m in other}
    assert by_key["lip_de"].threshold == pytest.approx(0.4 + P.BETWEEN_PROCESS["lip_de"])
    assert by_key["lip_de"].floor == pytest.approx(0.4)
    # A leak reading takes its base metric's floor; a whole-frame reading's floor is at least 1
    assert by_key["contour_edited"].threshold == pytest.approx(0.05 + P.BETWEEN_PROCESS["contour"])
    assert by_key["lag"].floor == 1.0
    # Everything else as the selection clip has it
    assert [(m.key, m.family, m.direction, m.path) for m in other] == [(m.key, m.family, m.direction, m.path)
                                                                       for m in counted]
    with pytest.raises(KeyError, match="lmd"):
        P.with_floors(counted, matrix(keys=tuple(k for k in KEYS if k != "lmd")))


def test_a_threshold_that_does_not_round_to_ex23s_is_an_error():
    with pytest.raises(ValueError, match="does not round"):
        P.counted_metrics(matrix(floors={"lip_de": 0.5}), matrix())


def test_a_family_other_than_the_codes_is_an_error():
    with pytest.raises(ValueError, match="mouth_metrics"):
        P.counted_metrics(matrix(families={"lip_de": "shape"}), matrix())


def test_a_metric_without_a_verdict_on_the_test_clip_is_an_error():
    with pytest.raises(ValueError, match="test clip"):
        P.counted_metrics(matrix(), matrix(keys=tuple(k for k in KEYS if k != "lmd")))


def test_the_2026_12_14_rule_ranks_the_sharpness_and_the_seam_in_appearance():
    counted, left_out = P.counted_metrics(matrix_14(), matrix_14(), P.RULE_2026_12_14, BETWEEN)
    by_key = {m.key: m for m in counted}
    sharp, seam = by_key["sharpness_ratio"], by_key["de_inside"]
    assert (sharp.family, sharp.direction, sharp.path) == (
        "appearance", "ratio", "cross.mouth_blur_matched.sharpness_ratio")
    assert (seam.family, seam.direction, seam.path) == ("appearance", "distance", "cross.seam.de_inside")
    # Every threshold: the matrix's floor + the measured between-process difference
    assert sharp.threshold == pytest.approx(SHARPNESS_FLOOR + BETWEEN["sharpness_ratio"])
    assert seam.threshold == pytest.approx(P.PRINTED_TIE["de_inside"] - P.BETWEEN_PROCESS["de_inside"] + 0.001)
    assert by_key["lmd"].between == BETWEEN["lmd"]
    assert by_key["lmd"].threshold == pytest.approx(P.PRINTED_TIE["lmd"] - P.BETWEEN_PROCESS["lmd"] + 0.001)
    assert by_key["lag"].floor == 1.0
    assert "beside" in left_out["de_outside"] and "beside" in left_out["sync_c"]
    # The 2026-12-09 rule on the same matrices: the two readings beside, the rest as it counts them
    old, old_left = P.counted_metrics(matrix_14(), matrix_14())
    assert {m.key for m in old} == {m.key for m in counted} - {"sharpness_ratio", "de_inside"}
    assert "beside" in old_left["sharpness_ratio"] and "beside" in old_left["de_inside"]


def test_a_failing_sharpness_does_not_count_under_the_2026_12_14_rule():
    counted, left_out = P.counted_metrics(matrix_14(), matrix_14(verdicts={"sharpness_ratio": "fails"}),
                                          P.RULE_2026_12_14, BETWEEN)
    assert "sharpness_ratio" not in {m.key for m in counted}
    assert left_out["sharpness_ratio"] == "fails on the test clip"


def test_the_2026_12_14_rule_refuses_what_it_cannot_rank():
    new = matrix_14()
    with pytest.raises(ValueError, match="Unknown rule"):
        P.counted_metrics(new, new, "2026-12-31", BETWEEN)
    with pytest.raises(ValueError, match="not a measured file"):
        P.counted_metrics(new, new, P.RULE_2026_12_09, BETWEEN)
    with pytest.raises(ValueError, match="--between-process"):
        P.counted_metrics(new, new, P.RULE_2026_12_14)
    # A matrix from before the sharpness was read
    with pytest.raises(ValueError, match="has not read"):
        P.counted_metrics(matrix(), matrix(), P.RULE_2026_12_14, BETWEEN)
    with pytest.raises(ValueError, match="lmd: no between-process"):
        P.counted_metrics(new, new, P.RULE_2026_12_14, {k: v for k, v in BETWEEN.items() if k != "lmd"})
    with pytest.raises(ValueError, match="sharpness_ratio: the matrix ranks it in 'shape'"):
        P.counted_metrics(matrix_14(families={"sharpness_ratio": "shape"}), new, P.RULE_2026_12_14, BETWEEN)


def test_load_between(tmp_path):
    path = tmp_path / "between_process.json"
    path.write_text(json.dumps({"clip": "/data/x", "between": {"lmd": 0.004, "lag": 0}}))
    assert P.load_between(path) == {"lmd": 0.004, "lag": 0.0}
    with pytest.raises(FileNotFoundError, match="between_process"):
        P.load_between(tmp_path / "missing.json")


# --------------------------------------------------------------------------- the score


def test_score_family_and_final():
    ms = metrics()
    res = P.score(entries([quality(0.1), quality(1.0)]), ms)
    # The lag (0 for both) ties; every other metric puts the better one first
    assert res["names"][res["order"][0]] == "a:t1"
    for f in P.FAMILIES:
        keys = [m.key for m in ms if m.family == f]
        np.testing.assert_allclose(res["family"][f], np.mean([res["ranks"][k] for k in keys], axis=0))
    np.testing.assert_allclose(res["final"], np.mean([res["family"][f] for f in P.FAMILIES], axis=0))
    assert res["ranks"]["lag"].tolist() == [1.0, 1.0]
    assert res["ranks"]["lip_de"].tolist() == [2.0, 1.0]
    # A leak distance ranks highest best: further from the edited frame
    assert res["ranks"]["contour_edited"].tolist() == [2.0, 1.0]


def test_dropping_all_tied_metrics():
    ms = metrics()
    res = P.score(entries([quality(0.2), quality(0.8)]), ms, drop_all_tied=True)
    assert "lag" not in res["ranks"] and "lip_de" in res["ranks"]
    # A family left with no metric cannot be scored
    with pytest.raises(ValueError, match="no metric"):
        P.score(entries([report({}), report({})]), ms, drop_all_tied=True)


def test_a_missing_or_undefined_reading_stops_the_rule():
    ms = metrics()
    with pytest.raises(ValueError, match="nan"):
        P.score(entries([report({"teeth_corr": float("nan")}), report({})]), ms)
    r = report({})
    del r["cross"]["mouth_appearance"]["lip_de"]
    with pytest.raises(KeyError, match="lip_de"):
        P.score(entries([r, report({})]), ms)


def test_check_entries_wants_one_clip_and_one_driver():
    sel = matrix()
    assert "2 reports" in P.check_entries(entries([report({}), report({})]), sel)[0]
    with pytest.raises(ValueError, match="obama_bench_test"):
        P.check_entries(entries([report({}, clip="obama_bench_test")]), sel)
    with pytest.raises(ValueError, match="drivers"):
        P.check_entries(entries([report({}), report({}, driver="cross (other)")]), sel)


def test_check_entries_reads_another_preparation_only_when_named():
    sel = matrix()
    stable = entries([report({}, clip="obama_bench_select_stable"), report({}, clip="obama_bench_select_stable")])
    with pytest.raises(ValueError, match="obama_bench_select_stable"):
        P.check_entries(stable, sel)
    notes = P.check_entries(stable, sel, ["obama_bench_select_stable"])
    assert "obama_bench_select_stable" in notes[0]
    assert any("thresholds" in n and "obama_bench_select_stable" in n for n in notes[1:])
    with pytest.raises(ValueError, match="obama_bench_test"):
        P.check_entries(entries([report({}, clip="obama_bench_test")]), sel, ["obama_bench_select_stable"])


def test_pairwise_copeland():
    ms = metrics()
    res = P.score(entries([quality(0.5), quality(0.0), quality(1.0)]), ms)
    pw = P.pairwise(res, ms)
    assert pw["copeland"].tolist() == [0, -2, 2]
    assert pw["condorcet"] == ["a:t2"]


def test_places_share_equal_scores():
    assert P.places(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [3, 1, 3, 2]
    assert P.places(np.array([5.0, -1.0, 5.0]), higher_better=True).tolist() == [1, 3, 1]


def test_variants_and_the_blur_trial():
    ms = metrics()
    es = entries([quality(0.5, blur_sigma=1.2), quality(0.5, blur_sigma=1.2), quality(0.9, blur_sigma=0.8)])
    alts = P.variants(es, ms, same=[("a:t0", "a:t1")], without=["a:t2"], blur_trial=P.BLUR_TRIAL_THRESHOLD)
    dropped = next(v for k, v in alts.items() if k.startswith("duplicates dropped"))
    assert dropped["names"] == ["a:t0", "a:t2"]
    assert alts["without a:t2"]["names"] == ["a:t0", "a:t1"]
    trial = alts[P.blur_trial_label(P.BLUR_TRIAL_THRESHOLD)]
    assert "not the rule" in P.blur_trial_label(P.BLUR_TRIAL_THRESHOLD)
    assert trial["ranks"]["blur_sigma"].tolist() == [2.0, 2.0, 1.0]
    n_appearance = sum(m.family == "appearance" for m in ms)
    np.testing.assert_allclose(
        trial["family"]["appearance"],
        (P.score(es, ms)["family"]["appearance"] * n_appearance + trial["ranks"]["blur_sigma"]) / (n_appearance + 1))
    with pytest.raises(ValueError, match="Unknown"):
        P.variants(es, ms, without=["a:t9"])


def test_the_sharpness_ranks_nearest_one_and_the_seam_lowest():
    ms, _ = P.counted_metrics(matrix_14(), matrix_14(), P.RULE_2026_12_14, BETWEEN)
    es = entries([report({"sharpness_ratio": 0.7, "de_inside": 3.0}),
                  report({"sharpness_ratio": 1.05, "de_inside": 1.0}),
                  report({"sharpness_ratio": 1.3, "de_inside": 1.01})])
    res = P.score(es, ms)
    assert res["ranks"]["sharpness_ratio"].tolist() == [2.0, 1.0, 2.0]
    assert res["ranks"]["de_inside"].tolist() == [3.0, 1.0, 1.0]


def test_the_image_trial_adds_the_two_readings_to_the_2026_12_09_rule():
    ms = metrics()
    trial = P.image_trial_metrics(matrix(KEYS + ("de_inside",)))
    by_key = {m.key: m for m in trial}
    assert by_key["sharpness_ratio"].threshold == P.IMAGE_TRIAL_THRESHOLD
    assert by_key["de_inside"].threshold == pytest.approx(P.PRINTED_TIE["de_inside"])
    assert {m.family for m in trial} == {"appearance"}
    es = entries([quality(0.5, sharpness_ratio=0.8), quality(0.5, sharpness_ratio=0.95, de_inside=2.0),
                  quality(0.9)])
    label = P.image_trial_label(trial)
    assert "not the rule" in label
    res = P.variants(es, ms, image_trial=trial)[label]
    assert res["ranks"]["sharpness_ratio"].tolist() == [3.0, 1.0, 2.0]
    assert res["ranks"]["de_inside"].tolist() == [2.0, 1.0, 2.0]
    n_appearance = sum(m.family == "appearance" for m in ms)
    np.testing.assert_allclose(
        res["family"]["appearance"],
        (P.score(es, ms)["family"]["appearance"] * n_appearance + res["ranks"]["sharpness_ratio"]
         + res["ranks"]["de_inside"]) / (n_appearance + 2))
    with pytest.raises(ValueError, match="fails the seam"):
        P.image_trial_metrics(matrix(KEYS + ("de_inside",), verdicts={"de_inside": "fails"}))
    with pytest.raises(ValueError, match="no verdict or floor"):
        P.image_trial_metrics(matrix())
    new, _ = P.counted_metrics(matrix_14(), matrix_14(), P.RULE_2026_12_14, BETWEEN)
    with pytest.raises(ValueError, match="already counted"):
        P.variants(es, new, image_trial=trial)


# --------------------------------------------------------------------------- the run list and the command line


def write_inputs(tmp: Path, runs: Dict[str, Dict[str, dict]], matrix_of=matrix) -> Dict[str, Path]:
    """Matrices (matrix_of()) and one score file per run under tmp; returns their paths."""
    paths = {"select": tmp / "select.json", "test": tmp / "test.json"}
    paths["select"].write_text(json.dumps(matrix_of()))
    paths["test"].write_text(json.dumps(matrix_of()))
    for label, reports in runs.items():
        paths[label] = tmp / f"scores_{label}.json"
        paths[label].write_text(json.dumps(reports))
    return paths


def test_load_runs(tmp_path):
    spec = {"runs": [{"label": "a", "name": "Run A #1", "folder": "run-a", "recipe": "Run A", "seed": 42,
                      "scores": "x.json", "train_log": None, "same": [["best", "best_sync"]],
                      "left_out": {"ema_epoch004": "degenerate"}}]}
    path = tmp_path / "runs.json"
    path.write_text(json.dumps(spec))
    (run,) = P.load_runs(path)
    assert run.same == (("best", "best_sync"),) and run.train_log is None and run.seed == 42
    spec["runs"].append(dict(spec["runs"][0]))
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="repeat"):
        P.load_runs(path)
    spec["runs"] = [dict(spec["runs"][0], same=[["best"]])]
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="pair"):
        P.load_runs(path)


def test_the_command_line_writes_the_pick(tmp_path):
    paths = write_inputs(tmp_path, {
        "a": {"best": quality(0.9), "best_sync": quality(0.9, tag="best_sync")},
        "b": {"best": quality(0.2, folder="run-b")},
    })
    out, js = tmp_path / "pick.md", tmp_path / "pick.json"
    P.main([f"a={paths['a']}", f"b={paths['b']}", "--select-matrix", str(paths["select"]),
            "--test-matrix", str(paths["test"]), "--same", "a:best=a:best_sync", "--blur-trial", "--per-run",
            "--out", str(out), "--json", str(js)])
    text = out.read_text(encoding="utf-8")
    assert "## The pick" in text and "**`a:best`**" in text
    assert "duplicates dropped (a:best_sync)" in text
    assert P.blur_trial_label(P.BLUR_TRIAL_THRESHOLD) in text
    assert "### b (1 checkpoints)" in text
    assert f"The rule as set on {P.RULE_2026_12_09} (DA-03); between-process differences: EX-23's." in text
    dump = json.loads(js.read_text(encoding="utf-8"))
    assert dump["rule"] == P.RULE_2026_12_09
    assert dump["order"][-1] == "b:best"
    assert set(dump["checkpoints"]) == {"a:best", "a:best_sync", "b:best"}


def test_the_command_line_ranks_by_the_2026_12_14_rule(tmp_path):
    paths = write_inputs(tmp_path, {"a": {"best": quality(0.9, sharpness_ratio=0.97, de_inside=1.0)},
                                    "b": {"best": quality(0.2, folder="run-b")}}, matrix_of=matrix_14)
    between = tmp_path / "between_process.json"
    between.write_text(json.dumps({"between": BETWEEN}))
    out, js = tmp_path / "pick.md", tmp_path / "pick.json"
    common = [f"a={paths['a']}", f"b={paths['b']}", "--select-matrix", str(paths["select"]),
              "--test-matrix", str(paths["test"]), "--rule", P.RULE_2026_12_14]
    P.main(common + ["--between-process", str(between), "--out", str(out), "--json", str(js)])
    text = out.read_text(encoding="utf-8")
    assert f"The rule as set on {P.RULE_2026_12_14} (DA-03); between-process differences:" in text
    assert "between_process.json" in text and "measured with this clip" in text
    assert "**`a:best`**" in text
    dump = json.loads(js.read_text(encoding="utf-8"))
    assert dump["rule"] == P.RULE_2026_12_14
    counted = {m["key"]: m for m in dump["metrics"]}
    assert counted["sharpness_ratio"]["family"] == counted["de_inside"]["family"] == "appearance"
    assert dump["checkpoints"]["a:best"]["values"]["sharpness_ratio"] == 0.97
    with pytest.raises(ValueError, match="--between-process"):
        P.main(common + ["--out", str(out)])


def test_the_command_line_rejects_an_unknown_same_pair(tmp_path):
    paths = write_inputs(tmp_path, {"a": {"best": report({})}})
    with pytest.raises(ValueError, match="unknown"):
        P.main([f"a={paths['a']}", "--select-matrix", str(paths["select"]), "--test-matrix", str(paths["test"]),
                "--same", "a:best=a:final"])


# --------------------------------------------------------------------------- the pooled pick (laptop data)

POOLED = P.repo_path(Path("output/evaluation/da03/pick_pooled.json"))


@pytest.mark.skipif(not POOLED.exists() or not P.repo_path(P.SELECT_MATRIX).exists(),
                    reason="the laptop's score files and DA-03's pooled result are gitignored")
def test_the_rule_reproduces_the_pooled_pick():
    """DA-03's pooled pick (pick_pooled.json, made by the scratch script the rule was first run
    with): the same order and the same final score for every checkpoint it ranked. Checkpoints
    scored since are left out, since a rank counts the other checkpoints ranked with it."""
    runs = P.load_runs(P.RUNS)
    ms, _ = P.counted_metrics(P.load_matrix(P.SELECT_MATRIX), P.load_matrix(P.TEST_MATRIX))
    es, _ = P.load_scores([(r.label, r.scores) for r in runs])
    pooled = json.loads(POOLED.read_text(encoding="utf-8"))
    es = [e for e in es if e.name in pooled["checkpoints"]]
    assert {e.name for e in es} == set(pooled["checkpoints"])
    res = P.score(es, ms)
    assert [res["names"][i] for i in res["order"]] == pooled["order"]
    assert {n: float(res["final"][i]) for i, n in enumerate(res["names"])} == \
        {n: c["final"] for n, c in pooled["checkpoints"].items()}
    assert [{**m.__dict__, "path": m.path} for m in ms] == pooled["metrics"]
