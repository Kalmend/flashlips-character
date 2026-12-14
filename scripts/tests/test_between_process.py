"""
Tests of DA-03's between-process differences (scripts/evaluation/between_process.py): the
largest difference of every cross reading over the pairs of reports of the same weights, the
checks that a group's reports are of one scoring set-up, and the command line, on synthetic
stage1 reports.

    .venv\\Scripts\\python.exe -m pytest scripts/tests/test_between_process.py -q --tb=short
"""

import json
from pathlib import Path
from typing import Dict

import pytest

from flash_lips.scripts.evaluation import between_process as B
from flash_lips.scripts.evaluation import pick as P

CLIP = "/data/characters/obama_bench_select_stable_a"
DRIVER = "cross (obama_bench_select_stable_a shifted by 742 frames)"


def report(shift: float = 0.0, editor: str = "/runs/a/visual_editor_ema_epoch049.pt", clip: str = CLIP,
           driver: str = DRIVER, **values: float) -> dict:
    """A stage1 report holding every cross reading B reads, each 0.5 + shift unless given."""
    cross: Dict[str, dict] = {"driver": driver}
    for key, (block, name) in B.cross_paths().items():
        cross.setdefault(block, {})[name] = values.get(key, 0.5 + shift)
    return {"checkpoint": {"editor": editor}, "clip": {"directory": clip, "frames": 1485}, "cross": cross}


def write(tmp: Path, name: str, rep: dict) -> Path:
    path = tmp / f"{name}.json"
    path.write_text(json.dumps(rep), encoding="utf-8")
    return path


def test_the_paths_cover_every_reading_the_rule_can_count():
    paths = B.cross_paths()
    assert paths["sharpness_ratio"] == ("mouth_blur_matched", "sharpness_ratio")
    assert paths["de_inside"] == ("seam", "de_inside") and paths["sync_c"] == ("sync", "lse_c")
    assert paths["lmd"] == (P.EX21_BLOCK, "lmd")
    assert not set(paths) & P.SELF_ONLY
    # Every key with EX-23's between-process difference has a path
    assert set(P.BETWEEN_PROCESS) <= set(paths)


def test_the_difference_is_the_largest_over_the_pairs(tmp_path):
    a = [write(tmp_path, f"a{i}", report(s, lmd=l)) for i, (s, l) in enumerate([(0.0, 2.0), (0.01, 2.3), (0.004, 2.1)])]
    b = [write(tmp_path, f"b{i}", report(s, editor="/runs/a/visual_editor_ema_epoch039.pt"))
         for i, s in enumerate([0.0, 0.02])]
    result = B.measure({"ema049": a, "ema039": b})
    assert result["pairs"] == 3 + 1
    assert result["between"]["sync_c"] == pytest.approx(0.02)
    assert result["largest_pair"]["sync_c"]["group"] == "ema039"
    assert result["between"]["lmd"] == pytest.approx(0.3)
    assert result["largest_pair"]["lmd"] == {"group": "ema049", "a": str(a[0]), "b": str(a[1])}
    assert len(result["differences"]["lmd"]) == 4
    assert result["clip"] == CLIP
    # pick.py reads it as the 2026-12-14 rule's between-process differences
    out = tmp_path / "between_process.json"
    out.write_text(json.dumps(result), encoding="utf-8")
    assert P.load_between(out)["lmd"] == pytest.approx(0.3)


def test_a_group_must_hold_two_reports_of_one_scoring(tmp_path):
    one = write(tmp_path, "one", report())
    with pytest.raises(ValueError, match="needs two"):
        B.measure({"g": [one]})
    with pytest.raises(ValueError, match="different clips"):
        B.measure({"g": [one, write(tmp_path, "clip", report(clip="/data/characters/other"))]})
    with pytest.raises(ValueError, match="different drivers"):
        B.measure({"g": [one, write(tmp_path, "driver", report(driver="cross (other)"))]})
    renamed = write(tmp_path, "renamed", report(0.001, editor="/runs/a/visual_editor_best_sync.pt"))
    with pytest.raises(ValueError, match="--different-files"):
        B.measure({"g": [one, renamed]})
    assert B.measure({"g": [one, renamed]}, different_files=True)["between"]["lmd"] == pytest.approx(0.001)
    # Two groups on two clips
    other = [write(tmp_path, f"o{i}", report(clip="/data/characters/other")) for i in range(2)]
    with pytest.raises(ValueError, match="different clips"):
        B.measure({"g": [one, write(tmp_path, "two", report())], "o": other})


def test_a_missing_or_undefined_reading_stops_it(tmp_path):
    one = write(tmp_path, "one", report())
    lacking = report()
    del lacking["cross"]["mouth_blur_matched"]["sharpness_ratio"]
    with pytest.raises(KeyError, match="cross.mouth_blur_matched.sharpness_ratio"):
        B.measure({"g": [one, write(tmp_path, "lacking", lacking)]})
    with pytest.raises(ValueError, match="nan"):
        B.measure({"g": [one, write(tmp_path, "nan", report(lmd=float("nan")))]})


def test_the_command_line(tmp_path):
    files = [write(tmp_path, f"r{i}", report(0.003 * i)) for i in range(3)]
    matrix = {"clip": {"directory": CLIP}, "noise_floor": {"full": {"metrics": {"lmd": {"half_width": 0.6}}}}}
    mpath = write(tmp_path, "matrix", matrix)
    out, md = tmp_path / "between.json", tmp_path / "between.md"
    B.main(["g=" + ",".join(str(f) for f in files), "--out", str(out), "--md", str(md),
            "--select-matrix", str(mpath)])
    assert json.loads(out.read_text(encoding="utf-8"))["between"]["lmd"] == pytest.approx(0.006)
    text = md.read_text(encoding="utf-8")
    assert "3 pairs" in text and "| `lmd` | 0.006 | g | 0.6 | 0.01 |" in text
    with pytest.raises(ValueError, match="twice"):
        B.parse_groups(["g=a.json,b.json", "g=c.json,d.json"])
    with pytest.raises(ValueError, match="label="):
        B.parse_groups(["a.json"])
