"""
Tests of the frame browser (scripts/evaluation/tools/compare_videos/browse.py): which frames are
kept, the outlines, the files written, the data embedded in the page and the inputs refused.
Synthetic inputs; no model and no clip on disk.

    .venv\\Scripts\\python.exe -m pytest scripts/tests/test_compare_browse.py -q --tb=short
"""

import dataclasses
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from flash_lips.scripts.evaluation.cli import build_parser, cmd_browse
from flash_lips.scripts.evaluation.config import SYNC_CONFIG
from flash_lips.scripts.evaluation.tools.compare_videos import browse as B
from flash_lips.scripts.evaluation.tools.compare_videos import build as C

S = C.SETTINGS
SPF = SYNC_CONFIG.SAMPLE_RATE // SYNC_CONFIG.FPS


# --------------------------------------------------------------------------- which frames

def test_frames_are_kept_strongest_first():
    d = np.ones(100)
    d[10], d[60], d[90] = 5.0, 3.0, 4.0
    kept = B.pick_frames(d, 3, 4, 0)
    assert [(k.rank, k.frame) for k in kept] == [(1, 10), (2, 90), (3, 60)]
    assert [k.disagreement for k in kept] == [5.0, 4.0, 3.0]


def test_a_flicker_of_a_few_frames_is_kept_once():
    d = np.ones(100)
    d[22:25] = [8.0, 9.0, 10.0]
    d[50] = 7.0
    kept = B.pick_frames(d, 2, 4, 0)
    assert [k.frame for k in kept] == [24, 50]


def test_the_spacing_skips_frames_within_it_and_no_further():
    d = np.zeros(30)
    d[10], d[14], d[15] = 9.0, 8.0, 7.0  # 14 is 4 frames from 10, 15 is 5
    assert [k.frame for k in B.pick_frames(d, 3, 4, 0)] == [10, 15]
    assert [k.frame for k in B.pick_frames(d, 3, 3, 0)] == [10, 14]
    # Spacing 0 keeps neighbouring frames, but never one twice
    assert [k.frame for k in B.pick_frames(d, 3, 0, 0)] == [10, 14, 15]


def test_a_tie_goes_to_the_earlier_frame():
    kept = B.pick_frames(np.ones(20), 3, 4, 0)
    assert [k.frame for k in kept] == [0, 5, 10]


@pytest.mark.parametrize("peak, around", [
    (0, (0, 1, 2)), (1, (0, 1, 2, 3)), (19, (17, 18, 19)), (10, (8, 9, 10, 11, 12)),
])
def test_the_neighbours_stop_at_the_clips_ends(peak, around):
    d = np.zeros(20)
    d[peak] = 1.0
    (kept,) = B.pick_frames(d, 5, 4, 2)
    assert kept.frame == peak and kept.around == around


def test_frames_where_the_renders_agree_are_not_kept():
    d = np.zeros(50)
    d[5], d[30] = 2.0, 1.0
    kept = B.pick_frames(d, 40, 4, 1)
    assert [k.frame for k in kept] == [5, 30]


def test_the_count_stops_the_list():
    d = np.random.default_rng(0).random(300) + 0.1
    kept = B.pick_frames(d, 7, 4, 2)
    assert len(kept) == 7 and [k.rank for k in kept] == list(range(1, 8))
    frames = sorted(k.frame for k in kept)
    assert all(b - a > 4 for a, b in zip(frames, frames[1:]))
    assert kept[0].frame == int(np.argmax(d))
    assert [k.disagreement for k in kept] == sorted((k.disagreement for k in kept), reverse=True)


@pytest.mark.parametrize("d, count, spacing, neighbours, match", [
    (np.ones(5), 0, 4, 2, "at least 1"),
    (np.ones(5), 1, -1, 2, "0 or more"),
    (np.ones(5), 1, 4, -1, "0 or more"),
    (np.ones((5, 2)), 1, 4, 2, "one value per frame"),
    (np.ones(0), 1, 4, 2, "one value per frame"),
])
def test_impossible_requests_are_refused(d, count, spacing, neighbours, match):
    with pytest.raises(ValueError, match=match):
        B.pick_frames(d, count, spacing, neighbours)


# --------------------------------------------------------------------------- outlines

def test_the_outline_runs_along_the_pixels_edges():
    region = np.zeros((8, 10), dtype=bool)
    region[2:5, 3:7] = True
    assert B.outline_path(region) == "M3 2h4M3 5h4M3 2v3M7 2v3"


def test_a_region_running_off_the_crop_is_left_open_there():
    region = np.zeros((8, 10), dtype=bool)
    region[5:, 6:] = True
    assert B.outline_path(region) == "M6 5h4M6 5v3"
    assert B.outline_path(np.zeros((4, 4), dtype=bool)) == ""


def test_the_outline_of_a_notch_follows_each_step():
    region = np.zeros((4, 4), dtype=bool)
    region[1:3, 1:3] = True
    region[1, 2] = False  # an L of three pixels, with 8 pixel edges round it
    path = B.outline_path(region)
    assert sum(int(n) for n in re.findall(r"[hv](\d+)", path)) == 8


# --------------------------------------------------------------------------- the browser

def _material(n=40, renders=2):
    """B differs from A by 2 on the lips everywhere, and by 30, 20, 10 and 5 more in frames
    10, 11, 25 and 39; the driver is A with its lips 4 levels brighter. The lips region is
    rows 40-50, columns 24-39 of every frame; the hole rows 30-63, columns 8-55. A third
    render, if asked for, is A with its lips 50 levels brighter in frame 20."""
    rng = np.random.default_rng(3)
    hole = np.zeros((64, 64), dtype=bool)
    hole[30:, 8:56] = True
    lips = np.zeros((n, 64, 64), dtype=bool)
    lips[:, 40:51, 24:40] = True
    a = rng.integers(60, 200, (n, 64, 64, 3), dtype=np.uint8)
    b = a.copy()
    b[lips] += 2
    for t, extra in ((10, 30), (11, 20), (25, 10), (39, 5)):
        b[t, lips[t]] += extra
    driver = a.copy()
    driver[lips] += 4
    frames, labels = [a, b], [("Model one", "first"), ("Model two",)]
    if renders == 3:
        c = a.copy()
        c[20, lips[20]] += 50
        frames.append(c)
        labels.append(("Model three",))
    audio = np.zeros(n * SPF, dtype=np.int16)
    return C.Material(title=("A test", "second line"), labels=tuple(labels), renders=tuple(frames), driver=driver,
                      driver_lines=("Driver", "the clip later"), audio=audio, hole=hole, lips=lips,
                      lips_description="a test region")


_OPTIONS = B.BrowseOptions(frames=3, spacing=4, neighbours=2, margin=2)


class _Manifest(HTMLParser):
    """The page's script tags, and the JSON of the one with id manifest."""

    def __init__(self):
        super().__init__()
        self.scripts, self.inside, self.data = 0, False, []

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.scripts += 1
            self.inside = dict(attrs).get("id") == "manifest"

    def handle_endtag(self, tag):
        if tag == "script":
            self.inside = False

    def handle_data(self, data):
        if self.inside:
            self.data.append(data)


def _manifest(page: Path) -> dict:
    parser = _Manifest()
    parser.feed(page.read_text(encoding="utf-8"))
    parser.close()
    assert parser.scripts == 2
    return json.loads("".join(parser.data))


def _png(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        assert image.format == "PNG" and image.mode == "RGB"
        return np.asarray(image)


def test_the_kept_frames_and_their_neighbours_are_written(tmp_path):
    out = tmp_path / "frames_page"
    report = B.make_browser(_material(), out, _OPTIONS)
    # Frame 11 is within the spacing of frame 10, so 25 and 39 follow it; 39 is the clip's last
    assert [(k["rank"], k["frame"]) for k in report["kept_frames"]] == [(1, 10), (2, 25), (3, 39)]
    assert [k["disagreement"] for k in report["kept_frames"]] == pytest.approx([32.0, 12.0, 7.0])
    exported = [8, 9, 10, 11, 12, 23, 24, 25, 26, 27, 37, 38, 39]
    names = {f"{t:05d}_{kind}.png" for t in exported for kind in ("driver", "A", "B", "A-driver", "B-driver", "B-A")}
    assert {p.name for p in (out / B.FRAMES_DIR).iterdir()} == names
    assert report["exported_frames"] == len(exported) and report["images"] == len(names)
    files = [out / B.PAGE] + [out / B.FRAMES_DIR / name for name in names]
    assert report["bytes"] == sum(p.stat().st_size for p in files)


def test_the_images_hold_the_crops_and_heat_maps_at_their_own_size(tmp_path):
    material = _material()
    out = tmp_path / "page"
    B.make_browser(material, out, _OPTIONS)
    y0, y1, x0, x1 = C.hole_box(material.hole, _OPTIONS.margin)
    lut = C.heat_lut(S.HEAT_MAP)
    a, b = (r[10, y0:y1, x0:x1] for r in material.renders)
    driver, lips = material.driver[10, y0:y1, x0:x1], material.lips[10, y0:y1, x0:x1]
    folder = out / B.FRAMES_DIR
    np.testing.assert_array_equal(_png(folder / "00010_driver.png"), driver)
    np.testing.assert_array_equal(_png(folder / "00010_A.png"), a)
    np.testing.assert_array_equal(_png(folder / "00010_B.png"), b)
    heat = _png(folder / "00010_B-driver.png")
    np.testing.assert_array_equal(heat, C.lips_heat(b, driver, lips, _OPTIONS.driver_gain, lut, S.BACKGROUND_RGB))
    assert (heat[~lips] == np.array(S.BACKGROUND_RGB, dtype=np.uint8)).all()
    np.testing.assert_array_equal(_png(folder / "00010_B-A.png"), C.difference_heat(b, a, _OPTIONS.gain, lut))
    assert heat.shape == (y1 - y0, x1 - x0, 3)


def test_the_page_embeds_the_data(tmp_path):
    material = _material()
    out = tmp_path / "page"
    inputs = {"spec": "spec.json", "renders": [{"letter": "A", "video": "a.mkv", "top_rms": 3.4}]}
    report = B.make_browser(material, out, _OPTIONS, inputs)
    m = _manifest(out / B.PAGE)
    assert m["title"] == ["A test", "second line"]
    assert m["models"] == [{"letter": "A", "lines": ["Model one", "first"]}, {"letter": "B", "lines": ["Model two"]}]
    assert m["driver_lines"] == ["Driver", "the clip later"] and m["pairs"] == ["A–B"]
    assert m["clip"] == {"frames": 40, "fps": SYNC_CONFIG.FPS}
    y0, y1, x0, x1 = C.hole_box(material.hole, _OPTIONS.margin)
    assert m["crop"] == {"width": x1 - x0, "height": y1 - y0, "rows": [y0, y1 - 1], "columns": [x0, x1 - 1]}
    assert m["options"] == dataclasses.asdict(_OPTIONS)
    assert m["inputs"] == inputs
    assert [(k["rank"], k["frame"], k["around"]) for k in m["kept"]] == [
        (1, 10, [8, 9, 10, 11, 12]), (2, 25, [23, 24, 25, 26, 27]), (3, 39, [37, 38, 39])]
    # Every frame's disagreement, for the timeline; the exported frames' numbers and images
    assert len(m["disagreement"]["values"]) == 40
    assert m["disagreement"]["values"][11] == pytest.approx(22.0) and m["disagreement"]["median"] == pytest.approx(2.0)
    assert sorted(int(t) for t in m["frames"]) == [8, 9, 10, 11, 12, 23, 24, 25, 26, 27, 37, 38, 39]
    f = m["frames"]["10"]
    assert f["disagreement"] == pytest.approx(32.0) and f["pairs"] == [pytest.approx(32.0)]
    assert f["to_driver"] == pytest.approx([4.0, 28.0])
    assert m["to_driver_mean"] == pytest.approx([r["mean"] for r in report["to_driver"]["renders"]])
    assert m["to_driver_mean"][0] == pytest.approx(4.0)
    for t, frame in m["frames"].items():
        paths = [frame["driver"], *frame["mouths"], *frame["to_driver_heat"], *frame["to_a_heat"][1:]]
        assert frame["to_a_heat"][0] is None
        assert all((out / p).is_file() for p in paths)
        assert frame["lips"] == B.outline_path(material.lips[int(t), y0:y1, x0:x1])
    assert m["hole"] == B.outline_path(material.hole[y0:y1, x0:x1])
    assert len(m["scale"]["lut"]) == 256 and m["scale"]["top"] == f"{255 / _OPTIONS.gain:.0f}+"
    assert m["colours"]["lips_edge"] == "rgb({}, {}, {})".format(*S.LIPS_EDGE_RGB)


def test_three_renders_report_each_pair(tmp_path):
    out = tmp_path / "page"
    B.make_browser(_material(renders=3), out, B.BrowseOptions(frames=4, spacing=4, neighbours=0, margin=2))
    m = _manifest(out / B.PAGE)
    assert m["pairs"] == ["A–B", "A–C", "B–C"]
    assert [k["frame"] for k in m["kept"]] == [20, 10, 25, 39]
    for frame in m["frames"].values():
        assert frame["disagreement"] == pytest.approx(max(frame["pairs"]))
    assert m["frames"]["20"]["pairs"] == pytest.approx([2.0, 50.0, 48.0])
    names = {p.name for p in (out / B.FRAMES_DIR).iterdir()}
    assert {"00020_C.png", "00020_C-driver.png", "00020_C-A.png", "00020_B-A.png"} <= names
    assert "00020_A-A.png" not in names


def test_a_label_cannot_close_the_pages_script(tmp_path):
    material = dataclasses.replace(_material(), title=("Ends </script> here",))
    out = tmp_path / "page"
    B.make_browser(material, out, _OPTIONS)
    assert _manifest(out / B.PAGE)["title"] == ["Ends </script> here"]


def test_pngs_the_page_no_longer_shows_are_deleted(tmp_path):
    out = tmp_path / "page"
    folder = out / B.FRAMES_DIR
    folder.mkdir(parents=True)
    (folder / "00099_A.png").write_bytes(b"old")
    (folder / "notes.txt").write_text("kept", encoding="utf-8")
    B.make_browser(_material(), out, _OPTIONS)
    assert not (folder / "00099_A.png").exists()
    assert (folder / "notes.txt").read_text(encoding="utf-8") == "kept"


# --------------------------------------------------------------------------- refused

def test_a_file_as_the_folder_is_refused(tmp_path):
    out = tmp_path / "page.html"
    out.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="written to a folder"):
        B.make_browser(_material(), out, _OPTIONS)
    with pytest.raises(ValueError, match="written to a folder"):
        B.build_browser(tmp_path / "missing.json", out, _OPTIONS)


def test_renders_identical_on_the_lips_are_refused(tmp_path):
    material = _material()
    a = material.renders[0]
    b = a.copy()
    b[:, 30:40] += 9  # in the hole, above the lips region
    with pytest.raises(ValueError, match="identical on the lips"):
        B.make_browser(dataclasses.replace(material, renders=(a, b)), tmp_path / "x", _OPTIONS)


def test_inputs_that_do_not_fit_are_refused(tmp_path):
    material = _material()
    with pytest.raises(ValueError, match="lips region"):
        B.make_browser(dataclasses.replace(material, lips=material.lips[:-1]), tmp_path / "x", _OPTIONS)
    with pytest.raises(ValueError, match="one shape"):
        B.make_browser(dataclasses.replace(material, renders=(material.renders[0], material.renders[1][:-1])),
                       tmp_path / "x", _OPTIONS)
    with pytest.raises(ValueError, match=f"{S.MIN_PANELS} to {S.MAX_PANELS} renders"):
        B.make_browser(dataclasses.replace(material, renders=material.renders[:1], labels=material.labels[:1]),
                       tmp_path / "x", _OPTIONS)
    with pytest.raises(ValueError, match="labels"):
        B.make_browser(dataclasses.replace(material, labels=material.labels[:1]), tmp_path / "x", _OPTIONS)


def test_options_out_of_range_are_named():
    B.BrowseOptions().check()
    with pytest.raises(ValueError, match="frames.*spacing.*neighbours.*margin.*gain.*driver_gain"):
        B.BrowseOptions(frames=0, spacing=-1, neighbours=-1, margin=-1, gain=0, driver_gain=0).check()


def test_a_missing_spec_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="Spec not found"):
        B.build_browser(tmp_path / "none.json", tmp_path / "out", _OPTIONS)


# --------------------------------------------------------------------------- the command

def test_the_command_takes_its_defaults_from_the_settings():
    args = build_parser().parse_args(["browse", "--spec", "spec.json", "--out", "page"])
    assert args.run is cmd_browse
    assert (args.frames, args.spacing, args.neighbours) == (B.BROWSE.FRAMES, B.BROWSE.SPACING, B.BROWSE.NEIGHBOURS)
    assert (args.margin, args.gain, args.driver_gain) == (S.MARGIN_PX, S.GAIN, S.DRIVER_GAIN)
    assert args.top_rms_max == S.TOP_RMS_MAX
    assert args.spec == Path("spec.json") and args.out == Path("page")


def test_the_command_passes_its_limit_above_the_hole():
    from flash_lips.scripts.evaluation.cli import _compare_settings
    args = build_parser().parse_args(["browse", "--spec", "spec.json", "--out", "page", "--top-rms-max", "7"])
    assert _compare_settings(args).TOP_RMS_MAX == 7.0 and S.TOP_RMS_MAX != 7.0
    args.top_rms_max = 0.0
    with pytest.raises(ValueError, match="top-rms-max"):
        _compare_settings(args)
