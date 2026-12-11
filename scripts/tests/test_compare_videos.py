"""
Tests of the comparison videos (scripts/evaluation/tools/compare_videos/): the windows, the
disagreement measure, the spec's and the renders' checks, and a small video end to end.
Synthetic inputs; no model and no clip on disk.

    .venv\\Scripts\\python.exe -m pytest scripts/tests/test_compare_videos.py -q --tb=short
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import ImageFont

from flash_lips.scripts.evaluation.config import SYNC_CONFIG
from flash_lips.scripts.evaluation.tools.compare_videos import build as C

S = C.SETTINGS
SPF = SYNC_CONFIG.SAMPLE_RATE // SYNC_CONFIG.FPS


# --------------------------------------------------------------------------- windows

def test_windows_take_the_strongest_runs_strongest_first():
    d = np.zeros(100)
    d[10:15], d[60:65], d[90:95] = 5.0, 3.0, 4.0
    windows = C.pick_windows(d, 5, 3)
    assert [(w.rank, w.start, w.stop) for w in windows] == [(1, 10, 15), (2, 90, 95), (3, 60, 65)]
    assert [w.disagreement for w in windows] == pytest.approx([5.0, 4.0, 3.0])


def test_windows_never_overlap_and_weaken_in_order():
    d = np.random.default_rng(0).random(500)
    windows = C.pick_windows(d, 30, 8)
    assert len(windows) == 8
    starts = sorted(w.start for w in windows)
    assert all(b - a >= 30 for a, b in zip(starts, starts[1:]))
    strengths = [w.disagreement for w in windows]
    assert strengths == sorted(strengths, reverse=True)
    for w in windows:
        assert w.disagreement == pytest.approx(d[w.start:w.stop].mean())
    # The first is the strongest run anywhere
    best = max(range(500 - 30 + 1), key=lambda s: d[s:s + 30].mean())
    assert windows[0].start == best


@pytest.mark.parametrize("peak, expected_start", [(0, 0), (99, 90)])
def test_windows_reach_the_clip_edges(peak, expected_start):
    d = np.zeros(100)
    d[peak] = 1.0
    window = C.pick_windows(d, 10, 1)[0]
    assert (window.start, window.stop) == (expected_start, expected_start + 10)


def test_windows_stop_when_no_more_fit():
    # 10 frames, windows of 4: ties go to the earliest run, so 0-3 and 4-7; 6-9 would overlap
    windows = C.pick_windows(np.ones(10), 4, 5)
    assert [(w.start, w.stop) for w in windows] == [(0, 4), (4, 8)]


def test_a_window_as_long_as_the_clip_is_the_clip():
    windows = C.pick_windows(np.arange(7.0), 7, 3)
    assert [(w.start, w.stop) for w in windows] == [(0, 7)]


@pytest.mark.parametrize("d, length, count, match", [
    (np.ones(5), 6, 1, "longer than the clip"),
    (np.ones(5), 0, 1, "at least 1"),
    (np.ones(5), 2, 0, "at least 1"),
    (np.ones((5, 2)), 2, 1, "one value per frame"),
])
def test_windows_reject_impossible_requests(d, length, count, match):
    with pytest.raises(ValueError, match=match):
        C.pick_windows(d, length, count)


# --------------------------------------------------------------------------- disagreement

def _hole(h=16, w=16):
    hole = np.zeros((h, w), dtype=bool)
    hole[8:, 4:12] = True
    return hole


def test_disagreement_is_the_mean_absolute_difference_inside_the_hole():
    hole = _hole()
    a = np.full((3, 16, 16, 3), 100, dtype=np.uint8)
    b = a.copy()
    b[:, hole] += 6
    b[:, ~hole] = 0  # outside the hole: not counted
    np.testing.assert_allclose(C.frame_disagreement([a, b], hole), [6.0, 6.0, 6.0])


def test_disagreement_averages_the_channels():
    hole = _hole()
    a = np.full((1, 16, 16, 3), 50, dtype=np.uint8)
    b = a.copy()
    b[0, hole, 1] = 59  # one channel of three, 9 levels: a mean of 3
    assert C.frame_disagreement([a, b], hole)[0] == pytest.approx(3.0)


def test_disagreement_of_more_renders_is_the_largest_pair():
    hole = _hole()
    a = np.full((2, 16, 16, 3), 100, dtype=np.uint8)
    b, c = a + 3, a.copy()
    c[1] += 10
    # frame 0: pairs 3, 0, 3; frame 1: pairs 3, 10, 7
    np.testing.assert_allclose(C.frame_disagreement([a, b, c], hole), [3.0, 10.0])


def test_disagreement_does_not_depend_on_the_chunks():
    rng = np.random.default_rng(1)
    hole = _hole()
    a, b = (rng.integers(0, 256, (11, 16, 16, 3), dtype=np.uint8) for _ in range(2))
    np.testing.assert_allclose(C.frame_disagreement([a, b], hole, chunk=3), C.frame_disagreement([a, b], hole, chunk=64))


def test_disagreement_rejects_mismatched_inputs():
    hole = _hole()
    a = np.zeros((2, 16, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="two renders"):
        C.frame_disagreement([a], hole)
    with pytest.raises(ValueError, match="differ in shape"):
        C.frame_disagreement([a, a[:1]], hole)
    with pytest.raises(ValueError, match="does not fit"):
        C.frame_disagreement([a, a], _hole(8, 8))
    with pytest.raises(ValueError, match="does not fit"):
        C.frame_disagreement([a, a], np.zeros((16, 16), dtype=bool))


def test_difference_heat_runs_from_the_maps_first_colour_to_its_last():
    lut = C.heat_lut(S.HEAT_MAP)
    a = np.zeros((2, 2, 3), dtype=np.uint8)
    b = a.copy()
    b[0, 1] = 31  # 31 levels in every channel, times 8: 248, just under the top
    b[1, 1] = 200
    heat = C.difference_heat(a, b, 8.0, lut)
    np.testing.assert_array_equal(heat[0, 0], lut[0])
    np.testing.assert_array_equal(heat[1, 1], lut[255])
    assert heat[0, 1].tolist() == lut[248].tolist()


def test_the_zoom_box_grows_by_the_margin_within_the_frame():
    hole = _hole()
    assert C.hole_box(hole, 0) == (8, 16, 4, 12)
    assert C.hole_box(hole, 3) == (5, 16, 1, 15)
    assert C.hole_box(hole, 10) == (0, 16, 0, 16)
    with pytest.raises(ValueError, match="empty"):
        C.hole_box(np.zeros((4, 4), dtype=bool), 1)


# --------------------------------------------------------------------------- the spec

def _spec_data(tmp_path: Path, n: int = 2) -> dict:
    videos = []
    for i in range(n):
        video = tmp_path / f"r{i}.mkv"
        video.write_bytes(b"")
        videos.append(str(video))
    return {"title": ["A against B"], "clip": str(tmp_path / "clip"), "driven": "cross",
            "hole": str(tmp_path / "editor.pt"),
            "panels": [{"video": v, "lines": [f"Model {i}"]} for i, v in enumerate(videos)]}


def _write(tmp_path: Path, data) -> Path:
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_a_valid_spec_loads(tmp_path):
    data = _spec_data(tmp_path, 3)
    spec = C.load_spec(_write(tmp_path, data))
    assert spec.title == ("A against B",)
    assert spec.driven == "cross" and spec.clip_audio is None
    assert [p.lines for p in spec.panels] == [("Model 0",), ("Model 1",), ("Model 2",)]


def test_relative_paths_are_taken_from_the_repository(tmp_path):
    data = _spec_data(tmp_path)
    data["clip"], data["clip_audio"] = "data/characters/x", "clips/x.mp4"
    spec = C.parse_spec(data)
    assert spec.clip == C._REPO_ROOT / "data/characters/x"
    assert spec.clip_audio == C._REPO_ROOT / "clips/x.mp4"


@pytest.mark.parametrize("change, match", [
    (lambda d: d.pop("hole"), "lacks"),
    (lambda d: d.update(windows=3), "unknown keys"),
    (lambda d: d.update(driven="both"), "'driven'"),
    (lambda d: d.update(title="A against B"), "'title'"),
    (lambda d: d["panels"].pop(), f"{S.MIN_PANELS} to {S.MAX_PANELS}"),
    (lambda d: d["panels"].extend(d["panels"][:1] * (S.MAX_PANELS - 1)), f"{S.MIN_PANELS} to {S.MAX_PANELS}"),
    (lambda d: d["panels"][1].update(lines=[]), "Panel 2's 'lines'"),
    (lambda d: d["panels"][1].update(lines=[""]), "Panel 2's 'lines'"),
    (lambda d: d["panels"][0].update(colour="red"), "Panel 1 must be an object"),
    (lambda d: d["panels"][1].update(video=d["panels"][0]["video"]), "appears twice"),
])
def test_a_wrong_spec_is_refused(tmp_path, change, match):
    data = _spec_data(tmp_path)
    change(data)
    with pytest.raises(ValueError, match=match):
        C.load_spec(_write(tmp_path, data))


def test_a_spec_with_a_missing_render_or_broken_json_is_refused(tmp_path):
    data = _spec_data(tmp_path)
    data["panels"][1]["video"] = str(tmp_path / "missing.mkv")
    with pytest.raises(FileNotFoundError, match="Panel 2's render"):
        C.load_spec(_write(tmp_path, data))
    (tmp_path / "spec.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        C.load_spec(tmp_path / "spec.json")
    with pytest.raises(FileNotFoundError):
        C.load_spec(tmp_path / "none.json")


def test_options_out_of_range_are_named():
    C.Options().check()
    with pytest.raises(ValueError, match="windows.*zoom.*slow"):
        C.Options(windows=0, zoom=0, slow=0).check()


# --------------------------------------------------------------------------- the renders' checks

def _clip_frames(n=6, h=32, w=32):
    return np.random.default_rng(2).integers(0, 256, (n, h, w, 3), dtype=np.uint8)


def _render(frames, audio, name="r.mkv", fps=SYNC_CONFIG.FPS):
    return C.Render(Path(name), frames, float(fps), audio)


def _render_hole(h=32, w=32):
    hole = np.zeros((h, w), dtype=bool)
    hole[20:, 4:28] = True
    return hole


def test_renders_of_the_clip_pass():
    clip = _clip_frames()
    audio = np.arange(len(clip) * SPF, dtype=np.int16)
    hole = _render_hole()
    edited = clip.copy()
    edited[:, hole] = 0  # the hole regenerated
    rms = C.check_renders([_render(edited, audio), _render(clip, audio, "s.mkv")], clip, audio, hole, "cross")
    assert rms == [0.0, 0.0]


def test_a_render_of_another_length_is_refused():
    clip, hole = _clip_frames(), _render_hole()
    audio = np.zeros(len(clip) * SPF, dtype=np.int16)
    with pytest.raises(ValueError, match=r"clip's 6 frames: b\.mkv has 5"):
        C.check_renders([_render(clip, audio), _render(clip[:5], audio, "b.mkv")], clip, audio, hole, "cross")


def test_a_render_with_another_drivers_audio_is_refused():
    clip, hole = _clip_frames(), _render_hole()
    driver_audio = np.arange(len(clip) * SPF, dtype=np.int16)
    own_audio = np.roll(driver_audio, 3 * SPF)
    with pytest.raises(ValueError, match="cross-driven driver's audio.*stage1_self.mkv"):
        C.check_renders([_render(clip, driver_audio), _render(clip, own_audio)], clip, driver_audio, hole, "cross")


def test_a_render_of_other_frames_is_refused():
    clip, hole = _clip_frames(), _render_hole()
    audio = np.zeros(len(clip) * SPF, dtype=np.int16)
    other = np.roll(clip, 1, axis=0)
    with pytest.raises(ValueError, match="does not edit this clip's frames"):
        C.check_renders([_render(clip, audio), _render(other, audio, "o.mkv")], clip, audio, hole, "self")


def test_a_render_at_another_frame_rate_is_refused():
    clip, hole = _clip_frames(), _render_hole()
    audio = np.zeros(len(clip) * SPF, dtype=np.int16)
    with pytest.raises(ValueError, match="fps"):
        C.check_renders([_render(clip, audio), _render(clip, audio, fps=30)], clip, audio, hole, "self")


# --------------------------------------------------------------------------- the video

def test_the_font_is_scalable():
    assert isinstance(C.load_font(S.FONT_PX), ImageFont.FreeTypeFont)
    assert isinstance(C.load_font(S.FONT_PX, bold=True), ImageFont.FreeTypeFont)


# Small panels need small text and short cards
_SMALL = dataclasses.replace(S, FONT_PX=7, TITLE_FONT_PX=8, PAD_PX=2, CARD_MARGIN_PX=4, CARD_SECONDS=0.2,
                             LEGEND_BAR_PX=4, TIMELINE_PX=3)


def _material(n=40, burst=range(20, 30), labels=(("Model one",), ("Model two", "second line"))):
    rng = np.random.default_rng(3)
    hole = np.zeros((64, 64), dtype=bool)
    hole[30:, 8:56] = True
    a = rng.integers(60, 200, (n, 64, 64, 3), dtype=np.uint8)
    b = a.copy()
    b[:, hole] += 2
    for t in burst:
        b[t, hole] += 40
    audio = (1000 * np.sin(np.arange(n * SPF) / 10)).astype(np.int16)
    return C.Material(title=("A test",), labels=labels, renders=(a, b), driver=a, driver_lines=("Driver",),
                      audio=audio, hole=hole)


def _decoded(path: Path):
    import av

    with av.open(str(path)) as c:
        kinds = sorted(s.type for s in c.streams)
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    return kinds, frames


def test_a_small_comparison_end_to_end(tmp_path):
    options = C.Options(windows=2, seconds=0.4, margin=2, zoom=5, gain=4.0, slow=1, threads=1)
    out = tmp_path / "cmp.mp4"
    report = C.make_comparison(_material(), out, options, _SMALL)
    length = round(0.4 * SYNC_CONFIG.FPS)
    card = round(_SMALL.CARD_SECONDS * SYNC_CONFIG.FPS)
    kinds, frames = _decoded(out)
    assert kinds == ["audio", "video"]
    assert len(frames) == report["video_frames"] == 2 * (card + length)
    assert frames[0].shape[:2][::-1] == tuple(report["size"])
    # The burst wins: window 1 lies inside frames 20-29
    first = report["windows"][0]
    assert first["rank"] == 1 and 20 <= first["frames"][0] and first["frames"][1] <= 29
    assert first["over_median"] > 1
    assert C.summary_path(out).is_file()


def test_slow_motion_repeats_frames_and_drops_the_sound(tmp_path):
    options = C.Options(windows=1, seconds=0.2, margin=2, zoom=5, gain=4.0, slow=3, threads=1)
    out = tmp_path / "slow.mp4"
    report = C.make_comparison(_material(), out, options, _SMALL)
    kinds, frames = _decoded(out)
    assert kinds == ["video"]
    assert len(frames) == report["video_frames"] == round(_SMALL.CARD_SECONDS * SYNC_CONFIG.FPS) + 3 * 5


def test_a_label_too_wide_for_its_panel_is_refused(tmp_path):
    options = C.Options(windows=1, seconds=0.2, margin=2, zoom=5, gain=4.0, threads=1)
    material = _material(labels=(("Model one",), ("A label far too long to fit above a panel this narrow, however small its letters are",)))
    with pytest.raises(ValueError, match="px wide"):
        C.make_comparison(material, tmp_path / "x.mp4", options, _SMALL)


def test_identical_renders_are_refused(tmp_path):
    material = dataclasses.replace(_material(burst=()), renders=(_material().renders[0],) * 2)
    with pytest.raises(ValueError, match="identical"):
        C.make_comparison(material, tmp_path / "x.mp4", C.Options(windows=1, seconds=0.2, zoom=5, threads=1), _SMALL)
