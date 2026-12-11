"""
Unit tests for scripts/tools/video_screen.py and obama_dataset's screen subcommand: shot
changes from the frame differences, the faces' verdicts, the clean stretches, the contact
sheet and the table. The videos are generated with PyAV (two scenes with a hard cut, then a
fade to black); InsightFace is replaced by a reader that returns given records.
"""

import csv
import json
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from flash_lips.scripts.tools import obama_dataset as od
from flash_lips.scripts.tools import video_screen as vs

FPS = vs.FPS
SETTINGS = vs.ScreenSettings()
STEP = SETTINGS.sample_step


def _face(yaw=0.0, pitch=0.0, eye_px=100.0, large=1, score=0.95):
    return {"faces": large, "large_faces": large, "score": score, "box": [40.0, 10.0, 80.0, 70.0],
            "eye_px": eye_px, "yaw": yaw, "pitch": pitch, "roll": 1.0, "face_rgb": [150.0, 110.0, 90.0]}


NO_FACE = {"faces": 0, "large_faces": 0}

# The generated video: scene A, a hard cut to scene B, then B fades to black
SCENE_A, SCENE_B, FADE, FADE_FRAMES = 60, 170, 100, 15
N_FRAMES = FADE + FADE_FRAMES + 10
CUT = 50


def _frame(t: int) -> np.ndarray:
    """RGB frame t: a flat background with a white square that shifts by a pixel or two."""
    frame = np.full((90, 160, 3), SCENE_A if t < CUT else SCENE_B, np.uint8)
    x = (40 if t < CUT else 100) + t % 3
    frame[30:50, x:x + 20] = 255
    if t >= FADE:
        frame = (frame * max(0.0, 1.0 - (t - FADE) / FADE_FRAMES)).astype(np.uint8)
    return frame


def write_video(path: Path, fps: int = int(FPS), n_frames: int = N_FRAMES) -> Path:
    import av

    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 160, 90, "yuv420p"
        stream.bit_rate = 4_000_000
        for t in range(n_frames):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(_frame(t), format="rgb24")))
        out.mux(stream.encode(None))
    return path


class _Reader:
    """Returns the given records in turn, one per sample."""

    def __init__(self, records):
        self.records = list(records)
        self.frames = []

    def __call__(self, bgr):
        self.frames.append(bgr)
        return self.records[len(self.frames) - 1]


# --------------------------------------------------------------------------- shots


def test_frame_differences_at_a_lag():
    thumbs = np.zeros((5, 2, 2), np.uint8)
    thumbs[3:] = 10
    np.testing.assert_allclose(vs.frame_differences(thumbs, 1), [0, 0, 0, 10, 0])
    np.testing.assert_allclose(vs.frame_differences(thumbs, 2), [0, 0, 0, 10, 10])
    np.testing.assert_allclose(vs.frame_differences(thumbs[:2], 3), [0, 0])


def test_transitions_split_the_shots():
    settings = vs.ScreenSettings(gradual_lag=3)
    step, gradual = np.zeros(20, np.float32), np.zeros(20, np.float32)
    step[5] = settings.cut + 1  # a hard cut before frame 5
    gradual[15] = settings.gradual + 1  # frames 12-15 change gradually
    transitions = vs.transition_frames(step, gradual, settings)
    assert np.nonzero(transitions)[0].tolist() == [4, 5, 12, 13, 14, 15]
    shots = vs.runs(~transitions)
    assert shots == [(0, 4), (6, 12), (16, 20)]
    shot_of = vs.shot_numbers(shots, 20)
    assert shot_of[0] == 0 and shot_of[4] == -1 and shot_of[6] == 1 and shot_of[19] == 2


def test_runs_at_the_edges():
    assert vs.runs(np.ones(4, bool)) == [(0, 4)]
    assert vs.runs(np.zeros(4, bool)) == []
    assert vs.runs(np.array([True, False, True])) == [(0, 1), (2, 3)]


# --------------------------------------------------------------------------- faces


def _insightface(height, pitch=2.0, yaw=-7.0, roll=3.0, eye_px=110.0, score=0.9):
    points = np.zeros((68, 3), np.float32)
    left, right = vs.EYE_OUTER
    points[left, :2], points[right, :2] = (300.0, 200.0), (300.0 + eye_px, 200.0)
    return SimpleNamespace(bbox=np.array([250.0, 150.0, 450.0, 150.0 + height]), det_score=score,
                           landmark_3d_68=points, pose=np.array([pitch, yaw, roll]))


def test_describe_faces_reads_the_largest_face():
    record = vs.describe_faces([_insightface(80.0), _insightface(200.0, yaw=12.0, eye_px=96.0)], SETTINGS)
    assert record["faces"] == 2 and record["large_faces"] == 1
    assert record["eye_px"] == pytest.approx(96.0)
    assert (record["pitch"], record["yaw"], record["roll"]) == (2.0, 12.0, 3.0)
    assert record["box"] == [250.0, 150.0, 450.0, 350.0]
    # A second face over half the largest one's height counts as a second speaker
    assert vs.describe_faces([_insightface(200.0), _insightface(120.0)], SETTINGS)["large_faces"] == 2
    assert vs.describe_faces([], SETTINGS) == NO_FACE


def test_face_colour_is_rgb_of_the_boxes_middle():
    bgr = np.zeros((100, 100, 3), np.uint8)
    bgr[40:60, 40:60] = (10, 20, 30)  # B, G, R
    assert vs.face_colour(bgr, [30.0, 30.0, 70.0, 70.0]) == [30.0, 20.0, 10.0]
    with pytest.raises(ValueError, match="no middle"):
        vs.face_colour(bgr, [200.0, 200.0, 240.0, 240.0])


def test_sample_verdicts_in_order():
    s = SETTINGS
    assert vs.sample_verdict(_face(), True, s) == vs.CLEAN
    assert vs.sample_verdict(_face(), False, s) == "transition"
    assert vs.sample_verdict(NO_FACE, True, s) == "no_face"
    # A weak detection is clean: the stretch counts it, since preprocessing drops its frame
    assert vs.sample_verdict(_face(score=s.min_confidence - 0.1), True, s) == vs.CLEAN
    assert vs.sample_verdict(_face(large=2), True, s) == "several_faces"
    assert vs.sample_verdict(_face(eye_px=s.min_eye_px - 1), True, s) == "small_face"
    assert vs.sample_verdict(_face(yaw=-(s.max_yaw + 1)), True, s) == "yaw"
    assert vs.sample_verdict(_face(pitch=s.max_pitch + 1), True, s) == "pitch"
    assert set(vs.FAILURES) == {"transition", "no_face", "several_faces", "small_face", "yaw", "pitch"}


def test_clean_stretches_stop_at_failures_and_shot_ends():
    shots = [(0, 100), (110, 200)]
    shot_of = vs.shot_numbers(shots, 200)
    frames = [0, 25, 50, 75, 100, 125, 150, 175]
    verdicts = [vs.CLEAN] * 4 + ["transition", vs.CLEAN, "yaw", vs.CLEAN]
    assert vs.clean_stretches(frames, verdicts, shot_of, shots, 25) == [(0, 100), (125, 150), (175, 200)]


def test_clean_samples_in_two_shots_make_two_stretches():
    shots = [(0, 40), (45, 100)]
    shot_of = vs.shot_numbers(shots, 100)
    assert vs.clean_stretches([0, 25, 50, 75], [vs.CLEAN] * 4, shot_of, shots, 25) == [(0, 40), (50, 100)]


# --------------------------------------------------------------------------- sheet and table


def test_contact_sheet_lays_out_the_thumbnails():
    images = [np.full((90, 160, 3), v, np.uint8) for v in (0, 100, 200)]
    sheet = vs.contact_sheet(images, ["a", "b", "c"], [(0, 255, 0)] * 3, [None, [10, 10, 50, 50], None],
                             scale=0.5, columns=2)
    cell_w = 160 + 2 * vs.SHEET_BORDER
    cell_h = 90 + 2 * vs.SHEET_BORDER + vs.SHEET_LABEL
    assert sheet.size == (2 * cell_w, 2 * cell_h)
    assert sheet.getpixel((0, 0)) == (0, 255, 0)  # the border
    with pytest.raises(ValueError):
        vs.contact_sheet([], [], [], [], scale=1.0)


def test_screen_video_end_to_end(tmp_path):
    video = write_video(tmp_path / "talk.mp4")
    samples = list(range(0, N_FRAMES, STEP))
    weak = SETTINGS.min_confidence - 0.05
    records = [_face(), _face(yaw=5.0, score=weak), _face(), _face(large=2), NO_FACE]
    assert len(records) == len(samples)
    reader = _Reader(records)
    out = tmp_path / "screen"
    record = vs.screen_video(video, reader, out, "talk", SETTINGS, {"date": "2012-08-18", "address_id": "x"})

    assert record["frames"] == N_FRAMES and record["fps"] == FPS and (record["width"], record["height"]) == (160, 90)
    assert [s["frame"] for s in record["samples"]] == samples
    assert all(f.shape == (90, 160, 3) for f in reader.frames)
    # The hard cut and the fade end the shots: scene A, then scene B before its fade (the
    # black frames after the fade may make a shot of their own, with no face)
    shots = record["shots"]
    assert shots[0][0] == 0 and SETTINGS.gradual_lag - 1 < CUT - shots[0][1] <= SETTINGS.gradual_lag + 1
    assert CUT < shots[1][0] <= CUT + SETTINGS.gradual_lag and shots[1][1] <= FADE + 2
    assert all(start > FADE for start, _ in shots[2:])
    verdicts = [s["verdict"] for s in record["samples"]]
    assert verdicts[:4] == [vs.CLEAN, vs.CLEAN, "transition", "several_faces"]
    assert verdicts[4] in ("transition", "no_face")
    # The two clean samples of scene A make the longest stretch, cut short where the cut's
    # transition begins
    longest = record["longest"]
    assert (longest["start"], longest["end"]) == (0, shots[0][1])
    assert longest["samples"] == 2 and longest["yaw"] == [0.0, 5.0]
    assert longest["weak_samples"] == 1 and longest["score_min"] == pytest.approx(weak)
    assert longest["largest_step"] < SETTINGS.cut and longest["face_rgb_median"] == [150.0, 110.0, 90.0]
    assert record["hard_cuts"] >= 1 and record["date"] == "2012-08-18"

    saved = json.loads((out / "talk.json").read_text(encoding="utf-8"))
    assert saved["longest"] == longest
    with np.load(out / "talk.npz") as arrays:
        assert arrays["step"].shape == arrays["gradual"].shape == arrays["brightness"].shape == (N_FRAMES,)
        assert arrays["step"][CUT] > SETTINGS.cut
    sheet = Image.open(out / "talk.jpg")
    assert sheet.width == len(samples) * (160 + 2 * vs.SHEET_BORDER)


def test_scan_refuses_another_frame_rate(tmp_path):
    video = write_video(tmp_path / "talk30.mp4", fps=30, n_frames=10)
    with pytest.raises(ValueError, match="fps copy"):
        vs.scan_video(video, STEP, _Reader([_face()]))
    with pytest.raises(FileNotFoundError):
        vs.scan_video(tmp_path / "missing.mp4", STEP, _Reader([]))


def test_table_rows_by_date(tmp_path):
    def record(name, date, longest_seconds):
        frames = int(longest_seconds * FPS)
        return {"name": name, "date": date, "address_id": name, "title": "t", "held_out": True,
                "source": {"width": 1920, "height": 1080}, "width": 1920, "height": 1080, "seconds": 200.0,
                "shots": [[0, frames]], "hard_cuts": 0, "settings": asdict(SETTINGS),
                "verdicts": {vs.CLEAN: 3, "yaw": 1},
                "longest": {"start": 0, "end": frames, "seconds": longest_seconds, "share": 0.9,
                            "eye_px_median": 120.0, "score_min": 0.79, "weak_samples": 2,
                            "yaw": [-3.0, 8.0], "pitch": [-5.0, 4.0],
                            "brightness_median": 110.0, "face_rgb_median": [150.0, 110.0, 90.0]}}

    csv_path, json_path = vs.write_table([record("b", "2014-01-04", 150.0), record("a", "2010-06-19", 60.0)],
                                         tmp_path)
    with open(csv_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["name"] for r in rows] == ["a", "b"]
    assert rows[0]["long_enough"] == "False" and rows[1]["long_enough"] == "True"
    assert rows[1]["clean_share"] == "0.75" and rows[1]["yaw"] == "1" and rows[1]["face_r"] == "150.0"
    assert rows[1]["weak_samples"] == "2"
    assert json.loads(json_path.read_text(encoding="utf-8"))[1]["longest_seconds"] == 150.0


# --------------------------------------------------------------------------- the subcommand


def _manifest(layout: od.Layout, video: Path) -> None:
    od.update_manifest(layout, {
        "addresses": [{"address_id": i, "date": d, "title": f"Weekly Address {i}", "status": "ok",
                       "raw": {"width": 1280, "height": 720, "fps": 29.97}}
                      for i, d in (("a", "2010-06-19"), ("b", "2014-01-04"), ("t", "2011-01-01"))],
        "fps25": {i: {"status": "ok", "path": str(video.relative_to(layout.root)), "nb_frames": N_FRAMES}
                  for i in ("a", "b", "t")},
        "split": {"train": ["t"], "holdout": ["b", "a"]},
    })


def test_screen_targets_default_to_the_held_out_addresses(tmp_path):
    layout = od.Layout(tmp_path)
    video = write_video(tmp_path / "25fps.mp4", n_frames=2)
    _manifest(layout, video)
    manifest = od.load_manifest(layout)
    targets = od.screen_targets(layout, manifest, None, [str(tmp_path / "Obama_select.mp4")])
    assert [name for name, _, _ in targets] == ["a", "b", "Obama_select"]
    name, path, fields = targets[0]
    assert path == video and fields["held_out"] and fields["date"] == "2010-06-19"
    assert fields["source"] == {"width": 1280, "height": 720, "fps": 29.97}
    assert od.screen_targets(layout, manifest, ["t"], None)[0][2]["held_out"] is False
    with pytest.raises(ValueError, match="share a name"):
        od.screen_targets(layout, manifest, ["a"], ["x/a.mp4"])
    manifest["fps25"]["a"]["status"] = "failed"
    with pytest.raises(FileNotFoundError, match="encode --ids a"):
        od.screen_targets(layout, manifest, ["a"], None)


def test_screen_subcommand_writes_the_table_and_resumes(tmp_path, monkeypatch):
    layout = od.Layout(tmp_path / "obama")
    layout.root.mkdir()
    video = write_video(layout.root / "25fps.mp4")
    _manifest(layout, video)
    readers = []

    class FakeReader(_Reader):
        def __init__(self, settings):
            super().__init__([_face()] * 10)
            self.settings = settings
            readers.append(self)

    monkeypatch.setattr(vs, "InsightFaceReader", FakeReader)
    args = Namespace(root=str(layout.root), out_dir=str(tmp_path / "out"), ids=None, videos=None, fresh=False,
                     sample_seconds=None, cut_threshold=None, gradual_threshold=None, max_yaw=30.0,
                     max_pitch=None, min_eye_px=None)
    od.cmd_screen(args)
    assert len(readers) == 1 and readers[0].settings.max_yaw == 30.0
    assert readers[0].settings.cut == SETTINGS.cut
    for name in ("a", "b"):
        assert (tmp_path / "out" / f"{name}.json").exists() and (tmp_path / "out" / f"{name}.jpg").exists()
    with open(tmp_path / "out" / "screen.csv", encoding="utf-8") as fh:
        assert [r["name"] for r in csv.DictReader(fh)] == ["a", "b"]
    # A second run finds both records and screens nothing
    od.cmd_screen(args)
    assert len(readers) == 1
