"""
Unit tests for scripts/tools/video_screen.py and obama_dataset's screen subcommand: shot
changes from the frame differences, the faces' verdicts, the clean stretches, the contact
sheet and the table. The videos are generated with PyAV (two scenes with a hard cut, then a
fade to black); InsightFace is replaced by a reader that returns given records.

And for scripts/tools/video_identity.py and obama_dataset's identity subcommand: the face at
the screen's box, the stretches' similarities, the reference and the records. Their video's
frames are flat greys that tell their own number, so the fake embedder can say which frames
it was given.
"""

import csv
import json
from argparse import Namespace
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from flash_lips.scripts.tools import obama_dataset as od
from flash_lips.scripts.tools import video_identity as vi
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


def write_video(path: Path, fps: int = int(FPS), n_frames: int = N_FRAMES, draw=_frame) -> Path:
    """An MPEG-4 video of n_frames 160x90 frames, frame t drawn by draw(t) (RGB)."""
    import av

    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 160, 90, "yuv420p"
        stream.bit_rate = 4_000_000
        for t in range(n_frames):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(draw(t), format="rgb24")))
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


# --------------------------------------------------------------------------- identity

# Frame t of the numbered video is a flat grey of NUMBERED_GREY + NUMBERED_STEP * t
NUMBERED_GREY, NUMBERED_STEP, NUMBERED_FRAMES = 10, 3, 75
# The box the screen records for the speaker (_face's), the box the embedder finds near it,
# and a bystander's small face apart from it
SPEAKER_BOX = _face()["box"]
FOUND_BOX = (42.0, 12.0, 82.0, 72.0)
BYSTANDER_BOX = (120.0, 60.0, 140.0, 80.0)
# Embeddings, not normalised: the speaker's, a guest's and a bystander's
OBAMA = np.array([1.0, 0.2, 0.0, 0.0])
GUEST = np.array([0.1, 1.0, 0.0, 0.0])
BYSTANDER = np.array([0.0, 0.0, 2.0, 0.0])
REFERENCE = vi.Reference("Obama_train.mp4", "fake/arcface", 25, [0, 25], [], vi.normalised([1.0, 0.0, 0.0, 0.0]))


def _numbered_frame(t: int) -> np.ndarray:
    return np.full((90, 160, 3), NUMBERED_GREY + NUMBERED_STEP * t, np.uint8)


def _frame_number(bgr: np.ndarray) -> int:
    return int(round((float(bgr.mean()) - NUMBERED_GREY) / NUMBERED_STEP))


class _Embedder:
    """In a frame of the numbered video, finds the speaker near SPEAKER_BOX (the guest from
    frame guest_from on, Obama before) and a bystander; in a frame of `no_speaker` only the
    bystander, in a frame of `no_face` nobody. Keeps the numbers of the frames it is given."""
    model = REFERENCE.model

    def __init__(self, guest_from=NUMBERED_FRAMES, no_speaker=(), no_face=()):
        self.guest_from, self.no_speaker, self.no_face = guest_from, set(no_speaker), set(no_face)
        self.frames = []

    def __call__(self, bgr):
        t = _frame_number(bgr)
        self.frames.append(t)
        if t in self.no_face:
            return []
        bystander = vi.Face(BYSTANDER_BOX, BYSTANDER)
        if t in self.no_speaker:
            return [bystander]
        return [bystander, vi.Face(FOUND_BOX, GUEST if t >= self.guest_from else OBAMA)]


def _screen_record(name, stretches, frames=NUMBERED_FRAMES, every=5):
    """A screen record of the numbered video: a sample every `every` frames, clean within the
    [start, end) stretches and without a face elsewhere."""
    samples = []
    for frame in range(0, frames, every):
        clean = any(start <= frame < end for start, end in stretches)
        samples.append({"frame": frame, "verdict": vs.CLEAN if clean else "no_face", **(_face() if clean else NO_FACE)})
    return {"name": name, "frames": frames, "samples": samples,
            "stretches": [{"start": a, "end": b, "seconds": (b - a) / FPS} for a, b in stretches]}


def _write_screen(screen_dir: Path, record) -> Path:
    screen_dir.mkdir(parents=True, exist_ok=True)
    path = screen_dir / f"{record['name']}.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_the_face_at_the_screens_box_is_matched():
    near = vi.Face(FOUND_BOX, OBAMA)
    larger = vi.Face((100.0, 0.0, 160.0, 90.0), GUEST)  # apart from the box, and the largest
    grazing = vi.Face((70.0, 60.0, 110.0, 90.0), BYSTANDER)  # overlaps the box a little
    face, iou = vi.matching_face([larger, grazing, near], SPEAKER_BOX)
    assert face is near
    assert iou == pytest.approx(38 * 58 / (2 * 40 * 60 - 38 * 58))
    assert vi.box_iou(SPEAKER_BOX, SPEAKER_BOX) == 1.0 and vi.box_iou(SPEAKER_BOX, BYSTANDER_BOX) == 0.0
    assert vi.largest_face([near, larger, grazing]) is larger
    for faces in ([larger], []):
        with pytest.raises(ValueError, match="overlaps"):
            vi.matching_face(faces, SPEAKER_BOX)


def test_stretch_medians_and_lows():
    samples = [{"frame": f, "similarity": s} for f, s in ((0, 0.9), (25, 0.7), (50, 0.8), (100, 0.2), (125, 0.1),
                                                          (150, 0.6))]
    stretches = vi.stretch_similarities([(0, 75), (100, 175)], samples)
    assert stretches == [{"start": 0, "end": 75, "samples": 3, "median": 0.8, "min": 0.7},
                         {"start": 100, "end": 175, "samples": 3, "median": 0.2, "min": 0.1}]
    assert vi.low_stretches({"stretches": stretches}) == [stretches[1]]
    assert vi.low_stretches({"stretches": stretches}, min_similarity=0.1) == []
    with pytest.raises(ValueError, match="no clean sample"):
        vi.stretch_similarities([(60, 90)], samples)


def test_the_reference_is_the_mean_of_the_largest_faces(tmp_path):
    video = write_video(tmp_path / "reference.mp4", n_frames=NUMBERED_FRAMES, draw=_numbered_frame)
    embedder = _Embedder(guest_from=50, no_face=[25])
    reference = vi.reference_embedding(video, embedder, every=25)
    assert embedder.frames == [0, 25, 50]
    assert reference.frames == [0, 50] and reference.frames_without_face == [25] and reference.every == 25
    assert reference.model == embedder.model and reference.source == str(video)
    np.testing.assert_allclose(reference.embedding, vi.normalised(vi.normalised(OBAMA) + vi.normalised(GUEST)))
    vi.write_reference(tmp_path / "reference.json", reference)
    again = vi.read_reference(tmp_path / "reference.json")
    assert again.describe() == reference.describe() == {"source": str(video), "model": embedder.model, "every": 25,
                                                        "frames": 2, "frames_without_face": 1}
    assert again.frames == reference.frames
    np.testing.assert_array_equal(again.embedding, reference.embedding)
    with pytest.raises(ValueError, match="No face"):
        vi.reference_embedding(video, _Embedder(no_face=range(NUMBERED_FRAMES)), every=25)


def test_identity_reads_the_screens_frames_and_round_trips(tmp_path):
    video = write_video(tmp_path / "numbered.mp4", n_frames=NUMBERED_FRAMES, draw=_numbered_frame)
    record = _screen_record("addr", [(0, 30), (40, 75)])
    record.update(address_id="addr", date="2013-04-13", title="Weekly Address")
    screen_path = _write_screen(tmp_path / "screen", record)
    embedder = _Embedder(guest_from=55)
    out = tmp_path / "identity"
    identity = vi.identify_video("addr", video, screen_path, embedder, REFERENCE, out)

    clean = list(range(0, 30, 5)) + list(range(40, 75, 5))
    # Only the clean samples' frames are read, numbered as the screen numbers them
    assert embedder.frames == clean
    assert [s["frame"] for s in identity["samples"]] == clean
    assert {s["iou"] for s in identity["samples"]} == {round(vi.box_iou(FOUND_BOX, SPEAKER_BOX), 3)}
    obama = round(float(vi.normalised(OBAMA) @ REFERENCE.embedding), 4)
    guest = round(float(vi.normalised(GUEST) @ REFERENCE.embedding), 4)
    # The second stretch is Obama's for three samples, then the guest's for four
    assert identity["stretches"] == [{"start": 0, "end": 30, "samples": 6, "median": obama, "min": obama},
                                     {"start": 40, "end": 75, "samples": 7, "median": guest, "min": guest}]
    assert identity["reference"] == REFERENCE.describe() and identity["frames"] == NUMBERED_FRAMES
    assert (identity["address_id"], identity["date"], identity["screen"]) == ("addr", "2013-04-13", str(screen_path))
    saved = json.loads(vi.identity_path(out, "addr").read_text(encoding="utf-8"))
    assert saved == identity == vi.read_identity(out, "addr")
    assert vi.low_stretches(saved) == [saved["stretches"][1]]


def test_identity_refuses_a_missing_face_another_copy_or_model(tmp_path):
    video = write_video(tmp_path / "numbered.mp4", n_frames=NUMBERED_FRAMES, draw=_numbered_frame)
    screen_path = _write_screen(tmp_path / "screen", _screen_record("addr", [(0, 75)]))
    out = tmp_path / "identity"
    # The screen saw a face at frame 45; none is found at its box there
    with pytest.raises(ValueError, match="frame 45"):
        vi.identify_video("addr", video, screen_path, _Embedder(no_speaker=[45]), REFERENCE, out)
    with pytest.raises(ValueError, match="frame 45"):
        vi.identify_video("addr", video, screen_path, _Embedder(no_face=[45]), REFERENCE, out)
    assert not vi.identity_path(out, "addr").exists()
    other = _write_screen(tmp_path / "other", _screen_record("addr", [(0, 75)], frames=NUMBERED_FRAMES + 1))
    with pytest.raises(ValueError, match="another copy"):
        vi.identify_video("addr", video, other, _Embedder(), REFERENCE, out)
    with pytest.raises(ValueError, match="embedded by"):
        vi.identify_video("addr", video, screen_path, _Embedder(), replace(REFERENCE, model="other/model"), out)
    with pytest.raises(ValueError, match="not of b"):
        vi.identify_video("b", video, screen_path, _Embedder(), REFERENCE, out)
    with pytest.raises(FileNotFoundError, match="screen --ids b"):
        vi.identify_video("b", video, tmp_path / "screen" / "b.json", _Embedder(), REFERENCE, out)
    with pytest.raises(FileNotFoundError, match="identity --ids b"):
        vi.read_identity(out, "b")


def test_identity_table_lowest_median_first(tmp_path):
    def record(name, stretches):
        return {"name": name, "date": "2013-04-13", "stretches": [
            {"start": a, "end": b, "samples": 3, "median": m, "min": m - 0.1} for a, b, m in stretches]}

    records = [record("a", [(0, 250, 0.8), (300, 400, 0.6)]), record("b", [(0, 100, 0.7), (100, 150, 0.1)]),
               record("c", [])]
    csv_path, json_path = vi.write_identity_table(records, tmp_path)
    with open(csv_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["name"] for r in rows] == ["b", "a", "c"]
    assert (rows[0]["stretches"], rows[0]["lowest_median"], rows[0]["stretches_below"]) == ("2", "0.1", "1")
    assert rows[0]["seconds_below"] == str(round(50 / FPS, 2)) and rows[0]["clean_seconds"] == str(round(150 / FPS, 2))
    assert rows[1]["stretches_below"] == "0" and rows[2]["lowest_median"] == ""
    assert {r["min_similarity"] for r in rows} == {str(vi.MIN_SIMILARITY)}
    assert json.loads(json_path.read_text(encoding="utf-8"))[0]["seconds_below"] == round(50 / FPS, 2)


def test_identity_subcommand_writes_the_table_and_resumes(tmp_path, monkeypatch):
    layout = od.Layout(tmp_path / "obama")
    layout.root.mkdir()
    video = write_video(layout.root / "25fps.mp4", n_frames=NUMBERED_FRAMES, draw=_numbered_frame)
    reference = write_video(tmp_path / "Obama_train.mp4", n_frames=NUMBERED_FRAMES, draw=_numbered_frame)
    _manifest(layout, video)
    screen_dir = tmp_path / "screen"
    _write_screen(screen_dir, _screen_record("a", [(0, 30), (40, 75)]))
    _write_screen(screen_dir, _screen_record("b", [(0, 75)]))
    embedders = []

    class FakeEmbedder(_Embedder):
        def __init__(self):
            super().__init__(guest_from=55)
            embedders.append(self)

    monkeypatch.setattr(vi, "InsightFaceEmbedder", FakeEmbedder)
    out = tmp_path / "identity"
    args = Namespace(root=str(layout.root), screen_dir=str(screen_dir), out_dir=str(out), reference=str(reference),
                     ids=None, videos=None, every=None, workers=1, min_similarity=None, fresh=False)
    od.cmd_identity(args)
    assert len(embedders) == 1
    saved = vi.read_reference(out / vi.REFERENCE_FILE)
    assert saved.frames == list(range(0, NUMBERED_FRAMES, vi.REFERENCE_EVERY)) and saved.source == str(reference)
    with open(out / "identity.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    # a's second stretch is the guest's from its fourth sample on; b's one stretch mostly Obama's
    assert [r["name"] for r in rows] == ["a", "b"]
    assert (rows[0]["stretches_below"], rows[0]["seconds_below"]) == ("1", str(round(35 / FPS, 2)))
    assert rows[1]["stretches_below"] == "0"
    assert vi.read_identity(out, "a")["reference"] == saved.describe()

    # A second run finds the reference and both records and reads nothing
    od.cmd_identity(args)
    assert len(embedders) == 1
    with pytest.raises(ValueError, match="pass --fresh"):
        od.cmd_identity(Namespace(**{**vars(args), "every": 10}))

    # A screen record whose frame count is not the video's is refused, and no table written
    _write_screen(screen_dir, _screen_record("b", [(0, 75)], frames=NUMBERED_FRAMES - 1))
    (out / "identity.csv").unlink()
    with pytest.raises(RuntimeError, match="another copy"):
        od.cmd_identity(Namespace(**{**vars(args), "fresh": True}))
    assert not (out / "identity.csv").exists()
    (screen_dir / "b.json").unlink()
    with pytest.raises(FileNotFoundError, match="screen --ids b"):
        od.cmd_identity(args)
