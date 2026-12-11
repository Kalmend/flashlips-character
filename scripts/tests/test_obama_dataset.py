"""
Unit tests for scripts/tools/obama_dataset.py: archive page parsing, ffprobe summaries and
checks, ffmpeg command construction, resumable download, transcript matching, audio
alignment, the hold-out split and manifest updates. No network: HTTP is faked.
"""

import io
import json
import urllib.error
from argparse import Namespace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from flash_lips.scripts.data.config import CONFIG
from flash_lips.scripts.tools import obama_dataset as od

ROOT = od.ARCHIVE_ROOT


def _page(title: str, body: str) -> str:
    return f"<html><head><title>{title} | whitehouse.gov</title></head><body>{body}</body></html>"


HD_PAGE = _page(
    "Weekly Address: Ensuring a Fair and Competitive Marketplace",
    '<div id="press_article_date_created">December 16, 2016</div>'
    '<iframe src="https://www.youtube-nocookie.com/embed/SZ5UEIC-o28?wmode=opaque"></iframe>'
    '<a href="/videos/2016/December/20161217_Weekly_Address.mp4">SD</a>'
    '<a href="/videos/2016/December/20161217_Weekly_Address_HD.mp4">HD</a>'
    '<a href="/videos/2016/December/20161217_Weekly_Address.mp3">MP3</a>'
    "<script>var x = 'not text';</script><p>Hi everybody. It&rsquo;s time to act.</p>",
)

OLD_PAGE = _page(
    "Weekly Address: President Obama Marks Fourth Anniversary of Hurricane Katrina",
    '<div id="press_article_date_created">August 29, 2009</div>'
    '<a href="/WeeklyAddress/2009/20090829-PRTNWM/20090829_Weekly_Address.mp4">Download</a>'
    '<iframe src="https://www.youtube-nocookie.com/embed/lSPTxoPoWQA"></iframe>',
)


# ---------------------------------------------------------------------------
# Archive pages
# ---------------------------------------------------------------------------


def test_parse_listing_keeps_order_and_drops_duplicates():
    listing = (
        '<a href="/the-press-office/2011/07/23/weekly-address-a">A</a>'
        '<a href="/the-press-office/2011/07/30/weekly-address-b?x=1">B</a>'
        '<a href="/the-press-office/2011/07/23/weekly-address-a">A again</a>'
        '<a href="/briefing-room/weekly-address">not an address</a>'
    )
    assert od.parse_listing(listing) == [
        f"{ROOT}/the-press-office/2011/07/23/weekly-address-a",
        f"{ROOT}/the-press-office/2011/07/30/weekly-address-b",
    ]


def test_listing_url_first_page_has_no_index():
    assert od.listing_url(0) == od.LISTING_FIRST_URL
    assert od.listing_url(3).endswith("index__q_page=3.html")


def test_parse_address_page_prefers_hd_and_takes_date_from_the_mp4():
    url = f"{ROOT}/the-press-office/2016/12/17/weekly-address-ensuring-fair-and-competitive-marketplace"
    page = od.parse_address_page(url, HD_PAGE)
    assert page.title == "Weekly Address: Ensuring a Fair and Competitive Marketplace"
    assert page.mp4_url == f"{ROOT}/videos/2016/December/20161217_Weekly_Address_HD.mp4"
    assert len(page.mp4_urls) == 2
    assert page.address_id == "20161217_Weekly_Address_HD"
    # The article is dated the day before release; the MP4's name carries the address date.
    assert page.date == "2016-12-17"
    assert page.youtube_ids == ["SZ5UEIC-o28"]


def test_parse_address_page_without_hd_or_url_date():
    url = f"{ROOT}/the-press-office/weekly-address-president-obama-marks-fourth-anniversary-hurricane-katrina"
    page = od.parse_address_page(url, OLD_PAGE)
    assert page.mp4_url == f"{ROOT}/WeeklyAddress/2009/20090829-PRTNWM/20090829_Weekly_Address.mp4"
    assert page.address_id == "20090829_Weekly_Address"
    assert page.date == "2009-08-29"
    assert page.youtube_ids == ["lSPTxoPoWQA"]


def test_parse_address_page_without_mp4_falls_back_to_article_date():
    page = od.parse_address_page(f"{ROOT}/the-press-office/remarks-president-nation-bp-oil-spill",
                                 _page("Remarks", '<div id="press_article_date_created">June 15, 2010</div>'))
    assert page.mp4_url is None and page.address_id is None
    assert page.date == "2010-06-15"


def test_date_helpers():
    assert od.date_from_mp4("x/videos/2010/June/061510_WeeklyAddress.mp4") is None  # MMDDYY is not parsed
    assert od.date_from_mp4("x/20170114_Weekly_Address_HD.mp4") == "2017-01-14"
    assert od.date_from_page_url(f"{ROOT}/the-press-office/2011/09/10/weekly-address-x") == "2011-09-10"
    assert od.date_from_page_url(f"{ROOT}/the-press-office/2011/13/10/weekly-address-x") is None


def test_page_text_drops_scripts_and_tags():
    text = od.page_text(HD_PAGE)
    assert "not text" not in text
    assert "Hi everybody. It’s time to act." in text
    assert "<" not in text


def test_quote_url_encodes_non_ascii_only():
    url = f"{ROOT}/the-press-office/2015/01/03/café?page=1"
    assert od.quote_url(url) == f"{ROOT}/the-press-office/2015/01/03/caf%C3%A9?page=1"
    assert od.quote_url(od.quote_url(url)) == od.quote_url(url)


def test_dedupe_pages_and_unique_ids():
    a = od.AddressPage("u1", "k1", "Weekly Address: A", "2010-01-01", ["m/a.mp4"], ["AAAAAAAAAAA"], "m/a.mp4", "a")
    b = od.AddressPage("u2", "k2", "Weekly Address: A", "2010-01-01", ["m/a.mp4"], ["BBBBBBBBBBB"], "m/a.mp4", "a")
    c = od.AddressPage("u3", "k3", "Weekly Address: C", "2010-01-08", ["n/a.mp4"], [], "n/a.mp4", "a")
    pages = od.unique_ids(od.dedupe_pages([a, b, c]))
    assert [p.page_url for p in pages] == ["u1", "u3"]
    assert pages[0].duplicate_pages == ["u2"]
    assert pages[0].youtube_ids == ["AAAAAAAAAAA", "BBBBBBBBBBB"]
    assert [p.address_id for p in pages] == ["a", "a_2"]


def test_parse_youtube_list():
    text = ("https://www.youtube.com/watch?v=2AFpAATHXtc\n\n"
            "https://www.youtube.com/watch?v=bl8quI2z0sY\n"
            "https://www.youtube.com/watch?v=2AFpAATHXtc\n")
    assert od.parse_youtube_list(text) == ["2AFpAATHXtc", "bl8quI2z0sY"]


# ---------------------------------------------------------------------------
# ffprobe summaries and checks
# ---------------------------------------------------------------------------


def _probe(rate="30000/1001", avg=None, frames=6860, vdur=228.895, adur=228.895, vstart=0.0, astart=0.0,
           audio_first=True):
    video = {"codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080, "pix_fmt": "yuv420p",
             "r_frame_rate": rate, "avg_frame_rate": avg or rate, "nb_frames": str(frames),
             "duration": str(vdur), "start_time": str(vstart)}
    audio = {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2,
             "duration": str(adur), "start_time": str(astart)}
    streams = [audio, video] if audio_first else [video, audio]
    return {"streams": streams, "format": {"duration": str(max(vdur, adur))}}


def test_summarize_probe_finds_streams_in_any_order():
    s = od.summarize_probe(_probe())
    assert (s["width"], s["height"]) == (1920, 1080)
    assert s["fps"] == round(30000 / 1001, 4)
    assert s["nb_frames"] == 6860
    assert s["audio_rate"] == 48000


def test_summarize_probe_requires_audio_and_video():
    probe = _probe()
    probe["streams"] = [st for st in probe["streams"] if st["codec_type"] == "video"]
    with pytest.raises(ValueError, match="audio"):
        od.summarize_probe(probe)


def _fps_str():
    return str(Fraction(od.TARGET_FPS).limit_denominator())


def test_check_constant_fps_accepts_a_good_copy():
    fps = od.TARGET_FPS
    dur = 228.88
    good = od.summarize_probe(_probe(rate=_fps_str(), frames=round(dur * fps), vdur=dur, adur=228.895))
    source = od.summarize_probe(_probe())
    assert od.check_constant_fps(good, fps, source) == []


def test_check_constant_fps_reports_rate_offset_and_duration():
    fps = od.TARGET_FPS
    bad_rate = od.summarize_probe(_probe())
    assert any("r_frame_rate" in p for p in od.check_constant_fps(bad_rate, fps))
    offset = od.summarize_probe(_probe(rate=_fps_str(), frames=round(100 * fps), vdur=100, adur=100,
                                       vstart=0.5))
    assert any("starts" in p for p in od.check_constant_fps(offset, fps))
    short = od.summarize_probe(_probe(rate=_fps_str(), frames=round(100 * fps), vdur=100, adur=100))
    source = od.summarize_probe(_probe(vdur=120, adur=120))
    assert any("video_duration" in p for p in od.check_constant_fps(short, fps, source))


# ---------------------------------------------------------------------------
# ffmpeg commands
# ---------------------------------------------------------------------------


def test_encode_command_resamples_video_and_copies_audio():
    cmd = od.encode_command("ffmpeg", Path("in.mp4"), Path("out.mp4"), od.TARGET_FPS, 18, "fast", 6)
    assert cmd[cmd.index("-vf") + 1] == f"fps={od.TARGET_FPS:g}"
    assert cmd[cmd.index("-c:a") + 1] == "copy"
    assert ["-map", "0:v:0"] == cmd[cmd.index("0:v:0") - 1:cmd.index("0:v:0") + 1]
    assert cmd[-1] == "out.mp4"


def test_cut_command_audio_matches_video_frames():
    fps = od.TARGET_FPS
    cmd = od.cut_command("ffmpeg", Path("in.mp4"), Path("out.mp4"), 7272, 8000, fps)
    assert cmd[cmd.index("-vf") + 1].startswith("trim=start_frame=7272:end_frame=8000,")
    af = cmd[cmd.index("-af") + 1]
    assert f"start={7272 / fps:.6f}" in af and f"end={8000 / fps:.6f}" in af
    assert cmd[cmd.index("-qp") + 1] == "0"


def test_nerf_test_start_matches_the_published_split():
    # AD-NeRF Obama: 8,000 frames, the last 728 are test (DATASET.md §4.1).
    assert od.nerf_test_start(8000) == 7272
    assert 8000 - od.nerf_test_start(8000) == 728


def test_target_fps_is_the_pipeline_default():
    assert od.TARGET_FPS == CONFIG.DEFAULT_TARGET_FPS
    assert od.Layout(Path("r")).fps_dir.name == f"{CONFIG.DEFAULT_TARGET_FPS:g}fps"


# ---------------------------------------------------------------------------
# Download (HTTP faked)
# ---------------------------------------------------------------------------


class _FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200, headers: dict | None = None):
        super().__init__(body)
        self.status = status
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_server(monkeypatch, payload: bytes, calls: list):
    def urlopen(req, timeout=None):
        calls.append((req.get_method(), req.get_header("Range")))
        if req.get_method() == "HEAD":
            return _FakeResponse(b"", headers={"Content-Length": str(len(payload))})
        rng = req.get_header("Range")
        if rng:
            start = int(rng.split("=")[1].rstrip("-"))
            return _FakeResponse(payload[start:], status=206)
        return _FakeResponse(payload)

    monkeypatch.setattr(od.urllib.request, "urlopen", urlopen)


def test_download_resumes_a_part_file(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 40
    calls = []
    _fake_server(monkeypatch, payload, calls)
    dest = tmp_path / "a.mp4"
    (tmp_path / "a.mp4.part").write_bytes(payload[:1000])
    assert od.download("https://example.invalid/a.mp4", dest) == len(payload)
    assert dest.read_bytes() == payload
    assert not (tmp_path / "a.mp4.part").exists()
    assert ("GET", "bytes=1000-") in calls


def test_download_skips_a_complete_file(tmp_path, monkeypatch):
    payload = b"x" * 500
    calls = []
    _fake_server(monkeypatch, payload, calls)
    dest = tmp_path / "a.mp4"
    dest.write_bytes(payload)
    od.download("https://example.invalid/a.mp4", dest)
    assert [c[0] for c in calls] == ["HEAD"]


def test_download_raises_when_the_file_stays_short(tmp_path, monkeypatch):
    def urlopen(req, timeout=None):
        if req.get_method() == "HEAD":
            return _FakeResponse(b"", headers={"Content-Length": "100"})
        return _FakeResponse(b"short")

    monkeypatch.setattr(od.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(od.time, "sleep", lambda s: None)
    with pytest.raises(IOError, match="incomplete"):
        od.download("https://example.invalid/a.mp4", tmp_path / "a.mp4", retries=2)


def test_http_get_does_not_retry_404(monkeypatch):
    calls = []

    def urlopen(req, timeout=None):
        calls.append(req.full_url)
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(od.urllib.request, "urlopen", urlopen)
    with pytest.raises(urllib.error.HTTPError):
        od.http_get("https://example.invalid/missing")
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Matching and alignment
# ---------------------------------------------------------------------------


def test_words_normalises_case_punctuation_and_apostrophes():
    assert od.words("We’re waging -- a BATTLE, it's 17,000!") == ["were", "waging", "a", "battle", "its",
                                                                       "17", "000"]


def test_rank_sources_and_judge_match_identify_a_clear_source():
    source = "tonight I want to speak with you about the battle we are waging against an oil spill " * 3
    docs = {"source": "Remarks. " + source, "other": "Hi everybody. Today I want to talk about health care reform.",
            "third": "We are waging a battle for jobs in this economy and for the middle class."}
    ranking = od.rank_sources("I want to speak with you about the battle we are waging against an oil spill", docs)
    assert ranking[0][0] == "source" and ranking[0][1] == 1.0
    verdict = od.judge_match(ranking)
    assert verdict["identified"] and verdict["best"] == "source" and verdict["sources"] == ["source"]


def test_judge_match_rejects_an_ambiguous_ranking():
    verdict = od.judge_match([("a", 0.4), ("b", 0.35), ("c", 0.0)])
    assert not verdict["identified"]
    assert verdict["sources"] == ["a", "b"]


def test_rank_sources_rejects_an_empty_transcript():
    with pytest.raises(ValueError):
        od.rank_sources("", {"a": "text"})


def test_align_audio_recovers_the_offset_to_one_sample():
    rate = 8000
    rng = np.random.default_rng(0)
    # Speech-like source: noise with a slowly varying envelope.
    t = np.arange(30 * rate) / rate
    source = (rng.standard_normal(len(t)) * (1.2 + np.sin(2 * np.pi * 0.7 * t))).astype(np.float32)
    offset = 9876
    clip = source[offset:offset + 12 * rate] + 0.05 * rng.standard_normal(12 * rate).astype(np.float32)
    result = od.align_audio(clip, source, rate)
    assert result["offset_seconds"] == round(offset / rate, 4)
    assert result["waveform_correlation"] > 0.99
    assert result["overlap_seconds"] == 12.0


# ---------------------------------------------------------------------------
# Split and manifest
# ---------------------------------------------------------------------------


def test_holdout_split_is_deterministic_disjoint_and_excludes_sources():
    ids = [f"a{i:03d}" for i in range(100)]
    split = od.holdout_split(ids, 0.2, seed=0, excluded=["a005", "zzz"])
    again = od.holdout_split(list(reversed(ids)), 0.2, seed=0, excluded=["a005"])
    assert split["holdout"] == again["holdout"]
    assert len(split["holdout"]) == round(0.2 * 99)
    assert not set(split["holdout"]) & set(split["train"])
    assert "a005" not in split["holdout"] + split["train"]
    assert split["excluded_benchmark_sources"] == ["a005"]
    assert od.holdout_split(ids, 0.2, seed=1, excluded=[])["holdout"] != split["holdout"]


def test_update_manifest_keeps_other_jobs_keys(tmp_path):
    layout = od.Layout(tmp_path)
    od.update_manifest(layout, {"addresses": [{"address_id": "a"}]})
    od.update_manifest(layout, {"fps25": {"a": {"status": "ok"}}})
    manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
    assert manifest["addresses"] == [{"address_id": "a"}]
    assert manifest["fps25"] == {"a": {"status": "ok"}}
    assert "created_at" in manifest and "updated_at" in manifest


def _split_args(root, **kw):
    return Namespace(root=str(root), fraction=0.2, seed=0, allow_unidentified_source=False, **kw)


def test_split_excludes_matched_weekly_addresses_only(tmp_path):
    layout = od.Layout(tmp_path)
    ids = [f"a{i:02d}" for i in range(10)]
    od.update_manifest(layout, {
        "addresses": [{"address_id": i, "status": "ok"} for i in ids],
        "fps25": {i: {"status": "ok"} for i in ids if i != "a09"},
        "benchmark_source": {"identified": True, "sources": [
            {"address_id": None, "page_url": "oval-office"}, {"address_id": "a03", "page_url": "p"}]},
    })
    od.cmd_split(_split_args(tmp_path))
    split = json.loads(layout.manifest.read_text(encoding="utf-8"))["split"]
    assert split["excluded_benchmark_sources"] == ["a03"]
    used = set(split["train"]) | set(split["holdout"])
    assert used == set(ids) - {"a03", "a09"}
    assert len(split["holdout"]) == round(0.2 * 8)


def test_split_refuses_an_unidentified_source(tmp_path):
    layout = od.Layout(tmp_path)
    od.update_manifest(layout, {"addresses": [], "benchmark_source": {"identified": False, "sources": []}})
    with pytest.raises(ValueError, match="not identified"):
        od.cmd_split(_split_args(tmp_path))


def test_load_index_names_the_command_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="obama_dataset index"):
        od.load_index(od.Layout(tmp_path))


def test_set_manifest_entry_keeps_the_other_entries(tmp_path):
    layout = od.Layout(tmp_path)
    od.update_manifest(layout, {"split": {"holdout": ["a"]}})
    od.set_manifest_entry(layout, "test_clips", "x", {"frames": [0, 9]})
    od.set_manifest_entry(layout, "test_clips", "y", {"frames": [5, 7]})
    manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
    assert manifest["test_clips"] == {"x": {"frames": [0, 9]}, "y": {"frames": [5, 7]}}
    assert manifest["split"] == {"holdout": ["a"]}


# ---------------------------------------------------------------------------
# Test clips from held-out addresses (ffmpeg and ffprobe faked)
# ---------------------------------------------------------------------------

CLIP_FRAMES = 6000


def test_audio_copy_command_copies_the_audio_stream_alone():
    cmd = od.audio_copy_command("ffmpeg", Path("clip.mp4"), Path("clip.m4a"))
    assert cmd[cmd.index("-map") + 1] == "0:a:0" and "0:v:0" not in cmd
    assert cmd[cmd.index("-c:a") + 1] == "copy"
    assert cmd[-1] == "clip.m4a"


def _clip_root(tmp_path) -> od.Layout:
    layout = od.Layout(tmp_path)
    od.update_manifest(layout, {
        "addresses": [{"address_id": "081812_WeeklyAddress", "date": "2012-08-18", "title": "Weekly Address"},
                      {"address_id": "trains", "date": "2012-08-25", "title": "Weekly Address"}],
        "fps25": {i: {"status": "ok", "path": f"25fps/{i}.mp4", "nb_frames": CLIP_FRAMES}
                  for i in ("081812_WeeklyAddress", "trains")},
        "split": {"train": ["trains"], "holdout": ["081812_WeeklyAddress"]},
    })
    return layout


def _cut_args(root, address="081812_WeeklyAddress", start=250, end=4250, name=None):
    return Namespace(root=str(root), id=address, start_frame=start, end_frame=end, name=name,
                     ffmpeg="ffmpeg", ffprobe="ffprobe")


def _fake_ffmpeg(monkeypatch, frames: int, same_frames=True):
    """ffmpeg writes its output file; ffprobe sees *frames* frames at 25 fps; the MD5s
    match unless told otherwise."""
    rate = str(Fraction(od.TARGET_FPS).limit_denominator())
    seconds = frames / od.TARGET_FPS

    def run(cmd, check=False, **kwargs):
        Path(cmd[-1]).write_bytes(b"clip")

    monkeypatch.setattr(od.subprocess, "run", run)
    monkeypatch.setattr(od, "run_probe", lambda ffprobe, path: _probe(rate=rate, frames=frames, vdur=seconds,
                                                                       adur=seconds))
    monkeypatch.setattr(od, "frames_md5", lambda ffmpeg, src, a=None, b=None: "same" if same_frames or a is None
                        else "other")
    monkeypatch.setattr(od, "audio_md5", lambda ffmpeg, src: "audio")


def test_cut_records_a_checked_clip_once(tmp_path, monkeypatch):
    layout = _clip_root(tmp_path)
    _fake_ffmpeg(monkeypatch, 4000)
    od.cmd_cut(_cut_args(tmp_path))
    name = "obama_addr_20120818"
    assert layout.test_clip(name).exists() and layout.test_clip_audio(name).exists()
    assert not list(layout.test_clips_dir.glob("*.part.*"))
    record = od.load_manifest(layout)["test_clips"][name]
    assert record["address_id"] == "081812_WeeklyAddress" and record["frames"] == [250, 4249]
    assert record["seconds"] == [250 / od.TARGET_FPS, 4250 / od.TARGET_FPS]
    assert record["path"] == f"test_clips/{name}.mp4" and record["audio_path"] == f"test_clips/{name}.m4a"
    assert record["nb_frames"] == 4000
    # The same cut again is a no-op; another range under the same name is refused
    od.cmd_cut(_cut_args(tmp_path))
    with pytest.raises(FileExistsError):
        od.cmd_cut(_cut_args(tmp_path, end=4000))


def test_cut_refuses_frames_that_differ_from_the_copy(tmp_path, monkeypatch):
    layout = _clip_root(tmp_path)
    _fake_ffmpeg(monkeypatch, 4000, same_frames=False)
    with pytest.raises(ValueError, match="decoded frames differ"):
        od.cmd_cut(_cut_args(tmp_path))
    assert not layout.test_clip("obama_addr_20120818").exists()
    assert "test_clips" not in od.load_manifest(layout)


def test_cut_refuses_a_wrong_frame_count(tmp_path, monkeypatch):
    _clip_root(tmp_path)
    _fake_ffmpeg(monkeypatch, 3999)
    with pytest.raises(ValueError, match="3999 frames, expected 4000"):
        od.cmd_cut(_cut_args(tmp_path))


def test_cut_takes_only_held_out_addresses_and_frames_of_the_copy(tmp_path):
    _clip_root(tmp_path)
    with pytest.raises(ValueError, match="not a held-out address"):
        od.cmd_cut(_cut_args(tmp_path, address="trains"))
    with pytest.raises(ValueError, match="not within"):
        od.cmd_cut(_cut_args(tmp_path, end=CLIP_FRAMES + 1))
    with pytest.raises(ValueError, match="not within"):
        od.cmd_cut(_cut_args(tmp_path, start=100, end=100))
    with pytest.raises(ValueError, match="letters, digits"):
        od.cmd_cut(_cut_args(tmp_path, name="a b"))


def test_default_clip_name_is_the_addresss_date():
    assert od.default_clip_name({"address_id": "x", "date": "2016-04-16"}) == "obama_addr_20160416"
    with pytest.raises(ValueError, match="--name"):
        od.default_clip_name({"address_id": "x", "date": None})
