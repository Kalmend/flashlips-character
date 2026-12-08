"""
The audio-video offset of a source video (preprocessing/av_offset.py).

Covers:
- the consensus of the windows: the median of the confident ones; it raises with too few
  confident windows, when they disagree, when they drift and at the edge of the search,
  and each message says how to state the offset by hand
- the measurement scores the unbroken face-track pieces of each span: a span without a
  face (a title card) gives no window and counts neither as disagreement nor against the
  video, a cut gives a window on either side of it, and pieces too short are not scored
- span_starts caps and spreads its spans; a video too short for the windows needed raises
  before SyncNet loads, a video off SyncNet's rate raises
- the sign: frame i's audio is read from (i - offset) frames on; the frames left without
  audio, and the bound on how many there may be
- the command line: --av-offset-video VIDEO=FRAMES by file name or path, --av-offset for
  the others
- a measurement pass (measure_av_offsets): one record per video, written whole, an
  untrusted measurement recorded with its reason, recorded videos skipped; prepare_character
  reads the records as measured offsets, refuses an untrusted one, a record of another
  video, and an offset both stated and recorded

The slow test measures real speech (the benchmark clip, not in the repository; SyncNet and
S3FD weights download on first use): delayed by k frames it measures k frames more
negative, and its audio as preprocessing cuts it with the measured offset measures 0.

    .venv\\Scripts\\python.exe -m pytest scripts/tests/test_av_offset.py -q --slow
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from flash_lips.scripts.data.config import CONFIG
from flash_lips.scripts.evaluation.config import SYNC_CONFIG
from flash_lips.scripts.preprocessing.av_offset import (
    METHOD_MANUAL, METHOD_SYNCNET, SAMPLES_PER_FRAME, AvOffset, AvOffsetUntrusted, WindowScore,
    audio_windows, consensus, frames_without_audio_error, measure_av_offset, span_starts,
)

ROOT = Path(__file__).parents[2]
BENCHMARK_TEST_CLIP = ROOT / "output/ec2/trainer-1/obama-samples/output/clip/Obama_test.mp4"
FPS = SYNC_CONFIG.FPS
SPAN = round(CONFIG.AV_SYNC_SPAN_SECONDS * FPS)
MIN_TRACK = round(CONFIG.AV_SYNC_MIN_TRACK_SECONDS * FPS)
VSHIFT = SYNC_CONFIG.VSHIFT
CONFIDENT = CONFIG.AV_SYNC_MIN_CONFIDENCE + 5.0
UNSURE = CONFIG.AV_SYNC_MIN_CONFIDENCE - 1.0
LIMIT = SYNC_CONFIG.VSHIFT - CONFIG.AV_SYNC_EDGE_MARGIN_FRAMES


def _windows(offsets, confidence=CONFIDENT):
    return [WindowScore(VSHIFT + k * SPAN, o, confidence, SPAN) for k, o in enumerate(offsets)]


# ---------------------------------------------------------------------------
# The consensus
# ---------------------------------------------------------------------------

class TestConsensus:

    def test_the_offset_is_the_median_of_the_confident_windows(self):
        windows = _windows([-6, -6, -5, -6, -7, -6]) + _windows([9, 9, 9], confidence=UNSURE)
        offset = consensus(windows, n_spans=12, video="a.mp4")
        assert (offset.frames, offset.method) == (-6, METHOD_SYNCNET)
        s = offset.sync
        assert (s["spans"], s["windows"], s["confident_windows"], s["window_frames"]) == (12, 9, 6, 9 * SPAN)
        assert s["agreement"] == 1.0
        assert s["offsets_of_confident_windows"] == {"-7": 1, "-6": 4, "-5": 1}
        assert s["confidence"] == CONFIDENT
        assert offset.metadata() == {"av_offset_frames": -6, "av_offset_method": METHOD_SYNCNET, "av_sync": s}

    def test_too_few_confident_windows_raise(self):
        windows = _windows([-6] * (CONFIG.AV_SYNC_MIN_WINDOWS - 1)) + _windows([-6] * 5, confidence=UNSURE)
        with pytest.raises(AvOffsetUntrusted, match=r"3 of the 8 face-track windows in its 9 spans .* --av-offset-video a\.mp4="):
            consensus(windows, n_spans=9, video="a.mp4")

    def test_windows_that_disagree_raise(self):
        # 5 of 8 within ±1 of the median: 62% < 80%
        with pytest.raises(AvOffsetUntrusted, match="disagree.*62%"):
            consensus(_windows([-6] * 5 + [3] * 3), n_spans=8, video="a.mp4")

    def test_one_stray_window_in_six_is_tolerated(self):
        assert consensus(_windows([-6] * 5 + [4]), n_spans=6).frames == -6

    def test_an_offset_that_drifts_raises(self):
        # Every window within ±1 of the median -5, but -6 early and -4 late
        with pytest.raises(AvOffsetUntrusted, match=r"drifts: -6 frames .* -4 in the second"):
            consensus(_windows([-6] * 4 + [-4] * 4), n_spans=8, video="a.mp4")

    def test_an_offset_at_the_edge_of_the_search_raises(self):
        assert consensus(_windows([-LIMIT] * 4), n_spans=4).frames == -LIMIT
        with pytest.raises(AvOffsetUntrusted, match=f"edge of SyncNet's ±{VSHIFT}-frame search"):
            consensus(_windows([LIMIT + 1] * 4), n_spans=4)

    def test_the_halves_follow_time_not_the_order_given(self):
        early, late = _windows([-6] * 4), _windows([-4] * 4)
        late = [WindowScore(w.start_frame + 4 * SPAN, w.offset, w.confidence, w.n_frames) for w in late]
        with pytest.raises(AvOffsetUntrusted, match="drifts"):
            consensus([w for pair in zip(late, early) for w in pair], n_spans=8)

    def test_a_stated_offset_is_manual(self):
        offset = AvOffset.manual(0)
        assert offset.metadata() == {"av_offset_frames": 0, "av_offset_method": METHOD_MANUAL, "av_sync": None}
        assert offset.describe() == "+0 frames (manual)"


# ---------------------------------------------------------------------------
# The measurement
# ---------------------------------------------------------------------------

class _Scorer:
    """Stands in for SyncNetScorer. Span k (in the order read) has the face tracks
    tracks[k], each (first frame in the span, frames, offset, Sync-C); the frames carry
    their frame number, and the crops are those numbers. Records the crops and the audio
    each window is scored on."""

    def __init__(self, tracks):
        self.tracks, self.spans, self.scored = list(tracks), 0, []

    def face_tracks(self, frames):
        span, self.spans = self.spans, self.spans + 1
        return [{"frame": np.arange(first, first + n), "bbox": np.zeros((n, 4))}
                for first, n, _, _ in self.tracks[span]]

    def track_crops(self, frames, bboxes):
        assert len(frames) == len(bboxes)
        return frames[:, 0, 0, 0].astype(int) + 256 * frames[:, 0, 0, 1].astype(int)

    def score_crops_in_context(self, crops, audio):
        from flash_lips.scripts.evaluation.syncnet.scorer import SyncScore

        self.scored.append((crops, audio))
        span = self.tracks[self.spans - 1]
        first = int(crops[0]) - (VSHIFT + (self.spans - 1) * SPAN)
        offset, confidence = next((o, c) for f, n, o, c in span if f == first and n == len(crops))
        return SyncScore(lse_c=confidence, lse_d=1.0, offset=offset, windows=len(crops) - 5)


def _video(n_frames):
    """Frames at 25 fps that carry their frame number, and int16 audio whose samples are
    the number of the frame they belong to."""
    def frame(t):
        image = np.zeros((4, 4, 3), np.uint8)
        image[..., 0], image[..., 1] = t % 256, t // 256
        return image

    frames = (frame(t) for t in range(n_frames))
    audio = np.repeat(np.arange(n_frames), SAMPLES_PER_FRAME).astype(np.int16)
    return frames, audio


def _whole_span(offset=-6, confidence=CONFIDENT):
    return [(0, SPAN, offset, confidence)]


class TestMeasurement:

    def test_each_window_gets_its_frames_and_its_audio_with_context_on_either_side(self):
        """Span 1 has a cut at frame 50 of the span: a window on either side of it."""
        frames, audio = _video(2 * VSHIFT + 5 * SPAN)
        cut = 50
        tracks = [_whole_span(), [(0, cut, -6, CONFIDENT), (cut, SPAN - cut, -6, CONFIDENT)]] + [_whole_span()] * 3
        scorer = _Scorer(tracks)
        offset = measure_av_offset(frames, audio, FPS, scorer=scorer)
        assert offset.frames == -6
        assert (offset.sync["spans"], offset.sync["windows"], offset.sync["confident_windows"]) == (5, 6, 6)
        windows = [(VSHIFT, SPAN), (VSHIFT + SPAN, cut), (VSHIFT + SPAN + cut, SPAN - cut)] + [
            (VSHIFT + k * SPAN, SPAN) for k in (2, 3, 4)]
        assert len(scorer.scored) == len(windows)
        for (crops, cut_audio), (first, n) in zip(scorer.scored, windows):
            assert crops.tolist() == list(range(first, first + n))
            assert len(cut_audio) == (n + 2 * VSHIFT) * SAMPLES_PER_FRAME
            assert cut_audio[0] == first - VSHIFT and cut_audio[-1] == first + n + VSHIFT - 1

    def test_spans_without_a_face_are_skipped(self):
        """A weekly address opens on a title card without a face: its first span (and one
        later on) has no face track. The others decide."""
        frames, audio = _video(2 * VSHIFT + 7 * SPAN)
        tracks = [[]] + [_whole_span()] * 3 + [[]] + [_whole_span()] * 2
        offset = measure_av_offset(frames, audio, FPS, scorer=_Scorer(tracks))
        assert offset.frames == -6
        s = offset.sync
        assert (s["spans"], s["windows"], s["confident_windows"], s["agreement"]) == (7, 5, 5, 1.0)

    def test_track_pieces_shorter_than_the_minimum_are_not_scored(self):
        frames, audio = _video(2 * VSHIFT + 4 * SPAN)
        short = [(0, MIN_TRACK - 1, 9, CONFIDENT), (MIN_TRACK - 1, SPAN - MIN_TRACK + 1, -6, CONFIDENT)]
        scorer = _Scorer([short] + [_whole_span()] * 3)
        offset = measure_av_offset(frames, audio, FPS, scorer=scorer)
        assert (offset.frames, offset.sync["windows"]) == (-6, 4)
        assert len(scorer.scored[0][0]) == SPAN - MIN_TRACK + 1

    def test_a_video_without_faces_raises(self):
        frames, audio = _video(2 * VSHIFT + 5 * SPAN)
        with pytest.raises(AvOffsetUntrusted, match=r"0 of the 0 face-track windows in its 5 spans"):
            measure_av_offset(frames, audio, FPS, video="card.mp4", scorer=_Scorer([[]] * 5))

    def test_a_video_too_short_raises_before_syncnet_loads(self, monkeypatch):
        from flash_lips.scripts.evaluation import syncnet

        def refuse(*args, **kwargs):
            raise AssertionError("SyncNet must not load")

        monkeypatch.setattr(syncnet, "SyncNetScorer", refuse)
        frames, audio = _video(2 * VSHIFT + (CONFIG.AV_SYNC_MIN_WINDOWS - 1) * SPAN)
        with pytest.raises(AvOffsetUntrusted, match=r"short\.mp4 is too short.*--av-offset-video short\.mp4="):
            measure_av_offset(frames, audio, FPS, video="short.mp4")

    def test_a_rate_off_syncnets_raises(self):
        frames, audio = _video(2 * VSHIFT + 5 * SPAN)
        with pytest.raises(ValueError, match="at 25 fps; a.mp4 is kept at 30 fps"):
            measure_av_offset(frames, audio, 30.0, video="a.mp4", scorer=_Scorer([]))

    def test_span_starts_are_capped_and_spread_over_the_video(self):
        assert span_starts(2 * VSHIFT + 3 * SPAN, SPAN, VSHIFT, 24) == [VSHIFT + k * SPAN for k in range(3)]
        assert span_starts(2 * VSHIFT + 3 * SPAN - 1, SPAN, VSHIFT, 24) == [VSHIFT + k * SPAN for k in range(2)]
        many = span_starts(2 * VSHIFT + 100 * SPAN, SPAN, VSHIFT, 24)
        assert len(many) == 24
        assert many[0] == VSHIFT and many[-1] == VSHIFT + 99 * SPAN
        gaps = np.diff(many) // SPAN
        assert set(gaps) <= {4, 5}


# ---------------------------------------------------------------------------
# The sign, and frames without audio
# ---------------------------------------------------------------------------

class TestAudioWindows:

    @pytest.mark.parametrize("offset, without", [(0, []), (-3, [7, 8, 9]), (2, [0, 1])])
    def test_frame_i_reads_its_audio_from_i_minus_the_offset(self, offset, without):
        starts, inside = audio_windows(
            np.arange(10), offset, 10 * SAMPLES_PER_FRAME, SAMPLES_PER_FRAME, FPS, SYNC_CONFIG.SAMPLE_RATE,
        )
        assert np.array_equal(starts, (np.arange(10) - offset) * SAMPLES_PER_FRAME)
        assert np.flatnonzero(~inside).tolist() == without

    def test_frames_kept_from_a_50_fps_video(self):
        """Source indices count the kept frames, at the target rate: index 500 of a 50 fps
        video kept at 25 fps is at 20 s; with -6 its audio starts at 20.24 s."""
        starts, inside = audio_windows([500], -6, 10 ** 6, SAMPLES_PER_FRAME, FPS, SYNC_CONFIG.SAMPLE_RATE)
        assert starts.tolist() == [round(20.24 * SYNC_CONFIG.SAMPLE_RATE)] and inside.all()

    def test_more_frames_without_audio_than_the_offset_explains_is_an_error(self):
        allowed = 3 + CONFIG.MAX_AUDIO_SHORTFALL_FRAMES
        assert frames_without_audio_error(allowed, 100, -3, "a.mp4") is None
        error = frames_without_audio_error(allowed + 1, 100, -3, "a.mp4")
        assert isinstance(error, ValueError)
        assert "not this video's" in str(error) and "a.mp4" in str(error)


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------

class TestCommandLine:
    VIDEOS = ["/data/obama/Obama_train.mp4", "/data/obama/Obama_test.mp4"]

    def test_offsets_are_stated_by_file_name_or_path(self):
        from flash_lips.scripts.preprocessing.prepare_character import _parse_video_offsets, stated_offsets

        per_video = _parse_video_offsets(["Obama_train.mp4=-6", "/data/obama/Obama_test.mp4=0"])
        assert stated_offsets(self.VIDEOS, None, per_video) == {
            self.VIDEOS[0]: AvOffset.manual(-6), self.VIDEOS[1]: AvOffset.manual(0),
        }

    def test_one_offset_for_all_videos_and_one_for_a_named_video(self):
        from flash_lips.scripts.preprocessing.prepare_character import _parse_video_offsets, stated_offsets

        offsets = stated_offsets(self.VIDEOS, 0, _parse_video_offsets(["Obama_test.mp4=-6"]))
        assert offsets == {self.VIDEOS[0]: AvOffset.manual(0), self.VIDEOS[1]: AvOffset.manual(-6)}
        assert stated_offsets(self.VIDEOS, None, {}) == {}  # none stated: all measured

    @pytest.mark.parametrize("item", ["Obama_test.mp4", "Obama_test.mp4=-six", "=3"])
    def test_a_malformed_item_is_refused(self, item):
        from flash_lips.scripts.preprocessing.prepare_character import _parse_video_offsets

        with pytest.raises(SystemExit, match="VIDEO=FRAMES"):
            _parse_video_offsets([item])

    def test_a_name_that_is_no_video_is_refused(self):
        from flash_lips.scripts.preprocessing.prepare_character import stated_offsets

        with pytest.raises(SystemExit, match="names 0 of the videos"):
            stated_offsets(self.VIDEOS, None, {"Obama.mp4": -6})


# ---------------------------------------------------------------------------
# A measurement pass before the preparation
# ---------------------------------------------------------------------------

SYNC_STATS = {"confident_windows": 20, "windows": 22, "agreement": 0.95, "agreement_frames": 1, "confidence": 7.1}


class TestMeasuredOffsets:
    VIDEOS = ["/data/obama/a_WeeklyAddress.mp4", "/data/obama/b_WeeklyAddress.mp4", "/data/obama/c_WeeklyAddress.mp4"]

    @staticmethod
    def _measure(video):
        if video.startswith("/data/obama/b_"):
            raise AvOffsetUntrusted("the windows of b_WeeklyAddress.mp4 disagree")
        return AvOffset(-2, METHOD_SYNCNET, SYNC_STATS)

    def test_each_video_gets_a_record_and_an_untrusted_one_its_reason(self, tmp_path):
        from flash_lips.scripts.preprocessing.measure_av_offsets import measure_videos, summarise

        measure_videos(self.VIDEOS, tmp_path, self._measure)
        assert json.loads((tmp_path / "a_WeeklyAddress.json").read_text()) == {
            "video": "a_WeeklyAddress.mp4", "offset": -2, "method": METHOD_SYNCNET, "sync": SYNC_STATS,
        }
        assert json.loads((tmp_path / "b_WeeklyAddress.json").read_text()) == {
            "video": "b_WeeklyAddress.mp4", "untrusted": "the windows of b_WeeklyAddress.mp4 disagree",
        }
        assert not list(tmp_path.glob("*.partial"))
        summary = summarise(self.VIDEOS, tmp_path)
        assert summary["recorded"] == 3 and summary["offsets"] == {-2: 2}
        assert list(summary["untrusted"]) == ["b_WeeklyAddress.mp4"]

    def test_recorded_videos_are_not_measured_again(self, tmp_path):
        from flash_lips.scripts.preprocessing.measure_av_offsets import measure_videos

        measure_videos(self.VIDEOS[:1], tmp_path, self._measure)
        measured = []
        measure_videos(self.VIDEOS, tmp_path, lambda v: measured.append(v) or self._measure(v))
        assert measured == self.VIDEOS[1:]

    def test_the_preparation_reads_records_as_measured_and_measures_the_others(self, tmp_path):
        from flash_lips.scripts.preprocessing.measure_av_offsets import measure_videos
        from flash_lips.scripts.preprocessing.prepare_character import known_offsets

        measure_videos([self.VIDEOS[0]], tmp_path, self._measure)
        offsets = known_offsets([self.VIDEOS[0], self.VIDEOS[2]], None, {}, tmp_path)
        assert offsets == {self.VIDEOS[0]: AvOffset(-2, METHOD_SYNCNET, SYNC_STATS)}

    def test_an_untrusted_record_stops_the_preparation(self, tmp_path):
        from flash_lips.scripts.preprocessing.measure_av_offsets import measure_videos
        from flash_lips.scripts.preprocessing.prepare_character import known_offsets

        measure_videos(self.VIDEOS, tmp_path, self._measure)
        with pytest.raises(AvOffsetUntrusted, match="b_WeeklyAddress.json: the windows of b_WeeklyAddress.mp4 disagree"):
            known_offsets(self.VIDEOS, None, {}, tmp_path)
        assert set(known_offsets([self.VIDEOS[0], self.VIDEOS[2]], None, {}, tmp_path)) == {self.VIDEOS[0], self.VIDEOS[2]}

    def test_a_record_of_another_video_is_refused(self, tmp_path):
        from flash_lips.scripts.preprocessing.av_offset import read_measured_offsets

        (tmp_path / "a_WeeklyAddress.json").write_text(json.dumps(
            {"video": "a_WeeklyAddress.mkv", "offset": -1, "method": METHOD_SYNCNET, "sync": SYNC_STATS}))
        with pytest.raises(ValueError, match="not of a_WeeklyAddress.mp4"):
            read_measured_offsets(tmp_path, self.VIDEOS[:1])

    def test_a_record_without_a_measurement_is_refused(self, tmp_path):
        from flash_lips.scripts.preprocessing.av_offset import read_measured_offsets

        (tmp_path / "a_WeeklyAddress.json").write_text(json.dumps(
            {"video": "a_WeeklyAddress.mp4", "offset": -1, "method": METHOD_MANUAL, "sync": None}))
        with pytest.raises(ValueError, match="no SyncNet measurement"):
            read_measured_offsets(tmp_path, self.VIDEOS[:1])

    def test_an_offset_both_stated_and_recorded_is_refused(self, tmp_path):
        from flash_lips.scripts.preprocessing.measure_av_offsets import measure_videos
        from flash_lips.scripts.preprocessing.prepare_character import known_offsets

        measure_videos([self.VIDEOS[0]], tmp_path, self._measure)
        with pytest.raises(SystemExit, match="a_WeeklyAddress.mp4: an offset is both stated and recorded"):
            known_offsets([self.VIDEOS[0]], None, {"a_WeeklyAddress.mp4": -1}, tmp_path)
        with pytest.raises(SystemExit, match="both stated and recorded"):
            known_offsets([self.VIDEOS[0]], 0, {}, tmp_path)

    def test_a_missing_directory_is_refused(self, tmp_path):
        from flash_lips.scripts.preprocessing.av_offset import read_measured_offsets

        with pytest.raises(FileNotFoundError, match="run measure_av_offsets first"):
            read_measured_offsets(tmp_path / "offsets", self.VIDEOS)


# ---------------------------------------------------------------------------
# Real speech
# ---------------------------------------------------------------------------

class _TracksOnce:
    """A SyncNetScorer that finds each span's face tracks once: the measurements below
    see the same frames with other audio."""

    def __init__(self, scorer):
        self.scorer, self.tracks = scorer, {}

    def face_tracks(self, frames):
        key = hashlib.sha1(frames.tobytes()).hexdigest()
        if key not in self.tracks:
            self.tracks[key] = self.scorer.face_tracks(frames)
        return self.tracks[key]

    def __getattr__(self, name):
        return getattr(self.scorer, name)


@pytest.mark.slow
@pytest.mark.downloads
@pytest.mark.skipif(not BENCHMARK_TEST_CLIP.exists(), reason="benchmark clip not downloaded")
def test_real_speech_delayed_measures_later_and_corrected_measures_zero(tmp_path):
    """The benchmark clip's audio is 6 frames late (EX-01). Delayed by 3 frames more, it
    measures -9. Cut per frame by preprocessing with the measured offset, it measures 0."""
    from flash_lips.scripts.evaluation.media import read_audio, read_video
    from flash_lips.scripts.evaluation.syncnet import SyncNetScorer
    from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline

    frames, fps = read_video(BENCHMARK_TEST_CLIP)
    assert fps == FPS
    audio = read_audio(BENCHMARK_TEST_CLIP)
    scorer = _TracksOnce(SyncNetScorer(codec_round_trip=False))

    measured = measure_av_offset(iter(frames), audio, fps, video=BENCHMARK_TEST_CLIP.name, scorer=scorer)
    assert measured.frames == -6

    k = 3
    delayed = np.concatenate([np.zeros(k * SAMPLES_PER_FRAME, np.int16), audio])
    assert measure_av_offset(iter(frames), delayed, fps, scorer=scorer).frames == measured.frames - k

    pipeline = CharacterDataPipeline("clip", output_dir=str(tmp_path))
    _, segments, has_audio = pipeline._video_audio(
        BENCHMARK_TEST_CLIP, fps, np.arange(len(frames)), measured.frames,
    )
    without = np.flatnonzero(~has_audio)
    assert len(without) <= -measured.frames + CONFIG.MAX_AUDIO_SHORTFALL_FRAMES
    assert np.all(without >= len(frames) - len(without))  # the last frames: their sound is past the track's end
    corrected = np.round(segments[has_audio].reshape(-1) * 32767).astype(np.int16)
    corrected_offset = measure_av_offset(iter(frames[:len(frames) - len(without)]), corrected, fps, scorer=scorer)
    assert abs(corrected_offset.frames) <= CONFIG.AV_SYNC_AGREEMENT_FRAMES
