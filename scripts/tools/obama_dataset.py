"""
Builds the Obama weekly-address dataset and the AD-NeRF ``Obama`` benchmark clip on a host.

Sources:
    - The Obama White House archive's weekly addresses (HD MP4s, public domain), listed at
      https://obamawhitehouse.archives.gov/briefing-room/weekly-address. Each address page links
      its MP4, embeds its YouTube video and carries the transcript.
    - The address list of Suwajanakorn et al. 2017 (YouTube URLs), used to flag addresses.
    - ``Obama.mp4`` from the AD-NeRF repo: 8,000 frames at 25 fps, 450x450. The NeRF papers test
      on its last 1/11 (frames 7,272-7,999).

Layout under ``--root`` (on a host: EC2_REMOTE_ROOT/data/obama):
    index/listing/page_NNN.html     archive listing pages
    index/pages/<key>.html          address pages
    index/text/<key>.txt            the pages' visible text (transcript included)
    index/obama_addresses.txt       Suwajanakorn et al.'s list
    index/index.json                one record per address page
    raw/<address id>.mp4            archive MP4s as served (id: the MP4's file stem)
    raw/youtube/<id>.mp4            YouTube copies of listed addresses the archive lacks
    25fps/<stem>.mp4                constant 25 fps copies (audio stream copied)
    benchmark/raw/Obama.mp4         the clip as distributed
    benchmark/25fps/Obama_train.mp4 frames [0, test_start)
    benchmark/25fps/Obama_test.mp4  frames [test_start, n_frames)
    benchmark/transcript.json       Whisper transcript of the clip
    test_clips/<name>.mp4           a held-out address's clean stretch, cut from its 25 fps copy
    test_clips/<name>.m4a           its audio track alone, for hosts that score it without the video
    manifest.json                   sources, probes, the clip's source address, the split and the
                                    test clips

Subcommands (each one is resumable; run them in this order):
    index       crawl the archive's listing and address pages
    download    download the MP4s (--ids for a subset), probe each one, write the manifest
    encode      re-encode the downloaded MP4s to constant 25 fps
    clip        download and cut the benchmark clip
    transcribe  transcribe a video's speech with Whisper (GPU if available)
    match       find the clip's source by transcript overlap with the archive pages (the weekly
                addresses plus any --candidate-page), then confirm it by aligning the audio
    split       hold out a fraction of whole addresses, excluding the clip's source
    screen      find the held-out addresses' shots, faces and head poses, and their longest
                stretch fit for a test clip (video_screen.py); CPU is enough
    identity    compare the faces of each clean stretch the screen found with the speaker's: the
                similarity of their InsightFace embeddings with the benchmark clip's
                (video_identity.py); GPU if available
    cut         cut a held-out address's stretch as a test clip

Usage on a host (see scripts/deployment/README.md, "Long jobs that are not training"):
    python -m scripts.deployment.ec2 job trainer-1 --name obama-index -- \\
        {python} -m flash_lips.scripts.tools.obama_dataset index --root {data}/obama
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import multiprocessing
import os
import random
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from flash_lips.scripts.data.config import CONFIG

try:
    import fcntl
except ImportError:  # Windows, where only the unit tests run: no other job writes the manifest
    fcntl = None

logger = logging.getLogger("obama_dataset")

ARCHIVE_ROOT = "https://obamawhitehouse.archives.gov"
LISTING_FIRST_URL = f"{ARCHIVE_ROOT}/briefing-room/weekly-address"
LISTING_PAGE_URL = f"{ARCHIVE_ROOT}/briefing-room/weekly-address/index__q_page={{n}}.html"
SUWAJANAKORN_LIST_URL = "https://grail.cs.washington.edu/projects/AudioToObama/obama_addresses.txt"
BENCHMARK_URL = "https://github.com/YudongGuo/AD-NeRF/raw/master/dataset/vids/Obama.mp4"
BENCHMARK_NAME = "Obama"
YOUTUBE_WATCH_URL = "https://www.youtube.com/watch?v={id}"

TARGET_FPS = CONFIG.DEFAULT_TARGET_FPS
WHISPER_SAMPLE_RATE = 16000
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) flash-lips-dataset/1.0"

# Word n-gram length for transcript matching: long enough that unrelated addresses share
# almost none, short enough to survive single-word ASR errors.
MATCH_NGRAM = 4
# A source is "identified" when its n-gram coverage of the clip transcript is at least this
# and at least MATCH_MIN_MARGIN times the runner-up page's coverage.
MATCH_MIN_COVERAGE = 0.3
MATCH_MIN_MARGIN = 5.0
# Any page covering at least this fraction of the clip's n-grams is listed as a source
# (a clip may join several addresses).
MATCH_SOURCE_COVERAGE = 0.1
# Sample rate at which the clip's and the source's audio are decoded for alignment.
ALIGN_RATE = 8000

_YOUTUBE_ID = r"[A-Za-z0-9_-]{11}"
_YOUTUBE_PATTERNS = (
    re.compile(rf"youtube(?:-nocookie)?\.com/embed/({_YOUTUBE_ID})"),
    re.compile(rf"youtube\.com/watch\?v=({_YOUTUBE_ID})"),
    re.compile(rf"youtu\.be/({_YOUTUBE_ID})"),
)


# ---------------------------------------------------------------------------
# Paths and manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Layout:
    root: Path

    @property
    def index_dir(self) -> Path:
        return self.root / "index"

    @property
    def listing_dir(self) -> Path:
        return self.index_dir / "listing"

    @property
    def pages_dir(self) -> Path:
        return self.index_dir / "pages"

    @property
    def text_dir(self) -> Path:
        return self.index_dir / "text"

    @property
    def index_file(self) -> Path:
        return self.index_dir / "index.json"

    @property
    def list_file(self) -> Path:
        return self.index_dir / "obama_addresses.txt"

    @property
    def raw_dir(self) -> Path:
        return self.root / "raw"

    @property
    def youtube_dir(self) -> Path:
        return self.raw_dir / "youtube"

    @property
    def fps_dir(self) -> Path:
        return self.root / f"{TARGET_FPS:g}fps"

    @property
    def bench_raw(self) -> Path:
        return self.root / "benchmark" / "raw" / f"{BENCHMARK_NAME}.mp4"

    def bench_part(self, part: str) -> Path:
        return self.root / "benchmark" / f"{TARGET_FPS:g}fps" / f"{BENCHMARK_NAME}_{part}.mp4"

    @property
    def bench_transcript(self) -> Path:
        return self.root / "benchmark" / "transcript.json"

    @property
    def test_clips_dir(self) -> Path:
        return self.root / "test_clips"

    def test_clip(self, name: str) -> Path:
        return self.test_clips_dir / f"{name}.mp4"

    def test_clip_audio(self, name: str) -> Path:
        return self.test_clips_dir / f"{name}.m4a"

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, data) -> None:
    """Write JSON atomically (a reader never sees a half-written file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_manifest(layout: Layout) -> dict:
    if layout.manifest.exists():
        return read_json(layout.manifest)
    return {"created_at": utc_now()}


def _edit_manifest(layout: Layout, edit) -> dict:
    """Apply edit(manifest) to the manifest as it is on disk, under a lock, write it and
    return it."""
    layout.root.mkdir(parents=True, exist_ok=True)
    with open(layout.root / "manifest.lock", "a") as lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = load_manifest(layout)
        edit(manifest)
        manifest["updated_at"] = utc_now()
        write_json(layout.manifest, manifest)
    return manifest


def update_manifest(layout: Layout, updates: dict) -> dict:
    """Set top-level keys of the manifest and return it.

    The file is re-read under a lock before each write, so jobs that own different keys
    (download: ``addresses``; encode: ``fps25``; clip: ``benchmark_clip``; match:
    ``benchmark_source``; split: ``split``) can run at the same time.
    """
    return _edit_manifest(layout, lambda manifest: manifest.update(updates))


def set_manifest_entry(layout: Layout, key: str, name: str, record: dict) -> dict:
    """Set ``manifest[key][name]`` and return the manifest. The other entries of *key* are
    kept as they are on disk, so jobs that each own one entry (cut: one test clip of
    ``test_clips``) can run at the same time."""
    return _edit_manifest(layout, lambda manifest: manifest.setdefault(key, {}).__setitem__(name, record))


def load_index(layout: Layout) -> list[dict]:
    if not layout.index_file.exists():
        raise FileNotFoundError(
            f"Archive index not found: {layout.index_file}. "
            f"Run: python -m flash_lips.scripts.tools.obama_dataset index --root {layout.root}"
        )
    return read_json(layout.index_file)["addresses"]


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def quote_url(url: str) -> str:
    """*url* with non-ASCII characters percent-encoded (some archive slugs contain them)."""
    return urllib.parse.quote(url, safe=":/?=&%#~+,;@!$'()*[]")


def _request(url: str, headers: dict | None = None, method: str = "GET") -> urllib.request.Request:
    return urllib.request.Request(quote_url(url), headers={"User-Agent": USER_AGENT, **(headers or {})},
                                  method=method)


def http_get(url: str, retries: int = 4, timeout: float = 60) -> bytes:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(_request(url), timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
                raise
            if attempt == retries - 1:
                raise
            logger.warning("GET %s failed (%s); retrying", url, exc)
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def http_size(url: str, timeout: float = 60) -> int:
    with urllib.request.urlopen(_request(url, method="HEAD"), timeout=timeout) as resp:
        length = resp.headers.get("Content-Length")
    if length is None:
        raise ValueError(f"No Content-Length for {url}")
    return int(length)


def download(url: str, dest: Path, retries: int = 5, chunk: int = 1 << 20) -> int:
    """Download *url* to *dest*, resuming a ``.part`` file; return the size.

    A file already at *dest* with the server's size is kept. The part file only replaces
    *dest* once its size equals the server's Content-Length.
    """
    total = http_size(url)
    if dest.exists() and dest.stat().st_size == total:
        return total
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if have > total:
            part.unlink()
            have = 0
        if have < total:
            headers = {"Range": f"bytes={have}-"} if have else {}
            try:
                with urllib.request.urlopen(_request(url, headers), timeout=60) as resp:
                    mode = "ab" if resp.status == 206 else "wb"
                    with open(part, mode) as fh:
                        while True:
                            block = resp.read(chunk)
                            if not block:
                                break
                            fh.write(block)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == retries - 1:
                    raise
                logger.warning("Download of %s interrupted (%s); resuming", url, exc)
                time.sleep(2 ** attempt)
                continue
        size = part.stat().st_size
        if size == total:
            os.replace(part, dest)
            return total
        logger.warning("%s: got %d of %d bytes; resuming", dest.name, size, total)
    raise IOError(f"{url}: incomplete after {retries} attempts")


# ---------------------------------------------------------------------------
# Archive pages
# ---------------------------------------------------------------------------


@dataclass
class AddressPage:
    page_url: str
    key: str
    title: str
    date: str | None
    mp4_urls: list[str]
    youtube_ids: list[str]
    mp4_url: str | None = None
    address_id: str | None = None
    duplicate_pages: list[str] = field(default_factory=list)


def listing_url(n: int) -> str:
    return LISTING_FIRST_URL if n == 0 else LISTING_PAGE_URL.format(n=n)


def parse_listing(page_html: str) -> list[str]:
    """Absolute URLs of the address pages linked from one listing page, in page order."""
    seen: dict[str, None] = {}
    for path in re.findall(r'href="(/the-press-office/[^"#?]+)[^"]*"', page_html):
        seen.setdefault(ARCHIVE_ROOT + path, None)
    return list(seen)


def page_key(url: str) -> str:
    """A file-name-safe key for an address page URL."""
    path = url.removeprefix(ARCHIVE_ROOT).strip("/")
    return re.sub(r"[^A-Za-z0-9_-]+", "_", path)[:180]


def page_text(page_html: str) -> str:
    """The visible text of a page: scripts, styles and tags removed, entities decoded."""
    text = re.sub(r"(?is)<(script|style|noscript)\b.*?</\1>", " ", page_html)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _valid_date(y: str, m: str, d: str) -> str | None:
    try:
        return datetime(int(y), int(m), int(d)).strftime("%Y-%m-%d")
    except ValueError:
        return None


def date_from_mp4(url: str) -> str | None:
    match = re.search(r"(\d{4})(\d{2})(\d{2})[_-]", url.rsplit("/", 1)[-1])
    return _valid_date(*match.groups()) if match else None


def date_from_page_url(url: str) -> str | None:
    match = re.search(r"/the-press-office/(\d{4})/(\d{2})/(\d{2})/", url)
    return _valid_date(*match.groups()) if match else None


def date_from_article(page_html: str) -> str | None:
    match = re.search(r'press_article_date_created"[^>]*>\s*([A-Za-z]+ \d{1,2}, \d{4})', page_html)
    if not match:
        return None
    return datetime.strptime(match.group(1), "%B %d, %Y").strftime("%Y-%m-%d")


def choose_mp4(urls: list[str]) -> str | None:
    """The HD MP4 when the page offers one, else the first MP4."""
    hd = [u for u in urls if "_hd." in u.lower() or "_hd_" in u.lower()]
    return (hd or urls or [None])[0]


def parse_address_page(url: str, page_html: str) -> AddressPage:
    title_match = re.search(r"(?is)<title>(.*?)</title>", page_html)
    title = html.unescape(title_match.group(1)).split("|")[0].strip() if title_match else ""
    mp4_urls: dict[str, None] = {}
    for href in re.findall(r'(?:href|src)="([^"]+\.mp4)"', page_html, flags=re.IGNORECASE):
        mp4_urls.setdefault(href if href.startswith("http") else ARCHIVE_ROOT + href, None)
    youtube: dict[str, None] = {}
    for pattern in _YOUTUBE_PATTERNS:
        for vid in pattern.findall(page_html):
            youtube.setdefault(vid, None)
    mp4_list = list(mp4_urls)
    mp4 = choose_mp4(mp4_list)
    date = (date_from_mp4(mp4) if mp4 else None) or date_from_page_url(url) or date_from_article(page_html)
    return AddressPage(page_url=url, key=page_key(url), title=title, date=date, mp4_urls=mp4_list,
                       youtube_ids=list(youtube), mp4_url=mp4,
                       address_id=Path(mp4.rsplit("/", 1)[-1]).stem if mp4 else None)


def dedupe_pages(pages: list[AddressPage]) -> list[AddressPage]:
    """One record per MP4; other pages serving the same MP4 go into ``duplicate_pages``."""
    by_mp4: dict[str, AddressPage] = {}
    out: list[AddressPage] = []
    for page in pages:
        if page.mp4_url and page.mp4_url in by_mp4:
            first = by_mp4[page.mp4_url]
            first.duplicate_pages.append(page.page_url)
            first.youtube_ids += [v for v in page.youtube_ids if v not in first.youtube_ids]
            continue
        if page.mp4_url:
            by_mp4[page.mp4_url] = page
        out.append(page)
    return out


def unique_ids(pages: list[AddressPage]) -> list[AddressPage]:
    """Make ``address_id`` unique: a later page whose MP4 has the same file stem as an earlier
    one gets ``_2``, ``_3``, ... appended."""
    seen: dict[str, int] = {}
    for page in pages:
        if page.address_id is None:
            continue
        base = page.address_id
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            page.address_id = f"{base}_{seen[base]}"
    return pages


def parse_youtube_list(text: str) -> list[str]:
    """Unique YouTube IDs of Suwajanakorn et al.'s list, in list order."""
    ids: dict[str, None] = {}
    for line in text.splitlines():
        for pattern in _YOUTUBE_PATTERNS:
            match = pattern.search(line)
            if match:
                ids.setdefault(match.group(1), None)
                break
    return list(ids)


def _cached_get(url: str, path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    body = http_get(url).decode("utf-8", errors="replace")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, path)
    return body


def cmd_index(args: argparse.Namespace) -> None:
    layout = Layout(Path(args.root))
    t0 = time.time()
    list_text = _cached_get(SUWAJANAKORN_LIST_URL, layout.list_file)
    listed = parse_youtube_list(list_text)
    logger.info("Suwajanakorn list: %d unique YouTube IDs", len(listed))

    page_urls: dict[str, None] = {}
    n = 0
    while True:
        cache = layout.listing_dir / f"page_{n:03d}.html"
        try:
            links = parse_listing(_cached_get(listing_url(n), cache))
        except urllib.error.HTTPError as exc:
            if exc.code != 404 or n == 0:
                raise
            links = []  # the archive answers 404 past the last listing page
        if not links:
            break
        for u in links:
            page_urls.setdefault(u, None)
        n += 1
        if n > args.max_listing_pages:
            raise RuntimeError(f"More than {args.max_listing_pages} listing pages; is the listing paging broken?")
    logger.info("Listing: %d pages, %d linked pages", n, len(page_urls))

    def fetch(url: str) -> AddressPage:
        key = page_key(url)
        body = _cached_get(url, layout.pages_dir / f"{key}.html")
        text_path = layout.text_dir / f"{key}.txt"
        if not text_path.exists():
            text_path.parent.mkdir(parents=True, exist_ok=True)
            text_path.write_text(page_text(body), encoding="utf-8")
        return parse_address_page(url, body)

    pages: dict[str, AddressPage] = {}
    failed_pages: dict[str, str] = {}
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, u): u for u in page_urls}
        for fut in as_completed(futures):
            try:
                pages[futures[fut]] = fut.result()
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                failed_pages[futures[fut]] = f"{type(exc).__name__}: {exc}"
                logger.error("%s: %s", futures[fut], failed_pages[futures[fut]])
    ordered = [pages[u] for u in page_urls if u in pages]
    addresses = [p for p in ordered if "weekly address" in p.title.lower() or p.mp4_url]
    addresses = unique_ids(dedupe_pages(addresses))
    listed_set = set(listed)
    records = []
    for page in addresses:
        rec = asdict(page)
        rec["in_suwajanakorn_list"] = any(v in listed_set for v in page.youtube_ids)
        records.append(rec)
    # Listed addresses the archive serves as MP4; the others are the YouTube fallback's targets.
    covered = {v for p in addresses if p.mp4_url for v in p.youtube_ids}
    write_json(layout.index_file, {
        "crawled_at": utc_now(),
        "listing_url": LISTING_FIRST_URL,
        "listing_pages": n,
        "suwajanakorn_list_url": SUWAJANAKORN_LIST_URL,
        "suwajanakorn_ids": listed,
        "suwajanakorn_ids_without_archive_mp4": [v for v in listed if v not in covered],
        "failed_pages": failed_pages,
        "addresses": records,
    })
    with_mp4 = sum(1 for p in addresses if p.mp4_url)
    logger.info("Index: %d address pages, %d with an MP4, %d listed IDs without an archive MP4, "
                "%d pages failed; %.0f s",
                len(addresses), with_mp4, len([v for v in listed if v not in covered]), len(failed_pages),
                time.time() - t0)


# ---------------------------------------------------------------------------
# ffprobe / ffmpeg
# ---------------------------------------------------------------------------


def run_probe(ffprobe: str, path: Path | str) -> dict:
    result = subprocess.run(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise ValueError(f"ffprobe failed on {path}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def _float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def summarize_probe(probe: dict) -> dict:
    """The fields the manifest keeps from ffprobe's JSON. Raises if a stream is missing."""
    streams = probe.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video is None:
        raise ValueError("no video stream")
    if audio is None:
        raise ValueError("no audio stream")
    r_rate = video.get("r_frame_rate", "0/1")
    avg_rate = video.get("avg_frame_rate", "0/1")
    return {
        "width": video.get("width"),
        "height": video.get("height"),
        "pix_fmt": video.get("pix_fmt"),
        "video_codec": video.get("codec_name"),
        "r_frame_rate": r_rate,
        "avg_frame_rate": avg_rate,
        "fps": round(float(Fraction(avg_rate)), 4) if Fraction(avg_rate) else None,
        "nb_frames": int(video["nb_frames"]) if str(video.get("nb_frames", "")).isdigit() else None,
        "duration": _float(probe.get("format", {}).get("duration")),
        "video_duration": _float(video.get("duration")),
        "video_start": _float(video.get("start_time")),
        "audio_codec": audio.get("codec_name"),
        "audio_rate": int(audio["sample_rate"]) if audio.get("sample_rate") else None,
        "audio_channels": audio.get("channels"),
        "audio_duration": _float(audio.get("duration")),
        "audio_start": _float(audio.get("start_time")),
    }


def check_constant_fps(summary: dict, fps: float, source: dict | None = None,
                       max_duration_diff: float = 0.1) -> list[str]:
    """Problems with a re-encoded file (empty when it is constant *fps* and in sync)."""
    problems = []
    for key in ("r_frame_rate", "avg_frame_rate"):
        if Fraction(summary[key]) != Fraction(fps):
            problems.append(f"{key} {summary[key]} != {fps:g}")
    frame = 1.0 / fps
    vstart, astart = summary.get("video_start") or 0.0, summary.get("audio_start") or 0.0
    if abs(vstart - astart) >= frame:
        problems.append(f"video starts at {vstart:.3f} s, audio at {astart:.3f} s")
    if summary.get("nb_frames") and summary.get("video_duration"):
        expected = summary["video_duration"] * fps
        if abs(summary["nb_frames"] - expected) > 1.5:
            problems.append(f"{summary['nb_frames']} frames for {summary['video_duration']:.3f} s")
    if source:
        for key in ("video_duration", "audio_duration"):
            if source.get(key) and summary.get(key) and abs(source[key] - summary[key]) > max_duration_diff:
                problems.append(f"{key} {summary[key]:.3f} s vs source {source[key]:.3f} s")
    return problems


def encode_command(ffmpeg: str, src: Path, dst: Path, fps: float, crf: int, preset: str,
                   threads: int) -> list[str]:
    """Constant-*fps* H.264 copy of *src*: frames are dropped or repeated by the fps filter,
    the audio stream is copied, so its samples and timestamps are the source's."""
    return [
        ffmpeg, "-nostdin", "-y", "-v", "error", "-i", str(src),
        "-map", "0:v:0", "-map", "0:a:0",
        "-vf", f"fps={fps:g}", "-fps_mode", "cfr",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-threads", str(threads),
        "-c:a", "copy", "-movflags", "+faststart",
        "-f", "mp4", str(dst),
    ]


def cut_command(ffmpeg: str, src: Path, dst: Path, start_frame: int, end_frame: int, fps: float) -> list[str]:
    """Frames [start_frame, end_frame) of a constant-*fps* video, with the matching audio.

    The video is lossless H.264 (qp 0, the source's yuv420p), so decoded frames equal the
    source's. The audio is cut at start_frame / fps and end_frame / fps and re-encoded.
    """
    start_s, end_s = start_frame / fps, end_frame / fps
    return [
        ffmpeg, "-nostdin", "-y", "-v", "error", "-i", str(src),
        "-map", "0:v:0", "-map", "0:a:0",
        "-vf", f"trim=start_frame={start_frame}:end_frame={end_frame},setpts=PTS-STARTPTS",
        "-af", f"atrim=start={start_s:.6f}:end={end_s:.6f},asetpts=PTS-STARTPTS",
        "-c:v", "libx264", "-qp", "0", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart", "-f", "mp4", str(dst),
    ]


def frames_md5(ffmpeg: str, src: Path, start_frame: int | None = None, end_frame: int | None = None) -> str:
    """MD5 of the decoded frames (raw yuv420p) of *src*, optionally of a frame range only."""
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", str(src), "-map", "0:v:0"]
    if start_frame is not None:
        cmd += ["-vf", f"trim=start_frame={start_frame}:end_frame={end_frame},setpts=PTS-STARTPTS"]
    cmd += ["-pix_fmt", "yuv420p", "-f", "md5", "-"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return result.stdout.strip().removeprefix("MD5=")


def audio_copy_command(ffmpeg: str, src: Path, dst: Path) -> list[str]:
    """The first audio stream of *src* alone in an MP4 (.m4a), its packets copied: a host
    can read a clip's audio from it without the video."""
    return [
        ffmpeg, "-nostdin", "-y", "-v", "error", "-i", str(src),
        "-map", "0:a:0", "-c:a", "copy", "-movflags", "+faststart", "-f", "mp4", str(dst),
    ]


def audio_md5(ffmpeg: str, src: Path) -> str:
    """MD5 of the decoded samples of *src*'s first audio stream, as 32-bit floats."""
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", str(src), "-map", "0:a:0", "-c:a", "pcm_f32le", "-f", "md5", "-"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return result.stdout.strip().removeprefix("MD5=")


def nerf_test_start(n_frames: int) -> int:
    """First test frame of the NeRF talking-head split: the last 1/11 of the frames are test
    (``train_val_split = int(valid_num * 10 / 11)`` in AD-NeRF's process_data.py)."""
    return int(n_frames * 10 / 11)


def decode_audio(ffmpeg: str, src: Path | str, rate: int):
    """Mono float32 samples of *src*'s first audio stream at *rate* Hz."""
    import numpy as np

    result = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", str(src), "-map", "0:a:0", "-ac", "1",
         "-ar", str(rate), "-f", "f32le", "-"],
        capture_output=True, check=True,
    )
    return np.frombuffer(result.stdout, dtype=np.float32)


# ---------------------------------------------------------------------------
# download / encode
# ---------------------------------------------------------------------------


def _address_record(entry: dict) -> dict:
    keys = ("address_id", "date", "title", "page_url", "mp4_url", "youtube_ids", "in_suwajanakorn_list",
            "duplicate_pages")
    return {k: entry.get(k) for k in keys}


def _sorted_records(records: dict[str, dict]) -> list[dict]:
    return sorted(records.values(), key=lambda r: (r.get("date") or "", r["address_id"]))


def cmd_download(args: argparse.Namespace) -> None:
    layout = Layout(Path(args.root))
    index_data = read_json(layout.index_file) if layout.index_file.exists() else None
    entries = load_index(layout)
    wanted = set(args.ids) if args.ids else None
    todo = [e for e in entries if e.get("mp4_url") and (wanted is None or e["address_id"] in wanted)]
    if wanted and len(todo) != len(wanted):
        missing = wanted - {e["address_id"] for e in todo}
        raise ValueError(f"Not in the index (or without an MP4): {sorted(missing)}")
    records = {r["address_id"]: r for r in load_manifest(layout).get("addresses", [])}
    lock = threading.Lock()
    t0 = time.time()
    done_bytes = 0

    def fetch(entry: dict) -> dict:
        rec = {**records.get(entry["address_id"], {}), **_address_record(entry)}
        dest = layout.raw_dir / f"{entry['address_id']}.mp4"
        rec["source"] = "archive"
        previous = rec.get("raw", {})
        rec["raw"] = {"path": str(dest.relative_to(layout.root))}
        try:
            started = time.time()
            present = dest.exists()
            size = download(entry["mp4_url"], dest)
            seconds = previous.get("download_seconds") if present else round(time.time() - started, 1)
            rec["raw"].update({"size": size, "download_seconds": seconds})
            rec["raw"].update(summarize_probe(run_probe(args.ffprobe, dest)))
            rec["status"] = "ok"
            rec.pop("error", None)
        except Exception as exc:  # recorded per file; the run goes on with the others
            rec["status"] = "failed"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            logger.error("%s: %s", entry["address_id"], rec["error"])
        return rec

    n_done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(fetch, e) for e in todo]
        for fut in as_completed(futures):
            rec = fut.result()
            with lock:
                records[rec["address_id"]] = rec
                n_done += 1
                if rec["status"] == "ok":
                    done_bytes += rec["raw"]["size"]
                if n_done % 10 == 0 or n_done == len(todo):
                    update_manifest(layout, {"addresses": _sorted_records(records)})
                    logger.info("%d/%d files, %.1f GB, %.0f s", n_done, len(todo), done_bytes / 1e9, time.time() - t0)

    updates: dict = {"addresses": _sorted_records(records)}
    if index_data is not None:
        updates.update({"suwajanakorn_list_url": index_data["suwajanakorn_list_url"],
                        "archive_listing_url": index_data["listing_url"],
                        "archive_crawled_at": index_data["crawled_at"],
                        "archive_failed_pages": index_data["failed_pages"],
                        "suwajanakorn_ids_without_archive_mp4": index_data["suwajanakorn_ids_without_archive_mp4"]})
    failed = [r["address_id"] for r in records.values() if r.get("status") != "ok"]
    if not wanted:
        updates["download"] = {"finished_at": utc_now(), "seconds": round(time.time() - t0),
                               "files": len(todo), "gigabytes": round(done_bytes / 1e9, 2), "failed": failed}
    update_manifest(layout, updates)
    logger.info("Download done: %d files, %d failed, %.1f GB in %.0f s",
                len(todo), len(failed), done_bytes / 1e9, time.time() - t0)
    if args.ytdlp and not wanted:
        _youtube_fallback(args, layout, index_data)


def _youtube_fallback(args, layout: Layout, index_data: dict | None) -> None:
    """Try yt-dlp for listed addresses the archive does not serve as MP4; record each failure."""
    if index_data is None:
        raise FileNotFoundError(f"{layout.index_file} is needed for the YouTube fallback")
    targets = index_data["suwajanakorn_ids_without_archive_mp4"]
    results = {r["youtube_id"]: r for r in load_manifest(layout).get("youtube_fallback", [])}
    for vid in targets:
        if results.get(vid, {}).get("status") == "ok":
            continue
        dest = layout.youtube_dir / f"{vid}.mp4"
        dest.parent.mkdir(parents=True, exist_ok=True)
        cmd = [args.ytdlp, "--no-progress", "--no-playlist", "--no-cache-dir", "-f",
               "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[ext=mp4]", "--merge-output-format", "mp4",
               "--ffmpeg-location", str(Path(args.ffmpeg).parent), "-o", str(dest),
               YOUTUBE_WATCH_URL.format(id=vid)]
        rec = {"youtube_id": vid, "url": YOUTUBE_WATCH_URL.format(id=vid), "tried_at": utc_now()}
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            if result.returncode != 0:
                raise RuntimeError(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else
                                   f"yt-dlp exited {result.returncode}")
            rec.update({"status": "ok", "path": str(dest.relative_to(layout.root)), "size": dest.stat().st_size,
                        **summarize_probe(run_probe(args.ffprobe, dest))})
        except Exception as exc:  # recorded per video; YouTube often refuses cloud IPs
            rec.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            logger.warning("YouTube %s: %s", vid, rec["error"])
        results[vid] = rec
        update_manifest(layout, {"youtube_fallback": list(results.values()),
                                 "youtube_not_tried": [v for v in targets if v not in results]})
        failures = sum(r["status"] == "failed" for r in results.values())
        if args.youtube_stop_after_failures and failures >= args.youtube_stop_after_failures and \
                not any(r["status"] == "ok" for r in results.values()):
            logger.warning("YouTube: %d failures and no success; the rest are recorded as not tried", failures)
            break


def encode_one(args, layout: Layout, rec: dict, previous: dict | None) -> dict:
    src = layout.root / rec["raw"]["path"]
    dst = layout.fps_dir / f"{src.stem}.mp4"
    out = {"path": str(dst.relative_to(layout.root))}
    if dst.exists():
        summary = summarize_probe(run_probe(args.ffprobe, dst))
        if not check_constant_fps(summary, TARGET_FPS, rec["raw"]):
            return {**(previous or {}), **out, **summary, "status": "ok"}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".part.mp4")
    started = time.time()
    result = subprocess.run(encode_command(args.ffmpeg, src, tmp, TARGET_FPS, args.crf, args.preset, args.threads),
                            capture_output=True, text=True)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        return {**out, "status": "failed", "error": result.stderr.strip()[-500:]}
    summary = summarize_probe(run_probe(args.ffprobe, tmp))
    problems = check_constant_fps(summary, TARGET_FPS, rec["raw"])
    if problems:
        return {**out, **summary, "status": "failed", "error": "; ".join(problems)}
    os.replace(tmp, dst)
    return {**out, **summary, "status": "ok", "size": dst.stat().st_size,
            "encode_seconds": round(time.time() - started, 1),
            "encoder": f"libx264 preset={args.preset} crf={args.crf}; audio copied"}


def cmd_encode(args: argparse.Namespace) -> None:
    """Encode every downloaded address without a verified 25 fps copy.

    With ``--wait-for FILE`` (e.g. the download job's ``exit_code``) it keeps picking up
    newly downloaded addresses until FILE exists, then makes a last pass.
    """
    layout = Layout(Path(args.root))
    results: dict[str, dict] = dict(load_manifest(layout).get("fps25", {}))
    lock = threading.Lock()
    t0 = time.time()
    n_done = 0
    while True:
        waiting = args.wait_for is not None and not Path(args.wait_for).exists()
        manifest = load_manifest(layout)
        records = [r for r in manifest.get("addresses", []) if r.get("status") == "ok"
                   and (not args.ids or r["address_id"] in set(args.ids))
                   and results.get(r["address_id"], {}).get("status") != "ok"]
        if records:
            with ThreadPoolExecutor(args.workers) as pool:
                futures = {pool.submit(encode_one, args, layout, r, results.get(r["address_id"])): r
                           for r in records}
                for fut in as_completed(futures):
                    rec = futures[fut]
                    with lock:
                        results[rec["address_id"]] = fut.result()
                        n_done += 1
                        if results[rec["address_id"]]["status"] != "ok":
                            logger.error("%s: %s", rec["address_id"], results[rec["address_id"]].get("error"))
                        if n_done % 10 == 0:
                            update_manifest(layout, {"fps25": results})
                            logger.info("%d encoded, %.0f s", n_done, time.time() - t0)
            update_manifest(layout, {"fps25": results})
        if not waiting:
            if not records:
                break
            if args.wait_for is None:
                break
            continue
        time.sleep(30)
    ok = [k for k, v in results.items() if v["status"] == "ok"]
    failed = [k for k, v in results.items() if v["status"] != "ok"]
    if not ok and not failed:
        raise ValueError(f"No downloaded addresses in {layout.manifest}; run the download subcommand first")
    update_manifest(layout, {"fps25": results, "encode": {
        "finished_at": utc_now(), "seconds": round(time.time() - t0), "encoded_this_run": n_done,
        "ok": len(ok), "failed": failed, "workers": args.workers, "threads": args.threads,
        "preset": args.preset, "crf": args.crf}})
    logger.info("Encode done: %d this run, %d ok in all, %d failed, %.0f s", n_done, len(ok), len(failed),
                time.time() - t0)


# ---------------------------------------------------------------------------
# Benchmark clip
# ---------------------------------------------------------------------------


def cmd_clip(args: argparse.Namespace) -> None:
    layout = Layout(Path(args.root))
    download(BENCHMARK_URL, layout.bench_raw)
    summary = summarize_probe(run_probe(args.ffprobe, layout.bench_raw))
    if Fraction(summary["avg_frame_rate"]) != Fraction(TARGET_FPS) or not summary["nb_frames"]:
        raise ValueError(f"{layout.bench_raw} is not constant {TARGET_FPS:g} fps: {summary}")
    n_frames = summary["nb_frames"]
    test_start = nerf_test_start(n_frames)
    parts = {"train": (0, test_start), "test": (test_start, n_frames)}
    clip = {"url": BENCHMARK_URL, "path": str(layout.bench_raw.relative_to(layout.root)),
            "size": layout.bench_raw.stat().st_size, **summary,
            "split_rule": "last 1/11 of frames is test: test_start = int(n_frames * 10 / 11)",
            "test_start_frame": test_start, "test_start_seconds": test_start / TARGET_FPS, "parts": {}}
    for name, (a, b) in parts.items():
        dst = layout.bench_part(name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.stem + ".part.mp4")
        subprocess.run(cut_command(args.ffmpeg, layout.bench_raw, tmp, a, b, TARGET_FPS), check=True)
        part = summarize_probe(run_probe(args.ffprobe, tmp))
        if part["nb_frames"] != b - a:
            raise ValueError(f"{dst.name}: {part['nb_frames']} frames, expected {b - a}")
        problems = check_constant_fps(part, TARGET_FPS)
        if problems:
            raise ValueError(f"{dst.name}: {'; '.join(problems)}")
        same = frames_md5(args.ffmpeg, tmp) == frames_md5(args.ffmpeg, layout.bench_raw, a, b)
        if not same:
            raise ValueError(f"{dst.name}: decoded frames differ from source frames {a}-{b - 1}")
        os.replace(tmp, dst)
        clip["parts"][name] = {"path": str(dst.relative_to(layout.root)), "frames": [a, b - 1],
                               "seconds": [a / TARGET_FPS, b / TARGET_FPS], "size": dst.stat().st_size,
                               "frames_identical_to_source": same, **part}
        logger.info("%s: frames %d-%d, %.2f-%.2f s", dst.name, a, b - 1, a / TARGET_FPS, b / TARGET_FPS)
    update_manifest(layout, {"benchmark_clip": clip})


# ---------------------------------------------------------------------------
# Transcription and source matching
# ---------------------------------------------------------------------------


def cmd_transcribe(args: argparse.Namespace) -> None:
    import torch
    from transformers import pipeline

    audio = decode_audio(args.ffmpeg, args.input, WHISPER_SAMPLE_RATE)
    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if device == 0 else torch.float32
    t0 = time.time()
    asr = pipeline("automatic-speech-recognition", model=args.model, device=device, dtype=dtype)
    result = asr({"raw": audio, "sampling_rate": WHISPER_SAMPLE_RATE}, chunk_length_s=30, batch_size=8,
                 return_timestamps=True, generate_kwargs={"language": "en", "task": "transcribe"})
    out = {"input": str(args.input), "model": args.model, "seconds_audio": round(len(audio) / WHISPER_SAMPLE_RATE, 2),
           "transcribe_seconds": round(time.time() - t0, 1), "text": result["text"].strip(),
           "chunks": [{"timestamp": list(c["timestamp"]), "text": c["text"]} for c in result.get("chunks", [])]}
    write_json(Path(args.out), out)
    logger.info("Transcript (%d words) -> %s", len(out["text"].split()), args.out)


def words(text: str) -> list[str]:
    """Lower-case words with punctuation removed; digits kept as written."""
    text = text.lower().replace("’", "'").replace("'", "")
    return re.findall(r"[a-z0-9]+", text)


def ngrams(tokens: list[str], n: int = MATCH_NGRAM) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def rank_sources(query: str, documents: dict[str, str], n: int = MATCH_NGRAM) -> list[tuple[str, float]]:
    """(key, coverage) for every document, best first. Coverage is the fraction of the query's
    word n-grams that occur in the document."""
    q = ngrams(words(query), n)
    if not q:
        raise ValueError("The query transcript has no words")
    scores = [(key, len(q & ngrams(words(doc), n)) / len(q)) for key, doc in documents.items()]
    return sorted(scores, key=lambda kv: kv[1], reverse=True)


def judge_match(ranking: list[tuple[str, float]]) -> dict:
    best_key, best = ranking[0]
    runner = ranking[1][1] if len(ranking) > 1 else 0.0
    identified = best >= MATCH_MIN_COVERAGE and best >= MATCH_MIN_MARGIN * max(runner, 1e-9)
    sources = [k for k, c in ranking if c >= MATCH_SOURCE_COVERAGE]
    return {"identified": identified, "best": best_key, "best_coverage": round(best, 4),
            "runner_up_coverage": round(runner, 4), "sources": sources}


def align_audio(clip, source, rate: int) -> dict:
    """Offset of *clip* inside *source* (both mono float arrays at *rate*).

    A coarse offset comes from FFT cross-correlation of 100 Hz amplitude envelopes; it is
    refined to one sample by correlating the waveforms within one envelope step around it.
    Returns the offset (seconds; positive when the clip starts after the source's start),
    the overlap, and the Pearson correlation of the overlapping envelopes and waveforms.
    """
    import numpy as np

    hop = rate // 100

    def envelope(x):
        n = len(x) // hop
        e = np.abs(x[: n * hop]).reshape(n, hop).mean(axis=1)
        return (e - e.mean()) / (e.std() + 1e-9)

    a, b = envelope(clip), envelope(source)
    size = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    corr = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)
    lag = int(np.argmax(corr))
    if lag > size // 2:
        lag -= size
    coarse = lag * hop

    def overlap(offset):
        start_src, start_clip = max(offset, 0), max(-offset, 0)
        n = min(len(source) - start_src, len(clip) - start_clip)
        return start_clip, start_src, n

    def pearson(x, y):
        x, y = x - x.mean(), y - y.mean()
        return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

    best_offset, best_r = coarse, -2.0
    for offset in range(coarse - hop, coarse + hop + 1):
        start_clip, start_src, n = overlap(offset)
        n = min(n, 20 * rate)
        if n <= rate:
            continue
        r = pearson(clip[start_clip:start_clip + n], source[start_src:start_src + n])
        if r > best_r:
            best_offset, best_r = offset, r
    start_clip, start_src, n = overlap(best_offset)
    if n <= rate:
        return {"offset_seconds": round(best_offset / rate, 4), "overlap_seconds": round(max(n, 0) / rate, 2),
                "envelope_correlation": None, "waveform_correlation": None}
    x, y = clip[start_clip:start_clip + n], source[start_src:start_src + n]
    ea, eb = envelope(x), envelope(y)
    return {"offset_seconds": round(best_offset / rate, 4), "overlap_seconds": round(n / rate, 2),
            "envelope_correlation": round(pearson(ea, eb), 4), "waveform_correlation": round(pearson(x, y), 4)}


def cmd_match(args: argparse.Namespace) -> None:
    layout = Layout(Path(args.root))
    transcript = read_json(Path(args.transcript))
    meta: dict[str, dict] = {}
    documents: dict[str, str] = {}
    for e in load_index(layout):
        meta[e["key"]] = {"kind": "weekly_address", "address_id": e["address_id"], "date": e["date"],
                          "title": e["title"], "page_url": e["page_url"], "mp4_url": e["mp4_url"]}
        documents[e["key"]] = (layout.text_dir / f"{e['key']}.txt").read_text(encoding="utf-8")
    for url in args.candidate_page or []:
        key = page_key(url)
        body = _cached_get(url, layout.pages_dir / f"{key}.html")
        page = parse_address_page(url, body)
        meta[key] = {"kind": "other_page", "address_id": None, "date": page.date, "title": page.title,
                     "page_url": url, "mp4_url": page.mp4_url}
        documents[key] = page_text(body)

    ranking = rank_sources(transcript["text"], documents)
    verdict = judge_match(ranking)
    coverage = dict(ranking)

    def described(key):
        return {**meta[key], "coverage": round(coverage[key], 4)}

    best_weekly = next((k for k, _ in ranking if meta[k]["kind"] == "weekly_address"), None)
    result = {
        "method": f"word {MATCH_NGRAM}-gram coverage of the clip's Whisper transcript ({transcript['model']}) "
                  f"against the text of {len(documents)} archive pages "
                  f"({len(documents) - len(args.candidate_page or [])} weekly addresses)",
        "rule": f"identified when the best coverage >= {MATCH_MIN_COVERAGE} and >= {MATCH_MIN_MARGIN}x the "
                f"runner-up; every page with coverage >= {MATCH_SOURCE_COVERAGE} counts as a source",
        "matched_at": utc_now(),
        "identified": verdict["identified"],
        "best": described(verdict["best"]),
        "runner_up_coverage": verdict["runner_up_coverage"],
        "sources": [described(k) for k in verdict["sources"]],
        "best_weekly_address": described(best_weekly) if best_weekly else None,
        "top": [described(k) for k, _ in ranking[:args.top]],
    }
    for line in result["top"]:
        logger.info("%.3f  %s  %s  %s", line["coverage"], line["date"], line["address_id"] or line["kind"],
                    line["title"])

    source_file = None
    if args.source_mp4:
        source_file = layout.root / "benchmark" / "source" / args.source_mp4.rsplit("/", 1)[-1]
        download(args.source_mp4, source_file)
    elif verdict["identified"] and meta[verdict["best"]]["address_id"]:
        source_file = layout.raw_dir / f"{meta[verdict['best']]['address_id']}.mp4"
    if args.ffmpeg and source_file is not None:
        if source_file.exists():
            clip_audio = decode_audio(args.ffmpeg, layout.bench_raw, ALIGN_RATE)
            src_audio = decode_audio(args.ffmpeg, source_file, ALIGN_RATE)
            result["audio_alignment"] = {
                "source_file": str(source_file.relative_to(layout.root)), "source_url": args.source_mp4,
                "rate": ALIGN_RATE, "clip_seconds": round(len(clip_audio) / ALIGN_RATE, 3),
                "source_seconds": round(len(src_audio) / ALIGN_RATE, 3),
                **align_audio(clip_audio, src_audio, ALIGN_RATE)}
            logger.info("Audio alignment: %s", result["audio_alignment"])
        else:
            result["audio_alignment"] = {"skipped": f"{source_file.relative_to(layout.root)} not downloaded"}
    update_manifest(layout, {"benchmark_source": result})
    logger.info("Identified: %s; best %s (%s), coverage %.3f, runner-up %.3f", verdict["identified"],
                result["best"]["title"], result["best"]["date"], verdict["best_coverage"],
                verdict["runner_up_coverage"])


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------


def holdout_split(ids: list[str], fraction: float, seed: int, excluded: list[str]) -> dict:
    """Hold out round(fraction * n) whole addresses, chosen by a seeded shuffle of the sorted
    ids; *excluded* ids (the benchmark clip's sources) are in neither list."""
    pool = sorted(set(ids) - set(excluded))
    rng = random.Random(seed)
    shuffled = pool[:]
    rng.shuffle(shuffled)
    n_hold = round(fraction * len(pool))
    holdout = sorted(shuffled[:n_hold])
    return {"seed": seed, "holdout_fraction": fraction, "train": sorted(shuffled[n_hold:]), "holdout": holdout,
            "excluded_benchmark_sources": sorted(set(excluded) & set(ids))}


def cmd_split(args: argparse.Namespace) -> None:
    layout = Layout(Path(args.root))
    manifest = load_manifest(layout)
    match = manifest.get("benchmark_source")
    if match is None:
        raise ValueError("The benchmark clip's source is not matched yet; run the match subcommand first")
    # Only weekly addresses can leak into training; a source that is another archive page
    # (address_id None) is not in the address pool.
    excluded = [src["address_id"] for src in match["sources"] if src["address_id"]] if match["identified"] else []
    if not match["identified"] and not args.allow_unidentified_source:
        raise ValueError("The clip's source address was not identified; pass --allow-unidentified-source "
                         "to split anyway (test frames may then leak into training)")
    fps25 = manifest.get("fps25", {})
    ids = [r["address_id"] for r in manifest.get("addresses", [])
           if r.get("status") == "ok" and fps25.get(r["address_id"], {}).get("status") == "ok"]
    split = holdout_split(ids, args.fraction, args.seed, excluded)
    split["unit"] = "whole addresses with a verified 25 fps copy"
    split["created_at"] = utc_now()
    update_manifest(layout, {"split": split})
    logger.info("Split: %d train, %d hold-out, %d excluded", len(split["train"]), len(split["holdout"]),
                len(split["excluded_benchmark_sources"]))


# ---------------------------------------------------------------------------
# Test clips from held-out addresses
# ---------------------------------------------------------------------------

# A test clip from a held-out address is named after the address's date: obama_addr_YYYYMMDD
TEST_CLIP_PREFIX = "obama_addr_"
_CLIP_NAME = re.compile(r"[A-Za-z0-9_.-]+")


def _held_out(manifest: dict) -> list[str]:
    split = manifest.get("split")
    if split is None:
        raise ValueError("The manifest has no split; run the split subcommand first")
    return split["holdout"]


def _verified_copy(manifest: dict, address_id: str) -> dict:
    copy = manifest.get("fps25", {}).get(address_id)
    if not copy or copy.get("status") != "ok":
        raise FileNotFoundError(f"{address_id} has no verified {TARGET_FPS:g} fps copy. Run: python -m "
                                f"flash_lips.scripts.tools.obama_dataset encode --ids {address_id} ...")
    return copy


def screen_targets(layout: Layout, manifest: dict, ids: list[str] | None,
                   videos: list[str] | None) -> list[tuple[str, Path, dict]]:
    """(name, video, record fields) of each video to screen: the 25 fps copies of the given
    address ids (by default the split's held-out addresses), then any other *videos*, named
    by file stem."""
    holdout = set(_held_out(manifest))
    addresses = {r["address_id"]: r for r in manifest.get("addresses", [])}
    targets = []
    for address_id in ids or sorted(holdout):
        copy = _verified_copy(manifest, address_id)
        address = addresses[address_id]
        raw = address.get("raw", {})
        targets.append((address_id, layout.root / copy["path"], {
            "address_id": address_id, "date": address.get("date"), "title": address.get("title"),
            "held_out": address_id in holdout,
            "source": {"width": raw.get("width"), "height": raw.get("height"), "fps": raw.get("fps")},
        }))
    for video in videos or []:
        targets.append((Path(video).stem, Path(video), {}))
    names = [name for name, _, _ in targets]
    if len(set(names)) != len(names):
        raise ValueError(f"Two videos to screen share a name: {sorted(n for n in names if names.count(n) > 1)}")
    return targets


def cmd_screen(args: argparse.Namespace) -> None:
    """Screen each video for a test clip into --out-dir: per video a record, its frame
    differences and a contact sheet; then the table of all (screen.csv, screen.json).
    A video whose record exists is not screened again unless --fresh."""
    from flash_lips.scripts.tools import video_screen

    layout = Layout(Path(args.root))
    targets = screen_targets(layout, load_manifest(layout), args.ids, args.videos)
    overrides = {"sample_seconds": args.sample_seconds, "cut": args.cut_threshold,
                 "gradual": args.gradual_threshold, "max_yaw": args.max_yaw, "max_pitch": args.max_pitch,
                 "min_eye_px": args.min_eye_px}
    settings = video_screen.ScreenSettings(**{k: v for k, v in overrides.items() if v is not None})
    out_dir = Path(args.out_dir)
    reader = None
    records = []
    t0 = time.time()
    for n, (name, video, fields) in enumerate(targets, 1):
        done = out_dir / f"{name}.json"
        if done.exists() and not args.fresh:
            records.append(read_json(done))
            continue
        if reader is None:
            reader = video_screen.InsightFaceReader(settings)
        started = time.time()
        record = video_screen.screen_video(video, reader, out_dir, name, settings, fields)
        records.append(record)
        longest = record["longest"]
        logger.info("%d/%d %s: %.0f s of video, %d shots, longest clean stretch %.0f s; %.0f s", n, len(targets),
                    name, record["seconds"], len(record["shots"]), longest["seconds"] if longest else 0.0,
                    time.time() - started)
    csv_path, _ = video_screen.write_table(records, out_dir)
    logger.info("Screened %d videos in %.0f s; table: %s", len(records), time.time() - t0, csv_path)


def identity_executor(workers: int) -> Executor:
    """The executor of the identity pass: one thread of this process for one worker, else
    `workers` spawned processes (CUDA does not survive a fork). Each worker builds its own
    InsightFace embedder (video_identity.init_worker)."""
    from flash_lips.scripts.tools import video_identity

    if workers < 1:
        raise ValueError(f"--workers must be at least 1, got {workers}")
    if workers == 1:
        return ThreadPoolExecutor(1, initializer=video_identity.init_worker)
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=video_identity.init_worker)


def cmd_identity(args: argparse.Namespace) -> None:
    """Check whose face each clean stretch of the screen shows (video_identity.py), into
    --out-dir: the reference (reference.json), per video its identity record, then the table
    of all (identity.csv, identity.json). The videos are resolved as the screen resolves
    them; each one's screen record is <--screen-dir>/<name>.json. A video whose identity
    record exists is not read again, and an existing reference is reused, unless --fresh."""
    from flash_lips.scripts.tools import video_identity

    layout = Layout(Path(args.root))
    targets = screen_targets(layout, load_manifest(layout), args.ids, args.videos)
    screen_dir, out_dir = Path(args.screen_dir), Path(args.out_dir)
    every = args.every if args.every is not None else video_identity.REFERENCE_EVERY
    min_similarity = args.min_similarity if args.min_similarity is not None else video_identity.MIN_SIMILARITY
    missing = [name for name, _, _ in targets if not (screen_dir / f"{name}.json").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} video(s) have no screen record in {screen_dir} (e.g. {missing[:5]}). "
                                "Run: python -m flash_lips.scripts.tools.obama_dataset screen --ids "
                                f"{' '.join(missing[:5])} ...")
    reference_video = Path(args.reference) if args.reference else layout.bench_part("train")
    if not reference_video.is_file():
        raise FileNotFoundError(f"Reference video not found: {reference_video}. Give --reference, or run: "
                                f"python -m flash_lips.scripts.tools.obama_dataset clip --root {layout.root} ...")
    out_dir.mkdir(parents=True, exist_ok=True)
    reference_file = out_dir / video_identity.REFERENCE_FILE
    todo = [(name, video) for name, video, _ in targets
            if args.fresh or not video_identity.identity_path(out_dir, name).exists()]
    todo_names = {name for name, _ in todo}
    done = [name for name, _, _ in targets if name not in todo_names]
    t0 = time.time()
    pool = None
    try:
        if reference_file.exists() and not args.fresh:
            reference = video_identity.read_reference(reference_file)
            if (reference.source, reference.every) != (str(reference_video), every):
                raise ValueError(f"{reference_file} is every {reference.every}th frame of {reference.source}, not every "
                                 f"{every}th of {reference_video}: pass --fresh, or another --out-dir")
        else:
            pool = identity_executor(args.workers)
            reference = pool.submit(video_identity.worker_reference, str(reference_video), every).result()
            video_identity.write_reference(reference_file, reference)
            logger.info("Reference: %d frames of %s (%d without a face), %s", len(reference.frames), reference_video,
                        len(reference.frames_without_face), reference.model)
        records, failed = {}, {}
        for name in done:
            records[name] = video_identity.read_identity(out_dir, name)
            if records[name]["reference"] != reference.describe():
                raise ValueError(f"{video_identity.identity_path(out_dir, name)} was made with another reference "
                                 f"({records[name]['reference']}): pass --fresh")
        if todo:
            pool = pool or identity_executor(args.workers)
            futures = {pool.submit(video_identity.worker_identify, name, str(video), str(screen_dir / f"{name}.json"),
                                   reference, str(out_dir)): name for name, video in todo}
            for n, future in enumerate(as_completed(futures), 1):
                name = futures[future]
                try:
                    records[name] = record = future.result()
                except Exception as exc:  # each video's error is logged; the pass fails once all are done
                    failed[name] = f"{type(exc).__name__}: {exc}"
                    logger.error("%d/%d %s: %s", n, len(todo), name, failed[name])
                    continue
                lowest = min((s["median"] for s in record["stretches"]), default=None)
                logger.info("%d/%d %s: %d clean stretches, lowest median %s; %.0f s in all", n, len(todo), name,
                            len(record["stretches"]), "-" if lowest is None else f"{lowest:.3f}", time.time() - t0)
    finally:
        if pool is not None:  # on an error, the videos not yet started are not read
            pool.shutdown(cancel_futures=True)
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(todo)} videos failed, no table written: "
                           + "; ".join(f"{name}: {error}" for name, error in sorted(failed.items())))
    csv_path, _ = video_identity.write_identity_table([records[name] for name, _, _ in targets], out_dir,
                                                      min_similarity)
    below = sum(bool(video_identity.low_stretches(r, min_similarity)) for r in records.values())
    logger.info("Identity of %d videos in %.0f s, %d with a stretch below %.2f; table: %s", len(records),
                time.time() - t0, below, min_similarity, csv_path)


def default_clip_name(address: dict) -> str:
    """obama_addr_YYYYMMDD, from the address's date."""
    if not address.get("date"):
        raise ValueError(f"{address['address_id']} has no date; give the clip a --name")
    return TEST_CLIP_PREFIX + address["date"].replace("-", "")


def cmd_cut(args: argparse.Namespace) -> None:
    """Cut frames [start, end) of a held-out address's 25 fps copy as a test clip, losslessly
    (cut_command), with its audio alone beside it (audio_copy_command); check both against
    the copy; record the clip under ``test_clips`` in the manifest."""
    layout = Layout(Path(args.root))
    manifest = load_manifest(layout)
    if args.id not in _held_out(manifest):
        raise ValueError(f"{args.id} is not a held-out address of the split: a test clip must come from an "
                         "address no model trains on")
    copy = _verified_copy(manifest, args.id)
    n_frames = copy.get("nb_frames")
    if not n_frames:
        raise ValueError(f"The manifest records no frame count for {copy['path']}")
    a, b = args.start_frame, args.end_frame
    if not 0 <= a < b <= n_frames:
        raise ValueError(f"Frames [{a}, {b}) are not within the {n_frames} frames of {copy['path']}")
    address = next(r for r in manifest["addresses"] if r["address_id"] == args.id)
    name = args.name or default_clip_name(address)
    if not _CLIP_NAME.fullmatch(name):
        raise ValueError(f"A clip name is letters, digits, '.', '_' and '-' only, got {name!r}")

    src, dst, audio = layout.root / copy["path"], layout.test_clip(name), layout.test_clip_audio(name)
    previous = manifest.get("test_clips", {}).get(name)
    if dst.exists() or audio.exists():
        if previous and previous["address_id"] == args.id and previous["frames"] == [a, b - 1] \
                and dst.exists() and audio.exists():
            logger.info("%s is already cut: %s", name, dst)
            return
        raise FileExistsError(f"{dst} or {audio} exists, and the manifest does not record it as frames "
                              f"[{a}, {b}) of {args.id}: delete it or choose another --name")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp, tmp_audio = dst.with_name(name + ".part.mp4"), audio.with_name(name + ".part.m4a")
    started = time.time()
    subprocess.run(cut_command(args.ffmpeg, src, tmp, a, b, TARGET_FPS), check=True)
    summary = summarize_probe(run_probe(args.ffprobe, tmp))
    if summary["nb_frames"] != b - a:
        raise ValueError(f"{tmp.name}: {summary['nb_frames']} frames, expected {b - a}")
    problems = check_constant_fps(summary, TARGET_FPS)
    if problems:
        raise ValueError(f"{tmp.name}: {'; '.join(problems)}")
    if frames_md5(args.ffmpeg, tmp) != frames_md5(args.ffmpeg, src, a, b):
        raise ValueError(f"{tmp.name}: decoded frames differ from frames {a}-{b - 1} of {src}")
    subprocess.run(audio_copy_command(args.ffmpeg, tmp, tmp_audio), check=True)
    if audio_md5(args.ffmpeg, tmp_audio) != audio_md5(args.ffmpeg, tmp):
        raise ValueError(f"{tmp_audio.name}: its decoded audio differs from {tmp.name}'s")
    os.replace(tmp, dst)
    os.replace(tmp_audio, audio)

    record = {
        **summary,
        "address_id": args.id, "date": address.get("date"), "title": address.get("title"),
        "source": copy["path"], "frames": [a, b - 1], "seconds": [a / TARGET_FPS, b / TARGET_FPS],
        "path": dst.relative_to(layout.root).as_posix(), "audio_path": audio.relative_to(layout.root).as_posix(),
        "size": dst.stat().st_size, "frames_identical_to_source": True, "audio_identical_to_clip": True,
        "cut_seconds": round(time.time() - started, 1), "cut_at": utc_now(),
    }
    set_manifest_entry(layout, "test_clips", name, record)
    logger.info("%s: frames %d-%d of %s, %.2f-%.2f s, %s", name, a, b - 1, args.id, a / TARGET_FPS,
                b / TARGET_FPS, dst)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, func, help_text):
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(func=func)
        p.add_argument("--root", required=True, help="Dataset root, e.g. {data}/obama on a host")
        return p

    p = add("index", cmd_index, "crawl the archive's address pages")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-listing-pages", type=int, default=200)

    p = add("download", cmd_download, "download and probe the archive MP4s")
    p.add_argument("--ffprobe", required=True)
    p.add_argument("--ffmpeg", help="needed with --ytdlp (to merge streams)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--ids", nargs="+", help="only these address ids (MP4 stems)")
    p.add_argument("--ytdlp", help="yt-dlp binary: try YouTube for listed addresses the archive lacks")
    p.add_argument("--youtube-stop-after-failures", type=int, default=5,
                   help="stop trying YouTube after this many failures without one success (0: never)")

    p = add("encode", cmd_encode, "re-encode downloaded MP4s to constant 25 fps")
    p.add_argument("--ffmpeg", required=True)
    p.add_argument("--ffprobe", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threads", type=int, default=6, help="x264 threads per file")
    p.add_argument("--preset", default="fast")
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--ids", nargs="+", help="only these address ids")
    p.add_argument("--wait-for", help="keep encoding new downloads until this file exists "
                                      "(e.g. the download job's exit_code)")

    p = add("clip", cmd_clip, "download and cut the AD-NeRF benchmark clip")
    p.add_argument("--ffmpeg", required=True)
    p.add_argument("--ffprobe", required=True)

    p = sub.add_parser("transcribe", help="transcribe a video's speech with Whisper")
    p.set_defaults(func=cmd_transcribe)
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ffmpeg", required=True)
    p.add_argument("--model", default="openai/whisper-large-v3-turbo")

    p = add("match", cmd_match, "find the benchmark clip's source address")
    p.add_argument("--transcript", required=True)
    p.add_argument("--candidate-page", action="append",
                   help="another archive page whose text is a candidate source (repeatable)")
    p.add_argument("--source-mp4", help="MP4 URL of the matched source, downloaded for the audio alignment; "
                                        "without it a matched weekly address's downloaded MP4 is used")
    p.add_argument("--ffmpeg", help="confirm the match by aligning the clip's audio with the source's")
    p.add_argument("--top", type=int, default=10)

    p = add("split", cmd_split, "hold out whole addresses")
    p.add_argument("--fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-unidentified-source", action="store_true")

    p = add("screen", cmd_screen, "find each held-out address's shots, faces and longest clean stretch")
    p.add_argument("--out-dir", required=True, help="records, frame differences, contact sheets and the table go here")
    p.add_argument("--ids", nargs="+", help="these address ids (default: the split's held-out addresses)")
    p.add_argument("--videos", nargs="+", help="other 25 fps videos to screen too, named by file stem "
                                               "(e.g. the selection clip, for comparison)")
    p.add_argument("--fresh", action="store_true", help="screen again the videos that already have a record")
    settings = "(default: video_screen.ScreenSettings)"
    p.add_argument("--sample-seconds", type=float, help=f"seconds between face samples {settings}")
    p.add_argument("--cut-threshold", type=float, help=f"frame-to-frame grey difference of a hard cut {settings}")
    p.add_argument("--gradual-threshold", type=float, help=f"grey difference of a fade or dissolve {settings}")
    p.add_argument("--max-yaw", type=float, help=f"largest |yaw| of a frontal face, degrees {settings}")
    p.add_argument("--max-pitch", type=float, help=f"largest |pitch| of a frontal face, degrees {settings}")
    p.add_argument("--min-eye-px", type=float, help=f"smallest outer-eye-corner distance, px {settings}")

    p = add("identity", cmd_identity, "compare each screened clean stretch's faces with the speaker's")
    p.add_argument("--screen-dir", required=True, help="the screen's records, one <name>.json per video")
    p.add_argument("--out-dir", required=True, help="the reference, the identity records and the table go here")
    p.add_argument("--reference", help="a video of the speaker alone, at 25 fps "
                                       "(default: the benchmark clip's training part, benchmark/25fps/Obama_train.mp4)")
    p.add_argument("--ids", nargs="+", help="these address ids (default: the split's held-out addresses)")
    p.add_argument("--videos", nargs="+", help="other screened 25 fps videos, named by file stem")
    p.add_argument("--every", type=int, help="the reference's faces from every Nth frame "
                                             "(default: video_identity.REFERENCE_EVERY, one a second)")
    p.add_argument("--workers", type=int, default=1,
                   help="videos read at once, each in its own process with its own InsightFace models")
    p.add_argument("--min-similarity", type=float, help="the table's threshold on a stretch's median similarity "
                                                        "(default: video_identity.MIN_SIMILARITY)")
    p.add_argument("--fresh", action="store_true",
                   help="compute the reference and every video's record again, even those that exist")

    p = add("cut", cmd_cut, "cut a held-out address's stretch as a test clip")
    p.add_argument("--id", required=True, help="the held-out address")
    p.add_argument("--start-frame", type=int, required=True, help="first frame of its 25 fps copy")
    p.add_argument("--end-frame", type=int, required=True, help="frame after the last (exclusive)")
    p.add_argument("--name", help=f"the clip's name (default: {TEST_CLIP_PREFIX}<the address's date as YYYYMMDD>)")
    p.add_argument("--ffmpeg", required=True)
    p.add_argument("--ffprobe", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)
    started = time.time()
    logger.info("obama_dataset %s: start", args.command)
    args.func(args)
    logger.info("obama_dataset %s: done in %.0f s", args.command, time.time() - started)


if __name__ == "__main__":
    main()
