"""
Each video's audio-video offset, measured as prepare_character measures it
(CharacterDataPipeline.measure_av_offset, av_offset.py), before any preparation: one JSON
record per video (av_offset.offset_record), for prepare_character --av-offsets-dir.

Measuring first lists every video whose offset cannot be trusted, so a long preparation
does not stop at the first of them, and the preparation reuses the measurements instead
of repeating them. Videos already recorded in --out-dir are skipped, so an interrupted
pass continues where it stopped. A record is written whole or not at all.

Usage:
    python -m flash_lips.scripts.preprocessing.measure_av_offsets --video-list videos.txt --out-dir offsets --workers 4
    python -m flash_lips.scripts.preprocessing.measure_av_offsets --videos a.mp4 b.mp4 --out-dir offsets

The workers are processes, each measuring every n-th video of the list on the same GPU.
At the end it prints and writes summary.json: the videos measured, the offsets found and
the untrusted videos with the reason.
"""

import argparse
import json
import logging
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List

from .av_offset import AvOffsetUntrusted, offset_record

logger = logging.getLogger(__name__)
SUMMARY_FILE = "summary.json"


def record_path(out_dir: Path, video: str) -> Path:
    return Path(out_dir) / f"{Path(video).stem}.json"


def measure_videos(videos: List[str], out_dir: Path, measure) -> None:
    """Measure each video not yet recorded in out_dir with measure(video) -> AvOffset, and
    write its record; an untrusted measurement is recorded with its reason."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for video in videos:
        path = record_path(out_dir, video)
        if path.exists():
            continue
        name = Path(video).name
        try:
            record = offset_record(name, offset=measure(video))
        except AvOffsetUntrusted as e:
            record = offset_record(name, untrusted=str(e))
        partial = path.with_suffix(".json.partial")
        partial.write_text(json.dumps(record))
        partial.replace(path)
        print(f"MEASURED {name} {record.get('offset', 'UNTRUSTED')}", flush=True)


def summarise(videos: List[str], out_dir: Path) -> Dict:
    """The records of these videos in out_dir: which are measured, the offsets found, and
    the untrusted videos with the reason."""
    records = [json.loads(record_path(out_dir, v).read_text()) for v in videos if record_path(out_dir, v).exists()]
    untrusted = {r["video"]: r["untrusted"] for r in records if "untrusted" in r}
    return {
        "videos": len(videos),
        "recorded": len(records),
        "offsets": dict(sorted(Counter(r["offset"] for r in records if "offset" in r).items())),
        "untrusted": untrusted,
    }


def _read_list(args) -> List[str]:
    videos = list(args.videos or [])
    if args.video_list is not None:
        videos += [line.strip() for line in Path(args.video_list).read_text().splitlines() if line.strip()]
    if not videos:
        raise SystemExit("No videos: give --videos or --video-list")
    stems = Counter(Path(v).stem for v in videos)
    twice = [s for s, n in stems.items() if n > 1]
    if twice:
        raise SystemExit(f"Videos share a file name, so their records would collide: {', '.join(twice)}")
    return videos


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", nargs="+", help="Video files")
    parser.add_argument("--video-list", type=Path, help="A text file of video paths, one per line")
    parser.add_argument("--out-dir", type=Path, required=True, help="Where the records go (one <stem>.json per video)")
    parser.add_argument("--workers", type=int, default=1, help="Processes measuring in parallel")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)  # this process's share of the list
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    videos = _read_list(args)

    if args.worker is not None:
        from .character_data_pipeline import CharacterDataPipeline

        # The pipeline only measures here; the directories it creates on construction stay empty
        with tempfile.TemporaryDirectory() as scratch:
            pipeline = CharacterDataPipeline("measure_av_offsets", output_dir=scratch)
            measure_videos(videos[args.worker::args.workers], args.out_dir, pipeline.measure_av_offset)
        return

    list_file = args.out_dir / "videos.txt"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    list_file.write_text("\n".join(videos) + "\n")
    command = [sys.executable, "-m", "flash_lips.scripts.preprocessing.measure_av_offsets",
               "--video-list", str(list_file), "--out-dir", str(args.out_dir), "--workers", str(args.workers)]
    workers = [subprocess.Popen(command + ["--worker", str(k)]) for k in range(args.workers)]
    failed = [k for k, w in enumerate(workers) if w.wait() != 0]

    summary = summarise(videos, args.out_dir)
    (args.out_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2))
    print(f"RECORDED {summary['recorded']} of {summary['videos']}; UNTRUSTED {len(summary['untrusted'])}")
    print(f"OFFSETS {summary['offsets']}")
    for video, reason in summary["untrusted"].items():
        print(f"UNTRUSTED {video}: {reason}")
    if failed:
        raise SystemExit(f"Workers {failed} failed (see their output above); the videos they did not reach are not recorded")


if __name__ == "__main__":
    main()
