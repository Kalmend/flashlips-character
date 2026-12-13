"""
DA-04: does FAN repeat itself between processes, and at what speed, with cuDNN's benchmark
mode on and off.

`face_alignment` turns `torch.backends.cudnn.benchmark` on when it loads, and again before
every face detection (its S3FD's `batch_detect`), so cuDNN times its convolution algorithms
in each process and may pick different ones, which round differently: FAN's landmarks then
differ between processes, while within one process they repeat exactly. With the mode off,
cuDNN picks by its heuristics alone; with `torch.backends.cudnn.deterministic` as well, only
algorithms that repeat themselves.

The modes, set just before every call of FAN's networks (HeldFlags), since setting them once
does not hold:

    on              benchmark on, as face_alignment leaves it
    off             benchmark off
    deterministic   benchmark off and deterministic algorithms

Each run is a fresh process that loads FAN, holds a mode, reads every frame of a clip (the
face boxes, then the landmarks in them) and saves the landmarks, its timings and the flags
each network's calls ran with. The runs alternate between the modes, `--repeats` of each. The
report refuses a run whose calls ran with other flags than its mode's, and compares:

    within a mode    each later run against the mode's first: does a new process repeat it
    between modes   each other mode's first run against the first with the mode on: how far
                    changing the mode moves the readings already made
    speed           seconds for the boxes and for the landmarks, per run

Each comparison gives the face boxes' and the landmarks' largest and mean difference in
pixels, and the mouth opening's (metrics.mouth_opening) largest difference, absolute and
relative to the clip's opening range.

    python -m flash_lips.scripts.evaluation.fan_repeat --clip data/characters/obama_bench_test \\
        --audio Obama_test.mp4 --out-dir fan_repeat
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

logger = logging.getLogger(__name__)

# mode: (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
MODES = {"on": (True, False), "off": (False, False), "deterministic": (False, True)}


class HeldFlags:
    """A network called with cuDNN's benchmark and deterministic flags set just before each
    call; `seen` holds the flags the calls ran with, as (benchmark, deterministic)."""

    def __init__(self, net, benchmark: bool, deterministic: bool):
        self.net, self.benchmark, self.deterministic = net, benchmark, deterministic
        self.seen = set()

    def __call__(self, *args, **kwargs):
        torch.backends.cudnn.benchmark = self.benchmark
        torch.backends.cudnn.deterministic = self.deterministic
        self.seen.add((bool(torch.backends.cudnn.benchmark), bool(torch.backends.cudnn.deterministic)))
        return self.net(*args, **kwargs)


def read_once(clip_dir: Path, audio: Path, mode: str, out: Path) -> None:
    """One run: FAN on every frame of the clip with its networks held at the mode's cuDNN
    flags; saves faces, landmarks, the timings and the flags each network ran with to `out`
    (.npz)."""
    from .clip import load_clip
    from .landmarks import FanLandmarks

    clip = load_clip(clip_dir, audio)
    fan = FanLandmarks()
    detector = HeldFlags(fan.model.face_detector.face_detector, *MODES[mode])
    fitter = HeldFlags(fan.model.face_alignment_net, *MODES[mode])
    fan.model.face_detector.face_detector = detector
    fan.model.face_alignment_net = fitter
    torch.cuda.synchronize()
    start = time.perf_counter()
    faces = fan.faces(clip.frames)
    torch.cuda.synchronize()
    faces_s = time.perf_counter() - start
    start = time.perf_counter()
    landmarks = fan(clip.frames, faces)
    torch.cuda.synchronize()
    landmarks_s = time.perf_counter() - start
    np.savez(out, faces=faces, landmarks=landmarks, faces_s=faces_s, landmarks_s=landmarks_s,
             detector_flags=np.array(sorted(detector.seen)), fitter_flags=np.array(sorted(fitter.seen)))


def check_flags(run: Dict[str, np.ndarray], mode: str, name: str) -> None:
    """Raises ValueError if a network of the run ran with other cuDNN flags than the mode's,
    or never ran."""
    for net in ("detector", "fitter"):
        seen = {tuple(bool(v) for v in row) for row in run[f"{net}_flags"]}
        if seen != {MODES[mode]}:
            raise ValueError(f"{name}: FAN's {net} ran with cuDNN flags (benchmark, deterministic) "
                             f"{sorted(seen)}, not the mode {mode!r}'s {MODES[mode]}")


def difference(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray], opening_range: float) -> Dict[str, float]:
    """How far run b's readings are from run a's."""
    from .metrics import mouth_opening

    boxes = np.abs(a["faces"][:, :4] - b["faces"][:, :4])
    points = np.abs(a["landmarks"] - b["landmarks"])
    opening = np.abs(mouth_opening(a["landmarks"]) - mouth_opening(b["landmarks"]))
    return {
        "boxes_px_max": float(boxes.max()),
        "boxes_px_mean": float(boxes.mean()),
        "landmarks_px_max": float(points.max()),
        "landmarks_px_mean": float(points.mean()),
        "frames_differing": int((points.reshape(len(points), -1).max(1) > 0).sum()),
        "opening_max": float(opening.max()),
        "opening_max_over_range": float(opening.max() / opening_range),
    }


def main(argv: List[str] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", type=Path, required=True, help="the prepared clip's directory")
    ap.add_argument("--audio", type=Path, required=True, help="the video or audio the clip was prepared from")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=2, help="runs of each mode (default 2)")
    ap.add_argument("--once", choices=list(MODES), help=argparse.SUPPRESS)
    ap.add_argument("--save", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.once:
        read_once(args.clip, args.audio, args.once, args.save)
        return
    if args.repeats < 2:
        raise ValueError(f"--repeats {args.repeats}: a mode needs two runs to compare")
    if not torch.cuda.is_available():
        raise RuntimeError("cuDNN's benchmark mode is a GPU setting: run this where CUDA is available")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs: Dict[str, List[Dict[str, np.ndarray]]] = {m: [] for m in MODES}
    for i in range(args.repeats):
        for mode in MODES:
            save = args.out_dir / f"{mode}_{i}.npz"
            logger.info("RUN %s %d", mode, i)
            subprocess.run([sys.executable, "-m", __spec__.name, "--clip", str(args.clip), "--audio",
                            str(args.audio), "--out-dir", str(args.out_dir), "--once", mode, "--save",
                            str(save)], check=True)
            with np.load(save) as z:
                run = {k: z[k] for k in z.files}
            check_flags(run, mode, save.name)
            runs[mode].append(run)

    from .metrics import mouth_opening

    first = runs["on"][0]
    opening = mouth_opening(first["landmarks"])
    opening_range = float(opening.max() - opening.min())
    report = {
        "clip": str(args.clip), "frames": int(len(first["landmarks"])), "repeats": args.repeats,
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "cudnn": torch.backends.cudnn.version(), "opening_range": opening_range,
        "speed_s": {m: [{"faces": float(r["faces_s"]), "landmarks": float(r["landmarks_s"])} for r in runs[m]]
                    for m in MODES},
        "within_mode": {m: [difference(runs[m][0], r, opening_range) for r in runs[m][1:]] for m in MODES},
        "flags": {m: {"benchmark": MODES[m][0], "deterministic": MODES[m][1]} for m in MODES},
        "between_modes": {m: difference(runs["on"][0], runs[m][0], opening_range) for m in MODES if m != "on"},
    }
    (args.out_dir / "fan_repeat.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Wrote %s", args.out_dir / "fan_repeat.json")


if __name__ == "__main__":
    main()
