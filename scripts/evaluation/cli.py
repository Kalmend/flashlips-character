"""
Command line of the evaluation harness.

    # The editor alone (Stage 1), driven by the held-out frames: self- and cross-driven,
    # every metric, the ground truth's own numbers and the speed
    python -m flash_lips.scripts.evaluation stage1 \\
        --checkpoint-dir checkpoints/obama_bench_train \\
        --clip data/characters/obama_bench_test --references data/characters/obama_bench_train \\
        --out output/evaluation/stage1.json

    # The whole pipeline from audio, self-driven, or cross-driven with --driving-audio: Stage 2's
    # z_lips drive the editor, which edits the clip as the stage1 command does
    python -m flash_lips.scripts.evaluation audio \\
        --checkpoint-dir checkpoints/obama_bench_train --visual-editor visual_editor_ema_epoch029.pt \\
        --audio-pipeline /abs/path/stage2/audio_pipeline_best.pt \\
        --clip data/characters/obama_bench_test --references data/characters/obama_bench_train

    # A finished video of aligned 256-px crops, one per clip frame (another editor's output);
    # cross-driven by the clip half its length later, as the stage1 command drives it
    python -m flash_lips.scripts.evaluation video --video out.mkv \\
        --clip data/characters/obama_bench_test --mode self
    python -m flash_lips.scripts.evaluation video --video stage1_cross.mkv \\
        --clip data/characters/obama_bench_test --mode cross --shifted-driver

    # stage1, audio and video also read the mouth with MediaPipe: its face_landmarker.task
    # comes from --face-landmarker, else MEDIAPIPE_FACE_LANDMARKER_PATH or data/models

    # Sync-C / Sync-D of any talking-face video (the published ground-truth check)
    python -m flash_lips.scripts.evaluation sync --video Obama_test.mp4

    # The clip's crops and audio as a lossless video, the input for other editors
    python -m flash_lips.scripts.evaluation export --clip data/characters/obama_bench_test \\
        --out output/evaluation/obama_bench_test.mkv

    # EX-21: every metric against known changes of the clip, its noise floor and verdicts;
    # then the figures from the run's matrix.json and arrays.npz
    python -m flash_lips.scripts.evaluation validity \\
        --clip output/evaluation/characters/obama_bench_test \\
        --other-speech output/ec2/trainer-1/obama-samples/output/clip/Obama_train.mp4 \\
        --out-dir output/evaluation/ex21
    python -m flash_lips.scripts.evaluation validity-figures --out-dir output/evaluation/ex21 \\
        --figures-dir docs/tickets/experiments/tickets/EX-21-do-the-metrics-measure-what-they-claim

    # 2-4 renders of a clip compared by eye: the windows where they disagree most, the mouth
    # enlarged, their difference amplified (docs/dev/tools/compare-videos.md)
    python -m flash_lips.scripts.evaluation compare --spec spec.json \\
        --out output/evaluation/compare/name.mp4

    # The same spec's renders in stills: the frames where they differ most on the lips, on a
    # page with a large view that flips between the models (docs/dev/tools/compare-videos.md)
    python -m flash_lips.scripts.evaluation browse --spec spec.json \\
        --out output/evaluation/compare/name_frames
"""

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .clip import HeldOutClip, load_clip
from .media import read_audio, read_video, write_video
from .mouth_metrics import LEAK, METRICS, REPORTED
from .score import (MouthTarget, Scorers, clip_reference, ground_truth_report, mouth_target, score_output,
                    score_video_file)

logger = logging.getLogger(__name__)


def _device(name: Optional[str]) -> torch.device:
    return torch.device(name) if name else torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _json_default(value):
    raise TypeError(f"Not JSON serialisable: {type(value)}")


def _finish(report: Dict[str, object], out: Optional[Path]) -> None:
    text = json.dumps(report, indent=2, default=_json_default)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        logger.info(f"Report written to {out}")
    print(text)
    print(summary(report))


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return "inf" if math.isinf(value) else f"{value:.3f}"
    return str(value)


def _table(table) -> str:
    widths = [max(len(r[i]) for r in table) for i in range(len(table[0]))]
    return "\n".join("  ".join(c.rjust(w) for c, w in zip(r, widths)) for r in table)


def _blur_sigma(matched: Dict[str, object]) -> str:
    if matched.get("blur_sigma") is None and "softer_than_sigma" in matched:
        return f"> {matched['softer_than_sigma']:g}"
    return _fmt(matched.get("blur_sigma"))


# The mouth's other readings, one row each: (label, report block, key)
_MOUTH_ROWS = (
    ("FAN spread ratio", "mouth", "opening_std_ratio"),
    ("lips sharpness ratio", "mouth_blur_matched", "sharpness_ratio"),
    ("blur sigma (px)", "mouth_blur_matched", "blur_sigma"),
    ("blur-matched open ratio", "mouth_blur_matched", "opening_ratio"),
    ("blur-matched spread ratio", "mouth_blur_matched", "opening_std_ratio"),
    ("blur-matched open r", "mouth_blur_matched", "opening_corr"),
    ("blur-matched LMD", "mouth_blur_matched", "lmd"),
    ("MediaPipe open ratio", "mouth_mediapipe", "opening_ratio"),
    ("MediaPipe spread ratio", "mouth_mediapipe", "opening_std_ratio"),
    ("MediaPipe open r", "mouth_mediapipe", "opening_corr"),
    ("open r with edited frame", "mouth", "opening_corr_edited"),
    ("MediaPipe r with edited frame", "mouth_mediapipe", "opening_corr_edited"),
)


def summary(report: Dict[str, object]) -> str:
    """Tables of the numbers of each scored output in a report: the headline numbers, one
    row per output (and the ground truth's); then the mouth's other readings, one column
    per output: FAN against the target blurred to the output's mouth sharpness, MediaPipe's
    reading, and cross-driven the correlation with the edited frame's own opening; then the
    mouth beyond its opening (mouth_metrics.py), one column per output, cross-driven with
    the readings against the edited frame, the output's and the driver's."""
    rows, outputs = [], []
    for name, part in report.items():
        if not isinstance(part, dict) or "sync" not in part:
            continue
        sync, mouth = part.get("sync", {}), part.get("mouth", {})
        seam, image = part.get("seam", {}), part.get("image", {})
        rows.append([
            name, sync.get("lse_c"), sync.get("lse_d"), sync.get("offset"),
            mouth.get("opening_ratio"), mouth.get("opening_corr"), mouth.get("lmd"),
            seam.get("de_inside"), seam.get("de_outside"),
            image.get("psnr"), image.get("ssim"), image.get("lpips"),
        ])
        if "mouth_blur_matched" in part:
            outputs.append((name, part))
    header = ["", "Sync-C", "Sync-D", "offset", "open ratio", "open r", "LMD",
              "dE in", "dE out", "PSNR", "SSIM", "LPIPS"]
    text = _table([header] + [[_fmt(v) for v in row] for row in rows])
    if outputs:
        mouth_table = [["mouth, other readings"] + [name for name, _ in outputs]]
        for label, block, key in _MOUTH_ROWS:
            mouth_table.append([label] + [
                _blur_sigma(part[block]) if key == "blur_sigma" else _fmt(part.get(block, {}).get(key))
                for _, part in outputs
            ])
        text += "\n\n" + _table(mouth_table)
    detailed = [(name, part) for name, part in report.items()
                if isinstance(part, dict) and "sync" in part and "mouth_shape" in part]
    if detailed:
        text += "\n\n" + _table(_detail_table(detailed))
    return text


_PLACES = {key: (block, name) for key, block, name in REPORTED}


def _detail_table(outputs) -> list:
    """The rows of the mouth's metrics beyond its opening: each metric, then each LEAK
    reading against the edited frame (the output's, then the driver's) where reported."""
    table = [["mouth, beyond the opening"] + [name for name, _ in outputs]]
    for key, label, _ in METRICS:
        block, name = _PLACES[key]
        rows = [(label, name)]
        if key in LEAK:
            rows += [(label + " vs edited", name + "_edited"),
                     (label + " driver vs edited", name + "_driver_edited")]
        for row_label, entry in rows:
            cells = [part.get(block, {}).get(entry) for _, part in outputs]
            if any(c is not None for c in cells):
                table.append([row_label] + [_fmt(c) for c in cells])
    return table


def check_references_crop(references: Path, clip: HeldOutClip) -> None:
    """Raises ValueError when the reference pool's character is cut with another crop than
    the clip: the editor would take references of another framing."""
    from ..data.crop import character_crop

    crop = character_crop(references)
    if not crop.matches(clip.crop):
        raise ValueError(f"The references of {Path(references).name} are cut with the crop {crop.describe()}; "
                         f"the clip {clip.name} with {clip.crop.describe()}")


def cmd_stage1(args) -> Dict[str, object]:
    from ..models.character_loader import editor_type_of, load_character_models
    from ..models.editor_mask import editor_mask_of
    from ..models.flashlips_encoder import load_flashlips_encoder
    from ..models.visual_editor import load_checkpoint
    from .stage1 import (measure_speed, other_clip_driver, reference_pool, run_editor,
                         self_driver, shifted_driver)

    device = _device(args.device)
    if (args.editor is None) != (args.encoder is None):
        raise SystemExit("Give both --editor and --encoder, or neither (the best of --checkpoint-dir)")
    scorers = Scorers(device, sync_codec_round_trip=not args.no_sync_codecs, face_landmarker=args.face_landmarker)
    if args.editor is not None:
        from ..models.provenance import check_lips_encoder_pair

        editor_checkpoint = load_checkpoint(args.editor, device=device, load_optimizer=False)
        check_lips_encoder_pair(args.editor, args.encoder, editor_checkpoint.metadata.get("extra_state") or {})
        editor = editor_checkpoint.model
        encoder = load_flashlips_encoder(args.encoder, device=device, load_optimizer=False).model
        editor_type = editor_type_of(args.editor)
    else:
        models = load_character_models(args.checkpoint_dir, device=device)
        editor, encoder = models.visual_editor, models.lips_encoder
        args.editor, args.encoder, editor_type = models.editor_path, models.encoder_path, models.editor_type
    checkpoint = {"editor": str(args.editor), "encoder": str(args.encoder), "editor_type": editor_type}
    editor_mask = editor_mask_of(editor)
    checkpoint["editor_mask"] = editor_mask.describe()

    clip = load_clip(args.clip, args.audio, args.max_frames, with_blendshapes=True)
    from ..models.provenance import check_crop, read_extra_state

    check_crop(read_extra_state(args.editor), f"The editor {Path(args.editor).name}", clip.crop,
               f"the clip {clip.name}", args.allow_unrecorded_crop)
    check_references_crop(args.references, clip)
    references = reference_pool(args.references)
    reference = clip_reference(clip, scorers, editor_mask)
    report: Dict[str, object] = {
        "checkpoint": checkpoint,
        "clip": {"directory": str(clip.directory), "frames": len(clip), "gaps": len(clip.gaps()),
                 "references": str(args.references)},
        "ground_truth": ground_truth_report(clip, reference),
    }

    save_dir = args.save_dir
    driver = self_driver(clip)
    frames = run_editor(encoder, editor, clip, driver, references, editor_type, args.batch_size, args.amp)
    report["self"] = score_output(frames, driver.audio, clip, reference, scorers, self_driven=True)
    if save_dir is not None:
        write_video(save_dir / "stage1_self.mkv", frames, 25.0, driver.audio)

    if not args.no_cross:
        if args.driver is not None:
            driver = other_clip_driver(clip, load_clip(args.driver, args.driver_audio, with_blendshapes=True))
        else:
            driver = shifted_driver(clip, len(clip) // 2)
        frames = run_editor(encoder, editor, clip, driver, references, editor_type, args.batch_size, args.amp)
        cross = score_output(frames, driver.audio, clip, reference, scorers, self_driven=False,
                             driver=mouth_target(driver.frames, driver.landmarks, scorers, reference.sealed,
                                                 face_scale=driver.crop.face_scale))
        cross["driver"] = driver.description
        report["cross"] = cross
        if save_dir is not None:
            write_video(save_dir / "stage1_cross.mkv", frames, 25.0, driver.audio)

    if not args.no_speed:
        report["speed"] = measure_speed(encoder, editor, clip, references, editor_type, amp=args.amp)
    return report


def cmd_audio(args) -> Dict[str, object]:
    from ..inference.audio_to_video import AUDIO_PIPELINE_BEST, check_models_crop, load_models
    from ..models.character_loader import pick_visual_editor
    from ..models.editor_mask import editor_mask_of
    from .audio_driven import evaluate_audio_driven
    from .stage1 import reference_pool

    device = _device(args.device)
    scorers = Scorers(device, sync_codec_round_trip=not args.no_sync_codecs, face_landmarker=args.face_landmarker)
    clip = load_clip(args.clip, args.audio, args.max_frames)
    driving = None
    if args.driving_audio is not None:
        driving = read_audio(args.driving_audio)
        clip = clip.head(min(len(clip), len(driving) // (len(clip.audio) // len(clip))))
    checkpoint_dir = Path(args.checkpoint_dir)
    editor_path = checkpoint_dir / args.visual_editor if args.visual_editor else pick_visual_editor(checkpoint_dir)[0]
    audio_pipeline_file = args.audio_pipeline or AUDIO_PIPELINE_BEST
    models = load_models(checkpoint_dir, device, visual_editor_file=editor_path.name, audio_pipeline_file=audio_pipeline_file)
    check_models_crop(models, clip.crop, f"the clip {clip.name}", args.allow_unrecorded_crop)
    check_references_crop(args.references, clip)
    # The seam is the edge of the editor's mask
    editor_mask = editor_mask_of(models.visual_editor)
    reference = clip_reference(clip, scorers, editor_mask)
    report: Dict[str, object] = {
        "checkpoint": {"editor": str(editor_path), "editor_type": models.editor_type,
                       "editor_mask": editor_mask.describe(),
                       "audio_pipeline": str(checkpoint_dir / audio_pipeline_file)},
        "clip": {"directory": str(clip.directory), "frames": len(clip), "gaps": len(clip.gaps()),
                 "references": str(args.references)},
        "ground_truth": ground_truth_report(clip, reference),
    }
    key = "self" if driving is None else "cross"
    save_path = None
    if args.save_dir is not None:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
        save_path = Path(args.save_dir) / f"audio_{key}.mkv"
    report[key] = evaluate_audio_driven(
        models, clip, reference, scorers, reference_pool(args.references), driving,
        batch_size=args.batch_size, amp=args.amp, save_path=save_path,
    )
    if driving is not None:
        report[key]["driver"] = str(args.driving_audio)
    return report


def video_driver(args, clip: HeldOutClip, scorers: Scorers,
                 sealed: Dict[str, float]) -> Tuple[Optional[MouthTarget], Optional[str]]:
    """The driving frames of the video command's output and their description: another
    prepared clip's (--driver), the clip's own half its length later (--shifted-driver), or
    none (the mouth is compared with the clip's opening statistics). sealed: the clip's
    closure thresholds (ClipReference.sealed)."""
    if args.driver is None and not args.shifted_driver:
        return None, None
    if args.mode != "cross":
        raise SystemExit("--driver and --shifted-driver are for --mode cross")
    if args.driver is not None and args.shifted_driver:
        raise SystemExit("Give --driver or --shifted-driver, not both")
    if args.driver is not None:
        other = load_clip(args.driver, args.driver_audio, len(clip))
        return (mouth_target(other.frames, other.landmarks, scorers, sealed, face_scale=other.crop.face_scale),
                f"cross ({other.name})")
    # stage1.shifted_driver's frames and landmarks (the stage1 command's default driver),
    # without the blendshapes that only the editor needs
    shift = len(clip) // 2
    frames, landmarks = np.roll(clip.frames, -shift, axis=0), np.roll(clip.landmarks, -shift, axis=0)
    return (mouth_target(frames, landmarks, scorers, sealed, face_scale=clip.crop.face_scale),
            f"cross ({clip.name} shifted by {shift} frames)")


def cmd_video(args) -> Dict[str, object]:
    device = _device(args.device)
    scorers = Scorers(device, sync_codec_round_trip=not args.no_sync_codecs, face_landmarker=args.face_landmarker)
    clip = load_clip(args.clip, args.audio, args.max_frames)
    reference = clip_reference(clip, scorers)
    driver, description = video_driver(args, clip, scorers, reference.sealed)
    report: Dict[str, object] = {
        "clip": {"directory": str(clip.directory), "frames": len(clip), "gaps": len(clip.gaps())},
        "ground_truth": ground_truth_report(clip, reference),
    }
    report[args.mode] = score_video_file(
        args.video, clip, reference, scorers, self_driven=args.mode == "self",
        driving_audio=args.driving_audio, driver=driver,
    )
    if description is not None:
        report[args.mode]["driver"] = description
    return report


def cmd_sync(args) -> Dict[str, object]:
    from .syncnet import SyncNetScorer

    frames, fps = read_video(args.video, args.max_frames)
    if abs(fps - 25.0) > 1e-3:
        raise SystemExit(f"{args.video} runs at {fps} fps; SyncNet needs 25 fps (re-encode it first)")
    audio = read_audio(args.audio if args.audio is not None else args.video)
    scorer = SyncNetScorer(_device(args.device), codec_round_trip=not args.no_sync_codecs)
    return {"video": str(args.video), "frames": len(frames), "sync": scorer.score(frames, audio).as_dict()}


def cmd_export(args) -> Dict[str, object]:
    clip = load_clip(args.clip, args.audio, args.max_frames)
    write_video(args.out, clip.frames, 25.0, clip.audio)
    return {"clip": str(clip.directory), "frames": len(clip), "gaps": len(clip.gaps()), "video": str(args.out)}


def cmd_validity(args) -> Dict[str, object]:
    from ..training.train_config import load_config
    from .config import SYNC_CONFIG
    from .validity import MatrixRun, write_outputs

    scorers = Scorers(_device(args.device), face_landmarker=args.face_landmarker)

    clip = load_clip(args.clip, args.audio, args.max_frames)
    other = read_audio(args.other_speech)
    if len(other) < len(clip.audio):
        raise SystemExit(f"{args.other_speech} holds {len(other)} samples; the clip's audio needs {len(clip.audio)}")
    rate = SYNC_CONFIG.SAMPLE_RATE
    start = (len(other) - len(clip.audio)) // 2 if args.other_speech_start is None else int(args.other_speech_start * rate)
    if not 0 <= start <= len(other) - len(clip.audio):
        raise SystemExit(f"--other-speech-start {args.other_speech_start} leaves less audio than the clip needs")
    stretch = other[start:start + len(clip.audio)]
    source = {
        "path": str(args.other_speech), "start_seconds": start / rate, "seconds": len(stretch) / rate,
        "description": f"{args.other_speech.name} from {start / rate:.1f} s to {(start + len(stretch)) / rate:.1f} s",
    }
    validation_frames = args.validation_frames or int(load_config().training.sync_val_frames)
    mediapipe = scorers.mediapipe
    run = MatrixRun(clip, scorers, mediapipe, stretch, source, validation_frames, args.out_dir, fresh=args.fresh)
    try:
        report, arrays = run.run()
    finally:
        mediapipe.close()
    paths = write_outputs(report, arrays, args.out_dir)
    logger.info(f"Matrix written to {paths['json']}, {paths['arrays']} and {paths['summary']}")
    result = {"verdicts": {k: v["verdict"] for k, v in report["verdicts"].items()}, "minutes": report["minutes"],
              "outputs": {k: str(v) for k, v in paths.items()}}
    if args.figures_dir is not None:
        from .validity_figures import draw_all
        result["figures"] = [str(p) for p in draw_all(report, arrays, args.figures_dir)]
    return result


def cmd_validity_figures(args) -> Dict[str, object]:
    from .validity_figures import draw_all

    report = json.loads((args.out_dir / "matrix.json").read_text(encoding="utf-8"))
    with np.load(args.out_dir / "arrays.npz") as data:
        arrays = {k: data[k] for k in data.files}
    return {"figures": [str(p) for p in draw_all(report, arrays, args.figures_dir)]}


def cmd_validity_preview(args) -> Dict[str, object]:
    from .tools.validity_preview import build_preview

    return build_preview(args.out_dir, args.preview_dir, args.changes)


def _compare_settings(args):
    """The compare tools' settings with the command's limit on a render's RMS above the hole."""
    import dataclasses

    from .tools.compare_videos.build import SETTINGS as COMPARE

    if not args.top_rms_max > 0:
        raise ValueError(f"--top-rms-max must be positive, got {args.top_rms_max}")
    return dataclasses.replace(COMPARE, TOP_RMS_MAX=args.top_rms_max)


def cmd_compare(args) -> Dict[str, object]:
    from .tools.compare_videos import Options, build_comparison

    options = Options(windows=args.windows, seconds=args.seconds, margin=args.margin, zoom=args.zoom,
                      gain=args.gain, driver_gain=args.driver_gain, slow=args.slow, threads=args.threads,
                      measure=args.measure)
    return build_comparison(args.spec, args.out, options, _compare_settings(args))


def cmd_browse(args) -> Dict[str, object]:
    from .tools.compare_videos import BrowseOptions, build_browser

    options = BrowseOptions(frames=args.frames, spacing=args.spacing, neighbours=args.neighbours, margin=args.margin,
                            gain=args.gain, driver_gain=args.driver_gain)
    return build_browser(args.spec, args.out, options, _compare_settings(args))


def _compare_options(p: argparse.ArgumentParser) -> None:
    """The options the compare and browse commands share: the spec, the crop's margin, the
    heat maps' gains and the limit of the check that each render edits the clip's frames."""
    from .tools.compare_videos.build import SETTINGS as COMPARE

    p.add_argument("--spec", type=Path, required=True,
                   help="JSON: title, clip, driven (cross or self), hole (the trained character's directory or a "
                        "fixed-mask visual_editor_*.pt), panels [{video, lines}]; docs/dev/tools/compare-videos.md")
    p.add_argument("--margin", type=int, default=COMPARE.MARGIN_PX,
                   help=f"Pixels of the crop around the hole's bounding box (default: {COMPARE.MARGIN_PX})")
    p.add_argument("--gain", type=float, default=COMPARE.GAIN,
                   help=f"The gain of the panels against A: a difference of 255/gain levels is the brightest (default: {COMPARE.GAIN:g})")
    p.add_argument("--driver-gain", type=float, default=COMPARE.DRIVER_GAIN,
                   help=f"The gain of the panels against the driver, on the lips (default: {COMPARE.DRIVER_GAIN:g})")
    p.add_argument("--top-rms-max", type=float, default=COMPARE.TOP_RMS_MAX,
                   help="The largest RMS difference (levels of 0-255) between a render and the clip above the hole "
                        "that passes the check that the render edits this clip's frames. The default fits the "
                        "benchmark clips; footage from another session passes the editor with more error "
                        f"(default: {COMPARE.TOP_RMS_MAX:g})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m flash_lips.scripts.evaluation", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, with_clip=True):
        if with_clip:
            p.add_argument("--clip", type=Path, required=True, help="Prepared held-out clip (a character directory)")
            p.add_argument("--audio", type=Path, help="The clip's source video or audio (default: from its metadata.json)")
            p.add_argument("--max-frames", type=int, help="Use the clip's first N frames")
            p.add_argument("--face-landmarker", type=Path,
                           help="MediaPipe's face_landmarker.task, the mouth's second reader "
                                "(default: MEDIAPIPE_FACE_LANDMARKER_PATH or data/models)")
        p.add_argument("--device", help="cuda or cpu (default: cuda when available)")
        p.add_argument("--no-sync-codecs", action="store_true",
                       help="Score SyncNet on the crops as they are, without the reference's XVID and JPEG steps")
        p.add_argument("--out", type=Path, help="Write the JSON report here")

    from ..models.provenance import ALLOW_UNRECORDED_CROP_FLAG

    def allow_unrecorded_crop(p):
        p.add_argument(ALLOW_UNRECORDED_CROP_FLAG, action="store_true",
                       help="Run checkpoints that record no crop (data/crop.py) as though trained on the clip's "
                            "crop; refused without it. Every checkpoint is refused on a clip of another crop")

    p = sub.add_parser("stage1", help="The editor driven by the held-out frames (no audio model)")
    common(p)
    p.add_argument("--checkpoint-dir", type=Path, help="A character's checkpoints; the best are picked, LipsChange before Stage 1 (character_loader)")
    p.add_argument("--editor", type=Path,
                   help="A visual editor checkpoint file (with --encoder): visual_editor_*.pt (Stage 1, "
                        "given the masked frame) or lipschange_*.pt (LipsChange, given the whole frame)")
    p.add_argument("--encoder", type=Path, help="A lips encoder checkpoint file (with --editor)")
    p.add_argument("--references", type=Path, required=True,
                   help="Character directory whose reference pool supplies the references (the trained character)")
    p.add_argument("--driver", type=Path, help="Prepared clip that drives the cross-driven run (default: the clip half its length later)")
    p.add_argument("--driver-audio", type=Path, help="The driver's source video or audio")
    p.add_argument("--no-cross", action="store_true", help="Self-driven only")
    p.add_argument("--no-speed", action="store_true", help="Skip the speed measurement")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--amp", action="store_true", help="fp16 autocast as in training (the VAE stays fp32)")
    p.add_argument("--save-dir", type=Path, help="Write the outputs as lossless .mkv here")
    allow_unrecorded_crop(p)
    p.set_defaults(run=cmd_stage1)

    p = sub.add_parser("audio", help="The whole pipeline from audio (inference/audio_to_video)")
    common(p)
    p.add_argument("--checkpoint-dir", type=Path, required=True, help="The editor's directory (Stage 1 or LipsChange)")
    p.add_argument("--visual-editor",
                   help="The editor file in --checkpoint-dir (default: the best available, character_loader)")
    p.add_argument("--audio-pipeline", help="Stage 2 checkpoint: a file in --checkpoint-dir or an absolute path "
                   "(default: audio_pipeline_best.pt in --checkpoint-dir)")
    p.add_argument("--references", type=Path, required=True,
                   help="Character directory whose reference pool supplies the references (the trained character)")
    p.add_argument("--driving-audio", type=Path, help="Cross-driven: another speaker's audio (default: self-driven)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--amp", action="store_true", help="fp16 autocast as in training (the VAE stays fp32)")
    p.add_argument("--save-dir", type=Path, help="Write the output as lossless .mkv here")
    allow_unrecorded_crop(p)
    p.set_defaults(run=cmd_audio)

    p = sub.add_parser("video", help="Score a finished video of aligned 256-px crops against a clip")
    common(p)
    p.add_argument("--video", type=Path, required=True, help="One edited crop per clip frame, 25 fps")
    p.add_argument("--mode", choices=["self", "cross"], required=True)
    p.add_argument("--driving-audio", type=Path, help="The driving audio, if not the video's own audio track")
    p.add_argument("--driver", type=Path, help="Cross-driven by another clip's mouth: that prepared clip")
    p.add_argument("--driver-audio", type=Path, help="The driver's source video or audio")
    p.add_argument("--shifted-driver", action="store_true",
                   help="Cross-driven by the clip itself half its length later, wrapping round (the stage1 "
                        "command's default driver): the mouth is compared with those frames")
    p.set_defaults(run=cmd_video)

    p = sub.add_parser("sync", help="Sync-C and Sync-D of any 25 fps talking-face video")
    common(p, with_clip=False)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--audio", type=Path, help="Audio to score against (default: the video's own)")
    p.add_argument("--max-frames", type=int)
    p.set_defaults(run=cmd_sync)

    p = sub.add_parser("validity", help="EX-21: every metric against known changes of the clip, with noise floors")
    p.add_argument("--clip", type=Path, required=True, help="Prepared held-out clip (a character directory)")
    p.add_argument("--audio", type=Path, help="The clip's source video or audio (default: from its metadata.json)")
    p.add_argument("--max-frames", type=int, help="Run the matrix on the clip's first N frames")
    p.add_argument("--other-speech", type=Path, required=True,
                   help="Other speech of the same speaker (a video or audio file), for the audio replacement")
    p.add_argument("--other-speech-start", type=float,
                   help="Where the replacement stretch starts, in seconds (default: centred in the file)")
    p.add_argument("--face-landmarker", type=Path,
                   help="MediaPipe's face_landmarker.task (default: MEDIAPIPE_FACE_LANDMARKER_PATH or data/models)")
    p.add_argument("--validation-frames", type=int,
                   help="Length of the second noise floor (default: training.sync_val_frames of the training config)")
    p.add_argument("--out-dir", type=Path, required=True,
                   help="matrix.json, arrays.npz, summary.md and the per-version cache (readings/) go here")
    p.add_argument("--figures-dir", type=Path, help="Also draw the figures here")
    p.add_argument("--fresh", action="store_true", help="Score every version again instead of reusing readings/")
    p.add_argument("--device", help="cuda or cpu (default: cuda when available)")
    p.set_defaults(run=cmd_validity)

    p = sub.add_parser("validity-figures", help="EX-21: draw the figures of a validity run")
    p.add_argument("--out-dir", type=Path, required=True, help="The validity run's --out-dir")
    p.add_argument("--figures-dir", type=Path, required=True)
    p.set_defaults(run=cmd_validity_figures)

    p = sub.add_parser("validity-preview",
                       help="EX-21: every scored version beside the clip, as videos with audio and lossless stills "
                            "on one page, each checked against the run first")
    p.add_argument("--out-dir", type=Path, required=True, help="The validity run's --out-dir")
    p.add_argument("--preview-dir", type=Path, help="Where the page goes (default: <out-dir>/preview)")
    p.add_argument("--changes", nargs="+", help="Only these changes, e.g. warp delay (default: all)")
    p.set_defaults(run=cmd_validity_preview)

    from .tools.compare_videos.build import MEASURES, SETTINGS as COMPARE
    p = sub.add_parser("compare",
                       help="2-4 renders of a clip compared by eye: the windows where they disagree most, the mouth "
                            "enlarged, their difference amplified; a plot of the disagreement beside the video")
    _compare_options(p)
    p.add_argument("--out", type=Path, required=True, help=".mp4 path; the plot goes beside it as <stem>_disagreement.png")
    p.add_argument("--windows", type=int, default=COMPARE.WINDOWS, help=f"How many windows (default: {COMPARE.WINDOWS})")
    p.add_argument("--seconds", type=float, default=COMPARE.WINDOW_SECONDS,
                   help=f"Each window's length in seconds (default: {COMPARE.WINDOW_SECONDS:g})")
    p.add_argument("--zoom", type=int, default=COMPARE.ZOOM, help=f"Enlargement, a whole factor (default: {COMPARE.ZOOM})")
    p.add_argument("--slow", type=int, default=COMPARE.SLOW,
                   help=f"Slow motion: each frame shown this many times, without sound above 1 (default: {COMPARE.SLOW})")
    p.add_argument("--threads", type=int, default=COMPARE.THREADS,
                   help=f"The video encoder's threads (default: {COMPARE.THREADS})")
    p.add_argument("--measure", choices=MEASURES, default=COMPARE.MEASURE,
                   help="Where the disagreement that picks the windows is measured: the editor's whole hole, or the "
                        f"lips alone (the edited frame's and the driver's lips masks) (default: {COMPARE.MEASURE})")
    p.set_defaults(run=cmd_compare)

    from .tools.compare_videos.browse import BROWSE
    p = sub.add_parser("browse",
                       help="2-4 renders of a clip compared in stills: the frames where they differ most on the lips, "
                            "with their neighbours, on a page with a large view that flips between the models")
    _compare_options(p)
    p.add_argument("--out", type=Path, required=True, help="A folder: index.html, and its PNGs in frames/")
    p.add_argument("--frames", type=int, default=BROWSE.FRAMES,
                   help=f"How many frames to keep, those that differ most on the lips (default: {BROWSE.FRAMES})")
    p.add_argument("--spacing", type=int, default=BROWSE.SPACING,
                   help=f"A frame within this many frames of one already kept is skipped (default: {BROWSE.SPACING})")
    p.add_argument("--neighbours", type=int, default=BROWSE.NEIGHBOURS,
                   help=f"Frames exported either side of each kept frame, to step around it (default: {BROWSE.NEIGHBOURS})")
    p.set_defaults(run=cmd_browse)

    p = sub.add_parser("export", help="Write a clip's crops and audio as a lossless .mkv")
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument("--audio", type=Path)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--out", type=Path, required=True, help=".mkv path")
    p.set_defaults(run=cmd_export)
    return parser


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)
    if args.command == "stage1" and args.checkpoint_dir is None and args.editor is None:
        raise SystemExit("stage1 needs --checkpoint-dir, or --editor and --encoder")
    report = args.run(args)
    if args.command in ("export", "validity", "validity-figures", "validity-preview", "compare", "browse"):
        print(json.dumps(report, indent=2))
        return
    _finish(report, args.out)


if __name__ == "__main__":
    sys.exit(main())
