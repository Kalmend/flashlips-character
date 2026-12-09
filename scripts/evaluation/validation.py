"""
Lip sync and mouth opening of the Stage 1 models during training: the trainer calls a
Stage1SyncValidation on its validation epochs, logs the numbers to TensorBoard and keeps
the models with the highest self-driven Sync-C (*_best_sync.pt). A low validation loss
does not mean a moving mouth: these numbers are the measure of a muted mouth.

The models edit a fixed held-out clip twice (stage1.run_editor, the inputs of training's
validation): self-driven, every frame with its own z_lips, and cross-driven, every frame
with the z_lips and audio of the clip half its length later (stage1.shifted_driver, as
EX-01's stage1 command drives it by default). Self-driven, what the mask leaves of the
frame agrees with z_lips, so a model that reads the mouth from it scores well; only the
cross-driven numbers show whether the mouth follows z_lips. A model can score near the
ground truth self-driven and still move the mouth through much less range cross-driven
(EX-02 measures both).

Each frame's reference is drawn at random from the trained character's reference pool
(stage1.reference_choice, as run_editor draws it), so the output's opening is also
correlated with its reference's (opening_corr_reference, cross_opening_corr_reference). A
mouth copied from the reference moves as much as a real one but follows neither the driver
nor the edited frame; this reading shows the copy directly (EX-18's cross-only arm). The
pool's frames are aligned crops of the trained character, prepared as the clip's are; FAN
reads each in its own S3FD face box, once, when the check is built.

Beside the opening, the mouth's shape and motion as FAN reads them (width, width over
height, inner area, the lip contour once the faces are aligned, and the opening's velocity,
lag, peaks and closures) and SyncNet's visual distance, defined as the evaluation harness
defines them (mouth_metrics.py, EX-23), from the FAN landmarks and SyncNet embeddings the
check takes anyway. Cross-driven they are read against the driver, and those that compare
frame with frame also against the edited frame (cross_*_edited), like the opening's
cross_opening_corr_edited.

The output is scored as the evaluation CLI scores it, with one difference: SyncNet and FAN
look at the face boxes of the ground-truth frames instead of detecting a face in each
output. The output is the same aligned crop as its ground truth, so the boxes are the same
for a good model; for an early, blurred one, detection could miss the face and the measure
would fail or follow the detector rather than the mouth.

The check on saved checkpoints, printing the trainer's log line and every reading:

    python -m flash_lips.scripts.evaluation.validation \\
        --encoder <run>/lips_encoder_ema_best_sync.pt --editor <run>/visual_editor_ema_best_sync.pt \\
        --clip data/characters/obama_bench_test --references data/characters/obama_bench_train
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .clip import load_clip
from .config import FAN_MOUTH_POINTS, SYNC_CONFIG
from .landmarks import FanLandmarks
from .metrics import mouth_opening, opening_summary
from .mouth_metrics import LEAK, closure_threshold, contour_distance, landmark_series, landmark_summary, visual_distance
from .stage1 import check_editor_type, reference_choice, reference_pool, run_editor, self_driver, shifted_driver
from .syncnet import SyncNetScorer, SyncScore
from .syncnet.scorer import confidence_from_features

logger = logging.getLogger(__name__)


def cross_opening(opening: np.ndarray, edited: np.ndarray, shift: int) -> Dict[str, float]:
    """Mouth opening of a cross-driven output: the clip driven by itself `shift` frames
    later, so the driver's opening is the edited frames' opening rolled by `shift`.

    Returns opening_summary against the driver (opening_ratio, opening_std_ratio,
    opening_corr, ...) and opening_corr_edited, the per-frame correlation with the edited
    frames' own opening. The edited frame and its driver are different moments, so a
    mouth drawn from what the mask leaves of the edited frame, instead of from z_lips,
    raises opening_corr_edited and lowers opening_corr.
    """
    out = opening_summary(opening, np.roll(edited, -shift), paired=True)
    out["opening_corr_edited"] = float(np.corrcoef(opening, edited)[0, 1])
    return out


def sync_summary(metrics: Dict[str, float]) -> str:
    """One log line of a sync validation: self-driven Sync-C, opening ratio and the
    opening's correlation with the reference's, then the cross-driven Sync-C, spread ratio
    and the opening's correlation with the driver, the edited frame and the reference."""
    return (
        f"Sync-C={metrics['sync_c']:.3f}, opening ratio={metrics['opening_ratio']:.3f}, "
        f"r with reference={metrics['opening_corr_reference']:.3f}; "
        f"cross: Sync-C={metrics['cross_sync_c']:.3f}, spread ratio={metrics['cross_opening_std_ratio']:.3f}, "
        f"r={metrics['cross_opening_corr']:.3f}, r with edited frame={metrics['cross_opening_corr_edited']:.3f}, "
        f"r with reference={metrics['cross_opening_corr_reference']:.3f}"
    )


class Stage1SyncValidation:
    """Sync-C, Sync-D, the mouth opening, and the mouth's shape and motion of the Stage 1
    models on a held-out clip, self-driven and cross-driven.

    Args:
        clip_dir: a held-out clip prepared by prepare_character and extract_blendshapes
            (evaluation.clip.load_clip), at 25 fps.
        reference_dir: the character directory whose reference pool supplies the
            references: the trained character.
        editor_type: "stage1" or "lipschange", the input the editor takes (stage1.run_editor).
        max_frames: score the clip's first max_frames frames (None: all of them); the
            cross-driven driver wraps round within them.
        device: where the scorers run.
        amp: run the editor under fp16 autocast, as training does.
        batch_size: frames per editor call.

    Attributes:
        ground_truth: the clip's own sync_c, sync_d and sync_offset, and the correlation of
            the openings of the clip (opening_corr_reference) and of the cross-driven driver
            (cross_opening_corr_reference) with the references': the levels of a mouth that
            follows its driver exactly.
        reference_pool_opening: (R,) FAN's opening of each frame of the reference pool.
        reference_opening: (T,) the opening of each clip frame's reference.

    Raises:
        FileNotFoundError, ValueError: the clip or the reference pool is missing or
            unusable, no face track spans the clip's ground truth, FAN finds no face in
            some clip or pool frames, or the references drawn for the clip all have the
            same opening.
    """

    def __init__(
        self,
        clip_dir: Path,
        reference_dir: Path,
        editor_type: str,
        max_frames: Optional[int] = None,
        device: Optional[torch.device] = None,
        amp: bool = False,
        batch_size: int = 8,
    ):
        check_editor_type(editor_type)
        self.editor_type = editor_type
        self.clip = load_clip(Path(clip_dir), max_frames=max_frames, with_blendshapes=True)
        self.driver = self_driver(self.clip)
        self.cross_shift = len(self.clip) // 2
        self.cross_driver = shifted_driver(self.clip, self.cross_shift)
        self.references = reference_pool(Path(reference_dir))
        self.amp = amp
        self.batch_size = batch_size
        self.sync = SyncNetScorer(device)
        self.fan = FanLandmarks(device)

        # SyncNet crops every output in the ground truth's face track. The audio embeddings
        # of both drivers and the visual embeddings of the clip and of the cross-driven
        # driver (its frames in their own boxes) are fixed, so they are taken once.
        self.sync_track = self.sync.face_track(self.clip.frames)
        windows = len(self.clip) - SYNC_CONFIG.WINDOW_FRAMES
        self.driver_audio_features = {
            "self": self.sync.audio_features(self.driver.audio, windows),
            "cross": self.sync.audio_features(self.cross_driver.audio, windows),
        }
        truth_sync, self.truth_visual = self.score_sync(self.clip.frames, "self")
        self.cross_visual = self.sync.lip_features(self.sync.track_crops(
            self.cross_driver.frames, np.roll(self.sync_track, -self.cross_shift, axis=0)))

        # FAN reads every output in the ground truth's face boxes. The cross-driven
        # driver's readings are the clip's, rolled by the shift.
        self.fan_faces = self.fan.faces(self.clip.frames)
        self.truth_fan = self.fan(self.clip.frames, self.fan_faces)
        self.truth_opening = mouth_opening(self.truth_fan)
        self.truth_series = landmark_series(self.truth_fan, "fan_")
        self.cross_fan = np.roll(self.truth_fan, -self.cross_shift, axis=0)
        self.cross_series = {k: np.roll(v, -self.cross_shift) for k, v in self.truth_series.items()}
        self.sealed = closure_threshold(self.truth_series["fan_opening"])

        self.reference_pool_opening = self._pool_opening(Path(reference_dir))
        self.reference_opening = self.reference_pool_opening[reference_choice(len(self.clip), len(self.references))]
        if np.ptp(self.reference_opening) == 0:
            raise ValueError(
                f"The {len(self.clip)} references drawn from {reference_dir}'s pool of {len(self.references)} "
                "frames all have the same mouth opening: no correlation with them can be read"
            )

        self.ground_truth = {
            "sync_c": truth_sync.lse_c,
            "sync_d": truth_sync.lse_d,
            "sync_offset": float(truth_sync.offset),
            "opening_corr_reference": float(np.corrcoef(self.truth_opening, self.reference_opening)[0, 1]),
            "cross_opening_corr_reference": float(np.corrcoef(
                np.roll(self.truth_opening, -self.cross_shift), self.reference_opening)[0, 1]),
        }
        logger.info(
            "Sync validation on %s (%d frames, %d references): ground truth Sync-C %.3f, Sync-D %.3f, offset %d; "
            "the openings' r with the references: %.3f self-driven, %.3f cross-driven",
            self.clip.name, len(self.clip), len(self.references), truth_sync.lse_c, truth_sync.lse_d,
            truth_sync.offset, self.ground_truth["opening_corr_reference"],
            self.ground_truth["cross_opening_corr_reference"],
        )

    def _pool_opening(self, reference_dir: Path) -> np.ndarray:
        """(R,) FAN's opening of each reference pool frame, read in its own face box.

        Raises:
            ValueError: FAN finds no face in some pool frames, or reads an opening that is
                not finite.
        """
        try:
            faces = self.fan.faces(self.references)
        except ValueError as error:
            raise ValueError(f"The reference pool of {reference_dir}: {error}") from error
        opening = mouth_opening(self.fan(self.references, faces))
        if not np.all(np.isfinite(opening)):
            raise ValueError(
                f"FAN reads no finite mouth opening in reference pool frames "
                f"{np.nonzero(~np.isfinite(opening))[0][:20].tolist()} of {reference_dir}"
            )
        return opening

    def score_sync(self, frames: np.ndarray, driver: str = "self") -> Tuple[SyncScore, np.ndarray]:
        """SyncScore of frames of the clip, in the ground truth's track, against the audio
        of the self-driven or the cross-driven driver ("self" or "cross"), and the (T - 5,
        1024) SyncNet visual embeddings of its windows the score is computed from."""
        visual = self.sync.lip_features(self.sync.track_crops(frames, self.sync_track))
        audio = self.driver_audio_features[driver]
        return confidence_from_features(torch.from_numpy(visual), torch.from_numpy(audio), SYNC_CONFIG.VSHIFT), visual

    def _shape_and_motion(self, fan: np.ndarray, series: Dict[str, np.ndarray], visual: np.ndarray,
                          target_fan: np.ndarray, target_series: Dict[str, np.ndarray],
                          target_visual: np.ndarray) -> Dict[str, float]:
        """FAN's shape and motion metrics (mouth_metrics.landmark_summary) and SyncNet's
        visual distance of an output against a target, frame by frame."""
        contour = contour_distance(np.asarray(fan, np.float64), np.asarray(target_fan, np.float64), FAN_MOUTH_POINTS)
        values = landmark_summary(series, target_series, contour, self.sealed, "fan_", paired=True)
        values["sync_visual"] = float(visual_distance(visual, target_visual).mean())
        return values

    def score(self, frames: np.ndarray) -> Dict[str, float]:
        """The numbers of a self-driven output of the clip: Sync-C, Sync-D, the AV offset in
        frames; the mouth opening against the ground truth (ratio of the means, ratio of
        the spreads, per-frame correlation) and its correlation with the references'
        (opening_corr_reference); FAN's shape and motion metrics against the ground truth
        and SyncNet's visual distance from it (mouth_metrics.landmark_summary's keys and
        sync_visual)."""
        sync, visual = self.score_sync(frames, "self")
        fan = self.fan(frames, self.fan_faces)
        opening = mouth_opening(fan)
        summary = opening_summary(opening, self.truth_opening, paired=True)
        out = {
            "sync_c": sync.lse_c,
            "sync_d": sync.lse_d,
            "sync_offset": float(sync.offset),
            "opening_ratio": summary["opening_ratio"],
            "opening_std_ratio": summary["opening_std_ratio"],
            "opening_corr": summary["opening_corr"],
            "opening_corr_reference": float(np.corrcoef(opening, self.reference_opening)[0, 1]),
        }
        out.update(self._shape_and_motion(fan, landmark_series(fan, "fan_"), visual,
                                          self.truth_fan, self.truth_series, self.truth_visual))
        return out

    def score_cross(self, frames: np.ndarray) -> Dict[str, float]:
        """The numbers of a cross-driven output (driven by self.cross_driver), prefixed
        cross_: Sync-C, Sync-D and the AV offset with the driver's audio; cross_opening
        (ratio, spread ratio and correlation against the driver's opening, and the
        correlation with the edited frames' own) and the opening's correlation with the
        references'; FAN's shape and motion metrics and SyncNet's visual distance against
        the driver, and those that compare frame with frame (mouth_metrics.LEAK) against
        the edited frame too, suffixed _edited."""
        sync, visual = self.score_sync(frames, "cross")
        fan = self.fan(frames, self.fan_faces)
        opening = mouth_opening(fan)
        summary = cross_opening(opening, self.truth_opening, self.cross_shift)
        out = {
            "cross_sync_c": sync.lse_c,
            "cross_sync_d": sync.lse_d,
            "cross_sync_offset": float(sync.offset),
            "cross_opening_ratio": summary["opening_ratio"],
            "cross_opening_std_ratio": summary["opening_std_ratio"],
            "cross_opening_corr": summary["opening_corr"],
            "cross_opening_corr_edited": summary["opening_corr_edited"],
            "cross_opening_corr_reference": float(np.corrcoef(opening, self.reference_opening)[0, 1]),
        }
        series = landmark_series(fan, "fan_")
        driver = self._shape_and_motion(fan, series, visual, self.cross_fan, self.cross_series, self.cross_visual)
        edited = self._shape_and_motion(fan, series, visual, self.truth_fan, self.truth_series, self.truth_visual)
        out.update({f"cross_{key}": value for key, value in driver.items()})
        out.update({f"cross_{key}_edited": edited[key] for key in LEAK if key in edited})
        return out

    def __call__(self, lips_encoder: torch.nn.Module, visual_editor: torch.nn.Module) -> Dict[str, float]:
        """Edit the clip self-driven and cross-driven with the models (left in eval mode)
        and score both: score's keys and score_cross's."""
        metrics = {}
        for driver, scorer in ((self.driver, self.score), (self.cross_driver, self.score_cross)):
            frames = run_editor(
                lips_encoder, visual_editor, self.clip, driver, self.references, self.editor_type,
                batch_size=self.batch_size, amp=self.amp,
            )
            metrics.update(scorer(frames))
        return metrics


def build_parser() -> argparse.ArgumentParser:
    """The command line of main(); the clip's length and the editor's autocast default to
    the training config's (training.sync_val_frames, performance.amp), as the trainer runs
    the check."""
    from ..training.train_config import load_config

    defaults = load_config()
    parser = argparse.ArgumentParser(
        prog="python -m flash_lips.scripts.evaluation.validation",
        description="The Stage 1 trainer's per-epoch sync check (Stage1SyncValidation) on a saved lips "
                    "encoder and visual editor: the trainer's 'Sync:' log line, then every reading.",
    )
    parser.add_argument("--encoder", type=Path, required=True, help="A lips encoder checkpoint (lips_encoder_*.pt)")
    parser.add_argument("--editor", type=Path, required=True,
                        help="A visual editor checkpoint (visual_editor_*.pt, or lipschange_*.pt)")
    parser.add_argument("--clip", type=Path, required=True,
                        help="The held-out clip (training.sync_val_clip), prepared with its blendshapes")
    parser.add_argument("--references", type=Path, required=True,
                        help="The trained character's directory (run.data_root/run.character), whose "
                             "reference pool supplies the references")
    parser.add_argument("--max-frames", type=int, default=defaults.training.sync_val_frames,
                        help="Score the clip's first N frames (default: training.sync_val_frames, %(default)s)")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=defaults.performance.amp,
                        help="fp16 autocast of the editor, as training (default: performance.amp, %(default)s)")
    parser.add_argument("--device", help="cuda or cpu (default: cuda when available)")
    parser.add_argument("--out", type=Path, help="Also write the readings here as JSON")
    return parser


def main(argv=None) -> None:
    """The trainer's sync check on saved checkpoints: the trainer's log line, then every
    reading (python -m flash_lips.scripts.evaluation.validation --help)."""
    import json
    import time

    from ..models.character_loader import editor_type_of
    from ..models.flashlips_encoder import load_flashlips_encoder
    from ..models.visual_editor import load_checkpoint

    args = build_parser().parse_args(argv)
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    editor = load_checkpoint(args.editor, device=device, load_optimizer=False).model
    encoder = load_flashlips_encoder(args.encoder, device=device, load_optimizer=False).model
    editor_type = editor_type_of(args.editor)

    start = time.perf_counter()
    check = Stage1SyncValidation(args.clip, args.references, editor_type, max_frames=args.max_frames,
                                 device=device, amp=args.amp)
    built = time.perf_counter() - start
    start = time.perf_counter()
    metrics = check(encoder, editor)
    scored = time.perf_counter() - start

    truth = check.ground_truth
    print(f"Ground truth: Sync-C={truth['sync_c']:.3f}; the opening's r with reference="
          f"{truth['opening_corr_reference']:.3f}, cross: {truth['cross_opening_corr_reference']:.3f}")
    print(f"Sync: {sync_summary(metrics)}")
    for key in sorted(metrics):
        print(f"  {key:<36} {metrics[key]: .4f}")
    print(f"Built in {built:.1f} s; the check (self- and cross-driven) took {scored:.1f} s")
    if args.out is not None:
        report = {
            "encoder": str(args.encoder), "editor": str(args.editor), "editor_type": editor_type,
            "clip": str(args.clip), "references": str(args.references), "frames": len(check.clip),
            "pool": len(check.references), "amp": args.amp, "device": str(device),
            "ground_truth": truth, "metrics": metrics, "build_s": built, "check_s": scored,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Readings written to %s", args.out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
    main()
