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

By default (stage1.REFERENCE_POOL) each frame's reference is drawn at random from the
trained character's reference pool (stage1.reference_choice, as run_editor draws it), so
the output's opening is also correlated with its reference's (opening_corr_reference,
cross_opening_corr_reference). A mouth copied from the reference moves as much as a real
one but follows neither the driver nor the edited frame; this reading shows the copy
directly (EX-18's cross-only arm). The pool's frames are aligned crops of the trained
character, prepared as the clip's are; FAN reads each in its own S3FD face box, once, when
the check is built.

With the blanked reference (stage1.REFERENCE_BLANKED) the editor's reference is its own
input, the frame with its editor mask zeroed, as the cross-reconstruction samples of a run
with training.cross_reference=blanked take it. A model trained only on those never sees a
reference with a mouth, so with the pool's reference its readings mix how it follows z_lips
with how it takes an input it was not trained on. The blanked reference has no mouth, so
the readings against the reference's opening are left out.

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

The check on saved checkpoints, built once: for each pair of checkpoints (--encoder and
--editor, paired in order) and each reference, the trainer's log line and every reading:

    python -m flash_lips.scripts.evaluation.validation \\
        --encoder <run>/lips_encoder_ema_epoch004.pt <run>/lips_encoder_ema_epoch009.pt \\
        --editor <run>/visual_editor_ema_epoch004.pt <run>/visual_editor_ema_epoch009.pt \\
        --clip data/characters/obama_bench_test --references data/characters/obama_bench_train \\
        --reference pool blanked

A sweep of gains on the driver's mouth (gain.py), built once: for each pair and reference,
the edit without a gain, then each target at each gain, with each gain's path into z_lips
(how far it widens z_main, z_add and z_lips) and the output's opening over the ungained
edit's:

    python -m flash_lips.scripts.evaluation.validation \\
        --encoder <run>/lips_encoder_best.pt --editor <run>/visual_editor_best.pt \\
        --clip data/characters/obama_bench_test --references data/characters/obama_bench_train \\
        --gain-target mouth jaw z_lips --gains 1 1.25 1.5 2 --out <dir>/gain_sweep.json
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .clip import load_clip
from .config import FAN_MOUTH_POINTS, MOUTH_GAIN_CONFIG, SYNC_CONFIG
from .gain import (GAIN_TARGETS, MouthGain, blendshape_names, blendshape_reach, check_gain, code_readings,
                   code_spreads, mouth_gain, output_response, sweep_definition)
from .landmarks import FanLandmarks
from .metrics import mouth_opening, opening_summary
from .mouth_metrics import LEAK, closure_threshold, contour_distance, landmark_series, landmark_summary, visual_distance
from .stage1 import (REFERENCE_BLANKED, REFERENCE_MODES, REFERENCE_POOL, check_editor_type, check_reference_mode,
                     lips_terms, reference_choice, reference_pool, run_editor, self_driver, shifted_driver)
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
    and the opening's correlation with the driver, the edited frame and the reference. A
    correlation with the reference's opening (opening_corr_reference,
    cross_opening_corr_reference) is left out when the metrics have none, as with the
    blanked reference."""
    own = f"Sync-C={metrics['sync_c']:.3f}, opening ratio={metrics['opening_ratio']:.3f}"
    if "opening_corr_reference" in metrics:
        own += f", r with reference={metrics['opening_corr_reference']:.3f}"
    cross = (
        f"cross: Sync-C={metrics['cross_sync_c']:.3f}, spread ratio={metrics['cross_opening_std_ratio']:.3f}, "
        f"r={metrics['cross_opening_corr']:.3f}, r with edited frame={metrics['cross_opening_corr_edited']:.3f}"
    )
    if "cross_opening_corr_reference" in metrics:
        cross += f", r with reference={metrics['cross_opening_corr_reference']:.3f}"
    return f"{own}; {cross}"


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
        reference_mode: the editor's reference (stage1.REFERENCE_MODES), the one __call__,
            score and score_cross take unless given another. REFERENCE_POOL (default): a
            frame of the reference pool, as at inference; the check reads the pool's
            openings, scores the output's opening against its reference's, and can also
            score the blanked reference. REFERENCE_BLANKED: the editor's input itself
            (a "stage1" editor only); the check scores this reference only and leaves out
            every reading against the reference's opening.

    Attributes:
        reference_mode: the constructor's reference_mode.
        ground_truth: the clip's own sync_c, sync_d and sync_offset and, built with the
            pool's reference, the correlation of the openings of the clip
            (opening_corr_reference) and of the cross-driven driver
            (cross_opening_corr_reference) with the references': the levels of a mouth that
            follows its driver exactly.
        reference_pool_opening: (R,) FAN's opening of each frame of the reference pool;
            None built with the blanked reference.
        reference_opening: (T,) the opening of each clip frame's reference; None built
            with the blanked reference.

    Raises:
        FileNotFoundError, ValueError: the clip or the reference pool is missing or
            unusable, no face track spans the clip's ground truth, or FAN finds no face in
            some clip frames; with the pool's reference, FAN finds no face in some pool
            frames, or the references drawn for the clip all have the same opening.
        ValueError: editor_type or reference_mode is unknown, or reference_mode is
            REFERENCE_BLANKED with a "lipschange" editor.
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
        reference_mode: str = REFERENCE_POOL,
    ):
        check_editor_type(editor_type)
        check_reference_mode(reference_mode, editor_type)
        self.editor_type = editor_type
        self.reference_mode = reference_mode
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

        self.ground_truth = {
            "sync_c": truth_sync.lse_c,
            "sync_d": truth_sync.lse_d,
            "sync_offset": float(truth_sync.offset),
        }
        if reference_mode == REFERENCE_POOL:
            self._read_references(Path(reference_dir))
            logger.info(
                "Sync validation on %s (%d frames, %d references): ground truth Sync-C %.3f, Sync-D %.3f, "
                "offset %d; the openings' r with the references: %.3f self-driven, %.3f cross-driven",
                self.clip.name, len(self.clip), len(self.references), truth_sync.lse_c, truth_sync.lse_d,
                truth_sync.offset, self.ground_truth["opening_corr_reference"],
                self.ground_truth["cross_opening_corr_reference"],
            )
        else:
            self.reference_pool_opening = self.reference_opening = None
            logger.info(
                "Sync validation on %s (%d frames, the %s reference): ground truth Sync-C %.3f, Sync-D %.3f, "
                "offset %d", self.clip.name, len(self.clip), reference_mode, truth_sync.lse_c, truth_sync.lse_d,
                truth_sync.offset,
            )

    def _read_references(self, reference_dir: Path) -> None:
        """The openings of the pool's reference: reference_pool_opening, reference_opening
        (the references run_editor draws for the clip) and the ground truth's correlations
        with them.

        Raises:
            ValueError: FAN finds no face in some pool frames or reads an opening that is
                not finite (_pool_opening), or the references drawn for the clip all have
                the same opening.
        """
        self.reference_pool_opening = self._pool_opening(reference_dir)
        self.reference_opening = self.reference_pool_opening[reference_choice(len(self.clip), len(self.references))]
        if np.ptp(self.reference_opening) == 0:
            raise ValueError(
                f"The {len(self.clip)} references drawn from {reference_dir}'s pool of {len(self.references)} "
                "frames all have the same mouth opening: no correlation with them can be read"
            )
        self.ground_truth["opening_corr_reference"] = float(
            np.corrcoef(self.truth_opening, self.reference_opening)[0, 1])
        self.ground_truth["cross_opening_corr_reference"] = float(np.corrcoef(
            np.roll(self.truth_opening, -self.cross_shift), self.reference_opening)[0, 1])

    def _reference_mode(self, reference_mode: Optional[str]) -> str:
        """reference_mode, or the check's (self.reference_mode) when None.

        Raises:
            ValueError: reference_mode is not one of REFERENCE_MODES, is REFERENCE_BLANKED
                with a "lipschange" editor, or is REFERENCE_POOL on a check built with the
                blanked reference, which has not read the pool's openings.
        """
        if reference_mode is None:
            return self.reference_mode
        check_reference_mode(reference_mode, self.editor_type)
        if reference_mode == REFERENCE_POOL and self.reference_opening is None:
            raise ValueError(
                f"This check was built with the {REFERENCE_BLANKED!r} reference and has not read the pool's "
                f"openings; build it with reference_mode={REFERENCE_POOL!r} to score the pool's reference"
            )
        return reference_mode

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

    def score(self, frames: np.ndarray, reference_mode: Optional[str] = None) -> Dict[str, float]:
        """The numbers of a self-driven output of the clip: Sync-C, Sync-D, the AV offset in
        frames; the mouth opening against the ground truth (ratio of the means, ratio of
        the spreads, per-frame correlation) and, with the pool's reference, its
        correlation with the references' (opening_corr_reference); FAN's shape and motion
        metrics against the ground truth and SyncNet's visual distance from it
        (mouth_metrics.landmark_summary's keys and sync_visual).

        Args:
            reference_mode: the reference the output was edited with
                (stage1.REFERENCE_MODES); None: the check's.

        Raises:
            ValueError: an unusable reference_mode (_reference_mode).
        """
        reference_mode = self._reference_mode(reference_mode)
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
        }
        if reference_mode == REFERENCE_POOL:
            out["opening_corr_reference"] = float(np.corrcoef(opening, self.reference_opening)[0, 1])
        out.update(self._shape_and_motion(fan, landmark_series(fan, "fan_"), visual,
                                          self.truth_fan, self.truth_series, self.truth_visual))
        return out

    def score_cross(self, frames: np.ndarray, reference_mode: Optional[str] = None) -> Dict[str, float]:
        """The numbers of a cross-driven output (driven by self.cross_driver), prefixed
        cross_: Sync-C, Sync-D and the AV offset with the driver's audio; cross_opening
        (ratio, spread ratio and correlation against the driver's opening, and the
        correlation with the edited frames' own) and, with the pool's reference, the
        opening's correlation with the references'; FAN's shape and motion metrics and
        SyncNet's visual distance against the driver, and those that compare frame with
        frame (mouth_metrics.LEAK) against the edited frame too, suffixed _edited.

        Args:
            reference_mode: the reference the output was edited with
                (stage1.REFERENCE_MODES); None: the check's.

        Raises:
            ValueError: an unusable reference_mode (_reference_mode).
        """
        reference_mode = self._reference_mode(reference_mode)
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
        }
        if reference_mode == REFERENCE_POOL:
            out["cross_opening_corr_reference"] = float(np.corrcoef(opening, self.reference_opening)[0, 1])
        series = landmark_series(fan, "fan_")
        driver = self._shape_and_motion(fan, series, visual, self.cross_fan, self.cross_series, self.cross_visual)
        edited = self._shape_and_motion(fan, series, visual, self.truth_fan, self.truth_series, self.truth_visual)
        out.update({f"cross_{key}": value for key, value in driver.items()})
        out.update({f"cross_{key}_edited": edited[key] for key in LEAK if key in edited})
        return out

    def edit(self, lips_encoder: torch.nn.Module, visual_editor: torch.nn.Module,
             reference_mode: Optional[str] = None, gain: Optional[MouthGain] = None) -> Dict[str, np.ndarray]:
        """The clip edited with the models (left in eval mode) self-driven ("self") and
        cross-driven ("cross"), each (T, 256, 256, 3) RGB uint8.

        Args:
            reference_mode: the editor's reference (stage1.REFERENCE_MODES), given to
                run_editor for both edits; None: the check's (self.reference_mode).
            gain: a gain on the driver's mouth (gain.mouth_gain), given to run_editor for
                both edits; None: none. Both drivers hold the same frames, so a z_lips
                gain is taken about the same mean in both.

        Raises:
            ValueError: an unusable reference_mode (_reference_mode).
        """
        reference_mode = self._reference_mode(reference_mode)
        return {
            name: run_editor(
                lips_encoder, visual_editor, self.clip, driver, self.references, self.editor_type,
                batch_size=self.batch_size, amp=self.amp, reference_mode=reference_mode, gain=gain,
            )
            for name, driver in (("self", self.driver), ("cross", self.cross_driver))
        }

    def score_edits(self, frames: Dict[str, np.ndarray], reference_mode: Optional[str] = None) -> Dict[str, float]:
        """score's keys of frames["self"] and score_cross's of frames["cross"] (edit's
        outputs), edited with reference_mode (None: the check's)."""
        metrics = self.score(frames["self"], reference_mode)
        metrics.update(self.score_cross(frames["cross"], reference_mode))
        return metrics

    def __call__(self, lips_encoder: torch.nn.Module, visual_editor: torch.nn.Module,
                 reference_mode: Optional[str] = None, gain: Optional[MouthGain] = None) -> Dict[str, float]:
        """Edit the clip self-driven and cross-driven with the models (left in eval mode)
        and score both: score's keys and score_cross's.

        Args:
            reference_mode: the editor's reference (stage1.REFERENCE_MODES), given to
                run_editor for both edits; None: the check's (self.reference_mode).
            gain: a gain on the driver's mouth (edit); None: none.

        Raises:
            ValueError: an unusable reference_mode (_reference_mode).
        """
        reference_mode = self._reference_mode(reference_mode)
        return self.score_edits(self.edit(lips_encoder, visual_editor, reference_mode, gain), reference_mode)


def build_parser() -> argparse.ArgumentParser:
    """The command line of main(); the clip's length and the editor's autocast default to
    the training config's (training.sync_val_frames, performance.amp), as the trainer runs
    the check."""
    from ..training.train_config import load_config

    defaults = load_config()
    parser = argparse.ArgumentParser(
        prog="python -m flash_lips.scripts.evaluation.validation",
        description="The Stage 1 trainer's per-epoch sync check (Stage1SyncValidation) on saved lips "
                    "encoders and visual editors, built once: for each pair and each reference, the "
                    "trainer's 'Sync:' log line, then every reading.",
    )
    parser.add_argument("--encoder", type=Path, nargs="+", required=True,
                        help="Lips encoder checkpoints (lips_encoder_*.pt), paired in order with --editor")
    parser.add_argument("--editor", type=Path, nargs="+", required=True,
                        help="Visual editor checkpoints (visual_editor_*.pt, or lipschange_*.pt; all of one "
                             "kind), paired in order with --encoder")
    parser.add_argument("--clip", type=Path, required=True,
                        help="The held-out clip (training.sync_val_clip), prepared with its blendshapes")
    parser.add_argument("--references", type=Path, required=True,
                        help="The trained character's directory (run.data_root/run.character), whose "
                             "reference pool supplies the references")
    parser.add_argument("--reference", nargs="+", choices=REFERENCE_MODES, default=[REFERENCE_POOL],
                        help=f"The editor's reference, one or more of: {REFERENCE_POOL} (a frame of the reference "
                             f"pool, as at inference and in the trainer's check), {REFERENCE_BLANKED} (the editor's "
                             f"input itself, the frame with its editor mask zeroed, as the cross samples of "
                             f"training.cross_reference={REFERENCE_BLANKED} take it; Stage 1 editors only). "
                             f"Default: {REFERENCE_POOL}")
    parser.add_argument("--max-frames", type=int, default=defaults.training.sync_val_frames,
                        help="Score the clip's first N frames (default: training.sync_val_frames, %(default)s)")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=defaults.performance.amp,
                        help="fp16 autocast of the editor, as training (default: performance.amp, %(default)s)")
    parser.add_argument("--device", help="cuda or cpu (default: cuda when available)")
    parser.add_argument("--out", type=Path,
                        help="Also write the readings here as JSON: the shared fields once, then a record per "
                             "pair and reference (and gain, with --gain-target)")
    parser.add_argument("--gain-target", nargs="+", choices=GAIN_TARGETS,
                        help="A sweep of gains on the driver's mouth (evaluation/gain.py): for each pair and "
                             "reference, the edit without a gain, then each of these targets at each of --gains. "
                             "mouth: the jaw and mouth blendshapes, jaw: jawOpen alone (both before the lips "
                             "encoder, not clipped; the mouth crop is not gained), z_lips: z_lips about its mean "
                             "over the driver's frames")
    parser.add_argument("--gains", type=float, nargs="+",
                        help=f"The gains of the sweep, each above 0; 1 is the edit without a gain, scored once "
                             f"(default: {' '.join(f'{g:g}' for g in MOUTH_GAIN_CONFIG.GAINS)})")
    parser.add_argument("--save-dir", type=Path,
                        help="Also write each edit's self- and cross-driven output here, as lossless .mkv with "
                             "the driver's audio")
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    """main()'s arguments (build_parser); args.gains is the sweep's gains, the config's
    when --gain-target is given without --gains.

    Raises:
        SystemExit: a usage error, as argparse gives it, also when --encoder and --editor
            differ in count (they are paired in order), --gains comes without
            --gain-target, or a gain is not above 0.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if len(args.encoder) != len(args.editor):
        parser.error(f"--encoder and --editor are paired in order, but there are {len(args.encoder)} encoders "
                     f"and {len(args.editor)} editors")
    if args.gains is not None and args.gain_target is None:
        parser.error("--gains are the gains of a sweep: give its targets with --gain-target")
    if args.gain_target is not None:
        args.gain_target = list(dict.fromkeys(args.gain_target))
        args.gains = list(dict.fromkeys(MOUTH_GAIN_CONFIG.GAINS if args.gains is None else args.gains))
        for target in args.gain_target:
            for value in args.gains:
                try:
                    check_gain(target, value)
                except ValueError as error:
                    parser.error(str(error))
    return args


def sweep_gains(targets: Optional[List[str]], values: Optional[List[float]], names: List[str]) -> List[MouthGain]:
    """The gains of a sweep (gain.mouth_gain), target by target, leaving out the gain of 1:
    every target's is the edit without a gain, which the sweep scores once. Empty without
    targets."""
    if not targets:
        return []
    return [mouth_gain(target, value, names) for target in targets for value in values if value != 1.0]


def _write_edits(save_dir: Path, stem: str, frames: Dict[str, np.ndarray], check: "Stage1SyncValidation") -> None:
    from .media import write_video

    save_dir.mkdir(parents=True, exist_ok=True)
    for name, driver in (("self", check.driver), ("cross", check.cross_driver)):
        write_video(save_dir / f"{stem}_{name}.mkv", frames[name], SYNC_CONFIG.FPS, driver.audio)


def _path_line(path: Dict[str, object]) -> str:
    """One line of a gained record's path readings."""
    out = path["output"]
    line = (f"  path: z_main spread x{path['z_main_spread_ratio']:.3f} (moved {path['z_main_change']:.3f}), "
            f"z_add x{path['z_add_spread_ratio']:.3f}, z_lips x{path['z_lips_spread_ratio']:.3f} "
            f"(moved {path['z_lips_change']:.3f}); output opening x{out['opening_ratio_over_ungained']:.3f}, "
            f"spread x{out['opening_std_ratio_over_ungained']:.3f}; cross opening "
            f"x{out['cross_opening_ratio_over_ungained']:.3f}, spread x{out['cross_opening_std_ratio_over_ungained']:.3f}")
    if "blendshapes" in path:
        reach = path["blendshapes"]
        line += (f"; frames past the training max {reach['frames_past_training_max']:.1%}, "
                 f"past {MOUTH_GAIN_CONFIG.BLENDSHAPE_SCALE_MAX:g} {reach['frames_past_scale']:.1%}")
    return line


def _editor_type(editors: List[Path]) -> str:
    """The one editor type (character_loader.editor_type_of) of the editor checkpoints.

    Raises:
        ValueError: a name tells no type, or the editors are of different types (a check
            gives every editor the input of one type).
    """
    from ..models.character_loader import editor_type_of

    types = {editor: editor_type_of(editor) for editor in editors}
    if len(set(types.values())) > 1:
        raise ValueError(f"The editors are of different types, {types}; score each type in its own run")
    return next(iter(types.values()))


def main(argv=None) -> None:
    """The trainer's sync check on saved checkpoints, built once: for each pair of
    checkpoints and each reference, the trainer's log line, then every reading; each pair
    is loaded, scored and freed before the next (python -m
    flash_lips.scripts.evaluation.validation --help). With --gain-target, for each pair and
    reference the edit without a gain and then each gain of the sweep, each gained record
    with its path into z_lips (gain.code_readings, blendshape_reach) and the output's
    opening over the ungained edit's (gain.output_response), and a table of them at the end.

    Raises:
        FileNotFoundError: a checkpoint is missing (checked before the check is built); with
            --gain-target, the clip's blendshape names, or the trained character's
            blendshapes, names or training split.
        ValueError: the editors are of different or unknown types, or a reference does not
            suit them (stage1.check_reference_mode); with --gain-target, the clip's names
            lack a target's channels.
    """
    import gc
    import json
    import time

    from ..models.flashlips_encoder import load_flashlips_encoder
    from ..models.visual_editor import load_checkpoint

    args = parse_args(argv)
    missing = [path for path in args.encoder + args.editor if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Checkpoints not found: {', '.join(str(path) for path in missing)}")
    editor_type = _editor_type(args.editor)
    for reference_mode in args.reference:
        check_reference_mode(reference_mode, editor_type)
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Built with the pool's reference, the check scores both references
    start = time.perf_counter()
    check = Stage1SyncValidation(
        args.clip, args.references, editor_type, max_frames=args.max_frames, device=device, amp=args.amp,
        reference_mode=REFERENCE_POOL if REFERENCE_POOL in args.reference else REFERENCE_BLANKED,
    )
    built = time.perf_counter() - start

    truth = check.ground_truth
    line = f"Ground truth: Sync-C={truth['sync_c']:.3f}"
    if "opening_corr_reference" in truth:
        line += (f"; the opening's r with reference={truth['opening_corr_reference']:.3f}, "
                 f"cross: {truth['cross_opening_corr_reference']:.3f}")
    print(line)
    print(f"Built in {built:.1f} s")

    report = {
        "editor_type": editor_type, "clip": str(args.clip), "references": str(args.references),
        "frames": len(check.clip), "pool": len(check.references), "amp": args.amp, "device": str(device),
        "ground_truth": truth, "build_s": built,
    }
    sweeping = args.gain_target is not None
    gains: List[MouthGain] = []
    training_max: Dict[str, float] = {}
    if sweeping:
        names = blendshape_names(args.clip)
        gains = sweep_gains(args.gain_target, args.gains, names)
        report["gain"] = sweep_definition(args.gain_target, args.gains, names, check.driver.blendshapes,
                                          args.references)
        if "training_range" in report["gain"]:
            training_max = {c: r["max"] for c, r in report["gain"]["training_range"]["channels"].items()}
    report["records"] = []

    def write_report():
        if args.out is not None:
            # Written after every record, so an interrupted run keeps the records it has
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for encoder_path, editor_path in zip(args.encoder, args.editor):
        editor = load_checkpoint(editor_path, device=device, load_optimizer=False).model
        encoder = load_flashlips_encoder(encoder_path, device=device, load_optimizer=False).model
        for reference_mode in args.reference:
            ungained_terms = lips_terms(encoder, check.driver, device, check.batch_size, args.amp) if sweeping else None
            ungained_metrics = None
            for gain in [None] + gains:
                start = time.perf_counter()
                frames = check.edit(encoder, editor, reference_mode, gain)
                metrics = check.score_edits(frames, reference_mode)
                scored = time.perf_counter() - start
                label = "ungained" if gain is None else gain.label
                if args.save_dir is not None:
                    _write_edits(args.save_dir, f"{editor_path.stem}_{reference_mode}_{label}", frames, check)
                del frames
                record = {"encoder": str(encoder_path), "editor": str(editor_path), "reference": reference_mode}
                if sweeping:
                    record["gain"] = None if gain is None else gain.describe()
                print(f"Sync ({editor_path.name}, reference {reference_mode}"
                      f"{', gain ' + label if sweeping else ''}): {sync_summary(metrics)}")
                for key in sorted(metrics):
                    print(f"  {key:<36} {metrics[key]: .4f}")
                if gain is None and sweeping:
                    ungained_metrics = metrics
                    record["codes"] = code_spreads(ungained_terms)
                    print("  codes: " + ", ".join(f"{k}={v:.4f}" for k, v in record["codes"].items()))
                elif gain is not None:
                    path = code_readings(ungained_terms, lips_terms(encoder, check.driver, device, check.batch_size,
                                                                    args.amp, gain))
                    if gain.on_blendshapes:
                        path["blendshapes"] = blendshape_reach(check.driver.blendshapes, gain, training_max)
                    path["output"] = output_response(metrics, ungained_metrics)
                    record["path"] = path
                    print(_path_line(path))
                print(f"The check (self- and cross-driven) took {scored:.1f} s", flush=True)
                record.update({"metrics": metrics, "check_s": scored})
                report["records"].append(record)
                write_report()
        del encoder, editor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if sweeping:
        print(sweep_table(report["records"]))
    if args.out is not None:
        logger.info("Readings written to %s", args.out)


def sweep_table(records: List[Dict[str, object]]) -> str:
    """The sweep's records one per line: the gain, how far it gets into z_main and z_lips
    (spread ratios), and the output's opening and spread over the ungained edit's,
    self- and cross-driven, with the cross-driven Sync-C."""
    lines = [f"{'editor':<28} {'reference':<9} {'gain':<14} {'z_main':>7} {'z_lips':>7} {'open':>7} {'spread':>7} "
             f"{'x open':>7} {'x sprd':>7} {'x SyncC':>7}"]
    for record in records:
        gain = record.get("gain")
        label = "ungained" if gain is None else f"{gain['target']}_x{gain['value']:g}"
        if "path" in record:
            path, out = record["path"], record["path"]["output"]
            ratios = [path["z_main_spread_ratio"], path["z_lips_spread_ratio"], out["opening_ratio_over_ungained"],
                      out["opening_std_ratio_over_ungained"], out["cross_opening_ratio_over_ungained"],
                      out["cross_opening_std_ratio_over_ungained"]]
        else:
            ratios = [1.0] * 6
        cells = " ".join(f"{r:>7.3f}" for r in ratios)
        lines.append(f"{Path(record['editor']).stem[:28]:<28} {record['reference']:<9} {label:<14} {cells} "
                     f"{record['metrics']['cross_sync_c']:>7.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
    main()
