"""
Tests of the gain on the driver's mouth (scripts/evaluation/gain.py, stage1.run_editor's
gain, the sync check's gain sweep) and of the jaw against the crop's bottom edge
(scripts/evaluation/crop_margin.py). Synthetic inputs, CPU only.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG
from flash_lips.scripts.data.config import FILES
from flash_lips.scripts.evaluation import crop_margin as CM
from flash_lips.scripts.evaluation import gain as G
from flash_lips.scripts.evaluation.clip import load_clip
from flash_lips.scripts.evaluation.config import CROP_MARGIN_CONFIG, MOUTH_GAIN_CONFIG
from flash_lips.scripts.evaluation.stage1 import (Driver, driver_z_lips, lips_terms, run_editor, self_driver)
from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG
from flash_lips.scripts.tests.test_evaluation import (POOL_CODES, SYNC_CHECK_FRAMES, _CornerEditor, _CornerEncoder,
                                                      _fake_clip, _MaskedPassThrough, _RecordingEncoder,
                                                      _sync_check_dirs)
from flash_lips.scripts.tools.make_synthetic_character import MEDIAPIPE_BLENDSHAPE_NAMES as NAMES

CPU = torch.device("cpu")
BS = FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM
# The ticket's channels as MediaPipe names them: jawOpen, mouthFunnel, mouthPucker and both
# sides of mouthStretch, mouthLowerDown and mouthUpperUp
TICKET_CHANNELS = {"jawOpen", "mouthFunnel", "mouthPucker"} | {
    f"{stem}{side}" for stem in ("mouthStretch", "mouthLowerDown", "mouthUpperUp") for side in ("Left", "Right")}


def _write_names(directory: Path, names=NAMES) -> None:
    (directory / FILES.LANDMARKS_DIR / FILES.BLENDSHAPE_NAMES_FILE).write_text(json.dumps(list(names)))


def _clip_with_names(tmp_path, n=5):
    directory = _fake_clip(tmp_path / "c", list(range(n)), n)
    _write_names(directory)
    return load_clip(directory, with_blendshapes=True)


class _ZRecordingEditor(_MaskedPassThrough):
    """_MaskedPassThrough that also records the z_lips it gets."""

    def __init__(self):
        super().__init__()
        self.z_lips = []

    def forward(self, target_masked, reference, z_lips):
        self.z_lips.append(z_lips.clone())
        return super().forward(target_masked, reference, z_lips)


class _TermEncoder(torch.nn.Module):
    """A lips encoder with both terms: z_main is jawOpen in its first channel, z_add the
    driving frame's corner pixel."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.jaw = NAMES.index("jawOpen")

    def branches(self, blendshapes, frames, mask):
        z_main = torch.zeros(len(blendshapes), 3)
        z_main[:, 0] = blendshapes[:, self.jaw]
        return z_main, frames[:, :, 0, 0]

    def forward(self, blendshapes, frames, mask):
        z_main, z_add = self.branches(blendshapes, frames, mask)
        return z_main + z_add


# --------------------------------------------------------------------------- the gain

class TestGainDefinition:
    @pytest.mark.parametrize("value", [0, -1.0, float("nan"), float("inf"), "wide", None])
    def test_a_gain_not_above_zero_is_refused(self, value):
        with pytest.raises(ValueError, match="above 0"):
            G.mouth_gain(G.GAIN_Z_LIPS, value)

    def test_an_unknown_target_is_refused(self):
        with pytest.raises(ValueError, match="target must be one of"):
            G.mouth_gain("lips", 1.5, NAMES)
        with pytest.raises(ValueError, match="target must be one of"):
            G.MouthGain("lips", 1.5)

    def test_the_mouth_target_is_the_tickets_channels(self):
        gain = G.mouth_gain(G.GAIN_MOUTH, 1.5, NAMES)
        assert set(gain.channels) == TICKET_CHANNELS
        assert [NAMES[c] for c in gain.columns] == list(gain.channels)
        assert list(gain.columns) == sorted(gain.columns)  # column order
        assert gain.width == len(NAMES) and gain.on_blendshapes

    def test_the_jaw_target_is_jaw_open_alone(self):
        gain = G.mouth_gain(G.GAIN_JAW, 2.0, NAMES)
        assert gain.channels == ("jawOpen",) and gain.columns == (NAMES.index("jawOpen"),)

    def test_the_z_lips_target_has_no_channels(self):
        gain = G.mouth_gain(G.GAIN_Z_LIPS, 2.0)
        assert gain.channels == () and not gain.on_blendshapes and gain.label == "z_lips_x2"

    def test_a_blendshape_gain_needs_the_names(self):
        with pytest.raises(ValueError, match="names"):
            G.mouth_gain(G.GAIN_MOUTH, 1.5)
        with pytest.raises(ValueError, match="mouth_gain"):
            G.MouthGain(G.GAIN_JAW, 1.5)

    def test_names_without_a_tickets_channel_are_refused(self):
        names = [n for n in NAMES if not n.startswith("mouthStretch")]
        with pytest.raises(ValueError, match=r"mouthStretch\*"):
            G.mouth_gain(G.GAIN_MOUTH, 1.5, names)

    def test_patterns_are_case_sensitive(self):
        assert G.resolve_channels(("jawopen",), ["jawopen", "jawOpen"]) == ("jawopen",)

    def test_the_names_are_read_from_the_character(self, tmp_path):
        clip = _clip_with_names(tmp_path)
        assert G.blendshape_names(clip.directory) == NAMES
        (clip.directory / FILES.LANDMARKS_DIR / FILES.BLENDSHAPE_NAMES_FILE).unlink()
        with pytest.raises(FileNotFoundError, match="extract_blendshapes"):
            G.blendshape_names(clip.directory)


class TestApplyingTheGain:
    def test_only_the_gains_channels_are_multiplied_and_nothing_is_clipped(self):
        values = np.full((3, BS), 0.8, dtype=np.float32)
        gain = G.mouth_gain(G.GAIN_MOUTH, 2.0, NAMES)
        out = gain.blendshapes(values)
        columns = list(gain.columns)
        np.testing.assert_allclose(out[:, columns], 1.6)  # past MediaPipe's scale of 1, kept
        others = [c for c in range(BS) if c not in columns]
        np.testing.assert_array_equal(out[:, others], values[:, others])
        np.testing.assert_array_equal(values, np.float32(0.8))  # a copy

    def test_blendshapes_of_another_width_are_refused(self):
        with pytest.raises(ValueError, match="52"):
            G.mouth_gain(G.GAIN_JAW, 2.0, NAMES).blendshapes(np.zeros((3, 40), dtype=np.float32))

    def test_the_z_lips_gain_widens_about_the_mean(self):
        z = torch.randn(30, 8, generator=torch.Generator().manual_seed(0)) + 5.0
        out = G.mouth_gain(G.GAIN_Z_LIPS, 1.5).z_lips(z)
        torch.testing.assert_close(out.mean(0), z.mean(0))
        assert G.spread(out.numpy()) == pytest.approx(1.5 * G.spread(z.numpy()), rel=1e-5)

    def test_a_blendshape_gain_leaves_z_lips_and_a_z_lips_gain_the_blendshapes(self):
        z = torch.randn(4, 8)
        assert torch.equal(G.mouth_gain(G.GAIN_MOUTH, 2.0, NAMES).z_lips(z), z)
        values = np.random.RandomState(0).rand(4, BS).astype(np.float32)
        np.testing.assert_array_equal(G.mouth_gain(G.GAIN_Z_LIPS, 2.0).blendshapes(values), values)


def _reference_character(directory: Path, blendshapes: np.ndarray, train_rows) -> Path:
    (directory / FILES.LANDMARKS_DIR).mkdir(parents=True, exist_ok=True)
    np.save(directory / FILES.LANDMARKS_DIR / FILES.BLENDSHAPES_FILE, blendshapes)
    _write_names(directory)
    split = directory / FILES.STAGE1_DIR / FILES.SPLITS_DIR / FILES.TRAIN_SPLIT
    split.parent.mkdir(parents=True, exist_ok=True)
    split.write_text("\n".join(str(r) for r in train_rows))
    return directory


class TestRange:
    def test_the_training_range_reads_the_training_split_only(self, tmp_path):
        jaw = NAMES.index("jawOpen")
        blendshapes = np.zeros((6, BS), dtype=np.float32)
        blendshapes[:, jaw] = [0.1, 0.2, 0.9, 0.3, 0.4, 0.95]  # rows 2 and 5 are not training frames
        character = _reference_character(tmp_path / "char", blendshapes, [0, 1, 3, 4])
        out = G.training_range(character, ["jawOpen"])
        assert out["frames"] == 4
        reading = out["channels"]["jawOpen"]
        assert reading["min"] == pytest.approx(0.1) and reading["max"] == pytest.approx(0.4)
        assert reading[f"p{MOUTH_GAIN_CONFIG.RANGE_PERCENTILE:g}"] <= reading["max"]

    def test_a_missing_split_or_channel_is_refused(self, tmp_path):
        character = _reference_character(tmp_path / "char", np.zeros((3, BS), dtype=np.float32), [0, 1])
        with pytest.raises(ValueError, match="no channels"):
            G.training_range(character, ["jawWide"])
        (character / FILES.STAGE1_DIR / FILES.SPLITS_DIR / FILES.TRAIN_SPLIT).unlink()
        with pytest.raises(FileNotFoundError, match="Training split"):
            G.training_range(character, ["jawOpen"])

    def test_the_reach_counts_frames_past_the_training_max_and_past_the_scale(self):
        jaw = NAMES.index("jawOpen")
        blendshapes = np.zeros((4, BS), dtype=np.float32)
        blendshapes[:, jaw] = [0.1, 0.3, 0.45, 0.6]
        reach = G.blendshape_reach(blendshapes, G.mouth_gain(G.GAIN_JAW, 2.0, NAMES), {"jawOpen": 0.5})
        assert reach["frames_past_training_max"] == pytest.approx(0.75)  # 0.6, 0.9, 1.2
        assert reach["frames_past_scale"] == pytest.approx(0.25)  # 1.2
        assert reach["max"]["jawOpen"] == pytest.approx(1.2)
        with pytest.raises(ValueError, match="does not multiply"):
            G.blendshape_reach(blendshapes, G.mouth_gain(G.GAIN_Z_LIPS, 2.0), {"jawOpen": 0.5})

    def test_the_sweeps_definition_says_where_each_gain_enters(self, tmp_path):
        character = _reference_character(tmp_path / "char", np.full((3, BS), 0.2, dtype=np.float32), [0, 1, 2])
        driver = np.full((4, BS), 0.1, dtype=np.float32)
        out = G.sweep_definition([G.GAIN_MOUTH, G.GAIN_Z_LIPS], [1.0, 2.0], NAMES, driver, character)
        assert "mouth crop" in out["targets"][G.GAIN_MOUTH]["path"] and "not clipped" in out["targets"]["mouth"]["path"]
        assert out["targets"][G.GAIN_Z_LIPS]["channels"] == []
        assert set(out["training_range"]["channels"]) == TICKET_CHANNELS == set(out["driver_range"])
        with pytest.raises(ValueError, match="above 0"):
            G.sweep_definition([G.GAIN_MOUTH], [0.0], NAMES, driver, character)


class TestReadings:
    def test_a_gain_that_widens_a_term_and_one_that_turns_it(self):
        rng = np.random.RandomState(0)
        z = rng.randn(50, 4)
        rotation = np.linalg.qr(rng.randn(4, 4))[0]
        ungained = {"z_main": z, "z_add": z, "z_lips": z}
        gained = {"z_main": 2.0 * z, "z_add": z, "z_lips": z @ rotation}
        out = G.code_readings(ungained, gained)
        assert out["z_main_spread_ratio"] == pytest.approx(2.0)
        assert out["z_add_spread_ratio"] == pytest.approx(1.0) and out["z_add_change"] == 0.0
        assert out["z_lips_spread_ratio"] == pytest.approx(1.0, abs=0.15) and out["z_lips_change"] > 0.5

    def test_a_term_that_does_not_move_is_refused(self):
        z = np.ones((5, 3))
        with pytest.raises(ValueError, match="z_main"):
            G.code_readings({"z_main": z, "z_add": z, "z_lips": z}, {"z_main": z, "z_add": z, "z_lips": z})

    def test_the_output_response_is_read_against_the_ungained_edit(self):
        ungained = {key: 0.8 for key in G.RESPONSE_KEYS}
        gained = {key: 1.0 for key in G.RESPONSE_KEYS}
        assert G.output_response(gained, ungained) == {f"{k}_over_ungained": pytest.approx(1.25)
                                                         for k in G.RESPONSE_KEYS}


# --------------------------------------------------------------------------- the editor under a gain

class TestRunEditorGain:
    def test_the_editor_gets_z_lips_widened_about_the_clips_mean(self, tmp_path):
        clip = _clip_with_names(tmp_path)
        pool = np.full((1, 256, 256, 3), 200, dtype=np.uint8)
        plain, gained = _ZRecordingEditor(), _ZRecordingEditor()
        run_editor(_RecordingEncoder(), plain, clip, self_driver(clip), pool, "stage1", batch_size=2)
        run_editor(_RecordingEncoder(), gained, clip, self_driver(clip), pool, "stage1", batch_size=2,
                   gain=G.mouth_gain(G.GAIN_Z_LIPS, 2.0))
        z, z_gained = torch.cat(plain.z_lips), torch.cat(gained.z_lips)
        mean = z.mean(0, keepdim=True)  # over the clip's 5 frames, not the batch of 2
        torch.testing.assert_close(z_gained, mean + 2.0 * (z - mean))

    def test_the_encoder_gets_the_gained_blendshapes_and_the_same_crop(self, tmp_path):
        clip = _clip_with_names(tmp_path)
        pool = np.full((1, 256, 256, 3), 200, dtype=np.uint8)
        plain, gained = _RecordingEncoder(), _RecordingEncoder()
        gain = G.mouth_gain(G.GAIN_MOUTH, 1.5, NAMES)
        run_editor(plain, _MaskedPassThrough(), clip, self_driver(clip), pool, "stage1", batch_size=2)
        run_editor(gained, _MaskedPassThrough(), clip, self_driver(clip), pool, "stage1", batch_size=2, gain=gain)
        np.testing.assert_allclose(torch.cat([c[0] for c in gained.calls]).numpy(), gain.blendshapes(clip.blendshapes))
        for i in (1, 2):  # the frames and the masks the mouth crop is cut with
            assert torch.equal(torch.cat([c[i] for c in gained.calls]), torch.cat([c[i] for c in plain.calls]))

    def test_a_driver_of_another_length_is_refused(self, tmp_path):
        clip = _clip_with_names(tmp_path)
        short = Driver(clip.frames[:-1], clip.landmarks[:-1], clip.blendshapes[:-1], clip.audio, "short", clip.crop)
        with pytest.raises(ValueError, match="one driver frame per clip frame"):
            run_editor(_RecordingEncoder(), _MaskedPassThrough(), clip, short,
                       np.zeros((1, 256, 256, 3), dtype=np.uint8), "stage1")


class TestLipsTerms:
    """The real lips encoder's two terms, as lips_terms reads them."""

    @pytest.fixture
    def encoder(self):
        from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder

        torch.manual_seed(0)
        return FlashLipsEncoder().eval()

    def test_the_terms_sum_to_the_z_lips_the_editor_gets(self, tmp_path, encoder):
        clip = _clip_with_names(tmp_path)
        driver = self_driver(clip)
        for gain in (None, G.mouth_gain(G.GAIN_MOUTH, 1.5, NAMES), G.mouth_gain(G.GAIN_Z_LIPS, 1.5)):
            terms = lips_terms(encoder, driver, CPU, batch_size=2, gain=gain)
            z_lips = driver_z_lips(encoder, driver, CPU, batch_size=2, gain=gain).numpy()
            np.testing.assert_allclose(terms["z_lips"], z_lips, atol=1e-5)
            if gain is None or gain.on_blendshapes:
                np.testing.assert_allclose(terms["z_main"] + terms["z_add"], z_lips, atol=1e-5)

    def test_a_blendshape_gain_reaches_z_main_only_and_a_z_lips_gain_z_lips_only(self, tmp_path, encoder):
        clip = _clip_with_names(tmp_path)
        driver = self_driver(clip)
        plain = lips_terms(encoder, driver, CPU)
        jaw = G.code_readings(plain, lips_terms(encoder, driver, CPU, gain=G.mouth_gain(G.GAIN_JAW, 2.0, NAMES)))
        assert jaw["z_add_spread_ratio"] == pytest.approx(1.0) and jaw["z_add_change"] == 0.0
        assert jaw["z_main_change"] > 0
        z = G.code_readings(plain, lips_terms(encoder, driver, CPU, gain=G.mouth_gain(G.GAIN_Z_LIPS, 2.0)))
        assert z["z_lips_spread_ratio"] == pytest.approx(2.0, rel=1e-5)
        assert z["z_main_change"] == 0.0 and z["z_add_change"] == 0.0

    def test_z_main_is_normalised_whatever_the_blendshapes_gain(self, encoder):
        """The MLP's last LayerNorm: before its scale and shift, every z_main has mean 0 and
        spread 1 over its channels, so a gain on the blendshapes turns z_main and cannot
        lengthen it."""
        norm = encoder.blendshape_mlp[-1]
        assert isinstance(norm, torch.nn.LayerNorm)
        with torch.no_grad():  # a trained scale and shift, not the identity of a fresh one
            norm.weight.uniform_(0.5, 2.0)
            norm.bias.normal_()
        x = torch.rand(6, BS)
        for g in (1.0, 2.0, 10.0):
            with torch.no_grad():
                z_main, _ = encoder.branches(g * x, torch.rand(6, 3, 256, 256), _box_mask(6))
            unit = (z_main - norm.bias) / norm.weight
            torch.testing.assert_close(unit.mean(1), torch.zeros(6), atol=1e-5, rtol=0)
            torch.testing.assert_close(unit.var(1, unbiased=False), torch.ones(6), atol=1e-3, rtol=0)

    def test_branches_need_the_mouth_mask(self, encoder):
        with pytest.raises(ValueError, match="mouth_mask is required"):
            encoder.branches(torch.rand(1, BS), torch.rand(1, 3, 256, 256), None)


def _box_mask(n: int) -> torch.Tensor:
    mask = torch.zeros(n, 1, 256, 256)
    mask[:, :, 160:220, 80:176] = 1.0
    return mask


# --------------------------------------------------------------------------- the sync check under a gain

def _gain_dirs(tmp_path, monkeypatch):
    """_sync_check_dirs' clip and character, with blendshape names, small jawOpen values in
    the clip, and blendshapes and a training split in the character."""
    clip_dir, character = _sync_check_dirs(tmp_path, monkeypatch, POOL_CODES)
    _write_names(clip_dir)
    blendshapes = np.zeros((SYNC_CHECK_FRAMES, BS), dtype=np.float32)
    blendshapes[:, NAMES.index("jawOpen")] = np.random.RandomState(2).uniform(0.0, 0.2, SYNC_CHECK_FRAMES)
    np.save(clip_dir / FILES.LANDMARKS_DIR / FILES.BLENDSHAPES_FILE, blendshapes)
    _reference_character(character, np.random.RandomState(3).uniform(0, 0.15, (200, BS)).astype(np.float32),
                         range(150))
    return clip_dir, character


class TestSyncCheckGain:
    def test_without_a_gain_the_check_is_as_before(self, tmp_path, monkeypatch):
        from flash_lips.scripts.evaluation import validation

        check = validation.Stage1SyncValidation(*_gain_dirs(tmp_path, monkeypatch), "stage1")
        plain = check(_CornerEncoder(), _CornerEditor("driver"))
        assert check(_CornerEncoder(), _CornerEditor("driver"), gain=None) == pytest.approx(plain, nan_ok=True)
        frames = check.edit(_CornerEncoder(), _CornerEditor("driver"))
        assert set(frames) == {"self", "cross"}
        assert check.score_edits(frames) == pytest.approx(plain, nan_ok=True)

    def test_an_editor_that_follows_z_lips_widens_with_a_z_lips_gain(self, tmp_path, monkeypatch):
        from flash_lips.scripts.evaluation import validation

        check = validation.Stage1SyncValidation(*_gain_dirs(tmp_path, monkeypatch), "stage1")
        plain = check(_CornerEncoder(), _CornerEditor("driver"))
        gained = check(_CornerEncoder(), _CornerEditor("driver"), gain=G.mouth_gain(G.GAIN_Z_LIPS, 1.25))
        response = G.output_response(gained, plain)
        # The corner code is the opening; rounding to 8 bits leaves a little
        assert response["opening_std_ratio_over_ungained"] == pytest.approx(1.25, abs=0.02)
        assert response["cross_opening_std_ratio_over_ungained"] == pytest.approx(1.25, abs=0.02)
        assert response["opening_ratio_over_ungained"] == pytest.approx(1.0, abs=0.02)

    def test_a_blendshape_gain_does_not_reach_an_encoder_that_ignores_blendshapes(self, tmp_path, monkeypatch):
        from flash_lips.scripts.evaluation import validation

        clip_dir, character = _gain_dirs(tmp_path, monkeypatch)
        check = validation.Stage1SyncValidation(clip_dir, character, "stage1")
        plain = check(_CornerEncoder(), _CornerEditor("driver"))
        gained = check(_CornerEncoder(), _CornerEditor("driver"),
                       gain=G.mouth_gain(G.GAIN_MOUTH, 2.0, G.blendshape_names(clip_dir)))
        assert gained == pytest.approx(plain, nan_ok=True)


class TestSweepCommandLine:
    BASE = ["--encoder", "e.pt", "--editor", "visual_editor_x.pt", "--clip", "c", "--references", "r"]

    def test_the_gains_default_to_the_configs(self):
        from flash_lips.scripts.evaluation.validation import parse_args

        args = parse_args(self.BASE + ["--gain-target", "jaw", "z_lips"])
        assert args.gains == list(MOUTH_GAIN_CONFIG.GAINS) and args.gain_target == ["jaw", "z_lips"]
        assert parse_args(self.BASE).gain_target is None

    def test_gains_without_a_target_are_refused(self, capsys):
        from flash_lips.scripts.evaluation.validation import parse_args

        with pytest.raises(SystemExit):
            parse_args(self.BASE + ["--gains", "1.5"])
        assert "--gain-target" in capsys.readouterr().err

    @pytest.mark.parametrize("value", ["0", "-1"])
    def test_a_gain_not_above_zero_is_refused(self, value, capsys):
        from flash_lips.scripts.evaluation.validation import parse_args

        with pytest.raises(SystemExit):
            parse_args(self.BASE + ["--gain-target", "mouth", "--gains", "1", value])
        assert "above 0" in capsys.readouterr().err

    def test_an_unknown_target_is_refused(self, capsys):
        from flash_lips.scripts.evaluation.validation import parse_args

        with pytest.raises(SystemExit):
            parse_args(self.BASE + ["--gain-target", "lips"])
        assert "invalid choice" in capsys.readouterr().err

    def test_the_sweep_leaves_out_the_gain_of_one(self):
        from flash_lips.scripts.evaluation.validation import sweep_gains

        gains = sweep_gains(["mouth", "z_lips"], [1.0, 1.5, 2.0], NAMES)
        assert [g.label for g in gains] == ["mouth_x1.5", "mouth_x2", "z_lips_x1.5", "z_lips_x2"]
        assert sweep_gains(None, None, NAMES) == []

    def test_one_build_scores_every_gain(self, tmp_path, monkeypatch, capsys):
        """The command with stub checkpoints: the shared fields once, the ungained record,
        then a record per target and gain with its path into z_lips; the outputs saved."""
        from types import SimpleNamespace

        from flash_lips.scripts.evaluation import validation
        from flash_lips.scripts.models import flashlips_encoder, visual_editor

        clip_dir, character = _gain_dirs(tmp_path, monkeypatch)
        monkeypatch.setattr(visual_editor, "load_checkpoint",
                            lambda *a, **k: SimpleNamespace(model=_CornerEditor("driver")))
        monkeypatch.setattr(flashlips_encoder, "load_flashlips_encoder",
                            lambda *a, **k: SimpleNamespace(model=_TermEncoder()))
        encoder, editor = tmp_path / "lips_encoder_best.pt", tmp_path / "visual_editor_best.pt"
        encoder.touch()
        editor.touch()
        out, videos = tmp_path / "sweep.json", tmp_path / "videos"
        validation.main(["--encoder", str(encoder), "--editor", str(editor), "--clip", str(clip_dir),
                         "--references", str(character), "--max-frames", str(SYNC_CHECK_FRAMES), "--device", "cpu",
                         "--gain-target", "jaw", "z_lips", "--gains", "1", "1.25", "2", "--out", str(out),
                         "--save-dir", str(videos)])
        report = json.loads(out.read_text())
        assert report["gain"]["values"] == [1.0, 1.25, 2.0]
        assert report["gain"]["targets"]["jaw"]["channels"] == ["jawOpen"]
        assert report["gain"]["training_range"]["frames"] == 150
        records = report["records"]
        assert [r["gain"] and (r["gain"]["target"], r["gain"]["value"]) for r in records] == [
            None, ("jaw", 1.25), ("jaw", 2.0), ("z_lips", 1.25), ("z_lips", 2.0)]
        assert set(records[0]["codes"]) == {"z_main_spread", "z_add_spread", "z_lips_spread"}
        jaw, z_lips = records[2]["path"], records[4]["path"]
        # z_main is jawOpen itself here, z_add the corner pixel
        assert jaw["z_main_spread_ratio"] == pytest.approx(2.0, rel=1e-5)
        assert jaw["z_add_spread_ratio"] == pytest.approx(1.0) and 1.0 < jaw["z_lips_spread_ratio"] < 2.0
        assert jaw["blendshapes"]["max"]["jawOpen"] > 0.2
        assert z_lips["z_lips_spread_ratio"] == pytest.approx(2.0, rel=1e-5) and z_lips["z_main_change"] == 0.0
        assert "blendshapes" not in z_lips
        assert set(records[1]["path"]["output"]) == {f"{k}_over_ungained" for k in G.RESPONSE_KEYS}
        for label in ("ungained", "jaw_x1.25", "jaw_x2", "z_lips_x1.25", "z_lips_x2"):
            for driver in ("self", "cross"):
                assert (videos / f"visual_editor_best_pool_{label}_{driver}.mkv").is_file()
        assert "z_lips_x2" in capsys.readouterr().out


# --------------------------------------------------------------------------- the jaw against the crop

def _margin_landmarks():
    """Four frames: jaw points at row 240, lip points at 200 and the inner-lip gaps 5, 20,
    10 and 30; frame 1's chin at 252 (below 250, in the crop), frame 2's jaw at 260
    (outside), frame 3's lowest lip point at 251."""
    lm = np.zeros((4, PIPELINE_CONFIG.N_LANDMARKS, 2))
    lm[:, list(CM.LIP_POINTS), 1] = 200.0
    lm[:, list(CM.JAW_POINTS), 1] = 240.0
    lm[:, PIPELINE_CONFIG.LOWER_LIP_CENTER_IDX, 1] = 200.0 + np.array([5.0, 20.0, 10.0, 30.0])
    lm[1, PIPELINE_CONFIG.BOTTOM_CHIN_INDEX, 1] = 252.0
    lm[2, PIPELINE_CONFIG.CHIN_LANDMARKS_START, 1] = 260.0
    lm[3, PIPELINE_CONFIG.MOUTH_ALL_START, 1] = 251.0
    return lm


class TestCropMargin:
    def test_the_jaw_and_lips_against_a_row_and_the_crop_edge(self):
        out = CM.crop_margin(_margin_landmarks(), 256, row=250.0, widest=3, wide_fraction=0.5, frames=[10, 11, 12, 13])
        assert out["jaw_below_row"] == 0.5 and out["jaw_outside_crop"] == 0.25
        assert out["lips_below_row"] == 0.25 and out["lips_outside_crop"] == 0.0
        assert out["jaw_lowest_row"]["p100"] == 260.0 and out["jaw_lowest_row"]["p0"] == 240.0
        assert [w["frame"] for w in out["widest"]] == [13, 11, 12]
        assert out["widest"][0] == {"frame": 13, "gap": 30.0, "jaw_lowest_row": 240.0, "lips_lowest_row": 251.0}
        wide = out["wide"]
        assert wide["frames"] == 2 and wide["min_gap"] == 20.0
        assert wide["jaw_below_row"] == 0.5 and wide["lips_below_row"] == 0.5 and wide["jaw_outside_crop"] == 0.0

    def test_the_default_row_is_the_audits(self):
        out = CM.crop_margin(_margin_landmarks(), 256)
        assert out["row"] == 256 - CROP_MARGIN_CONFIG.JAW_ROWS_ABOVE_EDGE == 250.0 and len(out["widest"]) == 4
        assert CM.crop_margin(_margin_landmarks(), 320)["row"] == 320 - CROP_MARGIN_CONFIG.JAW_ROWS_ABOVE_EDGE

    def test_a_constant_jaw_has_no_correlation(self):
        lm = _margin_landmarks()
        lm[:, list(CM.JAW_POINTS), 1] = 240.0
        assert CM.crop_margin(lm, 256)["gap_jaw_corr"] is None

    def test_unusable_inputs_are_refused(self):
        with pytest.raises(ValueError, match="landmarks"):
            CM.crop_margin(np.zeros((3, 68, 2)), 256)
        with pytest.raises(ValueError, match="frame numbers"):
            CM.crop_margin(_margin_landmarks(), 256, frames=[0, 1])
        with pytest.raises(ValueError, match="wide_fraction"):
            CM.crop_margin(_margin_landmarks(), 256, wide_fraction=0.0)

    def test_a_character_is_read_by_its_frames_and_their_size(self, tmp_path):
        directory = tmp_path / "char"
        (directory / FILES.FRAMES_DIR).mkdir(parents=True)
        (directory / FILES.LANDMARKS_DIR).mkdir()
        for stem in (1, 3):
            Image.fromarray(np.zeros((128, 128, 3), dtype=np.uint8)).save(
                directory / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(stem))
        lm = np.concatenate([_margin_landmarks(), _margin_landmarks()[:1]])  # 5 rows, frames 1 and 3 kept
        np.save(directory / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE, lm)
        out = CM.character_margin(directory, widest=2)
        assert out["crop_size"] == 128 and out["frames"] == 2
        assert out["jaw_outside_crop"] == 1.0  # every jaw point lies past row 128
        assert [w["frame"] for w in out["widest"]] == [3, 1]  # gaps 30 and 20

    def test_a_character_without_landmarks_is_refused(self, tmp_path):
        (tmp_path / "char" / FILES.FRAMES_DIR).mkdir(parents=True)
        with pytest.raises(FileNotFoundError, match="Landmarks not found"):
            CM.character_margin(tmp_path / "char")

    def test_the_command_writes_every_character(self, tmp_path, capsys):
        directory = tmp_path / "char"
        (directory / FILES.FRAMES_DIR).mkdir(parents=True)
        (directory / FILES.LANDMARKS_DIR).mkdir()
        for stem in range(4):
            Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8)).save(
                directory / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(stem))
        np.save(directory / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE, _margin_landmarks())
        CM.main([str(directory), "--out", str(tmp_path / "m.json")])
        report = json.loads((tmp_path / "m.json").read_text())
        assert len(report["characters"]) == 1 and report["characters"][0]["jaw_below_row"] == 0.5
        assert "jaw below row 250" in capsys.readouterr().out
