"""
Tests for the crop a character's frames are cut with (data/crop.py): the template's
placement and its record in metadata.json, the face extractor's placed templates, the
placement's fit (evaluation/alignment.py placement), the pixel sizes that follow the
face's scale (masks, the fixed hole's shape), a crop of another size through the latents,
the dataset and the editor, and the crop's record and check in checkpoints
(models/provenance.py).
"""

import json
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from flash_lips.scripts.data.config import (
    CONFIG as PIPELINE_CONFIG,
    FACE_ALIGNMENT_FIVE_POINTS,
    FACE_ALIGNMENT_STABLE_POINTS,
    FileNames as FILES,
)
from flash_lips.scripts.data.crop import (
    CANONICAL_LANDMARKS_5_NORMALIZED,
    CROP_KEY,
    Crop,
    Placement,
    base_template,
    character_crop,
    crop_of_metadata,
    scaled_px,
)
from flash_lips.scripts.data.editor_mask_files import region_files
from flash_lips.scripts.models.config import VISUAL_EDITOR_CONFIG
from flash_lips.scripts.models.editor_mask import EDITOR_MASK_FIXED, FIXED_REGIONS
from flash_lips.scripts.models.provenance import ALLOW_UNRECORDED_CROP_FLAG, check_crop, crop_record
from flash_lips.scripts.tools.make_synthetic_character import _landmarks as synthetic_landmarks
from flash_lips.scripts.tools.make_synthetic_character import make_character
from flash_lips.scripts.training.mask_generator import MaskGenerator, editor_region

SIZE = PIPELINE_CONFIG.DEFAULT_FACE_SIZE
FRAMES = 24
NAME = "synth"
CPU = torch.device("cpu")
DEFAULT_CROP = Crop.placed(PIPELINE_CONFIG.DEFAULT_FACE_ALIGNMENT, SIZE)
# Framing A's kind of placement: a smaller face, moved up
SMALLER = Placement(scale=0.8, offset=(0.02, -0.12))


def _face_landmarks(n: int = 6) -> np.ndarray:
    """(n, 106, 2) synthetic landmarks, the mouth opening from closed to wide."""
    return np.stack([synthetic_landmarks(opening) for opening in np.linspace(0.0, 1.0, n)]).astype(np.float64)


# --------------------------------------------------------------------------- the placement


class TestPlacement:
    def test_the_default_placement_leaves_both_templates_bit_for_bit(self):
        for alignment in (FACE_ALIGNMENT_FIVE_POINTS, FACE_ALIGNMENT_STABLE_POINTS):
            template = base_template(alignment)
            placed = Placement().apply(template)
            assert placed.dtype == template.dtype
            np.testing.assert_array_equal(placed, template)

    def test_a_placement_scales_about_the_centre_and_moves(self):
        placed = SMALLER.apply(np.array([[0.5, 0.5], [1.0, 0.0]]))
        np.testing.assert_allclose(placed, [[0.52, 0.38], [0.92, -0.02]])
        np.testing.assert_allclose(SMALLER.invert(placed), [[0.5, 0.5], [1.0, 0.0]])

    def test_a_placement_needs_a_positive_scale_and_two_offsets(self):
        with pytest.raises(ValueError, match="positive"):
            Placement(scale=0.0)
        with pytest.raises(ValueError, match=r"\(x, y\)"):
            Placement(offset=(0.1,))

    def test_scaled_pixels_round_half_up_and_keep_the_default(self):
        assert [scaled_px(px, 1.0) for px in (0, 6, 8, 16, 20)] == [0, 6, 8, 16, 20]
        assert [scaled_px(px, 0.8) for px in (6, 8, 16, 20)] == [5, 6, 13, 16]


class TestCropRecord:
    def test_the_record_round_trips_and_matches(self):
        crop = Crop.placed(FACE_ALIGNMENT_STABLE_POINTS, 320, SMALLER)
        again = Crop.from_record(json.loads(json.dumps(crop.as_record())))
        assert again == crop and again.matches(crop)
        assert not crop.matches(Crop.placed(FACE_ALIGNMENT_STABLE_POINTS, 320))
        assert not crop.matches(Crop.placed(FACE_ALIGNMENT_STABLE_POINTS, SIZE, SMALLER))
        assert not crop.matches(Crop.placed(FACE_ALIGNMENT_FIVE_POINTS, 320, SMALLER))

    def test_the_face_scale_is_the_size_times_the_placements_scale(self):
        assert DEFAULT_CROP.face_scale == 1.0
        assert Crop.placed(FACE_ALIGNMENT_STABLE_POINTS, SIZE, SMALLER).face_scale == pytest.approx(0.8)
        assert Crop.placed(FACE_ALIGNMENT_STABLE_POINTS, 320, Placement(scale=0.8)).face_scale == pytest.approx(1.0)

    def test_default_pixels_map_onto_the_same_face(self):
        crop = Crop.placed(FACE_ALIGNMENT_STABLE_POINTS, 320, SMALLER)
        template_default_px = base_template(FACE_ALIGNMENT_STABLE_POINTS) * SIZE
        np.testing.assert_allclose(crop.from_default_pixels(template_default_px), crop.template_px())
        np.testing.assert_array_equal(DEFAULT_CROP.from_default_pixels([[48.0, 140.0]]), [[48.0, 140.0]])

    def test_metadata_without_a_crop_reads_as_the_default_placement(self):
        crop = crop_of_metadata({"face_size": SIZE, "face_alignment": FACE_ALIGNMENT_STABLE_POINTS}, "m")
        assert crop == Crop.placed(FACE_ALIGNMENT_STABLE_POINTS, SIZE)
        assert crop_of_metadata({"face_size": SIZE}, "m").face_alignment == FACE_ALIGNMENT_FIVE_POINTS
        with pytest.raises(ValueError, match="neither the crop nor the face_size"):
            crop_of_metadata({"target_fps": 25.0}, "m")

    def test_metadata_must_agree_with_its_crop(self):
        record = Crop.placed(FACE_ALIGNMENT_STABLE_POINTS, 320).as_record()
        with pytest.raises(ValueError, match="face_size"):
            crop_of_metadata({"face_size": SIZE, CROP_KEY: record}, "m")

    def test_a_character_without_metadata_is_refused(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="metadata.json"):
            character_crop(tmp_path)


# --------------------------------------------------------------------------- the extractor


class TestFaceExtractor:
    def test_the_default_templates_are_the_configs(self):
        from flash_lips.scripts.preprocessing.face_extraction import FaceExtractor

        extractor = FaceExtractor(target_size=SIZE)
        np.testing.assert_array_equal(extractor.canonical_landmarks, CANONICAL_LANDMARKS_5_NORMALIZED * SIZE)
        assert extractor.canonical_landmarks.dtype == np.float32
        stable = FaceExtractor(target_size=SIZE, alignment=FACE_ALIGNMENT_STABLE_POINTS)
        np.testing.assert_array_equal(
            stable.stable_landmarks, np.asarray(PIPELINE_CONFIG.STABLE_LANDMARKS_NORMALIZED, dtype=np.float64) * SIZE)
        assert stable.crop == Crop.placed(FACE_ALIGNMENT_STABLE_POINTS, SIZE)

    def test_a_placed_stable_fit_moves_the_landmarks_by_the_placements_similarity(self):
        from flash_lips.scripts.evaluation.alignment import apply, moved_to_crop
        from flash_lips.scripts.preprocessing.face_extraction import FaceExtractor

        default = FaceExtractor(target_size=SIZE, alignment=FACE_ALIGNMENT_STABLE_POINTS)
        placed = FaceExtractor(target_size=320, alignment=FACE_ALIGNMENT_STABLE_POINTS, placement=SMALLER)
        # A source frame's 106 points, which no similarity puts on the template exactly
        source = np.random.default_rng(0).uniform(100.0, 500.0, (PIPELINE_CONFIG.N_LANDMARKS, 2))
        in_default = apply(default.fit_transform(None, source)[None], source[None])[0]
        in_placed = apply(placed.fit_transform(None, source)[None], source[None])[0]
        np.testing.assert_allclose(in_placed, moved_to_crop(in_default, default.crop, placed.crop), atol=1e-6)


# --------------------------------------------------------------------------- the fit


class TestPlacementFit:
    def test_the_outline_is_centred_and_the_chin_kept_a_margin_above_the_last_row(self):
        from flash_lips.scripts.evaluation.alignment import (fit_placement, lowest_outline_row, moved_to_crop,
                                                             outline_centre, placement_report)

        landmarks = _face_landmarks()
        landmarks[:, PIPELINE_CONFIG.FACE_OUTLINE_START:PIPELINE_CONFIG.FACE_OUTLINE_END, 0] -= 7.0  # off centre
        for size, face_scale in ((SIZE, 0.8), (320, 1.0)):
            crop = fit_placement(landmarks, DEFAULT_CROP, size, face_scale, chin_margin=10.0)
            assert crop.face_alignment == DEFAULT_CROP.face_alignment and crop.face_size == size
            assert crop.face_scale == pytest.approx(face_scale, abs=1e-5)
            moved = moved_to_crop(landmarks, DEFAULT_CROP, crop)
            assert outline_centre(moved).mean() == pytest.approx((size - 1) / 2, abs=1e-3)
            assert lowest_outline_row(moved).max() == pytest.approx(size - 1 - 10.0, abs=1e-3)
            report = placement_report(landmarks, DEFAULT_CROP, crop)
            assert report["chin_margin_rows"]["at_lowest"] == pytest.approx(10.0, abs=1e-3)

    def test_points_move_between_crops_and_back(self):
        from flash_lips.scripts.evaluation.alignment import moved_to_crop

        crop = Crop.placed(DEFAULT_CROP.face_alignment, 320, SMALLER)
        landmarks = _face_landmarks()
        np.testing.assert_allclose(moved_to_crop(moved_to_crop(landmarks, DEFAULT_CROP, crop), crop, DEFAULT_CROP),
                                   landmarks)
        with pytest.raises(ValueError, match="one alignment"):
            moved_to_crop(landmarks, DEFAULT_CROP, Crop.placed(FACE_ALIGNMENT_STABLE_POINTS, SIZE))


# --------------------------------------------------------------------------- pixel sizes that follow the face


class TestFaceScaledSizes:
    def test_the_default_crops_masks_are_the_iterated_dilations(self):
        """One square dilation of radius iterations * (kernel // 2) is the iterated one."""
        landmarks = _face_landmarks()
        generator = MaskGenerator(image_size=(SIZE, SIZE), landmarks=landmarks)
        kernel = np.ones((PIPELINE_CONFIG.MASK_DILATION_KERNEL_SIZE,) * 2, np.uint8)
        lips_kernel = np.ones((PIPELINE_CONFIG.LIPS_MASK_DILATION_KERNEL_SIZE,) * 2, np.uint8)
        mouth_points = list(range(PIPELINE_CONFIG.MOUTH_ALL_START, PIPELINE_CONFIG.MOUTH_ALL_END))
        jaw = [PIPELINE_CONFIG.BOTTOM_CHIN_INDEX,
               *range(PIPELINE_CONFIG.CHIN_LANDMARKS_START, PIPELINE_CONFIG.CHIN_LANDMARKS_END),
               *range(PIPELINE_CONFIG.RIGHT_FACE_START, PIPELINE_CONFIG.RIGHT_FACE_END)]
        for t, lm in enumerate(landmarks):
            for points, k, iterations, mask in (
                (mouth_points + jaw, kernel, PIPELINE_CONFIG.MASK_DILATION_ITERATIONS, generator.create_mouth_mask(t)),
                (mouth_points, lips_kernel, PIPELINE_CONFIG.LIPS_MASK_DILATION_ITERATIONS,
                 generator.create_lips_mask(t)),
            ):
                drawn = np.zeros((SIZE, SIZE), np.float32)
                cv2.fillConvexPoly(drawn, cv2.convexHull(lm[points].astype(np.int32)), 1.0)
                np.testing.assert_array_equal(mask[0].numpy(), cv2.dilate(drawn, k, iterations=iterations))

    def test_a_smaller_face_takes_smaller_dilations_and_a_smaller_lips_area(self):
        crop = Crop.placed(DEFAULT_CROP.face_alignment, SIZE, SMALLER)
        generator = MaskGenerator.for_crop(crop, _face_landmarks())
        default = MaskGenerator(landmarks=_face_landmarks())
        assert generator.mouth_dilation_px == scaled_px(default.mouth_dilation_px, 0.8) == 16
        assert generator.lips_dilation_px == scaled_px(default.lips_dilation_px, 0.8) == 5
        assert generator.lips_mask_threshold == pytest.approx(VISUAL_EDITOR_CONFIG.LIPS_MASK_THRESHOLD * 0.64)
        assert generator.create_mouth_mask(0).sum() < default.create_mouth_mask(0).sum()

    def test_the_holes_grow_and_raise_follow_the_face(self):
        for shape in FIXED_REGIONS.values():
            assert shape.scaled(1.0) == shape
        assert FIXED_REGIONS["fixed_raised16"].scaled(0.8).raise_px == 13
        assert FIXED_REGIONS["fixed_grown8"].scaled(0.8).grow_px == 6
        assert FIXED_REGIONS["fixed_rectangle_raised16"].scaled(0.8).rectangle
        assert FIXED_REGIONS["fixed_oval_outline10_raised16"].scaled(0.8).outline_margin_px == 8
        assert FIXED_REGIONS["fixed_lower_head10_raised16"].scaled(0.8).lower_head

    def test_the_editor_region_takes_the_scaled_shape(self):
        landmarks = _face_landmarks()
        frames = range(len(landmarks))
        smaller = editor_region("fixed_raised16", landmarks, frames, face_scale=0.8)
        union = editor_region(EDITOR_MASK_FIXED, landmarks, frames, face_scale=0.8)
        top = lambda region: int(np.argmax(region.any(1)))
        assert top(union) - top(smaller) == 13


# --------------------------------------------------------------------------- a crop of another size


def _resized_character(tmp_path: Path, size: int, placement: Placement = Placement()) -> Path:
    """The synthetic character's frames resized to size, its landmarks with them, and its
    metadata.json recording that crop."""
    char_dir = make_character(tmp_path, NAME, frames=FRAMES)
    for path in sorted((char_dir / FILES.FRAMES_DIR).glob("*.png")):
        frame = np.asarray(Image.open(path).convert("RGB"))
        Image.fromarray(cv2.resize(frame, (size, size), interpolation=cv2.INTER_CUBIC)).save(path)
    landmarks_path = char_dir / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE
    np.save(landmarks_path, (np.load(landmarks_path) * size / SIZE).astype(np.float32))
    metadata_path = char_dir / FILES.METADATA_FILE
    metadata = json.loads(metadata_path.read_text())
    crop = Crop.placed(metadata["face_alignment"], size, placement)
    metadata.update(face_size=size, **{CROP_KEY: crop.as_record()})
    metadata_path.write_text(json.dumps(metadata))
    return char_dir


@pytest.fixture
def mirror_blind_vae(monkeypatch):
    from flash_lips.scripts.tests.test_precompute_latents import _MirrorBlindEncoder

    monkeypatch.setattr("flash_lips.scripts.models.VisualEditor", _MirrorBlindEncoder)


class TestAnotherSize:
    def test_latents_region_and_dataset_follow_the_crops_size(self, tmp_path, mirror_blind_vae):
        from flash_lips.scripts.data.editor_mask_files import load_editor_mask
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset
        from flash_lips.scripts.preprocessing.precompute_latents import precompute_latents

        size = 320
        char_dir = _resized_character(tmp_path, size)
        precompute_latents(NAME, tmp_path, device=CPU, editor_mask=EDITOR_MASK_FIXED)
        side = size // VISUAL_EDITOR_CONFIG.VAE_DOWNSAMPLING
        latents = np.load(char_dir / FILES.LATENTS_DIR / FILES.LATENTS_FILE)
        assert latents.shape[1:] == (VISUAL_EDITOR_CONFIG.LATENT_CHANNELS, side, side)
        assert load_editor_mask(char_dir, EDITOR_MASK_FIXED).region.shape == (size, size)
        dataset = VisualEditorDataset(NAME, tmp_path, split="val", editor_mask=EDITOR_MASK_FIXED)
        item = dataset[0]
        assert item["target"].shape == (3, size, size) and item["editor_mask"].shape == (1, size, size)

    def test_latents_of_another_size_are_refused(self, tmp_path, mirror_blind_vae):
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset
        from flash_lips.scripts.preprocessing.precompute_latents import precompute_latents

        char_dir = make_character(tmp_path, NAME, frames=FRAMES)
        precompute_latents(NAME, tmp_path, device=CPU)
        metadata_path = char_dir / FILES.METADATA_FILE
        metadata = json.loads(metadata_path.read_text())
        metadata.update(face_size=320, **{CROP_KEY: Crop.placed(metadata["face_alignment"], 320).as_record()})
        metadata_path.write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match="latents of another size"):
            VisualEditorDataset(NAME, tmp_path, split="val")

    def test_a_fixed_region_of_another_crop_is_refused(self, tmp_path, mirror_blind_vae):
        from flash_lips.scripts.data.editor_mask_files import load_editor_mask
        from flash_lips.scripts.preprocessing.precompute_latents import precompute_latents

        char_dir = make_character(tmp_path, NAME, frames=FRAMES)
        precompute_latents(NAME, tmp_path, device=CPU, editor_mask="fixed_raised16")
        record = json.loads(region_files(char_dir / FILES.LATENTS_DIR, "fixed_raised16")[1].read_text())
        assert Crop.from_record(record[CROP_KEY]) == character_crop(char_dir)
        metadata_path = char_dir / FILES.METADATA_FILE
        metadata = json.loads(metadata_path.read_text())
        metadata[CROP_KEY] = Crop.placed(metadata["face_alignment"], SIZE, SMALLER).as_record()
        metadata_path.write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match="records a region made from frames cut with the crop"):
            load_editor_mask(char_dir, "fixed_raised16")

    def test_a_smaller_faces_region_records_the_scaled_shape(self, tmp_path, mirror_blind_vae):
        from flash_lips.scripts.data.editor_mask_files import load_editor_mask
        from flash_lips.scripts.preprocessing.precompute_latents import precompute_latents

        char_dir = _resized_character(tmp_path, SIZE, SMALLER)
        precompute_latents(NAME, tmp_path, device=CPU, editor_mask="fixed_raised16")
        record = json.loads(region_files(char_dir / FILES.LATENTS_DIR, "fixed_raised16")[1].read_text())
        assert record["shape"] == FIXED_REGIONS["fixed_raised16"].scaled(0.8).as_record()
        assert load_editor_mask(char_dir, "fixed_raised16").name == "fixed_raised16"

    def test_the_editor_takes_its_input_size_and_records_it(self, tmp_path, monkeypatch):
        from flash_lips.scripts.models import visual_editor as visual_editor_module
        from flash_lips.scripts.models.visual_editor import (INPUT_SIZE_KEY, UNRECORDED_INPUT_SIZE, VisualEditor,
                                                             load_checkpoint, save_checkpoint)
        from flash_lips.scripts.tests.test_editor_mask import _tiny_vae

        monkeypatch.setattr(visual_editor_module.AutoencoderKL, "from_pretrained", lambda *a, **k: _tiny_vae())
        size = 320
        editor = VisualEditor(z_lips_dim=4, vae=_tiny_vae(), unet_base_channels=16, unet_channel_mults=(1, 2),
                              input_size=size)
        image = torch.rand(1, 3, size, size)
        with torch.no_grad():
            assert editor(image, image, torch.zeros(1, 4)).shape == (1, 3, size, size)
            with pytest.raises(ValueError, match=f"\\(B, 3, {size}, {size}\\)"):
                editor(torch.rand(1, 3, SIZE, SIZE), torch.rand(1, 3, SIZE, SIZE), torch.zeros(1, 4))
        with pytest.raises(ValueError, match="multiple of"):
            VisualEditor(vae=_tiny_vae(), input_size=size + 4)

        path = save_checkpoint(editor, None, 0, tmp_path)
        assert load_checkpoint(path, device=CPU).model.input_size == size
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        del checkpoint["model_config"][INPUT_SIZE_KEY]
        torch.save(checkpoint, path)
        assert load_checkpoint(path, device=CPU).model.input_size == UNRECORDED_INPUT_SIZE


# --------------------------------------------------------------------------- checkpoints


class TestCheckpointCrop:
    def test_a_checkpoint_runs_on_its_own_crop_only(self):
        other = Crop.placed(DEFAULT_CROP.face_alignment, SIZE, SMALLER)
        check_crop(crop_record(DEFAULT_CROP), "editor.pt", DEFAULT_CROP, "the clip", allow_unrecorded=False)
        with pytest.raises(ValueError, match="editor.pt was trained on frames cut with the crop"):
            check_crop(crop_record(DEFAULT_CROP), "editor.pt", other, "the clip", allow_unrecorded=False)
        with pytest.raises(ValueError, match="was trained on frames cut"):
            check_crop(crop_record(DEFAULT_CROP), "editor.pt", other, "the clip", allow_unrecorded=True)

    def test_a_checkpoint_without_a_crop_needs_the_override(self, caplog):
        with pytest.raises(ValueError, match=f"records no crop.*{ALLOW_UNRECORDED_CROP_FLAG}"):
            check_crop({"val_losses": None}, "old.pt", DEFAULT_CROP, "the clip", allow_unrecorded=False)
        with pytest.raises(ValueError, match="run.allow_unrecorded_crop=true"):
            check_crop(None, "old.pt", DEFAULT_CROP, "the clip", False, override="run.allow_unrecorded_crop=true")
        check_crop({}, "old.pt", DEFAULT_CROP, "the clip", allow_unrecorded=True)
        assert "records no crop" in caplog.text

    def test_the_stage1_trainer_records_the_crop_in_every_checkpoint(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        from flash_lips.scripts.tests.test_stage1_trainer import (_record_saves_with_epoch, _TinyEditor,
                                                                  _TinyLipsEncoder, _TinyStrategy)
        from flash_lips.scripts.training import stage1_trainer

        torch.manual_seed(0)
        encoder, editor = _TinyLipsEncoder(), _TinyEditor()
        trainer = stage1_trainer.Stage1Trainer(
            encoder, editor, criterion=torch.nn.Identity(),
            optimizer=torch.optim.AdamW(list(encoder.parameters()) + list(editor.parameters())), device=CPU,
            output_dir=tmp_path, training_strategy=_TinyStrategy(), use_amp=False, use_ema=True, total_epochs=2,
            keep_ema_every_n_epochs=1, provenance=crop_record(DEFAULT_CROP),
        )
        if trainer.writer is not None:
            trainer.writer.close()
            trainer.writer = MagicMock()
        trainer.train_epoch = lambda loader: {"total": 0.0, "l1_pixel_masked": 0.0}
        trainer.validate = lambda loader: {"total": 1.0, "l1_pixel_masked": 0.0}
        trainer.validate_ema = lambda loader: {"total": 1.0}
        saves = []
        monkeypatch.setattr(stage1_trainer, "save_flashlips_encoder", _record_saves_with_epoch(saves))
        monkeypatch.setattr(stage1_trainer, "save_visual_editor", _record_saves_with_epoch(saves))
        trainer.train(None, None, epochs=2)

        names = [name for _, name, _ in saves]
        for kind in ("_latest_epoch", "_best.pt", "_ema_epoch", "_final.pt"):
            assert any(kind in name for name in names if name.startswith("visual_editor")), kind
            assert any(kind in name for name in names if name.startswith("lips_encoder")), kind
        for _, name, extra_state in saves:
            assert extra_state[CROP_KEY] == DEFAULT_CROP.as_record(), name

    def test_resuming_a_checkpoint_without_a_crop_needs_the_setting(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        from flash_lips.scripts.models.editor_mask import LANDMARK_EDITOR_MASK
        from flash_lips.scripts.training import train_stage1
        from flash_lips.scripts.training.train_config import load_config

        trainer = MagicMock()
        trainer.visual_editor.editor_mask = LANDMARK_EDITOR_MASK
        trainer.visual_editor.input_size = SIZE
        trainer.current_epoch = 0
        monkeypatch.setattr(train_stage1.Stage1Trainer, "from_checkpoints", MagicMock(return_value=trainer))
        monkeypatch.setattr(train_stage1, "read_extra_state", lambda path: {})
        resume = [f"run.resume={(tmp_path / 'visual_editor_latest_epoch000.pt').as_posix()}", f"run.character={NAME}"]
        with pytest.raises(ValueError, match="run.allow_unrecorded_crop=true"):
            train_stage1.build_trainer(load_config(overrides=resume), CPU, tmp_path, tmp_path,
                                       editor_mask=LANDMARK_EDITOR_MASK, crop=DEFAULT_CROP)
        _, start_epoch = train_stage1.build_trainer(
            load_config(overrides=[*resume, "run.allow_unrecorded_crop=true"]), CPU, tmp_path, tmp_path,
            editor_mask=LANDMARK_EDITOR_MASK, crop=DEFAULT_CROP)
        assert start_epoch == 1
        # A checkpoint of a 320 px crop whose editor takes 256 px crops
        larger = Crop.placed(DEFAULT_CROP.face_alignment, 320)
        monkeypatch.setattr(train_stage1, "read_extra_state", lambda path: crop_record(larger))
        with pytest.raises(ValueError, match=f"takes {SIZE} px crops"):
            train_stage1.build_trainer(load_config(overrides=resume), CPU, tmp_path, tmp_path,
                                       editor_mask=LANDMARK_EDITOR_MASK, crop=larger)

    def test_inference_refuses_models_of_another_crop(self):
        from unittest.mock import MagicMock

        from flash_lips.scripts.inference.audio_to_video import InferenceModels, check_models_crop

        editor = MagicMock()
        editor.input_size = SIZE
        models = InferenceModels(MagicMock(), editor, "stage1",
                                 checkpoints=(("stage2.pt", crop_record(DEFAULT_CROP)), ("editor.pt", {})))
        with pytest.raises(ValueError, match="editor.pt records no crop"):
            check_models_crop(models, DEFAULT_CROP, "the clip")
        check_models_crop(models, DEFAULT_CROP, "the clip", allow_unrecorded=True)
        with pytest.raises(ValueError, match="stage2.pt was trained on frames cut"):
            check_models_crop(models, Crop.placed(DEFAULT_CROP.face_alignment, SIZE, SMALLER), "the clip", True)


# --------------------------------------------------------------------------- preparation


def _prepare_args(tmp_path, **given):
    defaults = dict(output_dir=str(tmp_path), name=NAME, audio_only=False, validate_only=False,
                    stage2_splits_only=False, face_size=None, alignment=None, placement_scale=None,
                    placement_offset=None)
    return Namespace(**{**defaults, **given})


class TestPreparation:
    def test_the_flags_make_the_crop(self, tmp_path):
        from flash_lips.scripts.preprocessing.prepare_character import pipeline_crop

        assert pipeline_crop(_prepare_args(tmp_path)) == DEFAULT_CROP
        crop = pipeline_crop(_prepare_args(tmp_path, face_size=320, alignment=FACE_ALIGNMENT_STABLE_POINTS,
                                           placement_scale=0.8, placement_offset=[0.02, -0.12]))
        assert crop == Crop.placed(FACE_ALIGNMENT_STABLE_POINTS, 320, SMALLER)

    def test_a_prepared_characters_crop_is_kept_and_a_clash_refused(self, tmp_path):
        from flash_lips.scripts.preprocessing.prepare_character import pipeline_crop

        _resized_character(tmp_path, SIZE, SMALLER)
        recorded = character_crop(tmp_path / NAME)
        assert pipeline_crop(_prepare_args(tmp_path, audio_only=True)) == recorded
        assert pipeline_crop(_prepare_args(tmp_path, validate_only=True, placement_scale=0.8)) == recorded
        with pytest.raises(SystemExit, match="--placement-scale 1.0"):
            pipeline_crop(_prepare_args(tmp_path, audio_only=True, placement_scale=1.0))

    def test_the_pipeline_records_its_crop_and_refuses_another(self, tmp_path):
        from flash_lips.scripts.preprocessing.character_data_pipeline import CharacterDataPipeline

        pipeline = CharacterDataPipeline(NAME, output_dir=str(tmp_path), face_size=320,
                                         face_alignment=FACE_ALIGNMENT_STABLE_POINTS, placement=SMALLER)
        pipeline.save_metadata()
        assert character_crop(tmp_path / NAME) == Crop.placed(FACE_ALIGNMENT_STABLE_POINTS, 320, SMALLER)
        other = CharacterDataPipeline(NAME, output_dir=str(tmp_path), face_size=320,
                                      face_alignment=FACE_ALIGNMENT_STABLE_POINTS)
        with pytest.raises(ValueError, match="one character takes one crop"):
            other.save_metadata()
