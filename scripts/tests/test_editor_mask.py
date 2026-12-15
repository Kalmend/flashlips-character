"""
Tests for the Stage 1 editor's input mask (models/editor_mask.py): the landmark mask of
each frame, or one fixed region per character made from its training frames.

Covers the region (mask_generator.fixed_region, precompute_latents --editor-mask fixed),
the larger fixed regions made from it (FIXED_REGIONS, mask_generator.shaped_region; EX-25)
and the holes made from the face outline (mask_generator.outline_half_oval, lower_head; EX-29),
the files beside the latents and the dataset's checks of them (data/editor_mask_files.py),
the record in visual editor checkpoints, and the uses of the mask: the training
strategies, LipsChange's R_φ, the evaluation harness, and the periodic EMA checkpoints of
a run.
"""

import fnmatch
import json
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import torch

from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG, FileNames as FILES
from flash_lips.scripts.data.editor_mask_files import load_editor_mask, masked_latent_files, region_files
from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG
from flash_lips.scripts.models.editor_mask import (
    CHECKPOINT_KIND_KEY,
    CHECKPOINT_NAME_KEY,
    CHECKPOINT_REGION_KEY,
    EDITOR_MASK_FIXED,
    EDITOR_MASK_LANDMARKS,
    EDITOR_MASKS,
    FIXED_REGIONS,
    LANDMARK_EDITOR_MASK,
    EditorMask,
    FixedRegionShape,
    editor_mask_of,
)
from flash_lips.scripts.preprocessing.precompute_latents import precompute_latents
from flash_lips.scripts.tests.test_precompute_latents import _MirrorBlindEncoder, _load_frame
from flash_lips.scripts.tools.make_synthetic_character import make_character
from flash_lips.scripts.training.mask_generator import MaskGenerator, fixed_region

FRAMES = 40
NAME = "synth"
SIZE = PIPELINE_CONFIG.DEFAULT_FACE_SIZE
CPU = torch.device("cpu")


@pytest.fixture
def mirror_blind_vae(monkeypatch):
    monkeypatch.setattr("flash_lips.scripts.models.VisualEditor", _MirrorBlindEncoder)
    return _MirrorBlindEncoder()


def _landmarks(char_dir):
    return np.load(char_dir / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE)


def _landmark_masks(char_dir):
    """(N, H, W) bool landmark mouth masks of every frame."""
    generator = MaskGenerator(image_size=(SIZE, SIZE), landmarks=_landmarks(char_dir))
    return np.stack([generator.create_mouth_mask(i)[0].numpy() > 0.5 for i in range(FRAMES)])


def _split(char_dir, split_file):
    return [int(i) for i in (char_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR / split_file).read_text().split()]


def _write_split(char_dir, split_file, indices):
    (char_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR / split_file).write_text("".join(f"{i}\n" for i in indices))


def _region_file(char_dir, name=EDITOR_MASK_FIXED):
    return region_files(char_dir / FILES.LATENTS_DIR, name)[0]


def _record_file(char_dir, name=EDITOR_MASK_FIXED):
    return region_files(char_dir / FILES.LATENTS_DIR, name)[1]


def _fixed_character(tmp_path, name=EDITOR_MASK_FIXED):
    """A synthetic character with the latents of a fixed mask (and no landmark-mask ones)."""
    char_dir = make_character(tmp_path, NAME, frames=FRAMES)
    precompute_latents(NAME, tmp_path, device=CPU, editor_mask=name)
    return char_dir


def _dataset(tmp_path, kind, split="train"):
    from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

    return VisualEditorDataset(NAME, tmp_path, split=split, editor_mask=kind)


def _region(top=150, bottom=250, left=40, right=216):
    region = np.zeros((SIZE, SIZE), dtype=bool)
    region[top:bottom, left:right] = True
    return region


# --------------------------------------------------------------------------- the region

class TestFixedRegion:

    def test_the_region_is_the_union_of_the_training_frames_masks_only(self, tmp_path, mirror_blind_vae):
        char_dir = make_character(tmp_path, NAME, frames=FRAMES)
        masks = _landmark_masks(char_dir)
        # Training frames: the half with the smallest masks; the largest mask is not one of them
        val, test = _split(char_dir, FILES.VAL_SPLIT), _split(char_dir, FILES.TEST_SPLIT)
        candidates = sorted(set(range(FRAMES)) - set(val) - set(test), key=lambda i: masks[i].sum())
        train = sorted(candidates[: len(candidates) // 2])
        _write_split(char_dir, FILES.TRAIN_SPLIT, train)

        precompute_latents(NAME, tmp_path, device=CPU, editor_mask=EDITOR_MASK_FIXED)

        region = np.load(_region_file(char_dir)).astype(bool)
        union = masks[train].any(0)
        np.testing.assert_array_equal(region, union | union[:, ::-1])
        np.testing.assert_array_equal(region, region[:, ::-1])
        largest = int(masks.reshape(FRAMES, -1).sum(1).argmax())
        assert largest not in train and (masks[largest] & ~region).any(), \
            "a frame outside the training split must not widen the region"
        assert not np.array_equal(region, fixed_region(_landmarks(char_dir), range(FRAMES)))

    def test_no_frames_is_refused(self, tmp_path):
        char_dir = make_character(tmp_path, NAME, frames=20)
        with pytest.raises(ValueError, match="no frame"):
            fixed_region(_landmarks(char_dir), [])

    def test_the_fixed_latents_are_of_the_frames_masked_with_the_region(self, tmp_path, mirror_blind_vae):
        char_dir = make_character(tmp_path, NAME, frames=20)
        precompute_latents(NAME, tmp_path, device=CPU)  # the landmark set first
        latents_dir = char_dir / FILES.LATENTS_DIR
        landmark_files = [latents_dir / f for f in (
            FILES.LATENTS_FILE, FILES.LATENTS_MASKED_FILE,
            FILES.LATENTS_FLIPPED_FILE, FILES.LATENTS_MASKED_FLIPPED_FILE)]
        before = [path.read_bytes() for path in landmark_files]

        precompute_latents(NAME, tmp_path, device=CPU, editor_mask=EDITOR_MASK_FIXED)

        assert [path.read_bytes() for path in landmark_files] == before, "the landmark set is kept as it is"
        region = torch.from_numpy(np.load(_region_file(char_dir)).astype(np.float32))
        masked, masked_flipped = (np.load(p) for p in masked_latent_files(latents_dir, EDITOR_MASK_FIXED))
        encode = lambda image: mirror_blind_vae.encode(image[None])[0].numpy().astype(np.float16)
        for stem in range(20):
            frame_masked = _load_frame(char_dir, stem) * (1.0 - region)
            np.testing.assert_array_equal(masked[stem], encode(frame_masked))
            np.testing.assert_array_equal(masked_flipped[stem], encode(frame_masked.flip(-1)))
        record = json.loads(_record_file(char_dir).read_text())
        assert record["editor_mask"] == EDITOR_MASK_FIXED
        assert record["train_frames"] == len(_split(char_dir, FILES.TRAIN_SPLIT))

    def test_a_changed_training_split_makes_the_region_again(self, tmp_path, mirror_blind_vae):
        char_dir = _fixed_character(tmp_path)
        _write_split(char_dir, FILES.TRAIN_SPLIT, _split(char_dir, FILES.TRAIN_SPLIT)[:-3])
        with pytest.raises(ValueError, match="another training split"):
            load_editor_mask(char_dir, EDITOR_MASK_FIXED)

        precompute_latents(NAME, tmp_path, device=CPU, editor_mask=EDITOR_MASK_FIXED)
        mask = load_editor_mask(char_dir, EDITOR_MASK_FIXED)
        np.testing.assert_array_equal(
            mask.region, fixed_region(_landmarks(char_dir), _split(char_dir, FILES.TRAIN_SPLIT)))


# --------------------------------------------------------------------------- the dataset

class TestDataset:

    def test_every_fixed_mask_sample_is_masked_with_the_region(self, tmp_path, mirror_blind_vae):
        char_dir = _fixed_character(tmp_path)
        region = np.load(_region_file(char_dir)).astype(bool)
        fixed_masked, fixed_masked_flipped = (
            np.load(p) for p in masked_latent_files(char_dir / FILES.LATENTS_DIR, EDITOR_MASK_FIXED))
        dataset = _dataset(tmp_path, EDITOR_MASK_FIXED)
        assert dataset.editor_mask == EditorMask.fixed(region)

        expected = torch.from_numpy(region.astype(np.float32))[None]
        flips = set()
        for i in range(len(dataset)):
            item = dataset[i]
            frame = dataset._load_frame(item["frame_idx"])
            flipped = not torch.equal(item["target"], frame)
            flips.add(flipped)
            assert torch.equal(item["editor_mask"], expected)
            assert torch.equal(item["reference_editor_mask"], expected)
            assert torch.equal(item["target_masked"], item["target"] * (1.0 - expected))
            # The lips encoder's mask is the frame's own landmark mask
            landmark = dataset.mask_generator.create_mouth_mask(item["frame_idx"])
            assert torch.equal(item["mouth_mask"], landmark.flip(-1) if flipped else landmark)
            stored = (fixed_masked_flipped if flipped else fixed_masked)[item["frame_idx"]]
            assert torch.equal(item["z_target_masked"], torch.from_numpy(stored.astype(np.float32)))
        assert flips == {False, True}, "the draws gave no flipped or no unflipped sample"

    def test_the_landmark_mask_is_each_frames_own(self, tmp_path, mirror_blind_vae):
        make_character(tmp_path, NAME, frames=20)
        precompute_latents(NAME, tmp_path, device=CPU)
        dataset = _dataset(tmp_path, EDITOR_MASK_LANDMARKS)
        assert dataset.editor_mask == LANDMARK_EDITOR_MASK
        for i in range(len(dataset)):
            item = dataset[i]
            assert torch.equal(item["editor_mask"], item["mouth_mask"])
            assert torch.equal(item["reference_editor_mask"], item["reference_mask"])
            assert torch.equal(item["target_masked"], item["target"] * (1.0 - item["mouth_mask"]))

    def test_the_default_is_the_landmark_mask(self):
        import inspect
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset

        default = inspect.signature(VisualEditorDataset).parameters["editor_mask"].default
        assert default == EDITOR_MASK_LANDMARKS

    def test_the_fixed_mask_without_its_files_is_refused(self, tmp_path, mirror_blind_vae):
        make_character(tmp_path, NAME, frames=20)
        precompute_latents(NAME, tmp_path, device=CPU)  # landmark latents only
        with pytest.raises(FileNotFoundError, match="--editor-mask fixed"):
            _dataset(tmp_path, EDITOR_MASK_FIXED)

    def test_latents_of_another_region_are_refused(self, tmp_path, mirror_blind_vae):
        char_dir = _fixed_character(tmp_path)
        np.save(_region_file(char_dir), _region().astype(np.uint8))
        with pytest.raises(ValueError, match="not the region"):
            _dataset(tmp_path, EDITOR_MASK_FIXED)

    def test_a_record_of_another_mask_is_refused(self, tmp_path, mirror_blind_vae):
        char_dir = _fixed_character(tmp_path)
        record = json.loads(_record_file(char_dir).read_text())
        _record_file(char_dir).write_text(json.dumps({**record, "editor_mask": EDITOR_MASK_LANDMARKS}))
        with pytest.raises(ValueError, match="--editor-mask fixed --overwrite"):
            _dataset(tmp_path, EDITOR_MASK_FIXED)

    def test_a_changed_training_split_is_refused(self, tmp_path, mirror_blind_vae):
        char_dir = _fixed_character(tmp_path)
        _write_split(char_dir, FILES.TRAIN_SPLIT, _split(char_dir, FILES.TRAIN_SPLIT)[1:])
        with pytest.raises(ValueError, match="another training split"):
            _dataset(tmp_path, EDITOR_MASK_FIXED, split="val")

    def test_incomplete_fixed_latents_are_refused(self, tmp_path, mirror_blind_vae):
        char_dir = _fixed_character(tmp_path)
        masked_latent_files(char_dir / FILES.LATENTS_DIR, EDITOR_MASK_FIXED)[1].unlink()
        with pytest.raises(FileNotFoundError, match="--editor-mask fixed --overwrite"):
            _dataset(tmp_path, EDITOR_MASK_FIXED)

    def test_the_fixed_latents_are_not_read_for_the_landmark_mask(self, tmp_path, mirror_blind_vae):
        _fixed_character(tmp_path)  # full and fixed-mask latents, no landmark-mask ones
        with pytest.raises(FileNotFoundError, match="Incomplete"):
            _dataset(tmp_path, EDITOR_MASK_LANDMARKS)

    def test_an_unknown_mask_is_refused(self, tmp_path):
        make_character(tmp_path, NAME, frames=20)
        with pytest.raises(ValueError, match="editor mask must be one of"):
            _dataset(tmp_path, "rectangle")


# --------------------------------------------------------------------------- EditorMask

class TestEditorMask:

    def test_a_fixed_mask_gives_its_region_for_every_frame(self):
        region = _region()
        mask = EditorMask.fixed(region)
        mouth_masks = torch.rand(3, 1, SIZE, SIZE).gt(0.5).float()
        out = mask.for_frames(mouth_masks)
        assert out.shape == mouth_masks.shape and out.dtype == mouth_masks.dtype
        for frame in out:
            np.testing.assert_array_equal(frame[0].numpy(), region.astype(np.float32))
        assert LANDMARK_EDITOR_MASK.for_frames(mouth_masks) is mouth_masks

    def test_a_region_of_another_size_is_refused(self):
        with pytest.raises(ValueError, match="frames are"):
            EditorMask.fixed(_region()).for_frames(torch.zeros(1, 1, 128, 128))

    @pytest.mark.parametrize("kind,region", [
        (EDITOR_MASK_FIXED, None),
        (EDITOR_MASK_FIXED, np.zeros((SIZE, SIZE), dtype=bool)),
        (EDITOR_MASK_LANDMARKS, np.ones((SIZE, SIZE), dtype=bool)),
        ("rectangle", None),
    ])
    def test_inconsistent_masks_are_refused(self, kind, region):
        with pytest.raises(ValueError):
            EditorMask(kind, region)

    def test_masks_are_equal_by_kind_and_region(self):
        assert EditorMask.fixed(_region()) == EditorMask.fixed(_region())
        assert EditorMask.fixed(_region()) != EditorMask.fixed(_region(top=140))
        assert EditorMask.fixed(_region()) != LANDMARK_EDITOR_MASK
        assert EditorMask.landmarks() == LANDMARK_EDITOR_MASK

    def test_the_region_cannot_be_changed(self):
        mask = EditorMask.fixed(_region())
        with pytest.raises(ValueError):
            mask.region[0, 0] = True


# --------------------------------------------------------------------------- checkpoints

def _tiny_vae():
    from diffusers import AutoencoderKL

    torch.manual_seed(0)
    return AutoencoderKL(
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        block_out_channels=(8, 8, 8, 8),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=4,
        sample_size=SIZE,
    )


@pytest.fixture
def tiny_editor(monkeypatch):
    """Builds small VisualEditors; loading one builds the tiny VAE in place of SDXL's."""
    from flash_lips.scripts.models import visual_editor as visual_editor_module

    monkeypatch.setattr(visual_editor_module.AutoencoderKL, "from_pretrained", lambda *a, **k: _tiny_vae())

    def build(editor_mask=LANDMARK_EDITOR_MASK):
        return visual_editor_module.VisualEditor(
            vae=_tiny_vae(), unet_base_channels=32, unet_channel_mults=(1, 2), editor_mask=editor_mask,
        )
    return build


class TestCheckpoints:

    @pytest.mark.parametrize("fixed", [False, True])
    def test_a_checkpoint_records_the_mask_and_the_loaders_read_it(self, tmp_path, tiny_editor, fixed):
        from flash_lips.scripts.models.visual_editor import (
            load_checkpoint, read_editor_mask, save_visual_editor,
        )

        mask = EditorMask.fixed(_region()) if fixed else LANDMARK_EDITOR_MASK
        path = save_visual_editor(tiny_editor(mask), None, 0, tmp_path, filename="visual_editor_best.pt")

        saved = torch.load(path, map_location="cpu", weights_only=False)
        assert saved["model_config"][CHECKPOINT_KIND_KEY] == mask.kind
        assert (CHECKPOINT_REGION_KEY in saved) == fixed
        assert load_checkpoint(path, device=CPU).model.editor_mask == mask
        assert read_editor_mask(path) == mask

    def test_a_checkpoint_without_the_record_is_a_landmark_mask_editor(self, tmp_path, tiny_editor):
        from flash_lips.scripts.models.visual_editor import load_checkpoint, save_visual_editor

        path = save_visual_editor(tiny_editor(), None, 0, tmp_path, filename="visual_editor_best.pt")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        del checkpoint["model_config"][CHECKPOINT_KIND_KEY]
        torch.save(checkpoint, path)
        assert load_checkpoint(path, device=CPU).model.editor_mask == LANDMARK_EDITOR_MASK

    def test_a_fixed_record_without_its_region_is_refused(self):
        with pytest.raises(ValueError, match="needs its region"):
            EditorMask.from_checkpoint({"model_config": {CHECKPOINT_KIND_KEY: EDITOR_MASK_FIXED}})

    def test_the_ema_editor_keeps_the_mask(self, tmp_path, tiny_editor):
        from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder
        from flash_lips.scripts.training.stage1_trainer import Stage1Trainer

        mask = EditorMask.fixed(_region())
        editor, encoder = tiny_editor(mask), FlashLipsEncoder()
        trainer = Stage1Trainer(
            encoder, editor, criterion=torch.nn.Identity(),
            optimizer=torch.optim.AdamW(list(encoder.parameters()) + list(editor.parameters())),
            device=CPU, output_dir=tmp_path, use_amp=False, use_ema=True, total_epochs=1,
        )
        if trainer.writer is not None:
            trainer.writer.close()
        assert trainer.ema_visual_editor.editor_mask == mask

    def test_an_editor_without_a_mask_is_refused(self):
        with pytest.raises(TypeError, match="carries no editor mask"):
            editor_mask_of(torch.nn.Conv2d(3, 3, 1))


# --------------------------------------------------------------------------- training strategies

class _RecordingEditor(torch.nn.Module):
    """Returns its masked input and records it."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def encode(self, images, deterministic=True):
        return images[:, :, ::8, ::8]

    def forward(self, masked, reference, z_lips, ref_mouth_mask=None, z_masked=None, z_ref=None,
                return_latent=False):
        from flash_lips.scripts.models.visual_editor import VisualEditorOutput

        self.inputs.append(masked)
        return VisualEditorOutput(image=masked, z_out=self.encode(masked))


def _strategy_inputs(B=2):
    torch.manual_seed(0)
    gt_mask = torch.zeros(B, 1, SIZE, SIZE)
    gt_mask[:, :, 170:240, 90:166] = 1.0
    ref_mask = torch.zeros(B, 1, SIZE, SIZE)
    ref_mask[:, :, 180:235, 95:160] = 1.0
    editor_mask = EditorMask.fixed(_region())
    gt_frame = torch.rand(B, 3, SIZE, SIZE)
    gt_editor_mask = editor_mask.for_frames(gt_mask)
    return dict(
        gt_frame=gt_frame, gt_frame_masked=gt_frame * (1.0 - gt_editor_mask),
        ref_frame=torch.rand(B, 3, SIZE, SIZE), gt_mask=gt_mask, ref_mask=ref_mask,
        gt_editor_mask=gt_editor_mask, ref_editor_mask=editor_mask.for_frames(ref_mask),
        lips_mask=gt_mask.clone(), blendshapes=torch.rand(B, FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM),
        device=CPU, augment=False,
    )


class TestStrategies:

    def _run(self, strategy, **overrides):
        encoder, editor, criterion = MagicMock(return_value=torch.zeros(2, 4)), _RecordingEditor(), MagicMock()
        strategy.color_jitter = None
        inputs = {**_strategy_inputs(), **overrides}
        strategy.compute_losses(
            batch_idx=0, epoch=0, lips_encoder=encoder, visual_editor=editor, criterion=criterion, **inputs,
        )
        return inputs, encoder, editor, criterion

    def test_self_reconstruction_losses_cover_the_editor_mask(self):
        from flash_lips.scripts.training.training_strategy import SelfReconStrategy

        inputs, encoder, _, criterion = self._run(SelfReconStrategy(sigma_max=0.0))
        assert criterion.call_args.args[4] is inputs["gt_editor_mask"]
        assert encoder.call_args.args[2] is inputs["gt_mask"]  # the lips encoder's crop

    def test_cross_reconstruction_masks_and_scores_the_references_editor_mask(self):
        from flash_lips.scripts.training.training_strategy import CrossReconStrategy

        inputs, encoder, editor, criterion = self._run(CrossReconStrategy())
        expected = inputs["ref_frame"] * (1.0 - inputs["ref_editor_mask"])
        assert torch.equal(editor.inputs[0], expected)
        assert criterion.compute_cross_recon_losses.call_args.kwargs["mouth_mask"] is inputs["ref_editor_mask"]
        assert encoder.call_args.args[2] is inputs["gt_mask"]

    @pytest.mark.parametrize("missing", ["gt_editor_mask", "ref_editor_mask"])
    def test_the_editor_masks_are_required(self, missing):
        from flash_lips.scripts.training.training_strategy import CrossReconStrategy, SelfReconStrategy

        for strategy in (SelfReconStrategy(sigma_max=0.0), CrossReconStrategy()):
            with pytest.raises(ValueError, match="editor_mask"):
                self._run(strategy, **{missing: None})


# --------------------------------------------------------------------------- LipsChange

def _lipschange_trainer(tmp_path, R_phi_mask):
    from flash_lips.scripts.tests.test_paper_alignment_track_b import _FakeVisualEditor, _make_encoder
    from flash_lips.scripts.training.lipschange_trainer import LipsChangeTrainer

    R_phi, L_theta = _FakeVisualEditor(), _FakeVisualEditor()
    R_phi.editor_mask = R_phi_mask
    R_phi.inputs = []
    forward = R_phi.forward
    R_phi.forward = lambda masked, *args, **kwargs: R_phi.inputs.append(masked) or forward(masked, *args, **kwargs)

    def loss(pred, target, z_pred, z_target, mouth_mask, lips_mask=None):
        criterion.masks.append(mouth_mask)
        return {"total": torch.zeros((), requires_grad=True)}

    criterion = MagicMock(side_effect=loss)
    criterion.masks = []
    criterion.to = lambda *a, **k: criterion
    return LipsChangeTrainer(
        reconstruction_editor=R_phi, lipschange_editor=L_theta, lips_encoder=_make_encoder().eval(),
        criterion=criterion, optimizer=torch.optim.SGD(L_theta.parameters(), lr=1e-4),
        device=CPU, output_dir=tmp_path, use_amp=False, use_ema=False, total_epochs=1,
    )


def test_lipschange_synthesizes_and_scores_with_the_mask_r_phi_was_trained_with(tmp_path):
    mask = EditorMask.fixed(_region())
    trainer = _lipschange_trainer(tmp_path, mask)
    inputs = _strategy_inputs()
    batch = {"target": inputs["gt_frame"], "reference": inputs["ref_frame"], "mouth_mask": inputs["gt_mask"],
             "lips_mask": inputs["lips_mask"], "blendshapes": inputs["blendshapes"]}

    trainer._train_step(batch)

    region = mask.for_frames(inputs["gt_mask"])
    assert torch.equal(trainer.R_phi.inputs[0], inputs["gt_frame"] * (1.0 - region))
    assert len(trainer.criterion.masks) == 1 and torch.equal(trainer.criterion.masks[0], region)


def test_lipschange_needs_an_r_phi_with_a_mask(tmp_path):
    with pytest.raises(TypeError, match="carries no editor mask"):
        _lipschange_trainer(tmp_path, R_phi_mask=None)


# --------------------------------------------------------------------------- evaluation

class _FixedMaskPassThrough(torch.nn.Module):
    """An 'editor' with a fixed mask that returns its masked input."""
    z_lips_dim = 4

    def __init__(self, editor_mask):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.editor_mask = editor_mask

    def forward(self, target_masked, reference, z_lips):
        return target_masked


class TestEvaluation:

    def test_the_editor_gets_the_frame_with_its_own_mask_zeroed(self, tmp_path):
        from flash_lips.scripts.evaluation import metrics as M
        from flash_lips.scripts.evaluation.clip import load_clip
        from flash_lips.scripts.evaluation.stage1 import run_editor, self_driver
        from flash_lips.scripts.tests.test_evaluation import _RecordingEncoder, _fake_clip

        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2, 3], 4), with_blendshapes=True)
        pool = np.full((1, SIZE, SIZE, 3), 200, dtype=np.uint8)
        encoder, region = _RecordingEncoder(), _region()
        out = run_editor(encoder, _FixedMaskPassThrough(EditorMask.fixed(region)), clip,
                         self_driver(clip), pool, "stage1", batch_size=2)

        np.testing.assert_allclose(out, np.round(clip.frames * (1.0 - region[None, ..., None])), atol=1)
        # The lips encoder crops with the driver's landmark masks
        landmark, _ = M.masks_of(clip.landmarks, (SIZE, SIZE))
        assert not np.array_equal(landmark[0], region)
        np.testing.assert_array_equal(torch.cat([c[2] for c in encoder.calls])[:, 0].numpy(), landmark)

    def test_an_editor_without_a_mask_is_refused(self, tmp_path):
        from flash_lips.scripts.evaluation.clip import load_clip
        from flash_lips.scripts.evaluation.stage1 import run_editor, self_driver
        from flash_lips.scripts.tests.test_evaluation import _RecordingEncoder, _fake_clip

        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2], 3), with_blendshapes=True)
        editor = _FixedMaskPassThrough(None)
        pool = np.zeros((1, SIZE, SIZE, 3), dtype=np.uint8)
        with pytest.raises(TypeError, match="carries no editor mask"):
            run_editor(_RecordingEncoder(), editor, clip, self_driver(clip), pool, "stage1")

    def test_the_seam_masks_are_the_editors_mask(self, tmp_path):
        from flash_lips.scripts.evaluation import metrics as M
        from flash_lips.scripts.evaluation.clip import load_clip
        from flash_lips.scripts.tests.test_evaluation import _fake_clip

        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2], 3), with_blendshapes=True)
        region = _region()
        fixed, fixed_lips = M.masks_of(clip.landmarks, (SIZE, SIZE), EditorMask.fixed(region))
        landmark, lips = M.masks_of(clip.landmarks, (SIZE, SIZE))
        np.testing.assert_array_equal(fixed, np.broadcast_to(region, fixed.shape).astype(np.float32))
        np.testing.assert_array_equal(fixed_lips, lips)
        generator = MaskGenerator(image_size=(SIZE, SIZE), landmarks=clip.landmarks)
        np.testing.assert_array_equal(landmark[1], generator.create_mouth_mask(1)[0].numpy())


# --------------------------------------------------------------------------- run settings

class TestRunSettings:

    def test_the_base_config_uses_the_fixed_mask_and_no_ema_epochs(self):
        from flash_lips.scripts.training.train_config import load_config

        cfg = load_config()
        assert cfg.training.editor_mask == EDITOR_MASK_FIXED
        assert cfg.training.keep_ema_every_n_epochs == 0

    def test_the_ema_models_of_every_nth_epoch_are_kept(self, tmp_path, monkeypatch):
        from flash_lips.scripts.tests.test_stage1_trainer import _record_saves_with_epoch, _trainer
        from flash_lips.scripts.training import stage1_trainer

        trainer = _trainer(tmp_path)
        trainer.keep_ema_every_n_epochs = 2
        trainer.train_epoch = lambda loader: {"total": 0.0, "l1_pixel_masked": 0.0}
        trainer.validate = lambda loader: {"total": 1.0, "l1_pixel_masked": 0.0}
        trainer.validate_ema = lambda loader: {"total": 1.0}
        saves = []
        monkeypatch.setattr(stage1_trainer, "save_flashlips_encoder", _record_saves_with_epoch(saves))
        monkeypatch.setattr(stage1_trainer, "save_visual_editor", _record_saves_with_epoch(saves))
        trainer.train(None, None, epochs=5)

        kept = [(epoch, name) for epoch, name, _ in saves if "_ema_epoch" in name]
        assert kept == [
            (1, "lips_encoder_ema_epoch001.pt"), (1, "visual_editor_ema_epoch001.pt"),
            (3, "lips_encoder_ema_epoch003.pt"), (3, "visual_editor_ema_epoch003.pt"),
        ]

    @pytest.mark.parametrize("n,use_ema", [(-1, True), (2, False)])
    def test_ema_epochs_need_a_positive_interval_and_the_ema(self, tmp_path, n, use_ema):
        from flash_lips.scripts.tests.test_stage1_trainer import _TinyEditor, _TinyLipsEncoder
        from flash_lips.scripts.training.stage1_trainer import Stage1Trainer

        encoder, editor = _TinyLipsEncoder(), _TinyEditor()
        with pytest.raises(ValueError, match="keep_ema_every_n_epochs"):
            Stage1Trainer(
                encoder, editor, criterion=torch.nn.Identity(),
                optimizer=torch.optim.AdamW(list(encoder.parameters()) + list(editor.parameters())),
                device=CPU, output_dir=tmp_path, use_amp=False, use_ema=use_ema, total_epochs=1,
                keep_ema_every_n_epochs=n,
            )

    def test_only_the_ema_epochs_selection_fetches_them(self):
        from flash_lips.scripts.deployment.ec2_transfer import CHECKPOINT_SELECTIONS

        def fetched(selection, name):
            return any(fnmatch.fnmatch(name, pattern) for pattern in CHECKPOINT_SELECTIONS[selection])

        assert fetched("ema-epochs", "visual_editor_ema_epoch004.pt")
        assert fetched("ema-epochs", "lips_encoder_ema_epoch004.pt")
        assert fetched("ema-epochs", "visual_editor_ema_best.pt")
        assert not fetched("ema-epochs", "visual_editor_ema_latest_epoch004.pt")
        assert not fetched("ema-epochs", "visual_editor_latest_epoch004.pt")
        for selection in ("ema-best", "best", "best-final"):
            assert not fetched(selection, "visual_editor_ema_epoch004.pt")


# --------------------------------------------------------------------------- the larger fixed masks

# The fixed masks made from the union alone (the shapes made from the face outline need the
# frames' landmarks too)
ARM_NAMES = tuple(name for name in FIXED_REGIONS if name != EDITOR_MASK_FIXED and not FIXED_REGIONS[name].from_outline)
RAISED, RECTANGLE_RAISED = "fixed_raised16", "fixed_rectangle_raised16"
OVAL_OUTLINE, LOWER_HEAD = "fixed_oval_outline10_raised16", "fixed_lower_head10_raised16"
OUTLINE_SHAPES = (OVAL_OUTLINE, LOWER_HEAD)
NOSE_CUT = "fixed_lower_head10_raised16_nose"
OBAMA_TRAIN = Path(__file__).parents[2] / "data" / "characters" / "obama_bench_train"
# The data EX-25's table was computed from (docs/tickets/experiments/tickets/EX-25-a-larger-hole,
# "The parts and the arms"): the SHA-256 of its landmarks.npy and of its training split's indices
OBAMA_TRAIN_LANDMARKS_SHA256 = "faed6484f083955e9284fa0507f19c65ec01569b5afeeb1e77e23f31a8db592e"
OBAMA_TRAIN_SPLIT_SHA256 = "7d724e5a"


def _sloped_region():
    """A region like the fixed one: its top edge slopes down away from the middle."""
    region = np.zeros((SIZE, SIZE), dtype=bool)
    for col in range(30, SIZE - 30):
        region[150 + abs(col - SIZE // 2) // 3:, col] = True
    return region | region[:, ::-1]


class TestLargerFixedRegions:

    def test_every_fixed_mask_holds_the_union_and_the_names_are_distinct(self):
        from flash_lips.scripts.training.mask_generator import shaped_region

        region = _sloped_region()
        np.testing.assert_array_equal(shaped_region(region, FIXED_REGIONS[EDITOR_MASK_FIXED]), region)
        for name in ARM_NAMES:
            shaped = shaped_region(region, FIXED_REGIONS[name])
            assert (shaped >= region).all() and shaped.sum() > region.sum(), name
            np.testing.assert_array_equal(shaped, shaped[:, ::-1])
        assert len(set(EDITOR_MASKS)) == len(EDITOR_MASKS) == len(FIXED_REGIONS) + 1

    def test_each_shape_does_what_its_name_says(self):
        from flash_lips.scripts.training.mask_generator import rectangle_bounds, shaped_region

        region = _sloped_region()
        top, bottom, left, right = rectangle_bounds(region)
        raise_px = FIXED_REGIONS[RAISED].raise_px
        raised = shaped_region(region, FIXED_REGIONS[RAISED])
        for col in range(left, right + 1):
            assert np.argmax(raised[:, col]) == np.argmax(region[:, col]) - raise_px
        np.testing.assert_array_equal(raised[:, :left], False)
        rectangle = np.zeros_like(region)
        rectangle[top:bottom + 1, left:right + 1] = True
        np.testing.assert_array_equal(shaped_region(region, FIXED_REGIONS["fixed_rectangle"]), rectangle)
        rectangle[top - FIXED_REGIONS[RECTANGLE_RAISED].raise_px:top] = rectangle[top]
        np.testing.assert_array_equal(shaped_region(region, FIXED_REGIONS[RECTANGLE_RAISED]), rectangle)
        grow = FIXED_REGIONS["fixed_grown8"].grow_px
        grown = shaped_region(region, FIXED_REGIONS["fixed_grown8"])
        assert rectangle_bounds(grown) == (top - grow, bottom, left - grow, right + grow)

    def test_the_probes_arms_are_the_trained_regions(self):
        from flash_lips.scripts.evaluation import face_parts
        from flash_lips.scripts.training.mask_generator import shaped_region

        region = _sloped_region()
        holes = face_parts.larger_holes(region)
        assert set(face_parts.ARM_EDITOR_MASKS.values()) <= set(ARM_NAMES)
        for letter, name in face_parts.ARM_EDITOR_MASKS.items():
            np.testing.assert_array_equal(holes[face_parts.ARMS[letter]], shaped_region(region, FIXED_REGIONS[name]))

    @pytest.mark.skipif(not (OBAMA_TRAIN / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE).exists(),
                        reason="obama_bench_train is not prepared in data/characters")
    def test_the_arms_of_obama_bench_train_are_the_tickets(self):
        """EX-25's table (each arm's share of the crop, rows and columns), and the half-oval's."""
        import hashlib

        from flash_lips.scripts.data.editor_mask_files import split_digest, train_split_file
        from flash_lips.scripts.training.mask_generator import editor_region, rectangle_bounds

        landmarks_file = OBAMA_TRAIN / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE
        if (hashlib.sha256(landmarks_file.read_bytes()).hexdigest() != OBAMA_TRAIN_LANDMARKS_SHA256
                or not split_digest(train_split_file(OBAMA_TRAIN)).startswith(OBAMA_TRAIN_SPLIT_SHA256)):
            pytest.skip("obama_bench_train's landmarks or training split are not those of EX-25's table")
        landmarks = np.load(landmarks_file)
        train = [int(i) for i in train_split_file(OBAMA_TRAIN).read_text().split()]
        expected = {  # name: (percent, rows, columns)
            EDITOR_MASK_FIXED: (28.2, (146, 255), (28, 227)),
            "fixed_grown8": (32.6, (138, 255), (20, 235)),
            RAISED: (33.1, (130, 255), (28, 227)),
            "fixed_rectangle": (33.6, (146, 255), (28, 227)),
            RECTANGLE_RAISED: (38.5, (130, 255), (28, 227)),
            # Not EX-25's arms: on this crop the outline runs past the bottom edge while still
            # wide, so the holes made from it span the crop's width
            OVAL_OUTLINE: (46.8, (130, 255), (0, 255)),
            LOWER_HEAD: (46.1, (130, 255), (0, 255)),
            NOSE_CUT: (42.6, (130, 255), (0, 255)),
        }
        assert set(expected) == set(FIXED_REGIONS)
        for name, (percent, rows, columns) in expected.items():
            region = editor_region(name, landmarks, train)
            top, bottom, left, right = rectangle_bounds(region)
            assert (round(100 * region.mean(), 1), (top, bottom), (left, right)) == (percent, rows, columns), name

    def test_the_landmark_mask_has_no_region(self):
        from flash_lips.scripts.training.mask_generator import editor_region

        with pytest.raises(ValueError, match="no fixed region"):
            editor_region(EDITOR_MASK_LANDMARKS, np.zeros((1, 106, 2)), [0])
        with pytest.raises(ValueError, match="editor mask must be one of"):
            editor_region("fixed_raised99", np.zeros((1, 106, 2)), [0])


def _face_landmarks(frames=24, chin_drop=20.0, turn=8.0):
    """(N, 106, 2) landmarks of a drawn face: an outline that runs from the temples down to
    the chin along an ellipse, shifted sideways by the head's turn and lengthened by the
    mouth's opening, a mouth inside it, and a nose from between the eyes down to a base that
    drops a little with the opening; the other points sit between the eyes."""
    landmarks = np.zeros((frames, PIPELINE_CONFIG.N_LANDMARKS, 2))
    polygon = list(PIPELINE_CONFIG.FACE_OUTLINE_POLYGON)
    mouth = range(PIPELINE_CONFIG.MOUTH_ALL_START, PIPELINE_CONFIG.MOUTH_ALL_END)
    for k in range(frames):
        opening = k / max(frames - 1, 1)
        cx, cy = (SIZE - 1) / 2 + turn * np.sin(2 * np.pi * k / frames), 110.0
        a, b = 85.0, 100.0 + chin_drop * opening
        landmarks[k, :] = (cx, cy - 30)
        angles = (np.pi + 0.4) - np.arange(len(polygon)) * (np.pi + 0.8) / (len(polygon) - 1)
        landmarks[k, polygon] = np.stack([cx + a * np.cos(angles), cy + b * np.sin(angles)], 1)
        mouth_angles = 2 * np.pi * np.arange(len(mouth)) / len(mouth)
        landmarks[k, list(mouth)] = np.stack(
            [cx + 25 * np.cos(mouth_angles), cy + 0.45 * b + (6 + 12 * opening) * np.sin(mouth_angles)], 1)
        # Around the nose from the bridge's top: down the left side, the base, up the right side
        nose = [(0, -30), (-6, -27), (-9, -5), (-14, 5), (-9, 10), (-4, 12), (0, 14 + 4 * opening),
                (4, 12), (9, 10), (14, 5), (9, -5), (6, -27)]
        landmarks[k, list(PIPELINE_CONFIG.NOSE_POLYGON)] = np.array(nose) + (cx, cy)
    return landmarks


def _least_height(region, top, half_width):
    """The least height of a half-ellipse of the half-width, its flat top on the row and its
    centre on the crop's middle column, that holds the centres of the region's pixels; inf
    if none does."""
    rows, cols = np.nonzero(region)
    dx, dy = np.abs(cols - (region.shape[1] - 1) / 2), rows - top
    if (dx > half_width).any() or (dx[dy > 0] >= half_width).any():
        return np.inf
    return float(np.max(dy[dy > 0] / np.sqrt(1 - (dx[dy > 0] / half_width) ** 2)))


def _outline_shapes(landmarks):
    """{name: region} of the shapes made from the face outline, and the Rectangle hole's."""
    from flash_lips.scripts.training.mask_generator import editor_region

    frames = range(len(landmarks))
    return {name: editor_region(name, landmarks, frames) for name in (RECTANGLE_RAISED, *OUTLINE_SHAPES)}


class TestFaceOutlineShapes:
    """The holes made from the training frames' face outline below the Rectangle hole's flat
    top: the smallest half-ellipse that holds the outline (fixed_oval_outline10_raised16) and
    the outline itself, the lower head (fixed_lower_head10_raised16)."""

    @pytest.mark.parametrize("name", OUTLINE_SHAPES)
    def test_it_holds_every_frames_outline_below_the_top_with_its_margin(self, name):
        from flash_lips.scripts.training.mask_generator import rectangle_bounds

        landmarks = _face_landmarks()
        shapes = _outline_shapes(landmarks)
        hole, top = shapes[name], rectangle_bounds(shapes[RECTANGLE_RAISED])[0]
        margin = FIXED_REGIONS[name].outline_margin_px
        outline = landmarks[:, PIPELINE_CONFIG.FACE_OUTLINE_START:PIPELINE_CONFIG.FACE_OUTLINE_END].reshape(-1, 2)
        offsets = [(dx, dy) for dx in range(-margin, margin + 1) for dy in range(-margin, margin + 1)
                   if dx * dx + dy * dy <= margin * margin]
        for x, y in np.rint(outline).astype(int):
            for dx, dy in offsets:
                if top <= y + dy < SIZE and 0 <= x + dx < SIZE:
                    assert hole[y + dy, x + dx] and hole[y + dy, SIZE - 1 - (x + dx)]
        if name == LOWER_HEAD:
            polygon = np.rint(landmarks[0, list(PIPELINE_CONFIG.FACE_OUTLINE_POLYGON)]).astype(np.int32)
            face = np.zeros((SIZE, SIZE), dtype=np.uint8)
            cv2.fillPoly(face, [polygon], 1)
            face[:top] = 0
            assert (hole >= face.astype(bool)).all()

    @pytest.mark.parametrize("name", OUTLINE_SHAPES)
    def test_it_holds_every_frames_mouth_and_jaw_hull(self, name):
        from flash_lips.scripts.training.mask_generator import mouth_hulls

        landmarks = _face_landmarks()
        assert (_outline_shapes(landmarks)[name] >= mouth_hulls(landmarks, (SIZE, SIZE))).all()

    @pytest.mark.parametrize("name", OUTLINE_SHAPES)
    def test_it_is_symmetric_and_flat_topped_on_the_rectangles_top_row(self, name):
        from flash_lips.scripts.training.mask_generator import rectangle_bounds

        shapes = _outline_shapes(_face_landmarks())
        hole, top = shapes[name], rectangle_bounds(shapes[RECTANGLE_RAISED])[0]
        assert FIXED_REGIONS[name].raise_px == FIXED_REGIONS[RECTANGLE_RAISED].raise_px
        np.testing.assert_array_equal(hole, hole[:, ::-1])
        assert rectangle_bounds(hole)[0] == top and not hole[:top].any()
        assert hole[top].sum() == hole[top:].sum(1).max(), "widest at the flat top"

    @pytest.mark.parametrize("name", OUTLINE_SHAPES)
    def test_it_closes_inside_the_crop_when_the_chin_and_margin_do(self, name):
        landmarks = _face_landmarks()
        assert landmarks[..., 1].max() + FIXED_REGIONS[name].outline_margin_px < SIZE - 2
        hole = _outline_shapes(landmarks)[name]
        assert not hole[SIZE - 1].any()
        bottom = int(np.nonzero(hole.any(1))[0].max())
        assert hole[bottom].sum() < hole[bottom - 10].sum(), "it narrows under the chin"

    def test_the_half_oval_is_the_smallest_that_holds_the_outline(self):
        from flash_lips.scripts.training.mask_generator import HalfOval, fit_half_oval, outline_half_oval, rectangle_bounds

        landmarks = _face_landmarks()
        shapes = _outline_shapes(landmarks)
        top, margin = rectangle_bounds(shapes[RECTANGLE_RAISED])[0], FIXED_REGIONS[OVAL_OUTLINE].outline_margin_px
        np.testing.assert_array_equal(outline_half_oval(landmarks, (SIZE, SIZE), margin, top), shapes[OVAL_OUTLINE])
        held = shapes[LOWER_HEAD] & False
        outline = np.rint(landmarks[:, :PIPELINE_CONFIG.FACE_OUTLINE_END].reshape(-1, 2)).astype(int)
        held[np.clip(outline[:, 1], 0, SIZE - 1), np.clip(outline[:, 0], 0, SIZE - 1)] = True
        held[:top] = False
        held |= held[:, ::-1]
        fit = fit_half_oval(held, top)
        assert (fit.top, fit.centre) == (top, (SIZE - 1) / 2)
        assert fit.height == pytest.approx(_least_height(held, top, fit.half_width))
        area = fit.half_width * fit.height
        for half_width in np.linspace(0.5 * fit.half_width, 2.0 * fit.half_width, 601):
            assert half_width * _least_height(held, top, half_width) >= area * (1 - 1e-9)
        lower = HalfOval(fit.top, fit.centre, fit.half_width, 0.999 * fit.height).mask(held.shape)
        narrower = HalfOval(fit.top, fit.centre, 0.999 * fit.half_width, fit.height).mask(held.shape)
        assert (held & ~lower).any() and (held & ~narrower).any(), "a pixel bounds the fit"

    def test_a_fit_that_leaves_a_pixel_outside_is_an_error(self, monkeypatch):
        from dataclasses import replace

        from flash_lips.scripts.training import mask_generator

        held = np.zeros((SIZE, SIZE), dtype=bool)
        held[100:200, 60:196] = True
        fit = mask_generator.fit_half_oval(held, 100)
        monkeypatch.setattr(mask_generator, "fit_half_oval", lambda region, top: replace(fit, height=fit.height / 2))
        with pytest.raises(RuntimeError, match="outside"):
            mask_generator.half_oval(held, 100)

    @pytest.mark.parametrize("name", OUTLINE_SHAPES)
    def test_a_mouth_outside_the_outline_is_an_error(self, name):
        landmarks = _face_landmarks()
        mouth = slice(PIPELINE_CONFIG.MOUTH_ALL_START, PIPELINE_CONFIG.MOUTH_ALL_END)
        centre = landmarks[:, mouth].mean(1, keepdims=True)
        landmarks[:, mouth] = centre + 4.0 * (landmarks[:, mouth] - centre)
        with pytest.raises(RuntimeError, match="mouth-and-jaw hulls"):
            _outline_shapes(landmarks)

    def test_a_shape_made_from_the_outline_needs_the_landmarks(self):
        from flash_lips.scripts.training.mask_generator import fixed_region, shaped_region

        landmarks = _face_landmarks()
        region = fixed_region(landmarks, range(len(landmarks)))
        for name in OUTLINE_SHAPES:
            with pytest.raises(ValueError, match="needs the training frames' landmarks"):
                shaped_region(region, FIXED_REGIONS[name])

    def test_a_region_on_the_top_row_only_has_no_half_oval(self):
        from flash_lips.scripts.training.mask_generator import fit_half_oval

        region = np.zeros((SIZE, SIZE), dtype=bool)
        region[100, 50:SIZE - 50] = True
        with pytest.raises(ValueError, match="top row only"):
            fit_half_oval(region, 100)
        with pytest.raises(ValueError, match="above the half-oval's top row"):
            fit_half_oval(region, 101)

    def test_the_shapes_fields(self):
        with pytest.raises(ValueError, match="one of a rectangle"):
            FixedRegionShape(rectangle=True, lower_head=True)
        with pytest.raises(ValueError, match="one of a rectangle"):
            FixedRegionShape(half_oval=True, lower_head=True)
        with pytest.raises(ValueError, match="not made from it"):
            FixedRegionShape(rectangle=True, outline_margin_px=10)
        with pytest.raises(ValueError, match="radius"):
            FixedRegionShape(lower_head=True, outline_margin_px=-1)
        assert FIXED_REGIONS[OVAL_OUTLINE].scaled(0.8) == FixedRegionShape(raise_px=13, half_oval=True, outline_margin_px=8)
        assert FIXED_REGIONS[LOWER_HEAD].scaled(0.8) == FixedRegionShape(raise_px=13, lower_head=True, outline_margin_px=8)

    def test_a_record_without_a_field_has_the_fields_default(self):
        written_before_the_outline_shapes = {"grow_px": 0, "raise_px": 16, "rectangle": True}
        assert FIXED_REGIONS[RECTANGLE_RAISED].matches_record(written_before_the_outline_shapes)
        for name in OUTLINE_SHAPES:
            assert not FIXED_REGIONS[name].matches_record(written_before_the_outline_shapes)
            assert FIXED_REGIONS[name].matches_record(json.loads(json.dumps(FIXED_REGIONS[name].as_record())))
            assert not FIXED_REGIONS[name].matches_record({**FIXED_REGIONS[name].as_record(), "unknown": 1})
        assert not FIXED_REGIONS[OVAL_OUTLINE].matches_record(FIXED_REGIONS[LOWER_HEAD].as_record())


def _noses(landmarks):
    """(H, W) bool: the union of the frames' nose polygons, filled."""
    noses = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for frame in landmarks:
        cv2.fillPoly(noses, [np.rint(frame[list(PIPELINE_CONFIG.NOSE_POLYGON)]).astype(np.int32)], 1)
    return noses.astype(bool)


class TestNoseCut:
    """The lower head with the training frames' noses cut out of it where no frame's mouth is
    (fixed_lower_head10_raised16_nose)."""

    def test_it_is_the_lower_head_less_the_mirrored_noses_outside_the_mirrored_mouths(self):
        from flash_lips.scripts.training.mask_generator import editor_region, mouth_hulls, rectangle_bounds

        landmarks = _face_landmarks()
        frames = range(len(landmarks))
        lower_head, cut = editor_region(LOWER_HEAD, landmarks, frames), editor_region(NOSE_CUT, landmarks, frames)
        noses, hulls = _noses(landmarks), mouth_hulls(landmarks, (SIZE, SIZE))
        np.testing.assert_array_equal(cut, lower_head & (~(noses | noses[:, ::-1]) | hulls | hulls[:, ::-1]))
        assert (lower_head & noses).any() and not (cut & noses & ~hulls).any(), "the nose below the top is cut out"
        np.testing.assert_array_equal(cut, cut[:, ::-1])
        assert rectangle_bounds(cut)[0] == rectangle_bounds(lower_head)[0]
        assert (cut >= hulls).all()

    def test_a_nose_over_another_frames_mouth_leaves_that_mouth_hidden(self):
        from flash_lips.scripts.training.mask_generator import editor_region, mouth_hulls

        landmarks = _face_landmarks()
        hulls = mouth_hulls(landmarks, (SIZE, SIZE))
        landmarks[0, PIPELINE_CONFIG.NOSE_POLYGON[6], 1] = np.nonzero(hulls.any(1))[0].min() + 6
        hulls = mouth_hulls(landmarks, (SIZE, SIZE))
        over = _noses(landmarks) & hulls
        assert over.any()
        cut = editor_region(NOSE_CUT, landmarks, range(len(landmarks)))
        assert cut[over].all() and (cut >= hulls).all()

    def test_the_shapes_field(self):
        with pytest.raises(ValueError, match="cut_nose"):
            FixedRegionShape(rectangle=True, cut_nose=True)
        with pytest.raises(ValueError, match="cut_nose"):
            FixedRegionShape(raise_px=16, cut_nose=True)
        assert FIXED_REGIONS[NOSE_CUT].scaled(0.8) == FixedRegionShape(
            raise_px=13, lower_head=True, outline_margin_px=8, cut_nose=True)
        lower_heads_record = {key: value for key, value in FIXED_REGIONS[LOWER_HEAD].as_record().items()
                              if key != "cut_nose"}
        assert FIXED_REGIONS[LOWER_HEAD].matches_record(lower_heads_record)
        assert not FIXED_REGIONS[NOSE_CUT].matches_record(lower_heads_record)
        assert FIXED_REGIONS[NOSE_CUT].matches_record(json.loads(json.dumps(FIXED_REGIONS[NOSE_CUT].as_record())))


class TestLargerFixedMaskFiles:

    def test_the_plain_unions_files_keep_their_names(self):
        latents_dir = Path("latents")
        assert [p.name for p in region_files(latents_dir, EDITOR_MASK_FIXED)] == \
            ["editor_mask_fixed.npy", "editor_mask_fixed.json"]
        assert [p.name for p in masked_latent_files(latents_dir, EDITOR_MASK_FIXED)] == \
            ["latents_masked_fixed.npy", "latents_masked_fixed_flipped.npy"]
        assert [p.name for p in masked_latent_files(latents_dir, EDITOR_MASK_LANDMARKS)] == \
            [FILES.LATENTS_MASKED_FILE, FILES.LATENTS_MASKED_FLIPPED_FILE]

    def test_every_mask_has_files_of_its_own(self):
        latents_dir = Path("latents")
        names = [p.name for mask in EDITOR_MASKS for p in masked_latent_files(latents_dir, mask)]
        names += [p.name for mask in FIXED_REGIONS for p in region_files(latents_dir, mask)]
        assert len(set(names)) == len(names)
        assert all(RAISED in name for name in
                   [p.name for p in (*masked_latent_files(latents_dir, RAISED), *region_files(latents_dir, RAISED))])

    @pytest.mark.parametrize("name", ["fixed_raised99", "rectangle"])
    def test_unknown_names_are_refused(self, name):
        with pytest.raises(ValueError, match="editor mask must be one of"):
            masked_latent_files(Path("latents"), name)
        with pytest.raises(ValueError, match="fixed editor masks are"):
            region_files(Path("latents"), name)

    def test_an_arms_latents_sit_beside_the_unions(self, tmp_path, mirror_blind_vae):
        from flash_lips.scripts.training.mask_generator import editor_region

        char_dir = _fixed_character(tmp_path)
        latents_dir = char_dir / FILES.LATENTS_DIR
        union_files = [*region_files(latents_dir, EDITOR_MASK_FIXED), *masked_latent_files(latents_dir, EDITOR_MASK_FIXED)]
        before = [path.read_bytes() for path in union_files]

        precompute_latents(NAME, tmp_path, device=CPU, editor_mask=RAISED)

        assert [path.read_bytes() for path in union_files] == before, "the union's files are kept as they are"
        train = _split(char_dir, FILES.TRAIN_SPLIT)
        region = np.load(_region_file(char_dir, RAISED)).astype(bool)
        np.testing.assert_array_equal(region, editor_region(RAISED, _landmarks(char_dir), train))
        record = json.loads(_record_file(char_dir, RAISED).read_text())
        assert record["editor_mask"] == RAISED
        assert record["shape"] == FIXED_REGIONS[RAISED].as_record()
        masked, masked_flipped = (np.load(p) for p in masked_latent_files(latents_dir, RAISED))
        encode = lambda image: mirror_blind_vae.encode(image[None])[0].numpy().astype(np.float16)
        mask = torch.from_numpy(region.astype(np.float32))
        for stem in (0, 7, 19):
            frame_masked = _load_frame(char_dir, stem) * (1.0 - mask)
            np.testing.assert_array_equal(masked[stem], encode(frame_masked))
            np.testing.assert_array_equal(masked_flipped[stem], encode(frame_masked.flip(-1)))
        assert load_editor_mask(char_dir, EDITOR_MASK_FIXED) == EditorMask.fixed(
            editor_region(EDITOR_MASK_FIXED, _landmarks(char_dir), train))
        assert load_editor_mask(char_dir, RAISED) == EditorMask.fixed(region, RAISED)

    def test_the_dataset_of_an_arm_masks_with_the_arms_region(self, tmp_path, mirror_blind_vae):
        char_dir = _fixed_character(tmp_path, RECTANGLE_RAISED)
        region = np.load(_region_file(char_dir, RECTANGLE_RAISED)).astype(bool)
        masked = np.load(masked_latent_files(char_dir / FILES.LATENTS_DIR, RECTANGLE_RAISED)[0])
        dataset = _dataset(tmp_path, RECTANGLE_RAISED, split="val")
        assert dataset.editor_mask == EditorMask.fixed(region, RECTANGLE_RAISED)
        expected = torch.from_numpy(region.astype(np.float32))[None]
        for i in range(len(dataset)):
            item = dataset[i]
            assert torch.equal(item["editor_mask"], expected)
            assert torch.equal(item["reference_editor_mask"], expected)
            assert torch.equal(item["target_masked"], item["target"] * (1.0 - expected))
            assert torch.equal(item["z_target_masked"], torch.from_numpy(masked[item["frame_idx"]].astype(np.float32)))

    def test_an_arm_without_its_files_is_refused_with_the_command(self, tmp_path, mirror_blind_vae):
        _fixed_character(tmp_path)  # the union's files only
        with pytest.raises(FileNotFoundError, match=f"--editor-mask {RAISED}$"):
            _dataset(tmp_path, RAISED)

    def test_a_record_of_another_shape_is_refused(self, tmp_path, mirror_blind_vae):
        char_dir = _fixed_character(tmp_path, RAISED)
        record = json.loads(_record_file(char_dir, RAISED).read_text())
        record["shape"] = FixedRegionShape(raise_px=8).as_record()
        _record_file(char_dir, RAISED).write_text(json.dumps(record))
        with pytest.raises(ValueError, match=f"shape.*--editor-mask {RAISED} --overwrite"):
            load_editor_mask(char_dir, RAISED)

    def test_a_record_without_the_shape_is_the_plain_unions(self, tmp_path, mirror_blind_vae):
        """Records written before the larger masks have no shape: the union's still loads."""
        char_dir = _fixed_character(tmp_path)
        precompute_latents(NAME, tmp_path, device=CPU, editor_mask=RAISED)
        for name in (EDITOR_MASK_FIXED, RAISED):
            record = json.loads(_record_file(char_dir, name).read_text())
            del record["shape"]
            _record_file(char_dir, name).write_text(json.dumps(record))
        assert load_editor_mask(char_dir, EDITOR_MASK_FIXED).name == EDITOR_MASK_FIXED
        with pytest.raises(ValueError, match="shape"):
            load_editor_mask(char_dir, RAISED)

    @pytest.mark.parametrize("name", (*OUTLINE_SHAPES, NOSE_CUT))
    def test_an_outline_shapes_files_record_its_shape(self, tmp_path, mirror_blind_vae, name):
        from flash_lips.scripts.training.mask_generator import editor_region

        char_dir = _fixed_character(tmp_path, name)
        region = np.load(_region_file(char_dir, name)).astype(bool)
        np.testing.assert_array_equal(region, editor_region(name, _landmarks(char_dir), _split(char_dir, FILES.TRAIN_SPLIT)))
        record = json.loads(_record_file(char_dir, name).read_text())
        assert FixedRegionShape(**record["shape"]) == FIXED_REGIONS[name]
        assert load_editor_mask(char_dir, name) == EditorMask.fixed(region, name)
        record["shape"]["outline_margin_px"] += 1
        _record_file(char_dir, name).write_text(json.dumps(record))
        with pytest.raises(ValueError, match=f"shape.*--editor-mask {name} --overwrite"):
            load_editor_mask(char_dir, name)

    def test_a_record_written_before_the_outline_shapes_loads(self, tmp_path, mirror_blind_vae):
        char_dir = _fixed_character(tmp_path, RECTANGLE_RAISED)
        record = json.loads(_record_file(char_dir, RECTANGLE_RAISED).read_text())
        record["shape"] = {key: record["shape"][key] for key in ("grow_px", "raise_px", "rectangle")}
        _record_file(char_dir, RECTANGLE_RAISED).write_text(json.dumps(record))
        assert load_editor_mask(char_dir, RECTANGLE_RAISED).name == RECTANGLE_RAISED

    def test_precompute_refuses_an_unknown_mask(self, tmp_path):
        make_character(tmp_path, NAME, frames=20)
        with pytest.raises(ValueError, match="editor mask must be one of"):
            precompute_latents(NAME, tmp_path, device=CPU, editor_mask="fixed_raised99")


class TestLargerFixedMaskSettings:

    def test_training_refuses_an_unknown_mask_before_reading_data(self, tmp_path):
        from flash_lips.scripts.training.train_config import load_config
        from flash_lips.scripts.training.train_stage1 import make_datasets

        cfg = load_config(overrides=[f"run.data_root={tmp_path.as_posix()}", "run.character=missing",
                                     "training.editor_mask=fixed_raised99"])
        with pytest.raises(ValueError, match="editor mask must be one of"):
            make_datasets(cfg)

    @pytest.mark.parametrize("name", (*ARM_NAMES, *OUTLINE_SHAPES))
    def test_training_takes_each_arm(self, tmp_path, name):
        from flash_lips.scripts.training.train_config import load_config
        from flash_lips.scripts.training.train_stage1 import make_datasets

        cfg = load_config(overrides=[f"run.data_root={tmp_path.as_posix()}", "run.character=missing",
                                     f"training.editor_mask={name}"])
        assert cfg.training.editor_mask == name
        with pytest.raises(FileNotFoundError):  # past the name's check, at the missing character
            make_datasets(cfg)

    def test_masks_of_one_region_and_two_names_differ(self):
        region = _region()
        assert EditorMask.fixed(region, RAISED) == EditorMask.fixed(region, RAISED)
        assert EditorMask.fixed(region, RAISED) != EditorMask.fixed(region)
        assert EditorMask.fixed(region, RAISED).describe().startswith(f"{RAISED} (")

    @pytest.mark.parametrize("kind,name", [
        (EDITOR_MASK_FIXED, EDITOR_MASK_LANDMARKS),
        (EDITOR_MASK_LANDMARKS, RAISED),
        (EDITOR_MASK_FIXED, "fixed_raised99"),
    ])
    def test_a_name_of_another_kind_is_refused(self, kind, name):
        region = _region() if kind == EDITOR_MASK_FIXED else None
        with pytest.raises(ValueError):
            EditorMask(kind, region, name)


class TestLargerFixedMaskCheckpoints:

    def test_a_checkpoint_records_the_arms_region_and_name(self, tmp_path, tiny_editor):
        from flash_lips.scripts.models.visual_editor import load_checkpoint, read_editor_mask, save_visual_editor

        mask = EditorMask.fixed(_sloped_region(), RAISED)
        path = save_visual_editor(tiny_editor(mask), None, 0, tmp_path, filename="visual_editor_ema_epoch004.pt")

        saved = torch.load(path, map_location="cpu", weights_only=False)
        assert saved["model_config"][CHECKPOINT_KIND_KEY] == EDITOR_MASK_FIXED
        assert saved[CHECKPOINT_NAME_KEY] == RAISED
        np.testing.assert_array_equal(saved[CHECKPOINT_REGION_KEY].numpy().astype(bool), mask.region)
        loaded = load_checkpoint(path, device=CPU).model.editor_mask
        assert loaded == mask and loaded.name == RAISED
        assert read_editor_mask(path) == mask

    def test_a_fixed_checkpoint_without_the_name_is_the_plain_unions(self, tmp_path, tiny_editor):
        from flash_lips.scripts.models.visual_editor import load_checkpoint, save_visual_editor

        path = save_visual_editor(tiny_editor(EditorMask.fixed(_region())), None, 0, tmp_path, filename="v.pt")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        del checkpoint[CHECKPOINT_NAME_KEY]
        torch.save(checkpoint, path)
        assert load_checkpoint(path, device=CPU).model.editor_mask == EditorMask.fixed(_region())

    def test_the_compare_tool_reads_the_arms_hole_from_its_checkpoint(self, tmp_path, tiny_editor):
        from flash_lips.scripts.evaluation.tools.compare_videos.build import load_hole
        from flash_lips.scripts.models.visual_editor import save_visual_editor

        mask = EditorMask.fixed(_sloped_region(), RECTANGLE_RAISED)
        path = save_visual_editor(tiny_editor(mask), None, 0, tmp_path, filename="visual_editor_ema_epoch004.pt")
        np.testing.assert_array_equal(load_hole(path), mask.region)

    def test_the_compare_tool_reads_a_region_file_checked_by_its_record(self, tmp_path):
        from flash_lips.scripts.evaluation.tools.compare_videos.build import load_hole
        from flash_lips.scripts.models.editor_mask import region_digest

        region = _sloped_region()
        path = tmp_path / f"editor_mask_{RECTANGLE_RAISED}.npy"
        np.save(path, region.astype(np.float32))
        with pytest.raises(FileNotFoundError, match="record"):
            load_hole(path)
        record = path.with_suffix(".json")
        record.write_text(json.dumps({"editor_mask": RECTANGLE_RAISED, "region_sha256": region_digest(region)}))
        np.testing.assert_array_equal(load_hole(path), region)
        record.write_text(json.dumps({"editor_mask": RECTANGLE_RAISED, "region_sha256": region_digest(~region)}))
        with pytest.raises(ValueError, match="record"):
            load_hole(path)

    def test_the_harness_zeroes_and_scores_the_arms_hole(self, tmp_path):
        from flash_lips.scripts.evaluation import metrics as M
        from flash_lips.scripts.evaluation.clip import load_clip
        from flash_lips.scripts.evaluation.stage1 import run_editor, self_driver
        from flash_lips.scripts.tests.test_evaluation import _RecordingEncoder, _fake_clip

        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2], 3), with_blendshapes=True)
        mask = EditorMask.fixed(_sloped_region(), RAISED)
        pool = np.full((1, SIZE, SIZE, 3), 200, dtype=np.uint8)
        out = run_editor(_RecordingEncoder(), _FixedMaskPassThrough(mask), clip, self_driver(clip), pool, "stage1")
        np.testing.assert_allclose(out, np.round(clip.frames * (1.0 - mask.region[None, ..., None])), atol=1)
        seam_masks, _ = M.masks_of(clip.landmarks, (SIZE, SIZE), mask)
        np.testing.assert_array_equal(seam_masks, np.broadcast_to(mask.region, seam_masks.shape).astype(np.float32))

    def test_resuming_with_another_fixed_mask_is_refused(self, tmp_path, monkeypatch):
        """build_trainer resumes a run's editor only with the mask it was trained with, by
        name as well as by region."""
        from flash_lips.scripts.training import train_stage1
        from flash_lips.scripts.training.train_config import load_config

        from flash_lips.scripts.data.crop import Crop
        from flash_lips.scripts.models.provenance import crop_record

        region = _sloped_region()
        crop = Crop.placed(PIPELINE_CONFIG.DEFAULT_FACE_ALIGNMENT, SIZE)
        trainer = MagicMock()
        trainer.visual_editor.editor_mask = EditorMask.fixed(region, RAISED)
        trainer.visual_editor.input_size = SIZE
        trainer.current_epoch = 3
        monkeypatch.setattr(train_stage1.Stage1Trainer, "from_checkpoints", MagicMock(return_value=trainer))
        monkeypatch.setattr(train_stage1, "read_extra_state", lambda path: crop_record(crop))
        cfg = load_config(overrides=[f"run.resume={(tmp_path / 'visual_editor_latest_epoch003.pt').as_posix()}",
                                     "run.character=synth"])
        with pytest.raises(ValueError, match=rf"{RAISED} \(.*training\.editor_mask"):
            train_stage1.build_trainer(cfg, CPU, tmp_path, tmp_path, editor_mask=EditorMask.fixed(region), crop=crop)
        _, start_epoch = train_stage1.build_trainer(cfg, CPU, tmp_path, tmp_path,
                                                    editor_mask=EditorMask.fixed(region, RAISED), crop=crop)
        assert start_epoch == 4


# --------------------------------------------------------------------------- a borrowed region

SOURCE = "source"


def _borrowing_pair(tmp_path, mirror_blind_vae, low_frames=(3, 11)):
    """(source, character): two synthetic characters of the same crop; the source has the
    latents of the plain fixed mask, and the character's frames low_frames have their
    landmarks moved 40 px down, so their mouth leaves the source's region."""
    source = make_character(tmp_path, SOURCE, frames=FRAMES)
    precompute_latents(SOURCE, tmp_path, device=CPU, editor_mask=EDITOR_MASK_FIXED)
    char_dir = make_character(tmp_path, NAME, frames=FRAMES, seed=1)
    landmarks = _landmarks(char_dir)
    landmarks[list(low_frames), :, 1] += 40
    np.save(char_dir / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE, landmarks)
    return source, char_dir


def _without(char_dir, frames):
    """Leave frames out of the character's splits and reference pool."""
    for split_file in (FILES.TRAIN_SPLIT, FILES.VAL_SPLIT, FILES.TEST_SPLIT):
        _write_split(char_dir, split_file, [i for i in _split(char_dir, split_file) if i not in set(frames)])
    pool = char_dir / FILES.STAGE1_DIR / FILES.REFERENCE_DIR / FILES.REFERENCE_INDICES_FILE
    pool.write_text("".join(f"{i}\n" for i in pool.read_text().split() if int(i) not in set(frames)))


class TestBorrowedRegion:

    def test_frames_outside_are_those_whose_hull_or_its_mirror_image_leaves_the_region(self, tmp_path):
        from flash_lips.scripts.training.mask_generator import frames_outside, mouth_hulls

        landmarks = _landmarks(make_character(tmp_path, NAME, frames=FRAMES))
        landmarks[5, :, 0] += 30  # off-centre: inside the region, its mirror image is not
        mouth = landmarks[:, PIPELINE_CONFIG.MOUTH_ALL_START:PIPELINE_CONFIG.MOUTH_ALL_END, 1]
        openings = mouth.max(1) - mouth.min(1)
        small = np.argsort(openings)[: FRAMES // 2]
        region = mouth_hulls(landmarks[small], (SIZE, SIZE))
        region |= region[:, ::-1]
        region[:, SIZE // 2:] |= mouth_hulls(landmarks[[5]], (SIZE, SIZE))[:, SIZE // 2:]

        expected = []
        for frame in range(FRAMES):
            hull = mouth_hulls(landmarks[[frame]], (SIZE, SIZE))
            if (hull & ~region).any() or (hull[:, ::-1] & ~region).any():
                expected.append(frame)
        outside = frames_outside(landmarks, region)
        assert outside.tolist() == expected
        assert 5 in expected and 0 < len(expected) < FRAMES

    def test_a_character_takes_the_region_of_another_and_lists_its_frames_outside(self, tmp_path, mirror_blind_vae):
        from flash_lips.scripts.data.editor_mask_files import borrow_region, borrowed_files, outside_frames
        from flash_lips.scripts.training.mask_generator import frames_outside

        source, char_dir = _borrowing_pair(tmp_path, mirror_blind_vae)
        outside = borrow_region(char_dir, source, EDITOR_MASK_FIXED)

        region = np.load(_region_file(source)).astype(bool)
        np.testing.assert_array_equal(np.load(_region_file(char_dir)).astype(bool), region)
        assert outside.tolist() == frames_outside(_landmarks(char_dir), region).tolist()
        assert {3, 11} <= set(outside.tolist()) and len(outside) < FRAMES
        assert outside_frames(char_dir, EDITOR_MASK_FIXED).tolist() == outside.tolist()
        source_file, _ = borrowed_files(char_dir / FILES.LATENTS_DIR, EDITOR_MASK_FIXED)
        recorded = json.loads(source_file.read_text())
        assert recorded["character"] == SOURCE
        assert recorded["record"] == json.loads(_record_file(source).read_text())
        # The latents come next, from the borrowed region as it is
        with pytest.raises(FileNotFoundError):
            load_editor_mask(char_dir, EDITOR_MASK_FIXED)
        precompute_latents(NAME, tmp_path, device=CPU, editor_mask=EDITOR_MASK_FIXED)
        np.testing.assert_array_equal(load_editor_mask(char_dir, EDITOR_MASK_FIXED).region, region)
        record = json.loads(_record_file(char_dir).read_text())
        assert record["source"]["character"] == SOURCE and record["outside_frames"] == len(outside)

    def test_a_borrowed_region_holds_whatever_the_training_split(self, tmp_path, mirror_blind_vae):
        from flash_lips.scripts.data.editor_mask_files import borrow_region

        source, char_dir = _borrowing_pair(tmp_path, mirror_blind_vae)
        borrow_region(char_dir, source, EDITOR_MASK_FIXED)
        precompute_latents(NAME, tmp_path, device=CPU, editor_mask=EDITOR_MASK_FIXED)
        _write_split(char_dir, FILES.TRAIN_SPLIT, _split(char_dir, FILES.TRAIN_SPLIT)[::2])
        _write_split(char_dir, "train_part.txt", _split(char_dir, FILES.TRAIN_SPLIT)[:6])
        region = np.load(_region_file(source)).astype(bool)
        for train_split in (FILES.TRAIN_SPLIT, "train_part.txt"):
            np.testing.assert_array_equal(load_editor_mask(char_dir, EDITOR_MASK_FIXED, train_split).region, region)

    def test_a_region_of_its_own_must_be_made_from_the_runs_training_split(self, tmp_path, mirror_blind_vae):
        char_dir = _fixed_character(tmp_path)
        _write_split(char_dir, "train_part.txt", _split(char_dir, FILES.TRAIN_SPLIT)[:6])
        with pytest.raises(ValueError, match="borrow_editor_mask"):
            load_editor_mask(char_dir, EDITOR_MASK_FIXED, "train_part.txt")

    def test_the_dataset_refuses_frames_whose_mouth_leaves_the_region(self, tmp_path, mirror_blind_vae):
        from flash_lips.scripts.data.editor_mask_files import borrow_region

        source, char_dir = _borrowing_pair(tmp_path, mirror_blind_vae)
        outside = borrow_region(char_dir, source, EDITOR_MASK_FIXED)
        precompute_latents(NAME, tmp_path, device=CPU, editor_mask=EDITOR_MASK_FIXED)
        for split in ("train", "val"):
            if set(_split(char_dir, f"{split}.txt")) & set(outside.tolist()):
                with pytest.raises(ValueError, match="outside the fixed region borrowed"):
                    _dataset(tmp_path, EDITOR_MASK_FIXED, split)
        _without(char_dir, outside.tolist())
        for split in ("train", "val"):
            dataset = _dataset(tmp_path, EDITOR_MASK_FIXED, split)
            assert not set(dataset.frame_indices.tolist()) & set(outside.tolist())

    def test_latents_of_another_source_or_of_its_own_region_are_refused(self, tmp_path, mirror_blind_vae):
        from flash_lips.scripts.data.editor_mask_files import borrow_region, borrowed_files

        source, char_dir = _borrowing_pair(tmp_path, mirror_blind_vae)
        precompute_latents(NAME, tmp_path, device=CPU, editor_mask=EDITOR_MASK_FIXED)  # its own region
        own_record = _record_file(char_dir).read_text()
        borrow_region(char_dir, source, EDITOR_MASK_FIXED)
        assert not _record_file(char_dir).exists()  # the latents of its own region are not the borrowed one's
        _record_file(char_dir).write_text(own_record)
        with pytest.raises(ValueError):
            load_editor_mask(char_dir, EDITOR_MASK_FIXED)
        precompute_latents(NAME, tmp_path, device=CPU, editor_mask=EDITOR_MASK_FIXED)
        load_editor_mask(char_dir, EDITOR_MASK_FIXED)
        # A source record changed after the latents were made
        source_file, outside_file = borrowed_files(char_dir / FILES.LATENTS_DIR, EDITOR_MASK_FIXED)
        outside_file.write_text(outside_file.read_text() + "0\n")
        with pytest.raises(ValueError, match="outside frames"):
            load_editor_mask(char_dir, EDITOR_MASK_FIXED)

    def test_only_a_fixed_region_of_another_character_of_the_same_crop_is_borrowed(self, tmp_path, mirror_blind_vae):
        from flash_lips.scripts.data.crop import CROP_KEY, Crop, Placement
        from flash_lips.scripts.data.editor_mask_files import borrow_region

        source, char_dir = _borrowing_pair(tmp_path, mirror_blind_vae)
        with pytest.raises(ValueError, match="fixed editor mask"):
            borrow_region(char_dir, source, EDITOR_MASK_LANDMARKS)
        with pytest.raises(ValueError, match="its own"):
            borrow_region(source, source, EDITOR_MASK_FIXED)
        metadata_file = char_dir / FILES.METADATA_FILE
        metadata = json.loads(metadata_file.read_text())
        metadata[CROP_KEY] = Crop.placed(PIPELINE_CONFIG.DEFAULT_FACE_ALIGNMENT, SIZE, Placement(scale=0.9)).as_record()
        metadata_file.write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match="crop"):
            borrow_region(char_dir, source, EDITOR_MASK_FIXED)

    def test_the_command_line(self, tmp_path, mirror_blind_vae, monkeypatch, capsys):
        from flash_lips.scripts.preprocessing import borrow_editor_mask

        source, char_dir = _borrowing_pair(tmp_path, mirror_blind_vae)
        monkeypatch.setattr("sys.argv", ["borrow_editor_mask", "--name", NAME, "--from", SOURCE,
                                         "--editor-mask", EDITOR_MASK_FIXED, "--data-root", str(tmp_path)])
        borrow_editor_mask.main()
        assert "frames outside the region" in capsys.readouterr().out
        np.testing.assert_array_equal(np.load(_region_file(char_dir)), np.load(_region_file(source)))
