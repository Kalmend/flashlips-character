"""
Tests for the Stage 1 editor's input mask (models/editor_mask.py): the landmark mask of
each frame, or one fixed region per character made from its training frames.

Covers the region (mask_generator.fixed_region, precompute_latents --editor-mask fixed),
the files beside the latents and the dataset's checks of them (data/editor_mask_files.py),
the record in visual editor checkpoints, and the uses of the mask: the training
strategies, LipsChange's R_φ, the evaluation harness, and the periodic EMA checkpoints of
a run.
"""

import fnmatch
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG, FileNames as FILES
from flash_lips.scripts.data.editor_mask_files import load_editor_mask, masked_latent_files
from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG
from flash_lips.scripts.models.editor_mask import (
    CHECKPOINT_KIND_KEY,
    CHECKPOINT_REGION_KEY,
    EDITOR_MASK_FIXED,
    EDITOR_MASK_LANDMARKS,
    LANDMARK_EDITOR_MASK,
    EditorMask,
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


def _region_file(char_dir):
    return char_dir / FILES.LATENTS_DIR / FILES.EDITOR_MASK_REGION_FILE


def _record_file(char_dir):
    return char_dir / FILES.LATENTS_DIR / FILES.EDITOR_MASK_RECORD_FILE


def _fixed_character(tmp_path):
    """A synthetic character with its fixed-mask latents (and no landmark-mask ones)."""
    char_dir = make_character(tmp_path, NAME, frames=FRAMES)
    precompute_latents(NAME, tmp_path, device=CPU, editor_mask=EDITOR_MASK_FIXED)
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

    def test_the_base_config_keeps_the_landmark_mask_and_no_ema_epochs(self):
        from flash_lips.scripts.training.train_config import load_config

        cfg = load_config()
        assert cfg.training.editor_mask == EDITOR_MASK_LANDMARKS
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
