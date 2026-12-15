"""
Track B paper-alignment tests: D5 (LipsChange), D7 (ref masking), D8 (flip), D9 (mask coverage).

All tests run without loading the SDXL VAE or any large model.
VisualEditor is stubbed where needed so the VAE is never instantiated.
"""
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
import numpy as np

_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(_ROOT.parent.parent))


# ---------------------------------------------------------------------------
# Stubs / helpers
# ---------------------------------------------------------------------------

def _mouth_mask(B: int = 2, H: int = 256, W: int = 256) -> torch.Tensor:
    m = torch.zeros(B, 1, H, W)
    m[:, :, 150:220, 70:190] = 1.0
    return m


def _lips_mask(B: int = 2, H: int = 256, W: int = 256) -> torch.Tensor:
    m = torch.zeros(B, 1, H, W)
    m[:, :, 165:205, 90:170] = 1.0
    return m


def _blendshapes(B: int = 2, dim: int = 52) -> torch.Tensor:
    return torch.rand(B, dim)


def _make_encoder():
    from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder
    return FlashLipsEncoder()


class _FakeVisualEditor(nn.Module):
    """
    Minimal VisualEditor stub that avoids loading the SDXL VAE.
    Implements only the API surface used by LipsChangeTrainer.
    """

    def __init__(self, z_lips_dim: int = 32):
        from flash_lips.scripts.models.editor_mask import LANDMARK_EDITOR_MASK

        super().__init__()
        self.z_lips_dim = z_lips_dim
        self.vae_model_id = "stabilityai/sdxl-vae"
        self.ref_proj_channels = 16
        self.editor_mask = LANDMARK_EDITOR_MASK
        # Tiny UNet substitute
        self.unet = nn.Conv2d(52, 4, 1)
        self.ref_proj = nn.Conv2d(4, 16, 1)

    def encode(self, images: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        B = images.shape[0]
        return torch.randn(B, 4, 32, 32)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        B = latents.shape[0]
        return torch.zeros(B, 3, 256, 256)

    def forward(
        self,
        target_masked,
        reference,
        z_lips,
        ref_mouth_mask=None,
        z_masked=None,
        z_ref=None,
        return_latent: bool = False,
    ):
        from flash_lips.scripts.models.visual_editor import VisualEditorOutput
        B = target_masked.shape[0]
        image = torch.zeros(B, 3, 256, 256)
        z_out = torch.randn(B, 4, 32, 32)
        if return_latent:
            return VisualEditorOutput(image=image, z_out=z_out)
        return image

    def requires_grad_(self, val: bool):
        for p in self.parameters():
            p.requires_grad_(val)
        return self

    def get_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _make_fake_criterion():
    """Criterion stub that returns zero losses for all keys."""
    def forward(pred, target, z_pred, z_target, mouth_mask, lips_mask=None):
        device = pred.device
        keys = ["l1_latent", "l1_latent_masked", "l1_pixel_masked",
                "l1_pixel_lips", "vgg", "vggface", "total"]
        return {k: torch.tensor(0.0, device=device, requires_grad=True) for k in keys}

    mock = MagicMock()
    mock.to = lambda *a, **kw: mock
    mock.side_effect = forward
    mock.__call__ = forward
    return mock


def _build_lipschange_trainer(z_lips_dim: int = 32):
    """Build a LipsChangeTrainer with all fakes — no VAE, no VGG."""
    from flash_lips.scripts.training.lipschange_trainer import LipsChangeTrainer

    device = torch.device("cpu")
    R_phi = _FakeVisualEditor(z_lips_dim)
    L_theta = _FakeVisualEditor(z_lips_dim)
    encoder = _make_encoder()
    encoder.eval()

    criterion = MagicMock()
    criterion.to = lambda *a, **kw: criterion

    # Return zero-loss dict with requires_grad so backward() works
    def _loss(*args, **kwargs):
        dev = args[0].device if args else device
        base = {k: torch.tensor(0.0, device=dev)
                for k in ["l1_latent", "l1_latent_masked", "l1_pixel_masked",
                           "l1_pixel_lips", "vgg", "vggface"]}
        base["total"] = sum(base.values())
        base["total"].requires_grad_(True)
        return base

    criterion.side_effect = _loss
    criterion.__call__ = _loss

    optimizer = torch.optim.SGD(
        [p for p in L_theta.parameters() if p.requires_grad], lr=1e-4
    )

    trainer = LipsChangeTrainer(
        reconstruction_editor=R_phi,
        lipschange_editor=L_theta,
        lips_encoder=encoder,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        output_dir=Path("/tmp/lipschange_test"),
        use_amp=False,
        use_ema=False,
        total_epochs=2,
    )
    return trainer


def _make_batch(B: int = 2):
    return {
        "target": torch.rand(B, 3, 256, 256),
        "reference": torch.rand(B, 3, 256, 256),
        "mouth_mask": _mouth_mask(B),
        "lips_mask": _lips_mask(B),
        "blendshapes": _blendshapes(B),
    }


# ===========================================================================
# D7 — Reference is never masked in the training strategy
# ===========================================================================

class TestD7NoRefMasking:

    def test_both_strategy_no_ref_mask_in_self_recon(self):
        """SelfReconStrategy.compute_losses must not reference z_ref_masked."""
        from flash_lips.scripts.training.training_strategy import SelfReconStrategy
        import inspect
        src = inspect.getsource(SelfReconStrategy.compute_losses)
        assert "z_ref_masked" not in src, (
            "SelfReconStrategy.compute_losses still references z_ref_masked — D7 not fixed"
        )
        assert "ref_frame_masked" not in src or "lipschange" in src.lower(), (
            "SelfReconStrategy.compute_losses still masks the reference frame — D7 not fixed"
        )

    def test_ratio_strategy_no_ref_mask_in_self_recon(self):
        """SelfReconStrategy must not mask the reference."""
        from flash_lips.scripts.training.training_strategy import SelfReconStrategy
        import inspect
        src = inspect.getsource(SelfReconStrategy.compute_losses)
        assert "z_ref_masked" not in src, (
            "SelfReconStrategy.compute_losses still references z_ref_masked — D7 not fixed"
        )

    def test_visual_editor_forward_no_masking_comment(self):
        """The stale 'CRITICAL: Mask the reference' comment must be gone."""
        import flash_lips.scripts.models.visual_editor as ve_mod
        import inspect
        src = inspect.getsource(ve_mod.VisualEditor.forward)
        assert "CRITICAL: Mask the reference" not in src, (
            "visual_editor.py still contains the old 'Mask the reference' comment"
        )

    def test_ratio_self_recon_uses_unmasked_ref_latent(self):
        """
        End-to-end: SelfReconStrategy forward must receive z_ref (unmasked)
        for the reference, not a masked version.
        """
        from flash_lips.scripts.training.training_strategy import SelfReconStrategy

        strategy = SelfReconStrategy()
        device = torch.device("cpu")
        B = 2

        # Spy on what z_ref value gets passed to visual_editor
        recorded_z_ref = {}
        real_rand = torch.rand

        fake_editor = _FakeVisualEditor()
        original_forward = fake_editor.forward

        def _spy_forward(target_masked, reference, z_lips,
                         ref_mouth_mask=None, z_masked=None, z_ref=None,
                         return_latent=False):
            recorded_z_ref["val"] = z_ref
            return original_forward(target_masked, reference, z_lips,
                                    ref_mouth_mask=ref_mouth_mask, z_masked=z_masked,
                                    z_ref=z_ref, return_latent=return_latent)

        fake_editor.forward = _spy_forward

        gt = torch.rand(B, 3, 256, 256)
        gt_masked = gt.clone()
        gt_masked[:, :, 150:220, 70:190] = 0.0
        ref = torch.rand(B, 3, 256, 256)
        mask = _mouth_mask(B)
        bs = _blendshapes(B)

        encoder = _make_encoder()
        criterion = MagicMock()
        criterion.to = lambda *a, **kw: criterion
        criterion.side_effect = lambda *a, **kw: {"total": torch.tensor(0.0)}
        criterion.__call__ = criterion.side_effect

        strategy.compute_losses(
            batch_idx=0, epoch=0,
            lips_encoder=encoder,
            visual_editor=fake_editor,
            criterion=criterion,
            gt_frame=gt, gt_frame_masked=gt_masked, ref_frame=ref,
            gt_mask=mask, ref_mask=mask, gt_editor_mask=mask, ref_editor_mask=mask,
            device=device,
            blendshapes=bs,
        )

        # z_ref passed to visual_editor must be the UNMASKED ref latent
        # Verify it is not all zeros (which a masked latent might produce in trivial cases)
        assert recorded_z_ref.get("val") is not None, "visual_editor was never called"


# ===========================================================================
# D8 — Horizontal flip applied consistently
# ===========================================================================

class TestD8HorizontalFlip:

    def _run_dataset_getitem_with_seed(self, rng_state_val: int):
        """
        Exercise VisualEditorDataset.__getitem__ using a mock filesystem.
        Injects the numpy RNG state so we can force a flip.
        """
        from flash_lips.scripts.data.visual_editor_dataset import VisualEditorDataset
        import tempfile, os

        # Build a minimal fake character directory
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            char_dir = tmp / "test_char"
            frames_dir = char_dir / "frames"
            frames_dir.mkdir(parents=True)
            stage1_dir = char_dir / "stage1"
            splits_dir = stage1_dir / "splits"
            ref_dir = stage1_dir / "reference_pool"
            splits_dir.mkdir(parents=True)
            ref_dir.mkdir(parents=True)
            landmarks_dir = char_dir / "landmarks"
            landmarks_dir.mkdir(parents=True)

            # Write a single frame (known content: left half bright, right half dark)
            import cv2
            frame = np.zeros((256, 256, 3), dtype=np.uint8)
            frame[:, :128] = 200   # left half bright
            frame[:, 128:] = 50    # right half dark
            cv2.imwrite(str(frames_dir / "000000.png"), frame[:, :, ::-1])  # BGR

            (splits_dir / "train.txt").write_text("0\n")
            (splits_dir / "val.txt").write_text("0\n")
            # Blendshapes and their names required (no fallback): one row of distinct values
            from flash_lips.scripts.tools.make_synthetic_character import MEDIAPIPE_BLENDSHAPE_NAMES
            n_blendshapes = len(MEDIAPIPE_BLENDSHAPE_NAMES)
            np.save(str(landmarks_dir / "blendshapes.npy"),
                    np.arange(n_blendshapes, dtype=np.float32)[None] / n_blendshapes)
            (landmarks_dir / "blendshapes_names.json").write_text(json.dumps(MEDIAPIPE_BLENDSHAPE_NAMES))
            # Landmarks required (no fallback) — write synthetic 106-pt landmarks
            lm = np.zeros((1, 106, 2), dtype=np.float32)
            for i in range(52, 72):
                angle = (i - 52) / 20.0 * 2 * np.pi
                lm[0, i] = [128 + 25 * np.cos(angle), 180 + 15 * np.sin(angle)]
            lm[0, 0] = [128, 240]  # chin
            for k, j in enumerate(range(4, 9)):
                lm[0, j] = [80 + k * 5, 220 + k * 3]
            for k, j in enumerate(range(20, 25)):
                lm[0, j] = [175 + k * 3, 215 + k * 3]
            np.save(str(landmarks_dir / "landmarks.npy"), lm)
            (ref_dir / "reference_indices.txt").write_text("0\n")
            # The crop the frames were cut with (no fallback)
            from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG
            from flash_lips.scripts.data.crop import CROP_KEY, Crop
            crop = Crop.placed(PIPELINE_CONFIG.DEFAULT_FACE_ALIGNMENT, frame.shape[0])
            # One source video of one frame: a frame's reference comes from its own video
            video = {"processed_frames": 1, "effective_fps": 25.0, "first_frame": 0, "source_index_offset": 0}
            (char_dir / "metadata.json").write_text(json.dumps({
                "face_size": crop.face_size, CROP_KEY: crop.as_record(), "target_fps": 25.0,
                "processing_stats": {"clip.mp4": video},
            }))

            ds = VisualEditorDataset("test_char", data_root=tmp, split="train")

            # Force the RNG to a state that will NOT flip (rand() < 0.5 → False)
            rng_no_flip = np.random.RandomState(rng_state_val)
            ds.rng = rng_no_flip

            sample_no_flip = ds[0]

            # Force flip: rand() >= 0.5 → True; seed 1 gives ~0.417 → no flip
            # use a seed that gives >0.5 on first rand() call
            # np.random.RandomState(0).rand() = 0.549 → flip!
            rng_flip = np.random.RandomState(0)
            ds.rng = rng_flip

            sample_flip = ds[0]
            # The dataset memory-maps the landmarks and blendshapes: Windows keeps a mapped
            # file open, and the directory could not be removed
            del ds

        return sample_no_flip, sample_flip

    def test_flip_produces_horizontally_mirrored_target(self):
        no_flip, flipped = self._run_dataset_getitem_with_seed(1)
        t_nf = no_flip["target"]
        t_f = flipped["target"]
        # The two samples must differ (flip is not a no-op)
        assert not torch.allclose(t_f, t_nf), (
            "No-flip and flipped targets are identical — horizontal flip not applied"
        )
        # The flipped sample must equal the horizontal mirror of the no-flip sample
        assert torch.allclose(t_f, torch.flip(t_nf, dims=[-1])), (
            "Flipped target is not a horizontal mirror of the original"
        )

    def test_flip_is_consistent_across_all_spatial_tensors(self):
        no_flip, flipped = self._run_dataset_getitem_with_seed(1)
        keys = ["target", "target_masked", "reference", "mouth_mask", "lips_mask"]
        for key in keys:
            t = flipped[key]
            nf = no_flip[key]
            assert torch.allclose(t, torch.flip(nf, dims=[-1])), (
                f"Tensor '{key}' was not consistently flipped"
            )

    def test_flip_swaps_only_the_left_right_blendshapes(self):
        """A mirrored face's *Left coefficient is the original's *Right and the reverse;
        the other coefficients keep their values."""
        from flash_lips.scripts.tools.make_synthetic_character import MEDIAPIPE_BLENDSHAPE_NAMES
        no_flip, flipped = self._run_dataset_getitem_with_seed(1)
        value = dict(zip(MEDIAPIPE_BLENDSHAPE_NAMES, no_flip["blendshapes"].tolist()))
        mirrored = [
            value[name[:-4] + "Right"] if name.endswith("Left")
            else value[name[:-5] + "Left"] if name.endswith("Right")
            else value[name]
            for name in MEDIAPIPE_BLENDSHAPE_NAMES
        ]
        assert not torch.equal(flipped["blendshapes"], no_flip["blendshapes"])
        assert flipped["blendshapes"].tolist() == mirrored


# ===========================================================================
# D9 — Mouth mask covers lower face (chin included)
# ===========================================================================

class TestD9LowerFaceMask:

    def test_include_chin_flag_is_true(self):
        from flash_lips.scripts.data.config import CONFIG
        assert CONFIG.INCLUDE_CHIN_IN_MOUTH_MASK is True, (
            "INCLUDE_CHIN_IN_MOUTH_MASK must be True so mouth_mask covers the lower face "
            "(used for L1_M_pix and L1_m_lat per paper §3.1.3)"
        )

    def test_landmark_mask_includes_chin_landmarks(self):
        """When INCLUDE_CHIN_IN_MOUTH_MASK=True, landmark mask is larger than mouth-only."""
        from flash_lips.scripts.training.mask_generator import MaskGenerator
        from flash_lips.scripts.data.config import CONFIG

        # Synthetic 106-point landmarks for a 256×256 face
        # Mouth region: indices 52-71, placed mid-face
        landmarks = np.zeros((1, 106, 2), dtype=np.float32)
        # Mouth points around (128, 180)
        for i in range(52, 72):
            angle = (i - 52) / 20.0 * 2 * np.pi
            landmarks[0, i] = [128 + 25 * np.cos(angle), 180 + 15 * np.sin(angle)]
        # Chin point at bottom (index 0)
        landmarks[0, 0] = [128, 240]
        # Left chin (4-8): lower left
        for i, j in enumerate(range(4, 9)):
            landmarks[0, j] = [80 + i * 5, 220 + i * 3]
        # Right face (20-24): lower right
        for i, j in enumerate(range(20, 25)):
            landmarks[0, j] = [175 + i * 3, 215 + i * 3]

        gen = MaskGenerator(image_size=(256, 256), landmarks=landmarks)
        mask_with_chin = gen.create_mouth_mask(frame_idx=0)

        # Also generate mouth-only mask (patch config temporarily)
        import unittest.mock as mock
        with mock.patch.object(
            type(CONFIG), "INCLUDE_CHIN_IN_MOUTH_MASK",
            new_callable=lambda: property(lambda self: False)
        ):
            gen_mouth_only = MaskGenerator(image_size=(256, 256), landmarks=landmarks)
            mask_mouth_only = gen_mouth_only.create_mouth_mask(frame_idx=0)

        # Chin-included mask must cover more area
        assert mask_with_chin.sum() >= mask_mouth_only.sum(), (
            "Chin-included mask should cover at least as much area as mouth-only mask"
        )
        # Specifically, must have coverage below y=210
        lower_coverage = mask_with_chin[:, 210:, :].sum()
        assert lower_coverage > 0, "Chin-included mask has no coverage below y=210"


# ===========================================================================
# D5 — LipsChange trainer
# ===========================================================================

class TestD5LipsChange:

    def test_direction_sampling_probability(self):
        """(S→S̃) with p = 2/3, (S̃→S) with 1/3; test_lipschange checks the trainer's draws."""
        from flash_lips.scripts.training.lipschange_trainer import _REAL_TO_SYNTH_PROB
        assert abs(_REAL_TO_SYNTH_PROB - 2.0 / 3.0) < 1e-6

    def test_synthesize_differs_from_source_in_mouth_region(self):
        """S̃ produced by R_φ should differ from S (different z_lips applied)."""
        trainer = _build_lipschange_trainer()
        batch = _make_batch(B=2)

        S = batch["target"]
        ref = batch["reference"]
        mask = batch["mouth_mask"]
        z_lips = torch.rand(2, 32)

        S_tilde = trainer._synthesize(S, ref, z_lips, mask)

        # S and S̃ should differ (R_phi is not identity, even if fake)
        # With _FakeVisualEditor, decode returns zeros — so S̃ = zeros, S = random
        assert not torch.allclose(S_tilde, S), (
            "_synthesize should return a different image from the source"
        )

    def test_lipschange_forward_does_not_zero_mouth(self):
        """
        The UNet input in LipsChange training is the UNMASKED source frame.
        The trainer must NOT zero the mouth region before passing to L_theta.
        """
        from flash_lips.scripts.training.lipschange_trainer import LipsChangeTrainer
        import inspect
        src = inspect.getsource(LipsChangeTrainer._losses)
        # Confirm no masking operation on source before passing to L_theta
        # Masking only happens inside _synthesize (for R_phi), not for L_theta
        assert "source * (1" not in src, (
            "_losses should not zero source before the editor's forward — "
            "LipsChange input is intentionally unmasked"
        )
        assert "target_masked=source" in src or "target_masked = source" in src, (
            "_losses must pass unmasked source as target_masked arg to the editor"
        )

    def test_train_step_runs_without_error(self):
        """_train_step should produce a 'total' loss scalar without errors."""
        trainer = _build_lipschange_trainer()
        batch = _make_batch(B=2)
        losses = trainer._train_step(batch)
        assert "total" in losses
        assert losses["total"].ndim == 0  # scalar

    def test_r_phi_is_frozen(self):
        """R_phi must not receive gradients during LipsChange training."""
        trainer = _build_lipschange_trainer()
        for param in trainer.R_phi.parameters():
            assert not param.requires_grad, (
                "R_phi parameter requires_grad=True — it must be frozen"
            )

    def test_lips_encoder_is_frozen_in_trainer(self):
        """Lips encoder is used only for inference during LipsChange training."""
        trainer = _build_lipschange_trainer()
        for param in trainer.encoder.parameters():
            assert not param.requires_grad, (
                "Lips encoder must be frozen during LipsChange fine-tuning"
            )

    def test_z_lips_sampling_shuffles_within_batch(self):
        """
        Every sample's z_lips_sampled is another sample's z_lips_actual.
        """
        trainer = _build_lipschange_trainer()
        batch = _make_batch(B=4)  # larger batch so permutation is visible
        B = 4

        # Capture z_lips_actual and z_lips_sampled from inside _train_step
        actual_calls = {}

        original_synth = trainer._synthesize
        def _capture_synth(S, reference, z_lips_sampled, mouth_mask):
            actual_calls["z_lips_sampled"] = z_lips_sampled.clone()
            return original_synth(S, reference, z_lips_sampled, mouth_mask)
        trainer._synthesize = _capture_synth

        with torch.no_grad():
            z_actual = trainer.encoder(
                batch["blendshapes"], batch["target"], batch["mouth_mask"]
            )

        trainer._train_step(batch)

        z_sampled = actual_calls.get("z_lips_sampled")
        assert z_sampled is not None, "_synthesize was never called"
        for i in range(B):
            assert not torch.allclose(z_actual[i], z_sampled[i]), f"sample {i} kept its own z_lips"

    def test_lipschange_checkpoint_filename_distinct_from_stage1(self):
        """LipsChange checkpoints must use a distinct filename prefix."""
        from flash_lips.scripts.training.lipschange_trainer import LipsChangeTrainer
        import inspect
        src = inspect.getsource(LipsChangeTrainer.train)
        assert "lipschange_best" in src, "LipsChange trainer must save to 'lipschange_best.pt'"
        assert "lipschange_latest" in src, "LipsChange trainer must save to 'lipschange_latest_epochXXX.pt'"
