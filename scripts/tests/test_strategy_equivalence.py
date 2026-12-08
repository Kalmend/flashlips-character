"""
Verify that SelfReconStrategy with corruption disabled produces identical
outputs to the original pre-corruption SelfReconStrategy.

This test catches wiring regressions introduced when adding optional
reference mouth corruption.
"""

import torch
import pytest

from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG
from flash_lips.scripts.training.training_strategy import (
    SelfReconStrategy,
    apply_color_jitter,
    create_color_jitter_transform,
    TrainingStrategy,
)


class OriginalSelfReconStrategy(TrainingStrategy):
    """Exact copy of SelfReconStrategy from commit dd8bd1c (pre-corruption)."""

    def __init__(self):
        super().__init__()
        self.color_jitter = create_color_jitter_transform()

    def compute_losses(self, batch_idx, epoch, lips_encoder, visual_editor,
                       criterion, gt_frame, gt_frame_masked, ref_frame,
                       gt_mask, ref_mask, device, lips_mask=None,
                       blendshapes=None, z_gt=None, z_gt_masked=None, z_ref=None,
                       **editor_masks):
        # editor_masks: gt_editor_mask and ref_editor_mask, which equal gt_mask and ref_mask
        # in these inputs; this strategy masks and scores gt_mask
        from flash_lips.scripts.models.config import VISUAL_EDITOR_CONFIG

        gt_for_lips = apply_color_jitter(
            gt_frame, self.color_jitter, VISUAL_EDITOR_CONFIG.COLOR_JITTER_PROBABILITY
        )

        if blendshapes is None:
            blendshapes = torch.zeros(gt_frame.shape[0], 52, device=device, dtype=gt_frame.dtype)

        z_lips = lips_encoder(blendshapes, gt_for_lips, gt_mask)

        with torch.no_grad():
            if z_gt is None:
                z_gt = visual_editor.encode(gt_frame, deterministic=True)
            if z_ref is None:
                z_ref = visual_editor.encode(ref_frame, deterministic=True)
            if z_gt_masked is None:
                z_gt_masked = visual_editor.encode(gt_frame_masked, deterministic=True)

        out = visual_editor(
            gt_frame_masked, ref_frame, z_lips,
            ref_mouth_mask=None, z_masked=z_gt_masked, z_ref=z_ref,
            return_latent=True,
        )
        pred, z_pred = out.image, out.z_out

        return criterion(pred, gt_frame, z_pred, z_gt, gt_mask, lips_mask)

    def get_description(self):
        return "Original self-reconstruction (dd8bd1c)"


@pytest.fixture
def models_and_inputs():
    """Create minimal models and synthetic inputs for strategy comparison."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from flash_lips.scripts.models.flashlips_encoder import FlashLipsEncoder
    from flash_lips.scripts.models.visual_editor import VisualEditor
    from flash_lips.scripts.training.losses import VisualEditorLoss
    from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG

    z_lips_dim = FLASHLIPS_ENCODER_CONFIG.Z_MAIN_DIM

    lips_encoder = FlashLipsEncoder(
        z_main_dim=FLASHLIPS_ENCODER_CONFIG.Z_MAIN_DIM,
        z_add_dim=FLASHLIPS_ENCODER_CONFIG.Z_ADD_DIM,
        blendshape_dim=FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM,
        blendshape_hidden_dim=FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_HIDDEN_DIM,
    ).to(device)

    visual_editor = VisualEditor(z_lips_dim=z_lips_dim).to(device)
    criterion = VisualEditorLoss(use_vgg=True, use_vggface=True).to(device)

    # Fixed seed for reproducible inputs
    torch.manual_seed(42)
    B = 2
    gt_frame = torch.rand(B, 3, 256, 256, device=device)
    gt_frame_masked = gt_frame.clone()
    gt_frame_masked[:, :, 128:220, 64:192] = 0.0
    ref_frame = torch.rand(B, 3, 256, 256, device=device)

    mouth_mask = torch.zeros(B, 1, 256, 256, device=device)
    mouth_mask[:, :, 128:220, 64:192] = 1.0
    ref_mask = mouth_mask.clone()
    lips_mask = mouth_mask.clone()

    blendshapes = torch.rand(B, FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM, device=device)

    return {
        "lips_encoder": lips_encoder,
        "visual_editor": visual_editor,
        "criterion": criterion,
        "device": device,
        "gt_frame": gt_frame,
        "gt_frame_masked": gt_frame_masked,
        "ref_frame": ref_frame,
        "mouth_mask": mouth_mask,
        "ref_mask": ref_mask,
        "lips_mask": lips_mask,
        "blendshapes": blendshapes,
    }


def _run_strategy(strategy, m):
    """Run a strategy and return the loss dict with all values detached."""
    # Disable color jitter for deterministic comparison
    strategy.color_jitter = None

    losses = strategy.compute_losses(
        batch_idx=0,
        epoch=0,
        lips_encoder=m["lips_encoder"],
        visual_editor=m["visual_editor"],
        criterion=m["criterion"],
        gt_frame=m["gt_frame"],
        gt_frame_masked=m["gt_frame_masked"],
        ref_frame=m["ref_frame"],
        gt_mask=m["mouth_mask"],
        ref_mask=m["ref_mask"],
        gt_editor_mask=m["mouth_mask"],
        ref_editor_mask=m["ref_mask"],
        device=m["device"],
        lips_mask=m["lips_mask"],
        blendshapes=m["blendshapes"],
    )
    return {k: v.detach() for k, v in losses.items()}


def test_no_corruption_equals_original(models_and_inputs):
    """SelfReconStrategy(sigma_max=0) must produce identical losses to the original."""
    m = models_and_inputs

    original = OriginalSelfReconStrategy()
    new_no_corrupt = SelfReconStrategy(sigma_max=0.0, corrupt_probability=0.0)

    # Run original first
    losses_orig = _run_strategy(original, m)

    # Run new with corruption disabled — should be identical
    losses_new = _run_strategy(new_no_corrupt, m)

    for key in losses_orig:
        assert key in losses_new, f"Missing loss key: {key}"
        diff = (losses_orig[key] - losses_new[key]).abs().item()
        assert diff < 1e-5, (
            f"Loss '{key}' differs: original={losses_orig[key].item():.6f}, "
            f"new={losses_new[key].item():.6f}, diff={diff:.2e}"
        )

    print("\nAll losses match between original and new (corruption=off).")
    for key in sorted(losses_orig):
        print(f"  {key}: {losses_orig[key].item():.6f}")
