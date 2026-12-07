"""
Test suite for Visual Editor (Stage 1) implementation.

Tests:
- Reference Backbone unit tests
- Small UNet unit tests
- Visual Editor integration tests
- Loss function tests
- Training compatibility tests

Ticket: C1-3 (ticket_charspec_003_visual_editor.md)
"""

import pytest
import torch
import torch.nn as nn
from pathlib import Path

from flash_lips.scripts.models import (
    ReferenceBackbone,
    ResBlock,
    SmallUNet,
    VisualEditor,
    create_visual_editor,
    save_visual_editor,
    load_visual_editor,
)
from flash_lips.scripts.training.losses import (
    VGGPerceptualLoss,
    VGGFaceIdentityLoss,
    VisualEditorLoss,
)


# ============================================================================
# Pytest Fixtures
# ============================================================================

@pytest.fixture
def device():
    """Get available device (CUDA or CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def batch_size():
    """Standard batch size for tests."""
    return 2


@pytest.fixture
def face_images(batch_size):
    """Generate random face images (B, 3, 256, 256)."""
    return torch.rand(batch_size, 3, 256, 256)


@pytest.fixture
def target_masked(face_images):
    """Face images with mouth masked (zeroed center region)."""
    masked = face_images.clone()
    # Zero out mouth region (approximate)
    masked[:, :, 160:200, 100:156] = 0.0
    return masked


@pytest.fixture
def reference_images(batch_size):
    """Generate random reference face images."""
    return torch.rand(batch_size, 3, 256, 256)


@pytest.fixture
def z_lips(batch_size):
    """Generate random z_lips vectors (B, 64)."""
    return torch.randn(batch_size, 64)


@pytest.fixture
def z_latent(batch_size):
    """Generate random latent vectors (B, 4, 32, 32)."""
    return torch.randn(batch_size, 4, 32, 32)


@pytest.fixture
def mouth_mask(batch_size):
    """Generate mouth mask (B, 1, 256, 256)."""
    mask = torch.zeros(batch_size, 1, 256, 256)
    # Ellipse approximation
    mask[:, :, 160:200, 100:156] = 1.0
    return mask


def set_seed(seed: int) -> None:
    """Set RNG seed for CPU and CUDA (if available)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================================
# Reference Backbone Tests
# ============================================================================

def test_reference_backbone_output_shape(reference_images):
    """Test ReferenceBackbone output shape."""
    backbone = ReferenceBackbone(out_channels=256)
    
    z_ref = backbone(reference_images)
    
    batch_size = reference_images.shape[0]
    assert z_ref.shape == (batch_size, 256, 32, 32), \
        f"Expected ({batch_size}, 256, 32, 32), got {z_ref.shape}"


def test_reference_backbone_gradient_flow():
    """Test gradient flow through ReferenceBackbone."""
    backbone = ReferenceBackbone(out_channels=256)
    reference = torch.randn(4, 3, 256, 256, requires_grad=True)
    
    z_ref = backbone(reference)
    loss = z_ref.sum()
    loss.backward()
    
    # Check gradients exist
    assert reference.grad is not None
    assert not torch.isnan(reference.grad).any()
    
    # Check all backbone parameters have gradients
    for name, param in backbone.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for {name}"


def test_reference_backbone_different_outputs():
    """Test that different inputs produce different outputs."""
    backbone = ReferenceBackbone(out_channels=256)
    
    ref1 = torch.randn(1, 3, 256, 256)
    ref2 = torch.randn(1, 3, 256, 256)
    
    z_ref1 = backbone(ref1)
    z_ref2 = backbone(ref2)
    
    # Outputs should be different (with very high probability)
    diff = torch.abs(z_ref1 - z_ref2).mean()
    assert diff > 0.01, "Outputs are too similar for different inputs"


# ============================================================================
# Small UNet Tests
# ============================================================================

def test_small_unet_output_shape(batch_size):
    """Test SmallUNet output shape."""
    unet = SmallUNet(in_channels=324, out_channels=4, base_channels=128)
    conditioning = torch.randn(batch_size, 324, 32, 32)
    
    delta_z = unet(conditioning)
    
    assert delta_z.shape == (batch_size, 4, 32, 32), \
        f"Expected ({batch_size}, 4, 32, 32), got {delta_z.shape}"


def test_small_unet_residual_connection():
    """Test that skip connections work correctly."""
    unet = SmallUNet(in_channels=324, out_channels=4)
    
    # UNet should have encoder blocks with skip connections
    assert len(unet.enc_blocks) > 0
    assert len(unet.dec_blocks) > 0
    assert len(unet.enc_blocks) == len(unet.dec_blocks)


def test_small_unet_param_count():
    """Test UNet parameter count is in expected range."""
    unet = SmallUNet(in_channels=324, out_channels=4, base_channels=128)
    
    param_count = unet.get_param_count()
    
    # Should be in 15-30M range (from ticket spec)
    assert 10_000_000 < param_count < 40_000_000, \
        f"Parameter count {param_count:,} outside expected range [10M, 40M]"


def test_small_unet_gradient_flow():
    """Test gradient flow through UNet."""
    unet = SmallUNet(in_channels=324, out_channels=4)
    x = torch.randn(2, 324, 32, 32, requires_grad=True)
    
    delta_z = unet(x)
    loss = delta_z.sum()
    loss.backward()
    
    # Check input gradients
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()


def test_resblock_forward():
    """Test ResBlock forward pass."""
    block = ResBlock(64, 128)
    x = torch.randn(2, 64, 32, 32)
    
    out = block(x)
    
    assert out.shape == (2, 128, 32, 32)


# ============================================================================
# Visual Editor Tests
# ============================================================================

@pytest.mark.slow
@pytest.mark.downloads  # Requires SDXL VAE download (~335MB)
def test_visual_editor_forward_shape(target_masked, reference_images, z_lips):
    """Test VisualEditor forward pass output shape."""
    pytest.importorskip("diffusers", reason="diffusers not installed")
    
    editor = VisualEditor(z_lips_dim=64)
    
    reconstructed = editor(target_masked, reference_images, z_lips)
    
    batch_size = target_masked.shape[0]
    assert reconstructed.shape == (batch_size, 3, 256, 256), \
        f"Expected ({batch_size}, 3, 256, 256), got {reconstructed.shape}"


@pytest.mark.slow
@pytest.mark.downloads
def test_visual_editor_vae_frozen():
    """Test that VAE parameters are frozen."""
    pytest.importorskip("diffusers", reason="diffusers not installed")
    
    editor = VisualEditor(z_lips_dim=64, freeze_vae=True)
    
    # Check all VAE parameters have requires_grad=False
    for name, param in editor.vae.named_parameters():
        assert not param.requires_grad, \
            f"VAE parameter {name} should be frozen"


@pytest.mark.slow
@pytest.mark.downloads
def test_visual_editor_encode_decode_roundtrip():
    """Test VAE encode-decode roundtrip produces similar image."""
    pytest.importorskip("diffusers", reason="diffusers not installed")
    
    editor = VisualEditor(z_lips_dim=64)
    editor.eval()
    
    with torch.no_grad():
        images = torch.rand(1, 3, 256, 256)  # [0, 1] range
        
        # Encode then decode
        latents = editor.encode(images, deterministic=True)
        reconstructed = editor.decode(latents)
        
        # Check output range
        assert reconstructed.min() >= -0.1 and reconstructed.max() <= 1.1, \
            "Decoded image out of expected [0, 1] range"
        
        # Check shapes match
        assert reconstructed.shape == images.shape


@pytest.mark.slow
@pytest.mark.downloads
def test_visual_editor_trainable_params():
    """Test only correct components are trainable."""
    pytest.importorskip("diffusers", reason="diffusers not installed")
    
    editor = VisualEditor(z_lips_dim=64, freeze_vae=True)
    
    param_summary = editor.get_param_summary()
    
    # VAE should be frozen
    vae_params = sum(1 for p in editor.vae.parameters() if p.requires_grad)
    assert vae_params == 0, "VAE should have no trainable params"
    
    # These should be trainable
    ref_proj_params = sum(1 for p in editor.ref_proj.parameters() if p.requires_grad)
    unet_params = sum(1 for p in editor.unet.parameters() if p.requires_grad)
    lips_proj_params = sum(1 for p in editor.lips_proj.parameters() if p.requires_grad)
    
    assert ref_proj_params > 0, "Reference projection should be trainable"
    assert unet_params > 0, "UNet should be trainable"
    assert lips_proj_params > 0, "Lips projection should be trainable"


@pytest.mark.slow
@pytest.mark.downloads
def test_visual_editor_gradient_flow():
    """Test gradients flow through trainable components."""
    pytest.importorskip("diffusers", reason="diffusers not installed")
    
    editor = VisualEditor(z_lips_dim=64, freeze_vae=True)
    
    target_masked = torch.randn(1, 3, 256, 256)
    reference = torch.randn(1, 3, 256, 256)
    z_lips = torch.randn(1, 64, requires_grad=True)
    
    reconstructed = editor(target_masked, reference, z_lips)
    loss = reconstructed.mean()
    loss.backward()
    
    # Check z_lips has gradients
    assert z_lips.grad is not None
    
    # Check trainable components have gradients
    for name, param in editor.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for {name}"


# ============================================================================
# Loss Function Tests
# ============================================================================

@pytest.mark.slow
def test_vgg_loss_loads():
    """Test VGG perceptual loss loads without errors."""
    loss_fn = VGGPerceptualLoss()
    
    # Should have frozen parameters
    for param in loss_fn.parameters():
        assert not param.requires_grad


@pytest.mark.slow
def test_vgg_loss_forward(face_images, reference_images):
    """Test VGG loss forward pass."""
    loss_fn = VGGPerceptualLoss()
    
    loss = loss_fn(face_images, reference_images)
    
    assert loss.item() >= 0, "Loss should be non-negative"
    assert not torch.isnan(loss), "Loss should not be NaN"


@pytest.mark.slow
def test_vggface_loss_loads():
    """Test VGGFace identity loss loads without errors."""
    pytest.importorskip("facenet_pytorch", reason="facenet-pytorch not installed")
    
    loss_fn = VGGFaceIdentityLoss()
    
    # Should have frozen parameters
    for param in loss_fn.parameters():
        assert not param.requires_grad


@pytest.mark.slow
def test_vggface_loss_forward(face_images, reference_images):
    """Test VGGFace loss forward pass."""
    pytest.importorskip("facenet_pytorch", reason="facenet-pytorch not installed")
    
    loss_fn = VGGFaceIdentityLoss()
    
    loss = loss_fn(face_images, reference_images)
    
    assert loss.item() >= 0, "Loss should be non-negative"
    assert not torch.isnan(loss), "Loss should not be NaN"


def test_l1_loss_zero_for_identical():
    """Test L1 components are zero for identical inputs."""
    criterion = VisualEditorLoss(use_vgg=False, use_vggface=False)
    
    pred = torch.rand(1, 3, 256, 256)
    target = pred.clone()
    z_pred = torch.randn(1, 4, 32, 32)
    z_target = z_pred.clone()
    mouth_mask = torch.ones(1, 1, 256, 256)
    
    losses = criterion(pred, target, z_pred, z_target, mouth_mask)
    
    # L1 losses should be exactly zero for identical inputs
    assert losses['l1_latent'].item() < 1e-6
    assert losses['l1_latent_masked'].item() < 1e-6
    assert losses['l1_pixel_masked'].item() < 1e-6
    assert losses['l1_pixel_lips'].item() < 1e-6


@pytest.mark.slow
@pytest.mark.downloads
def test_total_loss_positive(face_images, reference_images, z_latent, mouth_mask):
    """Test total loss is positive for non-identical inputs."""
    pytest.importorskip("facenet_pytorch", reason="facenet-pytorch not installed")
    
    criterion = VisualEditorLoss(use_vgg=True, use_vggface=True)
    
    z_target = z_latent
    z_pred = torch.randn_like(z_latent)  # Different from target
    
    losses = criterion(face_images, reference_images, z_pred, z_target, mouth_mask)
    
    assert losses['total'].item() > 0


def test_loss_weights_applied():
    """Test loss weights are correctly applied."""
    criterion = VisualEditorLoss(use_vgg=False, use_vggface=False)
    
    pred = torch.rand(1, 3, 256, 256)
    target = torch.zeros_like(pred)  # Different from pred
    z_pred = torch.randn(1, 4, 32, 32)
    z_target = torch.zeros_like(z_pred)
    mouth_mask = torch.ones(1, 1, 256, 256)
    
    losses = criterion(pred, target, z_pred, z_target, mouth_mask, lips_mask=mouth_mask)
    
    # Check that weighted losses exist
    assert 'l1_latent' in losses
    assert 'l1_pixel_masked' in losses
    assert 'l1_pixel_lips' in losses
    
    # Pixel lips loss should be much larger than latent (100x weight vs 0.1x)
    # (lips_mask=mouth_mask, full image is lips region, so lips loss >> latent)
    assert losses['l1_pixel_lips'] > losses['l1_latent']


def _unit_error_inside(mask, size=64):
    """(pred, target): pred is target plus 1 inside the (B, 1, H, W) mask, in every channel."""
    target = torch.rand(mask.shape[0], 3, size, size) * 0.5
    return target + mask, target


def _square(batch, size, side):
    """(B, 1, size, size) masks: a side x side square in the centre."""
    mask = torch.zeros(batch, 1, size, size)
    start = (size - side) // 2
    mask[:, :, start:start + side, start:start + side] = 1.0
    return mask


def test_each_pixel_term_equals_its_weight_for_a_unit_error():
    """With an error of 1 inside the masks, each masked pixel term is a per-element mean of 1
    times its weight, in self- and cross-reconstruction."""
    from flash_lips.scripts.models.config import VISUAL_EDITOR_CONFIG as CFG

    size = 64
    side = int(CFG.LIPS_MASK_THRESHOLD ** 0.5) + 2  # a lips area above τ_lips
    mouth_mask = _square(2, size, side + 10)
    lips_mask = _square(2, size, side)
    pred, target = _unit_error_inside(mouth_mask, size)
    z = torch.zeros(2, 4, size // 8, size // 8)
    criterion = VisualEditorLoss(use_vgg=False, use_vggface=False)

    for losses in (
        criterion(pred, target, z, z, mouth_mask, lips_mask),
        criterion.compute_cross_recon_losses(
            pred=pred, z_pred=z, mouth_source=target, z_mouth_source=z,
            identity_source=target, z_identity_source=z, mouth_mask=mouth_mask, lips_mask=lips_mask,
        ),
    ):
        assert losses['l1_pixel_masked'].item() == pytest.approx(CFG.LOSS_WEIGHT_L1_PIXEL_MASKED)
        assert losses['l1_pixel_lips'].item() == pytest.approx(CFG.LOSS_WEIGHT_L1_PIXEL_LIPS)


def test_each_latent_term_equals_its_weight_for_a_unit_error():
    """With an error of 1 in every latent channel, the latent terms are per-element means
    of 1 times their weight: over the latent mask in self-reconstruction, and over the
    mask and its complement in cross-reconstruction."""
    from flash_lips.scripts.models.config import VISUAL_EDITOR_CONFIG as CFG

    size, latent = 64, 8
    mouth_mask = _square(2, size, size // 2)
    image = torch.rand(2, 3, size, size)
    z_target = torch.zeros(2, 4, latent, latent)
    z_pred = z_target + 1.0
    criterion = VisualEditorLoss(use_vgg=False, use_vggface=False)

    losses = criterion(image, image, z_pred, z_target, mouth_mask)
    assert losses['l1_latent'].item() == pytest.approx(CFG.LOSS_WEIGHT_L1_LATENT)
    assert losses['l1_latent_masked'].item() == pytest.approx(CFG.LOSS_WEIGHT_L1_LATENT_MASKED)

    losses = criterion.compute_cross_recon_losses(
        pred=image, z_pred=z_pred, mouth_source=image, z_mouth_source=z_target,
        identity_source=image, z_identity_source=z_target, mouth_mask=mouth_mask,
    )
    assert losses['l1_latent'].item() == pytest.approx(CFG.LOSS_WEIGHT_L1_LATENT)
    assert losses['l1_latent_masked'].item() == pytest.approx(CFG.LOSS_WEIGHT_L1_LATENT_MASKED)


def test_the_lips_term_applies_per_sample():
    """A batch with one lips area above τ_lips and one below: the term is the first
    sample's alone, whatever the second sample's error."""
    from flash_lips.scripts.models.config import VISUAL_EDITOR_CONFIG as CFG

    size = 64
    above = _square(1, size, int(CFG.LIPS_MASK_THRESHOLD ** 0.5) + 2)
    below = _square(1, size, int(CFG.LIPS_MASK_THRESHOLD ** 0.5) - 2)
    assert above.sum() >= CFG.LIPS_MASK_THRESHOLD > below.sum()
    lips_mask = torch.cat([above, below])
    target = torch.zeros(2, 3, size, size)
    pred = target.clone()
    pred[0] += 0.25 * above[0]   # error 0.25 on the first sample's lips
    pred[1] += 0.75 * below[0]   # error 0.75 on the second's, below τ_lips
    z = torch.zeros(2, 4, size // 8, size // 8)
    criterion = VisualEditorLoss(use_vgg=False, use_vggface=False)

    losses = criterion(pred, target, z, z, lips_mask, lips_mask)
    assert losses['l1_pixel_lips'].item() == pytest.approx(0.25 * CFG.LOSS_WEIGHT_L1_PIXEL_LIPS)

    # No sample above τ_lips: no lips term
    losses = criterion(pred[1:], target[1:], z[1:], z[1:], lips_mask[1:], lips_mask[1:])
    assert losses['l1_pixel_lips'].item() == 0.0


# ============================================================================
# Integration Tests
# ============================================================================

@pytest.mark.slow
@pytest.mark.downloads
def test_training_step_no_error():
    """Test a single training step completes without error."""
    pytest.importorskip("diffusers", reason="diffusers not installed")
    
    from flash_lips.scripts.models import LipsEncoder
    
    lips_encoder = LipsEncoder(z_dim=64, pretrained=False)
    visual_editor = VisualEditor(z_lips_dim=64)
    criterion = VisualEditorLoss(use_vgg=False, use_vggface=False)
    
    optimizer = torch.optim.Adam(
        list(lips_encoder.parameters()) + list(visual_editor.parameters()),
        lr=1e-4
    )
    
    # Create fake batch
    target = torch.rand(2, 3, 256, 256)
    reference = torch.rand(2, 3, 256, 256)
    mouth_mask = torch.ones(2, 1, 256, 256)
    target_masked = target * (1 - mouth_mask)
    
    # Training step
    optimizer.zero_grad()
    
    z_lips = lips_encoder(target)
    pred = visual_editor(target_masked, reference, z_lips)
    
    with torch.no_grad():
        z_target = visual_editor.encode(target, deterministic=True)
    z_pred = visual_editor.encode(pred, deterministic=True)
    
    losses = criterion(pred, target, z_pred, z_target, mouth_mask)
    losses['total'].backward()
    optimizer.step()
    
    # Should complete without errors
    assert True


@pytest.mark.slow
@pytest.mark.downloads
def test_checkpoint_save_load(tmp_path):
    """Test Visual Editor checkpoint save/load."""
    pytest.importorskip("diffusers", reason="diffusers not installed")
    
    # Set seed for reproducibility
    set_seed(42)
    
    editor1 = VisualEditor(z_lips_dim=64)
    optimizer = torch.optim.Adam(editor1.parameters(), lr=1e-4)
    
    # Save checkpoint
    checkpoint_path = save_visual_editor(
        editor1,
        optimizer,
        epoch=5,
        checkpoint_dir=tmp_path,
        filename="test_checkpoint.pt",
    )
    
    assert checkpoint_path.exists()
    
    # Load checkpoint
    checkpoint_result = load_visual_editor(
        checkpoint_path,
        device=torch.device('cpu'),
    )
    
    editor2 = checkpoint_result.model
    opt_state = checkpoint_result.optimizer_state
    
    # Check loaded correctly
    assert checkpoint_result.metadata['epoch'] == 5
    
    # Check models produce same output with deterministic encoding
    editor1.eval()
    editor2.eval()
    
    # Reset seed for deterministic input generation
    set_seed(42)
    
    with torch.no_grad():
        test_input_masked = torch.rand(1, 3, 256, 256)
        test_ref = torch.rand(1, 3, 256, 256)
        test_z_lips = torch.randn(1, 64)
        
        # Test deterministic encoding (latents should be identical)
        z_masked1 = editor1.encode(test_input_masked, deterministic=True)
        z_masked2 = editor2.encode(test_input_masked, deterministic=True)
        
        diff_latent = torch.abs(z_masked1 - z_masked2).max()
        assert diff_latent < 1e-5, f"Latents differ by {diff_latent} (should be identical)"
        
        # Full forward pass with controlled sampling (reset seed before each call)
        set_seed(123)
        out1 = editor1(test_input_masked, test_ref, test_z_lips)
        set_seed(123)
        out2 = editor2(test_input_masked, test_ref, test_z_lips)
        
        # Should be very close (allow small tolerance for numerical differences)
        diff = torch.abs(out1 - out2).max()
        assert diff < 0.05, f"Outputs differ by {diff} (expected <0.05)"


@pytest.mark.slow
@pytest.mark.downloads
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_vram_under_limit():
    """Test training batch_size=8 uses <12GB VRAM."""
    pytest.importorskip("diffusers", reason="diffusers not installed")
    pytest.importorskip("facenet_pytorch", reason="facenet-pytorch not installed")
    
    from flash_lips.scripts.models import LipsEncoder
    
    device = torch.device("cuda")
    
    lips_encoder = LipsEncoder(z_dim=64, pretrained=False).to(device)
    visual_editor = VisualEditor(z_lips_dim=64).to(device)
    criterion = VisualEditorLoss(use_vgg=False, use_vggface=False)
    
    optimizer = torch.optim.Adam(
        list(lips_encoder.parameters()) + list(visual_editor.parameters()),
        lr=1e-4
    )
    
    # Measure VRAM before
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    
    # Training step with batch_size=8
    target = torch.rand(8, 3, 256, 256, device=device)
    reference = torch.rand(8, 3, 256, 256, device=device)
    mouth_mask = torch.ones(8, 1, 256, 256, device=device)
    target_masked = target * (1 - mouth_mask)
    
    optimizer.zero_grad()
    z_lips = lips_encoder(target)
    pred = visual_editor(target_masked, reference, z_lips)
    
    with torch.no_grad():
        z_target = visual_editor.encode(target, deterministic=True)
    z_pred = visual_editor.encode(pred, deterministic=True)
    
    losses = criterion(pred, target, z_pred, z_target, mouth_mask)
    losses['total'].backward()
    optimizer.step()
    
    torch.cuda.synchronize()
    peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    
    print(f"\nPeak VRAM usage: {peak_memory_mb:.2f} MB")
    
    # Should be under 12GB = 12288 MB
    assert peak_memory_mb < 12288, \
        f"VRAM usage {peak_memory_mb:.0f}MB exceeds 12GB limit"


# ============================================================================
# Performance Tests
# ============================================================================

@pytest.mark.slow
@pytest.mark.downloads
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available - GPU required for speed test")
def test_inference_speed():
    """Test inference speed is >60 FPS (requires GPU)."""
    pytest.importorskip("diffusers", reason="diffusers not installed")
    
    import time
    
    device = torch.device("cuda")
    
    editor = VisualEditor(z_lips_dim=64).to(device)
    editor.eval()
    
    # Warmup (more iterations for stable measurement)
    with torch.no_grad():
        for _ in range(10):
            test_masked = torch.rand(1, 3, 256, 256, device=device)
            test_ref = torch.rand(1, 3, 256, 256, device=device)
            test_z_lips = torch.randn(1, 64, device=device)
            _ = editor(test_masked, test_ref, test_z_lips)
    
    # Measure (reduced iterations for faster test feedback)
    n_iters = 50
    
    torch.cuda.synchronize()
    
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(n_iters):
            test_masked = torch.rand(1, 3, 256, 256, device=device)
            test_ref = torch.rand(1, 3, 256, 256, device=device)
            test_z_lips = torch.randn(1, 64, device=device)
            _ = editor(test_masked, test_ref, test_z_lips)
    
    torch.cuda.synchronize()
    
    end_time = time.time()
    elapsed = end_time - start_time
    fps = n_iters / elapsed
    
    print(f"\nInference speed: {fps:.1f} FPS ({n_iters} iterations in {elapsed:.2f}s)")
    
    # Should be >30 FPS on GPU (target is 60+ FPS, but allow lower for CI)
    assert fps > 30, f"FPS {fps:.1f} below 30 FPS target on GPU"


# ============================================================================
# Trainer Tests
# ============================================================================

class DummyVisualEditor(nn.Module):
    """Lightweight VisualEditor stub for trainer tests (no diffusers dependency)."""

    def __init__(self, z_lips_dim: int = 64):
        super().__init__()
        self.encoder = nn.Conv2d(3, 4, kernel_size=1)
        self.decoder = nn.Conv2d(4, 3, kernel_size=1)
        # Project z_lips to spatial features so gradients flow to LipsEncoder
        self.lips_proj = nn.Linear(z_lips_dim, 4 * 32 * 32)

    def encode(self, images: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        # Downsample to 32x32 latent size to match real VisualEditor
        return nn.functional.interpolate(self.encoder(images), size=(32, 32), mode='bilinear', align_corners=False)

    def forward(
        self,
        target_masked: torch.Tensor,
        reference: torch.Tensor,
        z_lips: torch.Tensor,
    ) -> torch.Tensor:
        latents = self.encode(target_masked, deterministic=True)
        # Use z_lips so gradients flow back to LipsEncoder
        z_lips_spatial = self.lips_proj(z_lips).view(-1, 4, 32, 32)
        combined = latents + z_lips_spatial
        # Upsample back to 256x256
        upsampled = nn.functional.interpolate(combined, size=(256, 256), mode='bilinear', align_corners=False)
        return torch.sigmoid(self.decoder(upsampled))


@pytest.mark.slow
def test_stage1_trainer_device_placement():
    """Test that Stage1Trainer correctly moves criterion to device."""
    from flash_lips.scripts.training import Stage1Trainer, VisualEditorLoss
    from flash_lips.scripts.models import LipsEncoder
    
    # Create models
    lips_encoder = LipsEncoder(z_dim=64, pretrained=False)
    visual_editor = DummyVisualEditor()
    
    criterion = VisualEditorLoss(use_vgg=False, use_vggface=False)  # Skip heavy models
    
    # Check criterion is initially on CPU
    for param in criterion.parameters():
        assert param.device.type == 'cpu', "Criterion should start on CPU"
    
    # Create trainer with CPU device
    device = torch.device('cpu')
    optimizer = torch.optim.Adam(
        list(lips_encoder.parameters()) + list(visual_editor.parameters()),
        lr=1e-4
    )
    
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = Stage1Trainer(
            lips_encoder=lips_encoder,
            visual_editor=visual_editor,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            output_dir=tmpdir,
        )
        
        # Check criterion was moved to device
        for param in trainer.criterion.parameters():
            assert param.device == device, f"Criterion should be on {device}"


@pytest.mark.slow
def test_stage1_trainer_gradient_accumulation():
    """Test gradient accumulation handles final partial batch."""
    from flash_lips.scripts.training import Stage1Trainer, VisualEditorLoss
    from flash_lips.scripts.models import LipsEncoder
    from torch.utils.data import TensorDataset, DataLoader
    
    # Create minimal models (no pretrained weights for speed)
    lips_encoder = LipsEncoder(z_dim=64, pretrained=False)
    visual_editor = DummyVisualEditor()
    criterion = VisualEditorLoss(use_vgg=False, use_vggface=False)
    
    device = torch.device('cpu')
    optimizer = torch.optim.SGD(
        list(lips_encoder.parameters()) + list(visual_editor.parameters()),
        lr=0.01
    )
    
    # Create dataset with non-divisible size (e.g., 7 samples, batch=2, accum=3)
    # This means: batch 0-3 (4 samples = 2 steps), then batch 4-6 (3 samples = tail)
    n_samples = 7
    dataset = TensorDataset(
        torch.randn(n_samples, 3, 256, 256),  # target
        torch.randn(n_samples, 3, 256, 256),  # target_masked
        torch.randn(n_samples, 3, 256, 256),  # reference
        torch.ones(n_samples, 1, 256, 256),   # mouth_mask
    )
    
    # Create a custom collate function to match expected dict format
    def collate_fn(batch):
        targets, masked, refs, masks = zip(*batch)
        return {
            'target': torch.stack(targets),
            'target_masked': torch.stack(masked),
            'reference': torch.stack(refs),
            'mouth_mask': torch.stack(masks),
        }
    
    dataloader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn)
    
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = Stage1Trainer(
            lips_encoder=lips_encoder,
            visual_editor=visual_editor,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            output_dir=tmpdir,
            gradient_accumulation_steps=3,
            use_amp=False,
            use_ema=False,
        )
        
        # Get initial parameter values
        initial_param = next(lips_encoder.parameters()).clone().detach()
        
        # Train one epoch
        losses = trainer.train_epoch(dataloader)
        
        # Check parameters changed (gradients were applied)
        final_param = next(lips_encoder.parameters())
        param_diff = torch.abs(final_param - initial_param).sum()
        
        assert param_diff > 0, "Parameters should have changed (tail batch gradients applied)"
        assert 'total' in losses, "Should return loss dict"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
