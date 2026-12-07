## Ticket: Visual Editor (Stage 1) Implementation

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Planned  
**Priority:** High — Core of the reconstruction pipeline  
**Depends On:** C1-1 (Data Preparation), C1-2 (Lips Encoder)  
**Blocks:** C1-5 (Integration)

### Objective

Implement the Visual Editor (Stage 1) that reconstructs lip-synced faces from:
1. A masked target frame (mouth region hidden)
2. A reference frame (provides identity)
3. A lip pose vector z_lips (provides mouth shape)

### Background

This is the core reconstruction component. It takes a face with the mouth masked out and "paints in" the correct mouth based on z_lips. The key insight from FlashLips: **train reconstruction-only, no adversarial/diffusion losses**.

### Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    VISUAL EDITOR (STAGE 1)                                   │
│                                                                              │
│  Inputs:                                                                     │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐                 │
│  │ Target Masked  │  │ Reference      │  │ z_lips         │                 │
│  │ (256×256×3)    │  │ (256×256×3)    │  │ (64-dim)       │                 │
│  └───────┬────────┘  └───────┬────────┘  └───────┬────────┘                 │
│          │                   │                   │                          │
│          ▼                   ▼                   │                          │
│  ┌──────────────┐    ┌──────────────┐            │                          │
│  │  SDXL VAE    │    │  Reference   │            │                          │
│  │  Encoder     │    │  Backbone    │            │                          │
│  │  (frozen)    │    │  (trainable) │            │                          │
│  └──────────────┘    └──────────────┘            │                          │
│          │                   │                   │                          │
│          ▼                   ▼                   ▼                          │
│       z_masked           z_ref           z_lips_expanded                    │
│       (4×32×32)         (256-dim)       (spatially tiled)                   │
│          │                   │                   │                          │
│          └───────────────────┴───────────────────┘                          │
│                              │                                              │
│                              ▼                                              │
│                    ┌──────────────────┐                                     │
│                    │ Channel Concat   │                                     │
│                    │ [z_masked,       │                                     │
│                    │  z_ref_spatial,  │                                     │
│                    │  z_lips_spatial] │                                     │
│                    └──────────────────┘                                     │
│                              │                                              │
│                              ▼                                              │
│                    ┌──────────────────┐                                     │
│                    │   Small UNet     │                                     │
│                    │   (~15-25M)      │                                     │
│                    │   (trainable)    │                                     │
│                    └──────────────────┘                                     │
│                              │                                              │
│                              ▼                                              │
│                          Δz_target                                          │
│                              │                                              │
│                    z_out = z_masked + Δz_target  (residual)                 │
│                              │                                              │
│                              ▼                                              │
│                    ┌──────────────────┐                                     │
│                    │  SDXL VAE        │                                     │
│                    │  Decoder         │                                     │
│                    │  (frozen)        │                                     │
│                    └──────────────────┘                                     │
│                              │                                              │
│                              ▼                                              │
│                    Output Frame (256×256×3)                                 │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Implementation

#### Reference Backbone

```python
# scripts/models/reference_backbone.py

class ReferenceBackbone(nn.Module):
    """
    Extracts identity features from reference frame.
    Small CNN that outputs spatial features for conditioning.
    """
    
    def __init__(self, out_channels: int = 256):
        super().__init__()
        
        # Lightweight encoder
        self.encoder = nn.Sequential(
            # 256 → 128
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            
            # 128 → 64
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.GroupNorm(16, 64),
            nn.SiLU(),
            
            # 64 → 32
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.GroupNorm(32, 128),
            nn.SiLU(),
            
            # 32 → 32 (preserve spatial)
            nn.Conv2d(128, out_channels, 3, stride=1, padding=1),
            nn.GroupNorm(32, out_channels),
            nn.SiLU(),
        )
        
    def forward(self, reference: torch.Tensor) -> torch.Tensor:
        """
        Args:
            reference: (B, 3, 256, 256) reference face image
            
        Returns:
            z_ref: (B, 256, 32, 32) spatial identity features
        """
        return self.encoder(reference)
```

#### Small UNet

```python
# scripts/models/small_unet.py

class SmallUNet(nn.Module):
    """
    Lightweight UNet for latent space editing.
    
    Input: Concatenated conditioning (z_masked + z_ref + z_lips)
    Output: Residual Δz to add to z_masked
    """
    
    def __init__(
        self,
        in_channels: int = 4 + 256 + 64,  # z_masked + z_ref + z_lips
        out_channels: int = 4,  # Match VAE latent channels
        base_channels: int = 128,
        channel_mults: Tuple[int] = (1, 2, 4),
    ):
        super().__init__()
        
        # Encoder
        self.enc_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        
        ch = base_channels
        in_ch = in_channels
        
        for mult in channel_mults:
            out_ch = base_channels * mult
            self.enc_blocks.append(ResBlock(in_ch, out_ch))
            self.downs.append(nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1))
            in_ch = out_ch
            
        # Middle
        self.mid = ResBlock(in_ch, in_ch)
        
        # Decoder
        self.dec_blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        
        for mult in reversed(channel_mults):
            out_ch = base_channels * mult
            self.ups.append(nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1))
            self.dec_blocks.append(ResBlock(out_ch * 2, out_ch))  # *2 for skip
            in_ch = out_ch
            
        # Output projection
        self.out_conv = nn.Conv2d(base_channels, out_channels, 3, padding=1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, in_channels, 32, 32) concatenated conditioning
            
        Returns:
            delta_z: (B, 4, 32, 32) residual for VAE latent
        """
        # Encoder with skip connections
        skips = []
        for enc, down in zip(self.enc_blocks, self.downs):
            x = enc(x)
            skips.append(x)
            x = down(x)
            
        # Middle
        x = self.mid(x)
        
        # Decoder with skip connections
        for up, dec, skip in zip(self.ups, self.dec_blocks, reversed(skips)):
            x = up(x)
            x = torch.cat([x, skip], dim=1)
            x = dec(x)
            
        return self.out_conv(x)


class ResBlock(nn.Module):
    """Residual block with GroupNorm and SiLU."""
    
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(32, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_ch)
        
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        
    def forward(self, x):
        h = self.conv1(x)
        h = self.norm1(h)
        h = F.silu(h)
        h = self.conv2(h)
        h = self.norm2(h)
        return F.silu(h + self.skip(x))
```

#### Visual Editor (Complete)

```python
# scripts/models/visual_editor.py

from diffusers import AutoencoderKL

class VisualEditor(nn.Module):
    """
    Stage 1: Visual Editor for lip-sync reconstruction.
    
    Given a masked face, reference, and lip pose, reconstructs the full face.
    """
    
    def __init__(
        self,
        z_lips_dim: int = 64,
        vae_model: str = "stabilityai/sdxl-vae",
        freeze_vae: bool = True
    ):
        super().__init__()
        
        # Load SDXL VAE (frozen)
        self.vae = AutoencoderKL.from_pretrained(vae_model)
        if freeze_vae:
            self.vae.requires_grad_(False)
            
        # Reference backbone
        self.ref_backbone = ReferenceBackbone(out_channels=256)
        
        # z_lips projection to spatial
        self.lips_proj = nn.Sequential(
            nn.Linear(z_lips_dim, 64 * 32 * 32),
            nn.Unflatten(1, (64, 32, 32))
        )
        
        # Small UNet for latent editing
        # in_channels = 4 (z_masked) + 256 (z_ref) + 64 (z_lips)
        self.unet = SmallUNet(in_channels=4 + 256 + 64, out_channels=4)
        
        self.z_lips_dim = z_lips_dim
        
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images to VAE latent space."""
        # Normalize to [-1, 1]
        images = images * 2 - 1
        latents = self.vae.encode(images).latent_dist.sample()
        return latents * self.vae.config.scaling_factor
        
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode VAE latents to images."""
        latents = latents / self.vae.config.scaling_factor
        images = self.vae.decode(latents).sample
        # Denormalize to [0, 1]
        return (images + 1) / 2
        
    def forward(
        self,
        target_masked: torch.Tensor,
        reference: torch.Tensor,
        z_lips: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            target_masked: (B, 3, 256, 256) target face with mouth masked
            reference: (B, 3, 256, 256) reference face (same identity)
            z_lips: (B, z_lips_dim) lip pose representation
            
        Returns:
            reconstructed: (B, 3, 256, 256) reconstructed face
        """
        # Encode masked target to latent
        z_masked = self.encode(target_masked)  # (B, 4, 32, 32)
        
        # Get reference features
        z_ref = self.ref_backbone(reference)  # (B, 256, 32, 32)
        
        # Project z_lips to spatial
        z_lips_spatial = self.lips_proj(z_lips)  # (B, 64, 32, 32)
        
        # Concatenate all conditioning
        conditioning = torch.cat([z_masked, z_ref, z_lips_spatial], dim=1)
        
        # Predict residual
        delta_z = self.unet(conditioning)  # (B, 4, 32, 32)
        
        # Add residual
        z_out = z_masked + delta_z
        
        # Decode to image
        reconstructed = self.decode(z_out)
        
        return reconstructed
```

### Loss Functions

From FlashLips paper (all documented):

```python
# scripts/training/losses.py

class VisualEditorLoss(nn.Module):
    """Combined loss for Visual Editor training."""
    
    def __init__(self):
        super().__init__()
        self.vgg = VGGPerceptualLoss()
        self.vggface = VGGFaceIdentityLoss()
        
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        z_pred: torch.Tensor,
        z_target: torch.Tensor,
        mouth_mask: torch.Tensor
    ) -> dict:
        """
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Ground truth image (B, 3, H, W)
            z_pred: Predicted latent (B, 4, h, w)
            z_target: Target latent (B, 4, h, w)
            mouth_mask: Binary mouth mask (B, 1, H, W)
        """
        losses = {}
        
        # L1 on full latent
        losses['l1_latent'] = F.l1_loss(z_pred, z_target) * 0.1
        
        # L1 on masked region latent (approximate with downsampled mask)
        mask_small = F.interpolate(mouth_mask, size=z_pred.shape[-2:])
        losses['l1_latent_masked'] = (
            F.l1_loss(z_pred * mask_small, z_target * mask_small) * 0.1
        )
        
        # L1 on masked pixel region
        losses['l1_pixel_masked'] = (
            F.l1_loss(pred * mouth_mask, target * mouth_mask) * 10
        )
        
        # L1 on lips region (tighter mask)
        # TODO: Compute lips-specific mask from landmarks
        losses['l1_pixel_lips'] = (
            F.l1_loss(pred * mouth_mask, target * mouth_mask) * 100
        )
        
        # VGG perceptual loss
        losses['vgg'] = self.vgg(pred, target) * 50
        
        # VGGFace identity loss
        losses['vggface'] = self.vggface(pred, target) * 5
        
        losses['total'] = sum(losses.values())
        
        return losses
```

### Training Loop

```python
# scripts/training/train_stage1.py

def train_stage1(
    character_name: str,
    epochs: int = 100,
    batch_size: int = 8,
    lr: float = 1e-4,
    device: str = "cuda"
):
    """Train Visual Editor and Lips Encoder jointly."""
    
    # Load data
    dataset = CharacterDataset(character_name)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Models
    lips_encoder = LipsEncoder(z_dim=64).to(device)
    visual_editor = VisualEditor(z_lips_dim=64).to(device)
    
    # Optimizer (both models)
    optimizer = torch.optim.AdamW(
        list(lips_encoder.parameters()) + list(visual_editor.parameters()),
        lr=lr,
        weight_decay=1e-4
    )
    
    # Loss
    criterion = VisualEditorLoss()
    
    for epoch in range(epochs):
        for batch in dataloader:
            target = batch['target'].to(device)  # Full face
            reference = batch['reference'].to(device)
            mouth_mask = batch['mouth_mask'].to(device)
            
            # Create masked target
            target_masked = target * (1 - mouth_mask)
            
            # Encode lip pose from target
            z_lips = lips_encoder(target)
            
            # Reconstruct
            pred = visual_editor(target_masked, reference, z_lips)
            
            # Compute loss
            # Note: Need to compute z_target for latent losses
            with torch.no_grad():
                z_target = visual_editor.encode(target)
            z_pred = visual_editor.encode(pred)
            
            losses = criterion(pred, target, z_pred, z_target, mouth_mask)
            
            # Optimize
            optimizer.zero_grad()
            losses['total'].backward()
            optimizer.step()
            
        # Logging, checkpointing...
```

### Acceptance Criteria

- [ ] Visual Editor produces plausible face reconstructions
- [ ] SDXL VAE loads and runs correctly (frozen)
- [ ] Reference backbone extracts meaningful identity features
- [ ] Small UNet trains stably (no gradient explosion)
- [ ] Loss functions compute correctly (verified values)
- [ ] Joint training with Lips Encoder works
- [ ] Checkpoint save/load works
- [ ] Training completes in ~4-8 hours on RTX 4090

### Performance Targets

| Metric | Target | Notes |
|--------|--------|-------|
| Training time | 4-8 hours | RTX 4090, 2 hours of data |
| Inference speed | >60 FPS | Single face, 256x256 |
| VRAM (training) | <12 GB | Batch size 8 |
| VRAM (inference) | <1 GB | Single sample |
| Model size | ~50-100 MB | Trainable params only |

### Deliverables

- [ ] `scripts/models/reference_backbone.py`
- [ ] `scripts/models/small_unet.py`
- [ ] `scripts/models/visual_editor.py`
- [ ] `scripts/training/losses.py`
- [ ] `scripts/training/train_stage1.py`
- [ ] `scripts/tests/test_visual_editor.py` — Automated test suite
- [ ] Training script with logging (wandb or tensorboard)

---

### Testing Requirements

#### Automated Tests (Required)

All tests in `scripts/tests/test_visual_editor.py`:

**Unit Tests — Reference Backbone:**
| Test | Pass Criteria |
|------|---------------|
| `test_reference_backbone_output_shape` | Output (B, 256, 32, 32) for input (B, 3, 256, 256) |
| `test_reference_backbone_gradient_flow` | Gradients flow through all layers |

**Unit Tests — Small UNet:**
| Test | Pass Criteria |
|------|---------------|
| `test_small_unet_output_shape` | Output (B, 4, 32, 32) matches input spatial dims |
| `test_small_unet_residual_connection` | Skip connections work correctly |
| `test_small_unet_param_count` | Total params in 15-30M range |

**Unit Tests — Visual Editor:**
| Test | Pass Criteria |
|------|---------------|
| `test_visual_editor_forward_shape` | Output (B, 3, 256, 256) for correct inputs |
| `test_visual_editor_vae_frozen` | VAE params have requires_grad=False |
| `test_visual_editor_encode_decode_roundtrip` | encode→decode produces similar image (VAE test) |
| `test_visual_editor_trainable_params` | Only UNet and ref_backbone are trainable |

**Unit Tests — Loss Functions:**
| Test | Pass Criteria |
|------|---------------|
| `test_l1_loss_zero_for_identical` | L1 loss = 0 when pred == target |
| `test_vgg_loss_loads` | VGG-19 perceptual loss loads without error |
| `test_vggface_loss_loads` | VGGFace2 identity loss loads without error |
| `test_total_loss_positive` | Total loss > 0 for non-identical inputs |
| `test_loss_weights_applied` | Individual loss components have correct weights |

**Integration Tests:**
| Test | Pass Criteria |
|------|---------------|
| `test_training_step_no_error` | Single training step completes without error |
| `test_training_loss_decreases` | Loss decreases over 10 steps on simple data |
| `test_vram_under_limit` | Training batch_size=8 uses <12GB VRAM |
| `test_checkpoint_save_load` | Model produces same output after reload |

**Run with:** `pytest scripts/tests/test_visual_editor.py -v`

#### Manual Testing Checklist (Required)

Complete **after training**:

**Reconstruction Quality:**
- [ ] **Self-reconstruction**: Feed frame + its own z_lips → output should match input closely
  - [ ] Check 20 random frames, mouth region should be nearly identical
  - [ ] PSNR in mouth region > 25 dB
- [ ] **Cross-reconstruction**: Feed frame A + z_lips from frame B → mouth shape from B appears on A
  - [ ] Verify mouth shape transfers correctly
  - [ ] Identity (eyes, nose, skin) preserved from frame A

**Artifact Inspection:**
- [ ] **No boundary artifacts**: Check mask edges for visible seams
- [ ] **No color shift**: Reconstructed mouth has correct skin tone
- [ ] **No blurring**: Mouth region not significantly blurrier than rest of face
- [ ] **No ghosting**: No double lips or smearing effects

**Training Stability:**
- [ ] **Loss curves smooth**: No sudden spikes or NaN values
- [ ] **No mode collapse**: Outputs show variety, not single mouth shape
- [ ] **Gradient norms stable**: Check gradient clipping isn't constantly triggered

**Performance Verification:**
- [ ] **Inference speed**: Time 100 forward passes, verify >60 FPS
- [ ] **VRAM inference**: Single sample uses <1GB VRAM

#### Test Fixtures Required

- SDXL VAE checkpoint (auto-downloads from HuggingFace)
- `tests/fixtures/test_face_256.png` — Single 256x256 aligned face
- `tests/fixtures/test_face_batch.pt` — Batch of 8 faces
- `tests/fixtures/test_mouth_mask.png` — Sample mouth mask

#### Definition of Done (Testing)

- [ ] All automated tests pass
- [ ] Manual reconstruction quality checks pass
- [ ] No visible artifacts in 20-frame sample
- [ ] Training loss converges (documented final value)
- [ ] Performance targets met (FPS, VRAM)
- [ ] Test coverage >80% for model files

### File Locations

```
flash_lips/
├── scripts/
│   ├── models/
│   │   ├── reference_backbone.py
│   │   ├── small_unet.py
│   │   └── visual_editor.py
│   └── training/
│       ├── losses.py
│       └── train_stage1.py
└── checkpoints/
    └── visual_editor/
        └── {character_name}/
            └── checkpoint.pt
```

### References

- E0-4 Architecture: `done/ticket_research_004_character_specific.md` (lines 246-296)
- FlashLips loss functions: `done/ticket_research_004_character_specific.md` (lines 350-365)
- SDXL VAE: https://huggingface.co/stabilityai/sdxl-vae
