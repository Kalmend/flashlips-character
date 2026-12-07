## Ticket: Maskless Inference via Knowledge Distillation

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Proposed (Post-MVP Enhancement)  
**Priority:** Medium — Significant production benefit, not required for MVP  
**Depends On:** C1-3 (Visual Editor) ✅ Complete, C1-5 (Integration) pending  
**Type:** Enhancement  
**Related ADR:** `ADR-004_maskless_inference_distillation.md`

### Objective

Implement a maskless inference variant of the Visual Editor (Stage 1) that operates on full video frames without requiring explicit mouth masking. This is achieved through knowledge distillation from the trained masked model ("teacher") to a new model ("student") that learns to replace mouths directly.

### Background

**Current Stage 1 inference pipeline:**
```
Video frame → Face detection → Mask generation → Visual Editor → Composite
              (~2ms)          (~2ms)            (~10ms)         (~2ms)
```

**Problems:**
- Masking adds latency and complexity
- Requires landmark detection (additional dependency)
- Potential for mask misalignment artifacts
- More failure modes in production

**FlashLips approach:** The paper introduces "LipsChange self-refinement" — exactly this teacher-student distillation approach to enable maskless inference.

**Discovery:** This solution was independently proposed during Stage 1 debugging (2026-02-07), then validated against FlashLips documentation.

### Benefits

| Benefit | Impact |
|---------|--------|
| **Simpler pipeline** | Remove mask generation step entirely |
| **Lower latency** | Save ~2ms per frame (mask generation) |
| **Fewer dependencies** | No landmark detection at inference |
| **More robust** | Eliminate mask misalignment failure mode |
| **Better UX** | Cleaner integration in streaming applications |

### Architecture

#### Student Model (MasklessEditor)

```python
class MasklessEditor(nn.Module):
    """
    Maskless variant trained via distillation from Stage 1 teacher.
    
    Input: Full video frame (unmasked) + z_lips
    Output: Frame with mouth replaced according to z_lips
    
    Key difference from teacher: Learns to operate on full frames.
    """
    def __init__(self, z_lips_dim: int = 64):
        super().__init__()
        
        # Reuse SDXL VAE (frozen, same as teacher)
        self.vae = AutoencoderKL.from_pretrained(
            "stabilityai/sdxl-vae",
            torch_dtype=torch.float32
        )
        self.vae.requires_grad_(False)
        
        # z_lips projection (similar to teacher)
        self.lips_proj = nn.Sequential(
            nn.Linear(z_lips_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 64 * 32 * 32),  # Spatial embedding
        )
        
        # Editor UNet (can reuse teacher architecture or simplify)
        self.unet = SmallUNet(
            in_channels=68,  # 4 VAE + 64 z_lips
            out_channels=4,
            base_channels=64,
        )
    
    def forward(self, full_frame: Tensor, z_lips: Tensor) -> Tensor:
        """
        Args:
            full_frame: Full video frame (B, 3, 256, 256) - NOT masked
            z_lips: Lips embedding (B, 64)
        
        Returns:
            Edited frame with replaced mouth (B, 3, 256, 256)
        """
        # Encode full frame (including mouth - model must learn to ignore it)
        z_frame = self.encode(full_frame, deterministic=True)
        
        # Project z_lips to spatial
        z_lips_flat = self.lips_proj(z_lips)
        z_lips_spatial = z_lips_flat.view(z_lips.size(0), 64, 32, 32)
        
        # Concatenate and edit
        z_input = torch.cat([z_frame, z_lips_spatial], dim=1)
        delta_z = self.unet(z_input)
        z_edited = z_frame + delta_z
        
        # Decode
        return self.decode(z_edited)
    
    def encode(self, x: Tensor, deterministic: bool = True) -> Tensor:
        """Encode to latent space."""
        with torch.no_grad():
            posterior = self.vae.encode(x).latent_dist
            z = posterior.mode() if deterministic else posterior.sample()
            return z * self.vae.config.scaling_factor
    
    def decode(self, z: Tensor) -> Tensor:
        """Decode from latent space."""
        with torch.no_grad():
            z = z / self.vae.config.scaling_factor
            return self.vae.decode(z).sample
```

#### Training Data Generation

```python
class TeacherDataGenerator:
    """
    Generate synthetic training pairs using Stage 1 teacher model.
    
    For each frame A and z_lips from frame B:
    - Ground truth: teacher(mask(frame_A), z_lips_B)
    - Student input: (frame_A, z_lips_B)
    - Student learns to match ground truth without explicit masking
    """
    def __init__(
        self,
        teacher_model: VisualEditor,
        lips_encoder: LipsEncoder,
        character_dataset: CharacterDataset,
        mask_generator: MaskGenerator,
    ):
        self.teacher = teacher_model
        self.lips_encoder = lips_encoder
        self.dataset = character_dataset
        self.mask_generator = mask_generator
        
        self.teacher.eval()
        self.lips_encoder.eval()
    
    @torch.no_grad()
    def generate_batch(
        self,
        batch_size: int = 8,
        cross_sample: bool = True
    ) -> Dict[str, Tensor]:
        """
        Generate a batch of (input, target) pairs.
        
        Args:
            batch_size: Number of samples
            cross_sample: If True, use different frames for context and z_lips
        
        Returns:
            {
                'full_frame': Original frames (B, 3, 256, 256),
                'z_lips': Lips embeddings (B, 64),
                'target': Teacher output (B, 3, 256, 256),
                'z_lips_source': Original z_lips source frames (B, 3, 256, 256)
            }
        """
        indices = torch.randint(0, len(self.dataset), (batch_size,))
        
        full_frames = []
        z_lips_list = []
        targets = []
        z_lips_sources = []
        
        for idx in indices:
            sample = self.dataset[idx]
            
            full_frame = sample['z_lips_source']  # Context frame (unmasked)
            
            if cross_sample:
                # Sample different z_lips
                z_lips_idx = torch.randint(0, len(self.dataset), (1,)).item()
                z_lips_sample = self.dataset[z_lips_idx]
                z_lips_source = z_lips_sample['z_lips_source']
            else:
                # Use same frame for z_lips
                z_lips_source = full_frame
            
            # Extract z_lips
            z_lips = self.lips_encoder(z_lips_source.unsqueeze(0))
            
            # Generate ground truth using teacher
            masked_frame = sample['context_masked']  # Already masked
            target = self.teacher(masked_frame.unsqueeze(0), z_lips)
            
            full_frames.append(full_frame)
            z_lips_list.append(z_lips.squeeze(0))
            targets.append(target.squeeze(0))
            z_lips_sources.append(z_lips_source)
        
        return {
            'full_frame': torch.stack(full_frames),
            'z_lips': torch.stack(z_lips_list),
            'target': torch.stack(targets),
            'z_lips_source': torch.stack(z_lips_sources),
        }
```

### Training Strategy

#### Loss Function

```python
class MasklessEditorLoss(nn.Module):
    """
    Loss for training maskless student model.
    
    Combines reconstruction, perceptual, and z_lips embedding losses.
    """
    def __init__(
        self,
        lips_encoder: LipsEncoder,
        use_vgg: bool = True,
        use_vggface: bool = True,
    ):
        super().__init__()
        self.lips_encoder = lips_encoder
        self.use_vgg = use_vgg
        self.use_vggface = use_vggface
        
        if use_vgg:
            self.vgg = VGGPerceptualLoss()
        if use_vggface:
            self.vggface = VGGFaceIdentityLoss()
    
    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        z_lips_gt: Tensor,
        full_frame: Tensor,
    ) -> Dict[str, Tensor]:
        """
        Args:
            pred: Student output (B, 3, 256, 256)
            target: Teacher output (B, 3, 256, 256)
            z_lips_gt: Ground truth z_lips (B, 64)
            full_frame: Original input frame (B, 3, 256, 256)
        """
        losses = {}
        
        # 1. Pixel reconstruction loss
        losses['l1_pixel'] = F.l1_loss(pred, target) * 100.0
        
        # 2. Z_LIPS EMBEDDING LOSS (critical for mouth control)
        # Ensure output has correct mouth pose
        with torch.no_grad():
            z_lips_target = self.lips_encoder(target)
        z_lips_pred = self.lips_encoder(pred)
        losses['l1_zlips'] = F.l1_loss(z_lips_pred, z_lips_target) * 500.0
        
        # 3. Perceptual loss
        if self.use_vgg:
            losses['vgg'] = self.vgg(pred, target) * 50.0
        
        # 4. Identity preservation (compare with original frame)
        if self.use_vggface:
            losses['vggface'] = self.vggface(pred, full_frame) * 20.0
        
        losses['total'] = sum(losses.values())
        return losses
```

#### Training Parameters

```python
# Recommended training config
MASKLESS_TRAINING_CONFIG = {
    'epochs': 50,  # Shorter than Stage 1 (teacher provides good init)
    'batch_size': 8,
    'learning_rate': 1e-4,
    'cross_sample_prob': 0.8,  # 80% use different z_lips
    'gradient_accumulation_steps': 2,
    'optimizer': 'AdamW',
    'weight_decay': 1e-4,
    'scheduler': 'cosine',
}
```

### Implementation Plan

#### Phase 1: Model & Data Generation (3-5 days)

**Day 1-2: Model Implementation**
- [ ] Implement `MasklessEditor` architecture
- [ ] Add checkpoint save/load utilities
- [ ] Create model config class

**Day 3: Data Generator**
- [ ] Implement `TeacherDataGenerator`
- [ ] Generate initial dataset (~10k pairs)
- [ ] Validate data quality visually

**Day 4-5: Loss & Trainer**
- [ ] Implement `MasklessEditorLoss`
- [ ] Create `train_maskless.py` script
- [ ] Add validation loop

**Deliverables:**
- `flash_lips/scripts/models/maskless_editor.py`
- `flash_lips/scripts/training/train_maskless.py`
- Initial synthetic dataset

#### Phase 2: Training & Validation (3-5 days)

**Day 6-7: Initial Training**
- [ ] Train student model on synthetic data
- [ ] Monitor loss curves
- [ ] Save checkpoints

**Day 8: Quality Validation**
- [ ] Extend `manual_test_runner_stage1.py` for maskless mode
- [ ] Run Section 3 test (z_lips influence)
- [ ] Check visual quality vs teacher

**Day 9-10: Iteration**
- [ ] Tune hyperparameters if needed
- [ ] Generate more training data if underfitting
- [ ] Re-train if quality insufficient

**Deliverables:**
- Trained maskless model checkpoint
- Quality validation report

#### Phase 3: Integration (2-3 days)

**Day 11: Inference Integration**
- [ ] Add maskless path to lipsync_pipeline.py
- [ ] Update CLI with `--mode maskless` option
- [ ] Create fallback mechanism to teacher if student fails

**Day 12: Performance Testing**
- [ ] Profile latency (should be ≤ teacher)
- [ ] Measure VRAM usage
- [ ] Validate FPS targets

**Day 13: Documentation**
- [ ] Update README with maskless usage
- [ ] Document when to use teacher vs student
- [ ] Create troubleshooting guide

**Deliverables:**
- Integrated maskless inference in production pipeline
- Performance benchmarks
- User documentation

### Success Criteria

#### Functional Requirements

| Criterion | Target | Test Method |
|-----------|--------|-------------|
| **z_lips control** | Pass Section 3 test | Manual test runner |
| **Visual quality** | PSNR ≥ teacher - 2dB | Automated metrics |
| **Mouth localization** | Edits only mouth, no artifacts | Visual inspection |
| **Inference speed** | ≤ teacher latency | Performance profiler |

#### Quality Gates

```python
# Automated quality checks
def validate_maskless_model(student, teacher, test_dataset):
    """
    Validate student model meets quality requirements.
    """
    metrics = {
        'psnr': [],
        'z_lips_accuracy': [],
        'inference_time': [],
    }
    
    for sample in test_dataset:
        # Teacher output
        teacher_out = teacher(sample['masked'], sample['z_lips'])
        
        # Student output
        student_out = student(sample['full'], sample['z_lips'])
        
        # PSNR
        psnr = compute_psnr(student_out, teacher_out)
        metrics['psnr'].append(psnr)
        
        # z_lips accuracy
        z_pred = lips_encoder(student_out)
        z_gt = sample['z_lips']
        z_acc = 1.0 - F.l1_loss(z_pred, z_gt).item()
        metrics['z_lips_accuracy'].append(z_acc)
    
    return {
        'psnr_mean': np.mean(metrics['psnr']),
        'z_lips_accuracy': np.mean(metrics['z_lips_accuracy']),
    }
```

**Pass criteria:**
- Average PSNR ≥ 35 dB (or within 2dB of teacher)
- z_lips accuracy ≥ 0.95
- No visual artifacts in manual review (20 sample frames)

### Testing Strategy

#### Unit Tests
- [ ] Model forward pass (shape, range)
- [ ] Data generator output validation
- [ ] Loss computation correctness

#### Integration Tests
- [ ] End-to-end training loop
- [ ] Checkpoint save/load
- [ ] Inference pipeline integration

#### Manual Tests
- [ ] Section 3: z_lips influence (different z_lips → different mouths)
- [ ] Visual quality comparison vs teacher
- [ ] Edge cases (extreme mouth shapes, unusual lighting)

### File Structure

```
flash_lips/
├── scripts/
│   ├── models/
│   │   ├── maskless_editor.py          # NEW: Student model
│   │   └── config.py                   # Add MASKLESS_EDITOR_CONFIG
│   ├── training/
│   │   ├── train_maskless.py           # NEW: Training script
│   │   ├── teacher_data_generator.py   # NEW: Synthetic data gen
│   │   └── losses.py                   # Add MasklessEditorLoss
│   ├── inference/
│   │   └── lipsync_pipeline.py         # Update with maskless mode
│   └── tests/
│       └── test_maskless_editor.py     # NEW: Unit tests
└── checkpoints/
    └── {character_name}/
        ├── maskless_editor_best.pt     # NEW: Student checkpoint
        └── visual_editor_best.pt       # Teacher (existing)
```

### Usage Example

```python
# Training
python -m flash_lips.scripts.training.train_maskless \
    --character test_character \
    --teacher-checkpoint checkpoints/test_character/visual_editor_best.pt \
    --epochs 50 \
    --batch-size 8 \
    --cross-prob 0.8

# Inference
from flash_lips.scripts.inference import LipsyncPipeline

# Maskless mode (simpler, faster)
pipeline = LipsyncPipeline(
    character="test_character",
    mode="maskless"  # No mask generation!
)

output = pipeline.process_frame(video_frame, audio_chunk)

# Fallback: Teacher mode (if student quality insufficient)
pipeline = LipsyncPipeline(
    character="test_character",
    mode="teacher"  # Explicit masking (current default)
)
```

### Risk Mitigation

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Student quality below teacher | Medium | High | Extensive validation, fallback to teacher |
| Training data insufficient | Low | Medium | Generate more pairs, vary cross-sampling |
| Student fails mouth localization | Low | High | Add spatial attention, increase VGG weight |
| Integration breaks existing pipeline | Low | Medium | Maintain teacher path, thorough testing |

### Dependencies

**Code Dependencies:**
- Stage 1 Visual Editor (teacher) ✅ Complete
- Lips Encoder ✅ Complete
- VGG/VGGFace losses ✅ Available

**External Dependencies:**
- SDXL VAE (same as teacher)
- PyTorch ≥ 2.0
- diffusers library

### Timeline

**Total: 2 weeks (11-13 working days)**

| Week | Phase | Deliverables |
|------|-------|--------------|
| 1 | Model + Data + Training | MasklessEditor, TeacherDataGenerator, trained checkpoint |
| 2 | Validation + Integration | Quality report, integrated pipeline, docs |

**Estimated completion: 2026-03-01** (assuming MVP completes mid-Feb)

### Future Enhancements

After initial implementation:

1. **Adversarial refinement:** Add discriminator for even sharper quality
2. **Temporal consistency:** Add temporal smoothing across frames
3. **Multi-resolution training:** Train on 512×512 or higher for broadcast quality
4. **Model compression:** Quantize or distill further for mobile deployment

### References

- **ADR:** `ADR-004_maskless_inference_distillation.md`
- **FlashLips paper:** Section on "LipsChange self-refinement"
- **FlashLips review:** `research/flashlips_alignment_review.md`
- **Related ticket:** `ticket_enhance_001_dual_mask_system.md` (orthogonal enhancement)

---

## Notes

This enhancement transforms the pipeline from:
```
video → mask → edit → composite
```

To:
```
video → edit (no masking!)
```

The simpler pipeline is more robust, faster, and easier to deploy - significant production value beyond just the technical elegance of knowledge distillation.
