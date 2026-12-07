## Ticket: End-to-End Pipeline Integration

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Planned  
**Priority:** High — Final integration and optimization  
**Depends On:** C1-3 (Visual Editor), C1-4 (Audio Predictor)  
**Blocks:** E5 (Evaluation)

### Objective

Integrate all components into a unified, real-time lip-sync pipeline that processes audio and video frames to produce lip-synced output.

### Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    COMPLETE LIP-SYNC PIPELINE                                │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  RUNTIME INFERENCE (real-time)                                       │    │
│  │                                                                      │    │
│  │  Input Video Frame ──┐                                               │    │
│  │         │            │                                               │    │
│  │         ▼            │                                               │    │
│  │  ┌─────────────┐     │      ┌─────────────────────┐                 │    │
│  │  │Face Detect  │     │      │    Audio Stream     │                 │    │
│  │  │+ Landmarks  │     │      │         │           │                 │    │
│  │  │  (~2ms)     │     │      │         ▼           │                 │    │
│  │  └─────────────┘     │      │  ┌─────────────┐    │                 │    │
│  │         │            │      │  │ Mel Extract │    │                 │    │
│  │         ▼            │      │  │   (~1ms)    │    │                 │    │
│  │  ┌─────────────┐     │      │  └─────────────┘    │                 │    │
│  │  │ Face Crop   │     │      │         │           │                 │    │
│  │  │ + Align     │     │      │         ▼           │                 │    │
│  │  │  (~1ms)     │     │      │  ┌─────────────┐    │                 │    │
│  │  └─────────────┘     │      │  │Audio→z_lips │    │                 │    │
│  │         │            │      │  │  (~2ms)     │    │                 │    │
│  │         ▼            │      │  └─────────────┘    │                 │    │
│  │  ┌─────────────┐     │      │         │           │                 │    │
│  │  │ Mouth Mask  │     │      └─────────┼───────────┘                 │    │
│  │  │  (~1ms)     │     │                │                              │    │
│  │  └─────────────┘     │                │                              │    │
│  │         │            │                │                              │    │
│  │         └────────────┴────────────────┘                              │    │
│  │                      │                                               │    │
│  │                      ▼                                               │    │
│  │           ┌─────────────────────┐                                    │    │
│  │           │   Visual Editor     │                                    │    │
│  │           │   (Stage 1)         │                                    │    │
│  │           │   (~8-10ms)         │                                    │    │
│  │           └─────────────────────┘                                    │    │
│  │                      │                                               │    │
│  │                      ▼                                               │    │
│  │           ┌─────────────────────┐                                    │    │
│  │           │   Composite Back    │                                    │    │
│  │           │   to Original       │                                    │    │
│  │           │   (~2ms)            │                                    │    │
│  │           └─────────────────────┘                                    │    │
│  │                      │                                               │    │
│  │                      ▼                                               │    │
│  │              Output Frame                                            │    │
│  │              (Total: ~15-20ms = 50-66 FPS)                          │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Implementation

#### Main Pipeline Class

```python
# scripts/inference/lipsync_pipeline.py

import torch
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
import cv2

class CharacterLipsyncPipeline:
    """
    Real-time character-specific lip-sync pipeline.
    
    Usage:
        pipeline = CharacterLipsyncPipeline.load("character_name")
        
        # Process single frame
        output_frame = pipeline.process_frame(video_frame, audio_chunk)
        
        # Process full video
        output_video = pipeline.process_video(video_path, audio_path)
    """
    
    def __init__(
        self,
        character_name: str,
        device: str = "cuda",
        face_size: int = 256,
        reference_frame: Optional[np.ndarray] = None
    ):
        self.character_name = character_name
        self.device = device
        self.face_size = face_size
        
        # Load models
        self._load_models(character_name)
        
        # Face detection (lightweight, runs every frame)
        self._init_face_detector()
        
        # Reference frame for identity conditioning
        self.reference_frame = reference_frame
        self.reference_tensor = None
        if reference_frame is not None:
            self.set_reference(reference_frame)
            
        # Audio buffer for context
        self.audio_buffer = []
        self.audio_context_frames = 25  # 1 second context
        
    def _load_models(self, character_name: str):
        """Load trained models for character."""
        checkpoint_dir = Path(f"checkpoints/{character_name}")
        
        # Visual Editor (Stage 1)
        self.visual_editor = VisualEditor.load(
            checkpoint_dir / "visual_editor.pt"
        ).to(self.device).eval()
        
        # Audio Pipeline (Stage 2)
        self.audio_pipeline = AudioPipeline.load(
            checkpoint_dir / "audio_pipeline.pt"
        ).to(self.device).eval()
        
    def _init_face_detector(self):
        """Initialize lightweight face detector."""
        from insightface.app import FaceAnalysis
        
        self.face_analyzer = FaceAnalysis(
            name='buffalo_sc',  # Smallest model, fastest
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        self.face_analyzer.prepare(ctx_id=0, det_size=(320, 320))
        
    def set_reference(self, reference_frame: np.ndarray):
        """Set reference frame for identity conditioning."""
        self.reference_frame = reference_frame
        
        # Detect and crop face
        ref_crop, _, _ = self._extract_face(reference_frame)
        if ref_crop is None:
            raise ValueError("No face detected in reference frame")
            
        # Convert to tensor
        self.reference_tensor = self._to_tensor(ref_crop).unsqueeze(0).to(self.device)
        
    def _extract_face(
        self, 
        frame: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Extract aligned face crop from frame.
        
        Returns:
            face_crop: (256, 256, 3) aligned face
            landmarks: (68, 2) facial landmarks
            inverse_transform: (2, 3) for mapping back to original
        """
        faces = self.face_analyzer.get(frame)
        if not faces:
            return None, None, None
            
        face = faces[0]
        
        # Get alignment transform
        kps = face.kps  # 5-point landmarks
        
        # Canonical landmarks for 256x256
        canonical = np.array([
            [0.31, 0.35],
            [0.69, 0.35],
            [0.50, 0.55],
            [0.35, 0.75],
            [0.65, 0.75],
        ], dtype=np.float32) * self.face_size
        
        transform, _ = cv2.estimateAffinePartial2D(kps, canonical)
        
        # Warp face
        face_crop = cv2.warpAffine(
            frame, transform, 
            (self.face_size, self.face_size),
            flags=cv2.INTER_LINEAR
        )
        
        # Compute inverse transform
        inverse_transform = cv2.invertAffineTransform(transform)
        
        # Get landmarks in crop space (approximate)
        landmarks = face.landmark_2d_106 if hasattr(face, 'landmark_2d_106') else None
        
        return face_crop, landmarks, inverse_transform
        
    def _create_mouth_mask(
        self, 
        landmarks: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Create mouth region mask."""
        mask = np.zeros((self.face_size, self.face_size), dtype=np.float32)
        
        if landmarks is not None:
            # Use landmarks to create precise mask
            # Mouth landmarks are typically indices 48-68 for 68-point
            # For now, use approximate region
            pass
            
        # Default: lower face region
        center_y = int(self.face_size * 0.7)
        center_x = self.face_size // 2
        radius = self.face_size // 4
        
        cv2.ellipse(
            mask,
            (center_x, center_y),
            (radius, int(radius * 0.6)),
            0, 0, 360,
            1.0,
            -1
        )
        
        # Feather edges
        mask = cv2.GaussianBlur(mask, (21, 21), 10)
        
        return mask
        
    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        """Convert numpy image to normalized tensor."""
        # (H, W, C) -> (C, H, W), normalize to [0, 1]
        tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        return tensor
        
    def _to_numpy(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert tensor to numpy image."""
        # (C, H, W) -> (H, W, C), denormalize
        image = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        image = (image * 255).clip(0, 255).astype(np.uint8)
        return image
        
    @torch.no_grad()
    def process_frame(
        self,
        video_frame: np.ndarray,
        audio_chunk: np.ndarray,
        use_cached_face: bool = False
    ) -> np.ndarray:
        """
        Process single frame with audio.
        
        Args:
            video_frame: (H, W, 3) BGR video frame
            audio_chunk: (num_samples,) audio at 16kHz
            use_cached_face: Skip face detection (for speed)
            
        Returns:
            output_frame: (H, W, 3) lip-synced frame
        """
        # Check reference is set
        if self.reference_tensor is None:
            raise RuntimeError("Reference frame not set. Call set_reference() first.")
            
        # Extract face
        face_crop, landmarks, inverse_transform = self._extract_face(video_frame)
        if face_crop is None:
            return video_frame  # No face, return original
            
        # Create mask
        mask = self._create_mouth_mask(landmarks)
        
        # Prepare tensors
        face_tensor = self._to_tensor(face_crop).unsqueeze(0).to(self.device)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(self.device)
        
        # Masked face
        face_masked = face_tensor * (1 - mask_tensor)
        
        # Audio to z_lips
        audio_tensor = torch.from_numpy(audio_chunk).float().unsqueeze(0).to(self.device)
        z_lips = self.audio_pipeline.inference(audio_tensor)
        
        # Take middle frame z_lips (if sequence)
        if z_lips.dim() == 3:
            z_lips = z_lips[:, z_lips.shape[1] // 2, :]
            
        # Visual editor: reconstruct face
        reconstructed = self.visual_editor(face_masked, self.reference_tensor, z_lips)
        
        # Blend reconstructed face with original (only in mask region)
        face_tensor_blended = face_tensor * (1 - mask_tensor) + reconstructed * mask_tensor
        
        # Convert back to numpy
        face_output = self._to_numpy(face_tensor_blended)
        
        # Warp back to original frame
        output_frame = video_frame.copy()
        
        # Create full-size mask for compositing
        mask_full = cv2.warpAffine(
            mask, inverse_transform,
            (video_frame.shape[1], video_frame.shape[0]),
            flags=cv2.INTER_LINEAR
        )
        
        # Warp face back
        face_warped = cv2.warpAffine(
            face_output, inverse_transform,
            (video_frame.shape[1], video_frame.shape[0]),
            flags=cv2.INTER_LINEAR
        )
        
        # Composite
        mask_3ch = np.stack([mask_full] * 3, axis=-1)
        output_frame = (
            output_frame * (1 - mask_3ch) + 
            face_warped * mask_3ch
        ).astype(np.uint8)
        
        return output_frame
        
    def process_video(
        self,
        video_path: str,
        audio_path: str,
        output_path: str,
        reference_frame_idx: int = 0
    ) -> str:
        """
        Process complete video with new audio.
        
        Args:
            video_path: Path to input video
            audio_path: Path to driving audio
            output_path: Path for output video
            reference_frame_idx: Frame to use as reference
            
        Returns:
            output_path: Path to saved video
        """
        import librosa
        from tqdm import tqdm
        
        # Load video
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Load audio
        audio, sr = librosa.load(audio_path, sr=16000)
        samples_per_frame = int(16000 / fps)
        
        # Set reference frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, reference_frame_idx)
        ret, ref_frame = cap.read()
        self.set_reference(cv2.cvtColor(ref_frame, cv2.COLOR_BGR2RGB))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # Output video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process frames
        for frame_idx in tqdm(range(n_frames), desc="Processing"):
            ret, frame = cap.read()
            if not ret:
                break
                
            # Get audio chunk for this frame
            start_sample = frame_idx * samples_per_frame
            end_sample = start_sample + samples_per_frame * 25  # 1 second context
            audio_chunk = audio[start_sample:end_sample]
            
            if len(audio_chunk) < samples_per_frame:
                audio_chunk = np.pad(audio_chunk, (0, samples_per_frame - len(audio_chunk)))
                
            # Convert BGR to RGB for processing
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame
            output_rgb = self.process_frame(frame_rgb, audio_chunk)
            
            # Convert back to BGR for saving
            output_bgr = cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR)
            out.write(output_bgr)
            
        cap.release()
        out.release()
        
        # Add audio to output
        self._add_audio_to_video(output_path, audio_path)
        
        return output_path
        
    def _add_audio_to_video(self, video_path: str, audio_path: str):
        """Mux audio into video using ffmpeg."""
        import subprocess
        
        temp_path = video_path + ".temp.mp4"
        subprocess.run([
            'ffmpeg', '-y',
            '-i', video_path,
            '-i', audio_path,
            '-c:v', 'copy',
            '-c:a', 'aac',
            '-map', '0:v:0',
            '-map', '1:a:0',
            '-shortest',
            temp_path
        ], check=True, capture_output=True)
        
        import os
        os.replace(temp_path, video_path)
        
    @classmethod
    def load(cls, character_name: str, device: str = "cuda") -> "CharacterLipsyncPipeline":
        """Load pipeline for a trained character."""
        return cls(character_name=character_name, device=device)
```

#### CLI Interface

```python
# scripts/inference/cli.py

import click

@click.command()
@click.option('--character', '-c', required=True, help='Character name')
@click.option('--video', '-v', required=True, help='Input video path')
@click.option('--audio', '-a', required=True, help='Driving audio path')
@click.option('--output', '-o', required=True, help='Output video path')
@click.option('--device', '-d', default='cuda', help='Device (cuda/cpu)')
def lipsync(character, video, audio, output, device):
    """Generate lip-synced video."""
    from scripts.inference.lipsync_pipeline import CharacterLipsyncPipeline
    
    pipeline = CharacterLipsyncPipeline.load(character, device=device)
    pipeline.process_video(video, audio, output)
    click.echo(f"Saved to {output}")

if __name__ == '__main__':
    lipsync()
```

### Optimization Opportunities

1. **Batch Processing**: Process multiple frames in parallel
2. **CUDA Graphs**: Capture inference graph for reduced overhead
3. **TensorRT**: Convert models for faster inference
4. **Face Detection Caching**: Skip detection if face position stable
5. **Audio Preprocessing**: Pre-compute all mel features

### Acceptance Criteria

- [ ] Full pipeline runs end-to-end without errors
- [ ] Achieves ≥25 FPS on RTX 4090
- [ ] Output video has synchronized lip movements
- [ ] Audio-video sync is maintained (no drift)
- [ ] Graceful handling of frames without faces
- [ ] CLI interface works
- [ ] Memory usage stable over long videos

### Performance Targets

| Metric | Target | Stretch Goal |
|--------|--------|--------------|
| FPS | ≥25 | ≥60 |
| Latency | <40ms | <20ms |
| VRAM | <2GB | <1GB |
| CPU Usage | <50% | <30% |

### Deliverables

- [ ] `scripts/inference/lipsync_pipeline.py` — Main pipeline
- [ ] `scripts/inference/cli.py` — CLI interface
- [ ] `scripts/inference/benchmark.py` — Performance benchmarking
- [ ] `scripts/tests/test_integration.py` — Automated test suite
- [ ] Example notebook: `notebooks/demo_lipsync.ipynb`

---

### Testing Requirements

#### Automated Tests (Required)

All tests in `scripts/tests/test_integration.py`:

**Unit Tests — Pipeline Components:**
| Test | Pass Criteria |
|------|---------------|
| `test_pipeline_load` | `CharacterLipsyncPipeline.load()` succeeds |
| `test_set_reference` | `set_reference()` with valid face completes |
| `test_set_reference_no_face` | `set_reference()` with no-face image raises clear error |
| `test_face_extraction` | `_extract_face()` returns correct shapes |
| `test_mouth_mask_creation` | `_create_mouth_mask()` returns valid mask |
| `test_tensor_conversions` | `_to_tensor()` and `_to_numpy()` are inverses |

**Integration Tests — Single Frame:**
| Test | Pass Criteria |
|------|---------------|
| `test_process_frame_shape` | Output same shape as input |
| `test_process_frame_no_face` | Returns original frame when no face detected |
| `test_process_frame_face_preserved` | Non-mouth regions unchanged (SSIM > 0.95) |
| `test_process_frame_deterministic` | Same inputs → same output |

**Integration Tests — Full Video:**
| Test | Pass Criteria |
|------|---------------|
| `test_process_video_creates_file` | Output file created at specified path |
| `test_process_video_correct_length` | Output video has same frame count as input |
| `test_process_video_has_audio` | Output video has audio track |
| `test_process_video_fps_preserved` | Output FPS matches input FPS |

**CLI Tests:**
| Test | Pass Criteria |
|------|---------------|
| `test_cli_help` | `--help` prints usage without error |
| `test_cli_missing_args` | Missing required args shows error |
| `test_cli_invalid_character` | Unknown character shows clear error |
| `test_cli_end_to_end` | Full CLI command produces output video |

**Performance Tests:**
| Test | Pass Criteria |
|------|---------------|
| `test_fps_target` | `benchmark.py` reports ≥25 FPS |
| `test_vram_target` | Peak VRAM <2GB during inference |
| `test_memory_stable` | No memory leak over 1000 frames |

**Run with:** `pytest scripts/tests/test_integration.py -v`

#### Manual Testing Checklist (Required)

Complete **before final release**:

**End-to-End Quality:**
- [ ] **10-second test video**: Process test video with new audio
  - [ ] Lips match audio content
  - [ ] No visible artifacts at mask boundaries
  - [ ] Identity preserved (face looks like original person)
  - [ ] No flickering or temporal inconsistencies

**Audio-Video Sync:**
- [ ] **Sync verification**: 
  1. Use audio with clear plosives (P, B, T sounds)
  2. Verify lip closure happens AT the sound, not before/after
  3. Test with at least 3 different audio clips

**Edge Cases:**
- [ ] **Head movement**: Video with significant head motion
  - Face tracking follows correctly
  - No jitter when face moves
- [ ] **Partial occlusion**: Hand briefly covers part of face
  - Pipeline handles gracefully (skip or partial processing)
- [ ] **Looking away**: Subject turns away from camera
  - No crash, graceful degradation
- [ ] **Multiple faces**: Video with >1 face visible
  - Correct face selected, no crash

**Performance:**
- [ ] **Run benchmark**: Execute `python scripts/inference/benchmark.py`
  - [ ] FPS ≥25 on target hardware
  - [ ] Latency <40ms per frame
  - [ ] VRAM <2GB
  - Document actual numbers in ticket

**CLI Verification:**
- [ ] **Full CLI test**: 
  ```bash
  python -m scripts.inference.cli -c {character} -v input.mp4 -a audio.wav -o output.mp4
  ```
  - Command completes without error
  - Output video plays correctly
  - Audio is present and synced

#### Test Data Required

- `tests/fixtures/test_video_10s.mp4` — 10-second video of trained character
- `tests/fixtures/test_audio_10s.wav` — 10-second speech audio
- `tests/fixtures/test_video_head_motion.mp4` — Video with head movement
- Trained model checkpoint for test character

#### Quality Gate: Human Evaluation

Before marking epic as complete, conduct human evaluation:

- [ ] **5 evaluators** watch 3 output videos each
- [ ] Rate on 1-5 scale: lip-sync accuracy, visual quality, overall
- [ ] Average score ≥3.5 on all dimensions
- [ ] No evaluator rates any video below 2

#### Definition of Done (Testing)

- [ ] All automated tests pass
- [ ] All manual checklist items verified
- [ ] Performance targets met and documented
- [ ] Human evaluation passed (if required)
- [ ] Test coverage >80% for `lipsync_pipeline.py`
- [ ] No known critical bugs

### File Locations

```
flash_lips/
├── scripts/
│   └── inference/
│       ├── __init__.py
│       ├── lipsync_pipeline.py
│       ├── cli.py
│       └── benchmark.py
└── output/
    └── {video_name}_lipsync.mp4
```

### References

- C1-3 Visual Editor: `ticket_charspec_003_visual_editor.md`
- C1-4 Audio Predictor: `ticket_charspec_004_audio_predictor.md`
- E0-4 Architecture: `done/ticket_research_004_character_specific.md`
