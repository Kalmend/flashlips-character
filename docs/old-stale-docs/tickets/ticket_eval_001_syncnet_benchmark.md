## Ticket: SyncNet Evaluation Framework

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Planned

### Objective

Implement automated lip-sync quality evaluation using SyncNet metrics, comparing the blendshape pipeline output against the LatentSync baseline.

### Background

SyncNet provides objective metrics for audio-visual synchronization:
- **Sync confidence**: How confident the model is that audio and video are synced
- **Sync offset**: Temporal offset in frames between audio and video

These metrics allow automated quality validation without manual review.

### Scope

1. **SyncNet Evaluation Wrapper**
   - Reuse LatentSync's SyncNet implementation
   - Standardized evaluation interface
   
   ```python
   class SyncNetEvaluator:
       """Evaluate lip-sync quality using SyncNet."""
       
       def __init__(self, model_path: str = "checkpoints/syncnet/syncnet_v2.model"):
           self.model = self._load_model(model_path)
           self.model.eval()
       
       def _load_model(self, path: str):
           """Load SyncNet model."""
           # Copy from latent_sync_condense/third_party/LatentSync/eval/syncnet/
           from third_party.syncnet.syncnet import SyncNet
           model = SyncNet()
           model.load_state_dict(torch.load(path, weights_only=True))
           return model
       
       def evaluate_video(self, video_path: str) -> Dict[str, float]:
           """
           Evaluate sync quality of a video.
           
           Returns:
               {
                   'sync_confidence': float,  # Higher is better (>4 is good)
                   'sync_offset': float,      # Frames, closer to 0 is better
                   'min_confidence': float,
                   'max_confidence': float,
               }
           """
           # Extract audio and video features
           # Run through SyncNet
           # Compute metrics
           pass
   ```

2. **Batch Evaluation**
   - Evaluate multiple videos
   - Generate comparison reports
   
   ```python
   def evaluate_batch(
       self,
       video_paths: List[str],
       output_report_path: str
   ) -> pd.DataFrame:
       """
       Evaluate multiple videos and generate report.
       
       Returns DataFrame with columns:
           - video_name
           - sync_confidence
           - sync_offset
           - evaluation_time
       """
       results = []
       
       for video_path in tqdm(video_paths, desc="Evaluating"):
           start = time.time()
           metrics = self.evaluate_video(video_path)
           elapsed = time.time() - start
           
           results.append({
               'video_name': Path(video_path).name,
               **metrics,
               'evaluation_time': elapsed
           })
       
       df = pd.DataFrame(results)
       df.to_csv(output_report_path, index=False)
       
       return df
   ```

3. **A/B Comparison**
   - Compare blendshape output vs LatentSync output
   - Statistical significance testing
   
   ```python
   def compare_pipelines(
       self,
       blendshape_videos: List[str],
       latentsync_videos: List[str],
       video_names: List[str]
   ) -> Dict[str, Any]:
       """
       Compare sync quality between two pipelines.
       
       Returns:
           {
               'blendshape_mean_confidence': float,
               'latentsync_mean_confidence': float,
               'confidence_difference': float,  # blendshape - latentsync
               'confidence_pvalue': float,      # paired t-test
               'blendshape_mean_offset': float,
               'latentsync_mean_offset': float,
               'offset_difference': float,
               'per_video': pd.DataFrame,       # detailed breakdown
           }
       """
       from scipy import stats
       
       blend_results = [self.evaluate_video(v) for v in blendshape_videos]
       latent_results = [self.evaluate_video(v) for v in latentsync_videos]
       
       blend_conf = [r['sync_confidence'] for r in blend_results]
       latent_conf = [r['sync_confidence'] for r in latent_results]
       
       # Paired t-test
       t_stat, p_value = stats.ttest_rel(blend_conf, latent_conf)
       
       return {
           'blendshape_mean_confidence': np.mean(blend_conf),
           'latentsync_mean_confidence': np.mean(latent_conf),
           'confidence_difference': np.mean(blend_conf) - np.mean(latent_conf),
           'confidence_pvalue': p_value,
           # ... more metrics
       }
   ```

4. **Segment-Level Analysis**
   - Evaluate sync at different timestamps
   - Identify problematic segments
   
   ```python
   def evaluate_segments(
       self,
       video_path: str,
       segment_length_seconds: float = 2.0
   ) -> List[Dict[str, float]]:
       """
       Evaluate sync quality for each segment of video.
       
       Returns list of per-segment metrics to identify
       where sync degrades.
       """
       # Split video into segments
       # Evaluate each segment
       # Return timeline of metrics
       pass
   ```

5. **Automated Tests** ⚠️ Required
   - `SyncNetEvaluator.evaluate_video()`:
     - Returns valid metrics for known-good video
     - Handles corrupt/missing video gracefully
   - `compare_pipelines()`:
     - Statistical tests are correct
     - Report format is valid

### Out of Scope

- Training new SyncNet models
- Perceptual quality metrics (LPIPS, FID)
- User studies

### Deliverables

All paths relative to `flash_lips/` project folder:

- `scripts/eval/syncnet_evaluator.py` — Evaluation module
- `scripts/eval/comparison_report.py` — A/B comparison tools
- `scripts/tests/test_syncnet_eval.py` — Unit tests
- CLI: `python -m scripts.eval.syncnet_evaluator --videos <paths>`

### Acceptance Criteria

- [ ] SyncNet metrics computed correctly
- [ ] Batch evaluation works for >10 videos
- [ ] A/B comparison produces valid statistics
- [ ] Segment-level analysis identifies sync issues
- [ ] Output reports are human-readable
- [ ] Unit tests pass

### Technical Notes

**Metric Interpretation**
```
Sync Confidence:
  > 5.0: Excellent sync
  4.0 - 5.0: Good sync
  3.0 - 4.0: Acceptable
  < 3.0: Poor sync

Sync Offset:
  0: Perfect temporal alignment
  ±1 frame: Acceptable
  ±2+ frames: Noticeable desync
```

**Existing LatentSync Eval (Reference)**
```bash
# Reference command from LatentSync (for comparison)
cd latent_sync_condense
python third_party/LatentSync/eval/eval_sync_conf.py \
    --video_path output.mp4 \
    --ckpt_path checkpoints/auxiliary/syncnet_v2.model
```

### Dependencies

- SyncNet implementation (copy from LatentSync)
- pandas for reporting
- scipy for statistical tests

### Files to Copy from LatentSync

| Source | Destination |
|--------|-------------|
| `latent_sync_condense/third_party/LatentSync/eval/syncnet/` | `flash_lips/third_party/syncnet/` |
| `latent_sync_condense/checkpoints/auxiliary/syncnet_v2.model` | `flash_lips/checkpoints/syncnet/syncnet_v2.model` |

### References

- LatentSync SyncNet (reference): `latent_sync_condense/third_party/LatentSync/eval/syncnet/`
- LatentSync eval script (reference): `latent_sync_condense/third_party/LatentSync/eval/eval_sync_conf.py`
- `epic_flash_lips.md`

---

## Implementation Notes

<!-- Fill this section when complete -->

