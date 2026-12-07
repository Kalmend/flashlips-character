## Ticket: Go/No-Go Quality Gate Validation

**Parent Epic:** `epic_flash_lips.md`  
**Status:** Planned

### Objective

Define and implement automated quality gates that must pass before the blendshape system can replace LatentSync. This ensures the MVP meets minimum viable standards.

### Background

Quality gates provide objective, automated criteria for:
1. **Go**: System is ready for production use
2. **No-Go**: System needs more work before deployment

Gates cover performance, quality, and reliability.

### Scope

1. **Quality Gate Definitions**
   
   ```python
   @dataclass
   class QualityGate:
       """A single quality gate criterion."""
       name: str
       description: str
       threshold: float
       comparison: str  # ">=", "<=", "=="
       critical: bool  # If True, failure blocks release
       
       def evaluate(self, value: float) -> bool:
           """Check if value passes this gate."""
           if self.comparison == ">=":
               return value >= self.threshold
           elif self.comparison == "<=":
               return value <= self.threshold
           elif self.comparison == "==":
               return abs(value - self.threshold) < 1e-6
           else:
               raise ValueError(f"Unknown comparison: {self.comparison}")
   
   # Define all quality gates
   QUALITY_GATES = [
       QualityGate(
           name="fps",
           description="Frames per second (real-time capability)",
           threshold=25.0,
           comparison=">=",
           critical=True
       ),
       QualityGate(
           name="latency_p95_ms",
           description="95th percentile frame latency",
           threshold=60.0,  # Allow some headroom for 25fps
           comparison="<=",
           critical=True
       ),
       QualityGate(
           name="vram_peak_gb",
           description="Peak GPU memory usage",
           threshold=2.0,
           comparison="<=",
           critical=False  # Soft limit
       ),
       QualityGate(
           name="sync_confidence",
           description="SyncNet lip-sync confidence",
           threshold=4.0,
           comparison=">=",
           critical=True
       ),
       QualityGate(
           name="sync_offset_frames",
           description="Audio-video sync offset",
           threshold=1.0,
           comparison="<=",
           critical=True
       ),
       QualityGate(
           name="model_size_mb",
           description="Total model size on disk",
           threshold=50.0,
           comparison="<=",
           critical=False
       ),
       QualityGate(
           name="reconstruction_psnr",
           description="Mouth reconstruction quality (PSNR)",
           threshold=28.0,
           comparison=">=",
           critical=False
       ),
   ]
   ```

2. **Gate Validator**
   
   ```python
   class QualityGateValidator:
       """Validate system against quality gates."""
       
       def __init__(self, gates: List[QualityGate] = QUALITY_GATES):
           self.gates = gates
       
       def validate(self, metrics: Dict[str, float]) -> Dict[str, Any]:
           """
           Validate metrics against all gates.
           
           Args:
               metrics: Dict mapping gate names to measured values
           
           Returns:
               {
                   'overall_pass': bool,
                   'critical_pass': bool,
                   'gates': [
                       {
                           'name': str,
                           'passed': bool,
                           'value': float,
                           'threshold': float,
                           'critical': bool,
                       },
                       ...
                   ],
                   'summary': str,
               }
           """
           results = []
           critical_failures = []
           non_critical_failures = []
           
           for gate in self.gates:
               value = metrics.get(gate.name)
               
               if value is None:
                   result = {
                       'name': gate.name,
                       'passed': False,
                       'value': None,
                       'threshold': gate.threshold,
                       'critical': gate.critical,
                       'error': 'Metric not provided'
                   }
               else:
                   passed = gate.evaluate(value)
                   result = {
                       'name': gate.name,
                       'passed': passed,
                       'value': value,
                       'threshold': gate.threshold,
                       'critical': gate.critical,
                   }
                   
                   if not passed:
                       if gate.critical:
                           critical_failures.append(gate.name)
                       else:
                           non_critical_failures.append(gate.name)
               
               results.append(result)
           
           critical_pass = len(critical_failures) == 0
           overall_pass = critical_pass and len(non_critical_failures) == 0
           
           return {
               'overall_pass': overall_pass,
               'critical_pass': critical_pass,
               'gates': results,
               'critical_failures': critical_failures,
               'non_critical_failures': non_critical_failures,
               'summary': self._generate_summary(results, critical_pass),
           }
       
       def _generate_summary(self, results, critical_pass) -> str:
           """Generate human-readable summary."""
           lines = []
           lines.append("QUALITY GATE RESULTS")
           lines.append("=" * 40)
           
           for r in results:
               status = "✅" if r['passed'] else ("❌ CRITICAL" if r['critical'] else "⚠️")
               value_str = f"{r['value']:.2f}" if r['value'] is not None else "N/A"
               lines.append(f"{status} {r['name']}: {value_str} (threshold: {r['threshold']})")
           
           lines.append("=" * 40)
           lines.append(f"VERDICT: {'GO ✅' if critical_pass else 'NO-GO ❌'}")
           
           return "\n".join(lines)
   ```

3. **Full Evaluation Runner**
   
   ```python
   class FullEvaluator:
       """Run all evaluations and check quality gates."""
       
       def __init__(
           self,
           pipeline,
           assets_path: str,
           predictor_path: str
       ):
           self.pipeline = pipeline
           self.syncnet_eval = SyncNetEvaluator()
           self.benchmark = BenchmarkSuite(pipeline)
           self.validator = QualityGateValidator()
       
       def run_full_evaluation(
           self,
           test_video: str,
           test_audio: str,
           output_dir: str
       ) -> Dict[str, Any]:
           """
           Run complete evaluation suite.
           
           Args:
               test_video: Path to test video
               test_audio: Path to test audio
               output_dir: Directory for output files and reports
           
           Returns:
               Complete evaluation results including gate validation
           """
           os.makedirs(output_dir, exist_ok=True)
           
           # Generate test output
           print("Generating test output...")
           output_video = os.path.join(output_dir, "output.mp4")
           self.pipeline.process_video(test_video, test_audio, output_video)
           
           # Performance benchmarks
           print("Running performance benchmarks...")
           perf_results = self.benchmark.run_all(test_video, test_audio)
           
           # SyncNet evaluation
           print("Running SyncNet evaluation...")
           sync_results = self.syncnet_eval.evaluate_video(output_video)
           
           # Model size
           model_size = self._get_model_size()
           
           # Compile metrics for gate validation
           metrics = {
               'fps': perf_results['blendshape']['fps'],
               'latency_p95_ms': perf_results['blendshape']['p95_ms'],
               'vram_peak_gb': perf_results['blendshape']['peak_allocated_gb'],
               'sync_confidence': sync_results['sync_confidence'],
               'sync_offset_frames': abs(sync_results['sync_offset']),
               'model_size_mb': model_size,
               'reconstruction_psnr': self._compute_reconstruction_psnr(),
           }
           
           # Validate against gates
           print("Validating quality gates...")
           gate_results = self.validator.validate(metrics)
           
           # Compile full results
           full_results = {
               'timestamp': datetime.now().isoformat(),
               'test_video': test_video,
               'test_audio': test_audio,
               'performance': perf_results,
               'sync_quality': sync_results,
               'model_size_mb': model_size,
               'metrics': metrics,
               'quality_gates': gate_results,
           }
           
           # Save results
           results_path = os.path.join(output_dir, "evaluation_results.json")
           with open(results_path, 'w') as f:
               json.dump(full_results, f, indent=2, default=str)
           
           # Print summary
           print("\n" + gate_results['summary'])
           
           return full_results
   ```

4. **CI/CD Integration**
   
   ```python
   def run_quality_gates_ci(
       pipeline_path: str,
       test_video: str,
       test_audio: str
   ) -> int:
       """
       Run quality gates for CI/CD pipeline.
       
       Returns:
           0 if all critical gates pass, 1 otherwise
       """
       # Load pipeline
       pipeline = BlendshapeLipsyncPipeline.load(pipeline_path)
       
       # Run evaluation
       evaluator = FullEvaluator(pipeline, ...)
       results = evaluator.run_full_evaluation(
           test_video, test_audio, "ci_evaluation_output"
       )
       
       # Return exit code
       if results['quality_gates']['critical_pass']:
           print("CI: All critical quality gates passed ✅")
           return 0
       else:
           print("CI: Critical quality gates failed ❌")
           return 1
   ```

5. **Manual Review Checklist**
   
   ```python
   MANUAL_REVIEW_CHECKLIST = """
   MANUAL REVIEW CHECKLIST (Complete before release)
   ================================================
   
   Visual Quality:
   [ ] Mouth movements appear natural
   [ ] No visible seams at composite boundary
   [ ] Color/lighting matches surrounding face
   [ ] No flickering or temporal artifacts
   
   Sync Quality:
   [ ] Lip movements match obvious phonemes (P, B, M, O, etc.)
   [ ] No perceptible audio-video delay
   [ ] Consistent sync throughout video
   
   Edge Cases:
   [ ] Handles head turns gracefully
   [ ] Works with different lighting conditions
   [ ] Silent sections don't produce artifacts
   
   Reviewer: _______________
   Date: _______________
   Verdict: [ ] APPROVE  [ ] REJECT
   Notes: _______________
   """
   
   def generate_review_checklist(output_path: str) -> None:
       """Generate manual review checklist document."""
       with open(output_path, 'w') as f:
           f.write(MANUAL_REVIEW_CHECKLIST)
   ```

6. **Automated Tests** ⚠️ Required
   - `QualityGate.evaluate()`:
     - Correct pass/fail for all comparison types
   - `QualityGateValidator.validate()`:
     - Correctly identifies critical failures
     - Summary is accurate
   - `FullEvaluator`:
     - Runs without errors
     - Produces valid output

### Out of Scope

- Automated visual quality assessment (requires human review)
- A/B user testing
- Production monitoring

### Deliverables

All paths relative to `flash_lips/` project folder:

- `scripts/eval/quality_gates.py` — Gate definitions and validator
- `scripts/eval/full_evaluator.py` — Complete evaluation runner
- `scripts/eval/ci_runner.py` — CI/CD integration
- `scripts/tests/test_quality_gates.py` — Unit tests
- Manual review checklist template

### Acceptance Criteria

- [ ] All quality gates defined with clear thresholds
- [ ] Validator correctly evaluates metrics
- [ ] Full evaluation runs end-to-end
- [ ] CI/CD integration returns correct exit codes
- [ ] Summary clearly indicates GO/NO-GO
- [ ] Manual review checklist is comprehensive
- [ ] Unit tests pass

### Technical Notes

**Gate Threshold Calibration**
```python
# Thresholds based on:
# - FPS: 25fps is standard video frame rate
# - Latency: 40ms per frame for 25fps, with some headroom
# - VRAM: 2GB allows running on consumer GPUs
# - SyncNet: 4.0 is generally considered good sync
# - Offset: 1 frame at 25fps = 40ms, within perceptual threshold
```

**Handling Failures**
```python
# When gates fail:
# 1. Critical failures: Block release, prioritize fix
# 2. Non-critical failures: Document, plan for future improvement
# 3. Missing metrics: Investigate why, don't proceed
```

### Dependencies

- `ticket_eval_001_syncnet_benchmark.md` — SyncNet evaluation
- `ticket_eval_002_performance_profiling.md` — Performance metrics

### References

- `epic_flash_lips.md`
- Industry standards for lip-sync quality

---

## Implementation Notes

<!-- Fill this section when complete -->

