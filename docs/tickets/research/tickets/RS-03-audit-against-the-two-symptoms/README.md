# RS-03: Audit of this code against the paper and the two symptoms

| | |
|---|---|
| **Type** | Research (its output is [AUDIT.md](../../AUDIT.md)); no code changes |
| **Depends on** | [SU-01](../../../setup/tickets/SU-01-a-fresh-checkout-runs-its-tests/README.md) (a venv that runs the tests) |
| **Related** | [RS-01](../RS-01-paper-revisions-since-v3/README.md) (the paper's latest version) |
| **Baseline** | `main` @ `ef8f068` |
| **Estimate** | 1 day |
| **Status** | Done (2026-12-07): the evidence points mainly at bugs and mismatches between training and inference, then at deviations from the paper; the SDXL VAE is ruled out as the colour cause. Nothing was measured on trained weights (none exist locally) |

## Motivation

Trained models showed two faults: the mouth is less expressive than the speech, and the generated region does not match the colour of the face around it. Each could come from a bug (a wrong scale factor, a mask applied in the wrong space, a mismatch between training and inference), from a deliberate deviation from the paper (blendshapes instead of EmoPortraits, the TCN audio model, cross-reconstruction), or from the design itself. The code has not been read with fresh eyes since June 2026.

**Example.** If the training loss compares against the decoded full frame but inference pastes only the masked region back into the source frame with no blending, colour error inside the mask is never penalised where it shows. If the lips encoder's ColorJitter also reaches the reference or the masked target, the editor learns to ignore colour. Either would produce the colour symptom with a falling loss.

## What is asked

1. Read the pipeline end to end: preprocessing (face crop, alignment, masks, blendshapes, latents), the Stage 1 editor and its losses, LipsChange self-refinement, the Stage 2 audio predictor, and the inference path (crop, edit, decode, paste back). Compare each with the paper.
2. For each symptom, list the candidate causes found in the code, ranked, each with its evidence (`file:line`), why it would cause the symptom, confidence, and the cheapest experiment that confirms or rules it out.
3. Bugs not tied to the symptoms, separately.
4. Run the test suite; record what fails and why.

## Out of scope

- Fixing anything. Each confirmed cause becomes its own ticket after Oliver reads the audit.
- Training runs.

## Done when

- [x] [AUDIT.md](../../AUDIT.md) covers the four items, each claim marked V, I or ?.
- [x] Its first section ranks the most likely cause of each symptom and the experiment to run first.

## What was found

There are no checkpoints, data or training logs here, so every cause is a mechanism found in the code and, where possible, shown on synthetic inputs (experiments E01 to E05 under `output/audit/`). The main session re-read the first four findings in the code and agrees with them.

**Lost expressiveness:**
1. **Inference feeds the editor a different z_lips from training.** The EMA lips encoder's BatchNorm statistics are never updated (`_update_ema` copies parameters only), and the loader prefers the EMA encoder. Inference and the Stage 2 targets also crop the mouth with a default box instead of the mask's box. On a briefly trained encoder the EMA z_lips was 106% off and z_add shrank from norm 4.2 to 0.89.
2. **Flipping pre-computed latents corrupts half the samples.** The code assumes `flip(encode(x)) == encode(flip(x))`; it does not hold (25.6 dB against 38.2 dB). Active only if the latents were pre-computed for the run.
3. **LipsChange copies R_φ**, so it passes on any muting (the paper's design).
4. **Cross-reconstruction's losses conflict** (`exp_c` only): perceptual terms pull the mouth toward frame B, L1 toward frame A.

**Colour mismatch:**
- **Ruled out:** the SDXL VAE (round-trip ΔE 1.4) and the fp16 latents (82 dB). The repo has **no paste-back step**; it outputs the 256 crop.
- **Most likely:** ColorJitter reaches only the lips encoder's input, so with one character the editor can learn a fixed mouth colour. Then the latent flip; then cross-reconstruction training a colour step at the mask edge.

**Other bugs** (AUDIT §5, 20 items), among them:
- Stage 2 crashes on its final save (`num_epochs`).
- Stage 2 reads `source_indices.npy` from the wrong folder, so chunks can span cuts.
- The Stage 2 runner is broken, so there is no working audio-to-video path.
- The learning-rate schedule is wrong on resume.
- The validation split is random at frame level, so it is not truly held out.
- Wrong landmark indices for eyes and nose.
- Silent fallbacks against AGENTS.md.

**Tests:**
- Default and `--with-models`: 249 passed, 19 skipped.
- `--slow`: 261 passed, 6 failed (five stale tests, one speed test this laptop GPU cannot pass).

**Follow-ups:** the deviations and design causes are experiments in [experiments](../../../experiments/README.md) (EX-06, EX-08, EX-09, EX-10, EX-12, EX-17, EX-18). Per [D1](../../DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse), an intentional deviation, such as the ColorJitter scope ranked "most likely" above, is a hypothesis until an experiment shows it is worse. [DECISIONS.md](../../DECISIONS.md) classifies each deviation and lists the bugs against the code's own intent. The bugs are filed in [bugs](../../../bugs/README.md) (BUG-01 to BUG-15), to be fixed before the experiments ([D2](../../DECISIONS.md#d2-fix-the-bugs-before-any-architectural-experiment)).
