# Bugs

| | |
|---|---|
| **Baseline** | `main` @ `ef8f068` |
| **Status** | In progress (2026-12-07): groups 1 to 3 done; Oliver's decisions on groups 1 and 2 recorded in each ticket |
| **Source** | [AUDIT.md](../research/AUDIT.md) (RS-03) §1, §3 to §5, [DATASET.md](../research/DATASET.md) (RS-04) §2, [COHESION.md](../research/COHESION.md) (RS-05) §7 and DP-01's smoke runs, with the main session re-reading every claim filed here in the code |
| **Owner** | Oliver |

Code that does not do what its own comments, README or config say it does. These are defects whatever the paper says ([D1](../research/DECISIONS.md#d1-a-deviation-from-the-paper-is-not-a-defect-until-an-experiment-shows-it-is-worse)). A deliberate deviation from the paper is not a bug: it goes to [experiments](../experiments/README.md) and stays until shown worse.

**The bugs come first** ([D2](../research/DECISIONS.md#d2-fix-the-bugs-before-any-architectural-experiment)): several of them can produce the two symptoms on their own, and an experiment run on top of them measures the bugs, not the idea. The baseline run ([EX-02](../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md)) waits for the first three groups. None of these fixes needs the dataset, so they can start now, while the dataset [RS-04](../research/tickets/RS-04-a-training-dataset-with-a-quality-bar/README.md) picked is downloaded and prepared.

Each ticket opens with a **Motivation** showing the bug, and each fix adds the regression test the audit found missing (AUDIT §6, "Coverage gaps").

## Order

```
Group 1 (bear on the symptoms): BUG-01, BUG-02, BUG-03, BUG-04, BUG-06
Group 2 (training and measurement are correct): BUG-07, BUG-08, BUG-09, BUG-10, BUG-19
Group 3 (the Stage 2 paths run): BUG-11, BUG-12, BUG-13, BUG-16, BUG-17, BUG-20
Group 4 (hygiene): BUG-14, BUG-15, BUG-18
then EX-01 and EX-02
Group 5 (Stage 1.5 and Stage 2 on today's Stage 1): BUG-21, BUG-22, BUG-24, BUG-23
```

## Tickets

### Group 1: bugs that bear on the two symptoms

| Ticket | What | Symptom | Estimate | Status |
|---|---|---|---|---|
| [BUG-01](tickets/BUG-01-the-ema-models-never-update-their-batchnorm-statistics/README.md) | The EMA models never update their BatchNorm statistics, and are chosen by the live models' loss | Expressiveness | Half a day | Done; old-volume check open |
| [BUG-02](tickets/BUG-02-inference-crops-the-mouth-with-a-different-box/README.md) | Inference and the Stage 2 targets crop the mouth with a different box from training | Expressiveness | 1 day | Done |
| [BUG-03](tickets/BUG-03-the-flip-augmentation-is-wrong-for-latents-and-blendshapes/README.md) | The flip augmentation is wrong for pre-computed latents and for blendshapes | Both | 1 day | Done; old-volume check open |
| [BUG-04](tickets/BUG-04-the-causal-tcn-is-not-causal/README.md) | The "causal" TCN of Stage 2 is not causal | Expressiveness (audio-driven), streaming | Half a day | Done; Stage 2 needs retraining |
| [BUG-06](tickets/BUG-06-the-alternating-strategy-ignores-its-config/README.md) | The alternating strategy ignores its config, and its validation alternates by epoch | Both (`exp_c`) | Half a day | Done |

### Group 2: training and measurement are correct

| Ticket | What | Estimate | Status |
|---|---|---|---|
| [BUG-07](tickets/BUG-07-validation-is-neither-fixed-nor-held-out/README.md) | Validation is neither fixed nor held out; validation every N epochs | 1 day | Done |
| [BUG-08](tickets/BUG-08-the-loss-terms-differ-from-their-stated-weights/README.md) | The masked loss terms (pixel and latent) differ from their stated weights and threshold | Half a day | Done |
| [BUG-09](tickets/BUG-09-wrong-landmark-indices-for-eyes-and-nose/README.md) | Wrong landmark indices for the eyes and nose, and an undefined one | Half a day | Done |
| [BUG-10](tickets/BUG-10-resume-restarts-the-learning-rate-schedule/README.md) | Resuming restarts the learning-rate schedule from a decayed rate | Half a day | Done |
| [BUG-19](tickets/BUG-19-dataloader-workers-draw-the-same-references-and-flips/README.md) | Every DataLoader worker draws the same references and flips (one shared seed, no `worker_init_fn`) | 1 hour | Done |

### Group 3: the Stage 2 paths run

| Ticket | What | Estimate | Status |
|---|---|---|---|
| [BUG-11](tickets/BUG-11-stage-2-crashes-on-its-final-save/README.md) | Stage 2 training crashes on its final save | 1 hour | Done |
| [BUG-12](tickets/BUG-12-stage-2-never-finds-source-indices/README.md) | Stage 2 never finds `source_indices.npy`, so chunks can span cuts | 1 hour | Done; the related bug between videos is BUG-20 |
| [BUG-13](tickets/BUG-13-there-is-no-working-audio-to-video-path/README.md) | There is no working audio-to-video path | 1 day | Done; the run with trained checkpoints waits for Stage 2's retraining |
| [BUG-16](tickets/BUG-16-stage-2-audio-comes-from-the-wrong-time-when-frames-are-skipped/README.md) | Stage 2's audio comes from the wrong time when frames are skipped (50 and 60 fps sources) | Half a day | Done |
| [BUG-17](tickets/BUG-17-the-frame-rate-is-neither-normalised-nor-tracked-per-video/README.md) | The frame rate is neither normalised nor tracked per video (29.97 fps stays ~30; mixed rates lose audio) | 1 day | Done |
| [BUG-20](tickets/BUG-20-the-videos-of-a-character-run-into-each-other/README.md) | The videos of a character run into each other: chunks, Stage 2 sequences and Stage 1 segments can span two videos, and nothing records which frames are whose | Half a day | Done (Oliver: fix it now, 2026-12-07) |

### Group 5: Stage 1.5 and Stage 2 on today's Stage 1

Found by the audits of 2026-12-12, before Stage 1.5's rehearsal and Stage 2's first training on this dataset. Neither stage has run since Stage 1 gained a fixed hole, EMA checkpoints and stable-point crops.

| Ticket | What | Estimate | Status |
|---|---|---|---|
| [BUG-21](tickets/BUG-21-lipschange-cannot-train-on-today-s-stage-1/README.md) | LipsChange cannot train on today's Stage 1 (landmark-mask latents), takes the wrong lips encoder, keeps a quarter of its pairs unchanged, and validates on neighbouring frames with fresh draws | Half a day | Done (2026-12-13): rehearsed on Union hole #1, EMA 29; it fixes the lips' colour but moves the mouth less (181st of 417 against its base's 43rd) |
| [BUG-22](tickets/BUG-22-nothing-ties-an-editor-to-its-lips-encoder/README.md) | Nothing ties an editor, its lips encoder and a Stage 2 model together, nor records the character's alignment | Half a day | Done (2026-12-13): editors, encoders and Stage 2 tied; the alignment checked as part of the crop every checkpoint records (EX-29's code) |
| [BUG-23](tickets/BUG-23-stage-2-sees-more-history-at-inference-than-in-training/README.md) | Stage 2 sees up to 253 frames of history at inference, 50 in training; the taps beyond are untrained | Half a day | Done (2026-12-13): the first Stage 2 model scored audio-driven, windowed; it syncs as well as cross-driven real codes but closes the mouth a quarter as often |
| [BUG-24](tickets/BUG-24-stage-2-s-splits-ignore-stage-1-s-and-its-validation-follows-noise/README.md) | Stage 2's splits ignore Stage 1's held-out segments, and its validation draws new noise each pass | Half a day | Done |

### Group 4: hygiene

| Ticket | What | Estimate | Status |
|---|---|---|---|
| [BUG-14](tickets/BUG-14-silent-fallbacks-against-agents-md/README.md) | Silent fallbacks against AGENTS.md's fail-fast rule | Half a day | Open |
| [BUG-15](tickets/BUG-15-stale-tests-and-inaccurate-docs/README.md) | Stale tests and inaccurate docs | Half a day | Open |
| [BUG-18](tickets/BUG-18-training-with-torch-compile-fails/README.md) | Stage 1 training with `torch.compile` fails (CUDA Graphs outputs overwritten); the H100, 4090 and 5090 configs turn it on | Half a day | Open |

## Not tickets here

- **BUG-05, the cross-reconstruction perceptual loss over the whole image**, is deliberate ([D3](../research/DECISIONS.md#d3-the-whole-image-perceptual-term-in-cross-reconstruction-is-deliberate-and-undecided)): it is now the incumbent in [EX-19](../experiments/tickets/EX-19-a-seamless-face-without-a-muted-mouth/README.md).

From AUDIT §5, deliberately left out:
- **No paste-back; the alignment transforms are not saved** (§5 item 18). Never built, not broken: [EX-07](../experiments/tickets/EX-07-compositing-where-the-seam-sits/README.md).
- **Decoding clamps to [0, 1]** (item 17) and **z_t enters Stage 2 by zero-padding** (item 19): design oddities with no shown effect.
- **Unpinned requirements** (item 20): [SU-01](../setup/tickets/SU-01-a-fresh-checkout-runs-its-tests/README.md).
