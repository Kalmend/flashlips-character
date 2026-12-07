# BUG-18: Stage 1 training with `torch.compile` fails

| | |
|---|---|
| **Type** | Bug |
| **Found in** | [DP-01](../../../deployment/tickets/DP-01-an-ec2-host-as-a-second-training-target/README.md)'s smoke runs on Trainer-1 (T4, torch 2.9.1+cu126). Reported by the deployment agent; not yet reproduced by the main session |
| **Affects** | The configs that turn compile on: `rtx_4090.yaml`, `rtx_5090.yaml`, `h100_sxm.yaml`. `t4.yaml` and `base.yaml` keep it off. Speed only: results do not change |
| **Depends on** | |
| **Related** | [EX-17](../../../experiments/tickets/EX-17-train-as-long-as-the-paper/README.md) (a long run needs the speed) |
| **Estimate** | Half a day |
| **Status** | Open |

## Motivation

With `performance.compile=true`, Stage 1 training stops with PyTorch's CUDA Graphs error: a tensor output of a captured graph was overwritten by a later replay. `_compile` (`stage1_trainer.py:20-32`) uses `mode='reduce-overhead'`, or `backend='cudagraphs'` without Triton, and both replay CUDA graphs. A graph's outputs live in memory the next replay reuses. If a step calls a compiled module twice before backward, or keeps its output past the next call, that output is overwritten. Calls that would do this:
- the cross and alternating strategies' second pass;
- validation;
- logging that holds a tensor across steps. I

**Example.** The RunPod H100 config (`h100_sxm.yaml`) turns compile on. A run started with it would crash in its first steps, or (if the crash depends on the strategy) only on cross samples. The speed the config promises is not there.

## What changes

1. Reproduce on a CUDA machine, recording the strategy and the call that fails.
2. Mark each training step's start (`torch.compiler.cudagraph_mark_step_begin()`). Or clone the outputs that outlive a call. Or compile without CUDA graphs (`mode='max-autotune-no-cudagraphs'` or the default mode) where Triton exists. Choose by measured speed.

## Tests

- A short Stage 1 run with compile on, for each strategy (self, cross, alternating), on a CUDA machine (marked to skip without CUDA).

## Done when

- [ ] Compile runs for every strategy, and its speed against compile off is recorded here.
