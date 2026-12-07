# DP-03: A better GPU for the money: benchmark the L40S and RTX PRO 6000 on Trainer-2

| | |
|---|---|
| **Type** | Performance (hardware choice) |
| **Depends on** | [DP-02](../DP-02-training-throughput-on-the-t4-hosts/README.md) (its profiling script and T4 numbers, processed first) |
| **Related** | [EX-20](../../../experiments/tickets/EX-20-an-fp16-vae/README.md) (the VAE's precision) |
| **Baseline** | `main` @ `ef8f068` plus DP-01 and DP-02 |
| **Estimate** | Half a day, and a few dollars of instance time |
| **Status** | Approved by Oliver (2026-12-07), to start after DP-02's results are processed. Needs one AWS login from him |

## Motivation

On a T4, 67% of a Stage 1 step is the SDXL VAE decoder running in fp32 (DP-02). The T4 is a Turing card with no tensor-core path for fp32. Ampere and newer GPUs run fp32 convolutions on tensor cores through TF32, which PyTorch's cuDNN enables by default. They also support bf16, whose range does not overflow where fp16 does in the SDXL VAE. So the step that is slowest on a T4 should gain the most on a newer card. Third-party trackers list these us-east-1 on-demand prices:

| Instance | GPU | Price/h |
|---|---|---|
| g4dn.12xlarge (current) | 4× T4 16 GB | ~$3.91 |
| g6e.xlarge | 1× L40S 48 GB | ~$1.86 |
| g7e.2xlarge | 1× RTX PRO 6000 Blackwell 96 GB | ~$3.36 |

Check them in the console before deciding.

**Example.** If one L40S trains faster than the whole 4× T4 host, a 50-epoch Stage 1 run costs a fraction of its ~$80 on the T4 host. It also needs no multi-GPU code, and 48 GB fit batch 24 as in the original runs.

## What changes

1. With Trainer-2 stopped, change its instance type to g6e.xlarge (`modify_instance_attribute`). The disk, setup and data stay. Its driver, 580 with open kernel modules, supports Ada and Blackwell. Add the command to `ec2` (e.g. `ec2 set-type <host> <type>`, refused unless the host is stopped).
2. Start it and run `ec2 setup`, then DP-02's profiling script with the same character and settings:
   - samples/s, at batch 4 and at the largest batch that fits;
   - the time breakdown;
   - data-loader wait (a 4-vCPU size may starve the loader; if it does, try the 2xlarge).
3. The same on g7e.2xlarge.
4. Pick the type with the lowest cost per 50-epoch run. Keep it on Trainer-2, or switch back to g4dn.12xlarge.
5. **Set the training config for the chosen type** (Oliver, 2026-12-07): a config like `t4.yaml` with the per-GPU batch, accumulation and effective batch, following DP-02's recommendation (accumulation 1 under DDP). The learning rate for that effective batch is checked in [EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md) step 2.

## Out of scope

- Launching new instances; spot instances (resume is broken: [BUG-10](../../../bugs/tickets/BUG-10-resume-restarts-the-learning-rate-schedule/README.md)); providers other than AWS.
- Changing numerics. bf16 for the VAE belongs to [EX-20](../../../experiments/tickets/EX-20-an-fp16-vae/README.md).

## Done when

- [ ] A table of samples/s, $/h and cost per 50-epoch run for the T4 host, g6e and g7e is recorded here.
- [ ] Trainer-2's type is chosen and recorded, along with the quota it uses.
- [ ] A training config for that type is committed.
