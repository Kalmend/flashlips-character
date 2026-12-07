# Deployment

Where training runs. RunPod works today (`scripts/deployment/`, [runpod.md](../../../runpod.md)). Two AWS EC2 hosts, Trainer-1 and Trainer-2 (g4dn.12xlarge, 4× T4 each), are the main target for the experiments. They may stay up between jobs. An idle watchdog stops a host after a day with nothing running (Oliver, 2026-12-07).

## Tickets

| Ticket | What | Depends on | Status |
|---|---|---|---|
| [DP-01](tickets/DP-01-an-ec2-host-as-a-second-training-target/README.md) | Two EC2 trainers: deployment, monitoring and download for the experiments | | In progress: verified on both hosts; the watchdog's own stop untested; Trainer-2 left running for DP-02 |
| [DP-02](tickets/DP-02-training-throughput-on-the-t4-hosts/README.md) | Training throughput on the T4 hosts: profile (torch.profiler, py-spy), speed up, and train one run across all four GPUs | DP-01 | Done: 3.5× with DDP on four T4s; the step stays GPU-bound, 68% of it in the fp32 VAE decoder (EX-20) |
| [DP-03](tickets/DP-03-a-better-gpu-for-the-money/README.md) | A better GPU for the money: benchmark the L40S (g6e) and RTX PRO 6000 (g7e) by changing Trainer-2's type | DP-02 | Done: one L40S is 2× the 4×T4 host at about a quarter of the cost per run; both trainers become g6e.2xlarge |
