# flashlips-character tickets

Work to bring flash-lips back: a real-time lip-sync editor for one fixed character, built on FlashLips (Zinonos et al., arXiv:2512.20033). Development stopped in June 2026 with two unsolved problems: the output **loses expressiveness** (the mouth moves less than the speech asks for), and the generated region **does not match the colour** of the surrounding face. Nobody knows yet whether these are bugs or a flaw of the design.

Every piece of work has a ticket, and every ticket opens with a **Motivation** section: why we're doing it, with a concrete example.

**Where things stand**, every trained model and what comes next: [OVERVIEW.md](OVERVIEW.md).

**Every design choice**, what lost to it and what is still open: [RECIPE.md](RECIPE.md).

## Epics

| Item | What |
|---|---|
| [research](research/README.md) (epic) | What changed since June 2026: the paper's revisions, other open-source real-time lip-sync work, and a fresh audit of this code against the two symptoms. Its output decides whether we fix this design, change it, or replace it. Done: RS-01 to RS-05 |
| [bugs](bugs/README.md) | Code that does not do what its own comments, README or config say, found by the audit and the dataset research. **First** (decision D2): several can cause the two symptoms on their own, and none needs the dataset. 19 tickets in four groups: groups 1 to 3 (16 tickets) done; group 4 (hygiene: BUG-14, BUG-15, BUG-18) open |
| [experiments](experiments/README.md) | The ideas the research suggested trying, one ticket each, grouped by category: measurement and baselines, colour seam, lips representation and expressiveness, audio (Stage 2), training recipe, temporal stability, and the seam against expressiveness trade-off (EX-19). EX-21 (the metrics checked) and EX-22 (the fixed mask, the default) done; EX-01, EX-02, EX-09 and EX-23 in progress; EX-18's seed 42 done; EX-19 running; EX-20 agreed; the rest proposed |
| [data](data/README.md) | The footage to train and measure on: the Obama weekly addresses and the AD-NeRF `Obama` benchmark clip (RS-04), downloaded onto the trainers. DA-01 done: 387 addresses at 25 fps, the split, and both parts of the clip prepared and validated. DA-02 done in code: each video's audio-video offset. DA-03 in progress: a selection clip, `obama_bench_select`, to pick checkpoints on; EX-22's pick is made, EX-18's and EX-19's arms are being scored |
| [setup](setup/README.md) | A fresh checkout installs and runs its tests, and preprocessing runs on the trainers. SU-01 in progress: the venv works and the suite passes; pinning the versions is left. SU-02 done: the benchmark clip passes validation on Trainer-1; faces on the GPU at about 30 frames/s |
| [deployment](deployment/README.md) | Where training runs: RunPod, and three AWS EC2 hosts, which stay up between jobs and stop after a day idle: Trainer-1 and Trainer-2 with one L40S each (g6e.2xlarge, DP-03), and Trainer-3 with four GPUs since 2026-12-10 (EX-19's variant 2). DP-01 in progress: deployment, monitoring and download. DP-02 done: 3.5× on four T4s with DDP. DP-03 done: one L40S per trainer, about $25 per 50-epoch run |

## Conventions

- A ticket is a folder, `<epic>/tickets/<ID>-<slug>/`, with the ticket in its `README.md` and anything that belongs to it (a visual, logs, small results) next to it. It opens with a header table (`Type`, `Depends on`, `Related`, `Baseline`, `Estimate`, `Status`), then **Motivation**, then what changes or what is asked, **Out of scope**, and **Done when**. When the work is done, add **What was done** (or **What was found**) at the end.
- Oliver's decisions are in [research/DECISIONS.md](research/DECISIONS.md) and win over the research documents. D1: a deliberate deviation from the paper is not a defect until an experiment shows it is worse. D2: bugs before architectural experiments.
- A research ticket's output is a document in its epic's folder (for example `research/PAPER.md`). The document marks each claim **V** (verified: read or run, with a reference), **I** (inferred from verified facts, not tested) or **?** (not found or not measured).
- Comments in code describe what the code is, never its history ([AGENTS.md](../../AGENTS.md)). History goes in tickets and commit messages.
