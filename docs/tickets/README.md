# flashlips-character tickets

Work to bring flash-lips back: a real-time lip-sync editor for one fixed character, built on FlashLips (Zinonos et al., arXiv:2512.20033). Development stopped in June 2026 with two unsolved problems: the output **loses expressiveness** (the mouth moves less than the speech asks for), and the generated region **does not match the colour** of the surrounding face. Nobody knows yet whether these are bugs or a flaw of the design.

Every piece of work has a ticket, and every ticket opens with a **Motivation** section: why we're doing it, with a concrete example.

## Epics

| Item | What |
|---|---|
| [research](research/README.md) (epic) | What changed since June 2026: the paper's revisions, other open-source real-time lip-sync work, and a fresh audit of this code against the two symptoms. Its output decides whether we fix this design, change it, or replace it |
| [bugs](bugs/README.md) | Code that does not do what its own comments, README or config say, found by the audit and the dataset research. **First** (decision D2): several can cause the two symptoms on their own, and none needs the dataset. 18 open, in four groups |
| [experiments](experiments/README.md) | The ideas the research suggested trying, one ticket each, grouped by category: measurement and baselines, colour seam, lips representation and expressiveness, audio (Stage 2), training recipe, temporal stability, and the seam against expressiveness trade-off (EX-19). All proposed; EX-01 (the harness) and EX-02 (the baseline) come first |
| [data](data/README.md) | The footage to train and measure on: the Obama weekly addresses and the AD-NeRF `Obama` benchmark clip (RS-04), downloaded onto the trainers. DA-01 in progress: 387 addresses at 25 fps, the clip cut and its source found (the 2010 Oval Office address on the BP oil spill), the split made; preparing the clip waits for SU-02 |
| [setup](setup/README.md) | A fresh checkout installs and runs its tests, and preprocessing runs on the trainers. SU-01 in progress: the venv works and the suite passes; pinning the versions is left. SU-02 proposed: audio from MP4, MediaPipe's GL library, InsightFace on the GPU |
| [deployment](deployment/README.md) | Where training runs: RunPod, and two AWS EC2 hosts (Trainer-1, Trainer-2), which stay up between jobs and stop after a day idle. DP-01 in progress: deployment, monitoring and download. DP-02 done: 3.5× on four T4s with DDP. DP-03 done: both trainers move to one L40S each (g6e.2xlarge), about $25 per 50-epoch run |

## Conventions

- A ticket is a folder, `<epic>/tickets/<ID>-<slug>/`, with the ticket in its `README.md` and anything that belongs to it (a visual, logs, small results) next to it. It opens with a header table (`Type`, `Depends on`, `Related`, `Baseline`, `Estimate`, `Status`), then **Motivation**, then what changes or what is asked, **Out of scope**, and **Done when**. When the work is done, add **What was done** (or **What was found**) at the end.
- Oliver's decisions are in [research/DECISIONS.md](research/DECISIONS.md) and win over the research documents. D1: a deliberate deviation from the paper is not a defect until an experiment shows it is worse. D2: bugs before architectural experiments.
- A research ticket's output is a document in its epic's folder (for example `research/PAPER.md`). The document marks each claim **V** (verified: read or run, with a reference), **I** (inferred from verified facts, not tested) or **?** (not found or not measured).
- Comments in code describe what the code is, never its history ([AGENTS.md](../../AGENTS.md)). History goes in tickets and commit messages.
