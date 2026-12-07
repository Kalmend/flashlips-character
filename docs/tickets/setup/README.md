# Setup

A fresh checkout of this repo installs, imports and runs its tests on Windows, on a RunPod pod and on the EC2 trainers, and its preprocessing runs there.

## Tickets

| Ticket | What | Status |
|---|---|---|
| [SU-01](tickets/SU-01-a-fresh-checkout-runs-its-tests/README.md) | A fresh checkout installs and runs its tests | In progress |
| [SU-02](tickets/SU-02-preprocessing-runs-on-the-trainers/README.md) | Preprocessing runs on the trainers: audio from MP4, MediaPipe's GL library, InsightFace on the GPU, jobs inside the root | Done (2026-12-07): the benchmark clip passes validation on Trainer-1; faces on the GPU at about 30 frames/s |
