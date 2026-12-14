# Data

| | |
|---|---|
| **Baseline** | `main` @ `ef8f068` |
| **Status** | Done (2026-12-07): the addresses, the 25 fps copies, the clip and the split are on Trainer-1, and both parts of the clip are prepared and pass validation (after [SU-02](../setup/tickets/SU-02-preprocessing-runs-on-the-trainers/README.md)) |
| **Source** | [DATASET.md](../research/DATASET.md) (RS-04) |
| **Owner** | Oliver |

The footage the experiments train and measure on. The earlier footage is lost. RS-04 picked the Obama weekly addresses for training, measured on the AD-NeRF `Obama` clip, which has published numbers for Wav2Lip and RAD-NeRF. The data lives on the trainers' disks, which keep it while a host is stopped. Only the test clips and small samples come to the local machine.

**Licence.** The addresses are US government works and not copyrighted, but they show a political figure. They are for research only: no public demo, and no product.

## Tickets

| Ticket | What | Depends on | Estimate | Status |
|---|---|---|---|---|
| [DA-01](tickets/DA-01-the-obama-addresses-on-the-trainers/README.md) | The Obama addresses and the benchmark clip on the trainers, at 25 fps, split, prepared | DP-01, [SU-02](../setup/tickets/SU-02-preprocessing-runs-on-the-trainers/README.md) | 1 day | Done (2026-12-07): data, split and the clip's source; both parts of the clip prepared and validated on Trainer-1 |
| [DA-02](tickets/DA-02-each-videos-audio-video-offset/README.md) | Each video's audio-video offset, measured with SyncNet in preprocessing and applied to every frame's audio, the Stage 2 data and the harness | EX-01, [BUG-20](../bugs/tickets/BUG-20-the-videos-of-a-character-run-into-each-other/README.md) | 1 day | Done in code (2026-12-07); the audio redo of both parts of the clip on the host is open |
| [DA-03](tickets/DA-03-a-selection-clip-apart-from-the-reported-one/README.md) | A selection clip apart from the reported one: a minute of the same Oval Office address, after the benchmark clip, to pick checkpoints on | DA-01, DA-02, EX-01 | Half a day | In progress (2026-12-14): the rule is EX-23's, as set on 2026-12-09. A second version adds the lips' sharpness (cross-driven) and the seam's colour to appearance, 1/28 of the final score each, the seam tied within measurement noise (Oliver, 2026-12-14): coded and tested; its tie thresholds wait on the matrix and the between-process measurement on the framing Oliver picks (EX-29). The leaderboard's pick is Rectangle hole, EMA epoch 39, of 467 checkpoints |
| [DA-04](tickets/DA-04-held-out-addresses-as-test-clips/README.md) | Held-out addresses as test clips: two or three of the 77, screened for one shot and a frontal face, cut, prepared and scored cross-driven beside `obama_bench_test`; nothing trains or is picked on them | DA-01, DA-02, DA-03, EX-23 | A day, and about 7 GPU-hours per clip for its floors | In progress (2026-12-13): three addresses from 2010, 2013 and 2016 cut, prepared, given their floors and scored with eight checkpoints. They do not confirm the benchmark clips' top: Rectangle hole is last on the 2016 clip, where it repaints the lower face pale with almost no mouth, and colour and sync fall on every clip. Scoring with the clip's own references changes nothing (within 0.03), so the look comes from the weights. Step 8 waits for Oliver Step 8 decided (Oliver, 2026-12-13): every model reported on the training session's clips, the other days' clips and both together, from EX-29's rescoring |
