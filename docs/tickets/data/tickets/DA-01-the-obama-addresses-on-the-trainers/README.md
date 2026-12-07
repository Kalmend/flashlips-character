# DA-01: The Obama addresses and the benchmark clip on the trainers

| | |
|---|---|
| **Type** | Data |
| **Depends on** | [DP-01](../../../deployment/tickets/DP-01-an-ec2-host-as-a-second-training-target/README.md) (a command to run a long job on a host, and fetch) |
| **Related** | [DATASET.md](../../../research/DATASET.md) §1, §2, §3.1 and §4.1; [EX-02](../../../experiments/tickets/EX-02-the-baseline-the-current-code-on-the-new-dataset/README.md); [BUG-17](../../../bugs/tickets/BUG-17-the-frame-rate-is-neither-normalised-nor-tracked-per-video/README.md) |
| **Baseline** | `main` @ `ef8f068` |
| **Estimate** | 1 day, plus download and preprocessing time on the host |
| **Status** | Done (2026-12-07): the data, the split and the clip's source are done. After [SU-02](../../../setup/tickets/SU-02-preprocessing-runs-on-the-trainers/README.md) (`dev` @ `f31f6a9`), both parts of the clip are prepared on Trainer-1 and pass the pipeline's validation; see What was done |

## Motivation

The baseline (EX-02) and every experiment after it need footage of one character, with a held-out part that matches a published bar. RS-04 picked about 300 Obama weekly addresses (about 17 h, 1080p, 29.97 fps) for training and the last 728 frames of the AD-NeRF `Obama` clip for testing. About 58 GB is too much to move through the laptop. The White House archive serves the MP4s over plain HTTPS, so the host downloads them itself.

**Example.** An agent running EX-02 on Trainer-1 finds `data/obama/` ready:
- the addresses re-encoded to constant 25 fps;
- the benchmark clip cut into its train and test parts;
- the address the clip came from left out;
- a manifest recording where each file came from.

## What changes

1. **A download script, kept in the repo.**
   - It downloads the HD MP4s of the addresses in RS-04's list from `obamawhitehouse.archives.gov`, or from YouTube by ID where the archive lacks one.
   - It is resumable and skips files already present.
   - Each file is checked by size and by `ffprobe`.
   - It writes a manifest: URL, date, size, resolution, fps, duration.
2. **Run on a trainer as a background job** (DP-01's `ec2 job`), into `EC2_REMOTE_ROOT/data/obama/raw/`.
3. **Re-encode to constant 25 fps** with `ffmpeg` on the host, keeping the audio. The pipeline drops frames but never resamples, so a 29.97 fps source would stay at ~30 ([BUG-17](../../../bugs/tickets/BUG-17-the-frame-rate-is-neither-normalised-nor-tracked-per-video/README.md)).
4. **The benchmark clip.**
   - `Obama.mp4` from the AD-NeRF repo.
   - Frames 0–7,271 become one file (train) and 7,272–7,999 another (test), cut before `prepare_character`.
   - Find which address the clip comes from (for example by matching its transcript to the archive's), and exclude that address from training (DATASET.md §6, an open gap).
5. **Hold out 20% of whole addresses** for the use-case run, with a fixed seed and the list in the manifest.
6. **Prepare the characters:** run `prepare_character`, `extract_blendshapes` and `precompute_latents` on the host. Use the protocol split first: the clip's train part, plus the addresses if EX-02 decides so.
7. **Copy the test clip and a few sample frames to the local machine** for inference and checks.

## Out of scope

- May, MEAD and DYNAMITE (the runner-up and additions in DATASET.md). Any public use of the footage.

## Done when

- [x] The raw addresses, their manifest and the 25 fps copies are on one trainer, and the download can be repeated on the other.
- [x] The clip's train and test files exist; the address it came from is identified and excluded, or recorded as not found.
- [x] A prepared character from the clip's train part passes the pipeline's own validation.
- [x] The host is left idle with no job running; the watchdog stops it after a day.

## What was done

On Trainer-1, 2026-12-07, from `main` @ `ef8f068` plus uncommitted work (the `ec2 job` snapshots). `scripts/preprocessing/` was unchanged from `ef8f068`. The clip's second preparation ran from `dev` @ `f31f6a9`, after SU-02.

**The script.** `scripts/tools/obama_dataset.py` has seven subcommands, each resumable: `index`, `download`, `encode`, `clip`, `transcribe`, `match` and `split`. It writes everything under `--root` (on a host, `EC2_REMOTE_ROOT/data/obama`) and keeps the provenance in `manifest.json`. Each job owns its top-level keys, so jobs can run at the same time. The unit tests are in `scripts/tests/test_obama_dataset.py` (32 tests, HTTP faked). To repeat everything on another host, after `ec2 setup`:

```bash
# From Git Bash (single quotes keep $ for the host). Tools go under EC2_REMOTE_ROOT/tools; nothing is
# installed system-wide.
E="python -m scripts.deployment.ec2"
$E exec trainer-2 -- 'set -e; mkdir -p tools/ffmpeg-dl && cd tools/ffmpeg-dl && B=https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest && curl -sSfLO $B/ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz && curl -sSfLO $B/checksums.sha256 && sha256sum -c --ignore-missing checksums.sha256 && tar xf ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz && mv ffmpeg-n8.1-latest-linux64-gpl-8.1 ../ffmpeg && cd .. && rm -rf ffmpeg-dl'
$E exec trainer-2 -- 'set -e; mkdir -p tools/yt-dlp && cd tools/yt-dlp && B=https://github.com/yt-dlp/yt-dlp/releases/latest/download && curl -sSfLO $B/yt-dlp_linux && curl -sSfLO $B/SHA2-256SUMS && sha256sum -c --ignore-missing SHA2-256SUMS && chmod +x yt-dlp_linux'
# Index, download (about 4 min), cut the clip, re-encode (about 80 min on 40 threads).
$E job trainer-2 --name obama-get -- bash -c 'set -euo pipefail; export HOME={root}/cache/home XDG_CACHE_HOME={root}/cache/xdg TMPDIR={root}/cache/tmp; mkdir -p $HOME $XDG_CACHE_HOME $TMPDIR; F={root}/tools/ffmpeg/bin; D="{python} -m flash_lips.scripts.tools.obama_dataset"; $D index --root {data}/obama; $D download --root {data}/obama --ffprobe $F/ffprobe --ffmpeg $F/ffmpeg --ytdlp {root}/tools/yt-dlp/yt-dlp_linux --workers 8; $D clip --root {data}/obama --ffmpeg $F/ffmpeg --ffprobe $F/ffprobe; $D encode --root {data}/obama --ffmpeg $F/ffmpeg --ffprobe $F/ffprobe --workers 10 --threads 4 --preset veryfast --crf 18'
# The clip's source (GPU for Whisper), then the split.
$E job trainer-2 --name obama-source --gpu auto -- bash -c 'set -euo pipefail; export HOME={root}/cache/home XDG_CACHE_HOME={root}/cache/xdg TMPDIR={root}/cache/tmp; F={root}/tools/ffmpeg/bin; D="{python} -m flash_lips.scripts.tools.obama_dataset"; $D transcribe --input {data}/obama/benchmark/raw/Obama.mp4 --out {data}/obama/benchmark/transcript.json --ffmpeg $F/ffmpeg; $D match --root {data}/obama --transcript {data}/obama/benchmark/transcript.json --candidate-page https://obamawhitehouse.archives.gov/the-press-office/remarks-president-nation-bp-oil-spill --source-mp4 https://obamawhitehouse.archives.gov/videos/2010/June/061510_OvalOfficeAddress_720p.mp4 --ffmpeg $F/ffmpeg; $D split --root {data}/obama --fraction 0.2 --seed 0'
```

**The archive.** The listing (`/briefing-room/weekly-address`, then `index__q_page=N.html`) has 44 pages and links 405 address pages. Two of them answer 404. Each page links its MP4 (`/videos/<year>/<Month>/<MMDDYY or YYYYMMDD>_..._HD.mp4`, or `/WeeklyAddress/2009/...` for early 2009), embeds its YouTube video and carries the transcript. 388 pages have an MP4.

**Downloaded** to `data/obama/raw/<id>.mp4`: 387 of 388, 57.6 GB, 25.3 h, from 2009-01-24 to 2017-01-14. `120713_WeeklyAddress` answers 404. The download took 213 s with 8 parallel streams, about 270 MB/s. Every file was checked against its Content-Length and probed with ffprobe.
- 220 files are 1080p and 167 are 720p.
- Most run at 29.97 fps. 44 are at 30 fps, and one each at 23.976, 59.94 and 24 fps.
- 287 are in Suwajanakorn et al.'s list. Nine listed IDs have no archive MP4. YouTube refused the first five from the host ("Sign in to confirm you're not a bot"). The other four were not tried; all nine are listed in the manifest (`youtube_fallback`, `youtube_not_tried`).
- That is about 50% more footage than the paper's 17 h, because the archive also has the 2016 addresses.

**25 fps copies** are in `data/obama/25fps/<id>.mp4`. Settings: the ffmpeg `fps=25` filter, libx264 `veryfast` at CRF 18, audio stream copied. All 387 passed their checks: 40 GB, 2,274,826 frames, 25.3 h. The encode took 88 min (5,286 s) on 10 parallel ffmpeg processes × 4 threads, 55 min of which shared the 48 vCPUs with the clip's face extraction. A first attempt at preset `fast` ran about half as fast and was stopped after 6 min. Each copy is checked: `r_frame_rate` and `avg_frame_rate` are 25/1, video and audio start within one frame of each other, the frame count matches the duration, and both durations are within 0.1 s of the source's.

**The benchmark clip.** `Obama.mp4` has 8,000 frames, 450×450, 25 fps, 320 s. It was cut into:
- `data/obama/benchmark/25fps/Obama_train.mp4`: frames 0–7,271, 0–290.88 s.
- `data/obama/benchmark/25fps/Obama_test.mp4`: frames 7,272–7,999, 290.88–320.00 s.

The video is lossless H.264 (qp 0), so the decoded frames are MD5-identical to the source's. The audio is cut at 290.88 s and re-encoded to AAC. The source's own audio is 43 ms shorter than its video.

**Where the clip comes from: not a weekly address.** It is the Oval Office address on the BP oil spill, 2010-06-15 ("Remarks by the President to the Nation on the BP Oil Spill").
- Whisper large-v3-turbo transcribed the clip in 29 s on a T4: 849 words, starting at "Tonight I want to speak with you about the battle we're waging against an oil spill...".
- Of the transcript's word 4-grams, 97.5% occur in the archive's transcript of that speech. The best weekly address covers 2.1% (2010-06-05, also on the spill).
- The clip's audio aligns with the archive video `/videos/2010/June/061510_OvalOfficeAddress_720p.mp4` (1,019.8 s) at an offset of 25.883 s. The envelope correlation is 0.9999 and the waveform correlation 0.983, over all 320 s.
- A frame shows the same scene (`source_check/` in the fetched samples).

Confidence is very high. No weekly address contains these frames, so none is excluded. The speech is not in the address pool. Recorded under `benchmark_source` in the manifest.

**Split** (`split` in the manifest): seed 0, 20% of whole addresses with a verified 25 fps copy. 310 addresses (20.1 h) for training and 77 (5.2 h) held out. None is excluded, because the clip comes from no weekly address.

**First preparation of the clip** (jobs `obama-bench-prepare` and `obama-bench-prepare-2`, snapshots `28548d3132fa` and `92e8799697fd` on `ef8f068`, characters `obama_bench_train` and `obama_bench_test` in `data/characters/`). Neither character passed `prepare_character --validate-only`; the host environment broke two steps, and SU-02 fixed them:

| Step | train | test | Note |
|---|---|---|---|
| Face extraction | 7,104 of 7,272 frames (168 without a face; 82 gaps, the longest 12 frames) | 706 of 728 | InsightFace ran on the **CPU**, 2.2 frames/s (55 min for the train part). onnxruntime-gpu 1.32.0 (`requirements.txt:26`, `>=1.15.0`) needs `libcublasLt.so.13`; the venv has CUDA 12 |
| Stage 1 splits, reference pool | 6,039 / 710 / 355; 200 references | made | |
| Audio (mel and waveform) | **failed** | **failed** | `Error opening '.../Obama_train.mp4': Format not recognised` at `audio_features.py:169` (`librosa.load` on the video) and `character_data_pipeline.py:538`. librosa 1.0.1 (`requirements.txt:21`, `>=0.10.0`) has no audioread fallback, so it cannot read MP4 at all. The pipeline logs the error and goes on (`character_data_pipeline.py:464-466`); validation then reports "Mel spectrograms not found" and 0 Stage 2 sequences |
| `extract_blendshapes` | **failed** | **failed** | MediaPipe 1.3.0 needs `libGLESv2.so.2` (Ubuntu package `libgles2`), which the host lacks; `extract_blendshapes.py:139-147` catches it and reports "requires mediapipe >= 0.10" instead |
| `precompute_latents` | 7,104 latents, 111 MB, 13 min | 706, 11 MB | |

**The clip, prepared again** (jobs `su02-bench-train` and `su02-bench-test`, snapshot `f31f6a9a9c8b`, which is `dev` @ `f31f6a9` unchanged). Each job deleted its character and ran `prepare_character`, `extract_blendshapes`, `precompute_latents` and `prepare_character --validate-only`, on one T4 each, at the same time. Both characters pass validation:

| Step | train (`obama_bench_train`) | test (`obama_bench_test`) |
|---|---|---|
| Face extraction, on the GPU | 7,104 of 7,272 frames in 3 min 51 s, 31.3 frames/s; 168 without a face, 82 gaps, as in the first run | 706 of 728 in 28 s; 8 gaps |
| Mean detection confidence | 0.852 | 0.846 |
| Audio | mel (7,104, 80), waveform (7,104, 640) at 16 kHz | (706, 80), (706, 640) |
| Stage 1 splits, reference pool | 6,039 / 710 / 355; 200 references | 601 / 70 / 35; 200 |
| Stage 2 | 75.4% of frames have speech; 49 sequences of 50+ frames, split 43 / 4 / 2 | 71.0% speech; 4 sequences, 2 / 1 / 1 |
| `extract_blendshapes` | 7,104 of 7,104 faces (100%), 92 s | 706 of 706 |
| `precompute_latents` | 7,104 latents, 111 MB, 12 min | 706, 11 MB, 1 min 13 s |
| `--validate-only` | PASSED | PASSED |

Validation warns that each part has 0 Stage 2 training chunks. It counts continuous runs within the Stage 1 train frames, and that split is random per frame ([BUG-07](../../../bugs/tickets/BUG-07-validation-is-neither-fixed-nor-held-out/README.md)); it passes anyway ([BUG-14](../../../bugs/tickets/BUG-14-silent-fallbacks-against-agents-md/README.md) item 8). The Stage 1 split and the reference pool will change with BUG-07 and BUG-09; those steps are to be run again then, not the rest.

Model files are kept under `EC2_REMOTE_ROOT`: `data/models/face_landmarker.task`, InsightFace `buffalo_l` in `cache/home/.insightface`, the SDXL VAE and Whisper in `cache/huggingface`. The raw and 25 fps files are kept.

**Local copies** (gitignored) in `output/ec2/trainer-1/obama-samples/output/`: `clip/Obama_train.mp4` and `clip/Obama_test.mp4`, 8 train and 4 test face crops in `crops/`, the transcript and `source_check/`. The final manifest is `output/ec2/trainer-1/obama-split/output/manifest.json`, and every job's log is in `output/ec2/trainer-1/obama-*/`. The second preparation's logs, sample crops and `metadata.json` are in `output/ec2/trainer-1/su02-bench-{train,test}/`.

**Writes outside `EC2_REMOTE_ROOT`.** Any job that imports `flash_lips.scripts.data` imports torch, which leaves a temp dir in `/tmp`; InsightFace writes to `~/.insightface`, and matplotlib and fontconfig to `~/.cache` and `~/.config`. The first jobs set `HOME`, `XDG_CACHE_HOME`, `TMPDIR` and `MPLCONFIGDIR` under `cache/` themselves; since SU-02 the launcher sets them for every run. Two things written outside before that was in place were removed: one `/tmp/tmp*` dir from the first encode job, and `~/.cache/{matplotlib,fontconfig}` plus `~/.config/matplotlib` from an `ec2 exec` that imported mediapipe. The second preparation's jobs wrote nothing outside the root (checked against a marker file made when each started).

**The host** was left running with no job active (policy of 2026-12-07: the idle watchdog stops it after 24 h).
