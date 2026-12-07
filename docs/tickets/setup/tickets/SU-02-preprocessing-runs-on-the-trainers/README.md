# SU-02: Preprocessing runs on the trainers

| | |
|---|---|
| **Type** | Task (environment and packaging) |
| **Depends on** | [DP-01](../../../deployment/tickets/DP-01-an-ec2-host-as-a-second-training-target/README.md) |
| **Related** | [DA-01](../../../data/tickets/DA-01-the-obama-addresses-on-the-trainers/README.md) (found these), [SU-01](../SU-01-a-fresh-checkout-runs-its-tests/README.md) (pinning), [BUG-14](../../../bugs/tickets/BUG-14-silent-fallbacks-against-agents-md/README.md) items 4–5 (how the failures are reported) |
| **Estimate** | Half a day |
| **Status** | Approved by Oliver (2026-12-07), with option a for item 2: the GL library unpacked under the root |

## Motivation

DA-01 ran `prepare_character`, `extract_blendshapes` and `precompute_latents` on the benchmark clip on Trainer-1. Neither part of the clip passes the pipeline's own validation. The causes are the environment, not the pipeline's logic:

1. **Audio cannot be read from any MP4.**
   - `audio_features.py:169` and `character_data_pipeline.py:538` call `librosa.load` on the video file.
   - librosa 1.0.1 (`requirements.txt:21` asks only for `>=0.10.0`) has no audioread fallback, so it cannot open MP4.
   - The local venv has the same librosa 1.0.1 and no audioread, so preparing a character from video fails on the laptop too.
2. **Blendshapes fail on the hosts.** MediaPipe 1.3.0 needs `libGLESv2.so.2` (Ubuntu package `libgles2`), and the hosts lack it. `ec2 setup` already swaps OpenCV for its headless build for the same reason (no libGL).
3. **InsightFace runs on the CPU.**
   - onnxruntime-gpu 1.32.0 (`requirements.txt:26` asks only for `>=1.15.0`) is built for CUDA 13 and needs `libcublasLt.so.13`. The venv's torch brings CUDA 12.
   - onnxruntime falls back to the CPU. On Trainer-1 that ran at 2.2 frames/s: 55 min for the clip's 7,272 frames.
   - At that rate the 2.27 M frames of the addresses would take about 12 days.
4. **Jobs write outside `EC2_REMOTE_ROOT`.**
   - The launcher sets only `HF_HOME` and `TORCH_HOME`.
   - torch leaves a temp dir in `/tmp`, InsightFace writes to `~/.insightface`, and matplotlib and fontconfig write to `~/.cache` and `~/.config`.
   - DA-01's jobs set `HOME`, `XDG_CACHE_HOME`, `TMPDIR` and `MPLCONFIGDIR` themselves.

**Example.** An agent running EX-02 on the addresses starts `prepare_character` on Trainer-2. It extracts faces on the CPU for days, writes characters without mel spectrograms, and reports blendshapes as an old MediaPipe.

## What changes

1. **Audio through ffmpeg.** Decode the video's audio track with ffmpeg to 16 kHz mono (as `obama_dataset.py`'s `decode_audio` does), then compute the mel and waveform from that array. Both audio paths then share one decoder, and librosa needs no fallback. Pinning librosa below 1.0 with audioread is the alternative; it ties the repo to an old librosa.
2. **MediaPipe's GL library on the hosts.** Oliver chose a (2026-12-07):
   - **a. Unpack it under the root** (recommended). `apt-get download libgles2` and its dependencies, `dpkg -x` them into `EC2_REMOTE_ROOT/tools/gl`, and add that folder to `LD_LIBRARY_PATH` in the launcher. Nothing is installed system-wide, which keeps DP-01's rule for hosts that are not ours.
   - **b. `sudo apt-get install libgles2`** on both hosts. It is simpler, and it is the first system package this project would add.
3. **onnxruntime-gpu matches the venv's CUDA.** Pin it to the last build for CUDA 12, or install the CUDA 13 cuBLAS and cuDNN wheels into the venv. `prepare_character` raises on a host with a GPU when `CUDAExecutionProvider` cannot load, rather than running on the CPU.
4. **The launcher keeps jobs inside the root.** `flash-lips-launch.sh` sets `HOME`, `XDG_CACHE_HOME`, `TMPDIR` and `MPLCONFIGDIR` under `EC2_REMOTE_ROOT/cache`.
5. **`ec2 setup` checks all three** after installing:
   - MediaPipe's FaceLandmarker loads;
   - InsightFace gets `CUDAExecutionProvider`;
   - audio decodes from a short generated MP4.

## Tests

- A short MP4 generated with ffmpeg in the test (tone plus colour frames) gives mel features and a waveform of the expected lengths.
- With onnxruntime reporting no CUDA provider on a host that has a GPU, `prepare_character` raises.

## Done when

- [ ] `obama_bench_train` and `obama_bench_test` pass `prepare_character --validate-only` on Trainer-1, prepared again from DA-01's files.
- [ ] Face extraction runs on the GPU there; the rate is recorded here.
- [ ] Nothing is written outside `EC2_REMOTE_ROOT` by a pipeline job.
- [ ] DA-01's last box is ticked.
