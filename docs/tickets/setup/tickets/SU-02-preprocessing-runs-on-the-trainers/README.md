# SU-02: Preprocessing runs on the trainers

| | |
|---|---|
| **Type** | Task (environment and packaging) |
| **Depends on** | [DP-01](../../../deployment/tickets/DP-01-an-ec2-host-as-a-second-training-target/README.md) |
| **Related** | [DA-01](../../../data/tickets/DA-01-the-obama-addresses-on-the-trainers/README.md) (found these), [SU-01](../SU-01-a-fresh-checkout-runs-its-tests/README.md) (pinning), [BUG-14](../../../bugs/tickets/BUG-14-silent-fallbacks-against-agents-md/README.md) items 4–5 (how the failures are reported) |
| **Estimate** | Half a day |
| **Status** | Done (2026-12-07), `dev` @ `f31f6a9`: both parts of the benchmark clip pass validation on Trainer-1; face extraction runs on the GPU at about 30 frames/s. Approved by Oliver (2026-12-07), with option a for item 2: the GL library unpacked under the root |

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

- [x] `obama_bench_train` and `obama_bench_test` pass `prepare_character --validate-only` on Trainer-1, prepared again from DA-01's files.
- [x] Face extraction runs on the GPU there; the rate is recorded here.
- [x] Nothing is written outside `EC2_REMOTE_ROOT` by a pipeline job.
- [x] DA-01's last box is ticked.

## What was done

On 2026-12-07. The code is `dev` @ `f31f6a9` ("Preprocessing runs on the trainers"). The runs below used that commit unchanged: snapshot `f31f6a9a9c8b`, pushed from a clean worktree.

**Audio from video.** `audio_features.load_audio(path, sample_rate)` decodes a file's first audio stream with PyAV (`av` 19.0.2). PyAV's wheels bundle FFmpeg's libraries for Windows and Linux, so neither the laptop nor the hosts need a system ffmpeg.
- It averages the channels and resamples with librosa's `soxr_hq`: the same steps as `librosa.load`.
- The mel path (`MelExtractor.extract_from_video` and `extract_from_file`) and the Stage 2 waveform (at `AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE`) both use it.
- PyAV rather than imageio-ffmpeg (a static ffmpeg binary run as a subprocess). Decoding in-process gives the channels separately, so the downmix and the resampler are librosa's own. imageio-ffmpeg ships no ffprobe to read the channel count, and ffmpeg's own resampler would shift the features slightly. PyAV's errors arrive as exceptions carrying FFmpeg's message.
- This ticket's first idea, ffmpeg to 16 kHz as `obama_dataset.py`'s `decode_audio` does, needs a system ffmpeg, which the laptop lacks.
- On WAV files (16 kHz mono, 44.1 kHz stereo, 48 kHz float stereo, 22.05 kHz 24-bit), the samples, mel features and 16 kHz waveform are bit-identical to the librosa path's.
- DA-01's `Obama_train.mp4` decodes on the laptop in 4.0 s: 290.88 s of 48 kHz AAC, giving 7,272 mel frames for 7,272 video frames.

**Fail fast** ([BUG-14](../../../bugs/tickets/BUG-14-silent-fallbacks-against-agents-md/README.md) items 4 and 5).
- A video whose audio cannot be read stops `prepare_character` with the error and what to check.
- `prepare_character` no longer carries on past a video that fails.
- `extract_blendshapes` lets MediaPipe's own errors (import, model, a missing system library) reach the caller, instead of naming a version.

**MediaPipe's GL library** (option a).
- MediaPipe 1.3.0's `libmediapipe.so` links `libEGL.so.1` and `libGLESv2.so.2`.
- On its CPU path it loads only libglvnd's dispatch libraries (`libGLESv2`, `libEGL`, `libGLdispatch`, `libGL`, `libGLX`). It loads no vendor library, neither NVIDIA's nor Mesa's: checked in `/proc/self/maps` after a detection.
- Trainer-1 has libglvnd 1.7.0 and `libegl1`, but not `libgles2`.
- `scripts/deployment/host_files/preprocessing_env.py` downloads `libgles2` at the version of the system's `libglvnd0` (`apt-get download`, no root) and unpacks it with `dpkg-deb -x` into `EC2_REMOTE_ROOT/tools/gl/lib` (84 KB). On a host that lacks them, it unpacks `libglvnd0` and `libegl1` too.
- The launcher puts that folder first on `LD_LIBRARY_PATH`.

**onnxruntime-gpu 1.26.0**, the last PyPI build for CUDA 12. Version 1.27.0 and later need CUDA 13, according to each wheel's metadata.
- Its CUDA provider uses the CUDA 12 runtime, cuBLAS and cuDNN that torch loads, so `face_extraction` imports torch first.
- insightface requires the CPU package `onnxruntime`, which installs into the same `onnxruntime/` folder. Which package's files end up there is not fixed: on the laptop the CPU build won, and the CUDA provider was gone.
- `requirements.txt` pins both packages at 1.26.0. `ec2 setup` uninstalls `onnxruntime` and reinstalls `onnxruntime-gpu` over it.
- `FaceExtractor` raises when a CUDA GPU is visible and either onnxruntime has no CUDA provider, or a model's session fell back to the CPU. onnxruntime falls back with only a log line.
- CUDA 13 wheels next to torch's CUDA 12 were not tried. cuDNN 9 has the same soname for both, so two copies would meet in one process.

**cu128.** `requirements.cuda.txt` moved to the PyTorch cu128 index. [DP-03](../../../deployment/tickets/DP-03-a-better-gpu-for-the-money/README.md) measured cu128 at the same T4 speed as cu126, and its builds cover sm_70 to sm_120.
- The pins carry the `+cu128` label. Without it, an installed `+cu126` build satisfies the pin and stays.
- Trainer-1's venv: torch 2.9.1+cu128, cuBLAS 12.8.4.1, cuDNN 9.10.2.21, onnxruntime-gpu 1.26.0, av 19.0.2.

**The launcher** gives every run:
- `HOME`, `XDG_CACHE_HOME`, `TMPDIR` and `MPLCONFIGDIR` under `cache/` (InsightFace's models are in `cache/home/.insightface`);
- `MEDIAPIPE_FACE_LANDMARKER_PATH` set to `data/models/face_landmarker.task`;
- the GL folder on `LD_LIBRARY_PATH`.

**`ec2 setup`** runs `preprocessing_env.py` after `check_torch`. The script:
1. unpacks the GL library;
2. swaps the CPU onnxruntime for the GPU build;
3. downloads the FaceLandmarker model when it is missing (`float16/1`; Trainer-1's copy is identical);
4. runs three checks in the job environment.

On Trainer-1, from `f31f6a9` (requirements unchanged):

```
CHECK audio: OK (0.7 s): PyAV 19.0.2: 48000 Hz AAC -> 32000 samples at 16000 Hz (2.000 s); OpenCV 5.1.0 read 50 frames
CHECK mediapipe: OK (0.6 s): mediapipe 1.3.0: FaceLandmarker loaded and ran; libGLESv2.so.2 from ['/home/ubuntu/flash_lips/tools/gl/lib/libGLESv2.so.2.1.0']
CHECK insightface: OK (3.3 s): onnxruntime 1.26.0 with torch 2.9.1+cu128: 5 InsightFace models on CUDAExecutionProvider (Tesla T4)
```

**Face extraction on a T4** (Trainer-1):

| | frames/s |
|---|---|
| InsightFace alone, the 5 buffalo_l models, 500 frames of the clip, GPU | 36.3 |
| Inside `prepare_character` (decode, align, crop, PNG write), GPU: the train part, 7,272 frames in 3 min 52 s | 31.3 |
| InsightFace alone, CPU (48 vCPUs, idle host) | 5.4 |
| DA-01's run on the CPU, which shared the CPUs with an encode | 2.2 |

- At about 30 frames/s, the addresses' 2.27 M frames take about 21 h on one T4.
- `FaceAnalysis` loads all five buffalo_l models: detection, the 106-point and 68-point 3D landmarks, gender and age, and recognition. The pipeline uses only detection and the 106-point landmarks. `allowed_modules=['detection', 'landmark_2d_106']` would make it faster; not done here.

**The benchmark clip, prepared again.** Jobs `su02-bench-train` and `su02-bench-test`, snapshot `f31f6a9a9c8b`, characters in `data/characters/`. The results are in [DA-01](../../../data/tickets/DA-01-the-obama-addresses-on-the-trainers/README.md). Both pass `prepare_character --validate-only`.

**Nothing written outside the root.** Each job, and the setup script, compared everything under `/tmp` and `/home/ubuntu` outside `EC2_REMOTE_ROOT` against a marker file made when it started. None of them wrote anything there.

**Tests** (31, in three new files):
- `test_audio_from_video.py`:
  - a generated MP4 (a tone and colour frames) gives mel features and a waveform of the expected lengths;
  - WAV input equals `librosa.load`;
  - a failed decode raises, in `load_audio`, in the pipeline and in `prepare_character`.
- `test_preprocessing_failures.py`:
  - with a GPU but no CUDA provider, or with sessions on the CPU, face extraction raises;
  - MediaPipe's errors reach the caller unchanged.
- `test_preprocessing_env.py`: the launcher and the setup script agree on the job environment.
- The full suite: 460 passed, 24 skipped.
