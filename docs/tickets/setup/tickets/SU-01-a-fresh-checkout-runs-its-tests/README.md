# SU-01: A fresh checkout installs and runs its tests

| | |
|---|---|
| **Type** | Task (packaging and environment) |
| **Depends on** | |
| **Related** | [RS-03](../../../research/tickets/RS-03-audit-against-the-two-symptoms/README.md) (needs the venv) |
| **Baseline** | `main` @ `ef8f068` |
| **Estimate** | Half a day |
| **Status** | In progress (2026-12-07): the venv works and the suite passes; pinning the versions and the install docs are left |

## Motivation

The repo was split out of a parent repo (`ai-streamer/flash_lips/`). Its code imports `flash_lips.scripts...`, and `pyproject.toml` looked in the **parent** folder for a package called `flash_lips*`. A checkout into any other folder name cannot import itself.

**Example.** A fresh clone into `C:\work\ai\flashlips-character`, then `python -c "import flash_lips"`: `ModuleNotFoundError: No module named 'flash_lips'`. `pip install -e .` installs no package, because `C:\work\ai` holds no `flash_lips*` folder.

## What changes

1. `pyproject.toml` maps the package to the repo root (`package-dir = { "flash_lips" = "." }`, with the packages listed), so `pip install -e .` works whatever the checkout folder is called. The RunPod pod is unaffected: it uploads to `/workspace/flash_lips` and puts `/workspace` on `sys.path`.
2. Pin the dependency versions. `requirements.txt` uses `>=` only, so a new install resolves today's releases, which are newer majors than the code was written against (see "What was done").
3. Install instructions in the README. The comments in `requirements.txt` and `requirements.cuda.txt` still say `pip install -r flash_lips/requirements.cuda.txt`, a path from the parent repo.

## Out of scope

- Any change to the code that the newer versions might need: RS-03 reports those, and each becomes its own ticket.

## Done when

- [x] A fresh checkout under any folder name imports `flash_lips` after `pip install -e .`.
- [x] `.venv\Scripts\python.exe -m pytest scripts/tests/ -q --tb=short` passes.
- [ ] The versions are pinned to a set that passes the suite, including `--slow` and `--with-models`, and preprocessing runs on a real clip.
- [ ] The README says how to set up the venv on Windows and on a pod.

## What was done

**The venv** (2026-12-07). Python 3.12.9 (3.13 is also installed, but 3.12 is the safer choice for MediaPipe and InsightFace wheels), made with uv:

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe --index-strategy unsafe-best-match -r requirements.cuda.txt
uv pip install --python .venv\Scripts\python.exe -e .
```

`--index-strategy unsafe-best-match` makes uv behave like pip with an extra index: without it, uv takes every package that the PyTorch index carries from that index only. InsightFace has no Windows wheel and builds from source; Visual Studio 2022 is on this machine.

**The resolved versions** that matter, all newer majors than mid-2026: torch 2.9.1+cu126 (pinned), mediapipe 1.3.0, insightface 2.1, numpy 2.5.5, opencv-python 5.1, diffusers 0.43.0, transformers 5.26.0, librosa 1.0.1, facenet-pytorch 2.5.3. MediaPipe's `FaceLandmarker` and InsightFace's `FaceAnalysis` import. Both `onnxruntime` and `onnxruntime-gpu` 1.32.0 got installed (something depends on the CPU package); the GPU build wins, and its providers are `TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider`.

**The suite:** 249 passed, 19 skipped (the `--slow` and `--with-models` tiers), in 2 min 43 s on the RTX 1000 Ada laptop GPU (6 GB). Those tests mock InsightFace and librosa, so they do not prove that preprocessing works with the new versions.
