#!/usr/bin/env python3
"""Prepares and checks the preprocessing environment of an EC2 host (run by ``ec2 setup``).

Usage on the host, with the venv's python, after the requirements are installed:

    {python} preprocessing_env.py ROOT

ROOT is EC2_REMOTE_ROOT. Everything this writes is under ROOT. The preparation is
idempotent:

1. ``ROOT/tools/gl/lib``: libglvnd's ``libGLESv2.so.2``, which MediaPipe's library links
   against even when it runs on the CPU. It comes from the Ubuntu package ``libgles2``
   (``apt-get download`` and ``dpkg-deb -x``: no root, nothing installed system-wide), at the
   version of the system's libglvnd, plus ``libglvnd0`` and ``libegl1`` when the system
   lacks them. ``flash-lips-launch.sh`` puts the folder on ``LD_LIBRARY_PATH``.
2. The venv's ONNX Runtime: insightface requires the CPU package ``onnxruntime``, which
   installs into the same ``onnxruntime/`` directory as ``onnxruntime-gpu``. When both are
   installed, ``onnxruntime`` is uninstalled and ``onnxruntime-gpu`` reinstalled over it.
3. ``ROOT/data/models/face_landmarker.task``, MediaPipe's FaceLandmarker model, when missing.

Then the script runs itself again with ``--checks``, in the environment the launcher gives
jobs (``job_env``), and checks that:

- the audio of a short generated MP4 (a tone and colour frames) decodes with PyAV and
  resamples to 16 kHz as ``preprocessing.audio_features.load_audio`` does, and OpenCV reads
  its frames;
- MediaPipe's FaceLandmarker loads and runs on an image;
- InsightFace's models get ``CUDAExecutionProvider`` on the first visible GPU.

Prints one line per step and exits 1 when a step fails.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path

# The job environment: variables flash-lips-launch.sh sets to folders under ROOT. The two
# must agree (scripts/tests/test_preprocessing_env.py compares them).
JOB_DIRS = {
    "HF_HOME": "cache/huggingface",
    "TORCH_HOME": "cache/torch",
    "HOME": "cache/home",
    "XDG_CACHE_HOME": "cache/xdg",
    "TMPDIR": "cache/tmp",
    "MPLCONFIGDIR": "cache/matplotlib",
}
JOB_FILES = {
    "MEDIAPIPE_FACE_LANDMARKER_PATH": "data/models/face_landmarker.task",
}
GL_LIB_DIR = "tools/gl/lib"  # first on the jobs' LD_LIBRARY_PATH
UV = "tools/bin/uv"
UV_CACHE_DIR = "cache/uv"

GL_LIBRARY = "libGLESv2.so.2"
GL_PACKAGE = "libgles2"
# libgles2's own dependency (libGLdispatch), and libEGL.so.1, which MediaPipe also links
GL_DEPENDENCIES = ("libglvnd0", "libegl1")

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
    "float16/1/face_landmarker.task"
)

# The audio check's MP4: a tone in AAC at a typical camera rate, read back at Stage 2's rate
CHECK_SECONDS = 2.0
CHECK_FPS = 25
CHECK_AUDIO_RATE = 48000
CHECK_TARGET_RATE = 16000
CHECK_TONE_HZ = 440.0
# AAC adds and trims encoder delay; the decoded length is within a few codec frames
CHECK_LENGTH_TOLERANCE_S = 0.1


def job_env(root: str, base: dict[str, str] | None = None) -> dict[str, str]:
    """The environment flash-lips-launch.sh gives a job, on top of *base* (default os.environ)."""
    env = dict(os.environ if base is None else base)
    env.update({name: f"{root}/{rel}" for name, rel in {**JOB_DIRS, **JOB_FILES}.items()})
    previous = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = f"{root}/{GL_LIB_DIR}" + (f":{previous}" if previous else "")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _run(cmd: list[str], **kwargs) -> str:
    """Run *cmd*; return its stdout, or raise RuntimeError with its output."""
    result = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    if result.returncode != 0:
        raise RuntimeError(
            f"{' '.join(cmd)} failed (exit {result.returncode}):\n{(result.stdout + result.stderr).strip()}"
        )
    return result.stdout


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------


def installed_version(package: str) -> str | None:
    """The version of a Debian package installed on the system, or None."""
    result = subprocess.run(
        ["dpkg-query", "-W", "-f=${Status}\t${Version}", package], capture_output=True, text=True
    )
    if result.returncode != 0:
        return None
    status, _, version = result.stdout.partition("\t")
    return version if status.endswith(" installed") and version else None


def gl_package_specs(version_of) -> list[str]:
    """``apt-get download`` arguments for the GL libraries; *version_of(pkg)* is the installed
    version or None.

    The packages come from one source (libglvnd) and share its version, so libgles2 is taken
    at the version of the system's libglvnd0; the dependencies are added when the system
    lacks them.
    """
    glvnd = version_of("libglvnd0")
    packages = [GL_PACKAGE] + [p for p in GL_DEPENDENCIES if version_of(p) is None]
    return [f"{p}={glvnd}" if glvnd else p for p in packages]


def ensure_gl(root: str) -> str:
    lib_dir = Path(root, GL_LIB_DIR)
    packages_file = lib_dir.parent / "packages.txt"
    if (lib_dir / GL_LIBRARY).exists():
        packages = packages_file.read_text().split() if packages_file.exists() else "unrecorded"
        return f"present in {lib_dir}: {packages}"
    specs = gl_package_specs(installed_version)
    tmp_root = Path(root, JOB_DIRS["TMPDIR"])
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix="gl-") as tmp:
        _run(["apt-get", "download", *specs], cwd=tmp)
        for deb in sorted(Path(tmp).glob("*.deb")):
            _run(["dpkg-deb", "-x", str(deb), f"{tmp}/x"])
        staging = lib_dir.with_name("lib.partial")
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        for lib in Path(tmp, "x", "usr", "lib").glob("*/lib*.so*"):
            shutil.copy2(lib, staging / lib.name, follow_symlinks=False)
        if not (staging / GL_LIBRARY).exists():
            raise RuntimeError(f"{specs} did not provide {GL_LIBRARY}: {sorted(os.listdir(staging))}")
        shutil.rmtree(lib_dir, ignore_errors=True)
        staging.rename(lib_dir)
    packages_file.write_text("\n".join(specs) + "\n")
    return f"unpacked {specs} into {lib_dir}"


def ensure_onnxruntime_gpu(root: str) -> str:
    from importlib import metadata

    try:
        gpu = metadata.version("onnxruntime-gpu")
    except metadata.PackageNotFoundError:
        raise RuntimeError("onnxruntime-gpu is not installed in the venv (requirements.txt pins it)")
    try:
        cpu = metadata.version("onnxruntime")
    except metadata.PackageNotFoundError:
        return f"onnxruntime-gpu {gpu} (no CPU package)"
    env = job_env(root)
    env.update(UV_CACHE_DIR=f"{root}/{UV_CACHE_DIR}", UV_NO_PROGRESS="1")
    uv = f"{root}/{UV}"
    _run([uv, "pip", "uninstall", "--python", sys.executable, "onnxruntime"], env=env)
    _run([uv, "pip", "install", "--python", sys.executable, "--reinstall", "--no-deps",
          f"onnxruntime-gpu=={gpu}"], env=env)
    return f"uninstalled onnxruntime {cpu}, reinstalled onnxruntime-gpu {gpu} over it"


def ensure_face_landmarker(root: str) -> str:
    path = Path(root, JOB_FILES["MEDIAPIPE_FACE_LANDMARKER_PATH"])
    if path.exists():
        return f"present: {path} ({path.stat().st_size} bytes)"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with urllib.request.urlopen(FACE_LANDMARKER_URL, timeout=120) as response, open(partial, "wb") as f:
        shutil.copyfileobj(response, f)
    partial.rename(path)
    return f"downloaded {FACE_LANDMARKER_URL} to {path} ({path.stat().st_size} bytes)"


# ---------------------------------------------------------------------------
# Checks (run in the job environment)
# ---------------------------------------------------------------------------


def write_check_mp4(path: Path) -> None:
    """A short MP4: a stereo tone in AAC and solid colour frames in MPEG-4 (FFmpeg's own
    encoders, present in every PyAV build)."""
    import av
    import numpy as np

    n_frames = int(CHECK_SECONDS * CHECK_FPS)
    n_samples = int(CHECK_SECONDS * CHECK_AUDIO_RATE)
    t = np.arange(n_samples) / CHECK_AUDIO_RATE
    tone = (0.3 * np.sin(2 * np.pi * CHECK_TONE_HZ * t)).astype(np.float32)
    with av.open(str(path), "w") as out:
        video = out.add_stream("mpeg4", rate=CHECK_FPS)
        video.width = video.height = 64
        video.pix_fmt = "yuv420p"
        audio = out.add_stream("aac", rate=CHECK_AUDIO_RATE, layout="stereo")
        for i in range(n_frames):
            rgb = np.zeros((64, 64, 3), np.uint8)
            rgb[..., i % 3] = 200
            out.mux(video.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        out.mux(video.encode(None))
        chunk = 1024
        for start in range(0, n_samples, chunk):
            planes = np.stack([tone[start:start + chunk]] * 2)
            frame = av.AudioFrame.from_ndarray(planes, format="fltp", layout="stereo")
            frame.sample_rate = CHECK_AUDIO_RATE
            frame.pts = start
            out.mux(audio.encode(frame))
        out.mux(audio.encode(None))


def check_audio(tmp: Path) -> str:
    import av
    import cv2
    import librosa
    import numpy as np

    path = tmp / "check.mp4"
    write_check_mp4(path)
    planes, rate = [], None
    with av.open(str(path)) as container:
        to_float = av.AudioResampler(format="fltp")
        for frame in container.decode(container.streams.audio[0]):
            rate = rate or frame.sample_rate
            planes.extend(f.to_ndarray() for f in to_float.resample(frame))
        planes.extend(f.to_ndarray() for f in to_float.resample(None))
    y = librosa.resample(librosa.to_mono(np.concatenate(planes, axis=1)), orig_sr=rate,
                         target_sr=CHECK_TARGET_RATE)
    seconds = len(y) / CHECK_TARGET_RATE
    if abs(seconds - CHECK_SECONDS) > CHECK_LENGTH_TOLERANCE_S or np.abs(y).max() < 0.1:
        raise RuntimeError(f"decoded {seconds:.3f} s of audio, peak {np.abs(y).max():.3f}; "
                           f"expected {CHECK_SECONDS} s of a tone")
    cap = cv2.VideoCapture(str(path))
    frames = 0
    while cap.read()[0]:
        frames += 1
    cap.release()
    if frames != int(CHECK_SECONDS * CHECK_FPS):
        raise RuntimeError(f"OpenCV read {frames} frames, expected {int(CHECK_SECONDS * CHECK_FPS)}")
    return (f"PyAV {av.__version__}: {rate} Hz AAC -> {len(y)} samples at {CHECK_TARGET_RATE} Hz "
            f"({seconds:.3f} s); OpenCV {cv2.__version__} read {frames} frames")


def check_mediapipe() -> str:
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    model = os.environ["MEDIAPIPE_FACE_LANDMARKER_PATH"]
    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model),
        output_face_blendshapes=True,
        num_faces=1,
    )
    with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((256, 256, 3), np.uint8))
        landmarker.detect(image)
    maps = Path("/proc/self/maps").read_text() if Path("/proc/self/maps").exists() else ""
    gl = sorted({line.split()[-1] for line in maps.splitlines() if "libGLESv2" in line})
    return f"mediapipe {mp.__version__}: FaceLandmarker loaded and ran; {GL_LIBRARY} from {gl}"


def check_insightface() -> str:
    import torch  # loads the CUDA libraries onnxruntime-gpu's CUDA provider uses
    import onnxruntime as ort
    from insightface.app import FaceAnalysis

    if not torch.cuda.is_available():
        raise RuntimeError(f"torch {torch.__version__} sees no CUDA GPU")
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    analyzer = FaceAnalysis(name="buffalo_l", providers=providers)
    analyzer.prepare(ctx_id=0, det_size=(640, 640))
    got = {name: model.session.get_providers() for name, model in analyzer.models.items()}
    on_cpu = sorted(name for name, p in got.items() if "CUDAExecutionProvider" not in p)
    if on_cpu:
        raise RuntimeError(f"onnxruntime {ort.__version__}: {on_cpu} fell back to the CPU "
                           f"(available providers {ort.get_available_providers()})")
    return (f"onnxruntime {ort.__version__} with torch {torch.__version__}: {len(got)} InsightFace "
            f"models on CUDAExecutionProvider ({torch.cuda.get_device_name(0)})")


def run_checks() -> int:
    results = {}
    with tempfile.TemporaryDirectory(prefix="preprocessing-check-") as tmp:
        for name, check in (("audio", lambda: check_audio(Path(tmp))),
                            ("mediapipe", check_mediapipe),
                            ("insightface", check_insightface)):
            start = time.time()
            try:
                detail = check()
                ok = True
            except Exception:
                detail = traceback.format_exc().strip()
                ok = False
            results[name] = ok
            print(f"CHECK {name}: {'OK' if ok else 'FAILED'} ({time.time() - start:.1f} s): {detail}",
                  flush=True)
    print("CHECKS " + json.dumps(results), flush=True)
    return 0 if all(results.values()) else 1


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(f"usage: {argv[0]} ROOT [--checks]", file=sys.stderr)
        return 2
    root = argv[1].rstrip("/")
    if "--checks" in argv[2:]:
        return run_checks()
    for name, step in (("gl", ensure_gl), ("onnxruntime", ensure_onnxruntime_gpu),
                       ("face_landmarker", ensure_face_landmarker)):
        print(f"PREPARE {name}: {step(root)}", flush=True)
    # A new process: LD_LIBRARY_PATH takes effect only at process start
    return subprocess.run([sys.executable, str(Path(__file__).resolve()), root, "--checks"],
                          env=job_env(root)).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv))
