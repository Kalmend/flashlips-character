"""
Preprocessing stops with the real error instead of degrading silently:

- face extraction raises when a CUDA GPU is visible but InsightFace's models cannot use it;
- extract_blendshapes lets MediaPipe's own errors through (import, runtime, system library).
"""

import sys
import types

import numpy as np
import onnxruntime
import pytest
import torch

from flash_lips.scripts.data.config import FILES
from flash_lips.scripts.preprocessing import extract_blendshapes as eb
from flash_lips.scripts.preprocessing import face_extraction as fe

CUDA = fe.CUDA_PROVIDER
CPU = fe.CPU_PROVIDER


class _FakeModel:
    def __init__(self, providers):
        self.session = types.SimpleNamespace(get_providers=lambda: list(providers))


def _fake_insightface(monkeypatch, session_providers):
    """Install a fake insightface.app whose FaceAnalysis models report *session_providers*."""
    created = {}

    class FaceAnalysis:
        def __init__(self, name, providers, allowed_modules=None):
            created["providers"] = providers
            created["allowed_modules"] = allowed_modules
            tasks = allowed_modules or ("detection", "landmark_2d_106")
            self.models = {n: _FakeModel(session_providers) for n in tasks}

        def prepare(self, ctx_id, det_size):
            pass

        def get(self, frame):
            return []

    app = types.ModuleType("insightface.app")
    app.FaceAnalysis = FaceAnalysis
    package = types.ModuleType("insightface")
    package.app = app
    monkeypatch.setitem(sys.modules, "insightface", package)
    monkeypatch.setitem(sys.modules, "insightface.app", app)
    return created


def _frame():
    return np.zeros((64, 64, 3), np.uint8)


class TestOnnxProviders:
    def test_no_gpu_uses_the_cpu(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert fe.onnx_providers() == [CPU]

    def test_gpu_and_cuda_provider(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: [CUDA, CPU])
        assert fe.onnx_providers() == [CUDA, CPU]

    def test_gpu_without_cuda_provider_raises(self, monkeypatch):
        """The CPU build of onnxruntime on a machine with a GPU."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: ["AzureExecutionProvider", CPU])
        with pytest.raises(RuntimeError, match="no CUDA provider"):
            fe.onnx_providers()


class TestFaceExtractorOnGpu:
    def test_sessions_on_the_cpu_raise(self, monkeypatch):
        """onnxruntime-gpu lists CUDA, but its CUDA libraries do not load: sessions get the CPU."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: [CUDA, CPU])
        _fake_insightface(monkeypatch, [CPU])
        extractor = fe.FaceExtractor()
        with pytest.raises(RuntimeError, match=r"\['detection', 'landmark_2d_106'\] could not load the CUDA"):
            extractor.extract(_frame())

    def test_failed_load_is_not_a_failed_frame(self, monkeypatch):
        """extract() handles per-frame errors, but a model that cannot load stops the run."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: [CPU])
        _fake_insightface(monkeypatch, [CPU])
        extractor = fe.FaceExtractor()
        for _ in range(2):
            with pytest.raises(RuntimeError, match="no CUDA provider"):
                extractor.extract(_frame())

    def test_sessions_on_cuda_load(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: [CUDA, CPU])
        created = _fake_insightface(monkeypatch, [CUDA, CPU])
        result = fe.FaceExtractor().extract(_frame())
        assert created["providers"] == [CUDA, CPU]
        assert not result.success  # the fake finds no face

    def test_explicit_cpu_providers_are_kept(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        created = _fake_insightface(monkeypatch, [CPU])
        fe.FaceExtractor(providers=[CPU]).extract(_frame())
        assert created["providers"] == [CPU]
        assert created["allowed_modules"] is None

    def test_allowed_modules_reach_insightface_and_its_cuda_check(self, monkeypatch):
        """Only the tasks asked for are loaded, and those are the ones checked for CUDA."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: [CUDA, CPU])
        created = _fake_insightface(monkeypatch, [CPU])
        extractor = fe.FaceExtractor(allowed_modules=("detection", "landmark_3d_68"))
        with pytest.raises(RuntimeError, match=r"\['detection', 'landmark_3d_68'\] could not load the CUDA"):
            extractor.face_analyzer
        assert created["allowed_modules"] == ["detection", "landmark_3d_68"]


@pytest.fixture
def character_with_frames(tmp_path):
    import cv2

    frames = tmp_path / "chars" / "c" / "frames"
    frames.mkdir(parents=True)
    for i in range(3):
        cv2.imwrite(str(frames / FILES.FRAME_PATTERN.format(i)), np.zeros((32, 32, 3), np.uint8))
    return tmp_path / "chars"



class TestExtractBlendshapesErrors:
    def test_runtime_error_reaches_the_caller(self, character_with_frames, monkeypatch):
        error = OSError("libGLESv2.so.2: cannot open shared object file: No such file or directory")

        def fail(*args, **kwargs):
            raise error

        monkeypatch.setattr(eb, "_extract_with_task_api", fail)
        with pytest.raises(OSError) as info:
            eb.extract_blendshapes("c", data_root=character_with_frames)
        assert info.value is error

    def test_import_error_reaches_the_caller(self, character_with_frames, monkeypatch):
        monkeypatch.setitem(sys.modules, "mediapipe", None)
        with pytest.raises(ImportError, match="mediapipe") as info:
            eb.extract_blendshapes("c", data_root=character_with_frames)
        assert "pip install" not in str(info.value)
