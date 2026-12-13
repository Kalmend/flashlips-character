import numpy as np
import pytest
import torch
from flash_lips.scripts.evaluation.fan_repeat import MODES, check_flags, difference
from flash_lips.scripts.evaluation.landmarks import HeldFlags


@pytest.fixture
def cudnn_flags():
    """Restores cuDNN's global flags after the test."""
    saved = torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic
    yield
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = saved


def _run(landmarks: np.ndarray) -> dict:
    faces = np.tile([10.0, 20.0, 200.0, 220.0, 0.99], (len(landmarks), 1))
    return {"faces": faces, "landmarks": landmarks}


def test_a_repeated_run_differs_by_nothing():
    landmarks = np.random.default_rng(0).uniform(50, 200, (5, 68, 2)).astype(np.float32)
    same = difference(_run(landmarks), _run(landmarks.copy()), opening_range=0.3)
    assert same["landmarks_px_max"] == 0 and same["boxes_px_max"] == 0
    assert same["frames_differing"] == 0 and same["opening_max"] == 0


def test_a_moved_frame_is_counted_and_a_shift_keeps_the_opening():
    landmarks = np.random.default_rng(0).uniform(50, 200, (5, 68, 2)).astype(np.float32)
    moved = landmarks.copy()
    moved[2] += 0.5
    d = difference(_run(landmarks), _run(moved), opening_range=0.3)
    assert d["landmarks_px_max"] == pytest.approx(0.5)
    assert d["frames_differing"] == 1
    # the opening is a ratio of distances, so a shift of every point leaves it as it was
    assert d["opening_max"] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("mode", list(MODES))
def test_the_flags_hold_when_the_caller_turns_the_benchmark_on(cudnn_flags, mode):
    def net(x):
        return x, (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)

    held = HeldFlags(net, *MODES[mode])

    def batch_detect(network, x):
        # face_alignment's S3FD sets the mode on before every call of its network
        torch.backends.cudnn.benchmark = True
        return network(x)

    out, ran_with = batch_detect(held, 3)
    assert out == 3
    assert ran_with == MODES[mode]
    assert held.seen == {MODES[mode]}


def test_a_run_with_other_flags_or_no_calls_is_refused():
    on = np.array([MODES["on"]])
    check_flags({"detector_flags": on, "fitter_flags": on}, "on", "on_0.npz")
    with pytest.raises(ValueError, match="detector"):
        check_flags({"detector_flags": on, "fitter_flags": np.array([MODES["off"]])}, "off", "off_0.npz")
    with pytest.raises(ValueError, match="fitter"):
        check_flags({"detector_flags": on, "fitter_flags": np.array([MODES["on"], MODES["off"]])}, "on", "on_1.npz")
    with pytest.raises(ValueError, match="detector"):
        check_flags({"detector_flags": np.zeros((0, 2), dtype=bool), "fitter_flags": on}, "on", "on_2.npz")


class _FakeFaceAlignment:
    """face_alignment's FaceAlignment as FanLandmarks uses it: the detector turns the
    benchmark mode on before each call of its network, as S3FD's batch_detect does."""

    class LandmarksType:
        TWO_D = "2D"

    class FaceAlignment:
        def __init__(self, landmarks_type, device, flip_input):
            def flags(x):
                return x, (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)

            class Detector:
                face_detector = staticmethod(flags)

                def detect(self, x):
                    torch.backends.cudnn.benchmark = True
                    return self.face_detector(x)

            self.face_detector = Detector()
            self.face_alignment_net = flags


def test_fan_holds_the_configured_flags_on_both_networks(cudnn_flags, monkeypatch):
    import sys
    from flash_lips.scripts.evaluation.config import MOUTH_CONFIG
    from flash_lips.scripts.evaluation.landmarks import FanLandmarks

    monkeypatch.setitem(sys.modules, "face_alignment", _FakeFaceAlignment)
    fan = FanLandmarks(torch.device("cpu"))
    configured = (MOUTH_CONFIG.CUDNN_BENCHMARK, MOUTH_CONFIG.CUDNN_DETERMINISTIC)
    torch.backends.cudnn.benchmark = True
    assert fan.model.face_detector.detect(1) == (1, configured)
    torch.backends.cudnn.benchmark = True
    assert fan.model.face_alignment_net(2) == (2, configured)
    assert fan.detector.seen == {configured} and fan.fitter.seen == {configured}


def test_the_scorer_holds_the_benchmark_mode_off():
    from flash_lips.scripts.evaluation.config import MOUTH_CONFIG

    assert (MOUTH_CONFIG.CUDNN_BENCHMARK, MOUTH_CONFIG.CUDNN_DETERMINISTIC) == MODES["off"]
