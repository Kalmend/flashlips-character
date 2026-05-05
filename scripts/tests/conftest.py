"""
Pytest configuration and shared fixtures for data pipeline tests.
"""

import shutil
import tempfile
from pathlib import Path

# test_real_data.py is a CLI tool (takes video_path as argv) — exclude from auto-collection.
collect_ignore = ["test_real_data.py"]

import cv2
import numpy as np
import pytest


def pytest_addoption(parser):
    """Add custom command line options."""
    parser.addoption(
        "--slow",
        action="store_true",
        default=False,
        help="Run slow tests (performance tests, etc.)"
    )
    parser.addoption(
        "--with-models",
        action="store_true",
        default=False,
        help="Run tests that require downloading AI models"
    )


def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line("markers", "slow: mark test as slow running")
    config.addinivalue_line("markers", "requires_models: mark test as requiring AI models")


def pytest_collection_modifyitems(config, items):
    """Skip tests based on markers and command line options."""
    if not config.getoption("--slow"):
        skip_slow = pytest.mark.skip(reason="Need --slow option to run")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)
    
    if not config.getoption("--with-models"):
        skip_models = pytest.mark.skip(reason="Need --with-models option to run")
        for item in items:
            if "requires_models" in item.keywords:
                item.add_marker(skip_models)


@pytest.fixture(scope="session")
def test_data_dir():
    """Create a session-scoped temporary directory for test data."""
    temp_dir = tempfile.mkdtemp(prefix="lipsync_test_")
    yield Path(temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def temp_dir():
    """Create a function-scoped temporary directory."""
    temp_path = tempfile.mkdtemp(prefix="lipsync_test_")
    yield Path(temp_path)
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def sample_frame():
    """Create a sample frame with a face-like pattern."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (200, 180, 160)  # Skin-like background
    
    # Draw face oval
    center = (320, 240)
    cv2.ellipse(frame, center, (80, 100), 0, 0, 360, (180, 160, 140), -1)
    
    # Draw eyes
    cv2.circle(frame, (280, 220), 15, (255, 255, 255), -1)
    cv2.circle(frame, (360, 220), 15, (255, 255, 255), -1)
    cv2.circle(frame, (280, 220), 5, (0, 0, 0), -1)
    cv2.circle(frame, (360, 220), 5, (0, 0, 0), -1)
    
    # Draw mouth
    cv2.ellipse(frame, (320, 290), (30, 15), 0, 0, 180, (100, 50, 50), 2)
    
    return frame


@pytest.fixture
def sample_landmarks():
    """Create sample 68-point landmarks for testing."""
    # Standard 68-point landmarks roughly positioned
    landmarks = np.zeros((106, 2), dtype=np.float32)
    
    # Jaw (0-16)
    jaw_x = np.linspace(100, 200, 17)
    jaw_y = np.array([150, 155, 160, 170, 180, 190, 200, 205, 210, 205, 200, 190, 180, 170, 160, 155, 150])
    landmarks[0:17, 0] = jaw_x
    landmarks[0:17, 1] = jaw_y
    
    # Left eyebrow (17-21)
    landmarks[17:22, 0] = np.linspace(110, 140, 5)
    landmarks[17:22, 1] = 100
    
    # Right eyebrow (22-26)
    landmarks[22:27, 0] = np.linspace(160, 190, 5)
    landmarks[22:27, 1] = 100
    
    # Nose (27-35)
    landmarks[27:36, 0] = 150
    landmarks[27:36, 1] = np.linspace(110, 160, 9)
    
    # Left eye (36-41)
    landmarks[36:42, 0] = np.array([115, 120, 130, 135, 130, 120])
    landmarks[36:42, 1] = 115
    
    # Right eye (42-47)
    landmarks[42:48, 0] = np.array([165, 170, 180, 185, 180, 170])
    landmarks[42:48, 1] = 115
    
    # Outer lip (48-59)
    landmarks[48:60, 0] = np.linspace(125, 175, 12)
    landmarks[48:60, 1] = 175
    
    # Inner lip (60-67)
    landmarks[60:68, 0] = np.linspace(130, 170, 8)
    landmarks[60:68, 1] = 170
    
    return landmarks


@pytest.fixture
def sample_video(temp_dir):
    """Create a sample video file."""
    video_path = temp_dir / "test_video.mp4"
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(video_path), fourcc, 25.0, (640, 480))
    
    for i in range(50):  # 2 seconds at 25 fps
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (200, 180, 160)
        
        # Animate face position
        offset = int(10 * np.sin(i * 0.2))
        center = (320 + offset, 240)
        cv2.ellipse(frame, center, (80, 100), 0, 0, 360, (180, 160, 140), -1)
        
        writer.write(frame)
    
    writer.release()
    return video_path


@pytest.fixture
def sample_audio_waveform():
    """Create a sample audio waveform."""
    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration))
    waveform = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    return waveform, sr
