"""
Tests of the evaluation harness (scripts/evaluation).

The unit tests use synthetic inputs with known answers and need no model download. The
slow test at the end runs the command line on the first seconds of the benchmark clip
(output/ec2/trainer-1/obama-samples/output/clip/Obama_test.mp4, not in the repository),
downloads SyncNet, S3FD, FAN and LPIPS weights on first use, and needs MediaPipe's
face_landmarker.task (MEDIAPIPE_FACE_LANDMARKER_PATH, or data/models):

    .venv\\Scripts\\python.exe -m pytest scripts/tests/test_evaluation.py -q --slow
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
import soundfile as sf
import torch
from PIL import Image

from flash_lips.scripts.data.config import CONFIG, FILES
from flash_lips.scripts.data.crop import Crop
from flash_lips.scripts.evaluation import metrics as M
from flash_lips.scripts.evaluation.clip import SAMPLES_PER_FRAME, HeldOutClip, load_clip
from flash_lips.scripts.evaluation.config import (BLUR_MATCH_CONFIG, FAN_MOUTH_POINTS, MEDIAPIPE_MOUTH_CONFIG,
                                                  MEDIAPIPE_MOUTH_POINTS, MOUTH_CONFIG, MOUTH_DETAIL_CONFIG,
                                                  SEAM_CONFIG, SYNC_CONFIG, MouthPoints)
from flash_lips.scripts.evaluation.media import read_audio, read_video, write_video
from flash_lips.scripts.evaluation.syncnet.scorer import (
    confidence_from_features, crop_track, mfcc, track_faces,
)
from flash_lips.scripts.models.editor_mask import EditorMask
from flash_lips.scripts.training.training_strategy import TrainingStrategy

ROOT = Path(__file__).parents[2]
_PUBLIC_FACES = Path(__file__).parent / "data" / "insightface_106_landmarks.json"
BENCHMARK_TEST_CLIP = ROOT / "output/ec2/trainer-1/obama-samples/output/clip/Obama_test.mp4"


def _face_landmarks() -> np.ndarray:
    """106 InsightFace landmarks of a real face in a 256-px crop."""
    return np.array(json.loads(_PUBLIC_FACES.read_text())["landmarks"]["astronaut"], dtype=np.float32)


def _lab_to_rgb8(lab) -> np.ndarray:
    from skimage.color import lab2rgb

    return np.clip(np.round(lab2rgb(np.asarray(lab, dtype=np.float64)[None, None]) * 255), 0, 255).astype(np.uint8)[0, 0]


# --------------------------------------------------------------------------- image quality

class TestImageQuality:
    def test_identical_frames(self):
        frames = np.random.RandomState(0).randint(0, 256, (3, 32, 32, 3)).astype(np.uint8)
        assert np.all(np.isinf(M.psnr(frames, frames)))
        np.testing.assert_allclose(M.ssim(frames, frames), 1.0)

    def test_psnr_of_a_known_error(self):
        target = np.zeros((2, 16, 16, 3), dtype=np.uint8)
        output = np.full_like(target, 51)  # 0.2 everywhere: MSE 0.04, PSNR 13.98 dB
        np.testing.assert_allclose(M.psnr(output, target), -10 * np.log10(0.04), rtol=1e-9)

    def test_ssim_drops_with_noise(self):
        rng = np.random.RandomState(1)
        frames = rng.randint(64, 192, (2, 48, 48, 3)).astype(np.uint8)
        noisy = np.clip(frames + rng.randint(-40, 40, frames.shape), 0, 255).astype(np.uint8)
        assert np.all(M.ssim(noisy, frames) < 0.9)

    def test_mouth_boxes_follow_the_lips(self):
        lips = np.zeros((1, 64, 64), dtype=np.float32)
        lips[0, 40:50, 20:40] = 1
        (y0, y1, x0, x1), = M.mouth_boxes(lips)
        assert y0 <= 40 and y1 >= 49 and x0 <= 20 and x1 >= 39
        assert y1 - y0 < 16 and x1 - x0 < 26


# --------------------------------------------------------------------------- mouth

MOUTH_CENTRE = np.array([130.0, 180.0])


def _lip_ring(n: int, rx: float, ry: float, flat: bool) -> np.ndarray:
    """(n, 2) a lip contour about MOUTH_CENTRE in the landmarkers' order: the left corner,
    the upper lip left to right, the right corner, the lower lip right to left; an ellipse,
    or with flat a hexagon whose upper and lower points all lie ry from the centre line."""
    theta = 2 * np.pi * np.arange(n) / n
    up = np.round(np.sin(theta), 9)
    rise = np.sign(up) if flat else up
    return np.stack([MOUTH_CENTRE[0] - rx * np.cos(theta), MOUTH_CENTRE[1] - ry * rise], 1)


def _face(size: int, points: MouthPoints, gap: float, mouth_scale: float = 1.0, shift=(0.0, 0.0),
          width: float = 0.0) -> np.ndarray:
    """(size, 2) landmarks of a face: the eye corners at x 100, 120, 140, 160 (the outer ones
    60 px apart) and the nose bridge below them (points.STABLE); an elliptic outer lip and a
    flat inner lip `gap` px open, both `width` px wider than at rest; the mouth scaled about
    its centre and shifted."""
    lm = np.zeros((size, 2), dtype=np.float32)
    stable = list(points.STABLE)
    lm[stable[:4]] = [(100, 100), (120, 100), (140, 100), (160, 100)]
    lm[stable[4:]] = [(130, 105 + 10 * j) for j in range(len(stable) - 4)]
    lm[points.EYE_OUTER_LEFT], lm[points.EYE_OUTER_RIGHT] = (100, 100), (160, 100)
    outer = _lip_ring(len(points.OUTER_CONTOUR), 20 + gap / 4 + width / 2, 8 + gap / 2, flat=False)
    inner = _lip_ring(len(points.INNER_CONTOUR), 14 + gap / 4 + width / 2, gap / 2, flat=True)
    mouth = np.concatenate([outer, inner])
    mouth = (mouth - MOUTH_CENTRE) * mouth_scale + MOUTH_CENTRE + np.asarray(shift)
    lm[list(points.OUTER_CONTOUR + points.INNER_CONTOUR)] = mouth
    return lm


def _fan_face(gap: float, mouth_scale: float = 1.0, shift=(0.0, 0.0), width: float = 0.0) -> np.ndarray:
    """68 FAN-ordered landmarks: eyes 60 px apart, inner lips `gap` px apart."""
    return _face(68, FAN_MOUTH_POINTS, gap, mouth_scale, shift, width)


class TestMouth:
    def test_opening_is_the_gap_over_the_eye_distance(self):
        np.testing.assert_allclose(M.mouth_opening(_fan_face(12.0)[None]), [12.0 / 60.0], rtol=1e-6)

    def test_eye_corner_distance_is_the_faces_scale(self):
        faces = np.stack([_fan_face(12.0), _fan_face(5.0)])
        np.testing.assert_allclose(M.eye_corner_distance(faces), [60.0, 60.0], rtol=1e-6)
        np.testing.assert_allclose(M.eye_corner_distance(2.0 * faces), [120.0, 120.0], rtol=1e-6)

    def test_identical_mouths(self):
        gaps = np.array([2.0, 8.0, 15.0, 5.0, 11.0])
        lm = np.stack([_fan_face(g) for g in gaps])
        stats = M.opening_summary(M.mouth_opening(lm), M.mouth_opening(lm), paired=True)
        assert stats["opening_ratio"] == pytest.approx(1.0)
        assert stats["opening_corr"] == pytest.approx(1.0)
        np.testing.assert_allclose(M.lmd(lm, lm), 0.0, atol=1e-6)

    def test_a_mouth_scaled_shut_is_muted(self):
        gaps = np.array([2.0, 8.0, 15.0, 5.0, 11.0])
        truth = np.stack([_fan_face(g) for g in gaps])
        muted = np.stack([_fan_face(0.5 * g) for g in gaps])
        stats = M.opening_summary(M.mouth_opening(muted), M.mouth_opening(truth), paired=True)
        assert stats["opening_ratio"] == pytest.approx(0.5)
        assert stats["opening_std_ratio"] == pytest.approx(0.5)
        assert stats["opening_corr"] == pytest.approx(1.0)  # in step, but half as wide

    def test_unpaired_summary_has_no_correlation(self):
        a, b = np.array([0.1, 0.2]), np.array([0.2, 0.4, 0.3])
        stats = M.opening_summary(a, b, paired=False)
        assert "opening_corr" not in stats
        assert stats["opening_ratio"] == pytest.approx(0.15 / 0.3)

    def test_lmd_ignores_where_the_mouth_is_but_not_its_shape(self):
        truth = _fan_face(10.0)[None]
        moved = _fan_face(10.0, shift=(7.0, -3.0))[None]
        np.testing.assert_allclose(M.lmd(moved, truth), 0.0, atol=1e-4)  # float32
        wider = _fan_face(10.0, mouth_scale=1.5)[None]
        assert M.lmd(wider, truth)[0] > 1.0


# --------------------------------------------------------------------------- seam colour

SKIN_LAB = (60.0, 15.0, 20.0)


class TestSeam:
    @pytest.fixture
    def face(self):
        lm = _face_landmarks()
        mouth, lips = M.masks_of(lm[None], (256, 256))
        source = np.tile(_lab_to_rgb8(SKIN_LAB), (1, 256, 256, 1))
        return lm[None], mouth, lips, source

    def test_identical_frames_give_zero(self, face):
        lm, mouth, lips, source = face
        out = M.seam_colour(source, source, mouth, lips, lm)
        assert out["de_inside"] == 0.0 and out["de_outside"] == 0.0
        assert out["pixels_inside"] > 100 and out["pixels_outside"] > 100

    def test_a_colour_shift_outside_the_mouth(self, face):
        lm, mouth, lips, source = face
        shifted_lab = np.add(SKIN_LAB, (0.0, 3.0, 4.0))  # ΔE76 = 5
        output = source.copy()
        output[0][mouth[0] <= 0.5] = _lab_to_rgb8(shifted_lab)
        out = M.seam_colour(output, source, mouth, lips, lm)
        expected = np.linalg.norm(M.rgb_to_lab(_lab_to_rgb8(shifted_lab)[None, None]) -
                                  M.rgb_to_lab(_lab_to_rgb8(SKIN_LAB)[None, None]))
        assert expected == pytest.approx(5.0, abs=0.5)  # uint8 rounding
        assert out["de_outside"] == pytest.approx(expected, abs=1e-6)
        assert out["de_inside"] == 0.0

    def test_a_shifted_generated_region(self, face):
        lm, mouth, lips, source = face
        output = source.copy()
        output[0][mouth[0] > 0.5] = _lab_to_rgb8(np.add(SKIN_LAB, (-4.0, 0.0, 0.0)))
        out = M.seam_colour(output, source, mouth, lips, lm)
        assert out["de_inside"] == pytest.approx(4.0, abs=0.5)
        assert out["shift_lab_inside"][0] == pytest.approx(-4.0, abs=0.5)
        assert out["de_outside"] == 0.0

    def test_the_mouth_itself_is_never_measured(self, face):
        lm, mouth, lips, source = face
        output = source.copy()
        output[0][lips[0] > 0.5] = (20, 0, 0)  # dark open mouth
        out = M.seam_colour(output, source, mouth, lips, lm)
        assert out["de_inside"] == 0.0 and out["de_outside"] == 0.0

    def test_bands_lie_in_the_face_on_each_side_of_the_mask(self, face):
        lm, mouth, lips, _ = face
        region = M.face_region(lm[0], (256, 256))
        inside, outside = M.seam_bands(mouth[0], lips[0], region)
        assert inside.any() and outside.any()
        assert np.all(mouth[0][inside] > 0.5) and np.all(mouth[0][outside] < 0.5)
        assert np.all(region[inside]) and np.all(region[outside])
        assert not np.any(inside & (lips[0] > 0.5))

    def test_non_skin_is_left_out(self):
        band = np.ones((4, 4), dtype=bool)
        dark = M.rgb_to_lab(np.zeros((4, 4, 3), dtype=np.uint8))  # L* = 0 < L_MIN
        assert dark[..., 0].max() < SEAM_CONFIG.L_MIN
        with pytest.raises(ValueError, match="no skin"):
            M.band_colour(dark, dark, band)


# --------------------------------------------------------------------------- sync

def _unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=1, keepdim=True)


class TestSync:
    def test_matching_audio_is_confident_at_offset_zero(self):
        feat = _unit(torch.randn(80, 64, generator=torch.Generator().manual_seed(0)))
        score = confidence_from_features(feat, feat.clone(), SYNC_CONFIG.VSHIFT)
        assert score.offset == 0
        assert score.lse_d == pytest.approx(0.0, abs=1e-3)
        assert score.lse_c > 1.0

    @pytest.mark.parametrize("shift", [3, -5])
    def test_a_shift_within_the_search_is_found(self, shift):
        g = torch.Generator().manual_seed(1)
        feat = _unit(torch.randn(100, 64, generator=g))
        audio = torch.roll(feat, shifts=shift, dims=0)
        score = confidence_from_features(feat, audio, SYNC_CONFIG.VSHIFT)
        assert score.offset == -shift
        assert score.lse_c > 1.0

    @pytest.mark.parametrize("late", [6, -4])
    def test_in_context_the_offset_has_the_sign_of_the_whole_clip_score(self, late):
        """Audio windows from VSHIFT before the video to VSHIFT after it, the sound of video
        window i in audio window i + late (late frames late): the offset is -late."""
        from flash_lips.scripts.evaluation.syncnet.scorer import confidence_from_distances, shifted_distances

        vshift = SYNC_CONFIG.VSHIFT
        g = torch.Generator().manual_seed(3)
        context = _unit(torch.randn(40 + 2 * vshift, 64, generator=g))  # row c: audio window c - vshift
        video = context[vshift + late:vshift + late + 40].clone()
        distances = shifted_distances(video, context, vshift)
        assert distances.shape == (40, 2 * vshift + 1)
        assert torch.all(distances[:, vshift + late] < 1e-3)
        score = confidence_from_distances(distances, vshift)
        assert score.offset == -late
        assert score.lse_d == pytest.approx(0.0, abs=1e-3)
        with pytest.raises(ValueError, match="need"):
            shifted_distances(video, context[:-1], vshift)

    def test_shifting_the_audio_beyond_the_search_lowers_the_confidence(self):
        g = torch.Generator().manual_seed(2)
        feat = _unit(torch.randn(100, 64, generator=g))
        aligned = confidence_from_features(feat, feat.clone(), SYNC_CONFIG.VSHIFT)
        far = confidence_from_features(feat, torch.roll(feat, 40, dims=0), SYNC_CONFIG.VSHIFT)
        assert far.lse_c < 0.2 * aligned.lse_c
        assert far.lse_d > aligned.lse_d

    def test_mfcc_rate(self):
        audio = (np.random.RandomState(0).randn(50 * 640) * 1000).astype(np.int16)
        cc = mfcc(audio)
        assert cc.shape == (13, 4 * 50 - 1)
        with pytest.raises(ValueError):
            mfcc(audio.astype(np.float32))

    def test_one_track_bridges_missed_frames(self):
        box = np.array([[50.0, 40.0, 210.0, 230.0, 0.99]])
        detections = [box if t not in (3, 4, 5) else np.empty((0, 5)) for t in range(20)]
        tracks = track_faces(detections)
        assert len(tracks) == 1
        np.testing.assert_array_equal(tracks[0]["frame"], np.arange(20))
        np.testing.assert_allclose(tracks[0]["bbox"][4], box[0, :4])

    def test_small_faces_make_no_track(self):
        box = np.array([[50.0, 40.0, 90.0, 80.0, 0.99]])  # 40 px
        assert track_faces([box] * 10) == []

    def test_crop_is_224_px_bgr_and_pads_grey(self):
        frames = np.zeros((15, 256, 256, 3), dtype=np.uint8)
        frames[..., 0] = 255  # red in RGB
        boxes = np.tile([28.0, 20.0, 228.0, 236.0], (15, 1))
        crops = crop_track(frames, boxes)
        assert crops.shape == (15, SYNC_CONFIG.CROP_SIZE, SYNC_CONFIG.CROP_SIZE, 3)
        assert tuple(crops[0, 112, 112]) == (0, 0, 255)  # red in BGR
        assert tuple(crops[0, -1, 0]) == (SYNC_CONFIG.CROP_PAD_VALUE,) * 3  # below the frame: grey


# --------------------------------------------------------------------------- media and clips

def test_lossless_video_round_trip(tmp_path):
    rng = np.random.RandomState(0)
    frames = rng.randint(0, 256, (12, 32, 48, 3)).astype(np.uint8)
    audio = (rng.randn(12 * SAMPLES_PER_FRAME) * 2000).astype(np.int16)
    path = write_video(tmp_path / "v.mkv", frames, 25.0, audio)
    decoded, fps = read_video(path)
    assert fps == 25.0
    np.testing.assert_array_equal(decoded, frames)
    np.testing.assert_array_equal(read_audio(path), audio)
    with pytest.raises(ValueError, match="mkv"):
        write_video(tmp_path / "v.mp4", frames, 25.0, audio)


def _grey(stem: int) -> int:
    """The grey level of frame `stem` of a fake clip."""
    return 50 + 10 * stem


def _fake_clip(directory: Path, source_indices, n_source: int, av_offset: Optional[int] = 0) -> Path:
    """A prepared clip of flat grey frames (_grey(stem)) whose source audio holds ten times
    each source frame's number, with av_offset recorded as its audio-video offset (None:
    not recorded)."""
    (directory / FILES.FRAMES_DIR).mkdir(parents=True)
    (directory / FILES.LANDMARKS_DIR).mkdir()
    for stem in range(len(source_indices)):
        Image.fromarray(np.full((256, 256, 3), _grey(stem), dtype=np.uint8)).save(
            directory / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(stem))
    lm = np.tile(_face_landmarks(), (len(source_indices), 1, 1))
    np.save(directory / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE, lm)
    np.save(directory / FILES.LANDMARKS_DIR / FILES.SOURCE_INDICES_FILE, np.asarray(source_indices))
    np.save(directory / FILES.LANDMARKS_DIR / "blendshapes.npy",
            np.arange(len(source_indices) * 52, dtype=np.float32).reshape(-1, 52))
    audio = np.repeat(np.arange(n_source, dtype=np.int16) * 10, SAMPLES_PER_FRAME)
    sf.write(directory / "source.wav", audio, SYNC_CONFIG.SAMPLE_RATE, subtype="PCM_16")
    source = str(directory / "source.wav")
    (directory / FILES.METADATA_FILE).write_text(json.dumps({
        "face_size": CONFIG.DEFAULT_FACE_SIZE,
        "video_sources": [source],
        "processing_stats": {source: {
            "effective_fps": 25.0, "original_fps": 25.0, "processed_frames": len(source_indices),
            "first_frame": 0, "source_index_offset": 0,
            "av_offset_frames": av_offset, "av_offset_method": "manual",
        }},
    }))
    return directory


class TestClip:
    def test_audio_follows_the_kept_frames(self, tmp_path):
        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2, 5, 6, 7], 8), with_blendshapes=True)
        assert len(clip) == 6
        assert clip.gaps() == [3]
        per_frame = clip.audio.reshape(6, SAMPLES_PER_FRAME)
        np.testing.assert_array_equal(per_frame[:, 0], np.array([0, 1, 2, 5, 6, 7]) * 10)
        assert np.all(per_frame == per_frame[:, :1])
        assert clip.frames[4, 0, 0, 0] == _grey(4)
        assert clip.blendshapes.shape == (6, 52)

    def test_head_keeps_frames_and_audio_together(self, tmp_path):
        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2, 5, 6, 7], 8)).head(4)
        assert len(clip) == 4 and len(clip.audio) == 4 * SAMPLES_PER_FRAME
        assert clip.audio[-1] == 50

    def test_other_frame_rates_are_refused(self, tmp_path):
        directory = _fake_clip(tmp_path / "c", [0, 1], 2)
        meta = json.loads((directory / FILES.METADATA_FILE).read_text())
        for stats in meta["processing_stats"].values():
            stats["effective_fps"] = 29.97
        (directory / FILES.METADATA_FILE).write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="25 fps"):
            load_clip(directory)

    def test_blendshapes_are_required_when_asked_for(self, tmp_path):
        directory = _fake_clip(tmp_path / "c", [0, 1], 2)
        (directory / FILES.LANDMARKS_DIR / "blendshapes.npy").unlink()
        with pytest.raises(FileNotFoundError, match="extract_blendshapes"):
            load_clip(directory, with_blendshapes=True)

    def test_the_recorded_offset_moves_each_frames_audio(self, tmp_path):
        """Audio 2 frames late (offset -2): frame k gets the audio of source frame k + 2, and
        the last two frames, whose audio would lie past the track's end, are left out."""
        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2, 5, 6, 7], 8, av_offset=-2), with_blendshapes=True)
        np.testing.assert_array_equal(clip.stems, [0, 1, 2, 3])
        per_frame = clip.audio.reshape(len(clip), SAMPLES_PER_FRAME)
        np.testing.assert_array_equal(per_frame[:, 0], (np.array([0, 1, 2, 5]) + 2) * 10)
        assert np.all(per_frame == per_frame[:, :1])
        assert clip.frames[3, 0, 0, 0] == _grey(3) and clip.blendshapes.shape == (4, 52)

    def test_audio_early_leaves_out_the_first_frames(self, tmp_path):
        """Audio 1 frame early (offset +1): frame k gets source frame k - 1's audio, and the
        first frame has none."""
        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2, 3], 4, av_offset=1), max_frames=2)
        np.testing.assert_array_equal(clip.stems, [1, 2])
        np.testing.assert_array_equal(clip.audio.reshape(2, SAMPLES_PER_FRAME)[:, 0], [0, 10])

    def test_an_unrecorded_offset_raises_with_the_audio_command(self, tmp_path):
        with pytest.raises(ValueError, match="--audio-only"):
            load_clip(_fake_clip(tmp_path / "c", [0, 1], 2, av_offset=None))

    def test_audio_much_shorter_than_the_frames_raises(self, tmp_path):
        """More frames without audio than the offset and an AAC tail explain."""
        directory = _fake_clip(tmp_path / "c", list(range(10)), 10 - 1 - CONFIG.MAX_AUDIO_SHORTFALL_FRAMES)
        with pytest.raises(ValueError, match="have no audio"):
            load_clip(directory)


# --------------------------------------------------------------------------- Stage 1 inputs

class _RecordingEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.calls = []

    def forward(self, blendshapes, frames, mask):
        self.calls.append((blendshapes.clone(), frames.clone(), mask.clone()))
        return blendshapes[:, :4]


class _MaskedPassThrough(torch.nn.Module):
    """An 'editor' that returns its masked input, and records the references it gets."""
    z_lips_dim = 4
    editor_mask = EditorMask.landmarks()

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.references = []

    def forward(self, target_masked, reference, z_lips):
        self.references.append(reference.clone())
        return target_masked


class TestStage1Inputs:
    def test_the_editor_gets_the_training_inputs(self, tmp_path):
        from flash_lips.scripts.evaluation.stage1 import reference_choice, run_editor, self_driver

        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2, 3, 4], 5), with_blendshapes=True)
        mouth, _ = M.masks_of(clip.landmarks, (256, 256))
        pool = np.stack([np.full((256, 256, 3), 200 + i, dtype=np.uint8) for i in range(3)])
        encoder, editor = _RecordingEncoder(), _MaskedPassThrough()
        out = run_editor(encoder, editor, clip, self_driver(clip), pool, "stage1", batch_size=2)

        # The masked frame: the clip frame times (1 - mouth mask)
        expected = np.round(clip.frames * (1.0 - mouth[..., None]))
        np.testing.assert_allclose(out, expected, atol=1)
        assert np.all(out[mouth > 0.99] == 0) and np.all(out[mouth < 0.01] == clip.frames[mouth < 0.01])
        # z_lips from the driving frame's blendshapes, its unmasked frame and its mouth mask
        blend = torch.cat([c[0] for c in encoder.calls]).numpy()
        np.testing.assert_array_equal(blend, clip.blendshapes)
        frames = torch.cat([c[1] for c in encoder.calls])
        assert torch.allclose(frames[3, :, 0, 0], torch.full((3,), _grey(3) / 255.0))
        masks = torch.cat([c[2] for c in encoder.calls])[:, 0].numpy()
        np.testing.assert_array_equal(masks, mouth)
        # One reference per frame from the pool, drawn with the dataset's seed
        refs = torch.cat(editor.references)[:, 0, 0, 0].numpy()
        np.testing.assert_allclose(refs * 255, 200 + reference_choice(5, 3), atol=1e-3)

    def test_a_lipschange_editor_gets_the_whole_frame(self, tmp_path):
        from flash_lips.scripts.evaluation.stage1 import run_editor, self_driver

        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2, 3, 4], 5), with_blendshapes=True)
        pool = np.stack([np.full((256, 256, 3), 200 + i, dtype=np.uint8) for i in range(3)])
        out = run_editor(_RecordingEncoder(), _MaskedPassThrough(), clip, self_driver(clip), pool,
                         "lipschange", batch_size=2)
        np.testing.assert_allclose(out, clip.frames, atol=1)

    def test_an_unknown_editor_type_is_refused(self, tmp_path):
        from flash_lips.scripts.evaluation.stage1 import run_editor, self_driver

        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2], 3), with_blendshapes=True)
        pool = np.zeros((1, 256, 256, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="editor_type"):
            run_editor(_RecordingEncoder(), _MaskedPassThrough(), clip, self_driver(clip), pool, "masked")

    def test_the_blanked_reference_is_the_editors_masked_input(self, tmp_path):
        from flash_lips.scripts.evaluation.stage1 import REFERENCE_BLANKED, run_editor, self_driver

        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2, 3, 4], 5), with_blendshapes=True)
        mouth, _ = M.masks_of(clip.landmarks, (256, 256))
        pool = np.stack([np.full((256, 256, 3), 200 + i, dtype=np.uint8) for i in range(3)])
        editor = _MaskedPassThrough()
        out = run_editor(_RecordingEncoder(), editor, clip, self_driver(clip), pool, "stage1", batch_size=2,
                         reference_mode=REFERENCE_BLANKED)
        refs = torch.cat(editor.references).permute(0, 2, 3, 1).numpy()
        assert len(refs) == len(clip)
        np.testing.assert_allclose(refs * 255, clip.frames * (1.0 - mouth[..., None]), atol=1e-3)
        np.testing.assert_allclose(out, np.round(refs * 255), atol=1)  # the input the editor passed through

    def test_the_pool_reference_is_the_default(self, tmp_path):
        from flash_lips.scripts.evaluation.stage1 import REFERENCE_POOL, run_editor, self_driver

        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2, 3, 4], 5), with_blendshapes=True)
        pool = np.stack([np.full((256, 256, 3), 200 + i, dtype=np.uint8) for i in range(3)])
        default, pooled = _MaskedPassThrough(), _MaskedPassThrough()
        run_editor(_RecordingEncoder(), default, clip, self_driver(clip), pool, "stage1", batch_size=2)
        run_editor(_RecordingEncoder(), pooled, clip, self_driver(clip), pool, "stage1", batch_size=2,
                   reference_mode=REFERENCE_POOL)
        assert torch.equal(torch.cat(default.references), torch.cat(pooled.references))

    def test_a_lipschange_editor_takes_no_blanked_reference(self, tmp_path):
        from flash_lips.scripts.evaluation.stage1 import REFERENCE_BLANKED, run_editor, self_driver

        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2], 3), with_blendshapes=True)
        pool = np.zeros((1, 256, 256, 3), dtype=np.uint8)
        editor = _MaskedPassThrough()
        with pytest.raises(ValueError, match="lipschange"):
            run_editor(_RecordingEncoder(), editor, clip, self_driver(clip), pool, "lipschange",
                       reference_mode=REFERENCE_BLANKED)
        assert editor.references == []

    def test_an_unknown_reference_mode_is_refused(self, tmp_path):
        from flash_lips.scripts.evaluation.stage1 import REFERENCE_MODES, run_editor, self_driver
        from flash_lips.scripts.training.training_strategy import CROSS_REFERENCE_VISIBLE

        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2], 3), with_blendshapes=True)
        pool = np.zeros((1, 256, 256, 3), dtype=np.uint8)
        unknown = CROSS_REFERENCE_VISIBLE  # training's other cross reference, not one the check takes
        assert unknown not in REFERENCE_MODES
        with pytest.raises(ValueError, match="reference_mode"):
            run_editor(_RecordingEncoder(), _MaskedPassThrough(), clip, self_driver(clip), pool, "stage1",
                       reference_mode=unknown)

    def test_a_shifted_driver_moves_mouth_and_audio_together(self, tmp_path):
        from flash_lips.scripts.evaluation.stage1 import shifted_driver

        clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2, 3, 4, 5], 6), with_blendshapes=True)
        driver = shifted_driver(clip, 2)
        assert driver.frames[0, 0, 0, 0] == _grey(2)
        np.testing.assert_array_equal(driver.blendshapes[0], clip.blendshapes[2])
        assert driver.audio[0] == clip.audio[2 * SAMPLES_PER_FRAME]
        assert driver.frames[-1, 0, 0, 0] == _grey(1)  # wraps round


# --------------------------------------------------------------------------- audio-driven adapter

class _ZLipsRecorder(_MaskedPassThrough):
    """_MaskedPassThrough that also records the z_lips it gets."""

    def __init__(self):
        super().__init__()
        self.z_lips = []

    def forward(self, target_masked, reference, z_lips):
        self.z_lips.append(z_lips.clone())
        return super().forward(target_masked, reference, z_lips)


def test_the_audio_adapter_edits_the_clip_as_stage1_does(tmp_path, monkeypatch):
    """With Stage 2's z_lips equal to the encoder's, the audio-driven render is the Stage 1
    self-driven render: the same frames, masks and references."""
    a2v = pytest.importorskip("flash_lips.scripts.inference.audio_to_video")
    from flash_lips.scripts.evaluation.audio_driven import render_clip
    from flash_lips.scripts.evaluation.stage1 import driver_z_lips, run_editor, self_driver

    clip = load_clip(_fake_clip(tmp_path / "c", [0, 1, 2, 5, 6], 7), with_blendshapes=True)
    pool = np.stack([np.full((256, 256, 3), 200 + i, dtype=np.uint8) for i in range(3)])
    encoder = _RecordingEncoder()
    z_lips = driver_z_lips(encoder, self_driver(clip), torch.device("cpu"), 2, False, None)
    seen = {}

    def fake_predict(audio_pipeline, waveform, seed=0, **kwargs):
        seen.update(waveform=waveform, seed=seed)
        return z_lips

    monkeypatch.setattr(a2v, "predict_z_lips", fake_predict)
    stage1_editor, audio_editor = _ZLipsRecorder(), _ZLipsRecorder()
    expected = run_editor(encoder, stage1_editor, clip, self_driver(clip), pool, "stage1", batch_size=2)
    models = a2v.InferenceModels(audio_pipeline=None, visual_editor=audio_editor, editor_type="stage1")
    frames = render_clip(models, clip, clip.audio, pool, batch_size=2)

    np.testing.assert_array_equal(frames, expected)
    torch.testing.assert_close(torch.cat(audio_editor.z_lips), torch.cat(stage1_editor.z_lips))
    torch.testing.assert_close(torch.cat(audio_editor.references), torch.cat(stage1_editor.references))
    np.testing.assert_allclose(seen["waveform"], clip.audio / 32768.0)
    with pytest.raises(ValueError, match="samples"):
        render_clip(models, clip, clip.audio[:-1], pool)


# --------------------------------------------------------------------------- the trainer's hook

class _TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Linear(4, 4)

    def forward(self, blendshapes, frames, mask):
        return self.mlp(blendshapes)


class _TinyEditor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lips = torch.nn.Linear(4, 3)

    def forward(self, reference, z_lips):
        return reference + self.lips(z_lips)[:, :, None, None]


class _TinyStrategy(TrainingStrategy):
    def compute_losses(self, **unused):
        raise AssertionError("train_epoch is stubbed")

    def get_description(self):
        return "tiny"


class _Scalars:
    def __init__(self):
        self.scalars = {}

    def add_scalar(self, tag, value, step):
        self.scalars.setdefault(tag, {})[step] = value

    def close(self):
        pass


class TestTrainerSyncHook:
    """Stage1Trainer.train() with stubbed epochs, loss validations and saves, and a scripted
    sync validation: when it runs, what is logged, and which checkpoints are *_best_sync."""

    def _run(self, tmp_path, monkeypatch, n, epochs, live_sync, ema_sync, use_ema=True):
        from flash_lips.scripts.training import stage1_trainer
        from flash_lips.scripts.training.stage1_trainer import Stage1Trainer

        live_sync, ema_sync = iter(live_sync), iter(ema_sync)
        calls = []

        class ScriptedSync:
            ground_truth = {"sync_c": 8.0}

            def __call__(self, lips_encoder, visual_editor):
                ema = visual_editor is not trainer.visual_editor
                calls.append((trainer.current_epoch, "ema" if ema else "live"))
                return {"sync_c": next(ema_sync if ema else live_sync), "opening_ratio": 0.5,
                        "opening_corr_reference": 0.1, "cross_sync_c": 4.0, "cross_opening_std_ratio": 0.7,
                        "cross_opening_corr": 0.6, "cross_opening_corr_edited": 0.3,
                        "cross_opening_corr_reference": 0.2, "cross_width_corr": 0.5}

        encoder, editor = _TinyEncoder(), _TinyEditor()
        trainer = Stage1Trainer(
            encoder, editor, criterion=torch.nn.Identity(),
            optimizer=torch.optim.AdamW(list(encoder.parameters()) + list(editor.parameters())),
            device=torch.device("cpu"), output_dir=tmp_path, training_strategy=_TinyStrategy(),
            use_amp=False, use_ema=use_ema, total_epochs=epochs, val_every_n_epochs=n,
            sync_validation=ScriptedSync(),
        )
        trainer.writer.close()
        trainer.writer = _Scalars()
        trainer.train_epoch = lambda loader: {"total": 0.0, "l1_pixel_masked": 0.0}
        trainer.validate = lambda loader: {"total": 1.0, "l1_pixel_masked": 0.0}
        trainer.validate_ema = lambda loader: {"total": 1.0}
        saves = []

        def record(model, optimizer, epoch, output_dir, filename, extra_state=None):
            saves.append((epoch, filename, extra_state))

        monkeypatch.setattr(stage1_trainer, "save_flashlips_encoder", record)
        monkeypatch.setattr(stage1_trainer, "save_visual_editor", record)
        trainer.train(None, None, epochs=epochs)
        return trainer, calls, saves

    def test_it_runs_on_the_validation_epochs_for_both_models(self, tmp_path, monkeypatch):
        _, calls, _ = self._run(tmp_path, monkeypatch, n=3, epochs=7, live_sync=[1.0] * 3, ema_sync=[1.0] * 3)
        assert calls == [(2, "live"), (2, "ema"), (5, "live"), (5, "ema"), (6, "live"), (6, "ema")]

    def test_the_best_sync_checkpoints_follow_the_highest_sync_c(self, tmp_path, monkeypatch):
        # Validated epochs 1, 3, 5: live best at 1 then 3, EMA best at 1 then 5
        trainer, _, saves = self._run(
            tmp_path, monkeypatch, n=2, epochs=6, live_sync=[2.0, 5.0, 4.0], ema_sync=[3.0, 1.0, 6.0],
        )
        best = [(epoch, name) for epoch, name, _ in saves if name.endswith("_best_sync.pt")]
        assert best == [
            (1, "lips_encoder_best_sync.pt"), (1, "visual_editor_best_sync.pt"),
            (1, "lips_encoder_ema_best_sync.pt"), (1, "visual_editor_ema_best_sync.pt"),
            (3, "lips_encoder_best_sync.pt"), (3, "visual_editor_best_sync.pt"),
            (5, "lips_encoder_ema_best_sync.pt"), (5, "visual_editor_ema_best_sync.pt"),
        ]
        assert (trainer.best_sync_c, trainer.best_ema_sync_c) == (5.0, 6.0)
        state = {(e, name): st for e, name, st in saves}
        assert state[(3, "visual_editor_best_sync.pt")]["sync_metrics"]["sync_c"] == 5.0
        assert state[(5, "visual_editor_ema_best_sync.pt")]["sync_metrics"]["sync_c"] == 6.0
        assert state[(5, "visual_editor_ema_best_sync.pt")]["best_ema_sync_c"] == 6.0
        # Loss-based bests are unchanged by the hook
        assert [(e, n) for e, n, _ in saves if n.endswith("_best.pt")][:2] == [
            (1, "lips_encoder_best.pt"), (1, "visual_editor_best.pt")]

    def test_the_numbers_reach_tensorboard(self, tmp_path, monkeypatch):
        trainer, _, _ = self._run(tmp_path, monkeypatch, n=1, epochs=2, live_sync=[2.0, 3.0], ema_sync=[1.0, 4.0])
        scalars = trainer.writer.scalars
        assert scalars["sync/sync_c"] == {0: 2.0, 1: 3.0}
        assert scalars["sync_ema/sync_c"] == {0: 1.0, 1: 4.0}
        assert scalars["sync/opening_ratio"] == {0: 0.5, 1: 0.5}
        assert scalars["sync/gt_sync_c"] == {0: 8.0, 1: 8.0}
        assert scalars["sync/cross_sync_c"] == {0: 4.0, 1: 4.0}
        assert scalars["sync_ema/cross_opening_corr_edited"] == {0: 0.3, 1: 0.3}
        assert scalars["sync/opening_corr_reference"] == {0: 0.1, 1: 0.1}
        assert scalars["sync_ema/cross_opening_corr_reference"] == {0: 0.2, 1: 0.2}
        assert scalars["sync/cross_width_corr"] == {0: 0.5, 1: 0.5}

    def test_the_log_line_reads_the_reference_in_both_halves(self, tmp_path, monkeypatch, caplog):
        with caplog.at_level("INFO", logger="flash_lips.scripts.training.stage1_trainer"):
            self._run(tmp_path, monkeypatch, n=1, epochs=1, live_sync=[2.0], ema_sync=[1.0])
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(("Sync:", "EMA sync:"))]
        assert len(lines) == 2
        for line in lines:
            assert "Sync-C=" in line and "r with edited frame=0.300" in line
            assert line.count("r with reference=") == 2
            assert "r with reference=0.100; cross:" in line and line.endswith("r with reference=0.200")

    def test_without_ema_only_the_live_models_are_scored(self, tmp_path, monkeypatch):
        _, calls, saves = self._run(
            tmp_path, monkeypatch, n=1, epochs=2, live_sync=[2.0, 1.0], ema_sync=[], use_ema=False,
        )
        assert calls == [(0, "live"), (1, "live")]
        assert {name for _, name, _ in saves if "sync" in name} == {
            "lips_encoder_best_sync.pt", "visual_editor_best_sync.pt"}

    def test_the_base_config_leaves_it_off(self):
        from flash_lips.scripts.training.train_config import load_config
        from flash_lips.scripts.training.train_stage1 import make_sync_validation

        cfg = load_config()
        assert cfg.training.sync_val_clip is None and cfg.training.sync_val_frames > 0
        assert make_sync_validation(cfg, torch.device("cpu")) is None


def test_cross_opening_tells_the_driver_from_the_edited_frame():
    """A cross-driven output scored against the driver (the edited frames' opening rolled
    by the shift), with its correlation with the edited frames' own opening beside it."""
    from flash_lips.scripts.evaluation.validation import cross_opening

    rng = np.random.RandomState(0)
    edited = 0.1 + 0.05 * rng.rand(40)
    follows_driver = cross_opening(np.roll(edited, -20), edited, 20)
    assert follows_driver["opening_ratio"] == pytest.approx(1.0)
    assert follows_driver["opening_std_ratio"] == pytest.approx(1.0)
    assert follows_driver["opening_corr"] == pytest.approx(1.0)
    assert abs(follows_driver["opening_corr_edited"]) < 0.5
    copies_edited = cross_opening(edited, edited, 20)
    assert copies_edited["opening_corr_edited"] == pytest.approx(1.0)
    assert abs(copies_edited["opening_corr"]) < 0.5
    halfway = cross_opening(0.5 * edited + 0.5 * np.roll(edited, -20), edited, 20)
    assert halfway["opening_std_ratio"] < 0.9
    assert 0.4 < halfway["opening_corr"] < 0.9 and 0.4 < halfway["opening_corr_edited"] < 0.9


class TestSyncSummary:
    """The trainer logs sync_summary's line every epoch and watch scripts parse it, so its
    text is pinned here."""

    METRICS = {"sync_c": 7.1234, "opening_ratio": 0.8, "opening_corr_reference": 0.1, "cross_sync_c": 4.5,
               "cross_opening_std_ratio": 0.7, "cross_opening_corr": 0.6, "cross_opening_corr_edited": 0.3,
               "cross_opening_corr_reference": -0.2, "cross_width_corr": 0.5}

    def test_the_line_with_the_references_readings(self):
        from flash_lips.scripts.evaluation.validation import sync_summary

        assert sync_summary(self.METRICS) == (
            "Sync-C=7.123, opening ratio=0.800, r with reference=0.100; cross: Sync-C=4.500, spread ratio=0.700, "
            "r=0.600, r with edited frame=0.300, r with reference=-0.200")

    def test_the_line_without_the_references_readings(self):
        from flash_lips.scripts.evaluation.validation import sync_summary

        metrics = {k: v for k, v in self.METRICS.items()
                   if k not in ("opening_corr_reference", "cross_opening_corr_reference")}
        assert sync_summary(metrics) == (
            "Sync-C=7.123, opening ratio=0.800; cross: Sync-C=4.500, spread ratio=0.700, "
            "r=0.600, r with edited frame=0.300")


# The sync check on a synthetic clip and pool: each frame's mouth is a code in its corner
# pixel's red channel, far outside the mouth mask, which the stub FAN reads as the inner-lip
# gap (code / 10 px) and the stub SyncNet as the frame's visual embedding.

SYNC_CHECK_FRAMES = 20  # _fake_clip's grey levels stay within uint8 up to 20 frames


class _CheckFan:
    """FanLandmarks with a face box per frame and the gap read off the corner pixel; a
    frame coded 0 has no face. Records every call."""

    def __init__(self, device=None):
        self.calls = []

    def faces(self, frames):
        missing = [t for t, f in enumerate(frames) if f[0, 0, 0] == 0]
        if missing:
            raise ValueError(f"FAN finds no face in {len(missing)} of {len(frames)} frames ({missing})")
        return np.tile([0.0, 0.0, 256.0, 256.0, 1.0], (len(frames), 1))

    def __call__(self, frames, faces=None):
        self.calls.append((frames, faces))
        return np.stack([_fan_face(f[0, 0, 0] / 10.0) for f in frames])


class _CheckSync:
    """SyncNetScorer whose crops are the frames, whose visual embedding of a 5-frame window
    is its five corner codes, and whose audio embedding is zero."""

    def __init__(self, device=None):
        pass

    def face_track(self, frames):
        return np.zeros((len(frames), 4))

    def track_crops(self, frames, boxes):
        return frames

    def lip_features(self, crops):
        w = SYNC_CONFIG.WINDOW_FRAMES
        codes = crops[:, 0, 0, 0].astype(np.float32)
        return np.stack([codes[i:i + w] for i in range(len(crops) - w)])

    def audio_features(self, audio, n_windows):
        return np.zeros((n_windows, SYNC_CONFIG.WINDOW_FRAMES), dtype=np.float32)


class _CornerEncoder(torch.nn.Module):
    """A lips encoder whose z_lips is the driving frame's corner pixel."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, blendshapes, frames, mask):
        return frames[:, :, 0, 0]


class _CornerEditor(torch.nn.Module):
    """An editor that returns its masked input with the corner pixel's code taken from the
    reference (copy="reference") or from z_lips, the driver's (copy="driver"), and records
    the references it gets."""
    z_lips_dim = 3
    editor_mask = EditorMask.landmarks()

    def __init__(self, copy: str):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.copy = copy
        self.references = []

    def forward(self, source, reference, z_lips):
        self.references.append(reference.clone())
        out = source.clone()
        out[:, 0, 0, 0] = reference[:, 0, 0, 0] if self.copy == "reference" else z_lips[:, 0]
        return out


def _coded_frames(directory: Path, stems, codes) -> None:
    for stem, code in zip(stems, codes):
        frame = np.full((256, 256, 3), 128, dtype=np.uint8)
        frame[0, 0, 0] = code
        Image.fromarray(frame).save(directory / FILES.FRAMES_DIR / FILES.FRAME_PATTERN.format(stem))


def _sync_check_dirs(tmp_path, monkeypatch, pool_codes):
    """A coded clip (random codes) and a character whose reference pool holds frames coded
    pool_codes; the sync check gets the stub FAN and SyncNet. Returns (clip, character)."""
    from flash_lips.scripts.evaluation import validation

    monkeypatch.setattr(validation, "FanLandmarks", _CheckFan)
    monkeypatch.setattr(validation, "SyncNetScorer", _CheckSync)
    n = SYNC_CHECK_FRAMES
    clip_dir = _fake_clip(tmp_path / "clip", list(range(n)), n)
    _coded_frames(clip_dir, range(n), np.random.RandomState(1).randint(20, 120, n))
    character = tmp_path / "character"
    (character / FILES.FRAMES_DIR).mkdir(parents=True)
    stems = [100 + 7 * i for i in range(len(pool_codes))]
    _coded_frames(character, stems, pool_codes)
    pool_file = character / FILES.STAGE1_DIR / FILES.REFERENCE_DIR / FILES.REFERENCE_INDICES_FILE
    pool_file.parent.mkdir(parents=True)
    pool_file.write_text("\n".join(str(s) for s in stems))
    return clip_dir, character


def _sync_check(tmp_path, monkeypatch, pool_codes, **kwargs):
    """The Stage1SyncValidation of _sync_check_dirs' clip and character (kwargs: the
    constructor's)."""
    from flash_lips.scripts.evaluation import validation

    return validation.Stage1SyncValidation(*_sync_check_dirs(tmp_path, monkeypatch, pool_codes), "stage1", **kwargs)


POOL_CODES = (30, 95, 50, 110, 40, 75, 60)


def _gap_opening(codes) -> np.ndarray:
    """The opening the stub FAN reads of frames with these codes."""
    return M.mouth_opening(np.stack([_fan_face(c / 10.0) for c in codes]))


class TestSyncCheckReference:
    def test_a_mouth_pasted_from_the_reference_follows_it(self, tmp_path, monkeypatch):
        check = _sync_check(tmp_path, monkeypatch, POOL_CODES)
        metrics = check(_CornerEncoder(), _CornerEditor("reference"))
        assert metrics["opening_corr_reference"] == pytest.approx(1.0)
        assert metrics["cross_opening_corr_reference"] == pytest.approx(1.0)
        assert abs(metrics["cross_opening_corr"]) < 0.9

    def test_a_mouth_that_follows_the_driver_reads_the_drivers_r_with_the_reference(self, tmp_path, monkeypatch):
        from flash_lips.scripts.evaluation.stage1 import reference_choice

        check = _sync_check(tmp_path, monkeypatch, POOL_CODES)
        metrics = check(_CornerEncoder(), _CornerEditor("driver"))
        assert metrics["opening_corr"] == pytest.approx(1.0) and metrics["cross_opening_corr"] == pytest.approx(1.0)
        # The driver's own r with the references, computed here from the codes
        clip_codes = check.clip.frames[:, 0, 0, 0]
        references = _gap_opening(np.array(POOL_CODES)[reference_choice(SYNC_CHECK_FRAMES, len(POOL_CODES))])
        self_r = np.corrcoef(_gap_opening(clip_codes), references)[0, 1]
        cross_r = np.corrcoef(_gap_opening(np.roll(clip_codes, -check.cross_shift)), references)[0, 1]
        assert abs(self_r) < 0.9 and abs(cross_r) < 0.9
        assert metrics["opening_corr_reference"] == pytest.approx(self_r)
        assert metrics["cross_opening_corr_reference"] == pytest.approx(cross_r)
        assert check.ground_truth["opening_corr_reference"] == pytest.approx(self_r)
        assert check.ground_truth["cross_opening_corr_reference"] == pytest.approx(cross_r)

    def test_the_references_are_those_run_editor_gives_the_editor(self, tmp_path, monkeypatch):
        check = _sync_check(tmp_path, monkeypatch, POOL_CODES)
        editor = _CornerEditor("driver")
        check(_CornerEncoder(), editor)
        given = (torch.cat(editor.references)[:, 0, 0, 0] * 255).round().numpy()
        assert len(given) == 2 * SYNC_CHECK_FRAMES  # self-driven, then cross-driven
        for half in (given[:SYNC_CHECK_FRAMES], given[SYNC_CHECK_FRAMES:]):
            np.testing.assert_allclose(check.reference_opening, _gap_opening(half))

    def test_the_pool_is_read_once_in_its_own_face_boxes(self, tmp_path, monkeypatch):
        check = _sync_check(tmp_path, monkeypatch, POOL_CODES)
        pool_calls = [faces for frames, faces in check.fan.calls if frames is check.references]
        assert len(pool_calls) == 1 and len(pool_calls[0]) == len(POOL_CODES)
        np.testing.assert_allclose(check.reference_pool_opening, _gap_opening(POOL_CODES))
        before = len(check.fan.calls)
        check(_CornerEncoder(), _CornerEditor("driver"))
        assert len(check.fan.calls) == before + 2  # the two outputs only
        assert all(faces is check.fan_faces for _, faces in check.fan.calls[before:])

    def test_a_pool_frame_without_a_face_fails_the_check(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="reference pool.*no face"):
            _sync_check(tmp_path, monkeypatch, (30, 0, 50))

    def test_references_of_one_opening_fail_the_check(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="same mouth opening"):
            _sync_check(tmp_path, monkeypatch, (60, 60, 60))


REFERENCE_KEYS = {"opening_corr_reference", "cross_opening_corr_reference"}


class TestSyncCheckBlankedReference:
    def test_the_editor_gets_its_masked_input_as_the_reference(self, tmp_path, monkeypatch):
        from flash_lips.scripts.evaluation.stage1 import REFERENCE_BLANKED

        check = _sync_check(tmp_path, monkeypatch, POOL_CODES, reference_mode=REFERENCE_BLANKED)
        editor = _CornerEditor("driver")
        check(_CornerEncoder(), editor)
        # The corner pixel lies outside the mouth mask: the masked input keeps the frame's code
        given = (torch.cat(editor.references)[:, 0, 0, 0] * 255).round().numpy()
        assert len(given) == 2 * SYNC_CHECK_FRAMES  # self-driven, then cross-driven
        for half in (given[:SYNC_CHECK_FRAMES], given[SYNC_CHECK_FRAMES:]):
            np.testing.assert_array_equal(half, check.clip.frames[:, 0, 0, 0])
        # The masked input: its mouth is zeroed
        mouth, _ = M.masks_of(check.clip.landmarks, (256, 256))
        self_driven = torch.cat(editor.references)[:SYNC_CHECK_FRAMES].permute(0, 2, 3, 1)
        assert torch.all(self_driven[torch.from_numpy(mouth > 0.99)] == 0)

    def test_the_readings_against_the_reference_are_left_out(self, tmp_path, monkeypatch):
        from flash_lips.scripts.evaluation import validation
        from flash_lips.scripts.evaluation.stage1 import REFERENCE_BLANKED

        clip_dir, character = _sync_check_dirs(tmp_path, monkeypatch, POOL_CODES)
        pooled = validation.Stage1SyncValidation(clip_dir, character, "stage1")
        blanked = validation.Stage1SyncValidation(clip_dir, character, "stage1", reference_mode=REFERENCE_BLANKED)
        assert blanked.reference_mode == REFERENCE_BLANKED
        assert blanked.reference_opening is None and blanked.reference_pool_opening is None
        assert set(blanked.ground_truth) == set(pooled.ground_truth) - REFERENCE_KEYS
        assert not any(frames is blanked.references for frames, _ in blanked.fan.calls)  # the pool is not read
        metrics = blanked(_CornerEncoder(), _CornerEditor("driver"))
        assert set(metrics) == set(pooled(_CornerEncoder(), _CornerEditor("driver"))) - REFERENCE_KEYS
        assert "r with reference" not in validation.sync_summary(metrics)

    def test_a_check_built_with_the_pool_scores_the_blanked_reference_too(self, tmp_path, monkeypatch):
        from flash_lips.scripts.evaluation import validation
        from flash_lips.scripts.evaluation.stage1 import REFERENCE_BLANKED, REFERENCE_POOL

        clip_dir, character = _sync_check_dirs(tmp_path, monkeypatch, POOL_CODES)
        pooled = validation.Stage1SyncValidation(clip_dir, character, "stage1")
        blanked = validation.Stage1SyncValidation(clip_dir, character, "stage1", reference_mode=REFERENCE_BLANKED)
        assert pooled.reference_mode == REFERENCE_POOL
        editor = _CornerEditor("reference")
        assert pooled(_CornerEncoder(), editor, REFERENCE_BLANKED) == pytest.approx(
            blanked(_CornerEncoder(), _CornerEditor("reference")), nan_ok=True)
        # The pool's reference is still the check's own
        assert pooled(_CornerEncoder(), editor)["opening_corr_reference"] == pytest.approx(1.0)
        # A check built with the blanked reference has not read the pool's openings
        with pytest.raises(ValueError, match="pool's openings"):
            blanked(_CornerEncoder(), editor, REFERENCE_POOL)

    def test_references_of_one_opening_do_not_matter(self, tmp_path, monkeypatch):
        from flash_lips.scripts.evaluation.stage1 import REFERENCE_BLANKED

        check = _sync_check(tmp_path, monkeypatch, (60, 60, 60), reference_mode=REFERENCE_BLANKED)
        assert check(_CornerEncoder(), _CornerEditor("driver"))["opening_corr"] == pytest.approx(1.0)

    def test_a_lipschange_editor_takes_no_blanked_reference(self, tmp_path):
        from flash_lips.scripts.evaluation import validation
        from flash_lips.scripts.evaluation.stage1 import REFERENCE_BLANKED

        with pytest.raises(ValueError, match="lipschange"):
            validation.Stage1SyncValidation(tmp_path, tmp_path, "lipschange", reference_mode=REFERENCE_BLANKED)

    def test_an_unknown_reference_mode_is_refused(self, tmp_path, monkeypatch):
        from flash_lips.scripts.evaluation import validation
        from flash_lips.scripts.training.training_strategy import CROSS_REFERENCE_VISIBLE

        with pytest.raises(ValueError, match="reference_mode"):
            validation.Stage1SyncValidation(tmp_path, tmp_path, "stage1", reference_mode=CROSS_REFERENCE_VISIBLE)
        check = _sync_check(tmp_path, monkeypatch, POOL_CODES)
        with pytest.raises(ValueError, match="reference_mode"):
            check(_CornerEncoder(), _CornerEditor("driver"), CROSS_REFERENCE_VISIBLE)


class TestSyncCheckShapeAndMotion:
    def test_a_mouth_that_follows_the_driver_matches_it_and_not_the_edited_frame(self, tmp_path, monkeypatch):
        check = _sync_check(tmp_path, monkeypatch, POOL_CODES)
        metrics = check(_CornerEncoder(), _CornerEditor("driver"))
        for prefix in ("", "cross_"):
            for key, expected in (("width_corr", 1.0), ("width_std_ratio", 1.0), ("aspect_corr", 1.0),
                                  ("area_ratio", 1.0), ("area_corr", 1.0), ("contour", 0.0),
                                  ("velocity_std_ratio", 1.0), ("velocity_corr", 1.0), ("lag", 0.0),
                                  ("peak_ratio", 1.0), ("sync_visual", 0.0)):
                assert metrics[prefix + key] == pytest.approx(expected, abs=1e-9), prefix + key
        # Against the edited frame, a different moment, the cross-driven mouth reads apart
        assert metrics["cross_width_corr_edited"] < 0.9 and metrics["cross_contour_edited"] > 0.1
        assert metrics["cross_sync_visual_edited"] > 1.0

    def test_the_keys_are_the_harness_metrics_of_fan_and_syncnet(self, tmp_path, monkeypatch):
        from flash_lips.scripts.evaluation.mouth_metrics import LEAK, METRICS

        check = _sync_check(tmp_path, monkeypatch, POOL_CODES)
        metrics = check(_CornerEncoder(), _CornerEditor("driver"))
        fan_and_sync = {k for k, _, _ in METRICS if not k.startswith("mp_")} - {
            "bs_corr", "bs_std_ratio", "flicker_ratio", "teeth_corr", "teeth_ratio", "cavity_corr",
            "cavity_ratio", "lip_de", "ssim_mask"}
        opening = {"sync_c", "sync_d", "sync_offset", "opening_ratio", "opening_std_ratio", "opening_corr",
                   "opening_corr_reference"}
        self_keys = opening | fan_and_sync
        edited = {f"cross_{k}_edited" for k in LEAK if k in fan_and_sync} | {"cross_opening_corr_edited"}
        assert set(metrics) == self_keys | {"cross_" + k for k in self_keys} | edited


def test_the_command_runs_the_check_on_saved_checkpoints(tmp_path, monkeypatch, capsys):
    """python -m flash_lips.scripts.evaluation.validation: the trainer's log line, every
    reading and the JSON, from a lips encoder and a visual editor checkpoint."""
    from types import SimpleNamespace

    from flash_lips.scripts.evaluation import validation
    from flash_lips.scripts.models import flashlips_encoder, visual_editor

    clip_dir, character = _sync_check_dirs(tmp_path, monkeypatch, POOL_CODES)
    loaded = []

    def load(model):
        def loader(path, device=None, load_optimizer=True):
            loaded.append((Path(path).name, str(device), load_optimizer))
            return SimpleNamespace(model=model)
        return loader

    monkeypatch.setattr(visual_editor, "load_checkpoint", load(_CornerEditor("reference")))
    monkeypatch.setattr(flashlips_encoder, "load_flashlips_encoder", load(_CornerEncoder()))
    encoder_path, editor_path = _checkpoint_files(tmp_path, ["ema_best_sync"])
    out = tmp_path / "readings.json"
    validation.main(["--encoder", *encoder_path, "--editor", *editor_path,
                     "--clip", str(clip_dir), "--references", str(character), "--device", "cpu",
                     "--no-amp", "--out", str(out)])
    assert loaded == [("visual_editor_ema_best_sync.pt", "cpu", False), ("lips_encoder_ema_best_sync.pt", "cpu", False)]
    report = json.loads(out.read_text())
    assert report["editor_type"] == "stage1" and report["frames"] == SYNC_CHECK_FRAMES and report["amp"] is False
    (record,) = report["records"]
    assert (record["encoder"], record["editor"]) == (encoder_path[0], editor_path[0])
    printed = capsys.readouterr().out
    assert f"Sync (visual_editor_ema_best_sync.pt, reference {record['reference']}): " \
           f"{validation.sync_summary(record['metrics'])}" in printed
    assert printed.count("r with reference=1.000") == 2  # the editor pastes the reference's mouth
    assert all(key in printed for key in record["metrics"])


def _checkpoint_files(directory: Path, tags):
    """Empty lips encoder and visual editor checkpoint files of these tags (the loaders are
    stubbed): ([encoder paths], [editor paths]) as strings."""
    encoders = [directory / f"lips_encoder_{tag}.pt" for tag in tags]
    editors = [directory / f"visual_editor_{tag}.pt" for tag in tags]
    for path in encoders + editors:
        path.touch()
    return [str(p) for p in encoders], [str(p) for p in editors]


class TestCommandOverCheckpoints:
    """main() over several checkpoint pairs and both references, with stubbed loaders that
    make a fresh model per checkpoint."""

    def _run(self, tmp_path, monkeypatch, pool_codes, references, tags=("ema_epoch004", "ema_epoch009")):
        import weakref
        from types import SimpleNamespace

        from flash_lips.scripts.evaluation import validation
        from flash_lips.scripts.models import flashlips_encoder, visual_editor

        clip_dir, character = _sync_check_dirs(tmp_path, monkeypatch, pool_codes)
        events, alive, builds = [], [], []

        def load(make):
            def loader(path, device=None, load_optimizer=True):
                # The previous pair is freed before the next is loaded
                events.append((Path(path).name, sum(ref() is not None for ref in alive)))
                model = make()
                alive.append(weakref.ref(model))
                return SimpleNamespace(model=model)
            return loader

        class CountedCheck(validation.Stage1SyncValidation):
            def __init__(self, *args, **kwargs):
                builds.append(kwargs["reference_mode"])
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(visual_editor, "load_checkpoint", load(lambda: _CornerEditor("reference")))
        monkeypatch.setattr(flashlips_encoder, "load_flashlips_encoder", load(_CornerEncoder))
        monkeypatch.setattr(validation, "Stage1SyncValidation", CountedCheck)
        encoders, editors = _checkpoint_files(tmp_path, tags)
        out = tmp_path / "readings.json"
        validation.main(["--encoder", *encoders, "--editor", *editors, "--clip", str(clip_dir),
                         "--references", str(character), "--reference", *references,
                         "--device", "cpu", "--no-amp", "--out", str(out)])
        return encoders, editors, events, builds, json.loads(out.read_text())

    def test_one_build_scores_every_pair_with_every_reference(self, tmp_path, monkeypatch, capsys):
        from flash_lips.scripts.evaluation.stage1 import REFERENCE_BLANKED, REFERENCE_POOL
        from flash_lips.scripts.evaluation.validation import sync_summary

        references = [REFERENCE_POOL, REFERENCE_BLANKED]
        encoders, editors, events, builds, report = self._run(tmp_path, monkeypatch, POOL_CODES, references)
        assert builds == [REFERENCE_POOL]
        names = [Path(p).name for p in editors]
        assert events == [(names[0], 0), (Path(encoders[0]).name, 1), (names[1], 0), (Path(encoders[1]).name, 1)]
        records = report["records"]
        assert [(r["encoder"], r["editor"], r["reference"]) for r in records] == [
            (encoder, editor, reference) for encoder, editor in zip(encoders, editors) for reference in references]
        assert all(set(r) == {"encoder", "editor", "reference", "metrics", "check_s"} for r in records)
        assert set(report["ground_truth"]) >= REFERENCE_KEYS and report["pool"] == len(POOL_CODES)
        for record in records:
            expected = REFERENCE_KEYS if record["reference"] == REFERENCE_POOL else set()
            assert REFERENCE_KEYS & set(record["metrics"]) == expected
        printed = capsys.readouterr().out
        assert printed.count("Ground truth:") == 1 and "r with reference=" in printed.splitlines()[0]
        for record in records:
            name = Path(record["editor"]).name
            assert f"Sync ({name}, reference {record['reference']}): {sync_summary(record['metrics'])}\n" in printed

    def test_the_blanked_reference_alone_reads_no_reference_openings(self, tmp_path, monkeypatch, capsys):
        """Built with the blanked reference, a pool of one opening is no error."""
        from flash_lips.scripts.evaluation.stage1 import REFERENCE_BLANKED

        _, _, _, builds, report = self._run(tmp_path, monkeypatch, (60, 60, 60), [REFERENCE_BLANKED],
                                            tags=("ema_epoch004",))
        assert builds == [REFERENCE_BLANKED]
        assert not REFERENCE_KEYS & set(report["ground_truth"])
        assert not REFERENCE_KEYS & set(report["records"][0]["metrics"])
        printed = capsys.readouterr().out
        assert printed.splitlines()[0] == f"Ground truth: Sync-C={report['ground_truth']['sync_c']:.3f}"
        assert "r with reference" not in printed

    def test_a_blanked_reference_for_a_lipschange_editor_is_refused_before_the_build(self, tmp_path, monkeypatch):
        from flash_lips.scripts.evaluation import validation
        from flash_lips.scripts.evaluation.stage1 import REFERENCE_BLANKED

        monkeypatch.setattr(validation, "Stage1SyncValidation", None)  # never built
        encoder, editor = tmp_path / "lips_encoder_best.pt", tmp_path / "lipschange_best.pt"
        encoder.touch()
        editor.touch()
        with pytest.raises(ValueError, match="lipschange"):
            validation.main(["--encoder", str(encoder), "--editor", str(editor), "--clip", "c",
                             "--references", "r", "--reference", REFERENCE_BLANKED])

    def test_a_missing_checkpoint_is_refused_before_the_build(self, tmp_path, monkeypatch):
        from flash_lips.scripts.evaluation import validation

        monkeypatch.setattr(validation, "Stage1SyncValidation", None)  # never built
        encoders, editors = _checkpoint_files(tmp_path, ["ema_epoch004"])
        missing = str(tmp_path / "visual_editor_ema_epoch009.pt")
        with pytest.raises(FileNotFoundError, match="visual_editor_ema_epoch009"):
            validation.main(["--encoder", *encoders, *encoders, "--editor", *editors, missing,
                             "--clip", "c", "--references", "r"])


def test_the_command_defaults_to_the_trainers_settings():
    from flash_lips.scripts.evaluation.stage1 import REFERENCE_POOL
    from flash_lips.scripts.evaluation.validation import build_parser
    from flash_lips.scripts.training.train_config import load_config

    cfg = load_config()
    required = ["--encoder", "e.pt", "--editor", "v.pt", "--clip", "c", "--references", "r"]
    args = build_parser().parse_args(required)
    assert args.max_frames == cfg.training.sync_val_frames and args.amp == cfg.performance.amp
    assert args.reference == [REFERENCE_POOL] and args.encoder == [Path("e.pt")] and args.editor == [Path("v.pt")]
    args = build_parser().parse_args(required + ["--max-frames", "100", "--no-amp"])
    assert args.max_frames == 100 and args.amp is False
    with pytest.raises(SystemExit):
        build_parser().parse_args(required[:2])  # the editor, the clip and the references are required


def test_the_command_pairs_encoders_with_editors(capsys):
    from flash_lips.scripts.evaluation.stage1 import REFERENCE_BLANKED, REFERENCE_MODES, REFERENCE_POOL
    from flash_lips.scripts.evaluation.validation import parse_args
    from flash_lips.scripts.training.training_strategy import CROSS_REFERENCE_VISIBLE

    rest = ["--clip", "c", "--references", "r"]
    args = parse_args(["--encoder", "e1.pt", "e2.pt", "--editor", "v1.pt", "v2.pt", *rest,
                       "--reference", REFERENCE_POOL, REFERENCE_BLANKED])
    assert list(zip(args.encoder, args.editor)) == [(Path("e1.pt"), Path("v1.pt")), (Path("e2.pt"), Path("v2.pt"))]
    assert args.reference == [REFERENCE_POOL, REFERENCE_BLANKED] and args.references == Path("r")
    capsys.readouterr()
    with pytest.raises(SystemExit):
        parse_args(["--encoder", "e1.pt", "e2.pt", "--editor", "v1.pt", *rest])
    assert "paired in order" in capsys.readouterr().err
    assert CROSS_REFERENCE_VISIBLE not in REFERENCE_MODES
    with pytest.raises(SystemExit):
        parse_args(["--encoder", "e.pt", "--editor", "v.pt", *rest, "--reference", CROSS_REFERENCE_VISIBLE])


def test_the_check_scores_sync_as_the_harness_does():
    """The check's Sync-C from SyncNet's visual and audio embeddings, each taken apart,
    equals score_crops' of the same crops and audio."""
    from flash_lips.scripts.evaluation.syncnet.scorer import SyncNetScorer, confidence_from_features

    class Net:
        def forward_lip(self, x):  # (B, 3, 5, H, W) -> the five frames' blue values at (0, 0)
            return x[:, 0, :, 0, 0]

        def forward_aud(self, x):  # (B, 1, 13, 20) -> five of its MFCCs
            return x[:, 0, :5, 0]

    scorer = object.__new__(SyncNetScorer)
    scorer.net, scorer.device = Net(), torch.device("cpu")
    rng = np.random.RandomState(3)
    n = 40
    crops = rng.randint(0, 256, (n, 4, 4, 3)).astype(np.uint8)
    audio = (rng.randn(n * SAMPLES_PER_FRAME) * 3000).astype(np.int16)
    visual = scorer.lip_features(crops)
    taken_apart = confidence_from_features(torch.from_numpy(visual),
                                           torch.from_numpy(scorer.audio_features(audio, len(visual))),
                                           SYNC_CONFIG.VSHIFT)
    assert taken_apart == scorer.score_crops(crops, audio)


# --------------------------------------------------------------------------- the mouth's other readings

def _textured_clip(n: int, seed: int = 0) -> HeldOutClip:
    """A clip of n frames of grey noise, each frame at its own contrast, around a real
    face's InsightFace landmarks (so that the editor's masks are those of a face)."""
    rng = np.random.RandomState(seed)
    noise = rng.randint(0, 256, (n, 256, 256, 1)).astype(np.float64)
    contrast = rng.uniform(0.4, 1.0, (n, 1, 1, 1))
    frames = np.clip(np.round(128 + (noise - 128) * contrast), 0, 255).astype(np.uint8).repeat(3, axis=-1)
    return HeldOutClip(
        directory=Path("textured"), stems=np.arange(n), frames=frames,
        landmarks=np.tile(_face_landmarks(), (n, 1, 1)), source_indices=np.arange(n),
        audio=np.zeros(n * SAMPLES_PER_FRAME, dtype=np.int16), blendshapes=None, source_video=Path("textured.mp4"),
        crop=Crop.placed(CONFIG.DEFAULT_FACE_ALIGNMENT, CONFIG.DEFAULT_FACE_SIZE),
    )


def _mp_face(gap: float, mouth_scale: float = 1.0, shift=(0.0, 0.0), width: float = 0.0) -> np.ndarray:
    """478 MediaPipe-ordered points: eyes 60 px apart, inner lips `gap` px apart."""
    return _face(478, MEDIAPIPE_MOUTH_POINTS, gap, mouth_scale, shift, width)


def _blendshapes(gaps: np.ndarray) -> np.ndarray:
    """(T, len(BLENDSHAPES)) mouth blendshapes that follow the inner-lip gap: jawOpen rises
    with it, mouthFunnel falls, the others hold still."""
    names = MOUTH_DETAIL_CONFIG.BLENDSHAPES
    scores = np.full((len(gaps), len(names)), 0.1, dtype=np.float32)
    scores[:, names.index("jawOpen")] = np.asarray(gaps) / 30.0
    scores[:, names.index("mouthFunnel")] = 0.6 - np.asarray(gaps) / 60.0
    return scores


def _with_codes(frames: np.ndarray, fan_codes, mp_codes) -> np.ndarray:
    """The frames with the gap each stub landmarker reads written into the corner pixel,
    far outside the mouth: FAN's in the red channel, MediaPipe's in the green."""
    out = frames.copy()
    out[:, 0, 0, 0] = fan_codes
    out[:, 0, 0, 1] = mp_codes
    return out


class _CodedFan:
    """A FAN that reads the inner-lip gap (code / 10 px) from each frame's corner pixel,
    and records the frames it is given."""

    def __init__(self):
        self.calls = []

    def __call__(self, frames):
        self.calls.append(frames)
        return np.stack([_fan_face(f[0, 0, 0] / 10.0) for f in frames])


class _SharpnessFan(_CodedFan):
    """A FAN that reads a softer mouth as a closing one: the inner-lip gap follows the
    frame's mean squared Laplacian over `region` (H, W)."""

    def __init__(self, region: np.ndarray):
        super().__init__()
        self.region = region

    def __call__(self, frames):
        self.calls.append(frames)
        return np.stack([_fan_face(M.mouth_sharpness(f[None], self.region[None]) / 50000.0) for f in frames])


class _CodedMediaPipe:
    """A MediaPipe that reads the inner-lip gap (code / 10 px) from each frame's corner
    pixel's green channel, with blendshapes that follow it (_blendshapes)."""

    def read(self, frames):
        from flash_lips.scripts.evaluation.landmarks import MediaPipeReading

        gaps = frames[:, 0, 0, 1] / 10.0
        return MediaPipeReading(np.stack([_mp_face(g) for g in gaps]), _blendshapes(gaps),
                                MOUTH_DETAIL_CONFIG.BLENDSHAPES)

    def __call__(self, frames):
        return self.read(frames).points


class _StubSync:
    """SyncNet with fixed scores, whose face crops are the frames and whose visual embedding
    of a 5-frame window is the five frames' FAN codes (the corner pixel's red channel)."""

    def face_crops(self, frames):
        return frames

    def score_crops(self, crops, audio):
        from flash_lips.scripts.evaluation.syncnet import SyncScore

        return SyncScore(lse_c=8.0, lse_d=6.0, offset=0, windows=len(crops) - SYNC_CONFIG.WINDOW_FRAMES + 1)

    def score(self, frames, audio):
        return self.score_crops(self.face_crops(frames), audio)

    def lip_features(self, crops):
        codes = crops[:, 0, 0, 0].astype(np.float32)
        w = SYNC_CONFIG.WINDOW_FRAMES
        if len(crops) <= w:
            raise ValueError(f"{len(crops)} frames have no {w}-frame window")
        return np.stack([codes[i:i + w] for i in range(len(crops) - w)])

    def visual_features(self, frames):
        return self.lip_features(self.face_crops(frames))


class _StubScorers:
    """Scorers with stub landmarkers and SyncNet, and no LPIPS network."""

    def __init__(self, fan):
        self.fan = fan
        self.mediapipe = _CodedMediaPipe()
        self.sync = _StubSync()
        self.lpips = lambda output, target: np.zeros(len(output), dtype=np.float32)


@pytest.fixture(scope="module")
def calibrated():
    """Frames of noise, their mouth masks, the fully blurred region and the calibration."""
    clip = _textured_clip(4)
    mouth, _ = M.masks_of(clip.landmarks, clip.frames.shape[1:3])
    region = M.full_blur_region(mouth)
    return clip.frames, mouth, region, M.blur_calibration(clip.frames, mouth, region)


class TestBlurCalibration:
    def test_the_curve_starts_at_one_and_falls(self, calibrated):
        *_, calibration = calibrated
        assert calibration.sigmas == BLUR_MATCH_CONFIG.SIGMAS
        assert calibration.ratios[0] == 1.0
        assert all(b < a for a, b in zip(calibration.ratios, calibration.ratios[1:]))

    @pytest.mark.parametrize("sigma", [0.5, 0.8, 1.7, 3.0])
    def test_it_recovers_a_known_blur(self, calibrated, sigma):
        from flash_lips.scripts.evaluation.perturbations import blur_mouth

        frames, mouth, region, calibration = calibrated
        ratio = M.mouth_sharpness(blur_mouth(frames, mouth, sigma), region) / calibration.sharpness
        assert calibration.sigma(ratio) == pytest.approx(sigma, abs=0.05)

    def test_as_sharp_or_sharper_is_no_blur(self, calibrated):
        frames, _, region, calibration = calibrated
        assert calibration.sigma(M.mouth_sharpness(frames, region) / calibration.sharpness) == 0.0
        sharper = np.clip(frames.astype(np.int32) * 2 - 128, 0, 255).astype(np.uint8)
        ratio = M.mouth_sharpness(sharper, region) / calibration.sharpness
        assert ratio > 1.0 and calibration.sigma(ratio) == 0.0

    def test_softer_than_the_largest_level_is_not_placed(self, calibrated):
        *_, calibration = calibrated
        assert calibration.sigma(calibration.ratios[-1]) == pytest.approx(BLUR_MATCH_CONFIG.SIGMAS[-1])
        assert calibration.sigma(0.5 * calibration.ratios[-1]) is None

    def test_the_full_blur_region_is_where_the_feather_weight_is_one(self, calibrated):
        from flash_lips.scripts.evaluation.perturbations import feather_weight

        _, mouth, region, _ = calibrated
        assert region.any() and not (region & (mouth <= 0.5)).any()
        assert np.all(np.stack([feather_weight(m) for m in mouth])[region] == 1.0)

    def test_the_clips_sharpness_is_read_on_its_lips(self):
        from flash_lips.scripts.evaluation.score import clip_reference

        clip = _textured_clip(7)
        reference = clip_reference(clip, _StubScorers(_CodedFan()))
        mouth, lips = M.masks_of(clip.landmarks, clip.frames.shape[1:3])
        np.testing.assert_array_equal(reference.sharpness_masks, (lips > 0.5) & M.full_blur_region(mouth))
        # On a real face the lips lie in the part of the mouth mask the blur reaches in full
        assert reference.sharpness_masks.sum() == (lips > 0.5).sum() > 0

    def test_a_fixed_mask_editor_moves_the_seam_but_not_the_blur_matching(self):
        """The seam is the edge of the scored editor's mask; the blur matching stays on the
        frames' landmark masks, so its readings compare across editors."""
        from flash_lips.scripts.evaluation.score import clip_reference

        clip = _textured_clip(7)
        landmark = clip_reference(clip, _StubScorers(_CodedFan()))
        region = np.zeros(clip.frames.shape[1:3], dtype=bool)
        region[140:, 20:236] = True
        fixed = clip_reference(clip, _StubScorers(_CodedFan()), EditorMask.fixed(region))

        np.testing.assert_array_equal(landmark.editor_masks, landmark.mouth_masks)
        np.testing.assert_array_equal(fixed.editor_masks, np.broadcast_to(region, fixed.editor_masks.shape))
        np.testing.assert_array_equal(fixed.mouth_masks, landmark.mouth_masks)
        np.testing.assert_array_equal(fixed.sharpness_masks, landmark.sharpness_masks)
        assert fixed.blur.ratios == landmark.blur.ratios

    def test_a_mouth_without_texture_cannot_be_calibrated(self, calibrated):
        _, mouth, region, _ = calibrated
        with pytest.raises(ValueError, match="no texture"):
            M.blur_calibration(np.full((len(mouth), 256, 256, 3), 128, dtype=np.uint8), mouth, region)


class TestMouthReadings:
    def test_the_matched_numbers_use_the_target_blurred_to_the_outputs_sharpness(self):
        """A FAN that reads blur as closing: an output that is only a blurred truth reads
        muted against the truth, and as open as the truth blurred to its sharpness."""
        from flash_lips.scripts.evaluation.perturbations import blur_mouth
        from flash_lips.scripts.evaluation.score import clip_reference, score_output

        clip = _textured_clip(6)
        mouth, _ = M.masks_of(clip.landmarks, clip.frames.shape[1:3])
        fan = _SharpnessFan(M.full_blur_region(mouth)[0])
        scorers = _StubScorers(fan)
        reference = clip_reference(clip, scorers)
        output = blur_mouth(clip.frames, reference.mouth_masks, 0.8)
        report = score_output(output, clip.audio, clip, reference, scorers, self_driven=True)

        matched = report["mouth_blur_matched"]
        assert matched["blur_sigma"] == pytest.approx(0.8, abs=0.05)
        np.testing.assert_array_equal(fan.calls[-1], blur_mouth(clip.frames, reference.mouth_masks,
                                                                matched["blur_sigma"]))
        assert report["mouth"]["opening_ratio"] < 0.5
        assert matched["opening_ratio"] == pytest.approx(1.0, abs=0.05)
        assert matched["opening_corr"] > 0.99 and "lmd" in matched

    def test_the_ground_truth_against_itself(self):
        from flash_lips.scripts.evaluation.score import clip_reference, ground_truth_report, score_output

        rng = np.random.RandomState(1)
        clip = _textured_clip(8)
        clip.frames = _with_codes(clip.frames, rng.randint(20, 200, 8), rng.randint(20, 200, 8))
        scorers = _StubScorers(_CodedFan())
        reference = clip_reference(clip, scorers)
        report = score_output(clip.frames, clip.audio, clip, reference, scorers, self_driven=True)
        matched, mediapipe = report["mouth_blur_matched"], report["mouth_mediapipe"]
        assert matched["blur_sigma"] == 0.0 and matched["sharpness_ratio"] == 1.0
        assert matched["opening_ratio"] == pytest.approx(1.0) and matched["opening_corr"] == pytest.approx(1.0)
        assert matched["lmd"] == pytest.approx(0.0, abs=1e-6)
        assert mediapipe["opening_ratio"] == pytest.approx(1.0) and mediapipe["opening_corr"] == pytest.approx(1.0)
        assert "opening_corr_edited" not in report["mouth"] and "opening_corr_edited" not in mediapipe
        truth = ground_truth_report(clip, reference)
        assert truth["mouth_mediapipe"]["opening_mean"] == pytest.approx(mediapipe["opening_mean"])
        assert truth["blur_calibration"]["sigmas"] == list(BLUR_MATCH_CONFIG.SIGMAS)
        eyes = M.eye_corner_distance(reference.fan)
        scale = truth["face_scale"]
        assert scale["eye_corner_distance_median"] == pytest.approx(float(np.median(eyes)))
        assert scale["eye_corner_distance_p5"] <= scale["eye_corner_distance_median"] <= scale[
            "eye_corner_distance_p95"]
        # The mouth beyond its opening reads its identity values
        from flash_lips.scripts.evaluation.mouth_metrics import reported

        for key, expected in (("width_corr", 1.0), ("mp_aspect_corr", 1.0), ("area_ratio", 1.0), ("contour", 0.0),
                              ("mp_contour", 0.0), ("lag", 0.0), ("velocity_std_ratio", 1.0), ("bs_corr", 1.0),
                              ("bs_std_ratio", 1.0), ("flicker_ratio", 1.0), ("lip_de", 0.0), ("ssim_mask", 1.0),
                              ("sync_visual", 0.0)):
            assert reported(report, key) == pytest.approx(expected, abs=1e-9), key
        assert "width_corr_edited" not in report["mouth_shape"]
        assert truth["mouth_detail"]["blendshapes_left_out"] == [
            n for n in MOUTH_DETAIL_CONFIG.BLENDSHAPES if n not in ("jawOpen", "mouthFunnel")]
        assert truth["mouth_detail"]["closure_threshold"]["fan"] == report["mouth_motion"]["closure_threshold"]

    def test_cross_driven_against_the_driver_and_the_edited_frame(self):
        """The output's opening is 0.7 driver + 0.3 edited frame by FAN, and 0.4 driver +
        0.6 edited frame by MediaPipe: each block correlates with both as its own reading
        says, and the plain FAN numbers are those against the driver."""
        from flash_lips.scripts.evaluation.score import clip_reference, mouth_target, score_output

        n, rng = 12, np.random.RandomState(2)
        edited, driven = rng.randint(20, 200, n), rng.randint(20, 200, n)
        fan_out = np.round(0.7 * driven + 0.3 * edited).astype(int)
        mp_out = np.round(0.4 * driven + 0.6 * edited).astype(int)
        clip = _textured_clip(n)
        clip.frames = _with_codes(clip.frames, edited, edited)
        scorers = _StubScorers(_CodedFan())
        reference = clip_reference(clip, scorers)
        driver = mouth_target(_with_codes(_textured_clip(n, seed=3).frames, driven, driven), clip.landmarks, scorers,
                              reference.sealed)
        output = _with_codes(clip.frames, fan_out, mp_out)
        report = score_output(output, clip.audio, clip, reference, scorers, self_driven=False, driver=driver)

        def r(a, b):  # the stubs' points are float32
            return pytest.approx(np.corrcoef(a, b)[0, 1], rel=1e-4)

        mouth, mediapipe = report["mouth"], report["mouth_mediapipe"]
        assert mouth["opening_ratio"] == pytest.approx(fan_out.mean() / driven.mean(), rel=1e-5)
        assert mouth["opening_corr"] == r(fan_out, driven)
        assert mouth["opening_corr_edited"] == r(fan_out, edited)
        assert mouth["opening_corr_driver_edited"] == r(driven, edited)
        assert mediapipe["opening_ratio"] == pytest.approx(mp_out.mean() / driven.mean(), rel=1e-5)
        assert mediapipe["opening_corr"] == r(mp_out, driven)
        assert mediapipe["opening_corr_edited"] == r(mp_out, edited)
        # As sharp as the clip it edits: the blur-matched numbers are the plain ones
        matched = report["mouth_blur_matched"]
        assert matched["blur_sigma"] == 0.0
        assert {k: matched[k] for k in ("opening_ratio", "opening_corr", "lmd")} == {
            k: mouth[k] for k in ("opening_ratio", "opening_corr", "lmd")}
        assert "image" not in report

        # Driven by audio alone: the clip's statistics, and the edited frame's correlation
        unpaired = score_output(output, clip.audio, clip, reference, scorers, self_driven=False)
        assert "opening_corr" not in unpaired["mouth"] and "lmd" not in unpaired["mouth"]
        assert unpaired["mouth"]["opening_ratio"] == pytest.approx(fan_out.mean() / edited.mean(), rel=1e-5)
        assert unpaired["mouth"]["opening_corr_edited"] == r(fan_out, edited)
        assert "opening_corr_driver_edited" not in unpaired["mouth"]
        assert unpaired["mouth_mediapipe"]["opening_corr_edited"] == r(mp_out, edited)

    def test_sealed_lips_show_no_teeth_in_any_reading(self):
        """Bright pixels inside the inner contour of every frame, the lips sealed on every
        other frame by MediaPipe's reading: those frames show no teeth in the clip's series,
        the output's, the driver's and the means reported."""
        from flash_lips.scripts.evaluation import mouth_metrics as MM
        from flash_lips.scripts.evaluation.score import clip_reference, ground_truth_report, mouth_target, score_output

        n = 8
        apart = np.arange(n) % 2 == 0
        clip = _textured_clip(n)
        # MediaPipe reads the lips 15 px apart or shut
        clip.frames = _with_codes(clip.frames, 100 + 10 * np.arange(n), np.where(apart, 150, 0))
        inner = _mp_face(15.0)[list(MEDIAPIPE_MOUTH_POINTS.INNER_CONTOUR)].astype(np.float64)
        clip.frames[:, MM._polygon_mask((256, 256), inner)] = 255
        scorers = _StubScorers(_CodedFan())
        reference = clip_reference(clip, scorers)
        assert reference.sealed["mp_"] > 0.0
        np.testing.assert_array_equal(reference.series["teeth"], apart.astype(float))
        np.testing.assert_array_equal(reference.series["cavity"], 0.0)
        details = {}
        report = score_output(clip.frames, clip.audio, clip, reference, scorers, self_driven=True, details=details)
        np.testing.assert_array_equal(details["series"]["teeth"], apart.astype(float))
        assert report["mouth_appearance"]["teeth_mean"] == ground_truth_report(clip, reference)["mouth_detail"][
            "teeth_mean"] == 0.5
        driver = mouth_target(clip.frames, clip.landmarks, scorers, reference.sealed)
        np.testing.assert_array_equal(driver.series["teeth"], apart.astype(float))

    def test_the_mouth_beyond_its_opening_against_the_driver_and_the_edited_frame(self):
        """The output's mouth is 0.7 driver + 0.3 edited frame by FAN and 0.4 driver + 0.6
        edited frame by MediaPipe; the stubs' mouth width follows the gap, and SyncNet's
        visual embedding of a window is its five FAN codes."""
        from flash_lips.scripts.evaluation.cli import summary
        from flash_lips.scripts.evaluation.score import clip_reference, mouth_target, score_output

        n, rng = 12, np.random.RandomState(2)
        edited, driven = rng.randint(20, 200, n), rng.randint(20, 200, n)
        fan_out = np.round(0.7 * driven + 0.3 * edited).astype(int)
        mp_out = np.round(0.4 * driven + 0.6 * edited).astype(int)
        clip = _textured_clip(n)
        clip.frames = _with_codes(clip.frames, edited, edited)
        scorers = _StubScorers(_CodedFan())
        reference = clip_reference(clip, scorers)
        driver = mouth_target(_with_codes(_textured_clip(n, seed=3).frames, driven, driven), clip.landmarks, scorers,
                              reference.sealed)
        output = _with_codes(clip.frames, fan_out, mp_out)
        report = score_output(output, clip.audio, clip, reference, scorers, self_driven=False, driver=driver)

        def r(a, b):
            return pytest.approx(np.corrcoef(a, b)[0, 1], rel=1e-4)

        def windows(a, b):
            w = SYNC_CONFIG.WINDOW_FRAMES
            return pytest.approx(np.mean([np.linalg.norm(a[i:i + w] - b[i:i + w]) for i in range(n - w)]))

        shape, mp_shape = report["mouth_shape"], report["mouth_shape_mediapipe"]
        assert shape["width_corr"] == r(fan_out, driven)
        assert shape["width_corr_edited"] == r(fan_out, edited)
        assert shape["width_corr_driver_edited"] == r(driven, edited)
        assert mp_shape["width_corr"] == r(mp_out, driven) and mp_shape["width_corr_edited"] == r(mp_out, edited)
        assert report["mouth_blendshapes"]["corr_mean"] == r(mp_out, driven)
        assert report["sync_visual"]["distance"] == windows(fan_out, driven)
        assert report["sync_visual"]["distance_edited"] == windows(fan_out, edited)
        assert report["sync_visual"]["distance_driver_edited"] == windows(driven, edited)
        assert "area_ratio_edited" not in shape and "ssim_mask" not in report["mouth_appearance"]
        table = summary({"cross": report})
        assert "mouth, beyond the opening" in table and "width r driver vs edited" in table

        # Driven by audio alone: the clip's statistics, and the readings against the edited frame
        unpaired = score_output(output, clip.audio, clip, reference, scorers, self_driven=False)
        assert "width_corr" not in unpaired["mouth_shape"] and "distance" not in unpaired["sync_visual"]
        assert unpaired["mouth_shape"]["width_corr_edited"] == r(fan_out, edited)
        assert "width_corr_driver_edited" not in unpaired["mouth_shape"]

    def test_a_mouth_softer_than_the_calibration_gets_no_matched_numbers(self):
        from flash_lips.scripts.evaluation.cli import summary
        from flash_lips.scripts.evaluation.score import clip_reference, score_output

        clip = _textured_clip(6)
        clip.frames = _with_codes(clip.frames, np.arange(6) * 10 + 50, np.arange(6) * 10 + 50)
        scorers = _StubScorers(_CodedFan())
        reference = clip_reference(clip, scorers)
        flat = _with_codes(np.full_like(clip.frames, 128), np.arange(6) * 10 + 50, np.arange(6) * 10 + 50)
        report = score_output(flat, clip.audio, clip, reference, scorers, self_driven=True)
        matched = report["mouth_blur_matched"]
        assert matched["blur_sigma"] is None and matched["sharpness_ratio"] < reference.blur.ratios[-1]
        assert matched["softer_than_sigma"] == BLUR_MATCH_CONFIG.SIGMAS[-1]
        assert "opening_ratio" not in matched
        table = summary({"self": report})
        assert f"> {BLUR_MATCH_CONFIG.SIGMAS[-1]:g}" in table and "MediaPipe open ratio" in table

    def test_a_driver_and_a_self_driven_output_are_refused(self):
        from flash_lips.scripts.evaluation.score import clip_reference, mouth_target, score_output

        clip = _textured_clip(6)
        scorers = _StubScorers(_CodedFan())
        reference = clip_reference(clip, scorers)
        driver = mouth_target(clip.frames, clip.landmarks, scorers, reference.sealed)
        with pytest.raises(ValueError, match="self-driven"):
            score_output(clip.frames, clip.audio, clip, reference, scorers, self_driven=True, driver=driver)


class TestMediaPipeModel:
    def test_a_missing_model_fails_before_anything_is_scored(self, tmp_path, monkeypatch):
        from flash_lips.scripts.evaluation.score import Scorers

        with pytest.raises(FileNotFoundError, match="--face-landmarker"):
            Scorers(torch.device("cpu"), face_landmarker=tmp_path / "face_landmarker.task")
        monkeypatch.setenv("MEDIAPIPE_FACE_LANDMARKER_PATH", str(tmp_path / "elsewhere.task"))
        with pytest.raises(FileNotFoundError, match="MEDIAPIPE_FACE_LANDMARKER_PATH"):
            Scorers(torch.device("cpu"))

    def test_frames_without_a_face_are_refused_not_dropped(self):
        pytest.importorskip("mediapipe")
        from flash_lips.scripts.evaluation.landmarks import MediaPipeLandmarks

        class Detector:
            """Finds a face in the frames whose grey level is even."""

            def detect(self, image):
                found = int(image.numpy_view()[0, 0, 0]) % 2 == 0
                points = [type("P", (), {"x": 0.5, "y": 0.5})()] * 478
                scores = [type("C", (), {"category_name": f"shape{i}", "score": 0.1})() for i in range(52)]
                return type("Result", (), {"face_landmarks": [points] if found else [],
                                           "face_blendshapes": [scores] if found else []})()

        reader = object.__new__(MediaPipeLandmarks)
        reader._landmarker = Detector()
        frames = np.stack([np.full((8, 8, 3), v, dtype=np.uint8) for v in (2, 4, 6)])
        assert reader(frames).shape == (3, 478, 2)
        frames[1] = 5
        with pytest.raises(ValueError, match=r"no face in 1 of 3 frames \(\[1\]\)"):
            reader(frames)


def test_the_video_commands_shifted_driver_is_the_stage1_commands(tmp_path):
    import argparse

    from flash_lips.scripts.evaluation.cli import video_driver
    from flash_lips.scripts.evaluation.stage1 import shifted_driver

    clip = load_clip(_fake_clip(tmp_path / "c", list(range(7)), 7), with_blendshapes=True)
    scorers = _StubScorers(_CodedFan())
    args = argparse.Namespace(mode="cross", driver=None, driver_audio=None, shifted_driver=True)
    sealed = {"fan_": 0.01, "mp_": 0.01}
    target, description = video_driver(args, clip, scorers, sealed)
    expected = shifted_driver(clip, len(clip) // 2)
    np.testing.assert_array_equal(target.frames, expected.frames)
    np.testing.assert_array_equal(target.mouth_masks, M.masks_of(expected.landmarks, (256, 256))[0])
    assert description == expected.description
    with pytest.raises(SystemExit, match="--mode cross"):
        video_driver(argparse.Namespace(mode="self", driver=None, driver_audio=None, shifted_driver=True),
                     clip, scorers, sealed)
    assert video_driver(argparse.Namespace(mode="cross", driver=None, driver_audio=None, shifted_driver=False),
                        clip, scorers, sealed) == (None, None)


# --------------------------------------------------------------------------- the real clip

def _face_landmarker_found() -> bool:
    from flash_lips.scripts.evaluation.landmarks import face_landmarker_path

    try:
        face_landmarker_path()
    except FileNotFoundError:
        return False
    return True


@pytest.mark.slow
@pytest.mark.downloads
@pytest.mark.skipif(not BENCHMARK_TEST_CLIP.exists(), reason="benchmark clip not downloaded")
@pytest.mark.skipif(not _face_landmarker_found(),
                    reason="MediaPipe's face_landmarker.task not found (MEDIAPIPE_FACE_LANDMARKER_PATH)")
def test_cli_scores_the_ground_truth_against_itself(tmp_path):
    """Prepare four seconds of the benchmark clip, export its crops and score them against
    the clip: a perfect self-driven output, by every reading of the mouth. Then shift the
    audio."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    n = 100
    subprocess.run(
        [sys.executable, "-m", "flash_lips.scripts.preprocessing.prepare_character",
         "--video", str(BENCHMARK_TEST_CLIP), "--name", "bench", "--output-dir", str(tmp_path),
         "--max-frames", str(n), "--skip-references", "--skip-splits"],
        check=True, env=env, cwd=ROOT,
    )
    clip_dir = tmp_path / "bench"
    video = tmp_path / "bench.mkv"
    subprocess.run([sys.executable, "-m", "flash_lips.scripts.evaluation", "export",
                    "--clip", str(clip_dir), "--out", str(video)], check=True, env=env, cwd=ROOT)
    report_path = tmp_path / "report.json"
    subprocess.run([sys.executable, "-m", "flash_lips.scripts.evaluation", "video", "--video", str(video),
                    "--clip", str(clip_dir), "--mode", "self", "--out", str(report_path)],
                   check=True, env=env, cwd=ROOT)
    report = json.loads(report_path.read_text(encoding="utf-8"))

    truth, scored = report["ground_truth"], report["self"]
    assert scored["frames"] == truth["frames"] > 90
    assert scored["image"]["psnr"] == float("inf")
    assert scored["image"]["ssim"] == pytest.approx(1.0)
    assert scored["image"]["lpips"] == pytest.approx(0.0, abs=1e-6)
    assert scored["seam"]["de_inside"] == 0.0 and scored["seam"]["de_outside"] == 0.0
    assert scored["mouth"]["opening_ratio"] == pytest.approx(1.0)
    assert scored["mouth"]["opening_corr"] == pytest.approx(1.0)
    assert scored["mouth"]["lmd"] == pytest.approx(0.0, abs=1e-6)
    # As sharp as itself: no blur, so the blur-matched numbers are the plain ones
    matched = scored["mouth_blur_matched"]
    assert matched["blur_sigma"] == 0.0 and matched["sharpness_ratio"] == pytest.approx(1.0)
    assert matched["opening_ratio"] == pytest.approx(1.0) and matched["opening_std_ratio"] == pytest.approx(1.0)
    assert matched["opening_corr"] == pytest.approx(1.0)
    assert matched["lmd"] == pytest.approx(0.0, abs=1e-6)
    mediapipe = scored["mouth_mediapipe"]
    assert mediapipe["opening_ratio"] == pytest.approx(1.0) and mediapipe["opening_std_ratio"] == pytest.approx(1.0)
    assert mediapipe["opening_corr"] == pytest.approx(1.0)
    assert truth["mouth_mediapipe"]["opening_mean"] == pytest.approx(mediapipe["opening_mean"])
    # The mouth beyond its opening, by the real landmarkers and SyncNet
    from flash_lips.scripts.evaluation.mouth_metrics import reported

    for key, expected in (("width_corr", 1.0), ("mp_aspect_corr", 1.0), ("area_ratio", 1.0), ("contour", 0.0),
                          ("mp_contour", 0.0), ("lag", 0.0), ("mp_lag", 0.0), ("velocity_corr", 1.0),
                          ("peak_ratio", 1.0), ("bs_corr", 1.0), ("bs_std_ratio", 1.0), ("flicker_ratio", 1.0),
                          ("teeth_ratio", 1.0), ("cavity_ratio", 1.0), ("lip_de", 0.0), ("ssim_mask", 1.0),
                          ("sync_visual", 0.0)):
        assert reported(scored, key) == pytest.approx(expected, abs=1e-6), key
    assert len(truth["mouth_detail"]["blendshapes_left_out"]) < len(MOUTH_DETAIL_CONFIG.BLENDSHAPES)
    calibration = truth["blur_calibration"]
    assert calibration["sigmas"] == list(BLUR_MATCH_CONFIG.SIGMAS) and calibration["sharpness_ratios"][0] == 1.0
    assert scored["sync"] == truth["sync"]
    # Real speech in sync: SyncNet is confident (the full clip's ground truth scores 8.5).
    # The clip's audio is 6 frames late; preprocessing measured that, and the clip's frames
    # get their audio with it applied
    stats = next(iter(json.loads((clip_dir / FILES.METADATA_FILE).read_text())["processing_stats"].values()))
    assert (stats["av_offset_frames"], stats["av_offset_method"]) == (-6, "syncnet")
    assert truth["sync"]["lse_c"] > 5.0
    assert abs(truth["sync"]["offset"]) <= CONFIG.AV_SYNC_AGREEMENT_FRAMES

    # The same frames with the audio two seconds late: no offset within ±15 frames fits
    from flash_lips.scripts.evaluation.syncnet import SyncNetScorer

    clip = load_clip(clip_dir)
    scorer = SyncNetScorer()
    late = scorer.score(clip.frames, np.roll(clip.audio, 50 * SAMPLES_PER_FRAME))
    assert late.lse_c < truth["sync"]["lse_c"] - 3.0
    # Four frames late: still found, at an offset four frames away
    nudged = scorer.score(clip.frames, np.roll(clip.audio, 4 * SAMPLES_PER_FRAME))
    assert abs(nudged.offset - truth["sync"]["offset"]) == 4


LOCAL_PREPARED_CLIP = ROOT / "output/evaluation/characters/obama_bench_test"


@pytest.mark.slow
@pytest.mark.downloads
@pytest.mark.skipif(not (LOCAL_PREPARED_CLIP / "landmarks" / "blendshapes.npy").exists(),
                    reason="no prepared benchmark clip with blendshapes in output/evaluation/characters")
def test_the_training_validation_scores_the_ground_truth_as_its_own_bar():
    """The trainer's sync validation, on the ground truth itself: the ground truth's Sync-C,
    and a mouth opening equal to the ground truth's, frame by frame."""
    from flash_lips.scripts.evaluation.validation import Stage1SyncValidation

    validation = Stage1SyncValidation(LOCAL_PREPARED_CLIP, LOCAL_PREPARED_CLIP, "stage1", max_frames=100)
    scores = validation.score(validation.clip.frames)
    assert scores["sync_c"] == pytest.approx(validation.ground_truth["sync_c"])
    assert scores["sync_c"] > 5.0
    assert scores["opening_ratio"] == pytest.approx(1.0)
    assert scores["opening_corr"] == pytest.approx(1.0)
    for key, expected in (("width_corr", 1.0), ("area_ratio", 1.0), ("contour", 0.0), ("lag", 0.0),
                          ("velocity_corr", 1.0), ("peak_ratio", 1.0), ("sync_visual", 0.0)):
        assert scores[key] == pytest.approx(expected, abs=1e-4), key
    # The references: the pool's frames, each read once in its own face box
    assert len(validation.reference_pool_opening) == len(validation.references)
    assert scores["opening_corr_reference"] == pytest.approx(validation.ground_truth["opening_corr_reference"])
    # A still mouth: every frame gets the first frame's mouth region (a box around all the
    # frames' lips in the aligned crops)
    frames = validation.clip.frames
    _, lips_masks = M.masks_of(validation.clip.landmarks, frames.shape[1:3])
    boxes = M.mouth_boxes(lips_masks)
    y0, x0 = boxes[:, [0, 2]].min(0)
    y1, x1 = boxes[:, [1, 3]].max(0)
    still = frames.copy()
    still[:, y0:y1 + 1, x0:x1 + 1] = frames[0, y0:y1 + 1, x0:x1 + 1]
    held = validation.score(still)
    assert held["sync_c"] < scores["sync_c"] - 2.0
    assert held["opening_corr"] < 0.5
    # Cross-driven: the driver's own frames are a mouth that follows z_lips perfectly; the
    # edited frames, unchanged, a mouth that ignores z_lips and keeps the edited frame's
    driver_frames = validation.cross_driver.frames
    follows = validation.score_cross(driver_frames)
    assert follows["cross_sync_c"] > 5.0
    assert follows["cross_opening_ratio"] == pytest.approx(1.0, abs=0.05)
    assert follows["cross_opening_corr"] > 0.9
    assert follows["cross_lag"] == 0.0
    assert follows["cross_opening_corr_reference"] == pytest.approx(
        validation.ground_truth["cross_opening_corr_reference"], abs=0.1)
    ignores = validation.score_cross(frames)
    assert ignores["cross_opening_corr_edited"] == pytest.approx(1.0)
    assert ignores["cross_opening_corr"] < 0.5
    assert ignores["cross_sync_c"] < follows["cross_sync_c"] - 2.0
    # The driver's frames are read in the edited frames' face boxes, so their shape
    # readings fall a little short of 1; ignoring the driver falls far shorter
    for key in ("cross_width_corr", "cross_area_corr", "cross_velocity_corr"):
        assert follows[key] > ignores[key] + 0.4, key
    assert follows["cross_contour"] < ignores["cross_contour"]
    assert ignores["cross_width_corr_edited"] == pytest.approx(1.0)
    assert ignores["cross_contour_edited"] == pytest.approx(0.0, abs=1e-4)
    assert ignores["cross_sync_visual_edited"] == pytest.approx(0.0, abs=1e-4)
    assert ignores["cross_sync_visual"] > follows["cross_sync_visual"]
