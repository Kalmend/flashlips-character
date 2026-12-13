"""
Writes a small synthetic character in the Stage 1 data layout, for smoke-testing training
(e.g. a new host or GPU) without a real dataset.

Each frame is a drawn face whose mouth opens and closes over time; landmarks follow the
mouth, the blendshapes carry the mouth opening, and the audio is a tone whose loudness
follows it. The model cannot learn anything useful from it; it only exercises the full
data and training path.

Layout written (as VisualEditorDataset and AudioPredictorDataset read it), one or more
videos of consecutive frames at the default target rate, laid out as preprocessing lays
them out (data/character_metadata.py):
    <out>/<name>/metadata.json                  target_fps, the crop (data/crop.py: the default
                                                one), each video's rates, frames and
                                                audio-video offset (0, stated)
    <out>/<name>/frames/000000.png ...         256x256 RGB
    <out>/<name>/audio/waveform_16khz.npy       (N, samples per frame) float32
    <out>/<name>/audio/has_audio.npy            (N,) bool, all True
    <out>/<name>/landmarks/landmarks.npy        (N, 106, 2) float32
    <out>/<name>/landmarks/source_indices.npy   (N,) int32: 0..n-1 for the first video, each
                                                next video VIDEO_SOURCE_INDEX_GAP indices on
    <out>/<name>/landmarks/blendshapes.npy      (N, 52) float32
    <out>/<name>/landmarks/blendshapes_names.json  column names (MediaPipe's order)
    <out>/<name>/stage1/splits/{train,val,test}.txt
    <out>/<name>/stage1/reference_pool/reference_indices.txt

Usage:
    python -m flash_lips.scripts.tools.make_synthetic_character --name synth_smoke --frames 200 --out temp/synthetic
    python -m flash_lips.scripts.tools.make_synthetic_character --name synth_two --frames 200 --videos 2 --out temp/synthetic
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG, FileNames as FILES
from flash_lips.scripts.data.crop import CROP_KEY, Crop
from flash_lips.scripts.models.config import AUDIO_PREDICTOR_CONFIG, FLASHLIPS_ENCODER_CONFIG

_SIZE = PIPELINE_CONFIG.DEFAULT_FACE_SIZE
_VAL_FRACTION = 0.1
_REFERENCE_COUNT = 8
_MOUTH_CENTER = (128, 182)
_FPS = PIPELINE_CONFIG.DEFAULT_TARGET_FPS
_TONE_HZ = 220.0

# MediaPipe FaceLandmarker's blendshape names, in its order (extract_blendshapes.py
# writes the same list, read from the model, next to blendshapes.npy)
MEDIAPIPE_BLENDSHAPE_NAMES = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft",
    "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft",
    "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen",
    "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
]


def _landmarks(opening: float) -> np.ndarray:
    """106 points: mouth contour around the mouth, chin and face side where the mask expects them."""
    lm = np.zeros((PIPELINE_CONFIG.N_LANDMARKS, 2), dtype=np.float32)
    lm[:] = (128, 128)
    cx, cy = _MOUTH_CENTER
    mouth = range(PIPELINE_CONFIG.MOUTH_ALL_START, PIPELINE_CONFIG.MOUTH_ALL_END)
    for k, i in enumerate(mouth):
        angle = 2 * np.pi * k / len(mouth)
        lm[i] = (cx + 26 * np.cos(angle), cy + (6 + 14 * opening) * np.sin(angle))
    lm[PIPELINE_CONFIG.BOTTOM_CHIN_INDEX] = (128, 238)
    for k, i in enumerate(range(PIPELINE_CONFIG.CHIN_LANDMARKS_START, PIPELINE_CONFIG.CHIN_LANDMARKS_END)):
        lm[i] = (78 + 6 * k, 205 + 6 * k)
    for k, i in enumerate(range(PIPELINE_CONFIG.RIGHT_FACE_START, PIPELINE_CONFIG.RIGHT_FACE_END)):
        lm[i] = (178 - 6 * k, 205 + 6 * k)
    return lm


def _frame(opening: float, rng: np.random.RandomState) -> np.ndarray:
    img = np.full((_SIZE, _SIZE, 3), (205, 185, 165), dtype=np.uint8)
    cv2.ellipse(img, (128, 128), (90, 115), 0, 0, 360, (190, 160, 135), -1)
    for x in (95, 161):
        cv2.circle(img, (x, 100), 12, (255, 255, 255), -1)
        cv2.circle(img, (x, 100), 5, (40, 30, 30), -1)
    cv2.line(img, (128, 110), (122, 150), (150, 120, 100), 3)
    cx, cy = _MOUTH_CENTER
    cv2.ellipse(img, (cx, cy), (26, int(6 + 14 * opening)), 0, 0, 360, (120, 50, 60), -1)
    cv2.ellipse(img, (cx, cy), (20, max(1, int(2 + 10 * opening))), 0, 0, 360, (40, 10, 20), -1)
    noise = rng.normal(0, 3, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def make_character(out_root: Path, name: str, frames: int, seed: int = 0, videos: int = 1) -> Path:
    """Write the character; `videos` cuts its frames into that many videos of near-equal
    length (the first ones a frame longer when they do not divide evenly).

    Raises:
        ValueError: fewer than 20 frames, or a video of fewer than 2 frames.
        FileExistsError: the character exists.
    """
    if frames < 20:
        raise ValueError("Use at least 20 frames (train, val and reference splits need some each)")
    if videos < 1 or frames < 2 * videos:
        raise ValueError(f"Cannot cut {frames} frames into {videos} videos of at least 2 frames")
    char_dir = out_root / name
    if char_dir.exists():
        raise FileExistsError(f"{char_dir} exists; remove it or pick another name")
    frames_dir = char_dir / FILES.FRAMES_DIR
    audio_dir = char_dir / FILES.AUDIO_DIR
    landmarks_dir = char_dir / FILES.LANDMARKS_DIR
    splits_dir = char_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR
    ref_dir = char_dir / FILES.STAGE1_DIR / FILES.REFERENCE_DIR
    for d in (frames_dir, audio_dir, landmarks_dir, splits_dir, ref_dir):
        d.mkdir(parents=True)

    rng = np.random.RandomState(seed)
    openings = 0.5 + 0.5 * np.sin(np.arange(frames) * 0.35)
    landmarks = np.stack([_landmarks(o) for o in openings])
    blendshapes = rng.uniform(0, 0.1, (frames, FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM)).astype(np.float32)
    blendshapes[:, 0] = openings  # one coefficient carries the mouth opening
    for i, o in enumerate(openings):
        img = _frame(float(o), rng)
        cv2.imwrite(str(frames_dir / FILES.FRAME_PATTERN.format(i)), img[:, :, ::-1])
    np.save(landmarks_dir / FILES.LANDMARKS_FILE, landmarks)
    video_frames = [len(part) for part in np.array_split(np.arange(frames), videos)]
    first_frames = np.concatenate([[0], np.cumsum(video_frames)[:-1]]).astype(int)
    # Each video's source indices start VIDEO_SOURCE_INDEX_GAP after the previous video's last
    offsets = first_frames + np.arange(videos) * PIPELINE_CONFIG.VIDEO_SOURCE_INDEX_GAP
    source_indices = np.concatenate([np.arange(n) + o for n, o in zip(video_frames, offsets)])
    np.save(landmarks_dir / FILES.SOURCE_INDICES_FILE, source_indices.astype(np.int32))
    np.save(landmarks_dir / "blendshapes.npy", blendshapes)
    (landmarks_dir / FILES.BLENDSHAPE_NAMES_FILE).write_text(json.dumps(MEDIAPIPE_BLENDSHAPE_NAMES, indent=2))

    # The audio of each frame: a tone as loud as the mouth is open
    sample_rate = AUDIO_PREDICTOR_CONFIG.SAMPLE_RATE
    samples_per_frame = int(sample_rate / _FPS)
    t = np.arange(frames * samples_per_frame) / sample_rate
    tone = 0.5 * np.sin(2 * np.pi * _TONE_HZ * t).reshape(frames, samples_per_frame)
    np.save(audio_dir / FILES.WAVEFORM_FILE, (tone * openings[:, None]).astype(np.float32))
    np.save(audio_dir / FILES.HAS_AUDIO_FILE, np.ones(frames, dtype=bool))
    crop = Crop.placed(PIPELINE_CONFIG.DEFAULT_FACE_ALIGNMENT, _SIZE)
    metadata = {
        "character_name": name,
        "n_frames": frames,
        "target_fps": _FPS,
        "face_size": crop.face_size,
        "face_alignment": crop.face_alignment,
        CROP_KEY: crop.as_record(),
        "video_sources": [f"synthetic_{k}" for k in range(videos)],
        "processing_stats": {
            f"synthetic_{k}": {
                "processed_frames": int(n), "original_fps": _FPS, "effective_fps": _FPS, "frame_skip": 1,
                "first_frame": int(first), "source_index_offset": int(offset),
                "av_offset_frames": 0, "av_offset_method": "manual", "av_sync": None, "frames_without_audio": 0,
            }
            for k, (n, first, offset) in enumerate(zip(video_frames, first_frames, offsets))
        },
    }
    (char_dir / FILES.METADATA_FILE).write_text(json.dumps(metadata, indent=2))

    indices = np.arange(frames)
    n_val = max(2, int(frames * _VAL_FRACTION))
    val, test, train = indices[:n_val], indices[n_val:2 * n_val], indices[2 * n_val:]
    for fname, idx in ((FILES.TRAIN_SPLIT, train), (FILES.VAL_SPLIT, val), (FILES.TEST_SPLIT, test)):
        (splits_dir / fname).write_text("".join(f"{i}\n" for i in idx))
    refs = train[:: max(1, len(train) // _REFERENCE_COUNT)][:_REFERENCE_COUNT]
    (ref_dir / FILES.REFERENCE_INDICES_FILE).write_text("".join(f"{i}\n" for i in refs))
    return char_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Character name (directory name)")
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--out", type=Path, required=True, help="Directory that receives <name>/")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--videos", type=int, default=1, help="Cut the frames into this many videos")
    args = parser.parse_args()
    path = make_character(args.out, args.name, args.frames, args.seed, args.videos)
    print(f"Synthetic character written to {path}")


if __name__ == "__main__":
    main()
