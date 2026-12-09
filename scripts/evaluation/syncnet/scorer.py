"""
LSE-C and LSE-D (Sync-C, Sync-D) of a talking-face video, computed as joonson/syncnet_python
computes them (run_pipeline.py, then SyncNetInstance.evaluate), the scorer behind Wav2Lip's
`evaluation/` and the Sync columns of RAD-NeRF, ER-NeRF and TalkingGaussian.

The steps are the reference's:
1. S3FD face boxes on every frame scaled by 0.25 (confidence > 0.9).
2. A face track by box IoU > 0.5, bridging up to 25 missed frames by interpolation.
3. Box size and centre median-filtered over 13 frames; a square crop from the box top to
   1.8 half-sizes below its centre, padded with grey 110, resized to 224 px (BGR).
4. 13 MFCCs (python_speech_features defaults) of the 16 kHz mono int16 audio.
5. SyncNet embeddings of every 5-frame window and its 20 MFCC frames; for each offset in
   ±15 frames, the mean distance over all windows. LSE-D is the smallest mean distance,
   LSE-C the median over offsets minus that, and the offset is where the minimum lies.

The reference runs these steps on files: OpenCV writes the crop as XVID, and the scorer
reads it back through JPEG files that ffmpeg extracts with its default MJPEG settings.
Both steps are lossy and lower LSE-C (on the benchmark clip's ground truth from 8.79 to
8.55), so `codec_round_trip` repeats them by default. The reference also cuts the video
into shots with PySceneDetect; here the whole clip is one shot, and one face track must
span every frame.
"""

import logging
import math
import tempfile
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal
from scipy.interpolate import interp1d

from ..config import SYNC_CONFIG
from ..weights import cached_weights
from .model import SyncNet
from .s3fd import S3FD

logger = logging.getLogger(__name__)

SAMPLES_PER_FRAME = SYNC_CONFIG.SAMPLE_RATE // SYNC_CONFIG.FPS
# MFCC frames (100 Hz) per video frame (25 fps)
MFCC_PER_FRAME = 4


@dataclass(frozen=True)
class SyncScore:
    """SyncNet scores of one clip.

    lse_c: confidence (Sync-C); higher is better.
    lse_d: distance at the best offset (Sync-D); lower is better.
    offset: audio-video offset in frames at which the distance is smallest.
    windows: number of 5-frame windows scored.
    """
    lse_c: float
    lse_d: float
    offset: int
    windows: int

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


def shifted_distances(video_feat: torch.Tensor, audio_context: torch.Tensor, vshift: int) -> torch.Tensor:
    """(windows, 2 * vshift + 1) distances of each video window i to the audio windows
    i - vshift..i + vshift. audio_context holds the audio windows from vshift before the
    first video window to vshift after the last: len(video_feat) + 2 * vshift rows."""
    if len(audio_context) != len(video_feat) + 2 * vshift:
        raise ValueError(
            f"{len(video_feat)} video windows need {len(video_feat) + 2 * vshift} audio windows "
            f"(±{vshift} around them), got {len(audio_context)}"
        )
    win_size = vshift * 2 + 1
    return torch.stack([
        F.pairwise_distance(video_feat[[i], :].repeat(win_size, 1), audio_context[i:i + win_size, :])
        for i in range(len(video_feat))
    ])


def offset_distances(video_feat: torch.Tensor, audio_feat: torch.Tensor, vshift: int) -> torch.Tensor:
    """(windows, 2 * vshift + 1) distances of each video window to the audio windows
    shifted by -vshift..+vshift; audio beyond either end is zero-padded (calc_pdist)."""
    return shifted_distances(video_feat, F.pad(audio_feat, (0, 0, vshift, vshift)), vshift)


def confidence_from_distances(distances: torch.Tensor, vshift: int) -> SyncScore:
    """The scores from (windows, 2 * vshift + 1) shifted distances (shifted_distances), as
    SyncNetInstance.evaluate computes them. Column j compares video window i with audio
    window i + j - vshift, and the offset is vshift - j at the smallest mean distance: -k
    when the audio is k frames late (behind the video)."""
    mdist = distances.mean(0)
    minval, minidx = torch.min(mdist, 0)
    return SyncScore(
        lse_c=float(torch.median(mdist) - minval),
        lse_d=float(minval),
        offset=int(vshift - minidx),
        windows=len(distances),
    )


def confidence_from_features(video_feat: torch.Tensor, audio_feat: torch.Tensor, vshift: int) -> SyncScore:
    """The scores from per-window embeddings, as SyncNetInstance.evaluate computes them."""
    if len(video_feat) != len(audio_feat) or len(video_feat) == 0:
        raise ValueError(
            f"Need as many video as audio windows, at least one: {len(video_feat)} and {len(audio_feat)}"
        )
    return confidence_from_distances(offset_distances(video_feat, audio_feat, vshift), vshift)


def mfcc(audio: np.ndarray) -> np.ndarray:
    """(13, N) MFCCs at 100 Hz of 16 kHz mono int16 samples, as the reference computes them."""
    import python_speech_features

    if audio.dtype != np.int16 or audio.ndim != 1:
        raise ValueError(f"Expected 1-D int16 samples at 16 kHz, got {audio.dtype} {audio.shape}")
    return np.stack([np.array(c) for c in zip(*python_speech_features.mfcc(audio, SYNC_CONFIG.SAMPLE_RATE))])


def _iou(box_a, box_b) -> float:
    xa, ya = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    xb, yb = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / float(area_a + area_b - inter)


def track_faces(detections: List[np.ndarray]) -> List[Dict[str, np.ndarray]]:
    """Face tracks of one shot (run_pipeline.track_shot without its minimum track length):
    greedy chains of boxes with IoU > 0.5 between neighbours at most 25 frames apart,
    interpolated over the frames in between.

    Args:
        detections: per frame, (N, 5) boxes [x1, y1, x2, y2, score].

    Returns:
        Tracks as {'frame': (L,) frame numbers, 'bbox': (L, 4) boxes}, faces larger than
        MIN_FACE_SIZE on average only.
    """
    scenefaces = [[{"frame": f, "bbox": list(b[:4])} for b in boxes] for f, boxes in enumerate(detections)]
    tracks = []
    while True:
        track = []
        for framefaces in scenefaces:
            for face in framefaces:
                if not track:
                    track.append(face)
                    framefaces.remove(face)
                elif face["frame"] - track[-1]["frame"] <= SYNC_CONFIG.TRACK_MAX_MISSED:
                    if _iou(face["bbox"], track[-1]["bbox"]) > SYNC_CONFIG.TRACK_IOU:
                        track.append(face)
                        framefaces.remove(face)
                        continue
                else:
                    break
        if not track:
            break
        framenum = np.array([f["frame"] for f in track])
        bboxes = np.array([np.array(f["bbox"]) for f in track])
        frame_i = np.arange(framenum[0], framenum[-1] + 1)
        if len(framenum) > 1:
            bboxes_i = np.stack([interp1d(framenum, bboxes[:, j])(frame_i) for j in range(4)], axis=1)
        else:
            bboxes_i = bboxes
        size = max(np.mean(bboxes_i[:, 2] - bboxes_i[:, 0]), np.mean(bboxes_i[:, 3] - bboxes_i[:, 1]))
        if size > SYNC_CONFIG.MIN_FACE_SIZE:
            tracks.append({"frame": frame_i, "bbox": bboxes_i})
    return tracks


def crop_track(frames_rgb: np.ndarray, bboxes: np.ndarray) -> np.ndarray:
    """(T, 224, 224, 3) BGR uint8 crops of a face track (run_pipeline.crop_video)."""
    s = signal.medfilt([max(b[3] - b[1], b[2] - b[0]) / 2 for b in bboxes], kernel_size=SYNC_CONFIG.SMOOTH_KERNEL)
    y = signal.medfilt([(b[1] + b[3]) / 2 for b in bboxes], kernel_size=SYNC_CONFIG.SMOOTH_KERNEL)
    x = signal.medfilt([(b[0] + b[2]) / 2 for b in bboxes], kernel_size=SYNC_CONFIG.SMOOTH_KERNEL)
    cs = SYNC_CONFIG.CROP_SCALE
    size = SYNC_CONFIG.CROP_SIZE
    crops = np.empty((len(frames_rgb), size, size, 3), dtype=np.uint8)
    for t, frame in enumerate(frames_rgb):
        bs = s[t]
        bsi = int(bs * (1 + 2 * cs))
        image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        padded = np.pad(image, ((bsi, bsi), (bsi, bsi), (0, 0)), "constant",
                        constant_values=(SYNC_CONFIG.CROP_PAD_VALUE, SYNC_CONFIG.CROP_PAD_VALUE))
        my, mx = y[t] + bsi, x[t] + bsi
        face = padded[int(my - bs):int(my + bs * (1 + 2 * cs)), int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]
        crops[t] = cv2.resize(face, (size, size))
    return crops


def codec_round_trip(crops_bgr: np.ndarray) -> np.ndarray:
    """The crops as the reference scorer reads them: written by OpenCV as XVID at 25 fps
    (run_pipeline.crop_video), decoded and re-encoded by FFmpeg's MJPEG encoder at its
    default settings (`ffmpeg -i crop.avi -f image2 %06d.jpg`), and decoded by OpenCV.

    Raises:
        RuntimeError: OpenCV cannot write XVID, or the round trip loses frames.
    """
    import av

    size = crops_bgr.shape[2], crops_bgr.shape[1]
    with tempfile.TemporaryDirectory(prefix="syncnet_") as tmp:
        avi = str(Path(tmp) / "crop.avi")
        writer = cv2.VideoWriter(avi, cv2.VideoWriter_fourcc(*"XVID"), SYNC_CONFIG.FPS, size)
        if not writer.isOpened():
            raise RuntimeError("OpenCV cannot write XVID video (its FFmpeg backend is missing)")
        for crop in crops_bgr:
            writer.write(crop)
        writer.release()

        jpeg = av.CodecContext.create("mjpeg", "w")
        jpeg.width, jpeg.height = size
        jpeg.pix_fmt = "yuvj420p"
        jpeg.time_base = Fraction(1, SYNC_CONFIG.FPS)
        out = []

        def collect(packets) -> None:
            for packet in packets:
                out.append(cv2.imdecode(np.frombuffer(bytes(packet), np.uint8), cv2.IMREAD_COLOR))

        with av.open(avi) as container:
            for i, frame in enumerate(container.decode(container.streams.video[0])):
                frame = frame.reformat(format="yuvj420p")
                frame.pts = i
                collect(jpeg.encode(frame))
        collect(jpeg.encode(None))
    if len(out) != len(crops_bgr):
        raise RuntimeError(f"The codec round trip returned {len(out)} of {len(crops_bgr)} frames")
    return np.stack(out)


class SyncNetScorer:
    """Scores videos with the public SyncNet weights; weights download on first use.

    Args:
        device: where SyncNet and S3FD run (CUDA when available).
        codec_round_trip: pass the crops through the reference's XVID and JPEG steps.
    """

    def __init__(self, device: Optional[torch.device] = None, codec_round_trip: bool = True):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.codec_round_trip = codec_round_trip
        self.net = SyncNet().to(self.device)
        state = torch.load(
            cached_weights(SYNC_CONFIG.WEIGHTS_URL, SYNC_CONFIG.WEIGHTS_SHA256),
            map_location="cpu", weights_only=True,
        )
        own = self.net.state_dict()
        unknown = sorted(set(state) - set(own))
        missing = sorted(k for k in set(own) - set(state) if not k.endswith("num_batches_tracked"))
        if unknown or missing:
            raise ValueError(f"syncnet_v2.model does not fit SyncNet: unknown {unknown}, missing {missing}")
        for name, param in state.items():
            own[name].copy_(param)
        self.net.eval()
        self._detector: Optional[S3FD] = None

    @property
    def detector(self) -> S3FD:
        if self._detector is None:
            self._detector = S3FD(
                cached_weights(SYNC_CONFIG.S3FD_WEIGHTS_URL, SYNC_CONFIG.S3FD_WEIGHTS_SHA256), self.device
            )
        return self._detector

    def _detections(self, frames_rgb: np.ndarray) -> List[np.ndarray]:
        return [
            self.detector.detect_faces(
                frame, SYNC_CONFIG.FACEDET_CONFIDENCE, SYNC_CONFIG.FACEDET_SCALE, SYNC_CONFIG.FACEDET_NMS_IOU
            )
            for frame in frames_rgb
        ]

    def face_tracks(self, frames_rgb: np.ndarray) -> List[Dict[str, np.ndarray]]:
        """Every S3FD face track of the frames (track_faces): {'frame': consecutive frame
        numbers, 'bbox': their boxes}. A track ends where the face jumps (a cut: the boxes of
        neighbouring frames overlap by IoU 0.5 or less) or is missing for over 25 frames."""
        return track_faces(self._detections(frames_rgb))

    def face_track(self, frames_rgb: np.ndarray) -> np.ndarray:
        """(T, 4) boxes [x1, y1, x2, y2] of the one S3FD face track spanning every frame
        (the largest when there are several).

        Raises:
            ValueError: no face track spans the whole clip (a frame run longer than 25
                frames without a face, a cut, or a face smaller than 100 px).
        """
        detections = self._detections(frames_rgb)
        last = len(frames_rgb) - 1
        full = [t for t in track_faces(detections) if t["frame"][0] == 0 and t["frame"][-1] == last]
        if not full:
            empty = [i for i, d in enumerate(detections) if len(d) == 0]
            raise ValueError(
                f"No S3FD face track spans all {len(frames_rgb)} frames (frames without a face: "
                f"{empty[:20]}{' ...' if len(empty) > 20 else ''}). SyncNet scores one face "
                "track per clip; cut the clip to the frames that show the face."
            )
        return max(full, key=lambda t: np.mean(t["bbox"][:, 2] - t["bbox"][:, 0]))["bbox"]

    def track_crops(self, frames_rgb: np.ndarray, bboxes: np.ndarray) -> np.ndarray:
        """The 224-px BGR crops SyncNet sees of a face track (face_track), after the
        reference's codec round trip when the scorer has it on."""
        crops = crop_track(frames_rgb, bboxes)
        return codec_round_trip(crops) if self.codec_round_trip else crops

    def face_crops(self, frames_rgb: np.ndarray) -> np.ndarray:
        """track_crops of the frames' own face track.

        Raises:
            ValueError: no face track spans the whole clip.
        """
        return self.track_crops(frames_rgb, self.face_track(frames_rgb))

    @torch.no_grad()
    def _lip_features(self, crops_bgr: np.ndarray, n_windows: int) -> torch.Tensor:
        """(n_windows, 1024) embeddings of the 5-frame windows starting at crops 0..n_windows-1."""
        feats = []
        for i in range(0, n_windows, SYNC_CONFIG.BATCH_SIZE):
            starts = range(i, min(n_windows, i + SYNC_CONFIG.BATCH_SIZE))
            # (B, 5, H, W, 3) → (B, 3, 5, H, W), BGR values 0-255 as float
            im = np.stack([crops_bgr[v:v + SYNC_CONFIG.WINDOW_FRAMES] for v in starts])
            im_in = torch.from_numpy(im).to(self.device).permute(0, 4, 1, 2, 3).float()
            feats.append(self.net.forward_lip(im_in).cpu())
        return torch.cat(feats, 0)

    @torch.no_grad()
    def _audio_features(self, audio: np.ndarray, n_windows: int) -> torch.Tensor:
        """(n_windows, 1024) embeddings of the audio of the 5-frame windows starting at
        frames 0..n_windows-1 of 16 kHz mono int16 audio."""
        cc = torch.from_numpy(mfcc(audio).astype(float)).float()[None, None]
        n_mfcc = MFCC_PER_FRAME * SYNC_CONFIG.WINDOW_FRAMES
        feats = []
        for i in range(0, n_windows, SYNC_CONFIG.BATCH_SIZE):
            starts = range(i, min(n_windows, i + SYNC_CONFIG.BATCH_SIZE))
            cc_in = torch.cat([cc[:, :, :, v * MFCC_PER_FRAME:v * MFCC_PER_FRAME + n_mfcc] for v in starts], 0)
            feats.append(self.net.forward_aud(cc_in.to(self.device)).cpu())
        return torch.cat(feats, 0)

    def lip_features(self, crops_bgr: np.ndarray) -> np.ndarray:
        """(T - 5, 1024) SyncNet's visual embedding of every 5-frame window of (T, 224, 224, 3)
        BGR crops, window i starting at crop i: the windows score_crops compares with the
        audio, batched as it batches them.

        Raises:
            ValueError: T holds no 5-frame window.
        """
        n_windows = len(crops_bgr) - SYNC_CONFIG.WINDOW_FRAMES
        if n_windows <= 0:
            raise ValueError(f"{len(crops_bgr)} frames have no {SYNC_CONFIG.WINDOW_FRAMES}-frame window")
        return self._lip_features(crops_bgr, n_windows).numpy()

    def audio_features(self, audio: np.ndarray, n_windows: int) -> np.ndarray:
        """(n_windows, 1024) SyncNet's audio embedding of the 5-frame windows starting at
        frames 0..n_windows-1 of 16 kHz mono int16 audio: what score_crops compares each
        window of lip_features with, at every offset (confidence_from_features of the two
        gives score_crops' scores of crops with as many frames as the audio)."""
        return self._audio_features(audio, n_windows).numpy()

    def visual_features(self, frames_rgb: np.ndarray) -> np.ndarray:
        """lip_features of (T, H, W, 3) RGB uint8 frames' own face crops (face_crops).

        Raises:
            ValueError: no face track spans the whole clip, or T holds no window.
        """
        return self.lip_features(self.face_crops(frames_rgb))

    def score_crops(self, crops_bgr: np.ndarray, audio: np.ndarray) -> SyncScore:
        """Scores of (T, 224, 224, 3) BGR crops and their 16 kHz mono int16 audio."""
        return confidence_from_distances(self.window_distances(crops_bgr, audio), SYNC_CONFIG.VSHIFT)

    def window_distances(self, crops_bgr: np.ndarray, audio: np.ndarray) -> torch.Tensor:
        """(windows, 2 VSHIFT + 1) distances of each 5-frame window of (T, 224, 224, 3) BGR
        crops to its 16 kHz mono int16 audio at every offset (offset_distances): the per-window
        values score_crops summarises."""
        min_length = min(len(crops_bgr), math.floor(len(audio) / SAMPLES_PER_FRAME))
        lastframe = min_length - SYNC_CONFIG.WINDOW_FRAMES
        if lastframe <= 0:
            raise ValueError(
                f"A clip of {len(crops_bgr)} frames and {len(audio)} samples has no "
                f"{SYNC_CONFIG.WINDOW_FRAMES}-frame window to score"
            )
        if len(audio) != len(crops_bgr) * SAMPLES_PER_FRAME:
            logger.warning(
                f"Audio ({len(audio) / SYNC_CONFIG.SAMPLE_RATE:.4f} s) and video "
                f"({len(crops_bgr) / SYNC_CONFIG.FPS:.4f} s) lengths differ"
            )
        return offset_distances(
            self._lip_features(crops_bgr, lastframe), self._audio_features(audio, lastframe), SYNC_CONFIG.VSHIFT,
        )

    def score_crops_in_context(self, crops_bgr: np.ndarray, audio: np.ndarray) -> SyncScore:
        """Scores of (T, 224, 224, 3) BGR crops against 16 kHz mono int16 audio that starts
        VSHIFT frames before the first crop and ends VSHIFT frames after the last.

        score_crops compares the windows near a clip's ends with zero-padded audio at the
        larger offsets; here every offset of the ±VSHIFT search compares real audio, which
        matters for windows of a few seconds cut from a longer video. The offset has
        score_crops' sign: -k when the audio is k frames late.

        Raises:
            ValueError: the audio is not (T + 2 VSHIFT) frames long, or T has no window.
        """
        vshift = SYNC_CONFIG.VSHIFT
        n_windows = len(crops_bgr) - SYNC_CONFIG.WINDOW_FRAMES
        if n_windows <= 0:
            raise ValueError(f"{len(crops_bgr)} frames have no {SYNC_CONFIG.WINDOW_FRAMES}-frame window to score")
        if len(audio) != (len(crops_bgr) + 2 * vshift) * SAMPLES_PER_FRAME:
            raise ValueError(
                f"{len(crops_bgr)} frames need the audio of {len(crops_bgr) + 2 * vshift} frames "
                f"(±{vshift} around them), got {len(audio)} samples"
            )
        distances = shifted_distances(
            self._lip_features(crops_bgr, n_windows), self._audio_features(audio, n_windows + 2 * vshift), vshift,
        )
        return confidence_from_distances(distances, vshift)

    def score(self, frames_rgb: np.ndarray, audio: np.ndarray) -> SyncScore:
        """Scores of (T, H, W, 3) RGB uint8 frames at 25 fps and their 16 kHz mono int16 audio."""
        return self.score_crops(self.face_crops(frames_rgb), audio)
