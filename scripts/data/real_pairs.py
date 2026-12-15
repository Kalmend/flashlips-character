"""
Real pairs for LipsChange (Stage 1.5), made from the character's own footage
(docs/tickets/experiments/tickets/EX-33-lipschange-on-real-pairs; the design and its numbers
are in docs/tickets/research/tickets/RS-08-why-our-lipschange-moves-the-mouth-less, section 3).

For a frame A, a donor frame B of A's own video lends the base editor's hole region.
The pair's input ("source") is A with that region taken from B: the region is all B's
pixels, blended into A over a band of PASTE_FEATHER_PX outside the region's edge, and
beyond the band it is A's. The mouth code is A's and the target is A itself.

Donors (DonorTable):
- B is a frame of A's own source video (character_metadata.frame_videos), as A's reference
  is (data/visual_editor_dataset.py): a donor from another session, with its own lighting,
  clothes and camera, would leave a seam around the pasted region that no input at
  inference has. With one video, every frame's video is the character's.
- B is a frame of the run's training split (VisualEditorDataset's train_split) and at least
  DONOR_MIN_GAP_SECONDS from A, counted in frames at the character's rate, as the splits
  count their gaps. A video with no training frame (held out whole, as
  tools/address_splits.py holds out addresses) takes its donors from its own frames of A's
  split, at the same gap from A, as it takes its references (fixed_references).
- Each video's candidates are cut into OPENING_GROUPS groups of equal size by mouth
  opening: the inner-lip gap of their InsightFace landmarks
  (evaluation/crop_margin.inner_lip_gap). For A, B's group is drawn at random, then B is
  the frame of that group of A's video nearest to A in pose: the RMS distance over the
  landmarks that do not move with the mouth, the ones the stable-point alignment fits
  (PipelineConfig.STABLE_LANDMARK_IDX).
- The nearest pose alone picks a similar mouth (RS-08, five-point crops: r 0.61 between
  A's and B's openings), which would teach LipsChange to copy the mouth it sees. Drawing
  the group first keeps the openings independent (r 0.06) and the poses within about a pixel.
- The nearest donor of every frame in every group is found once, from the landmarks, when
  the dataset is built, video by video: the cost is the sum over the videos of their
  frames times their candidates. The training split draws a sample's group afresh each
  time the sample is loaded; the other splits draw it once per frame from the dataset's
  seed, so every pass sees the same pairs.

The hole region is the base editor's fixed editor mask (models/editor_mask.py). A landmark
mask is refused: it follows each frame's own jaw, so the outline of the pasted region would
show A's mouth.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from ..evaluation.crop_margin import inner_lip_gap
from ..models.editor_mask import EDITOR_MASK_FIXED, EditorMask
from .character_metadata import character_frame_rate, frame_videos, source_videos
from .config import CONFIG as PIPELINE_CONFIG, FileNames as FILES
from .crop import scaled_px
from .editor_mask_files import read_frame_list, train_split_file
from .visual_editor_dataset import DEFAULT_RNG_SEED, VisualEditorDataset

logger = logging.getLogger(__name__)

# A donor is at least this far from its frame (RS-08 measured its donors at 1 s)
DONOR_MIN_GAP_SECONDS: float = 1.0
# The donor's opening is drawn among this many groups of equal size: fifths (RS-08)
OPENING_GROUPS: int = 5
# The pasted region is blended into the frame over this many pixels outside its edge, in
# the default crop's pixels, scaled with the crop's face (data/crop.py)
PASTE_FEATHER_PX: int = 4
# Frames whose distances to every candidate are computed at once
_DISTANCE_CHUNK: int = 512

# The record of a real-pair run's donors and paste, in its checkpoints' extra_state
REAL_PAIRS_RECORD_KEY = "real_pairs"


def check_fixed_hole(editor_mask: EditorMask) -> EditorMask:
    """editor_mask, if it is a fixed mask: the region real pairs take from the donor.

    Raises:
        ValueError: it is a landmark mask.
    """
    if editor_mask.kind != EDITOR_MASK_FIXED:
        raise ValueError(
            f"Real pairs take the base editor's hole region from a donor frame, and its editor mask is "
            f"{editor_mask.describe()}: a landmark mask follows each frame's own jaw, so the outline of the "
            "pasted region would show the frame's mouth. Fine-tune a Stage 1 editor trained with a fixed "
            "editor mask (training.editor_mask=fixed_*), or use the synthetic pairs."
        )
    return editor_mask


def opening_groups(openings: np.ndarray, n_groups: int = OPENING_GROUPS) -> np.ndarray:
    """(M,) the group of each opening, 0 for the most closed to n_groups - 1 for the most
    open: groups of equal size (within one) by rank, ties in the given order.

    Raises:
        ValueError: fewer openings than groups.
    """
    openings = np.asarray(openings, dtype=np.float64)
    if len(openings) < n_groups:
        raise ValueError(f"{len(openings)} frames cannot make {n_groups} opening groups")
    groups = np.empty(len(openings), dtype=np.int64)
    groups[np.argsort(openings, kind="stable")] = np.arange(len(openings)) * n_groups // len(openings)
    return groups


def pose_features(landmarks: np.ndarray) -> np.ndarray:
    """(N, 2K) float64: the K landmarks of each frame that do not move with the mouth
    (PipelineConfig.STABLE_LANDMARK_IDX), flattened."""
    landmarks = np.asarray(landmarks, dtype=np.float64)
    return landmarks[:, list(PIPELINE_CONFIG.STABLE_LANDMARK_IDX)].reshape(len(landmarks), -1)


@dataclass(frozen=True)
class DonorTable:
    """The donor of each frame in each opening group: the candidate of that group of the
    frame's own video nearest to the frame in pose, at least min_gap frames from it.

    Attributes:
        frames:     (N,) the frames donors are found for, in their split's order.
        candidates: (M,) the frames donors are drawn from, video after video (ascending):
                    each video's training frames in the training split's order, or for a
                    video held out whole its frames among `frames`, in their order.
        groups:     (M,) each candidate's opening group among its video's candidates
                    (opening_groups).
        donors:     (N, n_groups) the donor of each frame in each group.
        distances:  (N, n_groups) its pose distance from the frame: the RMS over the stable
                    landmarks of the distance between the two frames' points, in crop pixels.
        min_gap:    the fewest frames between a frame and its donor.
        held_out_videos: (H,) ascending, the videos of frames that have no training frame,
                    whose candidates are their own frames among `frames`.
    """
    frames: np.ndarray
    candidates: np.ndarray
    groups: np.ndarray
    donors: np.ndarray
    distances: np.ndarray
    min_gap: int
    held_out_videos: np.ndarray

    @property
    def n_groups(self) -> int:
        return self.donors.shape[1]


def _video_donors(
    landmarks: np.ndarray,
    frames: np.ndarray,
    candidates: np.ndarray,
    min_gap: int,
    n_groups: int,
    described: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(groups, donors, distances) of the frames of one video among its candidates: the
    candidates' opening groups, and DonorTable's donors and distances of the frames.

    Args:
        described: the video and its candidates, for the errors' messages.

    Raises:
        ValueError: fewer candidates than groups, or a frame without a candidate of some
            group at least min_gap frames away.
    """
    if len(candidates) < n_groups:
        raise ValueError(
            f"{described} cannot make {n_groups} opening groups: a frame's donors are frames of its own video. "
            "Leave the video's frames out of the splits (tools/address_splits.py split --exclude-frames)"
        )
    groups = opening_groups(inner_lip_gap(landmarks[candidates]), n_groups)
    a, b = pose_features(landmarks[frames]), pose_features(landmarks[candidates])
    n_points = a.shape[1] // 2
    b_sq = (b ** 2).sum(1)
    members = [np.flatnonzero(groups == g) for g in range(n_groups)]

    donors = np.empty((len(frames), n_groups), dtype=np.int64)
    distances = np.empty((len(frames), n_groups), dtype=np.float64)
    for start in range(0, len(frames), _DISTANCE_CHUNK):
        rows = slice(start, start + _DISTANCE_CHUNK)
        squared = np.maximum((a[rows] ** 2).sum(1)[:, None] + b_sq[None] - 2.0 * a[rows] @ b.T, 0.0)
        squared[np.abs(frames[rows, None] - candidates[None]) < min_gap] = np.inf
        for g, group in enumerate(members):
            within = squared[:, group]
            best = within.argmin(1)
            best_squared = within[np.arange(len(best)), best]
            if not np.isfinite(best_squared).all():
                frame = int(frames[rows][~np.isfinite(best_squared)][0])
                raise ValueError(
                    f"Frame {frame} has no donor of opening group {g} at least {min_gap} frames away among "
                    f"{described}: a frame's donors are frames of its own video, and these are too few or too "
                    "near it for real pairs. Leave the video's frames out of the splits "
                    "(tools/address_splits.py split --exclude-frames)"
                )
            donors[rows, g] = candidates[group[best]]
            distances[rows, g] = np.sqrt(best_squared / n_points)
    return groups, donors, distances


def donor_table(
    landmarks: np.ndarray,
    videos: np.ndarray,
    frames: Sequence[int],
    candidates: Sequence[int],
    min_gap: int,
    n_groups: int = OPENING_GROUPS,
    video_names: Optional[Sequence[str]] = None,
) -> DonorTable:
    """The DonorTable of frames, each frame's donors among the candidates of its own video
    (the module's docstring).

    A frame's candidates are the candidates of its video, in their given order. A video
    with no candidate (held out whole: none of its frames trains) takes its own frames
    among `frames` instead, in their order; min_gap keeps every donor away from its frame,
    whichever split it is of. Each video's candidates are cut into their own opening
    groups. With one video, the table is that of one pool of all the candidates.

    Args:
        landmarks:   (T, 106, 2) InsightFace landmarks of the character's frames, in crop
                     pixels (a memory map is read video by video).
        videos:      (T,) each of the character's frames' video (character_metadata.frame_videos).
        frames:      the frames to find donors for (indices into landmarks).
        candidates:  the frames donors may be: the run's training split's.
        min_gap:     the fewest frames between a frame and its donor; at least 1.
        n_groups:    the number of opening groups.
        video_names: the videos' names by number, for the errors' messages.

    Raises:
        ValueError: landmarks and videos of different lengths; min_gap below 1; a video
            with fewer candidates than groups, or a frame without a candidate of its video
            of some group at least min_gap frames away.
    """
    landmarks = np.asarray(landmarks)
    videos = np.asarray(videos, dtype=np.int64)
    frames = np.asarray(frames, dtype=np.int64)
    candidates = np.asarray(candidates, dtype=np.int64)
    if len(videos) != len(landmarks):
        raise ValueError(
            f"The landmarks hold {len(landmarks)} frames and the videos {len(videos)}: they must be of the "
            "same frames (metadata.json's videos and landmarks/landmarks.npy). Prepare the character again"
        )
    if min_gap < 1:
        raise ValueError(f"A donor is at least 1 frame from its frame, got a gap of {min_gap}")

    frame_order = np.argsort(videos[frames], kind="stable")
    candidate_order = np.argsort(videos[candidates], kind="stable")
    ordered_candidate_videos = videos[candidates][candidate_order]
    split_videos, starts, counts = np.unique(videos[frames][frame_order], return_index=True, return_counts=True)

    donors = np.empty((len(frames), n_groups), dtype=np.int64)
    distances = np.empty((len(frames), n_groups), dtype=np.float64)
    pooled, pooled_groups, held_out = [], [], []
    for video, start, count in zip(split_videos.tolist(), starts, counts):
        at = frame_order[start:start + count]  # the video's frames' positions in frames
        first, end = np.searchsorted(ordered_candidate_videos, [video, video + 1])
        own = candidates[candidate_order[first:end]]
        name = f"video {video}" + (f" ({video_names[video]})" if video_names is not None else "")
        if len(own):
            described = f"the {len(own)} training frames of {name}"
        else:
            own = frames[at]
            held_out.append(video)
            described = f"the {len(own)} frames of {name}, held out whole"
        groups, donors[at], distances[at] = _video_donors(landmarks, frames[at], own, min_gap, n_groups, described)
        pooled.append(own)
        pooled_groups.append(groups)
    return DonorTable(
        frames=frames,
        candidates=np.concatenate([np.zeros(0, dtype=np.int64)] + pooled),
        groups=np.concatenate([np.zeros(0, dtype=np.int64)] + pooled_groups),
        donors=donors,
        distances=distances,
        min_gap=int(min_gap),
        held_out_videos=np.asarray(held_out, dtype=np.int64),
    )


def paste_weight(region: np.ndarray, feather_px: int) -> np.ndarray:
    """(H, W) float32 weight of the donor's pixels: 1 on the region, falling smoothly to 0
    at feather_px outside its edge (0 beyond).

    Raises:
        ValueError: feather_px below 1.
    """
    if feather_px < 1:
        raise ValueError(f"The paste's feather is at least 1 pixel, got {feather_px}")
    outside = (~np.asarray(region, dtype=bool)).astype(np.uint8)
    # Each pixel's distance to the nearest pixel of the region (0 on the region)
    distance = cv2.distanceTransform(outside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    t = np.clip(distance / float(feather_px), 0.0, 1.0)
    return (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)


def paste(frame: torch.Tensor, donor: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The frame with the donor's pixels blended in by weight (paste_weight): the donor's
    exactly where the weight is 1, the frame's exactly where it is 0."""
    return weight * donor + (1.0 - weight) * frame


def _training_frames(data_dir: Path, train_split: str) -> np.ndarray:
    split_file = train_split_file(data_dir, train_split)
    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")
    return read_frame_list(split_file)


class RealPairDataset(VisualEditorDataset):
    """VisualEditorDataset whose samples are also LipsChange's real pairs (the module's
    docstring). Each sample has VisualEditorDataset's entries, with A as its target, and:
        source     (3, S, S) A with the editor mask's region taken from the donor frame,
                   feathered over PASTE_FEATHER_PX (scaled to the crop) outside its edge
        donor_idx  the donor frame's index in the character data

    A frame's donor is a frame of its own video: of the training split (train_split), or
    for a video held out whole, of its own frames of the dataset's split (donor_table). The
    donor is flipped with A, and the pasted region with it.

    Args: VisualEditorDataset's; editor_mask must name a fixed mask. train_split is the
        file under stage1/splits/ whose frames the donors are drawn from (and, on the
        training split, the frames the dataset holds).

    Raises:
        ValueError: a landmark editor mask (check_fixed_hole), or a video with too few
            candidates for a donor of every group (donor_table); VisualEditorDataset's errors.
        FileNotFoundError: the landmarks, the training split or metadata.json is missing;
            VisualEditorDataset's errors.
    """

    def __init__(
        self,
        character_name: str,
        data_root: Path,
        split: str = "train",
        rng_seed: int = DEFAULT_RNG_SEED,
        editor_mask: str = EDITOR_MASK_FIXED,
        train_split: str = FILES.TRAIN_SPLIT,
    ):
        super().__init__(character_name, data_root, split=split, rng_seed=rng_seed, editor_mask=editor_mask,
                         train_split=train_split)
        check_fixed_hole(self.editor_mask)

        if not self.landmarks_file.exists():
            raise FileNotFoundError(
                f"Landmarks not found: {self.landmarks_file}. "
                "Prepare the character: python -m flash_lips.scripts.preprocessing.prepare_character "
                f"--video <video> --name {character_name}"
            )
        self.frame_rate = character_frame_rate(self.data_dir)
        min_gap = int(round(DONOR_MIN_GAP_SECONDS * self.frame_rate))
        self.donors = donor_table(
            np.load(self.landmarks_file, mmap_mode="r"), frame_videos(self.data_dir), self.frame_indices,
            _training_frames(self.data_dir, train_split), min_gap,
            video_names=[video.name for video in source_videos(self.data_dir)],
        )
        # Unaugmented splits: one opening group per frame, drawn once
        self._fixed_donor_groups = np.random.default_rng(rng_seed).integers(
            0, self.donors.n_groups, len(self.frame_indices))

        self.feather_px = scaled_px(PASTE_FEATHER_PX, self.crop.face_scale)
        self.paste_weight = torch.from_numpy(paste_weight(self.editor_mask.region, self.feather_px))[None]

        distances = self.donors.distances
        held_out = len(self.donors.held_out_videos)
        logger.info(
            f"Real pairs ({split}): donors of each frame's own video, {len(np.unique(self.sample_videos))} "
            f"video(s), from {train_split}"
            + (f" ({held_out} held out whole draw from their own {split} frames)" if held_out else "")
            + f": {len(self.donors.candidates)} candidate frames in {self.donors.n_groups} opening groups per "
            f"video, at least {min_gap} frames away; pose distance median {np.median(distances):.2f} px, "
            f"p90 {np.percentile(distances, 90):.2f} px; paste feathered over {self.feather_px} px"
        )

    def record(self) -> Dict[str, Any]:
        """How the pairs are made, for a checkpoint's extra_state."""
        return {REAL_PAIRS_RECORD_KEY: {
            "donors_from_own_video": True,
            "donor_min_gap_frames": self.donors.min_gap,
            "opening_groups": self.donors.n_groups,
            "pose_landmarks": list(PIPELINE_CONFIG.STABLE_LANDMARK_IDX),
            "paste_feather_px": self.feather_px,
        }}

    def _paired_entries(
        self, idx: int, frame_idx: int, target: torch.Tensor,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        if self.augment:
            group = self._draws().randint(0, self.donors.n_groups)
        else:
            group = self._fixed_donor_groups[idx]
        donor_idx = int(self.donors.donors[idx, group])
        source = paste(target, self._load_frame(donor_idx), self.paste_weight)
        return {"source": source}, {"donor_idx": donor_idx}
