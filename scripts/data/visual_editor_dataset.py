"""
PyTorch Dataset for Stage 1 (Visual Editor + Lips Encoder) training.

Reads pre-processed character data from disk:
    data/characters/{name}/frames/         face crops (S×S PNG, the character's crop: data/crop.py)
    data/characters/{name}/landmarks/      landmarks.npy, blendshapes.npy
    data/characters/{name}/stage1/splits/  train.txt / val.txt / test.txt
    data/characters/{name}/stage1/references/

Each sample is one frame: target, masked target, a random reference, masks,
and the per-frame 52-D MediaPipe blendshape vector.

Run data preparation first:
    python -m flash_lips.scripts.data.prepare_character --video ... --name <name>
    python -m flash_lips.scripts.preprocessing.extract_blendshapes --name <name>
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, get_worker_info

from ..models.config import VISUAL_EDITOR_CONFIG
from ..models.editor_mask import EDITOR_MASK_LANDMARKS
from .character_metadata import character_frame_rate, frame_videos, source_videos
from .config import CONFIG as PIPELINE_CONFIG, FileNames as FILES
from .crop import character_crop
from .editor_mask_files import (
    load_editor_mask,
    masked_latent_files,
    outside_frames,
    precompute_command,
    read_frame_list,
    train_split_file,
)
from .latent_cache import CACHED_SUFFIX, FLIPPED_KEY, LATENT_KEYS, REFERENCE_KEY, LatentCache

_ROOT = Path(__file__).parents[2]  # flash_lips/

logger = logging.getLogger(__name__)

# Seed of the reference and flip draws
DEFAULT_RNG_SEED = 42

# The split that is augmented: random reference and flip per sample
_TRAIN_SPLIT = Path(FILES.TRAIN_SPLIT).stem


def blendshape_flip_order(names: Sequence[str]) -> np.ndarray:
    """Column order that mirrors a blendshape vector: `vector[order]` is the vector of
    the horizontally flipped face.

    Every `*Left` coefficient takes its `*Right` partner's value and the reverse
    (mouthLeft/mouthRight, mouthSmileLeft/mouthSmileRight, eyeBlinkLeft/eyeBlinkRight, ...);
    the others keep their place.

    Raises:
        ValueError: a `*Left` or `*Right` name has no partner.
    """
    index = {name: i for i, name in enumerate(names)}
    order = np.arange(len(names))
    for i, name in enumerate(names):
        for side, other in (("Left", "Right"), ("Right", "Left")):
            if name.endswith(side):
                partner = name[: -len(side)] + other
                if partner not in index:
                    raise ValueError(f"Blendshape {name!r} has no {partner!r} to swap with")
                order[i] = index[partner]
    return order


def frames_on_disk(frames_dir: Path) -> np.ndarray:
    """(K,) int64, ascending: the numbers of the frame files (<number>.png) in a directory."""
    return np.sort(np.fromiter(
        (int(name[:-4]) for name in os.listdir(frames_dir) if name.endswith(".png")), dtype=np.int64))


def fixed_references(
    frames: np.ndarray,
    videos: np.ndarray,
    pool: np.ndarray,
    pool_start: np.ndarray,
    pool_size: np.ndarray,
    seed: int,
    min_gap: int,
) -> np.ndarray:
    """(N,) int64: one reference per frame, drawn once from seed among its video's part of the
    reference pool (VisualEditorDataset's unaugmented splits).

    The draw is RandomState(seed).randint over the frames' pool sizes: with one video, the
    draw of a single pool. A reference that is itself a frame of the split and closer than
    min_gap to its frame (a video held out whole takes its references from its held-out
    frames) is drawn again among its video's references that are not, from
    default_rng([seed, i]) for the frame's position i. A reference of another split (a
    training frame) is kept wherever it is: the split put its own gap there.

    Args:
        frames:        (N,) the split's frames.
        videos:        (N,) each frame's video.
        pool:          (R,) the references, grouped by video.
        pool_start, pool_size: (V,) where each video's references are in pool, and how many.

    Raises:
        ValueError: a frame's video has no reference that is not a frame of the split within
            min_gap of it.
    """
    frames = np.asarray(frames, dtype=np.int64)
    if not len(frames):
        return np.zeros(0, dtype=np.int64)
    sizes = pool_size[videos]
    # A scalar high draws as the draw of a single pool did
    high = int(sizes[0]) if (sizes == sizes[0]).all() else sizes
    offsets = np.random.RandomState(seed).randint(0, high, len(frames))
    references = pool[pool_start[videos] + offsets].astype(np.int64)
    held_out = np.isin(pool, frames)  # the pool's frames of this split

    def too_near(refs: np.ndarray, in_split: np.ndarray, frame) -> np.ndarray:
        return in_split & (np.abs(refs - frame) < min_gap)

    pool_index = pool_start[videos] + offsets
    for i in np.flatnonzero(too_near(references, held_out[pool_index], frames)):
        video = videos[i]
        own = slice(pool_start[video], pool_start[video] + pool_size[video])
        eligible = pool[own][~too_near(pool[own], held_out[own], frames[i])]
        if not len(eligible):
            raise ValueError(
                f"Frame {frames[i]} has no reference of its video at least {min_gap} frames from it: "
                f"its video's {pool_size[video]} references are frames of its split, all nearer"
            )
        references[i] = eligible[np.random.default_rng([seed, int(i)]).integers(len(eligible))]
    return references


class VisualEditorDataset(Dataset):
    """
    Per-frame dataset for Stage 1 training.

    Loads one frame at a time (no temporal context needed — Stage 1 is
    trained per-frame). Each item contains (S: the side of the character's crop, self.crop):
        target          full face crop (3, S, S) in [0, 1]
        target_masked   same crop with its editor mask zeroed: the editor's input
        reference       a reference frame from the character's reference pool, of the
                        frame's own video
        mouth_mask      the target's landmark mouth mask (1, S, S): the lips encoder
                        crops the mouth from it
        reference_mask  the reference's landmark mouth mask
        editor_mask     the target's editor mask (1, S, S): the region zeroed in
                        target_masked, which the editor generates
        reference_editor_mask  the reference's editor mask
        lips_mask       tight lips mask for L_lips loss; zeros if unavailable
        blendshapes     52-D MediaPipe ARKit coefficients for this frame
        frame_idx       integer index of this frame in the character data

    The masks are drawn in the crop's pixels at its face's scale (MaskGenerator.for_crop).
    The editor mask (models/editor_mask.py) is each frame's landmark mouth mask, or with
    the name of a fixed mask (editor_mask="fixed", "fixed_raised16", ...) the character's
    region of that mask for every frame, read from beside the pre-computed latents
    (data/editor_mask_files.py).

    A frame's reference is one of the pool's frames of its own video (metadata.json's
    source videos, character_metadata.frame_videos): a character of many sessions never
    pairs a frame with another session's face. Every video with frames in the split must
    have references in the pool. With one video, the pool is the frame's video's.

    On the training split, each sample draws its reference from its video's references and
    a horizontal flip (p=0.5, FlashLips Appendix A.1) that applies to all spatial
    tensors. A flipped sample's blendshapes swap their left/right pairs, and its
    pre-computed latents are the stored latents of the flipped images. A subclass adds
    its own entries through _paired_entries (data/real_pairs.py: LipsChange's real pairs).

    With latent_cache and no pre-computed latents, the latents come from the character's
    latent cache (data/latent_cache.py), of the flipped images for a flipped sample: each
    sample has z_target, z_target_masked, z_reference and z_reference_masked, zeros where
    the cache holds none, each with its flag <key>_cached, and latent_flipped and
    reference_idx, which the trainer needs to encode the missing ones and store them.

    The other splits are not augmented: no flip, and each frame's reference is
    drawn once from rng_seed (fixed_references), so every pass returns the same samples
    whatever the number of DataLoader workers. A reference that is a frame of the same
    split (a video held out whole) is at least CONFIG.SPLIT_GAP_SECONDS from its frame.

    Each DataLoader worker draws from its own RNG, seeded from the worker's torch
    seed and rng_seed: workers and ranks draw different sequences, and a run is
    reproducible from its torch seed and rng_seed. Outside a worker the draws come
    from a RandomState seeded with rng_seed.

    Attributes:
        frame_indices: (N,) int64 the split's frames, in its file's order.
        sample_videos: (N,) int64 each sample's video (character_metadata.frame_videos).
        ref_indices:   the reference pool's frames, in its file's order.

    Args:
        character_name: Directory name under data_root.
        data_root:       Root directory containing character subdirectories.
        split:           "train", "val", or "test". The training split is augmented.
        rng_seed:        Seed of the reference and flip draws.
        editor_mask:     The editor mask's name, models.editor_mask.EDITOR_MASKS; the
                         loaded mask is self.editor_mask.
        train_split:     The file under stage1/splits/ that holds the run's training frames:
                         train.txt, or a part of it (a subset of its videos). The training
                         split reads its frames from it, and a fixed region made from the
                         character's own frames must have been made from it.
        latent_cache:    Without pre-computed latents, read the latents from the
                         character's latent cache (training.latent_cache): a fixed editor
                         mask is needed, and a borrowed region needs no latents' record
                         (editor_mask_files.load_editor_mask's without_latents). With
                         pre-computed latents, these are read and the cache is not used.

    Raises:
        FileNotFoundError: a required file is missing (metadata.json, which records the
            crop, among them); a frame of the split or of the reference pool has no frame
            file; for a fixed mask, its region or record (precompute_latents --editor-mask
            <name> writes them).
        ValueError: an unknown editor mask; a fixed mask's record does not match its
            shape, the crop, its region or the training split
            (data/editor_mask_files.load_editor_mask); the split or the pool holds a frame
            whose mouth leaves a borrowed region (editor_mask_files.outside_frames); the
            training split file holds frames that are not in train.txt; a frame of the split
            or the pool is not one of metadata.json's videos; a video of the split has no
            reference in the pool, or (unaugmented splits) only frames of the split near a
            frame; or the pre-computed latents are not of the crop's latent size; with
            latent_cache and no pre-computed latents, the editor mask is not a fixed one, or
            the cache holds the latents of other frames or another region (LatentCache.open).
    """

    def __init__(
        self,
        character_name: str,
        data_root: Path = _ROOT / "data/characters",
        split: str = "train",
        rng_seed: int = DEFAULT_RNG_SEED,
        editor_mask: str = EDITOR_MASK_LANDMARKS,
        train_split: str = FILES.TRAIN_SPLIT,
        latent_cache: bool = False,
    ):
        super().__init__()
        self.character_name = character_name
        self.data_dir = Path(data_root) / character_name
        self.split = split

        self.augment = split == _TRAIN_SPLIT
        self.rng_seed = rng_seed
        self.rng = np.random.RandomState(rng_seed)
        self._rng_worker_seed = None  # torch seed of the worker self.rng was seeded for

        # --- Split indices: (N,) int64 ---
        if self.augment:
            split_file = train_split_file(self.data_dir, train_split)
        else:
            split_file = self.data_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")
        self.split_file = split_file
        self.frame_indices = read_frame_list(split_file)
        if self.augment and train_split != FILES.TRAIN_SPLIT:
            # A run's training frames are training frames: never a val or test frame
            full_split = train_split_file(self.data_dir)
            if not full_split.exists():
                raise FileNotFoundError(f"Split file not found: {full_split}")
            stray = self.frame_indices[~np.isin(self.frame_indices, read_frame_list(full_split))]
            if len(stray):
                raise ValueError(
                    f"{split_file.name} holds {len(stray)} frames that are not in {FILES.TRAIN_SPLIT} "
                    f"(e.g. {stray[:5].tolist()}): a run's training split is a part of the character's"
                )

        # --- Reference pool: (R,) int64 ---
        ref_file = (
            self.data_dir
            / FILES.STAGE1_DIR
            / FILES.REFERENCE_DIR
            / FILES.REFERENCE_INDICES_FILE
        )
        if not ref_file.exists():
            raise FileNotFoundError(
                f"Reference pool not found: {ref_file}. Run data preparation first."
            )
        pool = read_frame_list(ref_file)
        self.ref_indices = pool.tolist()

        # --- Frame integrity check ---
        # If any frame referenced by the split file or the pool is missing on disk, they
        # are stale (frames were deleted without running sync_character_data).
        on_disk = frames_on_disk(self.data_dir / FILES.FRAMES_DIR)
        for listed, frames in ((split_file.name, self.frame_indices), (FILES.REFERENCE_INDICES_FILE, pool)):
            missing = frames[~np.isin(frames, on_disk)]
            if len(missing):
                raise FileNotFoundError(
                    f"{len(missing)} frame(s) in {listed} are missing from disk "
                    f"(e.g. {missing[:5].tolist()}{' ...' if len(missing) > 5 else ''}).  "
                    f"Did you delete frames manually?  Run:\n"
                    f"    python -m flash_lips.scripts.tools.sync_character_data "
                    f"--name {character_name}"
                )

        # --- Blendshapes (fail fast) ---
        self.landmarks_file = self.data_dir / "landmarks" / "landmarks.npy"
        self.blendshapes_file = self.data_dir / "landmarks" / "blendshapes.npy"
        if not self.blendshapes_file.exists():
            raise FileNotFoundError(
                f"Blendshapes not found: {self.blendshapes_file}. "
                "Run: python -m flash_lips.scripts.preprocessing.extract_blendshapes "
                f"--name {character_name}"
            )

        # --- Blendshape column names (fail fast): a flip swaps the left/right pairs ---
        names_file = self.data_dir / "landmarks" / FILES.BLENDSHAPE_NAMES_FILE
        if not names_file.exists():
            raise FileNotFoundError(
                f"Blendshape names not found: {names_file}. The flip augmentation swaps "
                "the left/right blendshapes by name. Run: python -m "
                f"flash_lips.scripts.preprocessing.extract_blendshapes --name {character_name}"
            )
        self._blendshape_flip_order = blendshape_flip_order(json.loads(names_file.read_text()))

        # Lazy-loaded per worker to avoid Windows pickling overhead.
        self._landmarks = None
        self._blendshapes = None
        self.mask_generator = None

        # --- The crop the frames were cut with: their size, and the face's scale in them ---
        self.crop = character_crop(self.data_dir)
        logger.info(f"Crop: {self.crop.describe()}")

        # --- The editor's input mask (fail fast: a fixed mask's region must match its record) ---
        self.editor_mask = load_editor_mask(self.data_dir, editor_mask, train_split, without_latents=latent_cache)
        logger.info(f"Editor mask: {self.editor_mask.describe()}")
        # A borrowed region does not hide every frame's mouth: those frames are in no split
        outside = outside_frames(self.data_dir, self.editor_mask.name)
        if outside is not None:
            for listed, frames in ((split_file.name, self.frame_indices), (FILES.REFERENCE_INDICES_FILE, pool)):
                shown = frames[np.isin(frames, outside)]
                if len(shown):
                    raise ValueError(
                        f"{len(shown)} frame(s) of {listed} (e.g. {shown[:5].tolist()}) have a mouth-and-jaw hull "
                        f"outside the {self.editor_mask.name} region borrowed from another character, which "
                        f"would leave their mouth visible: leave out the frames "
                        f"{FILES.EDITOR_MASK_OUTSIDE_PATTERN.format(self.editor_mask.name)} lists when writing "
                        "the splits and selecting the pool (tools/address_splits.py --exclude-frames)"
                    )

        # --- Pre-computed VAE latents (optional, produced by precompute_latents.py) ---
        # When present, they replace the frozen VAE encodes of fixed frames (about a
        # quarter of a Stage 1 step on a T4). A flipped sample takes its latents from
        # the files of the flipped frames. The masked latents are those of the editor mask.
        latents_dir = self.data_dir / FILES.LATENTS_DIR
        self._latents_full_file   = latents_dir / FILES.LATENTS_FILE
        self._latents_full_flipped_file   = latents_dir / FILES.LATENTS_FLIPPED_FILE
        self._latents_masked_file, self._latents_masked_flipped_file = masked_latent_files(
            latents_dir, self.editor_mask.name,
        )
        latent_files = [
            self._latents_full_file, self._latents_masked_file,
            self._latents_full_flipped_file, self._latents_masked_flipped_file,
        ]
        missing_latents = [f.name for f in latent_files if not f.exists()]
        if 0 < len(missing_latents) < len(latent_files):
            raise FileNotFoundError(
                f"Incomplete pre-computed latents in {latents_dir}: missing {missing_latents}. "
                f"Run: {precompute_command(character_name, self.editor_mask.name, overwrite=True)}"
            )
        self.has_precomputed_latents = not missing_latents
        if self.has_precomputed_latents:
            latent_side = self.crop.face_size // VISUAL_EDITOR_CONFIG.VAE_DOWNSAMPLING
            for path in latent_files:
                if np.load(path, mmap_mode="r").shape[2:] != (latent_side, latent_side):
                    raise ValueError(
                        f"{path} holds latents of another size than the {latent_side}x{latent_side} of the "
                        f"crop {self.crop.describe()}: they were made from other frames. "
                        f"Run: {precompute_command(character_name, self.editor_mask.name, overwrite=True)}"
                    )
            logger.info(
                f"Pre-computed latents found for '{character_name}' — "
                "VAE encode will be skipped during training."
            )
        elif not latent_cache:
            logger.info(
                f"No pre-computed latents for '{character_name}'. "
                f"Run: {precompute_command(character_name, self.editor_mask.name)}"
            )
        self._latents = None  # lazy-loaded: {flipped: (full, masked)}

        # (F,) each of the character's frames' video
        videos = frame_videos(self.data_dir)

        # --- The latent cache: the latents training encodes on first use ---
        self.latent_cache = None
        if latent_cache and not self.has_precomputed_latents:
            created_at = json.loads((self.data_dir / FILES.METADATA_FILE).read_text(encoding="utf-8")).get("created_at")
            self.latent_cache = LatentCache(self.data_dir, self.editor_mask, self.crop, len(videos), created_at).open()
            filled = ", ".join(f"{name} {count}" for name, count in self.latent_cache.filled_counts().items())
            logger.info(f"Latent cache {self.latent_cache.directory}, filled rows of {len(videos)}: {filled}")
        elif latent_cache:
            logger.info("Pre-computed latents found: they are read, and the latent cache is not used")

        # --- Each frame's references: the pool's frames of its video ---
        for listed, frames in ((split_file.name, self.frame_indices), (FILES.REFERENCE_INDICES_FILE, pool)):
            beyond = frames[frames >= len(videos)]
            if len(beyond):
                raise ValueError(
                    f"{listed} holds frames beyond the {len(videos)} of {FILES.METADATA_FILE}'s videos "
                    f"(e.g. {beyond[:5].tolist()})"
                )
        n_videos = int(videos[-1]) + 1
        pool_videos = videos[pool]
        # The pool grouped by video, each video's references in the pool file's order
        self._pool = pool[np.argsort(pool_videos, kind="stable")]
        self._pool_size = np.bincount(pool_videos, minlength=n_videos)
        self._pool_start = np.concatenate([[0], np.cumsum(self._pool_size)[:-1]]).astype(np.int64)
        self.sample_videos = videos[self.frame_indices]
        without = np.unique(self.sample_videos[self._pool_size[self.sample_videos] == 0])
        if len(without):
            names = [source_videos(self.data_dir)[v].name for v in without[:5]]
            raise ValueError(
                f"{len(without)} video(s) with frames in {split_file.name} have no reference in the pool "
                f"(e.g. {', '.join(names)}): a frame takes its reference from its own video. Select the pool "
                "again, which selects each video's references (character_data_pipeline.select_reference_pool: "
                "prepare_character, or tools/address_splits.py split)"
            )
        if self.augment:
            self._fixed_ref_indices = None
        else:
            # Unaugmented splits: one reference per frame, drawn once, never a neighbour in the split
            min_gap = max(round(PIPELINE_CONFIG.SPLIT_GAP_SECONDS * character_frame_rate(self.data_dir)), 1)
            self._fixed_ref_indices = fixed_references(
                self.frame_indices, self.sample_videos, self._pool, self._pool_start, self._pool_size,
                rng_seed, min_gap,
            )

        logger.info(
            f"VisualEditorDataset: {len(self.frame_indices)} {split} frames ({split_file.name}) of "
            f"{len(np.unique(self.sample_videos))} video(s), {len(self.ref_indices)} reference frames — "
            f"{character_name}"
        )

    def __len__(self) -> int:
        return len(self.frame_indices)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        """Lazy-load landmarks, blendshapes, latents and build MaskGenerator in worker."""
        if self.mask_generator is not None:
            return
        if not self.landmarks_file.exists():
            raise FileNotFoundError(
                f"Landmarks not found: {self.landmarks_file}. "
                "Prepare the character: python -m flash_lips.scripts.preprocessing.prepare_character "
                f"--video <video> --name {self.landmarks_file.parents[1].name}"
            )
        # Memory-mapped: the workers share the OS page cache instead of a copy each
        self._landmarks = np.load(self.landmarks_file, mmap_mode="r")
        self._blendshapes = np.load(self.blendshapes_file, mmap_mode="r")
        if self._blendshapes.shape[1] != len(self._blendshape_flip_order):
            raise ValueError(
                f"{self.blendshapes_file} has {self._blendshapes.shape[1]} columns but "
                f"{FILES.BLENDSHAPE_NAMES_FILE} names {len(self._blendshape_flip_order)}. "
                "Re-run extract_blendshapes."
            )
        from ..training.mask_generator import MaskGenerator
        self.mask_generator = MaskGenerator.for_crop(self.crop, self._landmarks)

        if self.has_precomputed_latents:
            # mmap avoids loading the full array on every worker — OS page cache
            # ensures data is only read from disk once across all workers.
            def load(path: Path) -> np.ndarray:
                return np.load(path, mmap_mode='r')
            self._latents = {
                False: (load(self._latents_full_file), load(self._latents_masked_file)),
                True: (load(self._latents_full_flipped_file), load(self._latents_masked_flipped_file)),
            }

    def _draws(self) -> np.random.RandomState:
        """The RNG of the reference and flip draws; reseeded once in each DataLoader worker."""
        info = get_worker_info()
        if info is not None and self._rng_worker_seed != info.seed:
            seed = np.random.SeedSequence([info.seed, self.rng_seed]).generate_state(4)
            self.rng = np.random.RandomState(seed)
            self._rng_worker_seed = info.seed
        return self.rng

    def _reference(self, idx: int) -> int:
        """The reference frame of the sample idx: drawn from its video's references on the
        training split, else the one drawn for it once."""
        if not self.augment:
            return int(self._fixed_ref_indices[idx])
        video = self.sample_videos[idx]
        return int(self._pool[self._pool_start[video] + self._draws().randint(0, int(self._pool_size[video]))])

    def _load_frame(self, idx: int) -> torch.Tensor:
        """Load PNG frame and return (3, H, W) tensor in [0, 1]."""
        frame_path = self.data_dir / "frames" / f"{idx:06d}.png"
        img = Image.open(frame_path).convert("RGB")
        arr = np.array(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    def _paired_entries(
        self, idx: int, frame_idx: int, target: torch.Tensor,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """Entries a subclass adds to a sample, made from the unflipped target after the
        reference is drawn: images of the target's shape, which the flip mirrors with the
        target, and other values, which it leaves as they are. None here.

        Args:
            idx:       the sample's index in the split.
            frame_idx: its frame's index in the character data.
            target:    (3, S, S) the frame, unflipped.
        """
        return {}, {}

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        self._ensure_loaded()

        frame_idx = int(self.frame_indices[idx])

        target = self._load_frame(frame_idx)
        mouth_mask = self.mask_generator.create_mouth_mask(frame_idx)
        editor_mask = self.editor_mask.for_frames(mouth_mask)
        target_masked = target * (1.0 - editor_mask)

        ref_idx = self._reference(idx)
        reference = self._load_frame(ref_idx)
        reference_mask = self.mask_generator.create_mouth_mask(ref_idx)
        reference_editor_mask = self.editor_mask.for_frames(reference_mask)

        lips_mask = self.mask_generator.create_lips_mask(frame_idx)
        paired_images, paired_values = self._paired_entries(idx, frame_idx, target)

        # Horizontal flip — FlashLips Appendix A.1: p=0.5.
        # All spatial tensors must flip together; the blendshapes swap left and right.
        blendshapes = np.array(self._blendshapes[frame_idx])
        flipped = self.augment and self._draws().rand() < 0.5
        if flipped:
            target = torch.flip(target, dims=[-1])
            target_masked = torch.flip(target_masked, dims=[-1])
            reference = torch.flip(reference, dims=[-1])
            mouth_mask = torch.flip(mouth_mask, dims=[-1])
            reference_mask = torch.flip(reference_mask, dims=[-1])
            editor_mask = torch.flip(editor_mask, dims=[-1])
            reference_editor_mask = torch.flip(reference_editor_mask, dims=[-1])
            lips_mask = torch.flip(lips_mask, dims=[-1])
            blendshapes = blendshapes[self._blendshape_flip_order]
            paired_images = {name: torch.flip(image, dims=[-1]) for name, image in paired_images.items()}

        item = {
            **paired_images,
            **paired_values,
            "target": target,
            "target_masked": target_masked,
            "reference": reference,
            "mouth_mask": mouth_mask,
            "reference_mask": reference_mask,
            "editor_mask": editor_mask,
            "reference_editor_mask": reference_editor_mask,
            "lips_mask": lips_mask,
            "blendshapes": torch.from_numpy(np.ascontiguousarray(blendshapes)).float(),
            "frame_idx": frame_idx,
        }

        if self.has_precomputed_latents:
            # The stored VAE latents of the images above (fp16 → fp32 for training
            # stability): a flipped sample reads the files of the flipped frames.
            # The masked files hold the latents of frame * (1 - editor mask), the same
            # editor mask, so z_reference_masked is the latent of
            # reference * (1 - reference_editor_mask), the editor input of a
            # cross-reconstruction sample.
            full, masked = self._latents[flipped]

            def latent(rows: np.ndarray, idx: int) -> torch.Tensor:
                return torch.from_numpy(rows[idx].copy()).float()

            item["z_target"]           = latent(full, frame_idx)
            item["z_target_masked"]    = latent(masked, frame_idx)
            item["z_reference"]        = latent(full, ref_idx)
            item["z_reference_masked"] = latent(masked, ref_idx)
        elif self.latent_cache is not None:
            # The cached latents of the same images, zeros where the cache holds none: the
            # trainer encodes those the step uses (data/latent_cache.PartialLatents)
            frames = {"frame": frame_idx, "reference": ref_idx}
            for key, (group, of) in LATENT_KEYS.items():
                row = self.latent_cache.lookup(group, frames[of], flipped)
                item[key + CACHED_SUFFIX] = row is not None
                item[key] = (
                    torch.from_numpy(row).float() if row is not None
                    else torch.zeros(self.latent_cache.shape[1:], dtype=torch.float32)
                )
            item[FLIPPED_KEY] = bool(flipped)
            item[REFERENCE_KEY] = ref_idx

        return item
