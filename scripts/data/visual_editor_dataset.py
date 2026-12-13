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
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, get_worker_info

from ..models.config import VISUAL_EDITOR_CONFIG
from ..models.editor_mask import EDITOR_MASK_LANDMARKS
from .config import CONFIG as PIPELINE_CONFIG, FileNames as FILES
from .crop import character_crop
from .editor_mask_files import load_editor_mask, masked_latent_files, precompute_command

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


class VisualEditorDataset(Dataset):
    """
    Per-frame dataset for Stage 1 training.

    Loads one frame at a time (no temporal context needed — Stage 1 is
    trained per-frame). Each item contains (S: the side of the character's crop, self.crop):
        target          full face crop (3, S, S) in [0, 1]
        target_masked   same crop with its editor mask zeroed: the editor's input
        reference       a reference frame from the character's reference pool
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

    On the training split, each sample draws its reference from the pool and a
    horizontal flip (p=0.5, FlashLips Appendix A.1) that applies to all spatial
    tensors. A flipped sample's blendshapes swap their left/right pairs, and its
    pre-computed latents are the stored latents of the flipped images. A subclass adds
    its own entries through _paired_entries (data/real_pairs.py: LipsChange's real pairs).

    The other splits are not augmented: no flip, and each frame's reference is
    drawn once from rng_seed, so every pass returns the same samples whatever the
    number of DataLoader workers.

    Each DataLoader worker draws from its own RNG, seeded from the worker's torch
    seed and rng_seed: workers and ranks draw different sequences, and a run is
    reproducible from its torch seed and rng_seed. Outside a worker the draws come
    from a RandomState seeded with rng_seed.

    Args:
        character_name: Directory name under data_root.
        data_root:       Root directory containing character subdirectories.
        split:           "train", "val", or "test".
        rng_seed:        Seed of the reference and flip draws.
        editor_mask:     The editor mask's name, models.editor_mask.EDITOR_MASKS; the
                         loaded mask is self.editor_mask.

    Raises:
        FileNotFoundError: a required file is missing (metadata.json, which records the
            crop, among them); for a fixed mask, its region or record (precompute_latents
            --editor-mask <name> writes them).
        ValueError: an unknown editor mask; a fixed mask's record does not match its
            shape, the crop, its region or the training split
            (data/editor_mask_files.load_editor_mask); or the pre-computed latents are not
            of the crop's latent size.
    """

    def __init__(
        self,
        character_name: str,
        data_root: Path = _ROOT / "data/characters",
        split: str = "train",
        rng_seed: int = DEFAULT_RNG_SEED,
        editor_mask: str = EDITOR_MASK_LANDMARKS,
    ):
        super().__init__()
        self.character_name = character_name
        self.data_dir = Path(data_root) / character_name
        self.split = split

        self.augment = split == _TRAIN_SPLIT
        self.rng_seed = rng_seed
        self.rng = np.random.RandomState(rng_seed)
        self._rng_worker_seed = None  # torch seed of the worker self.rng was seeded for

        # --- Split indices ---
        split_file = self.data_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")
        with open(split_file) as f:
            self.frame_indices = [int(line.strip()) for line in f]

        # --- Frame integrity check ---
        # If any frame referenced by the split file is missing on disk, the split
        # files are stale (frames were deleted without running sync_character_data).
        frames_dir = self.data_dir / "frames"
        existing_frames = {int(p.stem) for p in frames_dir.glob("*.png")}
        missing = [i for i in self.frame_indices if i not in existing_frames]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} frame(s) in {split}.txt are missing from disk "
                f"(e.g. {missing[:5]}{' ...' if len(missing) > 5 else ''}).  "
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
        self.editor_mask = load_editor_mask(self.data_dir, editor_mask)
        logger.info(f"Editor mask: {self.editor_mask.describe()}")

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
        else:
            logger.info(
                f"No pre-computed latents for '{character_name}'. "
                f"Run: {precompute_command(character_name, self.editor_mask.name)}"
            )
        self._latents = None  # lazy-loaded: {flipped: (full, masked)}

        # --- Reference pool ---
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
        with open(ref_file) as f:
            self.ref_indices = [int(line.strip()) for line in f]
        # Unaugmented splits: one reference per frame, drawn once
        self._fixed_ref_indices = [
            self.ref_indices[i] for i in
            np.random.RandomState(rng_seed).randint(0, len(self.ref_indices), len(self.frame_indices))
        ]

        logger.info(
            f"VisualEditorDataset: {len(self.frame_indices)} {split} frames, "
            f"{len(self.ref_indices)} reference frames — {character_name}"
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
        self._landmarks = np.load(self.landmarks_file)
        self._blendshapes = np.load(self.blendshapes_file)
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

        frame_idx = self.frame_indices[idx]

        target = self._load_frame(frame_idx)
        mouth_mask = self.mask_generator.create_mouth_mask(frame_idx)
        editor_mask = self.editor_mask.for_frames(mouth_mask)
        target_masked = target * (1.0 - editor_mask)

        if self.augment:
            ref_idx = self.ref_indices[self._draws().randint(0, len(self.ref_indices))]
        else:
            ref_idx = self._fixed_ref_indices[idx]
        reference = self._load_frame(ref_idx)
        reference_mask = self.mask_generator.create_mouth_mask(ref_idx)
        reference_editor_mask = self.editor_mask.for_frames(reference_mask)

        lips_mask = self.mask_generator.create_lips_mask(frame_idx)
        paired_images, paired_values = self._paired_entries(idx, frame_idx, target)

        # Horizontal flip — FlashLips Appendix A.1: p=0.5.
        # All spatial tensors must flip together; the blendshapes swap left and right.
        blendshapes = self._blendshapes[frame_idx]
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

        return item
