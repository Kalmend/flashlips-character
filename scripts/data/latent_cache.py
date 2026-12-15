"""
VAE latents of a character's frames encoded by training on first use and kept on disk
(training.latent_cache), for a character without pre-computed latents (precompute_latents):
a run that samples a fraction of a large character's frames encodes only those, once.

Files, in data/characters/<name>/latents/cache/, in two groups:
    full.npy, full_flipped.npy
        (N, 4, S/8, S/8) fp16, N the character's frames: the latent of each frame and of the
        mirrored frame. They do not depend on the editor mask: every mask's runs share them.
    masked_<mask>.npy, masked_<mask>_flipped.npy
        the same of the frames with the fixed editor mask's region zeroed, frame * (1 - region),
        and of their mirror images, flip(frame * (1 - region)): what the dataset's target_masked
        and the cross samples' reference * (1 - reference_editor_mask) are.
    <file>.filled.npy
        (N,) uint8 beside each: 1 where the row is written.
    full.json, masked_<mask>.json
        the group's record: the crop, the frame count and the character's created_at (frames
        prepared again are another character), the VAE, the shape; a masked group's also the
        editor mask's name and its region's digest (models/editor_mask.region_digest), as the
        records of pre-computed latents hold it. A cache of other frames, another region or
        another VAE is refused.
    full.lock, masked_<mask>.lock
        exist while one process creates the group's files.

A row is VisualEditor.encode(image, deterministic=True), computed in fp32 and stored in
fp16, as precompute_latents stores it.

Several processes may use one cache at once: the ranks of a DistributedDataParallel run and
their DataLoader workers, and runs side by side on the same character.
- A group's files are created once: the process that creates its lock file exclusively
  (O_CREAT | O_EXCL) checks again that no record appeared, writes the arrays (sparse: the
  disk fills as rows are written), writes the record (whole or not at all), and removes the
  lock. The others wait for the record, for at most CREATION_TIMEOUT_SECONDS.
- Every process maps the files shared, so a row written by one is seen by the others. A
  writer writes the row, then its flag; a reader reads the flag, then the row, so it never
  takes a row being written (x86 keeps one core's stores in order for the others). A row
  is the same whichever process encodes it (up to the GPU's run-to-run differences, below
  fp16's precision), so two processes writing it at once leave a valid row.
- The rows and flags reach the disk when the system writes them back, in any order. A host
  that stops between the two may leave a flag whose row is zeros, or partly zeros: whole
  pages, which begin and end on 64-byte blocks of the row (the arrays' header is padded to
  64 bytes, and a row is a multiple of 64 bytes for a crop whose side is a multiple of 32).
  A row with an all-zero block counts as not
  filled, and is encoded and written again; a VAE latent has no 32 zeros in a row.
"""

import json
import os
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch

from ..models.config import VISUAL_EDITOR_CONFIG
from ..models.editor_mask import EDITOR_MASK_FIXED, EditorMask, region_digest
from .config import FileNames as FILES
from .crop import Crop

FULL = "full"
MASKED = "masked"
GROUPS = (FULL, MASKED)
# The sample keys of the latents the cache holds: their group, and whether they are of the
# sample's frame or of its reference
LATENT_KEYS: Dict[str, Tuple[str, str]] = {
    "z_target": (FULL, "frame"),
    "z_target_masked": (MASKED, "frame"),
    "z_reference": (FULL, "reference"),
    "z_reference_masked": (MASKED, "reference"),
}
# A sample's key of a latent's flag (True: read from the cache), of its flip, and of its
# reference's frame number
CACHED_SUFFIX = "_cached"
FLIPPED_KEY = "latent_flipped"
REFERENCE_KEY = "reference_idx"
LATENT_DTYPE = np.float16
CREATION_TIMEOUT_SECONDS = 600.0
_POLL_SECONDS = 0.1
# The values of a 64-byte block of a row: the unit a row reaches the disk in (the docstring)
BLOCK_VALUES = 64 // np.dtype(LATENT_DTYPE).itemsize


def whole_row(row: np.ndarray) -> bool:
    """Whether a stored row was written whole: none of its 64-byte blocks is all zeros."""
    flat = np.asarray(row).reshape(-1)
    whole = len(flat) - len(flat) % BLOCK_VALUES
    return bool(flat[:whole].reshape(-1, BLOCK_VALUES).any(axis=1).all() and (whole == len(flat) or flat[whole:].any()))


class LatentCache:
    """The latent cache of a character for a fixed editor mask (the module's docstring).

    open() creates or checks the files; lookup() reads a row (DataLoader workers), store()
    writes rows (the trainer). The memory maps are opened on first use in each process and
    are not pickled with the object.

    Args:
        character_dir: the prepared character.
        editor_mask:   a fixed editor mask: the masked latents are of its region.
        crop:          the crop of the character's frames (data/crop.character_crop).
        n_frames:      the character's frame count.
        created_at:    metadata.json's created_at.

    Raises:
        ValueError: the editor mask is not a fixed one.
    """

    def __init__(self, character_dir: Path, editor_mask: EditorMask, crop: Crop, n_frames: int, created_at: Optional[str]):
        if editor_mask.kind != EDITOR_MASK_FIXED:
            raise ValueError(
                f"The latent cache holds the latents of frames masked with a fixed editor mask's region; the "
                f"{editor_mask.name} mask is each frame's own. Use a fixed mask (training.editor_mask) or "
                "pre-computed latents (precompute_latents)"
            )
        self.directory = Path(character_dir) / FILES.LATENTS_DIR / FILES.LATENT_CACHE_DIR
        side = crop.face_size // VISUAL_EDITOR_CONFIG.VAE_DOWNSAMPLING
        self.shape = (int(n_frames), VISUAL_EDITOR_CONFIG.LATENT_CHANNELS, side, side)
        common = {
            "crop": crop.as_record(),
            "frames": int(n_frames),
            "character_created_at": created_at,
            "vae": VISUAL_EDITOR_CONFIG.VAE_MODEL_ID,
            "shape": list(self.shape),
            "dtype": np.dtype(LATENT_DTYPE).name,
        }
        self.stems = {FULL: FILES.LATENT_CACHE_FULL, MASKED: FILES.LATENT_CACHE_MASKED_PATTERN.format(editor_mask.name)}
        self.records = {
            FULL: {"latents": "frames", **common},
            MASKED: {"latents": "frames masked with the editor mask's region", "editor_mask": editor_mask.name,
                     "region_sha256": region_digest(editor_mask.region), **common},
        }
        self._maps: Dict[bool, Dict[Tuple[str, bool], Tuple[np.ndarray, np.ndarray]]] = {}

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_maps"] = {}
        return state

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    def data_file(self, group: str, flipped: bool) -> Path:
        return self.directory / f"{self.stems[group]}{'_flipped' if flipped else ''}.npy"

    def filled_file(self, group: str, flipped: bool) -> Path:
        return self.data_file(group, flipped).with_suffix(".filled.npy")

    def record_file(self, group: str) -> Path:
        return self.directory / f"{self.stems[group]}.json"

    def lock_file(self, group: str) -> Path:
        return self.directory / f"{self.stems[group]}.lock"

    def open(self, timeout: float = CREATION_TIMEOUT_SECONDS) -> "LatentCache":
        """Create the cache's files, or check the existing ones against this cache's records.

        Returns:
            self.

        Raises:
            ValueError: a group's record is of other frames, another region or another VAE
                (the message names the files to delete), or its files do not match it.
            RuntimeError: another process held a group's lock for longer than timeout
                without writing its record.
        """
        self.directory.mkdir(parents=True, exist_ok=True)
        for group in GROUPS:
            self._open_group(group, timeout)
        return self

    def _open_group(self, group: str, timeout: float) -> None:
        record_file, lock_file = self.record_file(group), self.lock_file(group)
        deadline = time.monotonic() + timeout
        while not record_file.exists():
            try:
                descriptor = os.open(lock_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"{lock_file} has been held for over {timeout:.0f} s without {record_file.name} being "
                        f"written: delete the lock if no process is creating the cache"
                    )
                time.sleep(_POLL_SECONDS)
                continue
            try:
                os.write(descriptor, f"{os.getpid()}\n".encode())
                os.close(descriptor)
                # Another process may have created the group between the check and the lock
                if not record_file.exists():
                    self._create(group)
            finally:
                lock_file.unlink(missing_ok=True)
        self._check(group)

    def _create(self, group: str) -> None:
        for flipped in (False, True):
            for path, dtype, shape in ((self.data_file(group, flipped), LATENT_DTYPE, self.shape),
                                       (self.filled_file(group, flipped), np.uint8, self.shape[:1])):
                array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
                array.flush()
                del array
        temporary = self.record_file(group).with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.records[group], indent=2), encoding="utf-8")
        os.replace(temporary, self.record_file(group))

    def _check(self, group: str) -> None:
        record_file = self.record_file(group)
        stored = json.loads(record_file.read_text(encoding="utf-8"))
        expected = json.loads(json.dumps(self.records[group]))
        redo = (f"Delete {self.stems[group]}.* in {self.directory} to start that part of the cache again "
                "(training refills it)")
        if stored != expected:
            differing = sorted(k for k in set(stored) | set(expected) if stored.get(k) != expected.get(k))
            raise ValueError(
                f"{record_file} records a cache of other latents than this run's ({', '.join(differing)} differ"
                f"{': the editor mask region changed' if 'region_sha256' in differing else ''}). {redo}"
            )
        for flipped in (False, True):
            for path, shape in ((self.data_file(group, flipped), self.shape), (self.filled_file(group, flipped), self.shape[:1])):
                if not path.exists() or np.load(path, mmap_mode="r").shape != shape:
                    raise ValueError(f"{path} is missing or not of shape {shape}, though {record_file.name} is there. {redo}")

    # ------------------------------------------------------------------
    # Rows
    # ------------------------------------------------------------------

    def _arrays(self, group: str, flipped: bool, writable: bool) -> Tuple[np.ndarray, np.ndarray]:
        maps = self._maps.setdefault(writable, {})
        key = (group, bool(flipped))
        if key not in maps:
            mode = "r+" if writable else "r"
            maps[key] = (np.load(self.data_file(group, flipped), mmap_mode=mode),
                         np.load(self.filled_file(group, flipped), mmap_mode=mode))
        return maps[key]

    def lookup(self, group: str, frame: int, flipped: bool) -> Optional[np.ndarray]:
        """(4, S/8, S/8) fp16: the stored latent of a frame (or of its mirror image), None when
        it is not filled (no flag, or a row not written whole: whole_row)."""
        rows, filled = self._arrays(group, flipped, writable=False)
        if not filled[frame]:
            return None
        row = np.array(rows[frame])
        return row if whole_row(row) else None

    def store(self, group: str, frames: np.ndarray, flipped: np.ndarray, latents: np.ndarray) -> None:
        """Write the latents of frames (of their mirror images where flipped), then their flags.

        Args:
            frames:  (K,) frame numbers.
            flipped: (K,) bool.
            latents: (K, 4, S/8, S/8), stored as fp16.
        """
        frames = np.asarray(frames, dtype=np.int64)
        flipped = np.asarray(flipped, dtype=bool)
        latents = np.asarray(latents, dtype=LATENT_DTYPE)
        for side in (False, True):
            chosen = flipped == side
            if chosen.any():
                rows, filled = self._arrays(group, side, writable=True)
                rows[frames[chosen]] = latents[chosen]
                filled[frames[chosen]] = 1

    def filled_counts(self) -> Dict[str, int]:
        """How many rows of each file are filled, by file name."""
        return {
            self.data_file(group, flipped).name: int(np.count_nonzero(self._arrays(group, flipped, writable=False)[1]))
            for group in GROUPS for flipped in (False, True)
        }


class PartialLatents:
    """The VAE latents of one kind (z_target, ...) of a batch's samples, some of them read from
    a latent cache: the others are encoded when the training strategy first asks for them
    (complete), and handed to store for the cache. A strategy that does not ask encodes nothing.

    Args:
        cached: (B, 4, S/8, S/8) the cached latents, zeros where not filled.
        filled: (B,) bool, on the host: the rows read from the cache.
        store:  takes the encoded rows for the cache: store(positions in the batch,
                (K, 4, S/8, S/8) fp16 on the images' device).
    """

    def __init__(self, cached: torch.Tensor, filled: np.ndarray, store: Callable[[np.ndarray, torch.Tensor], None]):
        self.cached = cached
        self.filled = np.asarray(filled, dtype=bool)
        self.store = store
        self.encoded = 0  # images encoded by complete()
        self._complete: Optional[torch.Tensor] = None

    def complete(self, visual_editor, images: torch.Tensor) -> torch.Tensor:
        """The latents of all the batch's images: the cached rows, and the others encoded from
        images (the images these latents are of) with visual_editor.encode(deterministic=True)
        and rounded to fp16 as the cache stores them, so that a sample's latent is the same
        whether it was read or encoded. The first call encodes; later calls return its result."""
        if self._complete is None:
            missing = np.flatnonzero(~self.filled)
            latents = self.cached
            if len(missing):
                index = torch.as_tensor(missing, device=images.device)
                encoded = visual_editor.encode(images[index], deterministic=True).to(torch.float16)
                latents = latents.clone()
                latents[index] = encoded.to(latents.dtype)
                self.store(missing, encoded)
                self.encoded = len(missing)
            self._complete = latents
        return self._complete
