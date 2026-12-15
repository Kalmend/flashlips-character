"""
Epochs of a fixed length on a large training split, and a fixed validation subset.

An epoch is one pass over the training split unless training.epoch_samples sets its length:
EpochSampler then draws that many samples of the split for each epoch. The epoch keeps its
meaning for everything counted in epochs (the cosine schedule, validation, the checkpoints
named by epoch, training.keep_ema_every_n_epochs); only its length is set, so a run on 1.8 M
frames trains on the budget of a run on a few thousand.

training.val_samples caps the validation split at a fixed subset (validation_subset), the
same at every validation.

LipsChange (train_lipschange) takes the same two options, as --epoch-samples and --val-samples.
"""

from typing import Iterator

import numpy as np
from torch.utils.data import Sampler


class EpochSampler(Sampler[int]):
    """The samples of epochs of epoch_samples samples each, drawn from a dataset of
    dataset_size samples: each epoch takes the first epoch_samples of a permutation drawn
    from default_rng([seed, epoch]) (set_epoch), so no sample repeats within an epoch, each
    epoch draws afresh, a run resumed at an epoch draws what it would have drawn there, and
    the draw does not depend on the DataLoader's workers.

    Under DistributedDataParallel, rank r of world_size takes every world_size-th sample of
    the epoch's draw from the r-th: the ranks share one draw, no sample is trained twice in
    an epoch, and the epoch holds epoch_samples samples whatever the number of ranks.

    Raises:
        ValueError: epoch_samples below 1 or above dataset_size, not a multiple of
            world_size, or a rank outside the world.
    """

    def __init__(self, dataset_size: int, epoch_samples: int, seed: int, rank: int = 0, world_size: int = 1):
        if not 1 <= epoch_samples <= dataset_size:
            raise ValueError(
                f"An epoch of {epoch_samples} samples cannot be drawn without repeats from a training split "
                f"of {dataset_size}: training.epoch_samples (train_lipschange's --epoch-samples) must be "
                f"from 1 to {dataset_size}"
            )
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError(f"Rank {rank} is not one of {world_size}")
        if epoch_samples % world_size:
            raise ValueError(
                f"training.epoch_samples ({epoch_samples}) must be a multiple of the number of GPUs "
                f"({world_size}): each takes the same share of every epoch"
            )
        self.dataset_size = dataset_size
        self.epoch_samples = epoch_samples
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """The epoch the next pass draws (Stage1Trainer.train calls it before each epoch)."""
        self.epoch = epoch

    def epoch_draw(self, epoch: int) -> np.ndarray:
        """(epoch_samples,) the samples of an epoch, over all ranks."""
        return np.random.default_rng([self.seed, epoch]).permutation(self.dataset_size)[:self.epoch_samples]

    def __iter__(self) -> Iterator[int]:
        return iter(self.epoch_draw(self.epoch)[self.rank::self.world_size].tolist())

    def __len__(self) -> int:
        return self.epoch_samples // self.world_size


def validation_subset(sample_videos: np.ndarray, n_samples: int, seed: int) -> np.ndarray:
    """(K,) int64 ascending: the positions of the samples of a split to validate on, K the
    smaller of n_samples and the split's size. Each video gets its share in proportion to its
    samples (the largest remainders round it), drawn from default_rng(seed) without repeats,
    videos in ascending order; the same subset at every call.

    Args:
        sample_videos: (N,) each sample's video (VisualEditorDataset.sample_videos).

    Raises:
        ValueError: n_samples below 1.
    """
    sample_videos = np.asarray(sample_videos)
    if n_samples < 1:
        raise ValueError(
            f"training.val_samples (train_lipschange's --val-samples) must be at least 1, got {n_samples}")
    if n_samples >= len(sample_videos):
        return np.arange(len(sample_videos), dtype=np.int64)
    videos, counts = np.unique(sample_videos, return_counts=True)
    quota = counts * n_samples / len(sample_videos)
    take = np.floor(quota).astype(np.int64)
    take[np.argsort(-(quota - take), kind="stable")[:n_samples - int(take.sum())]] += 1
    rng = np.random.default_rng(seed)
    chosen = [rng.choice(np.flatnonzero(sample_videos == video), k, replace=False)
              for video, k in zip(videos, take)]
    return np.sort(np.concatenate(chosen)).astype(np.int64)
