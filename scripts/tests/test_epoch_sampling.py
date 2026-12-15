"""
Epochs of a fixed length and the fixed validation subset (training/epoch_sampling.py).
"""

import numpy as np
import pytest

from flash_lips.scripts.training.epoch_sampling import EpochSampler, validation_subset


class TestEpochSampler:

    def test_an_epoch_draws_epoch_samples_without_repeats(self):
        sampler = EpochSampler(1000, 300, seed=42)
        drawn = list(sampler)
        assert len(drawn) == len(sampler) == 300
        assert len(set(drawn)) == 300 and all(0 <= i < 1000 for i in drawn)

    def test_each_epoch_draws_afresh_and_the_same_epoch_the_same(self):
        sampler = EpochSampler(1000, 300, seed=42)
        epochs = []
        for epoch in range(3):
            sampler.set_epoch(epoch)
            epochs.append(list(sampler))
        assert epochs[0] != epochs[1] != epochs[2]
        sampler.set_epoch(1)
        assert list(sampler) == epochs[1]  # a second pass over an epoch, as after a resume

    def test_a_resumed_run_draws_what_it_would_have_drawn(self):
        """A new sampler set to epoch k (a run resumed there) draws the epoch of a run that
        never stopped, whatever happened before."""
        through = EpochSampler(500, 100, seed=7)
        through_draws = []
        for epoch in range(5):
            through.set_epoch(epoch)
            through_draws.append(list(through))
        resumed = EpochSampler(500, 100, seed=7)
        resumed.set_epoch(3)
        assert list(resumed) == through_draws[3]
        other_seed = EpochSampler(500, 100, seed=8)
        other_seed.set_epoch(3)
        assert list(other_seed) != through_draws[3]

    def test_the_ranks_share_one_draw(self):
        world = 4
        ranks = [EpochSampler(1000, 400, seed=42, rank=r, world_size=world) for r in range(world)]
        for sampler in ranks:
            sampler.set_epoch(2)
        shares = [list(sampler) for sampler in ranks]
        assert all(len(share) == 100 for share in shares)
        whole = ranks[0].epoch_draw(2)
        assert sorted(i for share in shares for i in share) == sorted(whole.tolist())
        assert all(shares[r] == whole[r::world].tolist() for r in range(world))

    def test_one_pass_epoch_of_the_whole_split(self):
        sampler = EpochSampler(50, 50, seed=0)
        assert sorted(sampler) == list(range(50))

    @pytest.mark.parametrize("size, samples, rank, world, match", [
        (100, 101, 0, 1, "without repeats"),
        (100, 0, 0, 1, "without repeats"),
        (100, 51, 0, 2, "multiple of the number of GPUs"),
        (100, 50, 2, 2, "Rank 2"),
    ])
    def test_impossible_epochs_are_refused(self, size, samples, rank, world, match):
        with pytest.raises(ValueError, match=match):
            EpochSampler(size, samples, seed=0, rank=rank, world_size=world)


class TestValidationSubset:

    def test_the_videos_share_the_subset_in_proportion(self):
        videos = np.repeat([0, 1, 2, 3], [500, 300, 150, 50])
        subset = validation_subset(videos, 100, seed=42)
        assert len(subset) == len(set(subset.tolist())) == 100
        assert np.all(np.diff(subset) > 0)
        assert np.bincount(videos[subset]).tolist() == [50, 30, 15, 5]

    def test_the_largest_remainders_round_the_shares(self):
        videos = np.repeat([0, 1, 2], [10, 10, 10])
        subset = validation_subset(videos, 10, seed=0)
        assert sorted(np.bincount(videos[subset], minlength=3).tolist()) == [3, 3, 4]

    def test_the_same_subset_every_time(self):
        videos = np.repeat(np.arange(16), 600)
        assert validation_subset(videos, 750, 42).tolist() == validation_subset(videos, 750, 42).tolist()
        assert validation_subset(videos, 750, 42).tolist() != validation_subset(videos, 750, 43).tolist()

    def test_a_cap_above_the_split_keeps_all_of_it(self):
        videos = np.zeros(20, dtype=np.int64)
        assert validation_subset(videos, 750, 42).tolist() == list(range(20))
        with pytest.raises(ValueError, match="at least 1"):
            validation_subset(videos, 0, 42)
