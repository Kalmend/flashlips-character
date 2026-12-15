"""
Stage 1 splits by whole addresses and training subsets by year (tools/address_splits.py).
"""

import json

import numpy as np
import pytest

from flash_lips.scripts.data.character_metadata import frame_videos
from flash_lips.scripts.data.config import FileNames as FILES
from flash_lips.scripts.tools import address_splits
from flash_lips.scripts.tools.address_splits import held_out_by_year, write_address_splits, write_year_subset
from flash_lips.scripts.tools.make_synthetic_character import make_character

NAME = "addresses"
YEARS = [2009, 2009, 2009, 2010, 2010, 2011, 2011, 2012]
VIDEO_FRAMES = 30


def _manifest():
    """A manifest of the synthetic character's videos (synthetic_<k>), dated by YEARS."""
    return {"addresses": [{"address_id": f"synthetic_{k}", "date": f"{year}-03-0{1 + k % 5}"}
                          for k, year in enumerate(YEARS)]}


@pytest.fixture
def character(tmp_path):
    return make_character(tmp_path, NAME, frames=len(YEARS) * VIDEO_FRAMES, videos=len(YEARS))


def _split(char_dir, name):
    return [int(i) for i in (char_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR / name).read_text().split()]


class TestHeldOutByYear:

    def test_each_year_gives_its_share_and_keeps_a_training_video(self):
        val, test = held_out_by_year(YEARS, val_per_year=1, test_per_year=1, seed=42)
        years = np.array(YEARS)
        assert sorted(years[val].tolist()) == [2009, 2010, 2011]  # 2012 has one video: it trains
        assert sorted(years[test].tolist()) == [2009]  # 2010 and 2011 keep one training video
        assert not set(val.tolist()) & set(test.tolist())

    def test_the_draw_follows_the_seed(self):
        draws = {tuple(held_out_by_year(YEARS, 1, 0, seed)[0].tolist()) for seed in range(20)}
        assert len(draws) > 1
        assert held_out_by_year(YEARS, 1, 0, 3)[0].tolist() == held_out_by_year(YEARS, 1, 0, 3)[0].tolist()


class TestAddressSplits:

    def test_whole_addresses_are_held_out_and_excluded_frames_left_out(self, character, tmp_path):
        excluded = tmp_path / "outside.txt"
        excluded.write_text("0\n31\n")
        record = write_address_splits(character, _manifest(), val_per_year=1, test_per_year=0, seed=42,
                                      exclude_files=[excluded])
        video_of = frame_videos(character)
        train, val, test = (_split(character, f) for f in (FILES.TRAIN_SPLIT, FILES.VAL_SPLIT, FILES.TEST_SPLIT))
        val_videos = sorted(set(video_of[val].tolist()))
        assert [f"synthetic_{v}" for v in val_videos] == record["val"] and test == []
        assert not set(video_of[train].tolist()) & set(val_videos)
        everything = sorted(train + val)
        assert everything == sorted(set(range(len(YEARS) * VIDEO_FRAMES)) - {0, 31})
        assert record["frames"] == {"train": len(train), "val": len(val), "test": 0, "excluded": 2}
        assert record["excluded_frames"] == {str(excluded): 2}
        assert record["videos_by_year"]["2012"] == {"train": 1, "val": 0, "test": 0}
        written = json.loads((character / FILES.STAGE1_DIR / FILES.SPLITS_DIR / FILES.SPLIT_VIDEOS_FILE).read_text())
        assert written["val"] == record["val"]

    def test_a_video_that_is_not_an_address_is_refused(self, character):
        manifest = _manifest()
        manifest["addresses"].pop()
        with pytest.raises(ValueError, match="synthetic_7"):
            write_address_splits(character, manifest, 1, 0, 42)

    def test_a_subset_of_years_is_written_beside_the_splits(self, character):
        write_address_splits(character, _manifest(), val_per_year=1, test_per_year=0, seed=42)
        path, frames = write_year_subset(character, _manifest(), 2009, 2010)
        assert path.name == "train_2009_2010.txt"
        train = _split(character, FILES.TRAIN_SPLIT)
        years = np.array(YEARS)[frame_videos(character)]
        assert frames.tolist() == [i for i in train if years[i] <= 2010]
        assert _split(character, path.name) == frames.tolist()
        record = json.loads((character / FILES.STAGE1_DIR / FILES.SPLITS_DIR / FILES.SPLIT_VIDEOS_FILE).read_text())
        assert record["subsets"][path.name]["frames"] == len(frames)
        assert record["subsets"][path.name]["videos"] == 3  # 2009 and 2010 less one val address of each

    def test_a_subset_needs_the_splits_it_was_drawn_from(self, character):
        with pytest.raises(FileNotFoundError, match="write the splits first"):
            write_year_subset(character, _manifest(), 2009, 2010)
        write_address_splits(character, _manifest(), 1, 0, 42)
        with pytest.raises(ValueError, match="not over"):
            write_year_subset(character, _manifest(), 2009, 2010, FILES.TRAIN_SPLIT)
        train_file = character / FILES.STAGE1_DIR / FILES.SPLITS_DIR / FILES.TRAIN_SPLIT
        train_file.write_text(train_file.read_text() + "0\n")
        with pytest.raises(ValueError, match="write the splits again"):
            write_year_subset(character, _manifest(), 2009, 2010)

    def test_the_command_line_writes_splits_pool_and_subset(self, character, tmp_path, monkeypatch, capsys):
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps(_manifest()))
        common = ["--name", NAME, "--data-root", str(tmp_path), "--manifest", str(manifest)]
        monkeypatch.setattr("sys.argv", ["address_splits", "split", *common, "--val-per-year", "1",
                                         "--test-per-year", "0", "--n-references", "4"])
        address_splits.main()
        pool = [int(i) for i in (character / FILES.STAGE1_DIR / FILES.REFERENCE_DIR
                                 / FILES.REFERENCE_INDICES_FILE).read_text().split()]
        assert np.bincount(frame_videos(character)[pool]).tolist() == [4] * len(YEARS)
        monkeypatch.setattr("sys.argv", ["address_splits", "subset", *common, "--years", "2011", "2012"])
        address_splits.main()
        assert "train_2011_2012.txt" in capsys.readouterr().out
