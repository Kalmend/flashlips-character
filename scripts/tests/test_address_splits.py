"""
Stage 1 splits by whole addresses, training subsets by year, and the frames a screen and an
identity pass reject (tools/address_splits.py).
"""

import json

import numpy as np
import pytest

from flash_lips.scripts.data.character_metadata import frame_videos
from flash_lips.scripts.data.config import FileNames as FILES
from flash_lips.scripts.data.editor_mask_files import read_frame_list
from flash_lips.scripts.tools import address_splits
from flash_lips.scripts.tools.address_splits import held_out_by_year, write_address_splits, write_year_subset
from flash_lips.scripts.tools.make_synthetic_character import make_character
from flash_lips.scripts.tools.video_identity import MIN_SIMILARITY, identity_path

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
        assert record["videos_by_year"]["2012"] == {"train": 1, "val": 0, "test": 0, "none": 0}
        assert record["videos_without_frames"] == []
        written = json.loads((character / FILES.STAGE1_DIR / FILES.SPLITS_DIR / FILES.SPLIT_VIDEOS_FILE).read_text())
        assert written["val"] == record["val"]

    def test_an_address_with_every_frame_excluded_is_never_held_out(self, character, tmp_path):
        # Every 2009 address but synthetic_0 drawn for val by some seed; with synthetic_1's
        # frames all excluded, it is in no split, and 2009 still holds one out among the rest
        excluded = tmp_path / "speaker.txt"
        excluded.write_text("".join(f"{i}\n" for i in range(VIDEO_FRAMES, 2 * VIDEO_FRAMES)))
        video_of = frame_videos(character)
        for seed in range(10):
            record = write_address_splits(character, _manifest(), val_per_year=1, test_per_year=0, seed=seed,
                                          exclude_files=[excluded])
            assert "synthetic_1" not in record["val"]
            assert record["videos_without_frames"] == ["synthetic_1"]
            assert record["videos_by_year"]["2009"] == {"train": 1, "val": 1, "test": 0, "none": 1}
            splits = [_split(character, f) for f in (FILES.TRAIN_SPLIT, FILES.VAL_SPLIT, FILES.TEST_SPLIT)]
            assert 1 not in set(video_of[sum(splits, [])].tolist())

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


def _write_screen(screen_dir, name, frames, stretches):
    """A screen record (obama_dataset screen) with the given [start, end) clean stretches."""
    record = {"name": name, "frames": frames,
              "stretches": [{"start": s, "end": e, "seconds": (e - s) / 25} for s, e in stretches]}
    (screen_dir / f"{name}.json").write_text(json.dumps(record))


class TestScreenRejects:

    def test_frames_outside_the_clean_stretches_are_rejected(self, character, tmp_path):
        screen = tmp_path / "screen"
        screen.mkdir()
        for k in range(len(YEARS)):
            _write_screen(screen, f"synthetic_{k}", VIDEO_FRAMES, [(0, VIDEO_FRAMES)])
        _write_screen(screen, "synthetic_1", VIDEO_FRAMES, [(0, 10), (12, 25)])
        frames, counts = address_splits.screen_rejects(character, screen)
        first = VIDEO_FRAMES  # synthetic_1's first frame
        assert frames.tolist() == [first + 10, first + 11] + list(range(first + 25, first + VIDEO_FRAMES))
        assert counts["synthetic_1"] == {"frames": VIDEO_FRAMES, "rejected": 7}
        assert counts["synthetic_0"] == {"frames": VIDEO_FRAMES, "rejected": 0}

    def test_frames_are_matched_by_their_source_index(self, character, tmp_path):
        # A video whose first kept frame is source frame 5: its character frame 0 is screen frame 5
        indices_path = character / FILES.LANDMARKS_DIR / FILES.SOURCE_INDICES_FILE
        indices = np.load(indices_path)
        indices[:VIDEO_FRAMES] += 5
        np.save(indices_path, indices)
        screen = tmp_path / "screen"
        screen.mkdir()
        for k in range(len(YEARS)):
            _write_screen(screen, f"synthetic_{k}", VIDEO_FRAMES + 5, [(0, VIDEO_FRAMES + 5)])
        _write_screen(screen, "synthetic_0", VIDEO_FRAMES + 5, [(8, VIDEO_FRAMES + 5)])
        frames, _ = address_splits.screen_rejects(character, screen)
        assert frames.tolist() == [0, 1, 2]

    def test_a_missing_record_or_a_shorter_copy_is_refused(self, character, tmp_path):
        screen = tmp_path / "screen"
        screen.mkdir()
        for k in range(len(YEARS) - 1):
            _write_screen(screen, f"synthetic_{k}", VIDEO_FRAMES, [(0, VIDEO_FRAMES)])
        with pytest.raises(FileNotFoundError, match="synthetic_7"):
            address_splits.screen_rejects(character, screen)
        _write_screen(screen, "synthetic_7", VIDEO_FRAMES - 1, [(0, VIDEO_FRAMES - 1)])
        with pytest.raises(ValueError, match="synthetic_7"):
            address_splits.screen_rejects(character, screen)


def _write_identity(identity_dir, name, frames, stretches):
    """An identity record (obama_dataset identity) with the given (start, end, median) stretches."""
    record = {"name": name, "frames": frames,
              "stretches": [{"start": s, "end": e, "samples": 3, "median": m, "min": m} for s, e, m in stretches]}
    identity_path(identity_dir, name).write_text(json.dumps(record))


# A stretch's median similarity: the speaker's, and another person's
SPEAKER, OTHER = MIN_SIMILARITY + 0.4, MIN_SIMILARITY - 0.2


class TestIdentityRejects:

    @staticmethod
    def _records(tmp_path):
        """Screen and identity records: synthetic_1 has two clean stretches, the second of
        another person; every other video is clean and the speaker's throughout."""
        screen, identity = tmp_path / "screen", tmp_path / "identity"
        screen.mkdir()
        identity.mkdir()
        for k in range(len(YEARS)):
            _write_screen(screen, f"synthetic_{k}", VIDEO_FRAMES, [(0, VIDEO_FRAMES)])
            _write_identity(identity, f"synthetic_{k}", VIDEO_FRAMES, [(0, VIDEO_FRAMES, SPEAKER)])
        _write_screen(screen, "synthetic_1", VIDEO_FRAMES, [(0, 10), (12, 25)])
        _write_identity(identity, "synthetic_1", VIDEO_FRAMES, [(0, 10, SPEAKER), (12, 25, OTHER)])
        return screen, identity

    def test_a_stretch_of_another_person_is_rejected_whole(self, character, tmp_path):
        screen, identity = self._records(tmp_path)
        frames, counts = address_splits.screen_rejects(character, screen, identity)
        first = VIDEO_FRAMES  # synthetic_1's first frame
        assert frames.tolist() == list(range(first + 10, first + VIDEO_FRAMES))
        assert counts["synthetic_1"] == {"frames": VIDEO_FRAMES, "rejected": 20, "identity": 13,
                                         "identity_stretches": 1}
        assert counts["synthetic_0"] == {"frames": VIDEO_FRAMES, "rejected": 0, "identity": 0, "identity_stretches": 0}
        # Below a lower threshold the stretch is kept: only the screen's rejects are left
        frames, counts = address_splits.screen_rejects(character, screen, identity, min_similarity=OTHER - 0.01)
        assert frames.tolist() == [first + 10, first + 11] + list(range(first + 25, first + VIDEO_FRAMES))
        assert counts["synthetic_1"]["identity"] == 0

    def test_a_missing_or_mismatched_identity_record_is_refused(self, character, tmp_path):
        screen, identity = self._records(tmp_path)
        identity_path(identity, "synthetic_7").unlink()
        with pytest.raises(FileNotFoundError, match="identity --ids synthetic_7"):
            address_splits.screen_rejects(character, screen, identity)
        _write_identity(identity, "synthetic_7", VIDEO_FRAMES, [(0, VIDEO_FRAMES - 5, SPEAKER)])
        with pytest.raises(ValueError, match="synthetic_7"):
            address_splits.screen_rejects(character, screen, identity)
        _write_identity(identity, "synthetic_7", VIDEO_FRAMES + 1, [(0, VIDEO_FRAMES, SPEAKER)])
        with pytest.raises(ValueError, match="synthetic_7"):
            address_splits.screen_rejects(character, screen, identity)

    def test_the_command_line_counts_the_identity_rejects(self, character, tmp_path, monkeypatch, capsys):
        screen, identity = self._records(tmp_path)
        out = tmp_path / "rejects.txt"
        common = ["address_splits", "rejects", "--name", NAME, "--data-root", str(tmp_path), "--screen-dir",
                  str(screen), "--out", str(out)]
        monkeypatch.setattr("sys.argv", [*common, "--identity-dir", str(identity)])
        address_splits.main()
        assert len(read_frame_list(out)) == 20
        assert "Of them 13 for identity alone: 1 clean stretches" in capsys.readouterr().out
        monkeypatch.setattr("sys.argv", [*common, "--identity-dir", str(identity), "--min-similarity", str(OTHER - 0.01)])
        address_splits.main()
        assert len(read_frame_list(out)) == 7
        monkeypatch.setattr("sys.argv", [*common, "--min-similarity", "0.5"])
        with pytest.raises(SystemExit):
            address_splits.main()
