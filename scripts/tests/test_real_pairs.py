"""
Tests for LipsChange's real pairs (data/real_pairs.py): the donor table (frames of the
frame's own video, of the training split or, for a video held out whole, of the frame's
split; at least a second from the frame, of the drawn opening group of its video, the
nearest pose within it; with one video, the table of one pool of the training frames as
before), the feathered paste, and the dataset's samples (the input is A outside the pasted
band and the donor inside the hole region, the target and the mouth code's inputs are A's,
the validation donors are the same every pass, the draws of one video are unchanged, the
donors of a character of several videos are of each frame's video, a run on part of the
training split draws its donors from that part, and a landmark mask is refused).
"""

import numpy as np
import pytest
import torch

from flash_lips.scripts.data.character_metadata import frame_videos
from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG, FileNames as FILES
from flash_lips.scripts.data.editor_mask_files import borrow_region, write_frame_list
from flash_lips.scripts.data.real_pairs import (
    _DISTANCE_CHUNK,
    DONOR_MIN_GAP_SECONDS,
    OPENING_GROUPS,
    PASTE_FEATHER_PX,
    RealPairDataset,
    donor_table,
    opening_groups,
    paste,
    paste_weight,
    pose_features,
)
from flash_lips.scripts.data.visual_editor_dataset import DEFAULT_RNG_SEED
from flash_lips.scripts.evaluation.crop_margin import inner_lip_gap
from flash_lips.scripts.models.editor_mask import EDITOR_MASK_LANDMARKS
from flash_lips.scripts.preprocessing.character_data_pipeline import select_reference_pool
from flash_lips.scripts.preprocessing.precompute_latents import precompute_latents
from flash_lips.scripts.tests.test_precompute_latents import _MirrorBlindEncoder
from flash_lips.scripts.tools.make_synthetic_character import make_character
from flash_lips.scripts.training.mask_generator import grown

CPU = torch.device("cpu")
NAME = "synth"
FRAMES = 120
FPS = PIPELINE_CONFIG.DEFAULT_TARGET_FPS  # make_character's rate
MIN_GAP = int(round(DONOR_MIN_GAP_SECONDS * FPS))
HOLE = "fixed_rectangle"
STABLE = list(PIPELINE_CONFIG.STABLE_LANDMARK_IDX)


# --------------------------------------------------------------------------- the donor table

def _landmarks(n, seed=0):
    """(n, 106, 2) landmarks with random upper-face points and random inner-lip gaps."""
    rng = np.random.RandomState(seed)
    landmarks = rng.uniform(60.0, 200.0, (n, PIPELINE_CONFIG.N_LANDMARKS, 2))
    landmarks[:, PIPELINE_CONFIG.UPPER_LIP_CENTER_IDX, 1] = 180.0
    landmarks[:, PIPELINE_CONFIG.LOWER_LIP_CENTER_IDX, 1] = 180.0 + rng.uniform(0.0, 30.0, n)
    return landmarks


def _one_video(n):
    """(n,) the video of each frame of a character of one video."""
    return np.zeros(n, dtype=np.int64)


def _rms(landmarks, a, others):
    """RMS over the stable points of the distance between frame a's and each other frame's."""
    diff = landmarks[others][:, STABLE] - landmarks[a][STABLE]
    return np.sqrt((diff ** 2).sum(-1).mean(-1))


def _donor_table_of_one_pool(landmarks, frames, candidates, min_gap, n_groups=OPENING_GROUPS):
    """(candidates, groups, donors, distances) of the donor table of one pool of every
    candidate, whatever its video, written out step by step: the table a character of one
    video must get from donor_table, and each video's part of a character of several."""
    landmarks = np.asarray(landmarks)
    frames = np.asarray(frames, dtype=np.int64)
    candidates = np.asarray(candidates, dtype=np.int64)
    groups = opening_groups(inner_lip_gap(landmarks[candidates]), n_groups)
    pose = pose_features(landmarks)
    n_points = pose.shape[1] // 2
    a, b = pose[frames], pose[candidates]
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
            assert np.isfinite(best_squared).all()
            donors[rows, g] = candidates[group[best]]
            distances[rows, g] = np.sqrt(best_squared / n_points)
    return candidates, groups, donors, distances


# A training split with a held-out segment in its middle, as the splits have
_TRAIN = np.array([*range(0, 150), *range(230, 400)])
_VAL = np.arange(175, 205)


@pytest.mark.parametrize("frames", [_TRAIN, _VAL], ids=["train", "val"])
def test_every_donor_is_a_far_training_frame_of_its_group_with_the_nearest_pose(frames):
    landmarks = _landmarks(400)
    table = donor_table(landmarks, _one_video(400), frames, _TRAIN, MIN_GAP)
    group_of = dict(zip(table.candidates.tolist(), table.groups.tolist()))

    assert table.donors.shape == (len(frames), OPENING_GROUPS)
    for i, a in enumerate(frames):
        for g in range(OPENING_GROUPS):
            donor = int(table.donors[i, g])
            assert donor in group_of, "a donor is a training frame"
            assert abs(donor - a) >= MIN_GAP
            assert group_of[donor] == g
            allowed = [c for c in _TRAIN if group_of[c] == g and abs(c - a) >= MIN_GAP]
            nearest = _rms(landmarks, a, allowed).min()
            assert _rms(landmarks, a, [donor])[0] == pytest.approx(nearest, abs=1e-6)
            assert table.distances[i, g] == pytest.approx(nearest, abs=1e-6)


def test_the_groups_are_fifths_by_opening():
    openings = inner_lip_gap(_landmarks(400)[_TRAIN])
    groups = opening_groups(openings)
    sizes = np.bincount(groups, minlength=OPENING_GROUPS)
    assert sizes.max() - sizes.min() <= 1 and sizes.sum() == len(_TRAIN)
    for g in range(OPENING_GROUPS - 1):
        assert openings[groups == g].max() <= openings[groups == g + 1].min()


def test_the_groups_are_of_equal_size_even_with_tied_openings():
    groups = opening_groups(np.zeros(50))
    assert np.bincount(groups).tolist() == [10] * OPENING_GROUPS


def test_a_frame_without_a_far_enough_donor_of_some_group_is_refused():
    landmarks = _landmarks(400)
    with pytest.raises(ValueError, match="no donor of opening group"):
        donor_table(landmarks, _one_video(400), [100], np.arange(90, 115), MIN_GAP)


def test_fewer_training_frames_than_groups_are_refused():
    with pytest.raises(ValueError, match="opening groups"):
        donor_table(_landmarks(10), _one_video(10), [0], [5, 6, 7], MIN_GAP)


# A training split of one video longer than a chunk of distances, with a held-out segment
_LONG_TRAIN = np.array([*range(0, 600), *range(700, 1400)])
_LONG_VAL = np.arange(625, 675)
_SHUFFLED_TRAIN = np.random.RandomState(3).permutation(_LONG_TRAIN)


@pytest.mark.parametrize("frames, candidates", [
    (_LONG_TRAIN, _LONG_TRAIN), (_LONG_VAL, _LONG_TRAIN), (_SHUFFLED_TRAIN, _SHUFFLED_TRAIN),
], ids=["train", "val", "train in another order"])
def test_with_one_video_the_table_is_that_of_one_pool_of_the_training_frames(frames, candidates):
    """A character of one video gets the donors, groups and distances of one pool of every
    training frame, bit for bit."""
    assert len(_LONG_TRAIN) > _DISTANCE_CHUNK
    landmarks = _landmarks(1400).astype(np.float32)  # as landmarks.npy holds them
    table = donor_table(landmarks, _one_video(1400), frames, candidates, MIN_GAP)
    pool_candidates, groups, donors, distances = _donor_table_of_one_pool(landmarks, frames, candidates, MIN_GAP)
    assert np.array_equal(table.frames, frames)
    assert np.array_equal(table.candidates, pool_candidates)
    assert np.array_equal(table.groups, groups)
    assert np.array_equal(table.donors, donors)
    assert np.array_equal(table.distances, distances)
    assert table.min_gap == MIN_GAP and table.held_out_videos.tolist() == []


# Three videos of 300 frames: video 0 trains, video 1 trains but for a val segment, and
# video 2 is held out whole for val
_VIDEOS = np.repeat(np.arange(3), 300)
_SEVERAL_TRAIN = np.array([*range(0, 300), *range(300, 400), *range(460, 600)])
_SEVERAL_VAL = np.array([*range(420, 440), *range(600, 900)])


def _own_candidates(frame, frames, candidates, videos):
    """The candidates of a frame's video, or with none its video's frames among frames."""
    own = candidates[videos[candidates] == videos[frame]]
    return own if len(own) else frames[videos[frames] == videos[frame]]


@pytest.mark.parametrize("frames", [_SEVERAL_TRAIN, _SEVERAL_VAL], ids=["train", "val"])
def test_every_donor_is_a_far_frame_of_its_frames_video_with_the_nearest_pose(frames):
    landmarks = _landmarks(900)
    table = donor_table(landmarks, _VIDEOS, frames, _SEVERAL_TRAIN, MIN_GAP)

    for i, a in enumerate(frames):
        own = _own_candidates(a, frames, _SEVERAL_TRAIN, _VIDEOS)
        groups = opening_groups(inner_lip_gap(landmarks[own]))
        for g in range(OPENING_GROUPS):
            donor = int(table.donors[i, g])
            assert _VIDEOS[donor] == _VIDEOS[a] and abs(donor - a) >= MIN_GAP
            assert donor in own
            allowed = own[(groups == g) & (np.abs(own - a) >= MIN_GAP)]
            assert table.distances[i, g] == pytest.approx(_rms(landmarks, a, allowed).min(), abs=1e-6)
    # A video held out whole draws from its own frames of the split, the others from training frames
    held_out = sorted(set(_VIDEOS[frames].tolist()) - set(_VIDEOS[_SEVERAL_TRAIN].tolist()))  # val: [2]
    assert table.held_out_videos.tolist() == held_out
    # The candidates are those of the frames' videos only
    training = _SEVERAL_TRAIN[np.isin(_VIDEOS[_SEVERAL_TRAIN], _VIDEOS[frames])]
    own_frames = frames[np.isin(_VIDEOS[frames], held_out)]
    assert sorted(table.candidates.tolist()) == sorted([*training.tolist(), *own_frames.tolist()])


@pytest.mark.parametrize("frames", [_SEVERAL_TRAIN, _SEVERAL_VAL], ids=["train", "val"])
def test_each_videos_table_is_that_of_one_pool_of_its_own_candidates(frames):
    landmarks = _landmarks(900)
    table = donor_table(landmarks, _VIDEOS, frames, _SEVERAL_TRAIN, MIN_GAP)
    for video in np.unique(_VIDEOS[frames]):
        at = np.flatnonzero(_VIDEOS[frames] == video)
        own = _own_candidates(frames[at[0]], frames, _SEVERAL_TRAIN, _VIDEOS)
        candidates, groups, donors, distances = _donor_table_of_one_pool(landmarks, frames[at], own, MIN_GAP)
        in_video = _VIDEOS[table.candidates] == video
        assert np.array_equal(table.candidates[in_video], candidates)
        assert np.array_equal(table.groups[in_video], groups)  # fifths of the video's own candidates
        assert np.array_equal(table.donors[at], donors)
        assert np.allclose(table.distances[at], distances)


def test_a_video_with_fewer_candidates_than_groups_is_refused():
    videos = np.repeat([0, 1], [300, 100])
    with pytest.raises(ValueError, match=rf"3 training frames of video 1 \(b\.mp4\) cannot make {OPENING_GROUPS} "):
        donor_table(_landmarks(400), videos, np.arange(300, 340), [*range(300), 340, 360, 380], MIN_GAP,
                    video_names=["a.mp4", "b.mp4"])


def test_a_video_held_out_whole_too_short_for_far_donors_is_refused():
    videos = np.repeat([0, 1], [300, 40])
    with pytest.raises(ValueError, match="no donor of opening group .* video 1, held out whole"):
        donor_table(_landmarks(340), videos, np.arange(300, 340), np.arange(300), MIN_GAP)


def test_landmarks_and_videos_of_other_frames_and_a_gap_below_one_frame_are_refused():
    with pytest.raises(ValueError, match="same frames"):
        donor_table(_landmarks(400), _one_video(399), _VAL, _TRAIN, MIN_GAP)
    with pytest.raises(ValueError, match="at least 1 frame"):
        donor_table(_landmarks(400), _one_video(400), _VAL, _TRAIN, 0)


# --------------------------------------------------------------------------- the paste

def _hole(size=64):
    region = np.zeros((size, size), dtype=bool)
    region[30:60, 15:49] = True
    return region


def test_the_paste_weight_is_one_on_the_region_and_zero_beyond_the_feather():
    region, feather = _hole(), 4
    weight = paste_weight(region, feather)
    assert (weight[region] == 1.0).all()
    assert (weight[~grown(region, feather)] == 0.0).all()
    band = ~region & (weight > 0)
    assert band.any() and (weight[band] < 1.0).all()
    # Along a row, it rises from 0 to 1 towards the region's left edge (column 15)
    row = weight[45, 15 - feather - 1:16]
    assert row[0] == 0.0 and row[-1] == 1.0 and (np.diff(row) >= 0).all()


def test_the_paste_is_the_donor_on_the_region_and_the_frame_beyond_the_feather():
    region, feather = _hole(), 3
    weight = torch.from_numpy(paste_weight(region, feather))[None]
    frame, donor = torch.rand(3, 64, 64), torch.rand(3, 64, 64)
    pasted = paste(frame, donor, weight)
    beyond = torch.from_numpy(~grown(region, feather))
    assert torch.equal(pasted[:, torch.from_numpy(region)], donor[:, torch.from_numpy(region)])
    assert torch.equal(pasted[:, beyond], frame[:, beyond])


def test_a_feather_below_one_pixel_is_refused():
    with pytest.raises(ValueError, match="at least 1 pixel"):
        paste_weight(_hole(), 0)


# --------------------------------------------------------------------------- the dataset

def _split(char_dir, split_file):
    return [int(i) for i in (char_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR / split_file).read_text().split()]


@pytest.fixture
def character(tmp_path, monkeypatch):
    """A synthetic character whose upper face moves a little from frame to frame, with the
    region and latents of a fixed rectangle hole."""
    monkeypatch.setattr("flash_lips.scripts.models.VisualEditor", _MirrorBlindEncoder)
    char_dir = make_character(tmp_path, NAME, frames=FRAMES)
    landmarks_file = char_dir / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE
    landmarks = np.load(landmarks_file)
    landmarks[:, STABLE] += np.random.RandomState(1).normal(0.0, 2.0, (FRAMES, len(STABLE), 2)).astype(np.float32)
    np.save(landmarks_file, landmarks)
    precompute_latents(NAME, tmp_path, device=CPU, editor_mask=HOLE)
    return char_dir


def _dataset(char_dir, split):
    return RealPairDataset(NAME, char_dir.parent, split=split, editor_mask=HOLE)


def test_a_sample_is_a_outside_the_band_and_the_donor_inside_the_hole(character):
    dataset = _dataset(character, "val")
    train = set(_split(character, FILES.TRAIN_SPLIT))
    region = torch.tensor(dataset.editor_mask.region)
    beyond = torch.from_numpy(~grown(dataset.editor_mask.region, dataset.feather_px))
    assert dataset.feather_px == PASTE_FEATHER_PX  # the default crop

    for idx in range(len(dataset)):
        item = dataset[idx]
        frame, donor = item["frame_idx"], item["donor_idx"]
        A, B = dataset._load_frame(frame), dataset._load_frame(donor)
        assert donor in train and abs(donor - frame) >= MIN_GAP
        assert torch.equal(item["target"], A)
        assert torch.equal(item["source"][:, region], B[:, region])
        assert torch.equal(item["source"][:, beyond], A[:, beyond])
        assert not torch.equal(item["source"], A)
        # The mouth code's inputs are A's: its mouth mask and blendshapes
        assert torch.equal(item["mouth_mask"], dataset.mask_generator.create_mouth_mask(frame))
        assert torch.equal(item["blendshapes"], torch.from_numpy(np.array(dataset._blendshapes[frame])).float())


def test_a_flipped_sample_flips_its_donor_and_its_pasted_region_with_it(character):
    dataset = _dataset(character, "train")
    weight = dataset.paste_weight
    flips, donors = set(), set()
    for _ in range(40):
        item = dataset[5]
        A, B = dataset._load_frame(item["frame_idx"]), dataset._load_frame(item["donor_idx"])
        flipped = not torch.equal(item["target"], A)
        if flipped:
            assert torch.equal(item["target"], torch.flip(A, dims=[-1]))
        expected = paste(A, B, weight)
        assert torch.equal(item["source"], torch.flip(expected, dims=[-1]) if flipped else expected)
        flips.add(flipped)
        donors.add(item["donor_idx"])
    assert flips == {False, True}
    assert len(donors) > 1, "the opening group is drawn afresh each time a sample is loaded"


def test_the_validation_donors_are_the_same_every_pass(character):
    dataset = _dataset(character, "val")
    first = [dataset[i] for i in range(len(dataset))]
    second = [dataset[i] for i in range(len(dataset))]
    again = _dataset(character, "val")
    third = [again[i] for i in range(len(again))]
    for a, b, c in zip(first, second, third):
        assert a["donor_idx"] == b["donor_idx"] == c["donor_idx"]
        assert torch.equal(a["source"], b["source"]) and torch.equal(a["source"], c["source"])
    assert len({item["donor_idx"] for item in first}) > 1


def test_with_one_video_the_dataset_draws_the_pairs_of_one_pool_of_training_frames(character):
    landmarks = np.load(character / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE)
    train_frames = _split(character, FILES.TRAIN_SPLIT)

    # Validation: each frame's group drawn once from the seed, its donor that of one pool
    val = _dataset(character, "val")
    _, _, val_donors, val_distances = _donor_table_of_one_pool(landmarks, val.frame_indices, train_frames, MIN_GAP)
    assert np.array_equal(val.donors.donors, val_donors) and np.array_equal(val.donors.distances, val_distances)
    groups = np.random.default_rng(DEFAULT_RNG_SEED).integers(0, OPENING_GROUPS, len(val))
    assert [val[i]["donor_idx"] for i in range(len(val))] == val_donors[np.arange(len(val)), groups].tolist()

    # Training: a sample draws its reference, then its donor's group, then its flip, from the
    # dataset's RandomState
    train = _dataset(character, "train")
    _, _, train_donors, _ = _donor_table_of_one_pool(landmarks, train.frame_indices, train_frames, MIN_GAP)
    assert np.array_equal(train.donors.donors, train_donors)
    draws = np.random.RandomState(DEFAULT_RNG_SEED)
    for idx in range(0, len(train), 5):
        draws.randint(0, len(train.ref_indices))
        group = draws.randint(0, OPENING_GROUPS)
        draws.rand()
        assert train[idx]["donor_idx"] == train_donors[idx, group]


VIDEO_FRAMES = 100
_PART_SPLIT = "train_part.txt"


def _write_split(char_dir, split_file, frames):
    write_frame_list(char_dir / FILES.STAGE1_DIR / FILES.SPLITS_DIR / split_file, frames)


@pytest.fixture
def videos_character(tmp_path, monkeypatch):
    """A synthetic character of three videos of VIDEO_FRAMES frames whose upper face moves a
    little from frame to frame: video 0 trains, video 1 trains but for a val segment, and
    video 2 is held out whole for val. Its fixed rectangle hole is borrowed from another
    character, as a character of many addresses borrows its region, so that a run may train
    on part of its training split."""
    monkeypatch.setattr("flash_lips.scripts.models.VisualEditor", _MirrorBlindEncoder)
    source = make_character(tmp_path, "source", frames=FRAMES)
    precompute_latents("source", tmp_path, device=CPU, editor_mask=HOLE)

    char_dir = make_character(tmp_path, NAME, frames=3 * VIDEO_FRAMES, videos=3, seed=1)
    landmarks_file = char_dir / FILES.LANDMARKS_DIR / FILES.LANDMARKS_FILE
    landmarks = np.load(landmarks_file)
    landmarks[:, STABLE] += np.random.RandomState(1).normal(0.0, 2.0, (len(landmarks), len(STABLE), 2)).astype(np.float32)
    np.save(landmarks_file, landmarks)
    assert len(borrow_region(char_dir, source, HOLE)) == 0, "every mouth is inside the borrowed region"

    v = VIDEO_FRAMES
    _write_split(char_dir, FILES.TRAIN_SPLIT, [*range(0, v), *range(v, v + 40), *range(v + 70, 2 * v)])
    _write_split(char_dir, FILES.VAL_SPLIT, [*range(v + 50, v + 60), *range(2 * v, 3 * v)])
    _write_split(char_dir, FILES.TEST_SPLIT, [])
    select_reference_pool(char_dir, n_references=10)
    precompute_latents(NAME, tmp_path, device=CPU, editor_mask=HOLE)
    return char_dir


def test_with_several_videos_every_donor_is_a_far_frame_of_its_frames_video(videos_character):
    video_of = frame_videos(videos_character)
    train_frames = set(_split(videos_character, FILES.TRAIN_SPLIT))
    for split in ("train", "val"):
        dataset = _dataset(videos_character, split)
        split_frames = set(dataset.frame_indices.tolist())
        for idx, frame in enumerate(dataset.frame_indices):
            for donor in dataset.donors.donors[idx].tolist():
                assert video_of[donor] == video_of[frame] and abs(donor - frame) >= MIN_GAP
                # Video 2 is held out whole: its donors are its own val frames
                assert donor in (split_frames if video_of[frame] == 2 else train_frames)

    val = _dataset(videos_character, "val")
    assert val.donors.held_out_videos.tolist() == [2]
    for idx in range(0, len(val), 9):
        assert val[idx]["donor_idx"] == val.donors.donors[idx, val._fixed_donor_groups[idx]]


def test_a_run_on_part_of_the_training_split_draws_its_donors_from_that_part(videos_character):
    video_of = frame_videos(videos_character)
    part = [i for i in _split(videos_character, FILES.TRAIN_SPLIT) if video_of[i] == 1]
    _write_split(videos_character, _PART_SPLIT, part)

    train = RealPairDataset(NAME, videos_character.parent, split="train", editor_mask=HOLE, train_split=_PART_SPLIT)
    assert train.frame_indices.tolist() == part
    assert sorted(train.donors.candidates.tolist()) == sorted(part)
    assert np.isin(train.donors.donors, part).all()
    val = RealPairDataset(NAME, videos_character.parent, split="val", editor_mask=HOLE, train_split=_PART_SPLIT)
    of_video_1 = video_of[val.frame_indices] == 1
    assert of_video_1.any() and np.isin(val.donors.donors[of_video_1], part).all()


def test_the_record_says_how_the_pairs_were_made(character):
    record = _dataset(character, "train").record()["real_pairs"]
    assert record == {
        "donors_from_own_video": True,
        "donor_min_gap_frames": MIN_GAP,
        "opening_groups": OPENING_GROUPS,
        "pose_landmarks": STABLE,
        "paste_feather_px": PASTE_FEATHER_PX,
    }


def test_a_landmark_mask_is_refused(tmp_path):
    make_character(tmp_path, NAME, frames=FRAMES)
    with pytest.raises(ValueError, match="landmark mask"):
        RealPairDataset(NAME, tmp_path, split="train", editor_mask=EDITOR_MASK_LANDMARKS)
