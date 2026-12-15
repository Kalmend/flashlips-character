"""
Tests for LipsChange's real pairs (data/real_pairs.py): the donor table (training frames
only, at least a second from the frame, of the drawn opening group, the nearest pose within
it), the feathered paste, and the dataset's samples (the input is A outside the pasted band
and the donor inside the hole region, the target and the mouth code's inputs are A's, the
validation donors are the same every pass, and a landmark mask is refused).
"""

import numpy as np
import pytest
import torch

from flash_lips.scripts.data.config import CONFIG as PIPELINE_CONFIG, FileNames as FILES
from flash_lips.scripts.data.real_pairs import (
    DONOR_MIN_GAP_SECONDS,
    OPENING_GROUPS,
    PASTE_FEATHER_PX,
    RealPairDataset,
    donor_table,
    opening_groups,
    paste,
    paste_weight,
)
from flash_lips.scripts.evaluation.crop_margin import inner_lip_gap
from flash_lips.scripts.models.editor_mask import EDITOR_MASK_LANDMARKS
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


def _rms(landmarks, a, others):
    """RMS over the stable points of the distance between frame a's and each other frame's."""
    diff = landmarks[others][:, STABLE] - landmarks[a][STABLE]
    return np.sqrt((diff ** 2).sum(-1).mean(-1))


# A training split with a held-out segment in its middle, as the splits have
_TRAIN = np.array([*range(0, 150), *range(230, 400)])
_VAL = np.arange(175, 205)


@pytest.mark.parametrize("frames", [_TRAIN, _VAL], ids=["train", "val"])
def test_every_donor_is_a_far_training_frame_of_its_group_with_the_nearest_pose(frames):
    landmarks = _landmarks(400)
    table = donor_table(landmarks, frames, _TRAIN, MIN_GAP)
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
        donor_table(landmarks, [100], np.arange(90, 115), MIN_GAP)


def test_fewer_training_frames_than_groups_are_refused():
    with pytest.raises(ValueError, match="opening groups"):
        donor_table(_landmarks(10), [0], [5, 6, 7], MIN_GAP)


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


def test_the_record_says_how_the_pairs_were_made(character):
    record = _dataset(character, "train").record()["real_pairs"]
    assert record == {
        "donor_min_gap_frames": MIN_GAP,
        "opening_groups": OPENING_GROUPS,
        "pose_landmarks": STABLE,
        "paste_feather_px": PASTE_FEATHER_PX,
    }


def test_a_landmark_mask_is_refused(tmp_path):
    make_character(tmp_path, NAME, frames=FRAMES)
    with pytest.raises(ValueError, match="landmark mask"):
        RealPairDataset(NAME, tmp_path, split="train", editor_mask=EDITOR_MASK_LANDMARKS)
