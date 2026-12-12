"""
Tests of EX-25's hole cost (scripts/evaluation/hole_cost.py): the regions a larger hole's
readings are averaged in, and the image readings in them. Synthetic inputs and a stub LPIPS,
no model download, except the one test of the LPIPS network's per-pixel map, which runs
with --slow and fetches the LPIPS weights on first use.

    .venv\\Scripts\\python.exe -m pytest scripts/tests/test_hole_cost.py -q --tb=short --slow
"""

import numpy as np
import pytest
import torch

from flash_lips.scripts.data.config import CONFIG
from flash_lips.scripts.evaluation import hole_cost as H
from flash_lips.scripts.evaluation import metrics as M

SIZE = CONFIG.DEFAULT_FACE_SIZE


def _holes():
    """A base hole (rows 150 down, columns 60-195) and one raised by 16 rows."""
    base = np.zeros((SIZE, SIZE), dtype=bool)
    base[150:, 60:196] = True
    raised = base.copy()
    raised[134:150, 60:196] = True
    return base, raised


def _frames(n: int, seed: int = 0) -> np.ndarray:
    """(n, SIZE, SIZE, 3) smooth random frames in 0-200, so that +20 does not overflow."""
    import cv2

    rng = np.random.RandomState(seed)
    small = rng.randint(0, 201, (n, 16, 16, 3)).astype(np.uint8)
    return np.stack([cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC) for f in small]).clip(0, 200)


def _lips_masks(n: int) -> np.ndarray:
    lips = np.zeros((n, SIZE, SIZE), dtype=np.float32)
    lips[:, 180:210, 100:156] = 1.0
    return lips


class _StubLpips:
    def __call__(self, output, target):
        return np.zeros(len(output), dtype=np.float32)

    def maps(self, output, target):
        return np.zeros(output.shape[:3], dtype=np.float32)


class TestRegions:
    def test_base_band_and_kept_split_the_crop(self):
        base, raised = _holes()
        regions = H.regions_of(["fixed", "raised"], [base, raised])
        assert set(regions) == {"base", "band_raised", "kept"}
        total = sum(r.astype(int) for r in regions.values())
        np.testing.assert_array_equal(total, np.ones((SIZE, SIZE), dtype=int))
        assert regions["band_raised"].sum() == 16 * 136

    def test_a_hole_must_contain_the_base(self):
        base, raised = _holes()
        shifted = np.roll(raised, 4, axis=1)
        with pytest.raises(ValueError, match="does not contain the base"):
            H.regions_of(["fixed", "shifted"], [base, shifted])

    def test_a_hole_must_add_to_the_base(self):
        base, _ = _holes()
        with pytest.raises(ValueError, match="adds nothing"):
            H.regions_of(["fixed", "same"], [base, base.copy()])

    def test_the_holes_have_one_shape(self):
        base, raised = _holes()
        with pytest.raises(ValueError, match="base hole"):
            H.regions_of(["fixed", "small"], [base, raised[:128]])


class TestImageQuality:
    def test_a_change_in_the_band_reads_in_the_band_alone(self):
        base, raised = _holes()
        regions = H.regions_of(["fixed", "raised"], [base, raised])
        target = _frames(3)
        output = target.copy()
        output[:, regions["band_raised"]] += 20
        report = H.region_image_quality(output, target, _lips_masks(3), regions, _StubLpips())
        assert report["band_raised"]["psnr"] == pytest.approx(-10 * np.log10((20 / 255) ** 2))
        assert report["base"]["psnr"] == np.inf and report["kept"]["psnr"] == np.inf
        share = regions["band_raised"].mean()
        assert report["crop"]["psnr"] == pytest.approx(-10 * np.log10((20 / 255) ** 2 * share))
        # SSIM's window reaches across the band's edges, so the base reads a little of it
        assert report["band_raised"]["ssim"] < report["base"]["ssim"] < 1.0
        assert report["kept"]["ssim"] < 1.0
        assert set(report["crop"]) >= {"psnr", "ssim", "lpips", "psnr_mouth"}

    def test_the_ssim_map_averages_to_ssim_inside_its_border(self):
        target = _frames(2, seed=1)
        output = _frames(2, seed=2)
        maps = M.ssim_maps(output, target)
        assert maps.shape == (2, SIZE, SIZE)
        # skimage leaves out a border of (win_size - 1) // 2: 3.5 sigma rounded, sigma 1.5 -> 5
        np.testing.assert_allclose(maps[:, 5:-5, 5:-5].mean((1, 2)), M.ssim(output, target), rtol=1e-6)

    def test_a_render_must_have_the_clips_frames(self, tmp_path):
        from flash_lips.scripts.evaluation.media import write_video

        write_video(tmp_path / H.SELF_RENDER, _frames(2), 25.0)
        with pytest.raises(ValueError, match="has 2 frames; the clip has 3"):
            H._render(tmp_path, H.SELF_RENDER, 3)
        with pytest.raises(FileNotFoundError, match="--save-dir"):
            H._render(tmp_path, H.CROSS_RENDER, 2)


@pytest.mark.slow
@pytest.mark.downloads
def test_the_lpips_map_averages_to_lpips():
    lpips_fn = M.Lpips(torch.device("cpu"))
    target = _frames(2, seed=3)
    output = _frames(2, seed=4)
    maps = lpips_fn.maps(output, target)
    assert maps.shape == (2, SIZE, SIZE)
    np.testing.assert_allclose(maps.mean((1, 2)), lpips_fn(output, target), rtol=0.05)
