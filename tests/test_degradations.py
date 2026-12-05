from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from fvbench.degradations import (
    Degradation,
    downscale,
    gaussian_noise,
    jpeg,
    motion_blur,
    overexpose,
    rotate,
    standard_conditions,
)

rng = np.random.default_rng(0)
IMAGE: npt.NDArray[np.uint8] = rng.integers(0, 256, size=(40, 60, 3), dtype=np.uint8)
FLAT: npt.NDArray[np.uint8] = np.full((20, 30, 3), 100, dtype=np.uint8)


def _keeps_format(result: npt.NDArray[np.uint8]) -> None:
    assert result.shape == IMAGE.shape
    assert result.dtype == np.uint8


class TestCommonContract:
    @pytest.mark.parametrize("condition", standard_conditions(), ids=lambda c: c.label)
    def test_keeps_format_and_never_mutates_input(self, condition: Degradation) -> None:
        original = IMAGE.copy()

        result = condition.apply(IMAGE, seed=1)

        _keeps_format(result)
        assert np.array_equal(IMAGE, original)

    def test_standard_conditions_have_unique_labels_and_start_with_baseline(self) -> None:
        conditions = standard_conditions()
        labels = [condition.label for condition in conditions]

        assert labels[0] == "baseline"
        assert len(labels) == len(set(labels))
        assert {c.family for c in conditions} == {
            "baseline",
            "rotation",
            "resolution",
            "overexposure",
            "noise",
            "jpeg",
            "motion blur",
        }

    def test_baseline_returns_identical_copy(self) -> None:
        baseline = standard_conditions()[0]

        result = baseline.apply(IMAGE, seed=0)

        assert np.array_equal(result, IMAGE)
        assert result is not IMAGE


class TestRotate:
    def test_zero_degrees_is_identity(self) -> None:
        assert np.array_equal(rotate(IMAGE, 0.0), IMAGE)

    def test_rotation_changes_pixels(self) -> None:
        assert not np.array_equal(rotate(IMAGE, 20.0), IMAGE)


class TestDownscale:
    def test_factor_one_is_identity(self) -> None:
        assert np.array_equal(downscale(IMAGE, 1.0), IMAGE)

    def test_stronger_downscaling_loses_more_detail(self) -> None:
        mild = np.abs(downscale(IMAGE, 0.75).astype(int) - IMAGE).mean()
        strong = np.abs(downscale(IMAGE, 0.25).astype(int) - IMAGE).mean()

        assert strong > mild

    @pytest.mark.parametrize("factor", [0.0, 1.5])
    def test_rejects_factor_outside_unit_interval(self, factor: float) -> None:
        with pytest.raises(ValueError, match="factor"):
            downscale(IMAGE, factor)


class TestOverexpose:
    def test_scales_and_clips_brightness(self) -> None:
        result = overexpose(np.array([[[100, 200, 0]]], dtype=np.uint8), 1.6)

        assert result.tolist() == [[[160, 255, 0]]]

    def test_rejects_non_positive_gain(self) -> None:
        with pytest.raises(ValueError, match="gain"):
            overexpose(IMAGE, 0.0)


class TestGaussianNoise:
    def test_is_reproducible_for_a_seed(self) -> None:
        assert np.array_equal(gaussian_noise(IMAGE, 10, seed=5), gaussian_noise(IMAGE, 10, seed=5))

    def test_noise_level_matches_sigma_on_a_flat_image(self) -> None:
        result = gaussian_noise(FLAT, 10, seed=0).astype(float)

        assert result.std() == pytest.approx(10, rel=0.15)

    def test_rejects_negative_sigma(self) -> None:
        with pytest.raises(ValueError, match="sigma"):
            gaussian_noise(IMAGE, -1, seed=0)


class TestJpeg:
    def test_lower_quality_loses_more_detail(self) -> None:
        high = np.abs(jpeg(IMAGE, 90).astype(int) - IMAGE).mean()
        low = np.abs(jpeg(IMAGE, 10).astype(int) - IMAGE).mean()

        assert low > high

    @pytest.mark.parametrize("quality", [0, 96])
    def test_rejects_quality_out_of_range(self, quality: int) -> None:
        with pytest.raises(ValueError, match="quality"):
            jpeg(IMAGE, quality)


class TestMotionBlur:
    def test_leaves_flat_image_unchanged(self) -> None:
        assert np.array_equal(motion_blur(FLAT, 9), FLAT)

    def test_averages_along_rows(self) -> None:
        stripe = np.zeros((1, 5, 3), dtype=np.uint8)
        stripe[0, 2] = 90

        result = motion_blur(stripe, 3)

        assert result[0, :, 0].tolist() == [0, 30, 30, 30, 0]

    def test_rejects_even_or_short_kernels(self) -> None:
        with pytest.raises(ValueError, match="length"):
            motion_blur(IMAGE, 4)
