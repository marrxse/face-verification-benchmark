from __future__ import annotations

import warnings

import numpy as np
import pytest

from fvbench.metrics import ScoreSet, roc_auc
from fvbench.statistics import bootstrap_ci, expected_identification_far

rng = np.random.default_rng(0)
OVERLAPPING = ScoreSet(
    genuine=rng.normal(0.60, 0.1, size=300),
    impostor=rng.normal(0.45, 0.1, size=300),
)


class TestBootstrapCi:
    def test_interval_contains_point_estimate(self) -> None:
        ci = bootstrap_ci(OVERLAPPING, roc_auc, n_resamples=200, seed=1)

        assert ci.estimate == roc_auc(OVERLAPPING)
        assert ci.low <= ci.estimate <= ci.high
        assert ci.confidence == 0.95

    def test_is_reproducible_with_seed(self) -> None:
        first = bootstrap_ci(OVERLAPPING, roc_auc, n_resamples=100, seed=7)
        second = bootstrap_ci(OVERLAPPING, roc_auc, n_resamples=100, seed=7)

        assert first == second

    def test_interval_narrows_with_more_data(self) -> None:
        small = ScoreSet(OVERLAPPING.genuine[:30], OVERLAPPING.impostor[:30])

        wide = bootstrap_ci(small, roc_auc, n_resamples=300, seed=3)
        narrow = bootstrap_ci(OVERLAPPING, roc_auc, n_resamples=300, seed=3)

        assert narrow.high - narrow.low < wide.high - wide.low

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"n_resamples": 0}, "n_resamples"),
            ({"confidence": 1.0}, "confidence"),
            ({"confidence": 0.0}, "confidence"),
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs: dict[str, float], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            bootstrap_ci(OVERLAPPING, roc_auc, **kwargs)  # type: ignore[arg-type]


class TestExpectedIdentificationFar:
    def test_single_entry_gallery_equals_single_comparison_far(self) -> None:
        assert expected_identification_far(0.01, 1) == pytest.approx(0.01)

    def test_follows_independent_comparisons_model(self) -> None:
        assert expected_identification_far(0.001, 1000) == pytest.approx(1 - 0.999**1000)

    def test_is_close_to_n_times_p_for_small_p(self) -> None:
        assert expected_identification_far(1e-6, 100) == pytest.approx(1e-4, rel=1e-3)

    def test_accepts_array_of_gallery_sizes(self) -> None:
        far = expected_identification_far(0.01, np.array([1, 10, 100]))

        assert np.all(np.diff(far) > 0)

    def test_certain_match_without_numerical_warning(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert expected_identification_far(1.0, 5) == 1.0

    @pytest.mark.parametrize(
        ("single_far", "gallery_size", "message"),
        [
            (-0.1, 10, "single_far"),
            (1.5, 10, "single_far"),
            (0.1, 0, "gallery_size"),
            (0.1, 2.5, "integer"),
        ],
    )
    def test_rejects_invalid_input(
        self, single_far: float, gallery_size: int, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            expected_identification_far(single_far, gallery_size)
