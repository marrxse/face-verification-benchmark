from __future__ import annotations

import warnings

import numpy as np
import pytest

from fvbench.metrics import ScoreSet, roc_auc
from fvbench.statistics import (
    bootstrap_ci,
    cluster_bootstrap_proportion,
    expected_identification_far,
    paired_bootstrap_difference,
)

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


class TestPairedBootstrapDifference:
    labels = np.r_[np.ones(300, dtype=bool), np.zeros(300, dtype=bool)]
    clean = np.r_[rng.normal(0.70, 0.1, 300), rng.normal(0.30, 0.1, 300)]

    def test_identical_conditions_give_zero_difference(self) -> None:
        ci = paired_bootstrap_difference(
            self.labels, self.clean, self.clean, roc_auc, n_resamples=200, seed=0
        )

        assert (ci.estimate, ci.low, ci.high) == (0.0, 0.0, 0.0)

    def test_detects_a_real_degradation(self) -> None:
        degraded = self.clean.copy()
        degraded[self.labels] -= 0.15  # genuine scores drop, impostors unchanged

        ci = paired_bootstrap_difference(
            self.labels, self.clean, degraded, roc_auc, n_resamples=300, seed=0
        )

        assert ci.estimate < 0
        assert ci.high < 0  # the whole interval is below zero: not noise

    def test_is_reproducible_with_seed(self) -> None:
        shifted = self.clean + rng.normal(0, 0.02, self.clean.size)

        first = paired_bootstrap_difference(
            self.labels, self.clean, shifted, roc_auc, n_resamples=100, seed=4
        )
        second = paired_bootstrap_difference(
            self.labels, self.clean, shifted, roc_auc, n_resamples=100, seed=4
        )

        assert first == second

    def test_rejects_misaligned_inputs(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            paired_bootstrap_difference(self.labels, self.clean, self.clean[:-1], roc_auc)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [({"n_resamples": 0}, "n_resamples"), ({"confidence": 1.5}, "confidence")],
    )
    def test_rejects_invalid_parameters(self, kwargs: dict[str, float], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            paired_bootstrap_difference(self.labels, self.clean, self.clean, roc_auc, **kwargs)  # type: ignore[arg-type]


class TestClusterBootstrapProportion:
    def test_estimate_is_total_events_over_total_trials(self) -> None:
        ci = cluster_bootstrap_proportion([1, 0, 3], [2, 4, 4], seed=0)

        assert ci.estimate == pytest.approx(4 / 10)

    def test_single_trial_clusters_behave_like_a_binomial(self) -> None:
        events = np.r_[np.ones(100, dtype=int), np.zeros(900, dtype=int)]

        ci = cluster_bootstrap_proportion(events, np.ones(1000, dtype=int), seed=0)

        # binomial 95 % interval for 100 / 1000 is about [0.081, 0.119]
        assert ci.low == pytest.approx(0.081, abs=0.006)
        assert ci.high == pytest.approx(0.119, abs=0.006)

    def test_events_concentrated_in_few_people_widen_the_interval(self) -> None:
        trials = np.full(100, 10)
        spread = np.full(100, 1)  # 100 events, one per person
        concentrated = np.r_[np.full(10, 10), np.zeros(90, dtype=int)]  # 100 events, 10 people

        narrow = cluster_bootstrap_proportion(spread, trials, seed=0)
        wide = cluster_bootstrap_proportion(concentrated, trials, seed=0)

        assert narrow.estimate == wide.estimate
        assert wide.high - wide.low > 2 * (narrow.high - narrow.low)

    def test_is_reproducible_with_seed(self) -> None:
        events, trials = [1, 2, 0, 5], [3, 4, 2, 6]

        assert cluster_bootstrap_proportion(events, trials, seed=3) == (
            cluster_bootstrap_proportion(events, trials, seed=3)
        )

    @pytest.mark.parametrize(
        ("events", "trials", "message"),
        [
            ([1], [1, 2], "same length"),
            ([], [], "at least one"),
            ([1, 0], [1, 0], "at least one trial"),
            ([3], [2], "between 0 and"),
            ([-1], [2], "between 0 and"),
        ],
    )
    def test_rejects_impossible_counts(
        self, events: list[int], trials: list[int], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            cluster_bootstrap_proportion(events, trials)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [({"n_resamples": 0}, "n_resamples"), ({"confidence": 1.0}, "confidence")],
    )
    def test_rejects_invalid_parameters(self, kwargs: dict[str, float], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            cluster_bootstrap_proportion([1], [2], **kwargs)  # type: ignore[arg-type]
