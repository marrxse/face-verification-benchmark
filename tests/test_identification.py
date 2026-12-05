from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from fvbench.identification import (
    best_other_running_max,
    false_negative_identification_rate,
    rate_at_or_above,
    running_max,
    threshold_for_rate,
)

finite_scores = arrays(
    np.float64,
    st.integers(1, 60),
    elements=st.floats(-1, 1, allow_nan=False),
)


class TestRunningMax:
    def test_column_n_is_best_score_among_first_n_gallery_entries(self) -> None:
        similarities = np.array([[0.1, 0.5, 0.3], [0.7, 0.2, 0.9]])

        result = running_max(similarities)

        assert result.tolist() == [[0.1, 0.5, 0.5], [0.7, 0.7, 0.9]]

    def test_does_not_modify_input(self) -> None:
        similarities = np.array([[0.1, 0.5]])

        running_max(similarities)

        assert similarities.tolist() == [[0.1, 0.5]]

    def test_rejects_non_matrix(self) -> None:
        with pytest.raises(ValueError, match="2-D"):
            running_max(np.array([0.1, 0.2]))


class TestBestOtherRunningMax:
    def test_ignores_the_probes_own_gallery_entry(self) -> None:
        # probe 0 belongs to gallery entry 1, probe 1 to entry 0
        similarities = np.array([[0.2, 0.9, 0.4], [0.8, 0.3, 0.1]])

        result = best_other_running_max(similarities, mate_index=np.array([1, 0]))

        assert result.tolist() == [[0.2, 0.2, 0.4], [-np.inf, 0.3, 0.3]]

    def test_rejects_mate_index_of_wrong_length(self) -> None:
        with pytest.raises(ValueError, match="one mate index per probe"):
            best_other_running_max(np.zeros((2, 3)), mate_index=np.array([0]))

    def test_rejects_mate_index_outside_gallery(self) -> None:
        with pytest.raises(ValueError, match="outside the gallery"):
            best_other_running_max(np.zeros((1, 3)), mate_index=np.array([3]))


class TestRateAtOrAbove:
    def test_counts_scores_at_or_above_each_threshold(self) -> None:
        scores = np.array([0.1, 0.4, 0.4, 0.9])

        rates = rate_at_or_above(scores, [0.0, 0.4, 0.5, 1.0])

        assert rates.tolist() == [1.0, 0.75, 0.25, 0.0]

    def test_rejects_empty_scores(self) -> None:
        with pytest.raises(ValueError, match="at least one score"):
            rate_at_or_above(np.array([]), [0.5])


class TestThresholdForRate:
    def test_keeps_rate_at_or_below_target(self) -> None:
        scores = np.arange(100) / 100  # 0.00 .. 0.99

        threshold = threshold_for_rate(scores, 0.05)

        assert rate_at_or_above(scores, [threshold])[0] == pytest.approx(0.05)
        assert 0.94 < threshold <= 0.95

    def test_zero_target_puts_threshold_above_every_score(self) -> None:
        scores = np.array([0.2, 0.8])

        threshold = threshold_for_rate(scores, 0.0)

        assert threshold > 0.8
        assert rate_at_or_above(scores, [threshold])[0] == 0.0

    def test_target_of_one_accepts_everything(self) -> None:
        assert threshold_for_rate(np.array([0.2, 0.8]), 1.0) == -np.inf

    @pytest.mark.parametrize("target", [-0.1, 1.1])
    def test_rejects_target_outside_unit_interval(self, target: float) -> None:
        with pytest.raises(ValueError, match="target"):
            threshold_for_rate(np.array([0.5]), target)

    def test_rejects_empty_scores(self) -> None:
        with pytest.raises(ValueError, match="at least one score"):
            threshold_for_rate(np.array([]), 0.5)

    @given(scores=finite_scores, target=st.floats(0, 1))
    def test_rate_never_exceeds_target(self, scores: np.ndarray, target: float) -> None:
        threshold = threshold_for_rate(scores, target)

        assert rate_at_or_above(scores, [threshold])[0] <= target + 1e-12


class TestFalseNegativeIdentificationRate:
    def test_miss_when_mate_below_threshold_or_outranked(self) -> None:
        mate = np.array([0.9, 0.9, 0.3, 0.6])
        best_other = np.array([0.1, 0.95, 0.1, 0.6])  # probe 1 outranked, probe 3 tied

        rates = false_negative_identification_rate(mate, best_other, [0.5])

        # probe 0 found; probe 1 outranked; probe 2 below threshold; a tie is not a hit
        assert rates.tolist() == [0.75]

    def test_zero_when_every_mate_is_found(self) -> None:
        rates = false_negative_identification_rate(
            np.array([0.8, 0.7]), np.array([-np.inf, 0.1]), [0.0, 0.5]
        )

        assert rates.tolist() == [0.0, 0.0]

    def test_rejects_misaligned_inputs(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            false_negative_identification_rate(np.array([0.8]), np.array([0.1, 0.2]), [0.5])

    def test_rejects_empty_inputs(self) -> None:
        with pytest.raises(ValueError, match="at least one mated probe"):
            false_negative_identification_rate(np.array([]), np.array([]), [0.5])
