"""Tests for verification metrics.

Convention under test: a higher score means "more similar", and a comparison
is accepted when ``score >= threshold``.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from sklearn.metrics import roc_auc_score

from fvbench.metrics import (
    ScoreSet,
    det_curve,
    eer,
    error_rates,
    frr_at_far,
    operating_point,
    roc_auc,
)

# Hand-checkable example with an EER that has to be interpolated.
#   thresholds: .10  .60  .65  .70  .80  .90  (>.90)
#   FAR:        1.0  .50  .50  0.0  0.0  0.0  0.0
#   FRR:        0.0  0.0  .25  .25  .50  .75  1.0
# The curves cross between t=.65 and t=.70, halfway: EER = .25 at t = .675.
INTERPOLATED = ScoreSet(genuine=[0.6, 0.7, 0.8, 0.9], impostor=[0.1, 0.65])

SEPARATED = ScoreSet(genuine=[0.8, 0.9, 0.95], impostor=[0.1, 0.2, 0.3])
REVERSED = ScoreSet(genuine=[0.1, 0.2], impostor=[0.8, 0.9])

unit_scores = arrays(
    dtype=np.float64,
    shape=st.integers(min_value=1, max_value=60),
    elements=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)


@st.composite
def score_sets(draw: st.DrawFn) -> ScoreSet:
    return ScoreSet(genuine=draw(unit_scores), impostor=draw(unit_scores))


# --------------------------------------------------------------------- ScoreSet


class TestScoreSet:
    def test_converts_inputs_to_float_arrays(self) -> None:
        scores = ScoreSet(genuine=[1, 0], impostor=(0.5,))

        assert scores.genuine.dtype == np.float64
        assert scores.impostor.tolist() == [0.5]

    def test_arrays_are_read_only(self) -> None:
        scores = ScoreSet(genuine=[0.9], impostor=[0.1])

        with pytest.raises(ValueError, match="read-only"):
            scores.genuine[0] = 0.0

    def test_does_not_alias_caller_array(self) -> None:
        source = np.array([0.9, 0.8])
        scores = ScoreSet(genuine=source, impostor=[0.1])

        source[0] = 0.0

        assert scores.genuine[0] == 0.9

    def test_compares_by_value(self) -> None:
        assert ScoreSet([0.9], [0.1]) == ScoreSet(np.array([0.9]), (0.1,))
        assert ScoreSet([0.9], [0.1]) != ScoreSet([0.9], [0.2])
        assert ScoreSet([0.9], [0.1]) != "not a score set"

    @pytest.mark.parametrize(
        ("genuine", "impostor", "message"),
        [
            ([], [0.1], "genuine scores are empty"),
            ([0.9], [], "impostor scores are empty"),
            ([0.9, float("nan")], [0.1], "genuine scores contain NaN or infinite"),
            ([0.9], [float("inf")], "impostor scores contain NaN or infinite"),
            ([[0.9]], [0.1], "genuine scores must be one-dimensional"),
        ],
    )
    def test_rejects_invalid_input(
        self, genuine: list[object], impostor: list[object], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            ScoreSet(genuine=genuine, impostor=impostor)


# --------------------------------------------------------------- error rates


class TestErrorRates:
    def test_counts_errors_at_given_thresholds(self) -> None:
        scores = ScoreSet(genuine=[0.9, 0.8, 0.7], impostor=[0.1, 0.2, 0.75])

        rates = error_rates(scores, [0.75])

        assert rates.far.tolist() == pytest.approx([1 / 3])
        assert rates.frr.tolist() == pytest.approx([1 / 3])

    def test_score_equal_to_threshold_is_accepted(self) -> None:
        scores = ScoreSet(genuine=[0.5], impostor=[0.5])

        rates = error_rates(scores, [0.5])

        assert rates.far.tolist() == [1.0]
        assert rates.frr.tolist() == [0.0]

    def test_rejects_non_finite_thresholds(self) -> None:
        with pytest.raises(ValueError, match="thresholds"):
            error_rates(SEPARATED, [0.5, float("nan")])

    @given(scores=score_sets())
    def test_far_falls_and_frr_rises_with_threshold(self, scores: ScoreSet) -> None:
        rates = error_rates(scores, np.linspace(0.0, 1.0, 101))

        assert np.all(np.diff(rates.far) <= 0)
        assert np.all(np.diff(rates.frr) >= 0)


class TestDetCurve:
    def test_covers_every_operating_point_from_accept_all_to_reject_all(self) -> None:
        curve = det_curve(INTERPOLATED)

        assert curve.far.tolist() == pytest.approx([1.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
        assert curve.frr.tolist() == pytest.approx([0.0, 0.0, 0.25, 0.25, 0.5, 0.75, 1.0])

    def test_thresholds_are_strictly_increasing(self) -> None:
        curve = det_curve(INTERPOLATED)

        assert np.all(np.diff(curve.thresholds) > 0)


# ------------------------------------------------------------------------ AUC


class TestRocAuc:
    def test_perfect_separation_gives_one(self) -> None:
        assert roc_auc(SEPARATED) == 1.0

    def test_reversed_scores_give_zero(self) -> None:
        assert roc_auc(REVERSED) == 0.0

    def test_ties_count_as_half(self) -> None:
        assert roc_auc(ScoreSet(genuine=[0.5], impostor=[0.5])) == 0.5

    @settings(max_examples=50)
    @given(scores=score_sets())
    def test_matches_scikit_learn(self, scores: ScoreSet) -> None:
        labels = np.r_[np.ones(scores.genuine.size), np.zeros(scores.impostor.size)]
        values = np.r_[scores.genuine, scores.impostor]

        assert roc_auc(scores) == pytest.approx(roc_auc_score(labels, values))


# ------------------------------------------------------------------------ EER


class TestEer:
    def test_interpolates_between_operating_points(self) -> None:
        point = eer(INTERPOLATED)

        assert point.far == pytest.approx(0.25)
        assert point.frr == pytest.approx(0.25)
        assert point.threshold == pytest.approx(0.675)

    def test_perfect_separation_gives_zero(self) -> None:
        point = eer(SEPARATED)

        assert point.far == 0.0
        assert point.frr == 0.0
        assert 0.3 < point.threshold <= 0.8

    def test_reversed_scores_give_one(self) -> None:
        assert eer(REVERSED).far == pytest.approx(1.0)

    @given(scores=score_sets())
    def test_lies_between_minimax_bounds(self, scores: ScoreSet) -> None:
        curve = det_curve(scores)
        upper = np.min(np.maximum(curve.far, curve.frr))
        lower = np.max(np.minimum(curve.far, curve.frr))

        point = eer(scores)

        assert point.far == pytest.approx(point.frr)
        assert lower - 1e-12 <= point.far <= upper + 1e-12


# -------------------------------------------------------- operating points


class TestOperatingPoint:
    def test_reports_rates_at_threshold(self) -> None:
        point = operating_point(INTERPOLATED, 0.8)

        assert (point.threshold, point.far, point.frr) == (0.8, 0.0, 0.5)


class TestFrrAtFar:
    @pytest.mark.parametrize(
        ("target_far", "threshold", "frr"),
        [(0.0, 0.7, 0.25), (0.5, 0.6, 0.0), (1.0, 0.1, 0.0)],
    )
    def test_picks_lowest_threshold_meeting_target(
        self, target_far: float, threshold: float, frr: float
    ) -> None:
        point = frr_at_far(INTERPOLATED, target_far)

        assert point.threshold == pytest.approx(threshold)
        assert point.frr == pytest.approx(frr)
        assert point.far <= target_far

    @pytest.mark.parametrize("target_far", [-0.1, 1.1, float("nan")])
    def test_rejects_target_outside_unit_interval(self, target_far: float) -> None:
        with pytest.raises(ValueError, match="target_far"):
            frr_at_far(INTERPOLATED, target_far)
