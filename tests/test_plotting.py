from __future__ import annotations

from collections.abc import Iterator

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes

from fvbench.metrics import ScoreSet, eer
from fvbench.plotting import (
    plot_det,
    plot_error_rates,
    plot_roc,
    plot_score_distributions,
    probit,
)

rng = np.random.default_rng(0)
SYSTEM_A = ScoreSet(genuine=rng.normal(0.80, 0.08, 400), impostor=rng.normal(0.40, 0.10, 400))
SYSTEM_B = ScoreSet(genuine=rng.normal(0.70, 0.10, 400), impostor=rng.normal(0.45, 0.10, 400))


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    yield
    plt.close("all")


def _labels(ax: Axes) -> list[str]:
    return [str(line.get_label()) for line in ax.get_lines()]


class TestProbit:
    def test_maps_half_to_zero_and_is_increasing(self) -> None:
        values = probit(np.array([0.01, 0.5, 0.99]))

        assert values[1] == pytest.approx(0.0)
        assert np.all(np.diff(values) > 0)

    def test_matches_standard_normal_quantiles(self) -> None:
        assert probit(np.array([0.975]))[0] == pytest.approx(1.959964, abs=1e-6)

    def test_clips_zero_and_one_to_finite_values(self) -> None:
        values = probit(np.array([0.0, 1.0]))

        assert np.all(np.isfinite(values))


class TestPlotErrorRates:
    def test_draws_far_frr_and_marks_eer(self) -> None:
        ax = plot_error_rates(SYSTEM_A)

        labels = _labels(ax)
        assert labels[:2] == ["FAR", "FRR"]
        assert any(label.startswith("EER") for label in labels)
        assert ax.get_xlabel() == "Threshold"

    def test_eer_marker_sits_at_eer_threshold(self) -> None:
        ax = plot_error_rates(SYSTEM_A)

        marker = next(line for line in ax.get_lines() if str(line.get_label()).startswith("EER"))
        x_data = np.asarray(marker.get_xdata(), dtype=float)
        assert x_data[0] == pytest.approx(eer(SYSTEM_A).threshold)

    def test_draws_on_given_axes(self) -> None:
        _, ax = plt.subplots()

        assert plot_error_rates(SYSTEM_A, ax=ax) is ax

    def test_rates_are_shown_in_percent(self) -> None:
        ax = plot_error_rates(SYSTEM_A)

        far_line = ax.get_lines()[0]
        assert np.max(np.asarray(far_line.get_ydata(), dtype=float)) == pytest.approx(100.0)


class TestPlotDet:
    def test_draws_one_curve_per_system(self) -> None:
        ax = plot_det({"System A": SYSTEM_A, "System B": SYSTEM_B})

        assert _labels(ax)[:2] == ["System A", "System B"]

    def test_uses_probit_axes_with_percent_ticks(self) -> None:
        ax = plot_det({"A": SYSTEM_A})

        tick_labels = [tick.get_text() for tick in ax.get_xticklabels()]
        assert "1%" in tick_labels
        assert ax.get_xlabel().startswith("FAR")

    def test_rejects_empty_mapping(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            plot_det({})


class TestPlotRoc:
    def test_legend_reports_auc(self) -> None:
        ax = plot_roc({"A": SYSTEM_A})

        assert _labels(ax)[0].startswith("A (AUC = 0.99")

    def test_rejects_empty_mapping(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            plot_roc({})


class TestPlotScoreDistributions:
    def test_draws_genuine_and_impostor_histograms(self) -> None:
        ax = plot_score_distributions(SYSTEM_A)

        legend = ax.get_legend()
        assert legend is not None
        texts = [text.get_text() for text in legend.get_texts()]
        assert texts[:2] == ["Genuine (n=400)", "Impostor (n=400)"]

    def test_can_mark_a_threshold(self) -> None:
        ax = plot_score_distributions(SYSTEM_A, threshold=0.6)

        assert any(line.get_label() == "Threshold 0.600" for line in ax.get_lines())

    def test_rejects_non_positive_bins(self) -> None:
        with pytest.raises(ValueError, match="bins"):
            plot_score_distributions(SYSTEM_A, bins=0)
