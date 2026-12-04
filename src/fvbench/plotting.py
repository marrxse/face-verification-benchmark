"""Standard plots for verification results.

Requires the optional ``plot`` extra: ``pip install "fvbench[plot]"``.

Every function draws on the ``ax`` it is given (or on a new figure when
``ax`` is omitted) and returns that axes, so plots compose freely into
subplots and can be saved by the caller. Nothing here calls ``plt.show``.
"""

from __future__ import annotations

from collections.abc import Mapping
from statistics import NormalDist

import numpy as np
import numpy.typing as npt

try:
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.ticker import FixedLocator
except ImportError as error:  # pragma: no cover - exercised only without the extra
    raise ImportError('fvbench.plotting needs matplotlib: pip install "fvbench[plot]"') from error

from fvbench.metrics import ScoreSet, det_curve, eer, roc_auc

__all__ = ["plot_det", "plot_error_rates", "plot_roc", "plot_score_distributions", "probit"]

FloatArray = npt.NDArray[np.float64]

# Rates are clipped to this range before the probit transform: 0 and 1 map to infinity.
_PROBIT_EPSILON = 1e-6
_DET_TICKS = (0.0001, 0.001, 0.01, 0.05, 0.1, 0.2, 0.4)
_DET_LIMITS = (0.00005, 0.5)
_ROC_MIN_FAR = 1e-4
_DEFAULT_FIGSIZE = (7.0, 4.5)
_STANDARD_NORMAL = NormalDist()


def probit(rates: npt.ArrayLike) -> FloatArray:
    """Standard normal quantile of each rate, the axis transform of DET plots.

    Rates of exactly 0 or 1 are clipped to ``[1e-6, 1 - 1e-6]`` so they stay finite.
    """
    clipped = np.clip(np.asarray(rates, dtype=np.float64), _PROBIT_EPSILON, 1 - _PROBIT_EPSILON)
    return np.array([_STANDARD_NORMAL.inv_cdf(p) for p in clipped.ravel()]).reshape(clipped.shape)


def _axes(ax: Axes | None) -> Axes:
    if ax is not None:
        return ax
    _, new_ax = plt.subplots(figsize=_DEFAULT_FIGSIZE)
    return new_ax


def _require_systems(systems: Mapping[str, ScoreSet]) -> None:
    if not systems:
        raise ValueError("pass at least one named ScoreSet")


def _percent(rate: float) -> str:
    return f"{rate * 100:g}%"


def plot_error_rates(scores: ScoreSet, *, ax: Axes | None = None) -> Axes:
    """FAR and FRR (in percent) against the decision threshold, with the EER marked."""
    ax = _axes(ax)
    curve = det_curve(scores)
    ax.step(curve.thresholds, curve.far * 100, where="pre", label="FAR", color="tab:red")
    ax.step(curve.thresholds, curve.frr * 100, where="pre", label="FRR", color="tab:blue")

    point = eer(scores)
    ax.axvline(point.threshold, color="0.6", linestyle="--", linewidth=1)
    ax.plot(
        [point.threshold],
        [point.far * 100],
        "o",
        color="black",
        label=f"EER = {point.far:.2%} at threshold {point.threshold:.3f}",
    )
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Error rate, %")
    ax.set_title("FAR and FRR vs threshold")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center")
    return ax


def plot_det(systems: Mapping[str, ScoreSet], *, ax: Axes | None = None) -> Axes:
    """Detection error trade-off curves on probit axes, one per named system.

    DET plots spread out the low-error region that matters in practice and turn
    normally distributed scores into straight lines, which makes systems easy to
    compare. Lower and further left is better.

    Raises:
        ValueError: If ``systems`` is empty.
    """
    _require_systems(systems)
    ax = _axes(ax)
    for name, scores in systems.items():
        curve = det_curve(scores)
        ax.plot(probit(curve.far), probit(curve.frr), label=name)

    ticks = probit(_DET_TICKS)
    labels = [_percent(rate) for rate in _DET_TICKS]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator(ticks.tolist()))
        axis.set_ticklabels(labels)
    low, high = probit(_DET_LIMITS)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel("FAR (false accept rate)")
    ax.set_ylabel("FRR (false reject rate)")
    ax.set_title("DET curve")
    ax.grid(alpha=0.3)
    ax.legend()
    return ax


def plot_roc(systems: Mapping[str, ScoreSet], *, ax: Axes | None = None) -> Axes:
    """ROC curves (true accept rate against FAR on a log axis), with AUC in the legend.

    The log FAR axis is the biometric convention: operating points of interest
    lie at FAR of 0.1 % or below, which a linear axis squeezes against zero.

    Raises:
        ValueError: If ``systems`` is empty.
    """
    _require_systems(systems)
    ax = _axes(ax)
    for name, scores in systems.items():
        curve = det_curve(scores)
        ax.plot(curve.far, 1 - curve.frr, label=f"{name} (AUC = {roc_auc(scores):.4f})")
    ax.set_xscale("log", nonpositive="clip")
    ax.set_xlim(_ROC_MIN_FAR, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("FAR (false accept rate)")
    ax.set_ylabel("TAR = 1 - FRR (true accept rate)")
    ax.set_title("ROC curve")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    return ax


def plot_score_distributions(
    scores: ScoreSet,
    *,
    threshold: float | None = None,
    bins: int = 50,
    ax: Axes | None = None,
) -> Axes:
    """Histograms of genuine and impostor scores on a shared grid.

    The overlap of the two histograms is where errors come from; marking a
    threshold shows which side of it each error falls on.

    Raises:
        ValueError: If ``bins`` is not positive.
    """
    if bins < 1:
        raise ValueError(f"bins must be positive, got {bins}")
    ax = _axes(ax)
    low = float(min(np.min(scores.genuine), np.min(scores.impostor)))
    high = float(max(np.max(scores.genuine), np.max(scores.impostor)))
    edges = np.linspace(low, high, bins + 1).tolist()
    ax.hist(
        scores.genuine,
        bins=edges,
        density=True,
        alpha=0.6,
        color="tab:green",
        label=f"Genuine (n={scores.genuine.size})",
    )
    ax.hist(
        scores.impostor,
        bins=edges,
        density=True,
        alpha=0.6,
        color="tab:red",
        label=f"Impostor (n={scores.impostor.size})",
    )
    if threshold is not None:
        ax.axvline(threshold, color="black", linestyle="--", label=f"Threshold {threshold:.3f}")
    ax.set_xlabel("Similarity score")
    ax.set_ylabel("Density")
    ax.set_title("Score distributions")
    ax.grid(alpha=0.3)
    ax.legend()
    return ax
