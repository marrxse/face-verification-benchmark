"""Uncertainty estimates and analytical models for evaluation results."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from fvbench.metrics import ScoreSet

__all__ = [
    "ConfidenceInterval",
    "bootstrap_ci",
    "expected_identification_far",
    "cluster_bootstrap_proportion",
    "paired_bootstrap_difference",
]

Statistic = Callable[[ScoreSet], float]


@dataclass(frozen=True)
class ConfidenceInterval:
    """Point estimate with a two-sided percentile confidence interval."""

    estimate: float
    low: float
    high: float
    confidence: float


def bootstrap_ci(
    scores: ScoreSet,
    statistic: Statistic,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int | None = None,
) -> ConfidenceInterval:
    """Percentile bootstrap confidence interval for any score-based metric.

    Genuine and impostor scores are resampled independently with replacement.
    This assumes comparisons are independent. When several comparisons share
    a subject, resampling subjects instead gives wider, more honest intervals.
    With very few scores the interval can collapse to a single value, which
    signals too little data rather than certainty.

    Args:
        scores: Observed genuine and impostor scores.
        statistic: Function of a ``ScoreSet`` returning a number, e.g.
            ``roc_auc`` or ``lambda s: eer(s).far``.
        n_resamples: Number of bootstrap resamples.
        confidence: Coverage of the interval, strictly between 0 and 1.
        seed: Seed for reproducible results.

    Returns:
        The statistic on the original data and its confidence interval.

    Raises:
        ValueError: If ``n_resamples`` or ``confidence`` is out of range.
    """
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence}")

    rng = np.random.default_rng(seed)
    n_genuine, n_impostor = scores.genuine.size, scores.impostor.size
    replicates = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        resample = ScoreSet(
            genuine=scores.genuine[rng.integers(0, n_genuine, n_genuine)],
            impostor=scores.impostor[rng.integers(0, n_impostor, n_impostor)],
        )
        replicates[i] = statistic(resample)

    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(replicates, [tail, 1.0 - tail])
    return ConfidenceInterval(
        estimate=float(statistic(scores)),
        low=float(low),
        high=float(high),
        confidence=confidence,
    )


def expected_identification_far(
    single_far: float, gallery_size: int | npt.NDArray[np.integer]
) -> float | npt.NDArray[np.float64]:
    """Expected false-alarm rate of a 1:N search, given the 1:1 FAR.

    An impostor probe raises a false alarm if it matches *any* of ``N``
    gallery entries. Treating comparisons as independent:
    ``FAR_N = 1 - (1 - FAR_1) ** N``, which is close to ``N * FAR_1`` while
    the product is small. Real galleries often deviate from this model
    (look-alikes, duplicates, demographic clustering), which is exactly what
    an empirical FAR(N) experiment should check.

    Raises:
        ValueError: If ``single_far`` is outside [0, 1] or a gallery size is < 1.
    """
    if not 0.0 <= single_far <= 1.0:
        raise ValueError(f"single_far must be within [0, 1], got {single_far}")
    sizes = np.asarray(gallery_size)
    if not np.issubdtype(sizes.dtype, np.integer):
        raise ValueError(f"gallery_size must be an integer, got dtype {sizes.dtype}")
    if np.any(sizes < 1):
        raise ValueError("gallery_size must be at least 1")
    if single_far == 1.0:
        far = np.ones(sizes.shape, dtype=np.float64)
    else:
        # log1p/expm1 keep precision when single_far is tiny.
        far = -np.expm1(sizes * np.log1p(-single_far))
    return float(far) if far.ndim == 0 else far.astype(np.float64)


def paired_bootstrap_difference(
    genuine: npt.ArrayLike,
    first: npt.ArrayLike,
    second: npt.ArrayLike,
    statistic: Statistic,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int | None = None,
) -> ConfidenceInterval:
    """Confidence interval for ``statistic(second) - statistic(first)`` on the same pairs.

    Use it to ask whether a change (an image defect, another model, a new
    threshold policy) really moves a metric, or whether the difference is
    sampling noise. Both conditions score the *same* pairs, so each bootstrap
    resample draws pair indices once and applies them to both conditions.
    Pair-to-pair variation then cancels out, which gives much narrower
    intervals than comparing two independent intervals. Resampling is
    stratified: genuine and impostor pairs are drawn separately.

    If the interval excludes zero, the difference is unlikely to be noise at the
    chosen confidence level.

    Args:
        genuine: Boolean ground truth per pair.
        first: Scores per pair in the reference condition.
        second: Scores per pair in the compared condition, aligned with ``first``.
        statistic: Metric of a ``ScoreSet``, e.g. ``lambda s: eer(s).far``.
        n_resamples: Number of bootstrap resamples.
        confidence: Coverage of the interval, strictly between 0 and 1.
        seed: Seed for reproducible results.

    Raises:
        ValueError: If the arrays differ in length or the parameters are out of range.
    """
    labels = np.asarray(genuine, dtype=bool)
    reference = np.asarray(first, dtype=np.float64)
    compared = np.asarray(second, dtype=np.float64)
    if not labels.shape == reference.shape == compared.shape:
        raise ValueError("genuine, first and second must have the same length")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence}")

    def difference(index: npt.NDArray[np.intp]) -> float:
        mask = labels[index]
        before = ScoreSet(reference[index][mask], reference[index][~mask])
        after = ScoreSet(compared[index][mask], compared[index][~mask])
        return statistic(after) - statistic(before)

    genuine_index = np.flatnonzero(labels)
    impostor_index = np.flatnonzero(~labels)
    rng = np.random.default_rng(seed)
    replicates = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        index = np.concatenate(
            [
                rng.choice(genuine_index, genuine_index.size),
                rng.choice(impostor_index, impostor_index.size),
            ]
        )
        replicates[i] = difference(index)

    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(replicates, [tail, 1.0 - tail])
    everything = np.arange(labels.size)
    return ConfidenceInterval(
        estimate=float(difference(everything)),
        low=float(low),
        high=float(high),
        confidence=confidence,
    )


def cluster_bootstrap_proportion(
    events: npt.ArrayLike,
    trials: npt.ArrayLike,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int | None = None,
) -> ConfidenceInterval:
    """Confidence interval for a proportion when trials come in clusters, e.g. per person.

    When the same person is searched many times, their trials are not
    independent: a person who resembles someone enrolled raises alarms again
    and again. Resampling *people* (clusters) with replacement, and then
    dividing their pooled events by their pooled trials, keeps that
    dependence and gives an honest interval. With one trial per cluster it
    reduces to the ordinary bootstrap of a binomial proportion. With no
    events at all the interval collapses to zero, which signals too little
    data rather than certainty.

    Args:
        events: Number of events (e.g. false alarms) for each cluster.
        trials: Number of trials (e.g. searches) for each cluster, at least 1.
        n_resamples: Number of bootstrap resamples.
        confidence: Coverage of the interval, strictly between 0 and 1.
        seed: Seed for reproducible results.

    Raises:
        ValueError: If counts are misaligned, empty or impossible, or the
            parameters are out of range.
    """
    hits = np.asarray(events, dtype=np.int64)
    counts = np.asarray(trials, dtype=np.int64)
    if hits.shape != counts.shape or hits.ndim != 1:
        raise ValueError("events and trials must be 1-D and of the same length")
    if hits.size == 0:
        raise ValueError("need at least one cluster")
    if np.any(counts < 1):
        raise ValueError("every cluster needs at least one trial")
    if np.any((hits < 0) | (hits > counts)):
        raise ValueError("events must be between 0 and the number of trials")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be at least 1, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence}")

    rng = np.random.default_rng(seed)
    picks = rng.multinomial(hits.size, np.full(hits.size, 1 / hits.size), size=n_resamples)
    resampled = (picks @ hits).astype(np.float64) / (picks @ counts)
    tail = (1 - confidence) / 2
    low, high = np.quantile(resampled, [tail, 1 - tail])
    return ConfidenceInterval(
        estimate=int(hits.sum()) / int(counts.sum()),
        low=float(low),
        high=float(high),
        confidence=confidence,
    )
