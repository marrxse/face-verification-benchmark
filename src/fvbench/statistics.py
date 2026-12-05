"""Uncertainty estimates and analytical models for evaluation results."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import numpy.typing as npt

from fvbench.metrics import ScoreSet

__all__ = [
    "ConfidenceInterval",
    "bootstrap_ci",
    "expected_identification_far",
    "paired_bootstrap_difference",
    "wilson_interval",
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


def wilson_interval(events: int, trials: int, *, confidence: float = 0.95) -> ConfidenceInterval:
    """Wilson score interval for a proportion such as FNIR (``events`` out of ``trials``).

    Unlike the plain ``p +- z * se`` interval it stays inside [0, 1] and gives
    a useful upper bound when no events were observed. It treats trials as
    independent, so it is optimistic when the same person is counted twice.

    Raises:
        ValueError: If ``trials`` < 1, ``events`` is outside [0, trials], or
            ``confidence`` is not strictly between 0 and 1.
    """
    if trials < 1:
        raise ValueError(f"trials must be at least 1, got {trials}")
    if not 0 <= events <= trials:
        raise ValueError(f"events must be within [0, {trials}], got {events}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence}")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    share = events / trials
    scale = 1 + z**2 / trials
    centre = (share + z**2 / (2 * trials)) / scale
    half = z * np.sqrt(share * (1 - share) / trials + z**2 / (4 * trials**2)) / scale
    return ConfidenceInterval(
        estimate=share,
        low=max(0.0, float(centre - half)),
        high=min(1.0, float(centre + half)),
        confidence=confidence,
    )
