"""Error rates and summary metrics for biometric verification.

Conventions used throughout the package:

* A *genuine* comparison pairs two samples of the same person, an *impostor*
  comparison pairs samples of different people.
* A higher score means "more similar". A comparison is **accepted** when
  ``score >= threshold``.
* ``FAR(t)`` is the share of impostor comparisons accepted at threshold ``t``,
  ``FRR(t)`` is the share of genuine comparisons rejected at ``t``. At the
  single-comparison level ISO/IEC 19795-1 calls these FMR and FNMR.

All functions are pure: they never modify their inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

__all__ = [
    "ErrorRates",
    "OperatingPoint",
    "ScoreSet",
    "det_curve",
    "eer",
    "error_rates",
    "frr_at_far",
    "operating_point",
    "roc_auc",
]


def _as_scores(values: npt.ArrayLike, name: str) -> FloatArray:
    array = np.array(values, dtype=np.float64, copy=True)
    if array.ndim != 1:
        raise ValueError(f"{name} scores must be one-dimensional, got shape {array.shape}")
    if array.size == 0:
        raise ValueError(f"{name} scores are empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} scores contain NaN or infinite values")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class ScoreSet:
    """Similarity scores of genuine and impostor comparisons.

    Inputs are copied, validated and stored as read-only ``float64`` arrays,
    so a ``ScoreSet`` can be shared safely between computations.

    Attributes:
        genuine: Scores of same-person comparisons.
        impostor: Scores of different-person comparisons.
    """

    genuine: FloatArray
    impostor: FloatArray
    _sorted_genuine: FloatArray = field(init=False, repr=False, compare=False)
    _sorted_impostor: FloatArray = field(init=False, repr=False, compare=False)

    def __init__(self, genuine: npt.ArrayLike, impostor: npt.ArrayLike) -> None:
        genuine_array = _as_scores(genuine, "genuine")
        impostor_array = _as_scores(impostor, "impostor")
        object.__setattr__(self, "genuine", genuine_array)
        object.__setattr__(self, "impostor", impostor_array)
        object.__setattr__(self, "_sorted_genuine", np.sort(genuine_array))
        object.__setattr__(self, "_sorted_impostor", np.sort(impostor_array))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ScoreSet):
            return NotImplemented
        return bool(
            np.array_equal(self.genuine, other.genuine)
            and np.array_equal(self.impostor, other.impostor)
        )

    __hash__ = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ErrorRates:
    """FAR and FRR evaluated at a sequence of thresholds (all arrays align)."""

    thresholds: FloatArray
    far: FloatArray
    frr: FloatArray


@dataclass(frozen=True)
class OperatingPoint:
    """A single decision threshold together with the error rates it yields."""

    threshold: float
    far: float
    frr: float


def _rates(scores: ScoreSet, thresholds: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Vectorised FAR/FRR via binary search on pre-sorted scores: O((n + m) log n)."""
    rejected_impostors = np.searchsorted(scores._sorted_impostor, thresholds, side="left")
    rejected_genuine = np.searchsorted(scores._sorted_genuine, thresholds, side="left")
    far = 1.0 - rejected_impostors / scores.impostor.size
    frr = rejected_genuine / scores.genuine.size
    return far.astype(np.float64), frr.astype(np.float64)


def error_rates(scores: ScoreSet, thresholds: npt.ArrayLike) -> ErrorRates:
    """Compute FAR and FRR at the given thresholds.

    Args:
        scores: Genuine and impostor scores.
        thresholds: Finite decision thresholds, in any order.

    Returns:
        Error rates aligned with ``thresholds``.

    Raises:
        ValueError: If any threshold is NaN or infinite.
    """
    grid = np.array(thresholds, dtype=np.float64, ndmin=1)
    if not np.all(np.isfinite(grid)):
        raise ValueError("thresholds must be finite")
    far, frr = _rates(scores, grid)
    return ErrorRates(thresholds=grid, far=far, frr=frr)


def det_curve(scores: ScoreSet) -> ErrorRates:
    """Return every distinct operating point of the system, sorted by threshold.

    Thresholds are all distinct observed scores plus one value just above the
    maximum, so the curve runs from "accept everything" (FRR = 0) to
    "reject everything" (FAR = 0). Plot FAR against FRR on probit axes for a
    classic DET plot, or ``1 - FRR`` against FAR for a ROC curve.
    """
    observed = np.unique(np.concatenate([scores.genuine, scores.impostor]))
    reject_all = np.nextafter(observed[-1], np.inf)
    thresholds = np.append(observed, reject_all)
    far, frr = _rates(scores, thresholds)
    return ErrorRates(thresholds=thresholds, far=far, frr=frr)


def roc_auc(scores: ScoreSet) -> float:
    """Area under the ROC curve.

    Computed exactly as the Mann-Whitney statistic: the probability that a
    random genuine score exceeds a random impostor score, counting ties as one
    half. Runs in O((n + m) log m).
    """
    below = np.searchsorted(scores._sorted_impostor, scores.genuine, side="left")
    below_or_equal = np.searchsorted(scores._sorted_impostor, scores.genuine, side="right")
    wins = below.sum() + 0.5 * (below_or_equal - below).sum()
    return float(wins / (scores.genuine.size * scores.impostor.size))


def eer(scores: ScoreSet) -> OperatingPoint:
    """Equal error rate: the operating point where FAR equals FRR.

    FAR and FRR are step functions, so they rarely meet exactly at an observed
    score. The crossing is located between the two neighbouring operating
    points and found by linear interpolation of both the rates and the
    threshold. The result always lies between ``max_t min(FAR, FRR)`` and
    ``min_t max(FAR, FRR)``.

    Returns:
        Operating point with ``far == frr == EER``.
    """
    curve = det_curve(scores)
    # Non-increasing, starts at +1 (accept all) and ends at -1 (reject all),
    # so a crossing always exists and k >= 1.
    gap = curve.far - curve.frr
    k = int(np.argmax(gap <= 0))
    if gap[k] == 0:
        return OperatingPoint(
            threshold=float(curve.thresholds[k]),
            far=float(curve.far[k]),
            frr=float(curve.frr[k]),
        )

    alpha = gap[k - 1] / (gap[k - 1] - gap[k])
    rate = curve.far[k - 1] + alpha * (curve.far[k] - curve.far[k - 1])
    threshold = curve.thresholds[k - 1] + alpha * (curve.thresholds[k] - curve.thresholds[k - 1])
    return OperatingPoint(threshold=float(threshold), far=float(rate), frr=float(rate))


def operating_point(scores: ScoreSet, threshold: float) -> OperatingPoint:
    """FAR and FRR of the system at one fixed threshold."""
    rates = error_rates(scores, [threshold])
    return OperatingPoint(
        threshold=float(threshold), far=float(rates.far[0]), frr=float(rates.frr[0])
    )


def frr_at_far(scores: ScoreSet, target_far: float) -> OperatingPoint:
    """Lowest-FRR operating point whose FAR does not exceed ``target_far``.

    This is how vendors usually quote accuracy, e.g. "FRR at FAR = 0.1 %".
    Because FRR grows with the threshold, the best point is the lowest
    threshold that satisfies the FAR budget.

    Raises:
        ValueError: If ``target_far`` is not within [0, 1].
    """
    if not 0.0 <= target_far <= 1.0:
        raise ValueError(f"target_far must be within [0, 1], got {target_far}")
    curve = det_curve(scores)
    k = int(np.argmax(curve.far <= target_far))
    return OperatingPoint(
        threshold=float(curve.thresholds[k]),
        far=float(curve.far[k]),
        frr=float(curve.frr[k]),
    )
