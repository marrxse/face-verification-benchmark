"""Open-set identification (1:N search) metrics, following ISO/IEC 19795-1.

In a 1:N search a probe is compared with every one of ``N`` enrolled
identities, and the system raises an alarm if the best score reaches the
threshold. Two errors matter:

* **FPIR** (false positive identification rate): share of *non-mated* probes,
  people who are not enrolled, whose best score still reaches the threshold.
  This is the "false alarm" rate, and it grows with the gallery size.
* **FNIR** (false negative identification rate): share of *mated* probes whose
  own enrolment is not returned in first place at or above the threshold.

Galleries of growing size are evaluated as prefixes of one ordered gallery,
so a single similarity matrix and a running maximum give the best score for
every gallery size at once.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

__all__ = [
    "best_other_running_max",
    "cumulative_match_characteristic",
    "false_negative_identification_rate",
    "mate_rank",
    "rate_at_or_above",
    "running_max",
    "threshold_for_miss_rate",
    "threshold_for_rate",
]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def running_max(similarities: npt.ArrayLike) -> FloatArray:
    """Best score of each probe within the first ``n`` gallery entries, for every ``n``.

    Args:
        similarities: ``(probes, gallery)`` matrix of similarity scores.

    Returns:
        Matrix of the same shape: column ``n - 1`` holds each probe's best
        score against a gallery of the first ``n`` entries.

    Raises:
        ValueError: If ``similarities`` is not a 2-D matrix.
    """
    matrix = np.asarray(similarities, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"similarities must be a 2-D matrix, got {matrix.ndim}-D")
    result: FloatArray = np.maximum.accumulate(matrix, axis=1)
    return result


def best_other_running_max(similarities: npt.ArrayLike, mate_index: npt.ArrayLike) -> FloatArray:
    """Like :func:`running_max`, but ignoring each probe's own gallery entry.

    Used for mated probes: a probe is found only if its true identity scores
    higher than every *other* enrolled identity.

    Args:
        similarities: ``(probes, gallery)`` matrix of similarity scores.
        mate_index: For each probe, the column of its own enrolment.

    Returns:
        Running maximum over the other entries; ``-inf`` where no other entry
        has been seen yet.

    Raises:
        ValueError: If shapes disagree or a mate index lies outside the gallery.
    """
    matrix = np.array(similarities, dtype=np.float64)  # a copy: it is modified below
    mates = np.asarray(mate_index, dtype=np.int64)
    if matrix.ndim != 2 or mates.shape != (matrix.shape[0],):
        raise ValueError("need a 2-D matrix and one mate index per probe")
    if np.any((mates < 0) | (mates >= matrix.shape[1])):
        raise ValueError("mate index outside the gallery")
    matrix[np.arange(mates.size), mates] = -np.inf
    return running_max(matrix)


def rate_at_or_above(scores: npt.ArrayLike, thresholds: npt.ArrayLike) -> FloatArray:
    """Share of scores that reach each threshold (``score >= threshold``).

    Applied to non-mated comparisons this is the FMR; applied to the best
    scores of non-mated searches it is the FPIR.

    Raises:
        ValueError: If ``scores`` is empty.
    """
    ordered = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    if ordered.size == 0:
        raise ValueError("need at least one score")
    cut = np.asarray(thresholds, dtype=np.float64)
    below = np.searchsorted(ordered, cut, side="left")
    rates: FloatArray = (ordered.size - below) / ordered.size
    return rates


def _weights(values: FloatArray, weights: npt.ArrayLike | None) -> FloatArray:
    """One non-negative weight per score; equal weights when none are given."""
    if weights is None:
        return np.ones_like(values)
    mass = np.asarray(weights, dtype=np.float64).ravel()
    if mass.shape != values.shape or not np.all(np.isfinite(mass)) or np.any(mass < 0):
        raise ValueError("need one non-negative weight per score")
    return mass


def threshold_for_rate(
    scores: npt.ArrayLike,
    target: float,
    *,
    weights: npt.ArrayLike | None = None,
    total_weight: float | None = None,
) -> float:
    """Lowest threshold at which at most ``target`` of the scores reach it.

    For example, with the best scores of non-mated searches and
    ``target=0.01`` this gives the threshold that keeps FPIR at or below 1 %.

    Args:
        scores: Scores to be kept mostly below the threshold.
        target: Largest allowed share of scores at or above the threshold.
        weights: Optional non-negative weight of each score, e.g. how often a
            person was drawn in a bootstrap resample; equal weights by default.
        total_weight: Weight of the whole population when ``scores`` holds
            only its upper tail (the threshold then must fall inside the tail);
            the sum of ``weights`` by default.

    Raises:
        ValueError: If ``target`` is outside [0, 1], ``scores`` is empty,
            weights are misaligned or negative, or ``total_weight`` is smaller
            than the weights given.
    """
    if not 0.0 <= target <= 1.0:
        raise ValueError(f"target must be within [0, 1], got {target}")
    values = np.asarray(scores, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("need at least one score")
    mass = _weights(values, weights)
    total = float(mass.sum()) if total_weight is None else total_weight
    if not np.isfinite(total) or total < mass.sum() * (1 - 1e-12):
        raise ValueError("total_weight is smaller than the weights given")
    order = np.argsort(values, kind="stable")[::-1]
    descending, carried = values[order], np.cumsum(mass[order])
    # How many of the highest scores fit into the budget; the next one is rejected.
    allowed = int(np.searchsorted(carried, target * total * (1 + 1e-12), side="right"))
    if allowed >= descending.size:
        return -np.inf
    # Just above the first score that must be rejected; ties are rejected too.
    return float(np.nextafter(descending[allowed], np.inf))


def threshold_for_miss_rate(
    mate_scores: npt.ArrayLike, target: float, *, weights: npt.ArrayLike | None = None
) -> float:
    """Highest threshold at which at most ``target`` of the mated scores fall below it.

    In a search where an operator reviews every candidate at or above the
    threshold, this keeps the share of searches whose true identity is not
    on the list at or below ``target``.

    Args:
        mate_scores: Score of each search's true identity.
        target: Largest allowed share of mated scores below the threshold.
        weights: Optional non-negative weight of each score; equal by default.

    Raises:
        ValueError: If ``target`` is outside [0, 1], ``mate_scores`` is empty,
            or the weights are misaligned or negative.
    """
    if not 0.0 <= target <= 1.0:
        raise ValueError(f"target must be within [0, 1], got {target}")
    values = np.asarray(mate_scores, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("need at least one score")
    mass = _weights(values, weights)
    order = np.argsort(values, kind="stable")
    ascending, carried = values[order], np.cumsum(mass[order])
    # How many of the lowest scores may be missed; the next one sets the threshold.
    allowed = int(np.searchsorted(carried, target * carried[-1] * (1 + 1e-12), side="right"))
    if allowed >= ascending.size:
        return np.inf
    return float(ascending[allowed])


def mate_rank(similarities: npt.ArrayLike, mate_index: npt.ArrayLike) -> IntArray:
    """Position of each probe's own enrolment in its ranked candidate list (1 = first).

    Other entries that score as high as the mate are placed before it, so a tie
    never flatters the system.

    Args:
        similarities: ``(probes, gallery)`` matrix of similarity scores.
        mate_index: For each probe, the column of its own enrolment.

    Raises:
        ValueError: If shapes disagree or a mate index lies outside the gallery.
    """
    matrix = np.asarray(similarities, dtype=np.float64)
    mates = np.asarray(mate_index, dtype=np.int64)
    if matrix.ndim != 2 or mates.shape != (matrix.shape[0],):
        raise ValueError("need a 2-D matrix and one mate index per probe")
    if np.any((mates < 0) | (mates >= matrix.shape[1])):
        raise ValueError("mate index outside the gallery")
    own = matrix[np.arange(mates.size), mates]
    ranks: IntArray = (matrix >= own[:, np.newaxis]).sum(axis=1).astype(np.int64)
    return ranks  # the mate itself counts once, so the best rank is 1


def cumulative_match_characteristic(ranks: npt.ArrayLike, max_rank: int) -> FloatArray:
    """Share of searches whose mate is within the first ``k`` candidates, for k = 1..max_rank.

    Raises:
        ValueError: If ``ranks`` is empty or holds ranks below 1, or ``max_rank`` < 1.
    """
    values = np.asarray(ranks, dtype=np.int64).ravel()
    if values.size == 0:
        raise ValueError("need at least one rank")
    if np.any(values < 1):
        raise ValueError("ranks start at 1")
    if max_rank < 1:
        raise ValueError(f"max_rank must be at least 1, got {max_rank}")
    counts = np.bincount(np.minimum(values, max_rank + 1), minlength=max_rank + 2)
    curve: FloatArray = np.cumsum(counts[1 : max_rank + 1]) / values.size
    return curve


def false_negative_identification_rate(
    mate_scores: npt.ArrayLike,
    best_other_scores: npt.ArrayLike,
    thresholds: npt.ArrayLike,
) -> FloatArray:
    """FNIR: share of mated probes not returned in first place at or above the threshold.

    A probe counts as found only if its mate scores at least the threshold and
    strictly higher than every other enrolled identity; a tie is a miss.

    Raises:
        ValueError: If the two score arrays differ in length or are empty.
    """
    mate = np.asarray(mate_scores, dtype=np.float64)
    other = np.asarray(best_other_scores, dtype=np.float64)
    if mate.shape != other.shape or mate.ndim != 1:
        raise ValueError("mate_scores and best_other_scores must be 1-D and of the same length")
    if mate.size == 0:
        raise ValueError("need at least one mated probe")
    cut = np.asarray(thresholds, dtype=np.float64)
    ranked_first = mate > other
    found = (mate[np.newaxis, :] >= cut[:, np.newaxis]) & ranked_first[np.newaxis, :]
    rates: FloatArray = 1.0 - found.mean(axis=1)
    return rates
