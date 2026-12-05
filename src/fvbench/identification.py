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
    "false_negative_identification_rate",
    "rate_at_or_above",
    "running_max",
    "threshold_for_rate",
]

FloatArray = npt.NDArray[np.float64]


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


def threshold_for_rate(scores: npt.ArrayLike, target: float) -> float:
    """Lowest threshold at which at most ``target`` of the scores reach it.

    For example, with the best scores of non-mated searches and
    ``target=0.01`` this gives the threshold that keeps FPIR at or below 1 %.

    Raises:
        ValueError: If ``target`` is outside [0, 1] or ``scores`` is empty.
    """
    if not 0.0 <= target <= 1.0:
        raise ValueError(f"target must be within [0, 1], got {target}")
    descending = np.sort(np.asarray(scores, dtype=np.float64).ravel())[::-1]
    if descending.size == 0:
        raise ValueError("need at least one score")
    allowed = int(np.floor(target * descending.size))
    if allowed >= descending.size:
        return -np.inf
    # Just above the first score that must be rejected; ties are rejected too.
    return float(np.nextafter(descending[allowed], np.inf))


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
