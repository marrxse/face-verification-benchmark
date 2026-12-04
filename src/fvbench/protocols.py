"""Benchmark protocols that published results are reported with.

LFW-style datasets report *10-fold verification accuracy*: for each fold, the
threshold that maximises accuracy on the other nine folds is applied to the
held-out fold, and the mean and standard deviation over folds are reported.
It is the number papers quote, so computing it lets us check our pipeline
against published model accuracy. For deployment decisions, prefer the
error-rate metrics in :mod:`fvbench.metrics`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from fvbench.experiments.verification import PairScores

__all__ = ["KFoldAccuracy", "best_accuracy_threshold", "kfold_accuracy"]

_MIN_FOLDS = 2


@dataclass(frozen=True)
class KFoldAccuracy:
    """Mean and spread of held-out accuracy, with each fold's value and threshold."""

    mean: float
    std: float
    fold_accuracies: tuple[float, ...]
    thresholds: tuple[float, ...]


def best_accuracy_threshold(
    scores: npt.NDArray[np.float64], genuine: npt.NDArray[np.bool_]
) -> float:
    """Threshold (accept when ``score >= t``) with the highest accuracy on these pairs.

    Candidates are the midpoints between consecutive distinct scores plus one
    point below and one above all scores. Midpoints keep the chosen threshold in
    the middle of a gap rather than on the edge of the training data, which
    matters when the threshold is reused on held-out pairs. Evaluation is
    vectorised with binary search; ties go to the lowest threshold.
    """
    observed = np.unique(scores)
    candidates = np.concatenate(
        [
            [observed[0] - 1.0],
            (observed[:-1] + observed[1:]) / 2,
            [np.nextafter(observed[-1], np.inf)],
        ]
    )
    genuine_sorted = np.sort(scores[genuine])
    impostor_sorted = np.sort(scores[~genuine])
    accepted_genuine = genuine_sorted.size - np.searchsorted(genuine_sorted, candidates, "left")
    rejected_impostors = np.searchsorted(impostor_sorted, candidates, "left")
    return float(candidates[int(np.argmax(accepted_genuine + rejected_impostors))])


def kfold_accuracy(pairs: PairScores) -> KFoldAccuracy:
    """Held-out accuracy per fold, with thresholds tuned on the remaining folds.

    Raises:
        ValueError: If the pairs span fewer than two folds.
    """
    fold_ids = np.unique(pairs.folds)
    if fold_ids.size < _MIN_FOLDS:
        raise ValueError("k-fold accuracy needs at least two folds")

    accuracies, thresholds = [], []
    for fold in fold_ids:
        test = pairs.folds == fold
        threshold = best_accuracy_threshold(pairs.scores[~test], pairs.genuine[~test])
        accepted = pairs.scores[test] >= threshold
        accuracies.append(float(np.mean(accepted == pairs.genuine[test])))
        thresholds.append(threshold)

    return KFoldAccuracy(
        mean=float(np.mean(accuracies)),
        std=float(np.std(accuracies)),
        fold_accuracies=tuple(accuracies),
        thresholds=tuple(thresholds),
    )
