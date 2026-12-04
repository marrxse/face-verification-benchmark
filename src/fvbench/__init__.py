"""fvbench: reproducible evaluation of face recognition systems."""

from fvbench.metrics import (
    ErrorRates,
    OperatingPoint,
    ScoreSet,
    det_curve,
    eer,
    error_rates,
    frr_at_far,
    operating_point,
    roc_auc,
)
from fvbench.statistics import ConfidenceInterval, bootstrap_ci, expected_identification_far

__all__ = [
    "ConfidenceInterval",
    "ErrorRates",
    "OperatingPoint",
    "ScoreSet",
    "bootstrap_ci",
    "det_curve",
    "eer",
    "error_rates",
    "expected_identification_far",
    "frr_at_far",
    "operating_point",
    "roc_auc",
]

__version__ = "0.1.0.dev0"
