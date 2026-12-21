"""Uncertainty-weighted regression metrics used for model selection and reporting.

Every weighted metric derives its weights from the ``y_true`` it is given
(``y_true / ||y_true||_2``), so weights are recomputed for each cross-validation
fold and each evaluation set. Lesions with a higher uncertainty count more.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score


def uncertainty_weights(y_true: np.ndarray) -> np.ndarray:
    """Return ``y_true / ||y_true||_2``.

    If all values are zero the weights are undefined; uniform weights are used
    instead, so that the weighted metrics fall back to the unweighted ones.
    """

    y_true = np.asarray(y_true, dtype=float)
    if np.any(y_true < 0):
        raise ValueError("Uncertainty weighting requires non-negative uncertainty values.")
    norm = np.linalg.norm(y_true, ord=2)
    if norm == 0:
        return np.ones_like(y_true)
    return y_true / norm


def weighted_r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Uncertainty-weighted coefficient of determination (wR2)."""

    return float(r2_score(y_true, y_pred, sample_weight=uncertainty_weights(y_true)))


def weighted_mean_square_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Uncertainty-weighted mean squared error (wMSE)."""

    return float(mean_squared_error(y_true, y_pred, sample_weight=uncertainty_weights(y_true)))


def weighted_mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Uncertainty-weighted mean absolute error (wMAE)."""

    return float(mean_absolute_error(y_true, y_pred, sample_weight=uncertainty_weights(y_true)))


# name -> (function, greater_is_better)
METRICS = {
    "R2": (r2_score, True),
    "wR2": (weighted_r2_score, True),
    "MSE": (mean_squared_error, False),
    "wMSE": (weighted_mean_square_error, False),
    "MAE": (mean_absolute_error, False),
    "wMAE": (weighted_mean_absolute_error, False),
}


def scorers() -> dict:
    """Return scikit-learn scorers for all metrics. Error metrics are negated by scikit-learn."""

    return {name: make_scorer(function, greater_is_better=better) for name, (function, better) in METRICS.items()}


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, prefix: str, suffix: str = "") -> dict[str, float]:
    """Return every weighted and unweighted metric, named ``"<prefix> <metric><suffix>"``."""

    return {f"{prefix} {name}{suffix}": float(function(y_true, y_pred)) for name, (function, _) in METRICS.items()}
