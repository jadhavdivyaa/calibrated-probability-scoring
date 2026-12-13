"""Evaluation metrics for probability calibration and discrimination."""

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using equal-width bins.

    Args:
        y_true: Binary ground-truth labels (0 or 1).
        y_prob: Predicted probabilities for the positive class.
        n_bins: Number of equally spaced probability bins in [0, 1].

    Returns:
        Expected Calibration Error (lower is better).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total_samples = len(y_true)

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])
        else:
            mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])

        bin_count = np.sum(mask)
        if bin_count > 0:
            bin_accuracy = np.mean(y_true[mask])
            bin_confidence = np.mean(y_prob[mask])
            ece += (bin_count / total_samples) * np.abs(bin_accuracy - bin_confidence)

    return float(ece)


def evaluate_probabilities(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> dict:
    """Calculate key calibration and discrimination metrics.

    Args:
        y_true: Binary ground-truth labels.
        y_prob: Predicted positive-class probabilities.
        n_bins: Number of bins for ECE calculation.

    Returns:
        Dictionary containing ROC-AUC, Brier Score, Log Loss, and ECE.
    """
    return {
        "ROC-AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "Brier Score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "Log Loss": round(float(log_loss(y_true, y_prob)), 4),
        "ECE": round(compute_ece(y_true, y_prob, n_bins=n_bins), 4),
    }
