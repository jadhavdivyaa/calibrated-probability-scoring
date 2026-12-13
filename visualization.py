"""Visualization utilities for reliability diagrams and probability distributions."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve


def plot_calibration_comparison(
    y_true: np.ndarray,
    model_probs: dict[str, dict[str, np.ndarray]],
    output_path: str,
    n_bins: int = 10,
) -> None:
    """Plot side-by-side reliability diagrams and prediction histograms.

    Args:
        y_true: Binary ground-truth labels.
        model_probs: Nested dictionary mapping model names to dictionaries of
            variant names ('Uncalibrated', 'Platt Scaling', 'Isotonic Regression')
            and predicted probabilities.
        output_path: File path to save the resulting PNG figure.
        n_bins: Number of bins for calibration curves.
    """
    n_models = len(model_probs)
    fig, axes = plt.subplots(
        2, n_models, figsize=(6 * n_models, 9), gridspec_kw={"height_ratios": [2.2, 1]}
    )
    if n_models == 1:
        axes = axes.reshape(2, 1)

    colors = {
        "Uncalibrated": "#d95f02",
        "Platt Scaling (Sigmoid)": "#1b9e77",
        "Isotonic Regression": "#7570b3",
    }
    markers = {
        "Uncalibrated": "o",
        "Platt Scaling (Sigmoid)": "s",
        "Isotonic Regression": "^",
    }

    for col_idx, (model_name, variants) in enumerate(model_probs.items()):
        ax_cal = axes[0, col_idx]
        ax_hist = axes[1, col_idx]

        # Perfect calibration reference line
        ax_cal.plot([0, 1], [0, 1], linestyle="--", color="#444444", label="Perfectly Calibrated")

        for variant_name, probs in variants.items():
            prob_true, prob_pred = calibration_curve(
                y_true, probs, n_bins=n_bins, strategy="uniform"
            )
            color = colors.get(variant_name, None)
            marker = markers.get(variant_name, "o")

            ax_cal.plot(
                prob_pred,
                prob_true,
                marker=marker,
                linewidth=2,
                markersize=6,
                color=color,
                label=variant_name,
            )

            ax_hist.hist(
                probs,
                bins=20,
                range=(0, 1),
                histtype="step",
                linewidth=2,
                color=color,
                label=variant_name,
            )

        ax_cal.set_title(f"{model_name}\nReliability Diagram", fontsize=12, fontweight="bold")
        ax_cal.set_xlabel("Mean Predicted Probability", fontsize=10)
        if col_idx == 0:
            ax_cal.set_ylabel("Fraction of Positives (Empirical Frequency)", fontsize=10)
        ax_cal.set_xlim([0.0, 1.0])
        ax_cal.set_ylim([0.0, 1.0])
        ax_cal.grid(True, linestyle=":", alpha=0.6)
        ax_cal.legend(loc="upper left", frameon=True, fontsize=9)

        ax_hist.set_title(f"{model_name} — Score Distribution", fontsize=11)
        ax_hist.set_xlabel("Predicted Probability", fontsize=10)
        if col_idx == 0:
            ax_hist.set_ylabel("Sample Count", fontsize=10)
        ax_hist.set_xlim([0.0, 1.0])
        ax_hist.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
