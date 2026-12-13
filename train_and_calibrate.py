"""Main pipeline for training, calibrating, and evaluating probability scoring models."""

import os
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.metrics import evaluate_probabilities
from src.visualization import plot_calibration_comparison


def generate_dataset(random_state: int = 42):
    """Generate a realistic synthetic binary classification dataset (e.g., credit default / churn).

    Uses informative and redundant features with non-linear interactions to highlight
    probability distortion in uncalibrated tree-based ensembles.
    """
    X, y = make_classification(
        n_samples=12000,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        n_clusters_per_class=3,
        weights=[0.75, 0.25],
        flip_y=0.03,
        class_sep=0.9,
        random_state=random_state,
    )
    return X, y


def build_base_models(random_state: int = 42) -> dict:
    """Initialize baseline classification models."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=4,
            random_state=random_state,
        ),
    }


def run_experiment(output_dir: str = "reports") -> pd.DataFrame:
    """Execute full train / calibration / test workflow and save artifacts."""
    os.makedirs(f"{output_dir}/figures", exist_ok=True)

    # 1. Data Split: 60% Train, 20% Calibration, 20% Test (stratified)
    X, y = generate_dataset(random_state=42)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_train_full, y_train_full, test_size=0.25, stratify=y_train_full, random_state=42
    )

    models = build_base_models(random_state=42)
    results = []
    all_model_probs = {}

    for model_name, base_model in models.items():
        # Fit uncalibrated base model on training split
        base_model.fit(X_train, y_train)
        probs_uncal = base_model.predict_proba(X_test)[:, 1]

        # Post-hoc Calibration using dedicated held-out calibration set (prefit)
        platt_model = CalibratedClassifierCV(
            estimator=base_model, method="sigmoid", cv="prefit"
        )
        platt_model.fit(X_cal, y_cal)
        probs_platt = platt_model.predict_proba(X_test)[:, 1]

        isotonic_model = CalibratedClassifierCV(
            estimator=base_model, method="isotonic", cv="prefit"
        )
        isotonic_model.fit(X_cal, y_cal)
        probs_isotonic = isotonic_model.predict_proba(X_test)[:, 1]

        variants = {
            "Uncalibrated": probs_uncal,
            "Platt Scaling (Sigmoid)": probs_platt,
            "Isotonic Regression": probs_isotonic,
        }
        all_model_probs[model_name] = variants

        for variant_name, probs in variants.items():
            metrics = evaluate_probabilities(y_test, probs, n_bins=10)
            results.append(
                {
                    "Model": model_name,
                    "Calibration Method": variant_name,
                    **metrics,
                }
            )

    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{output_dir}/calibration_metrics.csv", index=False)

    plot_path = f"{output_dir}/figures/calibration_comparison.png"
    plot_calibration_comparison(y_test, all_model_probs, output_path=plot_path, n_bins=10)

    return results_df


if __name__ == "__main__":
    summary_df = run_experiment()
    print("\n=== Probability Calibration Evaluation Results ===")
    print(summary_df.to_string(index=False))
