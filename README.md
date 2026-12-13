# Calibrated Probability Scoring Model

A modular machine learning pipeline demonstrating how to transform raw classifier outputs into **well-calibrated probability estimates** using **Platt Scaling (Sigmoid)** and **Isotonic Regression**.

---

## Project Structure

```text
calibrated-probability-scoring/
├── src/
│   ├── __init__.py
│   ├── metrics.py               # Expected Calibration Error (ECE), Brier Score, Log Loss, ROC-AUC
│   ├── visualization.py         # Side-by-side reliability diagrams and score distribution histograms
│   └── train_and_calibrate.py   # End-to-end training, post-hoc calibration, and evaluation pipeline
├── notebooks/
│   └── calibration_walkthrough.ipynb  # Interactive exploration and visual walkthrough
├── reports/
│   ├── calibration_report.md    # Technical findings and decision-making analysis
│   ├── calibration_metrics.csv  # Benchmark metrics across models and calibration methods
│   └── figures/
│       └── calibration_comparison.png  # Reliability diagrams & probability histograms
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Training & Calibration Pipeline
```bash
python -m src.train_and_calibrate
```
This script trains three classifiers (**Logistic Regression**, **Random Forest**, and **Gradient Boosting**) on a 60% training split, fits post-hoc calibrators on a held-out 20% calibration split, evaluates performance on an unseen 20% test split, and outputs updated metrics and figures to `reports/`.

---

## Key Results Summary

| Model | Calibration Method | ROC-AUC | Brier Score ↓ | Log Loss ↓ | ECE ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Uncalibrated | 0.7858 | 0.1342 | 0.4454 | 0.0611 |
| **Logistic Regression** | Platt Scaling (Sigmoid) | 0.7858 | 0.1334 | 0.4467 | 0.0540 |
| **Logistic Regression** | Isotonic Regression | 0.7873 | 0.1300 | 0.4355 | **0.0232** |
| **Random Forest** | Uncalibrated | 0.9348 | 0.0839 | 0.2954 | 0.0842 |
| **Random Forest** | Platt Scaling (Sigmoid) | 0.9348 | **0.0733** | **0.2563** | 0.0186 |
| **Random Forest** | Isotonic Regression | 0.9329 | 0.0736 | 0.2990 | **0.0167** |
| **Gradient Boosting** | Uncalibrated | 0.9358 | 0.0759 | 0.2643 | 0.0375 |
| **Gradient Boosting** | Platt Scaling (Sigmoid) | 0.9358 | 0.0746 | 0.2594 | 0.0196 |
| **Gradient Boosting** | Isotonic Regression | 0.9347 | **0.0737** | 0.2969 | **0.0169** |

---

## Visual Comparison

![Calibration Comparison](reports/figures/calibration_comparison.png)

Read the full findings and business implications in [`reports/calibration_report.md`](reports/calibration_report.md).
