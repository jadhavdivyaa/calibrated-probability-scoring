# Technical Report: Probability Calibration for Risk-Sensitive Decision-Making

## 1. Executive Summary
High-performing classifiers frequently excel at **discrimination** (ranking positive cases above negative cases, measured by ROC-AUC) while failing at **calibration** (producing probability estimates that match real-world event frequencies). In this study, we evaluated three model families—**Logistic Regression**, **Random Forest**, and **Gradient Boosting**—before and after applying **Platt Scaling (Sigmoid)** and **Isotonic Regression**.

Post-hoc calibration reduced **Expected Calibration Error (ECE)** by up to **80%** (from `0.0842` to `0.0167` for Random Forest) while preserving discriminatory power (ROC-AUC ~`0.935`).

---

## 2. Methodology & Experimental Design
To prevent data leakage and overfitting of the calibration mapping, the dataset ($N = 12,000$, 25% positive prevalence, non-linear cluster structure) was partitioned using stratified splitting into three disjoint subsets:
1. **Training Set (60%, $n = 7,200$):** Used exclusively to fit the base classifiers.
2. **Calibration Set (20%, $n = 2,400$):** Held-out split used to fit post-hoc calibration curves (`cv="prefit"`).
3. **Test Set (20%, $n = 2,400$):** Unseen evaluation split for computing final metrics and reliability diagrams.

### Evaluation Metrics
* **Expected Calibration Error (ECE):** Weighted average of the absolute difference between empirical positive frequency and mean predicted probability across 10 equal-width bins.
* **Brier Score:** Mean squared error between predicted probabilities and binary outcomes; captures both calibration and refinement.
* **Log Loss (Cross-Entropy):** Strictly proper scoring rule that heavily penalizes confident yet wrong predictions.
* **ROC-AUC:** Measures pure ranking ability independent of probability scaling.

---

## 3. Empirical Findings

### A. Uncalibrated Model Behavior
* **Random Forest (`ECE = 0.0842`):** Exhibited the classic **sigmoid-shaped distortion** in its reliability diagram. Because bagging averages predictions across trees, variance pushes extreme probabilities away from `0.0` and `1.0` toward the center (under-confident near extremes, over-confident in mid-ranges).
* **Gradient Boosting (`ECE = 0.0375`):** Stronger native calibration than Random Forest because boosting directly optimizes log-loss, though noticeable mid-range miscalibration remained between `0.50` and `0.80`.
* **Logistic Regression (`ECE = 0.0611`):** Because the underlying data had non-linear multi-cluster interactions, the linear decision boundary underfit the true log-odds (`ROC-AUC = 0.7858`), creating systematic calibration drift in upper probability bins.

### B. Impact of Calibration Techniques
* **Platt Scaling (Parametric Sigmoid):** Fit a 2-parameter logistic curve to the uncalibrated scores. It reduced Random Forest ECE from `0.0842` to `0.0186` (-77.9%) and lowered Log Loss from `0.2954` to `0.2563` without changing ROC-AUC (`0.9348`). Because it is monotonic and parametric, it avoided overfitting extreme probability bins.
* **Isotonic Regression (Non-Parametric Step Function):** Achieved the lowest ECE across all three model families (`0.0167` on Random Forest, `0.0169` on Gradient Boosting, `0.0232` on Logistic Regression). Notably, it even corrected non-linear bias in Logistic Regression. However, because isotonic regression is step-wise and flexible, it can occasionally assign exact `0.0` or `1.0` probabilities on small calibration sets, causing slight Log Loss spikes (`0.2990` vs. `0.2563`).

---

## 4. Why Calibration Matters in Real-World Decision-Making
In operational machine learning, predictions rarely stop at binary classification; they feed downstream economic or clinical formulas:

1. **Expected Value & Cost-Sensitive Thresholding:**
   In fraud prevention or credit underwriting, a decision rule triggers intervention when $P(\text{event}) \times \text{Loss} > \text{Intervention Cost}$. If a Random Forest outputs `0.30` when the true default rate is `0.55`, the institution severely underestimates expected loss.
2. **Clinical Risk Communication:**
   In medical diagnostics, a predicted `20%` risk of disease carries vastly different clinical protocol than a `5%` risk. Uncalibrated ensemble scores mislead clinicians and patients even when ROC-AUC exceeds `0.93`.
3. **Model Blending & Multi-Stage Pipelines:**
   When combining outputs from heterogeneous models (e.g., an ad click-through rate predictor multiplied by conversion value), uncalibrated probabilities distort downstream expected revenue calculations.

---

## 5. Practical Recommendations
* **Always hold out a dedicated calibration set** (or use out-of-fold cross-validation via `CalibratedClassifierCV(cv=5)`)—never calibrate on training data.
* **Choose Platt Scaling** when calibration data is limited ($< 1,000$ samples) or when Log Loss stability near `0` and `1` is critical.
* **Choose Isotonic Regression** when calibration data is abundant ($> 2,000$ samples) and the base model exhibits non-sigmoid distortion (such as underfit linear models or boosted trees).
