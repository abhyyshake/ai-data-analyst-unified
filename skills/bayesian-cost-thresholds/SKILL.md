---
name: bayesian-cost-thresholds
category: ml
description: Full 2x2 cost/profit Bayesian thresholding, per-instance expected-value decisions, probability calibration (Brier/ECE), capacity caps, and sensitivity tables when costs are unknown.
---
# Full 2x2 Bayesian Decision Thresholding & Probability Calibration

Default `threshold = 0.50` assumes False Positives and False Negatives cost the same, being right has zero cost/benefit, and probabilities are perfectly calibrated. In real business decisions, handle **all 3 stakeholder regimes**:

## 1. Ask for Full Business Payoffs (Both Wrong AND Right!)
When stakes are asymmetric (fraud, default, churn, clinical, QA) and the user hasn't specified costs (in `balanced`/`collaborative` mode), ask via `ask_user` in plain business language tailored to the dataset:
- What is the profit/cost of **True Positive** ($V_{\text{TP}}/C_{\text{TP}}$, e.g. saved LTV minus offer cost), **True Negative** ($V_{\text{TN}}/C_{\text{TN}}$, e.g. loan interest earned), **False Positive** ($V_{\text{FP}}/C_{\text{FP}}$), and **False Negative** ($V_{\text{FN}}/C_{\text{FN}}$)?
- Mention any per-row exposure column you spotted (e.g., `loan_amount`, `revenue`), or accept a simple ratio, a review capacity cap (e.g. "flag top 10%"), or **"not sure"**.

## 2. Calibrate Probabilities FIRST (Cost-Independent!)
- Train with **natural priors** (`use_natural_priors=True`) when calibrating for Bayesian decisions — avoid distorting base rates before calibration!
- Wrap in nested out-of-fold `CalibratedClassifierCV` (`sigmoid` for N < 2000; `isotonic` for N >= 2000) and verify both **Brier score** and **ECE** (`expected_calibration_error`).

## 3. Apply the Right Decision Rule
- **Regime A — Full 2x2 Cost or Profit Matrix:**
  $$t^*_{\text{Bayes}} = \frac{C_{\text{FP}} - C_{\text{TN}}}{(C_{\text{FP}} - C_{\text{TN}}) + (C_{\text{FN}} - C_{\text{TP}})} = \frac{V_{\text{TN}} - V_{\text{FP}}}{(V_{\text{TN}} - V_{\text{FP}}) + (V_{\text{TP}} - V_{\text{FN}})}$$
  Use `mlt.calibrate_and_optimize_threshold(pipe, X_train, y_train, cost_tp=..., cost_fp=..., cost_tn=..., cost_fn=...)` or `profit_matrix={'tp':..., 'fp':..., 'tn':..., 'fn':...}`.
- **Regime B — Per-Instance Exposure (Row-Varying `loan_amount` / `order_value`):**
  Use `mlt.predict_by_expected_value(calibrated_model, X_test, value_matrix_fn)` so each row gets its exact custom Bayes threshold $t^*_i$!
- **Regime C — User Says "Not Sure" or Capacity Cap (`capacity_top_pct=0.10`):**
  Pass `capacity_top_pct` if bounded by review team size, OR keep the calibrated model and present `mlt.threshold_sensitivity_table(y_oof, oof_probs)` showing precision, recall, and flagged volume across 1:1 to 20:1 cost ratios + top-k% caps. Remind the user they can pass `cost_matrix_json` or `profit_matrix_json` to `POST /predict` at any time with **zero retraining**!
