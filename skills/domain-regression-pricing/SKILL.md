---
name: domain-regression-pricing
category: domain
description: Continuous regression and pricing/valuation modeling: skewed/heavy-tailed target log1p transforms, RMSE vs MAE vs Huber loss selection, heteroscedasticity & residual diagnostics, and error-slice auditing.
---
# Domain Playbook: Regression, Pricing & Continuous Valuation

## 1. Target Distribution & Loss Function Alignment
- Inspect target skewness, zero-inflation, and extreme tails before modeling:
  - Right-skewed strictly positive targets (prices, revenue, LTV, duration): test `TransformedTargetRegressor(regressor=..., func=np.log1p, inverse_func=np.expm1)` via CV — often dramatically improves accuracy and stabilizes variance!
  - Choose loss & metric aligned to business impact:
    - **RMSE**: penalizes large errors heavily (risk/capacity planning).
    - **MAE / Median AE**: robust to outliers (typical customer pricing).
    - **Huber / Quantile loss**: balanced robustness or upper/lower bound pricing.
    - **R2** alone can be misleading on skewed targets — always report RMSE + MAE + R2 together!

## 2. Leakage, Outliers & Feature Engineering
- Fit ALL scaling, imputation (`add_indicator=True` when missingness correlates with target), encoding, and outlier winsorizing strictly inside the `sklearn.pipeline.Pipeline`.
- Never drop genuine high-value tail records silently (e.g., enterprise orders); check error slices separately for typical vs tail segments.
- Engineer meaningful ratios, per-unit metrics, log transforms of skewed predictors (`log1p`), and interaction terms — validate each strictly on CV.

## 3. Residual Diagnostics & Model Card
- Always inspect **Predicted vs. Actual** and **Residuals vs. Predicted** plots (saved to `plots/`) to detect heteroscedasticity, nonlinear underfitting, or systematic bias on specific subgroups/segments.
- Report **worst error slices** and top permutation importances so the user understands where the model is reliable and where additional domain features would help most.
