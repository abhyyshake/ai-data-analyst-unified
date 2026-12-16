---
name: feature-engineering-verified
category: ml
description: CAAFE/AIDE-style iterative feature engineering: error-slice analysis, leak-free TransformerMixin synthesis, strict OOF CV ablation, automatic keep/reject hill-climbing, and redundancy pruning.
---
# Verified Iterative Feature Engineering (CAAFE / AIDE Methodology)

Feature engineering drives more tabular ML lift than hyperparameter tuning — **ONLY when every candidate feature is leak-free and empirically verified via out-of-fold CV.**

## 1. Error-Driven Hypothesis Generation (Never Blind Random Math!)
1. First build a clean baseline Pipeline on the raw-schema features (`mlt.FeatureExperimentTracker` + `mlt.compare_models_cv`).
2. Inspect **OOF error slices** (`tracker.inspect_error_slices(...)`) and top permutation importances to see *where* the model fails (e.g., high-DTI missing-salary segment, tail prices, specific customer tiers).
3. Formulate 2–4 **domain-grounded hypotheses** matched to the problem:
   - **Ratios & Rates:** `debt / income`, `spend / tenure`, `tickets / tenure`, `loan_amount / salary` (guard divide-by-zero with `+ 1e-6`).
   - **Missingness & Completeness Signals:** `row_missing_count = X.isna().sum(axis=1)` plus explicit indicators for MNAR columns.
   - **Nonlinear & Distribution Fixes:** `log1p(clip(x, 0))` for heavy-tailed monetary/count features; threshold flags (`dti > 0.43`, `credit_score < 600`).
   - **Group / Contextual Comparisons (STRICTLY FIT ON TRAIN FOLD!):** Deviation from category median (`salary - cat_median_salary` learned ONLY inside `.fit(X_train)`!).
   - **Temporal / Behavioral Dynamics:** Cyclical calendar (`sin/cos`), recency/velocity ratios, strictly causal `.shift(1)` rolling windows.

## 2. Leak-Free Implementation (`BaseEstimator, TransformerMixin`)
- NEVER compute medians, group aggregations, quantiles, or encodings on the full dataset before splitting!
- Implement candidate feature builders as a scikit-learn `TransformerMixin` (or stateless `FunctionTransformer` for pure row-wise ratios) that learns any group/quantile parameters inside `.fit(X_train)` and applies them in `.transform(X)`.

## 3. Strict Verification Gate (Keep ONLY What Improves CV!)
Use `mlt.evaluate_feature_candidate(tracker, name, transformer, X_train, y_train)` (or manual OOF CV):
- Checks for NaN/Inf explosions and univariate leakage (`AUC > 0.98` / `|r| > 0.98`).
- Compares strict OOF CV score against current best:
  - **KEEP** if CV strictly improves (`delta > +0.002` AUC or `-0.2%` RMSE).
  - **REJECT & ROLLBACK** if neutral or worse (prevents overfitting and bloat!).
- Report the complete **Feature Engineering Experiment Table** (hypothesis, features added, CV before -> after, delta, KEPT/REJECTED) transparently to the user!
