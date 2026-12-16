---
name: ml-pipelines-and-fe
category: ml
description: End-to-end leak-free scikit-learn Pipelines, domain feature engineering, 6 data-leakage checks, multi-model CV benchmarking, iterative hill-climbing, and model card export.
---
# Best-Practice ML Pipelines, Feature Engineering & Leakage Prevention

## 1. Strict Split & Leakage Firewall (Zero Exceptions)
Before ANY data-dependent operation (imputation, scaling, encoding, feature selection, target encoding, resampling, threshold tuning):
1. Carve out a **locked holdout test set** (typically 20%) matching data structure:
   - Time-ordered / forecasting -> **chronological split** + `TimeSeriesSplit`
   - Repeated entity/patient/customer IDs -> **`GroupShuffleSplit` / `GroupKFold`**
   - Classification -> **`StratifiedShuffleSplit` / `StratifiedKFold`**
   - IID Regression -> **`KFold`**
2. Run `mlt.check_leakage_risks(X_train, y_train, task)` to catch:
   - Pure ID / row-index columns, constant columns
   - Post-outcome proxy features (e.g. `cancellation_date`, `refund_amount`, `days_after_default`, or single-feature AUC > 0.98 / R2 > 0.98)
   - Duplicate rows appearing in both train and test.

## 2. Leak-Free Preprocessing & Encoding (`sklearn.pipeline.Pipeline`)
- Wrap ALL preprocessing + model inside one `Pipeline` so `.predict(raw_df)` works identically in production (`POST /predict`)!
- Use `mlt.build_preprocessor(X_train, add_missing_indicators=...)` or custom `ColumnTransformer`:
  - **Numeric**: `SimpleImputer(strategy='median', add_indicator=...)` + `StandardScaler()` (for linear/KNN/MLP) or unscaled for trees.
  - **Low-cardinality categoricals**: `SimpleImputer(fill_value='__missing__')` + `OneHotEncoder(handle_unknown='ignore', min_frequency=0.01)`.
  - **High-cardinality categoricals (>25 uniques)**: `TargetEncoder(cv=5)` (built into sklearn, cross-fitted leak-free!) or frequency encoding inside a custom `TransformerMixin`.
  - **Datetime columns**: Extract cyclical & calendar features (`year`, `month`, `dayofweek`, `is_weekend`, elapsed days from train-reference date) inside a `TransformerMixin` rather than passing raw timestamps.

## 3. Baseline First -> Multi-Model CV -> Domain Feature Engineering
1. Benchmark a **Dummy baseline** + diverse model families via `mlt.compare_models_cv(...)` (`LogisticRegression`/`Ridge`, `RandomForest`, `HistGradientBoosting`, `ExtraTrees`).
2. Inspect top permutation importances & error slices on CV out-of-fold predictions.
3. Engineer 2-4 **domain-grounded features** inside a `BaseEstimator, TransformerMixin` (ratios, interaction terms, behavioral differences, missingness count per row) — **keep ONLY if CV score strictly improves!**
4. Evaluate the winning pipeline **ONCE** on the locked holdout test set. Save `models/<name>.joblib`, diagnostic plots (`plots/`), and `models/<name>_card.md` via `mlt.evaluate_and_save_diagnostics(...)`.
5. Include concrete **"Recommended Ideal Next Steps"** (e.g., additional domain features, hyperparameter tuning, monitoring/drift checks) in your final response.
