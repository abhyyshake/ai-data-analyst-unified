---
name: missingness-diagnostics
category: core
description: Diagnose MCAR vs MAR vs MNAR missingness statistically, detect informative missingness signals against the target, add missingness indicators, and choose model-appropriate imputation.
---
# Missingness Mechanism Diagnostics & Smart Imputation

Missing data is rarely just "noise" — **the absence of a value often carries strong domain meaning** (e.g., loan applicants omitting salary often have unstable/low income and much higher default rates; patients without a lab test were judged low-risk by doctors).

## 1. Test the Missingness Mechanism (MCAR vs. MAR vs. MNAR)
Use `mlt.diagnose_missingness(df, target=target_col)` (pre-imported as `mlt`) or run statistical tests in Python:
1. **Target Association (Informative Missingness / MNAR Signal):**
   - Create binary indicator `m = df[col].isna().astype(int)`.
   - Compare `target` rate/mean when `m == 1` vs `m == 0` (Chi-square for classification, Mann-Whitney U / t-test for regression).
   - If `p < 0.05` or substantial target-rate lift (e.g., >1.3x), **flag this explicitly to the user!** Explain the domain implication and **ALWAYS preserve the missingness indicator** (`add_indicator=True` inside the Pipeline).
2. **Feature Association (MAR Signal):**
   - Test whether `m` correlates with other observed features (e.g., younger users skip income). If predictable from other columns, missingness is **MAR** — conditional/iterative imputation or tree native splits leverage this well.
3. **MCAR (No Association):**
   - Missingness shows no relation to target or other columns; standard post-split imputation is safe.

## 2. Choose Imputation Strategy by Mechanism & Model Family (STRICTLY Post-Split!)
- **NEVER fit imputers on the full dataset before train/test split** (data leakage!). Put all imputation inside `sklearn.pipeline.Pipeline` / `ColumnTransformer`.
- **Informative Missingness (MNAR/MAR with target signal):**
  - Numeric: `SimpleImputer(strategy='median', add_indicator=True)` (for linear/NN/RF) OR pass native `NaN`s + explicit binary indicator to `HistGradientBoosting` / GBDTs.
  - Categorical: `SimpleImputer(strategy='constant', fill_value='__missing__', add_indicator=True)` so "missing" becomes its own explicit signal category.
- **Time-Series / Panel Data:**
  - NEVER fill with global median or backward-fill (`bfill` leaks the future!). Use causal forward-fill (`ffill`) strictly within each entity group + a `time_since_last_observed` / missing indicator.
- **High Missingness (>60-80%):**
  - Do NOT blindly drop the column before testing if its `is_missing` indicator has target lift! If `is_missing` is predictive, keep the binary indicator even if the raw values are too sparse.
- **Row Deletion (`dropna()`):**
  - Acceptable ONLY for missing **target** rows (unlabeled rows for supervised training) or tiny MCAR fractions (<1-2%) with user transparency. Never silently drop 10-30% of observations.
