# core/ml_toolkit.py
"""Composable, zero-leakage Principal Data Science & ML Toolkit.

Optional helpers exposed inside the agent sandbox as `mlt` (never forced!).
Provides:
  - Universal unknown-unknown syntactic/sentinel/outlier audit (`deep_data_audit`)
  - Glass-box before/after cleaning diff (`audit_cleaning_diff`)
  - Statistical MCAR / MAR (numeric + categorical) / MNAR missingness diagnostics
  - Automated leakage scanner, split-integrity audit & target-shuffle leakage proof
  - Leak-free ColumnTransformer (numeric + low/high-card cat + datetime + free-text TF-IDF + MICE/KNN + missing indicators)
  - Multi-model CV benchmarking (binary, multiclass, regression)
  - CAAFE/AIDE iterative FeatureExperimentTracker with OOF error slices & Keep/Reject rollback
  - Full 2x2 Cost & Profit Matrix Bayesian Thresholding + Per-Instance Expected-Value Decisioning
    + Capacity-Constrained Thresholds + Cost Sensitivity Tables + ECE/Brier Calibration Audit
  - Holdout evaluation (binary, multiclass, regression), diagnostic plots & Model Card export
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder


# ---------------------------------------------------------------------------
# Helpers: Label Normalization & Calibration Metrics
# ---------------------------------------------------------------------------

def _to_binary_int(y: Any, positive_label: Any = None) -> Tuple[np.ndarray, Any, Any]:
    """Convert arbitrary binary labels (int/bool/str) to 0/1 array + (neg_label, pos_label)."""
    s = pd.Series(y).reset_index(drop=True)
    uniq = list(pd.unique(s.dropna()))
    if len(uniq) != 2:
        raise ValueError(f"Expected binary target with 2 unique classes, got {len(uniq)}: {uniq[:5]}")
    if positive_label is not None and positive_label in uniq:
        pos = positive_label
        neg = uniq[0] if uniq[1] == pos else uniq[1]
    else:
        try:
            sorted_u = sorted(uniq)
            neg, pos = sorted_u[0], sorted_u[1]
        except TypeError:
            neg, pos = uniq[0], uniq[1]
    y_bin = (s == pos).astype(int).to_numpy()
    return y_bin, neg, pos


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_arr))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p_arr >= lo) & (p_arr <= hi if i == n_bins - 1 else p_arr < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_arr[mask].mean()) - float(p_arr[mask].mean()))
    return float(ece)


def compute_bayes_threshold(
    cost_fp: float = 1.0,
    cost_fn: float = 1.0,
    cost_tp: float = 0.0,
    cost_tn: float = 0.0,
    profit_matrix: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compute exact full 2x2 Bayesian decision threshold (Elkan 2001).

    Cost convention (minimize expected cost):
      t* = (C_FP - C_TN) / ((C_FP - C_TN) + (C_FN - C_TP))
    Profit convention (maximize expected value, pass `profit_matrix={'tp':..., 'fp':..., 'tn':..., 'fn':...}`):
      C = -V, so t* = (V_TN - V_FP) / ((V_TN - V_FP) + (V_TP - V_FN))

    Handles dominance edge cases cleanly (when predicting all-0 or all-1 strictly dominates).
    """
    if profit_matrix is not None:
        c_tp = -float(profit_matrix.get("tp", 0.0))
        c_fp = -float(profit_matrix.get("fp", 0.0))
        c_tn = -float(profit_matrix.get("tn", 0.0))
        c_fn = -float(profit_matrix.get("fn", 0.0))
    else:
        c_tp, c_fp, c_tn, c_fn = float(cost_tp), float(cost_fp), float(cost_tn), float(cost_fn)

    regret_neg_class = c_fp - c_tn  # extra cost of predicting 1 when true y=0
    regret_pos_class = c_fn - c_tp  # extra cost of predicting 0 when true y=1

    dominance = None
    if regret_neg_class <= 0 and regret_pos_class > 0:
        t_star = 0.0
        dominance = "ALWAYS_PREDICT_POSITIVE"
    elif regret_pos_class <= 0 and regret_neg_class > 0:
        t_star = 1.0
        dominance = "ALWAYS_PREDICT_NEGATIVE"
    elif regret_neg_class <= 0 and regret_pos_class <= 0:
        t_star = 0.5
        dominance = "INVERTED_OR_DEGENERATE_MATRIX"
    else:
        t_star = float(regret_neg_class / (regret_neg_class + regret_pos_class))

    return {
        "threshold": round(t_star, 6),
        "cost_tp": c_tp,
        "cost_fp": c_fp,
        "cost_tn": c_tn,
        "cost_fn": c_fn,
        "dominance": dominance,
    }


def compute_expected_cost(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    cost_fp: float = 1.0,
    cost_fn: float = 1.0,
    cost_tp: float = 0.0,
    cost_tn: float = 0.0,
    profit_matrix: Optional[Dict[str, float]] = None,
) -> float:
    """Compute total realized cost under the full 2x2 cost (or negated profit) matrix."""
    if profit_matrix is not None:
        cost_tp = -float(profit_matrix.get("tp", 0.0))
        cost_fp = -float(profit_matrix.get("fp", 0.0))
        cost_tn = -float(profit_matrix.get("tn", 0.0))
        cost_fn = -float(profit_matrix.get("fn", 0.0))

    preds = (probs >= threshold).astype(int)
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    return float(tp * cost_tp + fp * cost_fp + tn * cost_tn + fn * cost_fn)


# ---------------------------------------------------------------------------
# 1. Informative Missingness Diagnostics (MCAR vs Numeric/Categorical MAR vs MNAR)
# ---------------------------------------------------------------------------

def diagnose_missingness(
    df: pd.DataFrame,
    target: Optional[str] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Statistically analyze missingness per column to detect MNAR & numeric/categorical MAR signals."""
    n = len(df)
    findings: List[Dict[str, Any]] = []
    informative_cols: List[str] = []

    is_cls_target = False
    if target and target in df.columns:
        t_clean = df[target].dropna()
        is_cls_target = t_clean.nunique() <= 10 or not pd.api.types.is_numeric_dtype(t_clean)

    for col in df.columns:
        if col == target:
            continue
        miss_mask = df[col].isna()
        miss_cnt = int(miss_mask.sum())
        if miss_cnt == 0:
            continue

        miss_pct = round(miss_cnt / max(1, n) * 100.0, 2)
        entry: Dict[str, Any] = {
            "column": col,
            "missing_count": miss_cnt,
            "missing_pct": miss_pct,
            "target_p_value": None,
            "target_signal": None,
            "mar_correlated_features": [],
            "mechanism_hint": "MCAR_LIKELY",
            "recommend_indicator": False,
        }

        # 1a. Target association (Informative Missingness / MNAR candidate)
        if target and target in df.columns and 3 <= miss_cnt <= (n - 3):
            valid = df[target].notna()
            m_sub = miss_mask[valid].astype(int)
            y_sub = df.loc[valid, target]

            if m_sub.nunique() == 2:
                try:
                    if is_cls_target and y_sub.nunique() == 2:
                        y_num, _, _ = _to_binary_int(y_sub)
                        rate_miss = float(y_num[m_sub == 1].mean())
                        rate_pres = float(y_num[m_sub == 0].mean())
                        ct = pd.crosstab(m_sub, y_num)
                        _, p_val, _, _ = stats.chi2_contingency(ct)
                        lift = round(rate_miss / max(1e-6, rate_pres), 2)
                        entry["target_p_value"] = round(float(p_val), 6)
                        entry["target_signal"] = (
                            f"target_rate when missing={rate_miss:.1%} vs present={rate_pres:.1%} (lift={lift}x, p={p_val:.4g})"
                        )
                        if p_val < alpha or abs(lift - 1.0) >= 0.35:
                            entry["mechanism_hint"] = "INFORMATIVE_MNAR_CANDIDATE"
                            entry["recommend_indicator"] = True
                    elif is_cls_target:
                        ct = pd.crosstab(m_sub, y_sub)
                        _, p_val, _, _ = stats.chi2_contingency(ct)
                        entry["target_p_value"] = round(float(p_val), 6)
                        entry["target_signal"] = f"chi2 p={p_val:.4g} across target classes"
                        if p_val < alpha:
                            entry["mechanism_hint"] = "INFORMATIVE_MNAR_CANDIDATE"
                            entry["recommend_indicator"] = True
                    else:
                        g1 = y_sub[m_sub == 1].astype(float)
                        g0 = y_sub[m_sub == 0].astype(float)
                        _, p_val = stats.mannwhitneyu(g1, g0, alternative="two-sided")
                        entry["target_p_value"] = round(float(p_val), 6)
                        entry["target_signal"] = (
                            f"target mean when missing={g1.mean():.3g} vs present={g0.mean():.3g} (p={p_val:.4g})"
                        )
                        if p_val < alpha:
                            entry["mechanism_hint"] = "INFORMATIVE_MNAR_CANDIDATE"
                            entry["recommend_indicator"] = True
                except Exception:
                    pass

        # 1b. MAR association with BOTH numeric AND categorical observed features!
        mar_hits = []
        for other in df.columns:
            if other in (col, target):
                continue
            ov = df[other]
            valid_o = ov.notna()
            if valid_o.sum() < 20:
                continue
            m_o = miss_mask[valid_o].astype(int)
            if m_o.nunique() < 2 or ov[valid_o].nunique() < 2:
                continue
            if pd.api.types.is_numeric_dtype(ov) and not pd.api.types.is_bool_dtype(ov):
                corr = float(np.corrcoef(m_o.astype(float), ov[valid_o].astype(float))[0, 1])
                if not math.isnan(corr) and abs(corr) >= 0.18:
                    mar_hits.append(f"{other}(r={corr:+.2f})")
            elif ov[valid_o].nunique() <= 20:
                try:
                    ct = pd.crosstab(m_o, ov[valid_o].astype(str))
                    chi2, p_cat, _, _ = stats.chi2_contingency(ct)
                    cramers_v = math.sqrt(chi2 / max(1, ct.to_numpy().sum() * max(1, min(ct.shape) - 1)))
                    if p_cat < alpha and cramers_v >= 0.15:
                        mar_hits.append(f"{other}(V={cramers_v:.2f},p={p_cat:.3g})")
                except Exception:
                    pass

        entry["mar_correlated_features"] = mar_hits[:5]
        if mar_hits and entry["mechanism_hint"] == "MCAR_LIKELY":
            entry["mechanism_hint"] = "MAR_CANDIDATE"
            entry["recommend_indicator"] = True

        if entry["recommend_indicator"]:
            informative_cols.append(col)
        findings.append(entry)

    return {
        "total_rows": n,
        "columns_with_missing": len(findings),
        "informative_missing_columns": informative_cols,
        "details": findings,
    }


# ---------------------------------------------------------------------------
# 2. Automated Leakage Scanner, Split-Integrity Check & Target-Shuffle Proof
# ---------------------------------------------------------------------------

def check_leakage_risks(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    task: str = "classification",
) -> Dict[str, Any]:
    """Identify ID-like columns, constant features, duplicates, and suspicious near-perfect predictors."""
    n = len(X_train)
    id_like: List[str] = []
    constant_cols: List[str] = []
    suspected_leakage: List[Dict[str, Any]] = []

    y_clean = pd.Series(y_train).reset_index(drop=True)
    is_binary = task == "classification" and y_clean.nunique(dropna=True) == 2

    for col in X_train.columns:
        s = X_train[col].reset_index(drop=True)
        nunq = int(s.nunique(dropna=True))
        if nunq <= 1:
            constant_cols.append(col)
            continue

        if (not pd.api.types.is_float_dtype(s)) and n >= 20 and (nunq / max(1, s.notna().sum()) >= 0.98):
            if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s) or s.is_monotonic_increasing:
                id_like.append(col)
                continue

        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            valid = s.notna() & y_clean.notna()
            if valid.sum() >= 30 and s[valid].nunique() > 1:
                try:
                    if is_binary:
                        y_num, _, _ = _to_binary_int(y_clean[valid])
                        auc = roc_auc_score(y_num, s[valid].astype(float))
                        auc_sym = max(auc, 1.0 - auc)
                        if auc_sym >= 0.97:
                            suspected_leakage.append({"column": col, "single_feature_auc": round(float(auc_sym), 4)})
                    elif task == "regression":
                        r = abs(float(np.corrcoef(s[valid].astype(float), y_clean[valid].astype(float))[0, 1]))
                        if not math.isnan(r) and r >= 0.97:
                            suspected_leakage.append({"column": col, "abs_corr": round(r, 4)})
                except Exception:
                    pass

    return {
        "id_like_columns": id_like,
        "constant_columns": constant_cols,
        "duplicate_train_rows": int(X_train.duplicated().sum()),
        "suspected_leakage_columns": suspected_leakage,
    }


def check_split_integrity(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    time_col: Optional[str] = None,
    group_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify zero temporal overlap, zero entity group overlap, and zero exact-row leakage across splits."""
    issues: List[str] = []
    if time_col and time_col in X_train.columns and time_col in X_test.columns:
        tr_max = pd.to_datetime(X_train[time_col], errors="coerce").max()
        te_min = pd.to_datetime(X_test[time_col], errors="coerce").min()
        if pd.notna(tr_max) and pd.notna(te_min) and te_min < tr_max:
            issues.append(f"TEMPORAL_LEAKAGE: test min ({te_min}) precedes train max ({tr_max}) on '{time_col}'")

    if group_col and group_col in X_train.columns and group_col in X_test.columns:
        overlap = set(X_train[group_col].dropna()).intersection(set(X_test[group_col].dropna()))
        if overlap:
            issues.append(f"GROUP_LEAKAGE: {len(overlap)} shared '{group_col}' entities across train & test")

    # Exact duplicate rows across splits
    shared_cols = [c for c in X_train.columns if c in X_test.columns]
    if shared_cols:
        tr_hashes = set(pd.util.hash_pandas_object(X_train[shared_cols], index=False).tolist())
        te_hashes = pd.util.hash_pandas_object(X_test[shared_cols], index=False).tolist()
        dup_overlap = sum(1 for h in te_hashes if h in tr_hashes)
        if dup_overlap > 0:
            issues.append(f"EXACT_ROW_OVERLAP: {dup_overlap} test rows appear identically in train")

    return {"clean": len(issues) == 0, "issues": issues}


def target_shuffle_leakage_test(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    task: str = "classification",
    cv: Any = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Empirical zero-leakage proof: shuffle y randomly; CV score MUST collapse to chance (~0.50 AUC / ~0 R2)."""
    rng = np.random.default_rng(random_state)
    y_shuf = pd.Series(rng.permutation(np.asarray(y_train)))
    is_cls = task == "classification"
    is_bin = is_cls and y_shuf.nunique() == 2
    eff_cv = cv or (StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state) if is_cls else KFold(n_splits=3, shuffle=True, random_state=random_state))
    scoring = ("roc_auc" if is_bin else "roc_auc_ovr_weighted") if is_cls else "r2"
    scores = cross_validate(clone(pipeline), X_train.reset_index(drop=True), y_shuf, cv=eff_cv, scoring=scoring)["test_score"]
    mean_s = float(np.mean(scores))
    leaked = (mean_s > 0.62) if is_cls else (mean_s > 0.12)
    return {
        "metric": scoring,
        "shuffled_cv_score": round(mean_s, 4),
        "leakage_suspected": leaked,
        "verdict": "LEAKAGE_SUSPECTED" if leaked else "PASS_ZERO_LEAKAGE",
    }


# ---------------------------------------------------------------------------
# 3. Leak-Free Preprocessor (Numeric, Low/High Cat, Datetime & Free-Text TF-IDF)
# ---------------------------------------------------------------------------

class DatetimeFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract leak-free calendar + cyclical + elapsed-days features from datetime columns."""

    def __init__(self):
        self.ref_dates_: Dict[str, pd.Timestamp] = {}
        self.columns_: List[str] = []

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self.columns_ = list(df.columns)
        self.ref_dates_ = {}
        for col in self.columns_:
            dt = pd.to_datetime(df[col], errors="coerce")
            valid = dt.dropna()
            self.ref_dates_[col] = valid.min() if len(valid) else pd.Timestamp("2020-01-01")
        return self

    def transform(self, X):
        df = pd.DataFrame(X, columns=self.columns_)
        out = {}
        for col in self.columns_:
            dt = pd.to_datetime(df[col], errors="coerce")
            ref = self.ref_dates_[col]
            out[f"{col}_year"] = dt.dt.year.fillna(-1).astype(float)
            out[f"{col}_month_sin"] = np.sin(2 * np.pi * dt.dt.month.fillna(0) / 12.0)
            out[f"{col}_month_cos"] = np.cos(2 * np.pi * dt.dt.month.fillna(0) / 12.0)
            out[f"{col}_dow"] = dt.dt.dayofweek.fillna(-1).astype(float)
            out[f"{col}_is_weekend"] = (dt.dt.dayofweek >= 5).astype(float)
            out[f"{col}_elapsed_days"] = ((dt - ref).dt.total_seconds() / 86400.0).fillna(-1.0)
            out[f"{col}_is_missing"] = dt.isna().astype(float)
        return pd.DataFrame(out, index=df.index).to_numpy(dtype=float)


class _SingleColTextTfidf(BaseEstimator, TransformerMixin):
    """Wrap TfidfVectorizer cleanly for a single DataFrame column inside ColumnTransformer."""

    def __init__(self, max_features: int = 64):
        self.max_features = max_features
        self.vec_: Optional[TfidfVectorizer] = None

    def fit(self, X, y=None):
        s = pd.DataFrame(X).iloc[:, 0].fillna("").astype(str)
        self.vec_ = TfidfVectorizer(max_features=self.max_features, stop_words="english")
        self.vec_.fit(s)
        return self

    def transform(self, X):
        assert self.vec_ is not None
        s = pd.DataFrame(X).iloc[:, 0].fillna("").astype(str)
        return self.vec_.transform(s).toarray()


def _is_free_text_col(s: pd.Series) -> bool:
    clean = s.dropna().astype(str)
    if len(clean) < 10 or clean.nunique() <= 20:
        return False
    avg_words = float(clean.str.split().str.len().mean())
    return avg_words >= 4.0


def build_preprocessor(
    X_train: pd.DataFrame,
    add_missing_indicators: bool = True,
    scale_numeric: bool = True,
    task: str = "classification",
    imputer_strategy: str = "median",
) -> ColumnTransformer:
    """Construct a leak-free ColumnTransformer handling numeric, categorical, datetime & free text."""
    dt_cols = list(X_train.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns)
    num_cols = [c for c in X_train.select_dtypes(include=[np.number, "bool"]).columns if c not in dt_cols]
    obj_cols = [c for c in X_train.columns if c not in num_cols and c not in dt_cols]

    text_cols = [c for c in obj_cols if _is_free_text_col(X_train[c])]
    cat_cols = [c for c in obj_cols if c not in text_cols]
    low_card_cats = [c for c in cat_cols if X_train[c].nunique(dropna=True) <= 25]
    high_card_cats = [c for c in cat_cols if c not in low_card_cats]

    transformers: List[Tuple[str, Any, Any]] = []

    if num_cols:
        if imputer_strategy == "iterative":
            num_imputer = IterativeImputer(max_iter=10, random_state=42, add_indicator=add_missing_indicators)
        elif imputer_strategy == "knn":
            num_imputer = KNNImputer(n_neighbors=5, add_indicator=add_missing_indicators)
        else:
            num_imputer = SimpleImputer(strategy="median", add_indicator=add_missing_indicators)
        num_steps: List[Tuple[str, Any]] = [("imputer", num_imputer)]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), num_cols))

    if low_card_cats:
        cat_steps = [
            ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__", add_indicator=add_missing_indicators)),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=0.01)),
        ]
        transformers.append(("cat_low", Pipeline(cat_steps), low_card_cats))

    if high_card_cats:
        if task in ("classification", "regression"):
            target_type = "continuous" if task == "regression" else "auto"
            hi_steps = [
                ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
                ("te", TargetEncoder(target_type=target_type, cv=5, random_state=42)),
            ]
        else:
            hi_steps = [
                ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
                ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ]
        transformers.append(("cat_high", Pipeline(hi_steps), high_card_cats))

    if dt_cols:
        transformers.append(("dt", DatetimeFeatureExtractor(), dt_cols))

    for idx, tcol in enumerate(text_cols):
        transformers.append((f"text_{idx}", _SingleColTextTfidf(max_features=64), [tcol]))

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


# ---------------------------------------------------------------------------
# 4. Multi-Model Cross-Validation Benchmark (Binary, Multiclass & Regression)
# ---------------------------------------------------------------------------

def compare_models_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    task: str = "classification",
    cv: Any = None,
    add_missing_indicators: bool = True,
    use_natural_priors: bool = True,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Pipeline]:
    """Benchmark Dummy baseline + diverse model families strictly inside CV folds.

    `use_natural_priors=True` keeps tree/GBDT probabilities aligned with the true base rate
    (ideal for downstream probability calibration and Bayesian decision thresholding!).
    """
    y_arr = pd.Series(y_train).reset_index(drop=True)
    X_df = X_train.reset_index(drop=True)

    if cv is None or not hasattr(cv, "n_splits") or type(cv).__name__.endswith("ShuffleSplit"):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state) if task == "classification" else KFold(n_splits=5, shuffle=True, random_state=random_state)

    if task == "classification":
        is_binary = y_arr.nunique() == 2
        if is_binary:
            y_bin, _, _ = _to_binary_int(y_arr)
            y_arr = pd.Series(y_bin)
        cw = None if use_natural_priors else "balanced"
        candidates = {
            "DummyBaseline": (False, DummyClassifier(strategy="stratified", random_state=random_state)),
            "LogisticRegression": (True, LogisticRegression(max_iter=1000, class_weight=cw, random_state=random_state)),
            "RandomForest": (False, RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=3, class_weight=cw, random_state=random_state, n_jobs=-1)),
            "HistGradientBoosting": (False, HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.06, class_weight=cw, random_state=random_state)),
            "ExtraTrees": (False, ExtraTreesClassifier(n_estimators=200, max_depth=12, min_samples_leaf=3, class_weight=cw, random_state=random_state, n_jobs=-1)),
        }
        try:
            import xgboost as xgb
            candidates["XGBoost"] = (False, xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.06, random_state=random_state, verbosity=0, eval_metric="logloss"))
        except ImportError:
            pass
        try:
            import lightgbm as lgb
            candidates["LightGBM"] = (False, lgb.LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.06, class_weight=cw, random_state=random_state, verbose=-1))
        except ImportError:
            pass
        scoring = (
            {"roc_auc": "roc_auc", "pr_auc": "average_precision", "neg_log_loss": "neg_log_loss"}
            if is_binary
            else {"roc_auc_ovr": "roc_auc_ovr_weighted", "f1_macro": "f1_macro", "neg_log_loss": "neg_log_loss"}
        )
        primary_col = "roc_auc" if is_binary else "roc_auc_ovr"
    else:
        candidates = {
            "DummyBaseline": (False, DummyRegressor(strategy="median")),
            "Ridge": (True, Ridge(alpha=1.0)),
            "RandomForest": (False, RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=random_state, n_jobs=-1)),
            "HistGradientBoosting": (False, HistGradientBoostingRegressor(max_iter=200, max_depth=6, learning_rate=0.06, random_state=random_state)),
            "ExtraTrees": (False, ExtraTreesRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=random_state, n_jobs=-1)),
        }
        try:
            import xgboost as xgb
            candidates["XGBoost"] = (False, xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.06, random_state=random_state, verbosity=0))
        except ImportError:
            pass
        try:
            import lightgbm as lgb
            candidates["LightGBM"] = (False, lgb.LGBMRegressor(n_estimators=200, max_depth=6, learning_rate=0.06, random_state=random_state, verbose=-1))
        except ImportError:
            pass
        scoring = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
        primary_col = "rmse"

    rows = []
    pipelines: Dict[str, Pipeline] = {}

    for name, (scale, est) in candidates.items():
        pre = build_preprocessor(X_df, add_missing_indicators=add_missing_indicators, scale_numeric=scale, task=task)
        pipe = Pipeline([("preprocess", pre), ("model", est)])
        pipelines[name] = pipe

        cv_res = cross_validate(pipe, X_df, y_arr, cv=cv, scoring=scoring, n_jobs=1, error_score="raise")
        row: Dict[str, Any] = {"model": name}
        for k in scoring:
            vals = cv_res[f"test_{k}"]
            out_k = k
            if k in ("rmse", "mae", "neg_log_loss"):
                vals = -vals
                out_k = "log_loss" if k == "neg_log_loss" else k
            row[out_k] = round(float(np.mean(vals)), 4)
            row[f"{out_k}_std"] = round(float(np.std(vals)), 4)
        rows.append(row)

    board = pd.DataFrame(rows)
    ascending = primary_col in ("rmse", "mae")
    board = board.sort_values(primary_col, ascending=ascending).reset_index(drop=True)

    non_dummy = board[board["model"] != "DummyBaseline"]
    best_name = str(non_dummy.iloc[0]["model"]) if len(non_dummy) else str(board.iloc[0]["model"])
    return board, pipelines[best_name]


# ---------------------------------------------------------------------------
# 5. Full 2x2 & Per-Instance Bayesian Decisioning + Calibration + Sensitivity Table
# ---------------------------------------------------------------------------

class BayesianThresholdPipeline(BaseEstimator, ClassifierMixin):
    """Serializable calibrated binary classifier supporting full 2x2 cost/profit & runtime threshold overrides."""

    def __init__(
        self,
        base_estimator: Any,
        threshold: float = 0.5,
        cost_tp: float = 0.0,
        cost_fp: float = 1.0,
        cost_tn: float = 0.0,
        cost_fn: float = 1.0,
        bayes_threshold: float = 0.5,
        oof_optimal_threshold: float = 0.5,
        brier_before: Optional[float] = None,
        brier_after: Optional[float] = None,
        ece_after: Optional[float] = None,
        positive_label: Any = 1,
        negative_label: Any = 0,
    ):
        self.base_estimator = base_estimator
        self.threshold = float(threshold)
        self.cost_tp = float(cost_tp)
        self.cost_fp = float(cost_fp)
        self.cost_tn = float(cost_tn)
        self.cost_fn = float(cost_fn)
        self.bayes_threshold = float(bayes_threshold)
        self.oof_optimal_threshold = float(oof_optimal_threshold)
        self.brier_before = brier_before
        self.brier_after = brier_after
        self.ece_after = ece_after
        self.positive_label = positive_label
        self.negative_label = negative_label

    def fit(self, X, y):
        self.base_estimator.fit(X, y)
        self.classes_ = getattr(self.base_estimator, "classes_", np.array([self.negative_label, self.positive_label]))
        return self

    def predict_proba(self, X):
        return self.base_estimator.predict_proba(X)

    def predict(
        self,
        X,
        threshold: Optional[float] = None,
        cost_matrix: Optional[Dict[str, float]] = None,
        profit_matrix: Optional[Dict[str, float]] = None,
    ):
        """Predict using stored threshold OR instant zero-retrain runtime cost/profit/threshold override!"""
        eff_t = self.threshold
        if threshold is not None:
            eff_t = float(threshold)
        elif cost_matrix is not None:
            eff_t = compute_bayes_threshold(
                cost_tp=cost_matrix.get("tp", 0.0),
                cost_fp=cost_matrix.get("fp", 1.0),
                cost_tn=cost_matrix.get("tn", 0.0),
                cost_fn=cost_matrix.get("fn", 1.0),
            )["threshold"]
        elif profit_matrix is not None:
            eff_t = compute_bayes_threshold(profit_matrix=profit_matrix)["threshold"]

        probs = self.predict_proba(X)[:, 1]
        classes = getattr(self, "classes_", np.array([self.negative_label, self.positive_label]))
        return np.where(probs >= eff_t, classes[1], classes[0])


def predict_by_expected_value(
    model: Any,
    X: pd.DataFrame,
    value_matrix_fn: Callable[[pd.DataFrame], Dict[str, np.ndarray]],
) -> pd.DataFrame:
    """Example-dependent (per-row) Bayesian decision rule for variable dollar exposure (e.g. loan_amount).

    `value_matrix_fn(X)` must return dict with keys `'tp'`, `'fp'`, `'tn'`, `'fn'` as 1-D arrays of
    business payoffs (profit positive, loss negative) per row.
    Predicts Positive iff E[V | pred=1] >= E[V | pred=0], with row-specific threshold t*_i!
    """
    probs = model.predict_proba(X)[:, 1]
    vm = value_matrix_fn(X)
    v_tp = np.asarray(vm["tp"], dtype=float)
    v_fp = np.asarray(vm["fp"], dtype=float)
    v_tn = np.asarray(vm["tn"], dtype=float)
    v_fn = np.asarray(vm["fn"], dtype=float)

    ev_pos = probs * v_tp + (1.0 - probs) * v_fp
    ev_neg = probs * v_fn + (1.0 - probs) * v_tn
    decision = (ev_pos >= ev_neg).astype(int)

    num = v_tn - v_fp
    den = (v_tn - v_fp) + (v_tp - v_fn)
    row_t = np.where(den > 0, np.clip(num / np.where(den == 0, 1.0, den), 0.0, 1.0), np.where(ev_pos >= ev_neg, 0.0, 1.0))

    return pd.DataFrame(
        {
            "calibrated_prob": np.round(probs, 4),
            "row_bayes_threshold": np.round(row_t, 4),
            "expected_value_pos": np.round(ev_pos, 2),
            "expected_value_neg": np.round(ev_neg, 2),
            "decision": decision,
            "expected_gain_vs_neg": np.round(ev_pos - ev_neg, 2),
        },
        index=X.index,
    )


def threshold_sensitivity_table(
    y_true: Any,
    probs: np.ndarray,
    cost_ratios_fn_to_fp: Tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 20.0),
    capacity_top_pcts: Tuple[float, ...] = (0.05, 0.10, 0.20),
    positive_label: Any = None,
) -> pd.DataFrame:
    """Operating-point decision table for stakeholders who don't yet know exact dollar costs."""
    y_arr, _, _ = _to_binary_int(y_true, positive_label=positive_label)
    rows = []

    for r in cost_ratios_fn_to_fp:
        t = 1.0 / (1.0 + r)
        preds = (probs >= t).astype(int)
        rows.append(
            {
                "regime": f"Bayes FN:FP = {r:g}:1",
                "threshold": round(t, 3),
                "flagged_pct": round(float(preds.mean() * 100.0), 1),
                "precision": round(float(precision_score(y_arr, preds, zero_division=0)), 3),
                "recall": round(float(recall_score(y_arr, preds, zero_division=0)), 3),
                "f1": round(float(f1_score(y_arr, preds, zero_division=0)), 3),
            }
        )

    for cap in capacity_top_pcts:
        t = float(np.quantile(probs, 1.0 - cap))
        preds = (probs >= t).astype(int)
        implied_ratio = round((1.0 - t) / max(1e-4, t), 1) if 0 < t < 1 else np.nan
        rows.append(
            {
                "regime": f"Top {int(cap*100)}% Capacity (implied {implied_ratio}:1)",
                "threshold": round(t, 3),
                "flagged_pct": round(float(preds.mean() * 100.0), 1),
                "precision": round(float(precision_score(y_arr, preds, zero_division=0)), 3),
                "recall": round(float(recall_score(y_arr, preds, zero_division=0)), 3),
                "f1": round(float(f1_score(y_arr, preds, zero_division=0)), 3),
            }
        )

    return pd.DataFrame(rows)


def calibrate_and_optimize_threshold(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: Any = None,
    cost_fp: float = 1.0,
    cost_fn: float = 1.0,
    cost_tp: float = 0.0,
    cost_tn: float = 0.0,
    profit_matrix: Optional[Dict[str, float]] = None,
    capacity_top_pct: Optional[float] = None,
    positive_label: Any = None,
    method: str = "auto",
    random_state: int = 42,
) -> Tuple[BayesianThresholdPipeline, Dict[str, Any]]:
    """Calibrate probabilities strictly via OOF CV and optimize threshold under:
      - Full 2x2 Cost Matrix (`cost_tp`, `cost_fp`, `cost_tn`, `cost_fn`), OR
      - Full 2x2 Profit Matrix (`profit_matrix={'tp':..., 'fp':..., 'tn':..., 'fn':...}`), OR
      - Operational capacity cap (`capacity_top_pct=0.10` to flag top 10% risks).
    Also handles string/boolean binary labels safely and outputs a full sensitivity table.
    """
    X_df = X_train.reset_index(drop=True)
    y_arr, neg_lbl, pos_lbl = _to_binary_int(y_train, positive_label=positive_label)

    if cv is None or not hasattr(cv, "n_splits") or type(cv).__name__.endswith("ShuffleSplit"):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    cal_method = ("isotonic" if len(X_df) >= 2000 else "sigmoid") if method == "auto" else method

    # 1. Raw OOF probabilities (strictly out-of-fold!)
    oof_raw = cross_val_predict(clone(pipeline), X_df, y_arr, cv=cv, method="predict_proba")[:, 1]
    brier_raw = float(brier_score_loss(y_arr, oof_raw))
    ece_raw = expected_calibration_error(y_arr, oof_raw)

    # 2. Nested OOF calibrated probabilities
    cal_est = CalibratedClassifierCV(clone(pipeline), method=cal_method, cv=3)
    oof_cal = cross_val_predict(cal_est, X_df, y_arr, cv=cv, method="predict_proba")[:, 1]
    brier_cal = float(brier_score_loss(y_arr, oof_cal))
    ece_cal = expected_calibration_error(y_arr, oof_cal)

    use_calibrated = (brier_cal <= brier_raw + 0.003) or (ece_cal < ece_raw - 0.01)
    oof_probs = oof_cal if use_calibrated else oof_raw
    ece_final = ece_cal if use_calibrated else ece_raw

    # 3. Resolve full 2x2 Cost/Profit matrix -> exact Bayes threshold
    bayes_info = compute_bayes_threshold(
        cost_fp=cost_fp, cost_fn=cost_fn, cost_tp=cost_tp, cost_tn=cost_tn, profit_matrix=profit_matrix
    )
    c_tp, c_fp, c_tn, c_fn = bayes_info["cost_tp"], bayes_info["cost_fp"], bayes_info["cost_tn"], bayes_info["cost_fn"]
    bayes_t = float(bayes_info["threshold"])

    # 4. Empirical OOF cost sweep (or operational capacity quantile)
    grid = np.linspace(0.01, 0.99, 99)
    costs = [compute_expected_cost(y_arr, oof_probs, float(t), c_fp, c_fn, c_tp, c_tn) for t in grid]
    best_idx = int(np.argmin(costs))
    oof_best_t = float(grid[best_idx])

    cost_at_050 = compute_expected_cost(y_arr, oof_probs, 0.50, c_fp, c_fn, c_tp, c_tn)
    cost_at_bayes = compute_expected_cost(y_arr, oof_probs, bayes_t, c_fp, c_fn, c_tp, c_tn)
    cost_at_oof = float(costs[best_idx])

    if capacity_top_pct is not None and 0.0 < capacity_top_pct < 1.0:
        chosen_t = float(np.quantile(oof_probs, 1.0 - capacity_top_pct))
        selection_reason = f"capacity_top_{int(capacity_top_pct * 100)}pct"
    elif bayes_info["dominance"] is not None:
        chosen_t = bayes_t
        selection_reason = f"dominance:{bayes_info['dominance']}"
    elif use_calibrated and abs(cost_at_bayes - cost_at_oof) <= max(1.0, abs(cost_at_oof) * 0.03):
        chosen_t = bayes_t
        selection_reason = "analytical_bayes_2x2"
    else:
        chosen_t = oof_best_t
        selection_reason = "empirical_oof_cost_minimum"

    # 5. Fit final estimator on full training data
    final_base = CalibratedClassifierCV(clone(pipeline), method=cal_method, cv=5) if use_calibrated else clone(pipeline)
    final_base.fit(X_df, y_arr)

    wrapped = BayesianThresholdPipeline(
        base_estimator=final_base,
        threshold=chosen_t,
        cost_tp=c_tp,
        cost_fp=c_fp,
        cost_tn=c_tn,
        cost_fn=c_fn,
        bayes_threshold=bayes_t,
        oof_optimal_threshold=oof_best_t,
        brier_before=round(brier_raw, 4),
        brier_after=round(brier_cal, 4),
        ece_after=round(ece_final, 4),
        positive_label=pos_lbl,
        negative_label=neg_lbl,
    )
    wrapped.classes_ = np.array([neg_lbl, pos_lbl])

    cost_chosen = compute_expected_cost(y_arr, oof_probs, chosen_t, c_fp, c_fn, c_tp, c_tn)
    sens_df = threshold_sensitivity_table(y_arr, oof_probs)

    report = {
        "calibration_method": cal_method if use_calibrated else "uncalibrated_kept",
        "brier_before": round(brier_raw, 4),
        "brier_after": round(brier_cal, 4),
        "ece_before": round(ece_raw, 4),
        "ece_after": round(ece_final, 4),
        "cost_matrix": {"tp": c_tp, "fp": c_fp, "tn": c_tn, "fn": c_fn},
        "bayes_threshold": round(bayes_t, 4),
        "oof_optimal_threshold": round(oof_best_t, 4),
        "chosen_threshold": round(chosen_t, 4),
        "selection_reason": selection_reason,
        "oof_cost_at_050": round(cost_at_050, 2),
        "oof_cost_at_bayes": round(cost_at_bayes, 2),
        "oof_cost_at_chosen": round(cost_chosen, 2),
        "oof_cost_improvement_vs_050": round(cost_at_050 - cost_chosen, 2),
        "sensitivity_table": sens_df.to_dict(orient="records"),
    }
    return wrapped, report


# ---------------------------------------------------------------------------
# 6. Holdout Evaluation (Binary, Multiclass & Regression), Plots & Model Card
# ---------------------------------------------------------------------------

def ks_statistic(y_true: np.ndarray, probs: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, probs)
    return float(np.max(tpr - fpr))


def evaluate_and_save_diagnostics(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    task: str = "classification",
    plots_dir: str | Path = "plots",
    models_dir: str | Path = "models",
    model_name: str = "best_model",
    cost_fp: Optional[float] = None,
    cost_fn: Optional[float] = None,
    cost_tp: Optional[float] = None,
    cost_tn: Optional[float] = None,
    profit_matrix: Optional[Dict[str, float]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **_extra_kwargs: Any,
) -> Dict[str, Any]:
    """Evaluate ONCE on locked holdout test set (binary, multiclass, or regression), save .joblib, plots & Model Card."""
    plots_p = Path(plots_dir)
    models_p = Path(models_dir)
    plots_p.mkdir(parents=True, exist_ok=True)
    models_p.mkdir(parents=True, exist_ok=True)

    y_s = pd.Series(y_test).reset_index(drop=True)
    metrics: Dict[str, Any] = {}
    plot_files: List[str] = []

    if task == "classification":
        n_classes = int(y_s.nunique(dropna=True))
        if n_classes == 2:
            pos_lbl = getattr(model, "positive_label", None)
            y_arr, _, _ = _to_binary_int(y_s, positive_label=pos_lbl)
            probs = model.predict_proba(X_test)[:, 1]
            raw_preds = model.predict(X_test)
            preds = (pd.Series(raw_preds) == (pos_lbl if pos_lbl is not None else getattr(model, "classes_", [0, 1])[1])).astype(int).to_numpy()
            thresh = float(getattr(model, "threshold", 0.5))

            c_tp = float(cost_tp if cost_tp is not None else getattr(model, "cost_tp", 0.0))
            c_fp = float(cost_fp if cost_fp is not None else getattr(model, "cost_fp", 1.0))
            c_tn = float(cost_tn if cost_tn is not None else getattr(model, "cost_tn", 0.0))
            c_fn = float(cost_fn if cost_fn is not None else getattr(model, "cost_fn", 1.0))
            if profit_matrix is not None:
                c_tp = -float(profit_matrix.get("tp", 0.0))
                c_fp = -float(profit_matrix.get("fp", 0.0))
                c_tn = -float(profit_matrix.get("tn", 0.0))
                c_fn = -float(profit_matrix.get("fn", 0.0))

            auc = float(roc_auc_score(y_arr, probs))
            pr_auc = float(average_precision_score(y_arr, probs))
            brier = float(brier_score_loss(y_arr, probs))
            ece = expected_calibration_error(y_arr, probs)
            ks = ks_statistic(y_arr, probs)
            cost_opt = compute_expected_cost(y_arr, probs, thresh, c_fp, c_fn, c_tp, c_tn)
            cost_050 = compute_expected_cost(y_arr, probs, 0.50, c_fp, c_fn, c_tp, c_tn)

            metrics = {
                "roc_auc": round(auc, 4),
                "gini": round(2 * auc - 1, 4),
                "pr_auc": round(pr_auc, 4),
                "ks_statistic": round(ks, 4),
                "brier_score": round(brier, 4),
                "ece": round(ece, 4),
                "threshold_used": round(thresh, 4),
                "precision": round(float(precision_score(y_arr, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_arr, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_arr, preds, zero_division=0)), 4),
                "cost_matrix": {"tp": c_tp, "fp": c_fp, "tn": c_tn, "fn": c_fn},
                "holdout_cost_at_threshold": round(cost_opt, 2),
                "holdout_cost_at_050": round(cost_050, 2),
                "holdout_cost_improvement_vs_050": round(cost_050 - cost_opt, 2),
            }

            fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
            prob_true, prob_pred = calibration_curve(y_arr, probs, n_bins=min(10, max(4, len(y_arr) // 25)), strategy="quantile")
            axes[0].plot([0, 1], [0, 1], "--", color="#94a3b8", label="Perfect calibration")
            axes[0].plot(prob_pred, prob_true, "o-", color="#2563eb", label=f"Model (Brier={brier:.3f}, ECE={ece:.3f})")
            axes[0].set_title("Probability Calibration Curve")
            axes[0].set_xlabel("Mean Predicted Probability")
            axes[0].set_ylabel("Observed Positive Rate")
            axes[0].legend(fontsize=8)
            axes[0].grid(alpha=0.3)

            grid = np.linspace(0.01, 0.99, 99)
            costs = [compute_expected_cost(y_arr, probs, float(t), c_fp, c_fn, c_tp, c_tn) for t in grid]
            axes[1].plot(grid, costs, color="#0f172a", lw=2, label="Expected Cost (2x2 matrix)")
            axes[1].axvline(0.50, color="#ef4444", ls="--", label=f"Default 0.50 (cost={cost_050:.1f})")
            axes[1].axvline(thresh, color="#16a34a", ls="-", lw=2, label=f"Chosen t={thresh:.2f} (cost={cost_opt:.1f})")
            axes[1].set_title("Full 2x2 Bayesian Decision Cost Curve")
            axes[1].set_xlabel("Decision Threshold")
            axes[1].set_ylabel("Holdout Total Cost (Lower = Better)")
            axes[1].legend(fontsize=8)
            axes[1].grid(alpha=0.3)

            plt.tight_layout()
            cal_plot = plots_p / f"{model_name}_calibration_cost.png"
            fig.savefig(cal_plot, dpi=130, bbox_inches="tight")
            plt.close(fig)
            plot_files.append(cal_plot.name)
            y_for_pi = y_arr
            scoring_pi = "roc_auc"
        else:
            # Multiclass evaluation + Confusion Matrix heatmap!
            probs = model.predict_proba(X_test)
            preds = model.predict(X_test)
            labels = list(getattr(model, "classes_", sorted(y_s.unique())))
            metrics = {
                "n_classes": n_classes,
                "roc_auc_ovr_weighted": round(float(roc_auc_score(y_s, probs, multi_class="ovr", average="weighted", labels=labels)), 4),
                "f1_macro": round(float(f1_score(y_s, preds, average="macro", zero_division=0)), 4),
                "f1_weighted": round(float(f1_score(y_s, preds, average="weighted", zero_division=0)), 4),
                "log_loss": round(float(log_loss(y_s, probs, labels=labels)), 4),
            }
            cm = confusion_matrix(y_s, preds, labels=labels)
            fig, ax = plt.subplots(figsize=(max(5, n_classes * 1.1), max(4.5, n_classes * 0.9)))
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))
            ax.set_xticklabels([str(l) for l in labels], rotation=30, ha="right")
            ax.set_yticklabels([str(l) for l in labels])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(f"Multiclass Confusion Matrix (F1-macro={metrics['f1_macro']:.3f})")
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
            fig.colorbar(im, ax=ax, fraction=0.046)
            plt.tight_layout()
            cm_plot = plots_p / f"{model_name}_confusion_matrix.png"
            fig.savefig(cm_plot, dpi=130, bbox_inches="tight")
            plt.close(fig)
            plot_files.append(cm_plot.name)
            y_for_pi = y_s
            scoring_pi = "f1_macro"
    else:
        y_arr = y_s.to_numpy(dtype=float)
        preds = model.predict(X_test)
        rmse = float(root_mean_squared_error(y_arr, preds))
        mae = float(mean_absolute_error(y_arr, preds))
        r2 = float(r2_score(y_arr, preds))
        wape = float(np.sum(np.abs(y_arr - preds)) / max(1e-8, np.sum(np.abs(y_arr))))
        metrics = {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4), "wape": round(wape, 4)}

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].scatter(y_arr, preds, alpha=0.5, s=18, color="#2563eb")
        lo, hi = float(min(y_arr.min(), preds.min())), float(max(y_arr.max(), preds.max()))
        axes[0].plot([lo, hi], [lo, hi], "--", color="#ef4444")
        axes[0].set_title(f"Predicted vs Actual (R2={r2:.3f})")
        axes[0].set_xlabel("Actual")
        axes[0].set_ylabel("Predicted")
        axes[0].grid(alpha=0.3)

        resid = y_arr - preds
        axes[1].scatter(preds, resid, alpha=0.5, s=18, color="#0f172a")
        axes[1].axhline(0, color="#ef4444", ls="--")
        axes[1].set_title(f"Residuals vs Predicted (RMSE={rmse:.3f})")
        axes[1].set_xlabel("Predicted")
        axes[1].set_ylabel("Residual")
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        reg_plot = plots_p / f"{model_name}_residuals.png"
        fig.savefig(reg_plot, dpi=130, bbox_inches="tight")
        plt.close(fig)
        plot_files.append(reg_plot.name)
        y_for_pi = y_arr
        scoring_pi = "neg_root_mean_squared_error"

    top_features: List[Tuple[str, float]] = []
    try:
        pi = permutation_importance(model, X_test, y_for_pi, n_repeats=5, random_state=42, scoring=scoring_pi)
        order = np.argsort(pi.importances_mean)[::-1][:12]
        top_features = [(str(X_test.columns[i]), round(float(pi.importances_mean[i]), 4)) for i in order]

        fig, ax = plt.subplots(figsize=(7, max(3.5, len(top_features) * 0.38)))
        names = [f[0] for f in reversed(top_features)]
        vals = [f[1] for f in reversed(top_features)]
        ax.barh(names, vals, color="#2563eb")
        ax.set_title(f"Top Feature Permutation Importances ({model_name})")
        ax.set_xlabel("Mean Metric Drop When Permuted")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        fi_plot = plots_p / f"{model_name}_feature_importance.png"
        fig.savefig(fi_plot, dpi=130, bbox_inches="tight")
        plt.close(fig)
        plot_files.append(fi_plot.name)
    except Exception:
        pass

    model_file = models_p / f"{model_name}.joblib"
    joblib.dump(model, model_file)

    card_lines = [
        f"# Model Card: `{model_name}`",
        "",
        f"- **Task:** `{task}`",
        f"- **Serialized Pipeline:** `models/{model_file.name}`",
        f"- **Expected Input Columns ({len(X_test.columns)}):** `{list(X_test.columns)}`",
        "",
        "## Holdout Test Metrics",
        "```json",
        json.dumps(metrics, indent=2),
        "```",
    ]
    if top_features:
        card_lines.extend(["", "## Top Features (Permutation Importance)"])
        for fname, fval in top_features[:8]:
            card_lines.append(f"- `{fname}`: {fval:+.4f}")
    if metadata:
        card_lines.extend(["", "## Methodology & Notes", "```json", json.dumps(metadata, indent=2, default=str), "```"])

    card_file = models_p / f"{model_name}_card.md"
    card_file.write_text("\n".join(card_lines), encoding="utf-8")

    # Structured JSON report for Maya's Model Dashboard & GET /model-report API
    report_payload = {
        "model_name": model_name,
        "model_type": type(model).__name__,
        "task": task,
        "model_path": f"models/{model_file.name}",
        "model_card": f"models/{card_file.name}",
        "expected_features": [str(c) for c in X_test.columns],
        "holdout_metrics": metrics,
        "feature_importance": {fname: float(fval) for fname, fval in top_features[:12]},
        "plots": [f"plots/{p}" for p in plot_files],
        "metadata": metadata or {},
    }
    report_file = models_p / f"{model_name}_report.json"
    report_file.write_text(json.dumps(report_payload, indent=2, default=str), encoding="utf-8")

    return {
        "model_path": f"models/{model_file.name}",
        "model_card": f"models/{card_file.name}",
        "model_report": f"models/{report_file.name}",
        "plots": [f"plots/{p}" for p in plot_files],
        "holdout_metrics": metrics,
        "top_features": top_features[:8],
    }


# ---------------------------------------------------------------------------
# 7. Universal Unknown-Unknown Data Audit & Glass-Box Cleaning Diff
# ---------------------------------------------------------------------------

def _shape_signature(val: str) -> str:
    s = val.strip()
    if not s:
        return "<BLANK>"
    s = re.sub(r"[0-9]+", "9", s)
    s = re.sub(r"[A-Za-z]+", "A", s)
    return s[:30]


def deep_data_audit(df: pd.DataFrame, max_sample: int = 5000) -> Dict[str, Any]:
    """Universal, domain-agnostic audit surfacing hidden syntactic formats, sentinels,
    case/whitespace collisions, zeros/negatives, outliers, and duplicates across ANY dataset.
    """
    n_rows, n_cols = df.shape
    sample = df.sample(min(max_sample, n_rows), random_state=42) if n_rows > max_sample else df
    sentinel_tokens = {"?", "n/a", "na", "null", "none", "nan", "-", "--", "unknown", "-999", "-9999", "9999", "99999", ""}

    col_audits: Dict[str, Any] = {}
    for col in df.columns:
        s_full = df[col]
        s = sample[col]
        nulls = int(s_full.isna().sum())
        non_null = s.dropna()
        entry: Dict[str, Any] = {
            "dtype": str(s_full.dtype),
            "null_count": nulls,
            "null_pct": round(nulls / max(1, n_rows) * 100.0, 2),
            "n_unique": int(s_full.nunique(dropna=True)),
            "flags": [],
        }

        if len(non_null) == 0:
            entry["flags"].append("ALL_NULL")
            col_audits[str(col)] = entry
            continue

        if pd.api.types.is_numeric_dtype(s_full) and not pd.api.types.is_bool_dtype(s_full):
            vals = non_null.astype(float)
            q1, med, q3 = float(vals.quantile(0.25)), float(vals.median()), float(vals.quantile(0.75))
            iqr = q3 - q1
            outliers = int(((vals < q1 - 3 * iqr) | (vals > q3 + 3 * iqr)).sum()) if iqr > 0 else 0
            neg_pct = round(float((vals < 0).mean() * 100.0), 2)
            zero_pct = round(float((vals == 0).mean() * 100.0), 2)
            entry.update(
                {
                    "min": round(float(vals.min()), 4),
                    "p50": round(med, 4),
                    "max": round(float(vals.max()), 4),
                    "neg_pct": neg_pct,
                    "zero_pct": zero_pct,
                    "extreme_iqr_outliers": outliers,
                }
            )
            if neg_pct > 0:
                entry["flags"].append(f"HAS_NEGATIVES({neg_pct}%)")
            if zero_pct > 15:
                entry["flags"].append(f"HIGH_ZEROS({zero_pct}%)")
            if outliers > 0:
                entry["flags"].append(f"EXTREME_OUTLIERS({outliers})")
            magic = vals.isin([-999, -9999, 9999, 99999, 999999]).sum()
            if magic > 0:
                entry["flags"].append(f"MAGIC_SENTINEL_NUMBERS({int(magic)})")
        else:
            as_str = non_null.astype(str)
            sigs = as_str.map(_shape_signature)
            sig_counts = sigs.value_counts().head(5)
            pattern_examples = {}
            for sig, cnt in sig_counts.items():
                ex = as_str[sigs == sig].iloc[0]
                pattern_examples[f"{sig} ({int(cnt)})"] = ex[:40]
            entry["format_patterns"] = pattern_examples
            if len(sig_counts) > 1 and entry["n_unique"] > 5:
                entry["flags"].append(f"MIXED_FORMATS({len(sig_counts)}_patterns)")

            lower_stripped = as_str.str.strip().str.lower()
            sent_hits = lower_stripped[lower_stripped.isin(sentinel_tokens)]
            if len(sent_hits) > 0:
                top_sent = sent_hits.value_counts().head(4).to_dict()
                entry["flags"].append(f"SENTINEL_STRINGS({top_sent})")

            has_ws = bool((as_str != as_str.str.strip()).any())
            raw_u = as_str.nunique()
            norm_u = lower_stripped.nunique()
            if has_ws:
                entry["flags"].append("WHITESPACE_NOISE")
            if norm_u < raw_u:
                entry["flags"].append(f"CASE_OR_WS_DUPLICATES({raw_u}->{norm_u})")

        col_audits[str(col)] = entry

    return {
        "shape": [n_rows, n_cols],
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "columns": col_audits,
    }


def audit_cleaning_diff(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> Dict[str, Any]:
    """Glass-box Before vs After cleaning diff catching silent coercion NaNs, row drops & stringified nulls."""
    raw_rows, clean_rows = len(raw_df), len(clean_df)
    row_delta = clean_rows - raw_rows
    row_drop_pct = round(max(0, raw_rows - clean_rows) / max(1, raw_rows) * 100.0, 2)

    warnings_list: List[str] = []
    if row_drop_pct > 10.0:
        warnings_list.append(f"HIGH_ROW_LOSS: {raw_rows} -> {clean_rows} (-{row_drop_pct}% rows dropped)")

    col_diffs: Dict[str, Any] = {}
    common_cols = [c for c in raw_df.columns if c in clean_df.columns]
    for col in common_cols:
        r_null = int(raw_df[col].isna().sum())
        c_null = int(clean_df[col].isna().sum())
        null_delta = c_null - r_null
        r_dt, c_dt = str(raw_df[col].dtype), str(clean_df[col].dtype)

        str_nulls = 0
        if clean_df[col].dtype == object or pd.api.types.is_string_dtype(clean_df[col]):
            str_nulls = int(clean_df[col].dropna().astype(str).str.strip().str.lower().isin({"nan", "none", "<na>", "null"}).sum())
            if str_nulls > 0:
                warnings_list.append(f"STRINGIFIED_NULLS in '{col}': {str_nulls} rows")

        if null_delta > max(5, int(0.05 * max(1, raw_rows))):
            warnings_list.append(f"COERCION_NAN_SPIKE in '{col}': nulls {r_null} -> {c_null} (+{null_delta})")

        sample_changes = []
        shared_idx = raw_df.index.intersection(clean_df.index)[:200]
        if len(shared_idx) > 0:
            for idx in shared_idx:
                rv, cv = raw_df.at[idx, col], clean_df.at[idx, col]
                if str(rv) != str(cv) and not (pd.isna(rv) and pd.isna(cv)):
                    sample_changes.append(f"{str(rv)[:25]} -> {str(cv)[:25]}")
                    if len(sample_changes) >= 3:
                        break

        col_diffs[str(col)] = {
            "dtype": f"{r_dt} -> {c_dt}" if r_dt != c_dt else c_dt,
            "nulls": f"{r_null} -> {c_null} ({null_delta:+d})",
            "stringified_nulls": str_nulls,
            "sample_changes": sample_changes,
        }

    return {
        "rows": f"{raw_rows} -> {clean_rows} ({row_delta:+d}, -{row_drop_pct}%)",
        "added_columns": [str(c) for c in clean_df.columns if c not in raw_df.columns],
        "removed_columns": [str(c) for c in raw_df.columns if c not in clean_df.columns],
        "warnings": warnings_list,
        "column_diffs": col_diffs,
    }


# ---------------------------------------------------------------------------
# 8. CAAFE / AIDE-Style Verified Iterative Feature Engineering Tracker
# ---------------------------------------------------------------------------

class FeatureExperimentTracker:
    """Tracks iterative leak-free feature engineering hypotheses with CV Keep/Reject + leakage guard."""

    def __init__(
        self,
        base_model: Any,
        task: str = "classification",
        cv: Any = None,
        add_missing_indicators: bool = True,
        scale_numeric: bool = False,
        min_improvement: float = 0.002,
        random_state: int = 42,
    ):
        self.base_model = base_model
        self.task = task
        self.cv = cv or (
            StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
            if task == "classification"
            else KFold(n_splits=5, shuffle=True, random_state=random_state)
        )
        self.add_missing_indicators = add_missing_indicators
        self.scale_numeric = scale_numeric
        self.min_improvement = min_improvement
        self.accepted_transformers: List[Tuple[str, Any]] = []
        self.experiments: List[Dict[str, Any]] = []
        self.best_score: Optional[float] = None
        self.best_std: Optional[float] = None

    def _build_pipeline(self, X_sample: pd.DataFrame, extra_step: Optional[Tuple[str, Any]] = None) -> Pipeline:
        fe_steps = [(n, clone(t)) for n, t in self.accepted_transformers]
        if extra_step is not None:
            fe_steps.append((extra_step[0], clone(extra_step[1])))

        X_tmp = X_sample.copy()
        for _, t in fe_steps:
            t_fit = clone(t)
            X_tmp = pd.DataFrame(t_fit.fit_transform(X_tmp))

        pre = build_preprocessor(
            X_tmp,
            add_missing_indicators=self.add_missing_indicators,
            scale_numeric=self.scale_numeric,
            task=self.task,
        )
        steps: List[Tuple[str, Any]] = list(fe_steps)
        steps.append(("preprocess", pre))
        steps.append(("model", clone(self.base_model)))
        return Pipeline(steps)

    def _score_pipeline(self, pipe: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[float, float]:
        if self.task == "classification":
            scoring = "roc_auc" if pd.Series(y_train).nunique() == 2 else "roc_auc_ovr_weighted"
        else:
            scoring = "neg_root_mean_squared_error"
        res = cross_validate(pipe, X_train, y_train, cv=self.cv, scoring=scoring, n_jobs=1, error_score="raise")
        vals = res["test_score"]
        if self.task == "regression":
            vals = -vals
        return float(np.mean(vals)), float(np.std(vals))

    def fit_baseline(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
        pipe = self._build_pipeline(X_train)
        mean_s, std_s = self._score_pipeline(pipe, X_train, y_train)
        self.best_score = mean_s
        self.best_std = std_s
        rec = {
            "round": 0,
            "name": "baseline_raw_features",
            "cv_before": None,
            "cv_after": round(mean_s, 4),
            "cv_std": round(std_s, 4),
            "delta": 0.0,
            "decision": "BASELINE",
            "reason": "Initial leak-free baseline CV score",
        }
        self.experiments.append(rec)
        return rec

    def evaluate_candidate(
        self,
        name: str,
        transformer: Any,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> Dict[str, Any]:
        if self.best_score is None:
            self.fit_baseline(X_train, y_train)
        assert self.best_score is not None

        prev = self.best_score
        try:
            t_check = clone(transformer)
            X_tr_check = pd.DataFrame(t_check.fit_transform(X_train.copy(), y_train))
            num_chk = X_tr_check.select_dtypes(include=[np.number])
            if len(num_chk.columns) and np.isinf(num_chk.to_numpy(dtype=float)).any():
                raise ValueError("Candidate feature produced +/-inf values; clip or guard division by zero.")

            new_cols = [c for c in X_tr_check.columns if c not in X_train.columns]
            pipe = self._build_pipeline(X_train, extra_step=(name, transformer))
            mean_s, std_s = self._score_pipeline(pipe, X_train, y_train)

            if self.task == "classification":
                delta = mean_s - prev
                improved = delta >= self.min_improvement
            else:
                delta = prev - mean_s
                improved = delta >= max(self.min_improvement, prev * 0.002)

            decision = "KEPT" if improved else "REJECTED"
            reason = (
                f"Improved CV by {delta:+.4f} (added {new_cols})"
                if improved
                else f"No significant CV gain ({delta:+.4f} < {self.min_improvement}); rolled back"
            )
            if improved:
                self.accepted_transformers.append((name, clone(transformer)))
                self.best_score = mean_s
                self.best_std = std_s

            rec = {
                "round": len(self.experiments),
                "name": name,
                "features_added": new_cols,
                "cv_before": round(prev, 4),
                "cv_after": round(mean_s, 4),
                "cv_std": round(std_s, 4),
                "delta": round(delta, 4),
                "decision": decision,
                "reason": reason,
            }
        except Exception as e:
            rec = {
                "round": len(self.experiments),
                "name": name,
                "features_added": [],
                "cv_before": round(prev, 4),
                "cv_after": None,
                "cv_std": None,
                "delta": 0.0,
                "decision": "ERROR_REJECTED",
                "reason": str(e),
            }

        self.experiments.append(rec)
        return rec

    def inspect_error_slices(self, X_train: pd.DataFrame, y_train: pd.Series, top_n: int = 5) -> Dict[str, Any]:
        pipe = self._build_pipeline(X_train)
        y_s = pd.Series(y_train).reset_index(drop=True)
        if self.task == "classification":
            if y_s.nunique() == 2:
                y_bin, _, _ = _to_binary_int(y_s)
                oof = cross_val_predict(pipe, X_train, y_bin, cv=self.cv, method="predict_proba")[:, 1]
                errs = np.abs(y_bin - oof)
            else:
                oof_pred = cross_val_predict(pipe, X_train, y_s, cv=self.cv)
                errs = (oof_pred != y_s.to_numpy()).astype(float)
        else:
            oof = cross_val_predict(pipe, X_train, y_s.to_numpy(dtype=float), cv=self.cv)
            errs = np.abs(y_s.to_numpy(dtype=float) - oof)

        slices = {}
        for col in X_train.columns:
            s = X_train[col]
            if s.nunique(dropna=False) <= 12:
                grp = pd.DataFrame({"val": s.fillna("__MISSING__").astype(str), "err": errs}).groupby("val")["err"].agg(["count", "mean"])
                grp = grp[grp["count"] >= 10].sort_values("mean", ascending=False).head(3)
                if len(grp):
                    slices[str(col)] = {k: {"n": int(r["count"]), "mean_abs_err": round(float(r["mean"]), 4)} for k, r in grp.iterrows()}
        return {"overall_mean_abs_err": round(float(np.mean(errs)), 4), "worst_slices": dict(list(slices.items())[:top_n])}

    def build_best_pipeline(self, X_train: pd.DataFrame) -> Pipeline:
        return self._build_pipeline(X_train)

    def summary_table(self) -> pd.DataFrame:
        return pd.DataFrame(self.experiments)


# ---------------------------------------------------------------------------
# 9. Smart Ingestion & Forensic Data Quality Diagnostics
#    (Encoding/Mojibake, Cross-Column Logic, Fuzzy Typos, Temporal Drift, VIF, Sparsity)
# ---------------------------------------------------------------------------

def smart_read_csv(
    path: str | Path,
    downcast_large: bool = True,
    large_row_threshold: int = 50_000,
) -> pd.DataFrame:
    """Auto-detect encoding (utf-8/latin-1/iso-8859-1/cp1252) & delimiter (, ; \\t |) and
    optionally downcast numerics/low-cardinality objects on large datasets (>50k rows)."""
    p = Path(path)
    df: Optional[pd.DataFrame] = None
    for enc in ("utf-8", "utf-8-sig", "latin-1", "iso-8859-1", "cp1252"):
        try:
            with open(p, "r", encoding=enc, errors="strict") as fh:
                sample = fh.read(4096)
            counts = {sep: sample.count(sep) for sep in (",", ";", "\t", "|")}
            best_sep = max(counts, key=counts.get)
            if counts[best_sep] == 0:
                best_sep = ","
            cand = pd.read_csv(p, sep=best_sep, encoding=enc, low_memory=False)
            if len(cand.columns) > 1 or len(cand) > 0:
                df = cand
                break
        except Exception:
            continue
    if df is None:
        df = pd.read_csv(p, low_memory=False)

    if downcast_large and len(df) > large_row_threshold:
        for col in df.select_dtypes(include=["int64"]).columns:
            df[col] = pd.to_numeric(df[col], downcast="integer")
        for col in df.select_dtypes(include=["float64"]).columns:
            df[col] = pd.to_numeric(df[col], downcast="float")
        for col in df.select_dtypes(include=["object"]).columns:
            if df[col].nunique(dropna=True) / max(len(df), 1) < 0.25:
                df[col] = df[col].astype("category")
    return df


def detect_encoding_issues(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Scan string columns for mojibake (UTF-8 decoded as latin-1), null bytes, BOM/RTL
    markers, zero-width invisible characters, and non-ASCII text counts."""
    findings: Dict[str, List[str]] = {}
    for col in df.select_dtypes(include=["object", "string", "category"]).columns:
        s = df[col].dropna().astype(str)
        if len(s) == 0:
            continue
        issues: List[str] = []
        if s.str.contains(r"â€|Ã|â‚¬|Â", regex=True, na=False).any():
            issues.append("likely_mojibake_utf8_as_latin1")
        if s.str.contains("\x00", regex=False, na=False).any():
            issues.append("embedded_null_bytes")
        if s.str.contains(r"[\u200e\u200f\ufeff\u202a-\u202e]", regex=True, na=False).any():
            issues.append("bom_or_rtl_directionality_markers")
        if s.str.contains(r"[\u200b\u200c\u200d\u2060]", regex=True, na=False).any():
            issues.append("zero_width_invisible_chars")
        non_ascii = int(s.apply(lambda x: any(ord(ch) > 127 for ch in x)).sum())
        if non_ascii:
            issues.append(f"non_ascii_rows:{non_ascii}")
        if issues:
            findings[str(col)] = issues
    return findings


def check_cross_column_consistency(df: pd.DataFrame) -> Dict[str, Any]:
    """Detect logical contradictions across column pairs/triangles:
      - end/ship/close date earlier than start/order/created date
      - revenue - cost != profit financial inconsistencies
      - age vs date-of-birth mismatches (>2 years)
    """
    issues: List[Dict[str, Any]] = []
    cols = list(df.columns)

    start_cols = [c for c in cols if any(k in str(c).lower() for k in ("start", "begin", "open", "order_date", "created", "signup"))]
    end_cols = [c for c in cols if any(k in str(c).lower() for k in ("end", "finish", "close", "ship_date", "expir", "cancel"))]
    for sc in start_cols:
        for ec in end_cols:
            if sc == ec:
                continue
            try:
                s_dt = pd.to_datetime(df[sc], errors="coerce")
                e_dt = pd.to_datetime(df[ec], errors="coerce")
                valid = s_dt.notna() & e_dt.notna()
                bad = int((e_dt[valid] < s_dt[valid]).sum())
                if bad > 0:
                    issues.append({"type": "date_order_violation", "start_col": str(sc), "end_col": str(ec), "count": bad})
            except Exception:
                pass

    rev_cols = [c for c in cols if any(k in str(c).lower() for k in ("revenue", "sales", "gross")) and pd.api.types.is_numeric_dtype(df[c])]
    cost_cols = [c for c in cols if any(k in str(c).lower() for k in ("cost", "expense", "cogs")) and pd.api.types.is_numeric_dtype(df[c])]
    prof_cols = [c for c in cols if any(k in str(c).lower() for k in ("profit", "net_income")) and pd.api.types.is_numeric_dtype(df[c])]
    for r in rev_cols:
        for c in cost_cols:
            for p in prof_cols:
                if len({r, c, p}) < 3:
                    continue
                valid = df[[r, c, p]].dropna()
                if len(valid) < 5:
                    continue
                implied = valid[r] - valid[c]
                tol = np.maximum(1.0, valid[r].abs() * 0.02)
                bad = int(((implied - valid[p]).abs() > tol).sum())
                if bad > max(1, int(len(valid) * 0.02)):
                    issues.append({"type": "financial_triangle_mismatch", "revenue": str(r), "cost": str(c), "profit": str(p), "mismatch_rows": bad})

    age_cols = [c for c in cols if "age" in str(c).lower() and pd.api.types.is_numeric_dtype(df[c])]
    dob_cols = [c for c in cols if any(k in str(c).lower() for k in ("birth", "dob", "born"))]
    for ac in age_cols:
        for dc in dob_cols:
            try:
                dob = pd.to_datetime(df[dc], errors="coerce")
                implied_age = (pd.Timestamp.now() - dob).dt.days / 365.25
                valid = df[ac].notna() & implied_age.notna()
                bad = int(((df.loc[valid, ac] - implied_age[valid]).abs() > 2.5).sum())
                if bad > 0:
                    issues.append({"type": "age_dob_mismatch", "age_col": str(ac), "dob_col": str(dc), "mismatch_rows": bad})
            except Exception:
                pass

    return {"cross_column_issues": issues, "total_issues": len(issues)}


def detect_fuzzy_duplicates(
    df: pd.DataFrame,
    col: str,
    threshold: int = 88,
    max_unique: int = 500,
) -> Dict[str, Any]:
    """Identify near-duplicate string category typos via SequenceMatcher (e.g., 'California' vs 'Californa')."""
    from difflib import SequenceMatcher

    if col not in df.columns:
        return {"error": f"Column '{col}' not found."}
    s = df[col].dropna().astype(str).str.strip()
    vc = s.value_counts()
    vals = list(vc.index[:max_unique])
    thresh = float(threshold) / 100.0

    pairs: List[Dict[str, Any]] = []
    for i in range(len(vals)):
        a = vals[i]
        a_low = a.lower()
        for j in range(i + 1, len(vals)):
            b = vals[j]
            b_low = b.lower()
            if a_low == b_low:
                sim = 1.0
            elif abs(len(a_low) - len(b_low)) > max(3, int(max(len(a_low), len(b_low)) * (1.0 - thresh)) + 1):
                continue
            else:
                sim = SequenceMatcher(None, a_low, b_low).ratio()
            if sim >= thresh:
                pairs.append(
                    {
                        "value_a": a,
                        "value_b": b,
                        "similarity_pct": round(sim * 100.0, 1),
                        "count_a": int(vc[a]),
                        "count_b": int(vc[b]),
                    }
                )
    pairs.sort(key=lambda x: -x["similarity_pct"])
    return {"column": col, "threshold_pct": threshold, "candidate_pairs": pairs[:30]}


def analyze_temporal_issues(df: pd.DataFrame, datetime_col: str) -> Dict[str, Any]:
    """Audit temporal data for irregular gaps (>5x median), timezone consistency, seasonality CV,
    chronological 80/20 split cutoff, and Q1-vs-Q4 KS-test covariate drift."""
    if datetime_col not in df.columns:
        return {"error": f"Column '{datetime_col}' not found."}

    ts = pd.to_datetime(df[datetime_col], errors="coerce")
    valid = ts.dropna().sort_values()
    if len(valid) < 8:
        return {"error": f"Fewer than 8 valid timestamps in '{datetime_col}'."}

    diffs = valid.diff().dropna()
    pos_diffs = diffs[diffs > pd.Timedelta(0)]
    median_gap = pos_diffs.median() if len(pos_diffs) else pd.Timedelta(0)
    max_gap = diffs.max() if len(diffs) else pd.Timedelta(0)
    large_gaps = int((diffs > median_gap * 5).sum()) if median_gap > pd.Timedelta(0) else 0

    month_counts = valid.dt.month.value_counts().sort_index()
    month_cv = float(month_counts.std() / max(month_counts.mean(), 1e-6)) if len(month_counts) > 1 else 0.0

    # Q1 vs Q4 covariate drift via 2-sample KS test
    from scipy.stats import ks_2samp

    order_idx = ts.dropna().sort_values().index
    df_sorted = df.loc[order_idx].reset_index(drop=True)
    n = len(df_sorted)
    q1_df = df_sorted.iloc[: max(1, n // 4)]
    q4_df = df_sorted.iloc[max(1, 3 * n // 4) :]
    drift: Dict[str, Any] = {}
    for col in df_sorted.select_dtypes(include=[np.number]).columns:
        s1 = q1_df[col].dropna()
        s4 = q4_df[col].dropna()
        if len(s1) >= 8 and len(s4) >= 8:
            try:
                ks_s, ks_p = ks_2samp(s1.to_numpy(dtype=float), s4.to_numpy(dtype=float))
                if ks_p < 0.05:
                    drift[str(col)] = {
                        "ks_statistic": round(float(ks_s), 3),
                        "p_value": round(float(ks_p), 5),
                        "mean_q1": round(float(s1.mean()), 3),
                        "mean_q4": round(float(s4.mean()), 3),
                    }
            except Exception:
                pass

    return {
        "datetime_col": datetime_col,
        "valid_timestamps": int(len(valid)),
        "unparseable_count": int(ts.isna().sum()),
        "min": str(valid.iloc[0]),
        "max": str(valid.iloc[-1]),
        "span_days": int((valid.iloc[-1] - valid.iloc[0]).days),
        "timezone_aware": bool(valid.dt.tz is not None),
        "median_interval": str(median_gap),
        "max_gap": str(max_gap),
        "large_gaps_gt_5x_median": large_gaps,
        "monthly_seasonality_cv": round(month_cv, 3),
        "recommended_chronological_split_80pct": str(valid.quantile(0.8)),
        "covariate_drift_q1_vs_q4": drift,
    }


def check_multicollinearity(df: pd.DataFrame, vif_threshold: float = 5.0) -> Dict[str, Any]:
    """Compute exact Variance Inflation Factors (VIF, with intercept) and |corr| > 0.7 pairs."""
    num = df.select_dtypes(include=[np.number]).dropna(axis=1, how="all").dropna()
    if num.shape[1] < 2:
        return {"note": "Fewer than 2 numeric columns — VIF not applicable.", "vif_scores": {}, "high_vif_columns": {}}
    if len(num) < num.shape[1] + 2:
        return {"note": "Not enough complete rows to compute VIF.", "vif_scores": {}, "high_vif_columns": {}}

    X = num.to_numpy(dtype=float)
    cols = [str(c) for c in num.columns]
    vif_scores: Dict[str, float] = {}
    for i, col in enumerate(cols):
        y_i = X[:, i]
        var_y = float(np.var(y_i))
        if var_y <= 1e-12:
            vif_scores[col] = float("inf")
            continue
        others = np.delete(X, i, axis=1)
        design = np.column_stack([np.ones(len(y_i)), others])
        coef, *_ = np.linalg.lstsq(design, y_i, rcond=None)
        resid_var = float(np.var(y_i - design @ coef))
        r2 = max(0.0, min(1.0, 1.0 - resid_var / var_y))
        vif_scores[col] = round(1.0 / (1.0 - r2), 2) if r2 < 0.99999 else 9999.0

    high_vif = {c: v for c, v in vif_scores.items() if v > vif_threshold}
    corr = num.corr().abs()
    high_corr: List[Dict[str, Any]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c_val = corr.iloc[i, j]
            if not np.isnan(c_val) and c_val > 0.7:
                high_corr.append({"col_a": cols[i], "col_b": cols[j], "abs_corr": round(float(c_val), 3)})
    high_corr.sort(key=lambda x: -x["abs_corr"])
    return {
        "vif_scores": vif_scores,
        "high_vif_columns": high_vif,
        "high_correlation_pairs_gt_07": high_corr[:20],
    }


def analyze_sparsity(df: pd.DataFrame, col_threshold_pct: float = 70.0) -> Dict[str, Any]:
    """Measure overall and per-column zero + null sparsity to distinguish sparse features from missing data."""
    total_cells = max(1, df.shape[0] * df.shape[1])
    total_nulls = int(df.isna().sum().sum())
    total_zeros = 0
    sparse_cols: Dict[str, Any] = {}

    for col in df.columns:
        s = df[col]
        n_total = max(1, len(s))
        n_null = int(s.isna().sum())
        n_zero = int((s == 0).sum()) if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) else 0
        total_zeros += n_zero
        sparse_pct = round((n_zero + n_null) / n_total * 100.0, 1)
        if sparse_pct >= col_threshold_pct:
            uniq = set(s.dropna().unique().tolist())
            sparse_cols[str(col)] = {
                "zero_pct": round(n_zero / n_total * 100.0, 1),
                "null_pct": round(n_null / n_total * 100.0, 1),
                "sparse_pct": sparse_pct,
                "is_binary_01": uniq.issubset({0, 1, 0.0, 1.0, False, True}),
            }

    return {
        "overall_sparsity_pct": round((total_zeros + total_nulls) / total_cells * 100.0, 1),
        "total_nulls": total_nulls,
        "total_zeros": total_zeros,
        "sparse_columns": sparse_cols,
    }
