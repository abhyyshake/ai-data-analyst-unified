# tests/test_skills_and_ml_toolkit.py
"""Deterministic unit tests for Progressive-Disclosure Skills, MNAR missingness diagnostics,
leakage detection, Bayesian cost-sensitive threshold optimization, and /skills + /predict APIs.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from core.ml_toolkit import (
    BayesianThresholdPipeline,
    FeatureExperimentTracker,
    analyze_sparsity,
    analyze_temporal_issues,
    audit_cleaning_diff,
    build_preprocessor,
    calibrate_and_optimize_threshold,
    check_cross_column_consistency,
    check_leakage_risks,
    check_multicollinearity,
    check_split_integrity,
    compare_models_cv,
    compute_bayes_threshold,
    compute_expected_cost,
    deep_data_audit,
    detect_encoding_issues,
    detect_fuzzy_duplicates,
    diagnose_missingness,
    evaluate_and_save_diagnostics,
    predict_by_expected_value,
    smart_read_csv,
    target_shuffle_leakage_test,
    threshold_sensitivity_table,
)
from core.sandbox import sandbox_manager
from core.skills import (
    delete_learned_skill,
    discover_skills,
    list_skills_metadata,
    load_skill_body,
    render_skill_catalog,
    save_learned_skill,
)


def test_progressive_disclosure_skill_registry_discovers_all_skills(tmp_path: Path):
    skills = discover_skills()
    assert len(skills) >= 9
    assert "missingness-diagnostics" in skills
    assert "bayesian-cost-thresholds" in skills
    assert "domain-credit-default" in skills
    assert "domain-fraud-imbalance" in skills
    assert "domain-churn-retention" in skills

    # Tier-1 catalog stays ultra-compact (~15-25 tokens per skill even with 10+ skills!)
    catalog = render_skill_catalog()
    assert len(catalog) < 2000
    assert "feature-engineering-verified" in skills

    # Tier-2 on-demand load returns full playbook
    body = load_skill_body("domain-credit-default")
    assert body is not None and "MNAR" in body and "Gini" in body

    # Self-learning skill persistence & cleanup works with ZERO code changes!
    saved_p = save_learned_skill(
        name="domain-healthcare-custom",
        description="Clinical survival modeling.",
        body="# Clinical Playbook\nCheck right-censoring.",
        skills_dir=tmp_path,
    )
    assert saved_p.exists()
    discovered = discover_skills(tmp_path)
    assert "domain-healthcare-custom" in discovered
    assert "Check right-censoring" in load_skill_body("domain-healthcare-custom", tmp_path)
    assert delete_learned_skill("domain-healthcare-custom", tmp_path) is True
    assert "domain-healthcare-custom" not in discover_skills(tmp_path)


def test_diagnose_missingness_detects_bank_salary_mnar_signal():
    rng = np.random.default_rng(7)
    n = 400
    salary = rng.normal(70000, 20000, size=n).clip(20000, 150000)
    # Bank MNAR scenario: low-income high-risk borrowers omit salary!
    miss_salary = rng.uniform(0, 1, size=n) < 0.25
    default = np.where(miss_salary, (rng.uniform(0, 1, size=n) < 0.45), (rng.uniform(0, 1, size=n) < 0.10)).astype(int)
    salary_obs = np.where(miss_salary, np.nan, salary)

    # Pure MCAR column (independent of default)
    mcar_col = rng.normal(0, 1, size=n)
    mcar_col[rng.choice(n, size=40, replace=False)] = np.nan

    df = pd.DataFrame({"salary": salary_obs, "mcar_noise": mcar_col, "default": default})
    diag = diagnose_missingness(df, target="default")

    assert "salary" in diag["informative_missing_columns"]
    sal_info = next(d for d in diag["details"] if d["column"] == "salary")
    assert sal_info["mechanism_hint"] == "INFORMATIVE_MNAR_CANDIDATE"
    assert sal_info["recommend_indicator"] is True
    assert sal_info["target_p_value"] < 0.01


def test_leakage_scanner_catches_ids_constants_and_target_proxies():
    rng = np.random.default_rng(11)
    n = 120
    y = pd.Series(rng.integers(0, 2, size=n))
    X = pd.DataFrame(
        {
            "applicant_uid": [f"APP_{i:04d}" for i in range(n)],
            "always_one": [1] * n,
            "legit_humidity": rng.normal(50, 10, size=n),
            "post_default_recovery": y.astype(float) * 500 + rng.normal(0, 1, size=n),
        }
    )
    report = check_leakage_risks(X, y, task="classification")
    assert "applicant_uid" in report["id_like_columns"]
    assert "legit_humidity" not in report["id_like_columns"]
    assert "always_one" in report["constant_columns"]
    assert any(d["column"] == "post_default_recovery" for d in report["suspected_leakage_columns"])


def test_bayesian_cost_threshold_reduces_expected_cost_and_serializes(tmp_path: Path):
    rng = np.random.default_rng(42)
    n = 500
    dti = rng.uniform(0.1, 0.7, size=n)
    credit = rng.normal(680, 65, size=n)
    miss_sal = rng.uniform(0, 1, size=n) < 0.22
    salary = np.where(miss_sal, np.nan, rng.normal(75000, 18000, size=n))
    # MNAR signal + DTI + credit score drive default
    logit = -1.8 + 4.0 * dti - 0.012 * (credit - 650) + np.where(miss_sal, 1.4, 0.0)
    y = pd.Series((rng.uniform(0, 1, size=n) < (1 / (1 + np.exp(-logit)))).astype(int))
    X = pd.DataFrame({"salary": salary, "dti": dti, "credit_score": credit})

    X_train, X_test = X.iloc[:400], X.iloc[400:]
    y_train, y_test = y.iloc[:400], y.iloc[400:]

    board, best_pipe = compare_models_cv(X_train, y_train, task="classification", add_missing_indicators=True)
    assert len(board) >= 4
    assert board.iloc[0]["roc_auc"] > 0.65

    # FN (loan default) costs 10x FP (declined good borrower) -> Bayes threshold = 1/11 = 0.0909
    model, cal_report = calibrate_and_optimize_threshold(best_pipe, X_train, y_train, cost_fp=1.0, cost_fn=10.0)
    assert isinstance(model, BayesianThresholdPipeline)
    assert abs(cal_report["bayes_threshold"] - (1.0 / 11.0)) < 0.005
    assert model.threshold < 0.30

    # Verify holdout cost is strictly lower than naive 0.50 threshold!
    eval_out = evaluate_and_save_diagnostics(
        model,
        X_test,
        y_test,
        task="classification",
        plots_dir=tmp_path / "plots",
        models_dir=tmp_path / "models",
        model_name="credit_default",
        cost_fp=1.0,
        cost_fn=10.0,
    )
    assert eval_out["holdout_metrics"]["holdout_cost_at_threshold"] < eval_out["holdout_metrics"]["holdout_cost_at_050"]
    assert (tmp_path / "models" / "credit_default.joblib").exists()
    assert (tmp_path / "models" / "credit_default_card.md").exists()
    assert len(eval_out["plots"]) >= 1

    # Reload via joblib and predict on raw records containing NaN salary!
    reloaded = joblib.load(tmp_path / "models" / "credit_default.joblib")
    preds = reloaded.predict(pd.DataFrame({"salary": [np.nan, 110000.0], "dti": [0.65, 0.15], "credit_score": [560.0, 780.0]}))
    assert len(preds) == 2


def test_skills_and_predict_fastapi_endpoints(monkeypatch):
    monkeypatch.setenv("CHECKPOINTER_BACKEND", "memory")
    import app.main as main_mod

    tid = "predict-api-test"
    sb = sandbox_manager.get(tid)
    try:
        # Train & save a small real BayesianThresholdPipeline into the session's models/ dir
        rng = np.random.default_rng(9)
        X = pd.DataFrame({"a": rng.normal(0, 1, 120), "b": rng.normal(0, 1, 120)})
        y = pd.Series((X["a"] + 0.5 * X["b"] > 0.2).astype(int))
        _, best_pipe = compare_models_cv(X, y, task="classification")
        model, _ = calibrate_and_optimize_threshold(best_pipe, X, y, cost_fp=1.0, cost_fn=5.0)
        joblib.dump(model, sb.models_dir / "demo_model.joblib")

        with TestClient(main_mod.app) as client:
            r_skills = client.get("/skills")
            assert r_skills.status_code == 200
            names = [s["name"] for s in r_skills.json()["skills"]]
            assert "missingness-diagnostics" in names and "bayesian-cost-thresholds" in names

            r_pred = client.post(
                "/predict",
                data={
                    "thread_id": tid,
                    "records_json": json.dumps([{"a": 2.0, "b": 1.5}, {"a": -2.0, "b": -1.0}]),
                },
            )
            assert r_pred.status_code == 200
            body = r_pred.json()
            assert body["model_used"] == "demo_model.joblib"
            assert body["num_records"] == 2
            assert len(body["predictions"]) == 2
            assert "probabilities" in body
            assert body["decision_threshold"] < 0.45

            # Runtime zero-retrain profit_matrix override on POST /predict!
            # Retention campaign: V_TP=+30, V_FP=-50, V_TN=0, V_FN=0 -> exact Bayes t* = 50/80 = 0.625
            r_override = client.post(
                "/predict",
                data={
                    "thread_id": tid,
                    "records_json": json.dumps([{"a": 2.0, "b": 1.5}, {"a": -2.0, "b": -1.0}]),
                    "profit_matrix_json": json.dumps({"tp": 30, "fp": -50, "tn": 0, "fn": 0}),
                },
            )
            assert r_override.status_code == 200
            ov = r_override.json()
            assert abs(ov["decision_threshold"] - 0.625) < 0.001
            assert ov["threshold_source"] == "runtime_override"
    finally:
        sandbox_manager.close_all()


def test_deep_data_audit_and_glass_box_cleaning_diff():
    raw = pd.DataFrame(
        {
            "price": ["$1,200.50", "850,00 €", "($45.00)", "300.00", "?", "$900.00"],
            "status": [" Active ", "ACTIVE", "inactive", "-999", "active", " Active "],
            "qty": [10, -3, 5, 0, 8, 12],
        }
    )
    audit = deep_data_audit(raw)
    assert any("MIXED_FORMATS" in f for f in audit["columns"]["price"]["flags"])
    assert any("SENTINEL_STRINGS" in f for f in audit["columns"]["price"]["flags"])
    assert any("CASE_OR_WS_DUPLICATES" in f for f in audit["columns"]["status"]["flags"])
    assert any("HAS_NEGATIVES" in f for f in audit["columns"]["qty"]["flags"])

    # Simulate bad cleaning that drops 50% of rows and leaves string 'nan'
    bad_clean = raw.iloc[:3].copy()
    bad_clean["status"] = ["active", "nan", "inactive"]
    diff = audit_cleaning_diff(raw, bad_clean)
    assert any("HIGH_ROW_LOSS" in w for w in diff["warnings"])
    assert any("STRINGIFIED_NULLS" in w for w in diff["warnings"])


def test_feature_experiment_tracker_keeps_signal_and_rejects_noise():
    from sklearn.base import BaseEstimator, TransformerMixin
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(77)
    n = 300
    a = rng.uniform(-10, 10, size=n)
    b = rng.uniform(-10, 10, size=n)
    # True nonlinear XOR/product signal: raw linear model gets ~0.50 AUC, product feature jumps to ~0.99!
    y = pd.Series(((a * b) > 0).astype(int))
    X = pd.DataFrame({"a": a, "b": b})

    class InteractionFeature(BaseEstimator, TransformerMixin):
        def fit(self, X, y=None):
            return self

        def transform(self, X):
            df = X.copy()
            df["a_times_b"] = df["a"] * df["b"]
            return df

    class PureNoiseFeature(BaseEstimator, TransformerMixin):
        def fit(self, X, y=None):
            return self

        def transform(self, X):
            df = X.copy()
            df["noise"] = np.random.default_rng(1).normal(0, 1, size=len(df))
            return df

    tracker = FeatureExperimentTracker(
        base_model=LogisticRegression(max_iter=500),
        task="classification",
        scale_numeric=True,
        min_improvement=0.05,
    )
    base_rec = tracker.fit_baseline(X, y)
    r_good = tracker.evaluate_candidate("interaction_fe", InteractionFeature(), X, y)
    r_bad = tracker.evaluate_candidate("noise_fe", PureNoiseFeature(), X, y)

    assert r_good["decision"] == "KEPT"
    assert r_good["cv_after"] > base_rec["cv_after"]
    assert r_bad["decision"] == "REJECTED"
    assert len(tracker.accepted_transformers) == 1

    slices = tracker.inspect_error_slices(X, y)
    assert "overall_mean_abs_err" in slices
    best_pipe = tracker.build_best_pipeline(X)
    best_pipe.fit(X, y)
    assert len(best_pipe.predict(X.head(5))) == 5


def test_full_2x2_profit_matrix_dominance_and_per_instance_bayesian_decisions():
    # 1. Exact 2x2 profit matrix: V_TP=+30, V_FP=-50, V_TN=0, V_FN=0 -> t* = 50 / (50 + 30) = 0.625
    b = compute_bayes_threshold(profit_matrix={"tp": 30, "fp": -50, "tn": 0, "fn": 0})
    assert abs(b["threshold"] - 0.625) < 1e-6
    assert b["dominance"] is None

    # 2. Dominance check: if predicting positive is ALWAYS cheaper than negative -> t* = 0.0
    dom = compute_bayes_threshold(cost_tp=0.0, cost_fp=1.0, cost_tn=5.0, cost_fn=10.0)
    assert dom["threshold"] == 0.0
    assert dom["dominance"] == "ALWAYS_PREDICT_POSITIVE"

    # 3. Per-instance exposure: at p=0.35, $1k loan (t*=0.88) approves while $100k loan (t*=0.29) declines!
    class _FixedProbModel:
        def predict_proba(self, X):
            p = np.full(len(X), 0.35)
            return np.column_stack([1.0 - p, p])

    loans = pd.DataFrame({"loan_amount": [1000.0, 100000.0], "fixed_review_cost": [500.0, 500.0]})

    # Positive = flag/decline default; TP avoids 0.6 * loan_amount loss minus $500 review; FP loses 0.12 * loan_amount interest + $500
    def loan_payoffs(df):
        amt = df["loan_amount"].to_numpy()
        rev = df["fixed_review_cost"].to_numpy()
        return {
            "tp": -rev,                  # Caught default: paid review cost only (avoided principal loss)
            "fp": -0.12 * amt - rev,     # Declined good borrower: lost interest + review
            "tn": 0.12 * amt,            # Approved good borrower: earned interest
            "fn": -0.60 * amt,           # Approved defaulter: lost 60% principal
        }

    ev = predict_by_expected_value(_FixedProbModel(), loans, loan_payoffs)
    # Row 0 ($1k loan, $500 review): cheaper to approve (decision=0); Row 1 ($100k loan): decline (decision=1)!
    assert list(ev["decision"]) == [0, 1]
    assert ev["row_bayes_threshold"].iloc[1] < ev["row_bayes_threshold"].iloc[0]


def test_string_binary_labels_capacity_cap_and_sensitivity_table():
    rng = np.random.default_rng(5)
    n = 240
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)
    y_str = pd.Series(np.where(x1 + 0.7 * x2 > 0.8, "Yes", "No"))
    X = pd.DataFrame({"x1": x1, "x2": x2})

    _, pipe = compare_models_cv(X, y_str, task="classification")
    model, rep = calibrate_and_optimize_threshold(pipe, X, y_str, positive_label="Yes", capacity_top_pct=0.15)
    assert rep["selection_reason"] == "capacity_top_15pct"
    assert len(rep["sensitivity_table"]) >= 8
    preds = model.predict(X.head(10))
    assert set(preds).issubset({"Yes", "No"})


def test_multiclass_pipeline_categorical_mar_text_tfidf_and_leakage_proof(tmp_path: Path):
    rng = np.random.default_rng(19)
    n = 240
    region = rng.choice(["Urban", "Rural", "Suburban"], size=n)
    # Categorical MAR: Rural rows miss `income` 70% of the time vs 5% for Urban!
    miss_mask = np.where(region == "Rural", rng.uniform(0, 1, n) < 0.70, rng.uniform(0, 1, n) < 0.05)
    income = np.where(miss_mask, np.nan, rng.normal(60000, 12000, n))
    notes = [
        f"rural agriculture farm delivery schedule request number {i}"
        if r == "Rural"
        else f"city express apartment courier delivery instruction ticket {i}"
        for i, r in enumerate(region)
    ]
    score = rng.normal(0, 1, n)
    y_multi = pd.Series(np.where(score > 0.6, "High", np.where(score < -0.6, "Low", "Medium")))
    X = pd.DataFrame({"income": income, "score": score, "region": region, "notes": notes})

    # 1. Categorical MAR caught!
    miss_diag = diagnose_missingness(pd.concat([X, y_multi.rename("tier")], axis=1), target="tier")
    inc_info = next(d for d in miss_diag["details"] if d["column"] == "income")
    assert any("region" in h for h in inc_info["mar_correlated_features"])

    # 2. Free-text TF-IDF column detected inside build_preprocessor!
    pre = build_preprocessor(X, task="classification")
    assert any(name.startswith("text_") for name, _, _ in pre.transformers)

    # 3. Multiclass compare + evaluate_and_save_diagnostics (confusion matrix PNG!)
    board, best_pipe = compare_models_cv(X.iloc[:180], y_multi.iloc[:180], task="classification")
    assert "roc_auc_ovr" in board.columns
    best_pipe.fit(X.iloc[:180], y_multi.iloc[:180])
    out = evaluate_and_save_diagnostics(
        best_pipe, X.iloc[180:], y_multi.iloc[180:], task="classification", plots_dir=tmp_path / "plots", models_dir=tmp_path / "models", model_name="tier_mc"
    )
    assert out["holdout_metrics"]["n_classes"] == 3
    assert any("confusion_matrix" in p for p in out["plots"])

    # 4. Target-shuffle leakage proof passes cleanly on valid pipeline
    shuf = target_shuffle_leakage_test(best_pipe, X.iloc[:180], y_multi.iloc[:180], task="classification")
    assert shuf["verdict"] == "PASS_ZERO_LEAKAGE"

    # 5. Split integrity catches temporal & group leakage
    tr_df = pd.DataFrame({"dt": pd.date_range("2025-01-01", periods=5), "uid": ["A", "B", "C", "D", "E"]})
    te_df = pd.DataFrame({"dt": pd.date_range("2025-01-03", periods=3), "uid": ["E", "F", "G"]})
    si = check_split_integrity(tr_df, te_df, time_col="dt", group_col="uid")
    assert si["clean"] is False
    assert any("TEMPORAL_LEAKAGE" in i for i in si["issues"])
    assert any("GROUP_LEAKAGE" in i for i in si["issues"])


def test_forensic_diagnostics_encoding_consistency_fuzzy_temporal_vif_sparsity_and_smart_csv(tmp_path: Path):
    # 1. smart_read_csv handles latin-1 semicolon CSV cleanly
    semi = tmp_path / "latin_semi.csv"
    semi.write_bytes("city;amount\nM\xfcnchen;120.5\nZ\xfcrich;85.0\n".encode("latin-1"))
    loaded = smart_read_csv(semi)
    assert list(loaded.columns) == ["city", "amount"]
    assert len(loaded) == 2

    # 2. detect_encoding_issues catches mojibake, null bytes, and zero-width chars
    enc_df = pd.DataFrame({
        "name": ["CafÃ©", "good\x00val", "zero\u200bwidth"],
        "clean": ["alpha", "beta", "gamma"],
    })
    enc = detect_encoding_issues(enc_df)
    assert "name" in enc and "clean" not in enc
    assert "likely_mojibake_utf8_as_latin1" in enc["name"]
    assert "embedded_null_bytes" in enc["name"]
    assert "zero_width_invisible_chars" in enc["name"]

    # 3. check_cross_column_consistency catches end < start & revenue - cost != profit
    cons_df = pd.DataFrame({
        "order_date": ["2026-01-10", "2026-01-15", "2026-01-20", "2026-01-25", "2026-01-30"],
        "ship_date": ["2026-01-05", "2026-01-18", "2026-01-19", "2026-01-28", "2026-02-01"],
        "revenue": [100.0, 200.0, 300.0, 400.0, 500.0],
        "cost": [60.0, 100.0, 150.0, 200.0, 250.0],
        "profit": [40.0, 500.0, 150.0, -900.0, 250.0],
    })
    cons = check_cross_column_consistency(cons_df)
    types = {it["type"] for it in cons["cross_column_issues"]}
    assert "date_order_violation" in types
    assert "financial_triangle_mismatch" in types

    # 4. detect_fuzzy_duplicates catches category typos
    fuz_df = pd.DataFrame({"state": ["California"] * 10 + ["Californa"] * 2 + ["Texas"] * 8})
    fuz = detect_fuzzy_duplicates(fuz_df, "state", threshold=85)
    assert any({p["value_a"], p["value_b"]} == {"California", "Californa"} for p in fuz["candidate_pairs"])

    # 5. analyze_temporal_issues catches large time gaps and Q1-vs-Q4 covariate drift
    dates = list(pd.date_range("2025-01-01", periods=30, freq="D")) + list(pd.date_range("2025-06-01", periods=30, freq="D"))
    rng = np.random.default_rng(11)
    metric = np.concatenate([rng.normal(10, 1, 30), rng.normal(50, 1, 30)])
    tdf = pd.DataFrame({"ts": dates, "metric": metric})
    temp = analyze_temporal_issues(tdf, "ts")
    assert temp["large_gaps_gt_5x_median"] >= 1
    assert "metric" in temp["covariate_drift_q1_vs_q4"]

    # 6. check_multicollinearity catches collinear features (VIF > 5)
    x = rng.normal(0, 1, 120)
    mc_df = pd.DataFrame({"x1": x, "x2": x * 2.0 + rng.normal(0, 0.01, 120), "z": rng.normal(0, 1, 120)})
    vif = check_multicollinearity(mc_df, vif_threshold=5.0)
    assert "x1" in vif["high_vif_columns"] and "x2" in vif["high_vif_columns"]
    assert "z" not in vif["high_vif_columns"]

    # 7. analyze_sparsity distinguishes sparse binary/zero columns
    sp_df = pd.DataFrame({"flag": [0] * 90 + [1] * 10, "dense": list(range(100))})
    sp = analyze_sparsity(sp_df, col_threshold_pct=70.0)
    assert "flag" in sp["sparse_columns"] and sp["sparse_columns"]["flag"]["is_binary_01"] is True
    assert "dense" not in sp["sparse_columns"]



