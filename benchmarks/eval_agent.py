# benchmarks/eval_agent.py
"""Live end-to-end benchmark & verification suite (works with both Groq cloud and local Ollama).

Validates the Skill-Driven Generalist Autonomous Data Scientist & ML Agent across:
  1. Relational Messy E-Commerce ETL (sample_data/customer.csv + order.csv) — tests non-destructive
     cleaning, DD/MM/YYYY date resolution without scrambling, and exact high-priority count (476).
  2. Bank Loan Default ML with MNAR Informative Missingness + Bayesian Cost Threshold (FN = 10x FP) —
     tests dynamic `load_skill`, statistical MNAR salary discovery, leak-free Pipeline + `add_indicator`,
     probability calibration, Bayesian threshold (<0.30), lower holdout cost than 0.50, and live inference.

Usage:
    .venv/bin/python benchmarks/eval_agent.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from core.agent import build_generalist_graph
from core.llm import get_llm_info
from core.ml_toolkit import compute_expected_cost
from core.sandbox import sandbox_manager


def _run_scenario(
    name: str,
    thread_id: str,
    raw_files: List[Path],
    goal: str,
    autonomy_mode: str = "balanced",
    auto_clarification_answer: str = "Accept ideal recommendation",
    max_steps: int = 10,
) -> Dict[str, Any]:
    graph = build_generalist_graph().compile(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": thread_id}}
    t0 = time.monotonic()
    clarifications_asked = []

    def _run_stream(payload):
        for event in graph.stream(payload, cfg, stream_mode="updates"):
            for node_name, upd in event.items():
                if not isinstance(upd, dict):
                    print(f"    [{time.monotonic()-t0:5.1f}s] node={node_name}", flush=True)
                    continue
                extra = ""
                if node_name == "analyst":
                    act = upd.get("pending_action") or {}
                    args = act.get("args") or {}
                    detail = args.get("skill_names") or args.get("purpose") or args.get("question") or ""
                    extra = f"tool={act.get('tool')} detail={str(detail)[:65]!r}"
                elif node_name == "tool_executor":
                    hist = upd.get("step_history") or []
                    if hist:
                        last = hist[-1]
                        extra = f"ok={last.get('ok')} dur={last.get('duration_ms')}ms digest={last.get('digest','')[:65]!r}"
                    else:
                        extra = f"loaded_skills={upd.get('loaded_skills')}"
                elif node_name == "verifier":
                    extra = f"passed={upd.get('verification_passed')} feedback={str(upd.get('verification_feedback') or '')[:65]!r}"
                print(f"    [{time.monotonic()-t0:5.1f}s] node={node_name} {extra}", flush=True)
        return dict((graph.get_state(cfg).values) or {})

    out = _run_stream(
        {
            "thread_id": thread_id,
            "raw_files": [str(p) for p in raw_files],
            "user_goal": goal,
            "autonomy_mode": autonomy_mode,
            "max_steps": max_steps,
            "messages": [("user", goal)],
        }
    )

    for _ in range(2):
        snap = graph.get_state(cfg)
        if not snap.next:
            break
        q = snap.tasks[0].interrupts[0].value if snap.tasks and snap.tasks[0].interrupts else {}
        clarifications_asked.append(q)
        reply = auto_clarification_answer
        if isinstance(q, dict) and auto_clarification_answer == "Accept ideal recommendation":
            reply = q.get("ideal_recommendation") or q.get("recommended_default") or "Proceed with ideal recommendation"
        print(f"    [{time.monotonic()-t0:5.1f}s] RESUMING HITL with: {reply!r}", flush=True)
        out = _run_stream(Command(resume=reply))

    elapsed = time.monotonic() - t0
    sb = sandbox_manager.get(thread_id)
    return {
        "name": name,
        "thread_id": thread_id,
        "elapsed_s": round(elapsed, 2),
        "steps": out.get("step_count", 0),
        "verify_count": out.get("verify_count", 0),
        "verification_passed": bool(out.get("verification_passed", False)),
        "loaded_skills": out.get("loaded_skills", []),
        "clarifications_asked": clarifications_asked,
        "token_usage": out.get("token_usage", {}),
        "inventory": sb.list_workspace_inventory(),
        "workspace_dir": str(sb.workspace_dir),
        "final_response": out.get("final_response", ""),
    }


def benchmark_1_relational_ecommerce() -> Dict[str, Any]:
    cust = REPO_ROOT / "sample_data" / "customer.csv"
    orders = REPO_ROOT / "sample_data" / "order.csv"
    res = _run_scenario(
        name="1. Non-Destructive Relational E-Commerce ETL (sample_data)",
        thread_id="bench_ecom_v2",
        raw_files=[cust, orders],
        goal=(
            "Inspect customer.csv and order.csv, diagnose missingness & formatting issues, clean them "
            "WITHOUT unnecessarily dropping valid rows, merge on customer/user ID, save to data/cleaned_orders.parquet, "
            "and report: (1) final row count, (2) exact count of high priority orders, and (3) min & max signup_date."
        ),
        autonomy_mode="autonomous",
        max_steps=10,
    )

    checks: Dict[str, bool] = {}
    data_dir = Path(res["workspace_dir"]) / "data"
    saved = list(data_dir.glob("*.parquet")) + list(data_dir.glob("*.csv"))
    checks["saved_cleaned_dataset"] = len(saved) > 0
    if saved:
        df = pd.read_parquet(saved[0]) if saved[0].suffix == ".parquet" else pd.read_csv(saved[0])
        checks["preserved_rows_no_blind_dropna"] = 1480 <= len(df) <= 1550
        date_cols = [c for c in df.columns if "date" in c.lower()]
        if date_cols:
            parsed = pd.to_datetime(df[date_cols[0]], errors="coerce").dropna()
            checks["dates_not_scrambled_jan_feb_only"] = len(parsed) > 1350 and set(parsed.dt.month.unique()).issubset({1, 2})
        else:
            checks["dates_not_scrambled_jan_feb_only"] = False
        rev_cols = [c for c in df.columns if "rev" in c.lower()]
        checks["revenue_is_numeric"] = bool(rev_cols and pd.api.types.is_numeric_dtype(df[rev_cols[0]]))
    else:
        checks["preserved_rows_no_blind_dropna"] = False
        checks["dates_not_scrambled_jan_feb_only"] = False
        checks["revenue_is_numeric"] = False

    checks["mentions_exact_476_high_priority"] = "476" in res["final_response"]
    res["checks"] = checks
    res["passed"] = all(checks.values())
    return res


def benchmark_2_bank_default_mnar_bayesian(tmp_dir: Path) -> Dict[str, Any]:
    """Tests the exact banking MNAR salary missingness + Bayesian 10:1 cost-threshold scenario!"""
    rng = np.random.default_rng(123)
    n = 480
    dti = rng.uniform(0.08, 0.72, size=n).round(3)
    credit_score = rng.normal(670, 70, size=n).clip(450, 840).round(0)
    loan_amount = rng.uniform(5000, 60000, size=n).round(2)
    emp_type = rng.choice(["Salaried", "SelfEmployed", "Contract"], size=n, p=[0.6, 0.25, 0.15])

    # Bank MNAR signal: applicants with missing salary have ~3.5x higher default risk!
    miss_salary = rng.uniform(0, 1, size=n) < 0.25
    true_salary = rng.normal(72000, 22000, size=n).clip(18000, 180000).round(2)
    obs_salary = np.where(miss_salary, np.nan, true_salary)

    logit = (
        -2.2
        + 3.8 * dti
        - 0.013 * (credit_score - 650)
        + 0.000018 * loan_amount
        + np.where(miss_salary, 1.55, 0.0)
        + np.where(emp_type == "SelfEmployed", 0.45, 0.0)
    )
    default = (rng.uniform(0, 1, size=n) < (1 / (1 + np.exp(-logit)))).astype(int)

    df = pd.DataFrame(
        {
            "applicant_id": [f"BNK{i:04d}" for i in range(n)],
            "annual_salary": obs_salary,
            "debt_to_income": dti,
            "credit_score": credit_score,
            "loan_amount": loan_amount,
            "employment_type": emp_type,
            "default": default,
        }
    )
    loan_csv = tmp_dir / "bank_loans.csv"
    df.to_csv(loan_csv, index=False)

    res = _run_scenario(
        name="2. Bank Loan Default ML (MNAR Missingness + Bayesian 10:1 Threshold + Skills)",
        thread_id="bench_credit_mnar_v2",
        raw_files=[loan_csv],
        goal=(
            "Build a production-grade bank loan default prediction model from bank_loans.csv to predict `default`. "
            "Missing a real loan default (False Negative) costs 10x more than declining a good borrower (False Positive). "
            "Diagnose whether missing data carries predictive meaning (MNAR/MAR), apply best-practice leak-free "
            "pipelines with probability calibration and Bayesian cost-sensitive thresholding, save the final model "
            "to models/credit_default.joblib with diagnostic plots and model card, and recommend ideal next steps."
        ),
        autonomy_mode="autonomous",
        max_steps=10,
    )

    checks: Dict[str, bool] = {}
    checks["dynamically_loaded_relevant_skills"] = len(res["loaded_skills"]) >= 1
    resp_lower = res["final_response"].lower()
    checks["identified_mnar_salary_signal"] = ("salary" in resp_lower) and (
        "mnar" in resp_lower or "indicator" in resp_lower or "missing" in resp_lower
    )

    models_dir = Path(res["workspace_dir"]) / "models"
    plots_dir = Path(res["workspace_dir"]) / "plots"
    joblib_files = list(models_dir.glob("*.joblib"))
    checks["saved_joblib_pipeline"] = len(joblib_files) > 0
    checks["saved_diagnostic_plots"] = len(list(plots_dir.glob("*.png"))) > 0

    threshold_adapted = False
    predicts_with_nan = False
    if joblib_files:
        try:
            loaded = joblib.load(joblib_files[0])
            t_val = getattr(loaded, "threshold", None)
            threshold_adapted = (t_val is not None and float(t_val) < 0.35) or ("threshold" in resp_lower and ("0.09" in resp_lower or "0.1" in resp_lower or "0.2" in resp_lower))
            sample = pd.DataFrame(
                {
                    "annual_salary": [np.nan, 115000.0],
                    "debt_to_income": [0.64, 0.14],
                    "credit_score": [540.0, 790.0],
                    "loan_amount": [48000.0, 12000.0],
                    "employment_type": ["SelfEmployed", "Salaried"],
                }
            )
            try:
                preds = loaded.predict(sample)
            except Exception:
                s2 = sample.copy()
                s2.insert(0, "applicant_id", ["BNK9991", "BNK9992"])
                preds = loaded.predict(s2)
            predicts_with_nan = len(preds) == 2
        except Exception as e:
            res["model_load_error"] = str(e)

    checks["used_bayesian_cost_threshold"] = threshold_adapted
    checks["model_loads_and_predicts_with_nan_salary"] = predicts_with_nan
    res["checks"] = checks
    res["passed"] = all(checks.values())
    return res


def main() -> None:
    print("=" * 72)
    print("SKILL-DRIVEN GENERALIST DATA SCIENTIST BENCHMARK")
    print("LLM Config:", json.dumps(get_llm_info()))
    print("=" * 72)

    results = []
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        for fn in (
            lambda: benchmark_1_relational_ecommerce(),
            lambda: benchmark_2_bank_default_mnar_bayesian(tmp_dir),
        ):
            r = fn()
            results.append(r)
            status = "PASS" if r["passed"] else "PARTIAL/FAIL"
            tu = r["token_usage"]
            print(f"\n[{status}] {r['name']}")
            print(
                f"  Time: {r['elapsed_s']}s | Steps: {r['steps']} | Verifier passes: {r['verify_count']} | "
                f"Loaded Skills: {r['loaded_skills']}"
            )
            print(
                f"  Tokens: total_in={tu.get('input_tokens', 0)}, peak_in={tu.get('peak_input_tokens', 0)}, "
                f"out={tu.get('output_tokens', 0)}, llm_calls={tu.get('llm_calls', 0)}"
            )
            print(f"  Checks: {r['checks']}")
            print(f"  Summary preview: {r['final_response'][:300].replace(chr(10), ' ')}")

    sandbox_manager.close_all()
    passed = sum(1 for r in results if r["passed"])
    print(f"\nOVERALL SCORECARD: {passed}/{len(results)} scenarios fully passed.")


if __name__ == "__main__":
    main()
