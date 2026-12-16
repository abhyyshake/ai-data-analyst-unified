# Maya — Autonomous AI Data Scientist & ML Agent

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20SSE-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LLM Support](https://img.shields.io/badge/LLMs-Ollama%20%7C%20Groq%20%7C%20OpenAI%20%7C%20Claude%20%7C%20Gemini-FF6F00)](#quickstart-zero-docker-required)
[![Tests](https://img.shields.io/badge/Pytest-28%2F28%20Passing-2EA44F)](#testing--benchmarks)

> **Maya is a Glass-Box, Skill-Driven Autonomous Data Scientist & Machine Learning Agent** — no hardcoded preprocessing templates, no blind `dropna()`, no data leakage, and no arbitrary `0.50` probability thresholds.

Upload messy real-world datasets, choose how involved you want to be (`collaborative`, `balanced`, or `autonomous`), and watch Maya audit hidden data traps, statistically diagnose informative missingness (**MCAR / MAR / MNAR**), ask data-grounded clarification questions with **Ideal Recommendations**, engineer & validate leak-free ML pipelines, optimize **Bayesian cost/profit decision thresholds**, verify every deliverable via an independent **Adversarial Verifier**, and serve live zero-retrain predictions.

---

## Why Maya Is Different

Most "AI Data Analyst" demos wrap a single prompt around `pandas`, blindly drop missing rows, scramble `DD/MM/YYYY` dates, leak test statistics during imputation, and ship uncalibrated models stuck at a `0.50` cutoff. Maya is engineered around **Principal Data Science practices**:

| Capability | Typical Auto-EDA / Pandas Agents | Maya |
|---|---|---|
| **Data Cleaning** | Hardcoded templates or blind `.dropna()` | **Generalist CodeAct Python REPL** + full-column forensic probes (`deep_data_audit`, mojibake, fuzzy typos, cross-column logic, VIF, sparsity) & glass-box diff (`audit_cleaning_diff`) |
| **Missing Data** | Blindly fills median/mode or drops rows | **Statistical MCAR / MAR / MNAR testing** (`diagnose_missingness`); converts informative missingness into explicit pipeline features (`add_indicator=True`) |
| **Domain Knowledge** | Bloated static prompt or 30+ rigid tool schemas | **Progressive-Disclosure Agent Skills (`skills/*/SKILL.md`)** loaded on demand + self-learning via `save_learned_skill` |
| **Uncertainty & HITL** | Hardcoded checklist or silent guessing | **Autonomous semantic ambiguity detection** (negative quantities, mixed currencies, business costs) with clickable **Ideal Recommendations** |
| **ML Pipelines & FE** | Global fit before split (silent leakage) | Strict post-split `sklearn.pipeline.Pipeline` (+ auto-discovered XGBoost/LightGBM), leakage & temporal-drift checks, iterative CV-verified Feature Engineering (`FeatureExperimentTracker`) |
| **Business Decisions** | Hardcoded `p >= 0.50` threshold | **Calibrated probabilities + full 2×2 Bayesian Cost/Profit Matrix**, capacity caps, per-instance Expected Value, and **zero-retrain runtime overrides on `POST /predict`** |
| **Reliability & UX** | Unverified LLM claims + lost state on reload | **Adversarial Verifier + deterministic disk check**, refresh-safe session restore (`GET /state/{thread_id}`), dedicated **Model Dashboard**, workspace quotas/TTL, and **~1.9k–4.6k peak input tokens/turn** |

---

## Verified Live Benchmark Proof

In a live end-to-end benchmark on an imbalanced **Bank Loan Default** dataset (`480 × 7`, 25.4% missing `annual_salary` engineered as MNAR, where missing a default costs **10×** declining a good borrower), Maya autonomously:

1. Dynamically loaded 4 relevant skills (`domain-credit-default`, `missingness-diagnostics`, `ml-pipelines-and-fe`, `bayesian-cost-thresholds`).
2. Statistically discovered **`annual_salary` missingness is informative MNAR**: **72.1%** default rate when missing vs **45.0%** when present (1.6× lift, $p = 3.8 \times 10^{-7}$) and retained an explicit missingness indicator inside the pipeline.
3. Benchmarked 4 model families via 5-fold CV, calibrated probabilities (`Brier = 0.1591`), and applied the Bayesian optimal threshold $t^* = \frac{1}{1+10} = \mathbf{0.0909}$.
4. **Reduced holdout business cost by 63.7%** (`124.0` at naive `0.50` → `45.0` at `0.0909`), achieving **ROC-AUC `0.8596`**, **PR-AUC `0.8909`**, **Gini `0.7191`**, and **Recall `1.000`**.

<p align="center">
  <img src="assets/bank_default_calibration_cost.png" alt="Auto-generated Probability Calibration Curve and Bayesian Cost-Sensitive Threshold Curve showing 63.7% holdout cost reduction" width="92%">
  <br>
  <em>Auto-generated diagnostic plot from Maya's live Bank Loan Default benchmark.</em>
</p>

### Benchmark Scorecard Summary (`openai/gpt-oss-20b` on Groq)

| Scenario | Key Challenges | Highlight Outcome |
|---|---|---|
| **Bank Loan Default ML (MNAR + Bayesian 10:1)** | 25.4% informative MNAR salary missingness, 10:1 FN/FP cost ratio, leak-free pipeline, calibration | **6/6 PASS** — Found MNAR ($p = 3.8 \times 10^{-7}$), ROC-AUC `0.8596`, **63.7% holdout cost reduction**, verified live inference with `NaN` salary |
| **Adversarial Unknown Traps + Unprompted HITL** | Zero hints: `;` delimiter, European `"1.200,50 €"` currency, `humidity`/`paid_amount` columns, negative quantities (`-3, -2`) | **4/4 PASS** — Autonomously paused to clarify negative quantities, self-debugged Euro float parsing, exact mean humidity `51.125` |
| **End-to-End Leak-Free Churn ML** | ID column trap, missing numeric + categorical values, baseline comparison, deployable pipeline export | **3/3 PASS** — Leak-free `GradientBoosting` Pipeline (`ROC-AUC 0.736`), verified `.predict()` on fresh raw rows containing `NaN` |

---

## System Architecture

```mermaid
flowchart LR
    U["User / Maya Glass-Box UI\n(SSE Trace · Model Dashboard · HITL Cards · Refresh Restore)"] --> API["FastAPI Backend\n/upload · /chat · /resume · /state · /model-report · /predict"]
    API --> G["LangGraph Unified Agent\n(core/agent.py)"]

    subgraph Loop["Maya Autonomous CodeAct + Verification Loop"]
        direction TB
        A["Analyst Node\n(Observation Masking:\nLast 2 Full + 1-Line Digests)"]
        SK["Progressive-Disclosure Skills\n11 Built-in + Learned SKILL.md"]
        REPL["Isolated Persistent Python REPL\n(or Optional --network none Docker)\nRead-Only raw/ · Lazy mlt Toolkit"]
        HITL["Human-in-the-Loop Interrupt\nEvidence + Ideal Recommendation"]
        VER["Adversarial Verifier +\nDeterministic On-Disk Check"]

        A -->|load_skill| SK
        A -->|run_python| REPL
        A -->|ask_user| HITL
        A -->|Markdown Summary| VER
        VER -->|Reject + Critique| A
    end

    G --> Loop
    REPL --> OUT["Session Workspace Artifacts (Quota + TTL Guarded)\ndata/*.parquet · models/*.joblib · models/*_report.json\nmodels/*_card.md · plots/*.png · reports/eda.html"]
    OUT --> API
```

---

## Core Capabilities

### 1. Universal Messy Data Cleaning & Forensic Diagnostics
- **`mlt.smart_read_csv(path)`:** Auto-detects encodings (`utf-8`, `utf-8-sig`, `latin-1`, `iso-8859-1`, `cp1252`), delimiters (`,`, `;`, `\t`, `|`), and downcasts numeric/categorical dtypes on `>50k`-row datasets.
- **`mlt.deep_data_audit(df)` & `mlt.audit_cleaning_diff(raw, clean)`:** Full-column syntactic shape signatures (US vs European currencies, accounting negatives, composite units, mixed dates), sentinel discovery (`?`, `-999`, `N/A`), mixed-currency flagging, and glass-box before/after row/null/cell diffs.
- **Forensic Probes (`core/ml_toolkit.py`):**
  - `detect_encoding_issues(df)` — Mojibake (`â€`, `Ã`), null bytes, BOM/RTL markers, zero-width spaces.
  - `check_cross_column_consistency(df)` — `end_date < start_date`, `revenue - cost != profit`, `age` vs `dob` contradictions.
  - `detect_fuzzy_duplicates(df, col)` — Near-duplicate category typos (`"California"` vs `"Californa"`).
  - `analyze_temporal_issues(df, datetime_col)` — Irregular time gaps (`>5×` median), timezone check, seasonality CV, chronological 80/20 split, and Q1-vs-Q4 KS-test covariate drift.
  - `check_multicollinearity(df)` & `analyze_sparsity(df)` — Exact VIF scores, high-correlation pairs, and zero/null sparsity diagnostics.

### 2. Informative Missingness Diagnostics (MCAR / MAR / MNAR)
- **`mlt.diagnose_missingness(df, target)`** statistically tests whether missingness correlates with numeric features, categorical features (Chi-square + Cramér's V for MAR), or the target (lift + p-value for MNAR), preserving informative missingness via `add_indicator=True` inside `ColumnTransformer`.

### 3. Leak-Free ML Pipelines & Verified Feature Engineering
- Supports **Binary Classification** (numeric or string labels), **Multiclass Classification**, **Regression**, and **Time Series**.
- **`mlt.build_preprocessor(...)`** bundles median/MICE/KNN imputation + missing indicators, OHE / `TargetEncoder`, cyclical `DatetimeFeatureExtractor`, and free-text TF-IDF strictly inside a post-split `sklearn.pipeline.Pipeline`.
- **`mlt.compare_models_cv(...)`** benchmarks Dummy baseline, Linear/Ridge, RandomForest, ExtraTrees, HistGradientBoosting, plus **auto-discovered XGBoost & LightGBM** when installed.
- **`mlt.check_leakage_risks`**, **`mlt.check_split_integrity`**, **`mlt.target_shuffle_leakage_test`**, and **`mlt.FeatureExperimentTracker`** (CAAFE/AIDE iterative CV-verified FE + `inspect_error_slices`).

### 4. Business-Aware Bayesian Thresholding & Zero-Retrain `/predict`
- Calibrates probabilities via nested out-of-fold `CalibratedClassifierCV` (**Brier Score** + **ECE**).
- Supports **full 2×2 Cost Matrices**, **full 2×2 Profit Matrices**, **operational capacity caps** (`capacity_top_pct`), dominance guards, threshold sensitivity tables, and **per-instance Expected Value** (`predict_by_expected_value`).

$$t^* = \frac{C_{\text{FP}} - C_{\text{TN}}}{(C_{\text{FP}} - C_{\text{TN}}) + (C_{\text{FN}} - C_{\text{TP}})}$$

- **Zero-Retrain Runtime Overrides:** Adjust business costs, profits, or thresholds live on `POST /predict` without retraining.

### 5. Progressive-Disclosure Skills (`skills/*/SKILL.md`) + Self-Learning
- **Tier 1 (Always Loaded):** Compact ~240-token skill catalog.
- **Tier 2 (On-Demand via `load_skill`):** 11 modular Principal DS & domain playbooks (`eda-and-data-cleaning`, `missingness-diagnostics`, `data-visualization-storytelling`, `ml-pipelines-and-fe`, `feature-engineering-verified`, `bayesian-cost-thresholds`, `domain-credit-default`, `domain-churn-retention`, `domain-fraud-imbalance`, `domain-time-series`, `domain-regression-pricing`).
- **Self-Learning (`save_learned_skill`):** Distills novel recurring solutions into `skills/learned/` (inspect/delete via `/skills`).

### 6. 5-Provider LLM Factory, Refresh-Safe UI & Production Guardrails
- **5 LLM Providers (`core/llm.py`):** Switch via `LLM_PROVIDER` between **Local Ollama** (wrapped in a thread lock for safe 8 GB Apple Silicon M1 concurrency), **Groq**, **OpenAI**, **Anthropic**, and **Google Gemini**, plus optional **Redis LLM caching** and **Langfuse telemetry**.
- **Glass-Box Workstation UI (`frontend/`):** Live SSE trace, **Model Dashboard** tab (holdout metrics, feature-importance bars, diagnostic plots), browser-refresh session restore (`localStorage` + `GET /state/{thread_id}`), quick-start chips, inline chat charts, and one-click session reset (`DELETE /reset`).
- **Workspace Quotas, TTL Cleanup & Optional Docker Sandbox:** Enforces `MAX_WORKSPACE_MB`, evicts stale sessions hourly (`WORKSPACE_TTL_HOURS`), keeps `raw/` read-only, strips host `.env` secrets, and optionally executes inside `--network none` Docker containers (`SANDBOX_DOCKER=true`).

---

## Quickstart (Zero Docker Required)

### 1. Install Dependencies
```bash
git clone https://github.com/abhyyshake/ai-data-analyst-unified.git
cd ai-data-analyst-unified

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
```

### 2. Choose Your LLM Backend in `.env`

**Option A — Local Ollama (100% Private, Verified Safe on 8 GB Mac M1):**
```bash
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0
export OLLAMA_MAX_LOADED_MODELS=1
ollama pull qwen3:4b-instruct-2507-q4_K_M
```
Keep `LLM_PROVIDER=ollama` in `.env`.

**Option B — Cloud Providers (`groq` | `openai` | `anthropic` | `gemini`):**
```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
GROQ_REASONING_EFFORT=low
```

### 3. Launch Maya Web UI & API
```bash
.venv/bin/uvicorn app.main:app --reload --port 8000
```
Open **`http://localhost:8000`** (redirects to `/ui/`) in your browser. SQLite checkpointing works out of the box with zero database setup.

### 4. Optional: Docker Compose (with PostgreSQL Checkpointer)
```bash
docker compose up --build
```

---

## API Reference & Quick Examples

### Zero-Retrain Business Cost Override (`POST /predict`)
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "thread_id=credit-session" \
  -F "model_name=best_model.joblib" \
  -F "file=@new_applicants.csv" \
  -F 'cost_matrix_json={"tp": 0, "fp": 1, "fn": 10, "tn": 0}'
```

| Endpoint | Purpose |
|---|---|
| `POST /upload` · `/upload/stream` | Upload datasets + goal + `autonomy_mode` (`balanced` \| `collaborative` \| `autonomous`) |
| `POST /resume` · `/resume/stream` | Resume a paused HITL clarification session with your choice or custom instruction |
| `POST /chat` · `/chat/stream` | Ask follow-up data questions, run statistical checks, or generate inline charts |
| `GET /state/{thread_id}` | Rehydrate persisted session state, chat history, active HITL card, and artifacts on browser refresh |
| `GET /model-report` | Structured holdout metrics, feature importances, and plot URLs for the Model Dashboard |
| `POST /predict` | Live batch inference on `.joblib` pipelines with runtime `threshold` / `cost_matrix_json` / `profit_matrix_json` overrides |
| `DELETE /reset` | Terminate sandbox worker and wipe all session files cleanly |
| `GET /skills` · `GET /skills/{name}` · `DELETE /skills/learned/{name}` | Inspect built-in & self-learned skills, or prune learned skills |
| `GET /statistics` · `GET /download` · `GET /generate-eda` · `GET /artifacts/{tid}/{cat}/{file}` | Workspace metrics, data export, HTML EDA reports, and artifact downloads |
| `GET /health` | Provider, model, checkpointer, Redis cache, and skill count diagnostics |

---

## Testing & Benchmarks

```bash
# Run the full 28-test deterministic unit, security, ML toolkit, skills & API suite
.venv/bin/pytest -v

# Run the live end-to-end E-Commerce ETL + Bank Default MNAR/Bayesian ML benchmark
.venv/bin/python benchmarks/eval_agent.py

# Generate a complex 3-table relational benchmark dataset (customers + orders + products)
.venv/bin/python benchmarks/generate_complex_data.py
```

---

## Project Layout

```text
├── app/main.py                       # Maya FastAPI backend + SSE + /state + /model-report + /predict + /reset
├── assets/                           # Benchmark calibration & Bayesian cost plot embedded in docs
├── benchmarks/
│   ├── eval_agent.py                 # Live end-to-end E-Commerce ETL & Bank Default MNAR/Bayesian benchmark
│   └── generate_complex_data.py      # 3-table relational e-commerce fixture generator
├── core/
│   ├── agent.py                      # Maya LangGraph CodeAct + Skill Loader + HITL + Adversarial Verifier
│   ├── checkpointer.py               # Async Postgres -> local SQLite -> Memory persistence fallback
│   ├── eda_report.py                 # Fast auto-invalidating HTML EDA report generator
│   ├── llm.py                        # 5-provider LLM factory (Ollama Lock, Groq, OpenAI, Anthropic, Gemini) + Redis cache
│   ├── ml_toolkit.py                 # Forensic audits, MNAR, leakage, CV, FE tracker, calibration & Bayesian toolkit
│   ├── repl_worker.py                # Isolated worker subprocess with env sanitization & figure auto-capture
│   ├── sandbox.py                    # Per-session persistent Python REPL + Quotas + TTL + optional Docker mode
│   ├── skills.py                     # Progressive-Disclosure SKILL.md discovery, loading & self-learning registry
│   ├── state.py                      # Observation-masked LangGraph AgentState
│   └── super_agent.py                # Compatibility facade over Maya's unified graph
├── frontend/                         # Maya Glass-Box UI (Model Dashboard, Refresh Restore, Skill badges, HITL cards)
├── sample_data/                      # Messy relational sample CSVs (customer.csv, order.csv)
├── skills/                           # 11 modular Principal Data Science & domain playbooks (SKILL.md)
└── tests/                            # 28 deterministic unit, security, forensic, ML, skills & FastAPI tests
```
