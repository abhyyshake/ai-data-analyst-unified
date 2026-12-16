# Autonomous AI Data Scientist & ML Agent

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20SSE-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LLM Support](https://img.shields.io/badge/LLM-Local%20Ollama%20%7C%20Groq-FF6F00)](#quickstart-zero-docker-required)
[![Tests](https://img.shields.io/badge/Pytest-26%2F26%20Passing-2EA44F)](#testing--benchmarks)

> **A Glass-Box, Skill-Driven Autonomous Data Scientist & Machine Learning Agent** — no hardcoded preprocessing templates, no blind `dropna()`, no data leakage, and no arbitrary `0.50` probability thresholds.

Upload messy real-world datasets, choose how involved you want to be (`collaborative`, `balanced`, or `autonomous`), and watch the agent inspect raw formats, statistically diagnose informative missingness (**MCAR / MAR / MNAR**), ask data-grounded clarification questions with **Ideal Recommendations**, engineer & validate leak-free ML pipelines, optimize **Bayesian cost/profit decision thresholds**, verify its own work via an independent **Adversarial Verifier**, and serve live zero-retrain predictions.

---

## Why This Is Different

Most "AI Data Analyst" demos wrap a single prompt around `pandas`, blindly drop missing rows, scramble `DD/MM/YYYY` dates, leak test statistics during imputation, and ship uncalibrated models stuck at a `0.50` cutoff. This system is engineered around **Principal Data Science practices**:

| Capability | Typical Auto-EDA / Pandas Agents | This System |
|---|---|---|
| **Data Cleaning** | Hardcoded templates or blind `.dropna()` | **Generalist CodeAct Python REPL** + full-column shape probe (`deep_data_audit`) & before/after glass-box diff (`audit_cleaning_diff`) |
| **Missing Data** | Blindly fills median/mode or drops rows | **Statistical MCAR / MAR / MNAR testing** (`diagnose_missingness`); converts informative missingness into explicit pipeline features (`add_indicator=True`) |
| **Domain Knowledge** | Bloated static system prompt or rigid if/else | **Progressive-Disclosure Agent Skills (`skills/*/SKILL.md`)** loaded on demand + self-learning via `save_learned_skill` |
| **Uncertainty & HITL** | Hardcoded checklist or silent guessing | **Autonomous semantic ambiguity detection** (e.g., negative quantities, mixed currencies, business costs) with clickable **Ideal Recommendations** |
| **ML Pipelines & FE** | Global fit before split (silent leakage) | Strict post-split `sklearn.pipeline.Pipeline`, leakage & split-integrity checks, iterative CV-verified Feature Engineering (`FeatureExperimentTracker`) |
| **Business Decisions** | Hardcoded `p >= 0.50` threshold | **Calibrated probabilities + full 2×2 Bayesian Cost/Profit Matrix**, capacity caps, per-instance Expected Value, and **zero-retrain runtime overrides on `POST /predict`** |
| **Reliability & Cost** | Unverified LLM claims + huge token bills | **Independent Adversarial Verifier + deterministic on-disk deliverable check** + observation masking (**~1.9k–4.6k peak input tokens/turn** — runs on local 8 GB M1 Ollama or Groq free tier) |

---

## Verified Live Benchmark Proof

In a live end-to-end benchmark on an imbalanced **Bank Loan Default** dataset (`480 × 7`, 25.4% missing `annual_salary` engineered as MNAR, where missing a default costs **10×** declining a good borrower), the agent autonomously:

1. Dynamically loaded 4 relevant skills (`domain-credit-default`, `missingness-diagnostics`, `ml-pipelines-and-fe`, `bayesian-cost-thresholds`).
2. Statistically discovered **`annual_salary` missingness is informative MNAR**: **72.1%** default rate when missing vs **45.0%** when present (1.6× lift, $p = 3.8 \times 10^{-7}$) and retained an explicit missingness indicator inside the pipeline.
3. Benchmarked 4 model families via 5-fold CV, calibrated probabilities (`Brier = 0.1591`), and applied the Bayesian optimal threshold $t^* = \frac{1}{1+10} = \mathbf{0.0909}$.
4. **Reduced holdout business cost by 63.7%** (`124.0` at naive `0.50` → `45.0` at `0.0909`), achieving **ROC-AUC `0.8596`**, **PR-AUC `0.8909`**, **Gini `0.7191`**, and **Recall `1.000`**.

<p align="center">
  <img src="assets/bank_default_calibration_cost.png" alt="Auto-generated Probability Calibration Curve and Bayesian Cost-Sensitive Threshold Curve showing 63.7% holdout cost reduction" width="92%">
  <br>
  <em>Auto-generated diagnostic plot from the live Bank Loan Default benchmark (<code>workspaces/bench_credit_mnar_v2/plots/best_model_calibration_cost.png</code>).</em>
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
    U["User / Glass-Box Web UI\n(SSE Stream + Chat + HITL Cards)"] --> API["FastAPI Backend\n/upload · /chat · /resume · /predict"]
    API --> G["LangGraph Unified Agent\n(core/agent.py)"]

    subgraph Loop["Autonomous CodeAct + Verification Loop"]
        direction TB
        A["Analyst Node\n(Observation Masking:\nLast 2 Full + 1-Line Digests)"]
        SK["Progressive-Disclosure Skills\n11 Built-in + Learned SKILL.md"]
        REPL["Isolated Persistent Python REPL\nRead-Only raw/ · Lazy mlt Toolkit\nAuto-Captured Matplotlib Plots"]
        HITL["Human-in-the-Loop Interrupt\nEvidence + Ideal Recommendation"]
        VER["Adversarial Verifier +\nDeterministic On-Disk Check"]

        A -->|load_skill| SK
        A -->|run_python| REPL
        A -->|ask_user| HITL
        A -->|Markdown Summary| VER
        VER -->|Reject + Critique| A
    end

    G --> Loop
    REPL --> OUT["Session Workspace Artifacts\ndata/*.parquet · models/*.joblib\nmodels/*_card.md · plots/*.png · reports/eda.html"]
    OUT --> API
```

---

## Core Capabilities

### 1. Universal Messy Data Cleaning & Glass-Box Verification
- Handles multi-file joins (key overlap & 1:1 / 1:N / M:N cardinality checks), mixed `YYYY-MM-DD` / `DD/MM/YYYY` dates without month scrambling, European vs US currencies, accounting negatives (`"($1,200.50)"`), composite strings (`"120/80 mmHg"`, `"$50k-$70k"`), mixed-currency flagging (never blindly sums USD + EUR/INR), and sentinel discovery (`?`, `-999`, `N/A`).
- **`mlt.deep_data_audit(df)`** inspects full-column syntactic patterns beyond `.head()`.
- **`mlt.audit_cleaning_diff(raw_df, clean_df)`** audits row delta, null spikes, dtype changes, stringified nulls, and mutated cell samples.

### 2. Informative Missingness Diagnostics (MCAR / MAR / MNAR)
- **`mlt.diagnose_missingness(df, target)`** runs statistical tests across numeric predictors (Mann-Whitney / correlation), categorical predictors (Chi-square + Cramér's V for MAR), and target-rate lift + p-values for MNAR.
- Preserves informative missingness via `add_indicator=True` inside `ColumnTransformer` instead of erasing signal.

### 3. Leak-Free ML Pipelines & Verified Feature Engineering
- Supports **Binary Classification** (numeric or string labels), **Multiclass Classification**, **Regression**, and **Time Series**.
- **`mlt.build_preprocessor(...)`** bundles median/MICE/KNN imputation + missing indicators, OHE / `TargetEncoder`, cyclical `DatetimeFeatureExtractor`, and free-text TF-IDF strictly inside a post-split `sklearn.pipeline.Pipeline`.
- **`mlt.check_leakage_risks`**, **`mlt.check_split_integrity`**, and **`mlt.target_shuffle_leakage_test`** catch post-outcome proxies and entity/temporal leakage.
- **`mlt.FeatureExperimentTracker`** performs CAAFE/AIDE-style iterative feature engineering, keeping only candidate features that measurably improve out-of-fold CV, plus `inspect_error_slices` to diagnose worst failure segments.

### 4. Business-Aware Bayesian Thresholding & Zero-Retrain `/predict`
- Calibrates probabilities via nested out-of-fold `CalibratedClassifierCV` (audited with **Brier Score** and **ECE**).
- Supports **simple FP/FN costs**, **full 2×2 Cost Matrices** (`tp`, `fp`, `fn`, `tn`), **full 2×2 Profit Matrices**, **operational capacity caps** (`capacity_top_pct`), dominance guards, threshold sensitivity tables, and **per-instance expected value** (`predict_by_expected_value`) when every transaction/loan has its own dollar value.
- Closed-form Bayes optimal cutoff:

$$t^* = \frac{C_{\text{FP}} - C_{\text{TN}}}{(C_{\text{FP}} - C_{\text{TN}}) + (C_{\text{FN}} - C_{\text{TP}})}$$

- **Zero-Retrain Runtime Overrides:** Adjust business costs, profits, or decision thresholds live on `POST /predict` without retraining the model.

### 5. Progressive-Disclosure Agent Skills (`skills/*/SKILL.md`) + Self-Learning
- **Tier 1 (Always Loaded):** Compact skill catalog (~240 tokens) so the context window stays lean.
- **Tier 2 (On-Demand via `load_skill`):** 11 modular Principal DS & domain playbooks:
  - **Core:** `eda-and-data-cleaning`, `missingness-diagnostics`, `data-visualization-storytelling`, `ml-pipelines-and-fe`, `feature-engineering-verified`, `bayesian-cost-thresholds`
  - **Domain:** `domain-credit-default`, `domain-churn-retention`, `domain-fraud-imbalance`, `domain-time-series`, `domain-regression-pricing`
- **Self-Learning (`save_learned_skill`):** When the agent solves a novel recurring data pattern, it can persist a reusable playbook under `skills/learned/` (manageable via `GET /skills` and `DELETE /skills/learned/{name}`).
- **Zero-Code Extensibility:** Add any new domain playbook by dropping a markdown file at `skills/<your-domain>/SKILL.md`:

```markdown
---
name: domain-supply-chain
category: domain
description: Lead-time forecasting, stockout asymmetry, and supplier delay diagnostics.
---
# Supply Chain & Inventory Best Practices
- Quantify stockout vs overstock holding cost asymmetry before selecting quantile/threshold cutoffs.
...
```

### 6. Live Glass-Box UI, On-Demand Charts & Dual LLM Support
- **Live SSE Streaming (`/upload/stream`, `/chat/stream`, `/resume/stream`):** Watch reasoning steps, activated skill badges, Python execution outputs, and Verifier checks in real time.
- **Interactive Follow-Up Chat:** Ask ad-hoc analytical questions (*"how many missing values are there and where?"*) or request custom charts (*"plot default rate by salary missingness"*) — Matplotlib plots auto-save and render inline in chat.
- **Hardened Sandbox Security:** Per-session workspace isolation (`workspaces/{thread_id}/`), read-only `raw/` originals, host `.env` secret stripping, bounded stdout/stderr, and execution timeouts.
- **Dual LLM Backend (`core/llm.py`):** Runs locally on **8 GB Apple Silicon (M1/M2/M3)** via Ollama (`qwen3:4b-instruct-2507-q4_K_M`) OR in the cloud via **Groq** (`openai/gpt-oss-20b`).

---

## Quickstart (Zero Docker Required)

### 1. Install Dependencies
```bash
git clone https://github.com/kapoor-abhi/ai-data-analyst-unified.git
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

**Option B — Groq Cloud (Fast Free Tier):**
Set in `.env`:
```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
GROQ_REASONING_EFFORT=low
```

### 3. Launch the Glass-Box Web UI & API
```bash
.venv/bin/uvicorn app.main:app --reload --port 8000
```
Open **`http://localhost:8000/ui`** in your browser (SQLite checkpointing works automatically with zero database setup).

### 4. Optional: Docker Compose (with PostgreSQL Checkpointer)
```bash
docker compose up --build
```

---

## API Quick Examples

### Run Analysis & Modeling (`POST /upload` or `/upload/stream`)
```bash
curl -X POST "http://localhost:8000/upload" \
  -F "files=@sample_data/customer.csv" \
  -F "files=@sample_data/order.csv" \
  -F "thread_id=ecom-demo" \
  -F "autonomy_mode=balanced" \
  -F "goal=Clean both tables without dropping valid rows, merge them, and summarize high-priority revenue."
```

### Live Predictions with Zero-Retrain Business Cost / Profit Overrides (`POST /predict`)
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "thread_id=credit-session" \
  -F "model_filename=best_model.joblib" \
  -F "file=@new_applicants.csv" \
  -F 'cost_matrix_json={"tp": 0, "fp": 1, "fn": 10, "tn": 0}'
```

| Endpoint | Purpose |
|---|---|
| `POST /upload` · `/upload/stream` | Upload datasets + goal + `autonomy_mode` (`balanced` \| `collaborative` \| `autonomous`) |
| `POST /resume` · `/resume/stream` | Resume a paused HITL clarification session with your choice or custom instruction |
| `POST /chat` · `/chat/stream` | Ask follow-up data questions, run statistical checks, or generate inline charts |
| `POST /predict` | Run batch inference on saved `.joblib` pipelines with optional runtime `threshold` / `cost_matrix_json` / `profit_matrix_json` overrides |
| `GET /skills` · `GET /skills/{name}` · `DELETE /skills/learned/{name}` | Inspect built-in & self-learned skills, or prune learned skills |
| `GET /statistics` · `GET /download` · `GET /generate-eda` · `GET /artifacts/{tid}/{cat}/{file}` | Inspect workspace metrics, download cleaned Parquet/CSV/models, generate HTML EDA reports, or fetch plots |
| `GET /health` | Provider, model, checkpointer, and loaded-skill health diagnostics |

---

## Testing & Benchmarks

```bash
# Run the full 26-test deterministic unit, security, ML toolkit, skills & API suite
.venv/bin/pytest -v

# Run the live end-to-end E-Commerce ETL + Bank Default MNAR/Bayesian ML benchmark
.venv/bin/python benchmarks/eval_agent.py
```

---

## Project Layout

```text
├── app/main.py                 # FastAPI backend + SSE streaming + zero-retrain /predict + /skills API
├── assets/                     # Visual benchmark artifacts embedded in documentation
├── benchmarks/eval_agent.py    # Live end-to-end E-Commerce ETL & Bank Default MNAR/Bayesian benchmark
├── core/
│   ├── agent.py                # Unified LangGraph CodeAct + Skill Loader + HITL + Adversarial Verifier
│   ├── checkpointer.py         # Async Postgres -> local SQLite -> Memory persistence fallback
│   ├── eda_report.py           # Fast auto-invalidating HTML EDA report generator
│   ├── llm.py                  # Provider-agnostic Groq + Local Ollama factory
│   ├── ml_toolkit.py           # Composable audit, MNAR, leakage, CV, FE tracker, calibration & Bayesian toolkit
│   ├── repl_worker.py          # Isolated worker subprocess with env sanitization & figure auto-capture
│   ├── sandbox.py              # Per-session persistent Python REPL manager (read-only raw/)
│   ├── skills.py               # Progressive-Disclosure SKILL.md discovery, loading & self-learning registry
│   ├── state.py                # Observation-masked LangGraph AgentState
│   └── super_agent.py          # Compatibility facade over the unified graph
├── frontend/                   # Glass-Box SSE UI (Involvement selector, Skill badges, HITL cards, inline charts)
├── sample_data/                # Messy relational sample CSVs (customer.csv, order.csv)
├── skills/                     # 11 modular Principal Data Science & domain playbooks (SKILL.md)
└── tests/                      # 26 deterministic unit, security, ML toolkit, skills & FastAPI tests
```
