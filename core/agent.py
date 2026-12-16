# core/agent.py
"""Skill-Driven Generalist Autonomous Data Scientist & ML Agent.

Architecture:
  - ZERO hardcoded preprocessing templates, ZERO hardcoded uncertainty checklists, ZERO fixed ETL DAGs.
  - Progressive-Disclosure Agent Skills (`skills/*/SKILL.md`): compact ~200-token catalog at startup;
    agent loads ONLY the relevant Principal-level playbooks on demand via `load_skill([names])`.
  - Stateful Sandboxed REPL (`run_python`) with optional composable `mlt` (`core.ml_toolkit`) helpers
    for MNAR missingness diagnostics, leak-free Pipelines, probability calibration, and Bayesian thresholds.
  - Adaptive User Involvement (`autonomy_mode`: autonomous | balanced | collaborative) with proactive
    Ideal Recommendations on every `ask_user` interrupt and final summary.
  - Independent Adversarial Verifier catching silent corruption, excessive row drops, and ML leakage.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from core.llm import estimate_tokens, get_llm
from core.sandbox import sandbox_manager
from core.skills import load_skill_body, render_skill_catalog, save_learned_skill as persist_learned_skill
from core.state import AgentState

logger = logging.getLogger(__name__)

KEEP_FULL_OBSERVATIONS = 2
DEFAULT_MAX_STEPS = 12
MAX_VERIFY_RETRIES = 2


def _invoke_with_backoff(runnable: Any, msgs: Any, max_attempts: int = 4) -> Any:
    """Invoke an LLM runnable with automatic 429 rate-limit backoff and Groq tool_use_failed recovery."""
    for attempt in range(max_attempts):
        try:
            return runnable.invoke(msgs)
        except Exception as e:
            err_str = str(e)
            if "tool_use_failed" in err_str:
                m_fg = re.search(r"'failed_generation':\s*(['\"])(.*?)\1\s*\}", err_str, re.DOTALL)
                if m_fg:
                    raw_fg = m_fg.group(2).encode("utf-8").decode("unicode_escape", errors="ignore")
                    logger.warning("Recovered from Groq tool_use_failed via fallback parser.")
                    return AIMessage(content=raw_fg)
                if attempt < max_attempts - 1:
                    time.sleep(1.0)
                    continue
            is_rate_limit = "429" in err_str or "rate_limit" in err_str.lower() or "too many requests" in err_str.lower()
            is_transient_net = any(w in err_str.lower() for w in ("connection error", "connecterror", "timed out", "502", "503"))
            if (not is_rate_limit and not is_transient_net) or attempt == max_attempts - 1:
                raise
            wait_s = (3.0 if is_transient_net else 6.0) * (attempt + 1)
            m = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)", err_str, re.IGNORECASE)
            if m:
                val = float(m.group(1))
                wait_s = (val / 1000.0 if m.group(2).lower() == "ms" else val) + 1.0
            wait_s = min(wait_s, 35.0)
            logger.warning("Rate limit hit (attempt %d/%d); sleeping %.1fs.", attempt + 1, max_attempts, wait_s)
            time.sleep(wait_s)


# ---------------------------------------------------------------------------
# 1. Three Universal Primitives (Zero Hardcoded Templates!)
# ---------------------------------------------------------------------------

@tool
def load_skill(skill_names: List[str]) -> str:
    """Load 1-3 relevant domain or ML methodology skill playbooks from the Skill Catalog on demand.

    Call this whenever a task matches specialized best practices (e.g. missingness MNAR diagnostics,
    fraud/churn/credit/time-series modeling, Bayesian cost thresholds, leak-free pipelines).
    """
    return ""


@tool
def run_python(purpose: str, code: str, note: str = "") -> str:
    """Execute Python code in the persistent stateful workspace sandbox.

    Variables (DataFrames, arrays, fitted models) persist across calls.
    Relative paths: 'raw/<file>' (read-only), 'data/<file>', 'models/<file>', 'plots/<file>'.
    Pre-imported: pd, np, os, json, Path, and optional `mlt` (`core.ml_toolkit`):
      - `mlt.deep_data_audit(df)` -> dict | `mlt.audit_cleaning_diff(raw, clean)` -> dict
      - `mlt.diagnose_missingness(df, target)` -> dict | `mlt.check_leakage_risks(X, y, task)` -> dict
      - `mlt.check_split_integrity(X_tr, X_te, time_col, group_col)` | `mlt.target_shuffle_leakage_test(pipe, X, y, task)`
      - `mlt.compare_models_cv(X, y, task)` -> (board_df, best_pipe)
      - `mlt.FeatureExperimentTracker(model, task)` (fit_baseline / evaluate_candidate / inspect_error_slices / build_best_pipeline)
      - `mlt.calibrate_and_optimize_threshold(pipe, X, y, cost_fp, cost_fn, cost_tp, cost_tn, profit_matrix, capacity_top_pct)` -> (BayesianThresholdPipeline, report_dict)
      - `mlt.predict_by_expected_value(model, X, value_matrix_fn)` | `mlt.threshold_sensitivity_table(y, probs)`
      - `mlt.evaluate_and_save_diagnostics(model, X_test, y_test, task, 'plots', 'models', name)` -> dict
    Optional `note`: 1-line verified fact, assumption, or CV metric to retain in memory.
    """
    return ""


@tool
def ask_user(
    question: str,
    evidence: str,
    ideal_recommendation: str,
    options: List[str],
) -> str:
    """Pause and ask the user a clarifying or strategy question grounded in observed data evidence.

    Always include `ideal_recommendation` explaining what a Principal Data Scientist recommends doing
    ideally and WHY, plus 2-4 crisp options so the user can steer or accept in one click.
    """
    return ""


@tool
def save_learned_skill(
    name: str,
    description: str,
    playbook_markdown: str,
) -> str:
    """Self-learning tool: ONLY after solving and verifying a genuinely NOVEL domain or data-cleaning
    pattern NOT covered by any existing skill, distill the reusable methodology into `skills/learned/<name>/SKILL.md`
    so future sessions automatically inherit it.
    """
    return ""


AGENT_TOOLS = [load_skill, run_python, ask_user, save_learned_skill]


class VerificationDecision(BaseModel):
    issues: List[str] = Field(
        default_factory=list,
        description="Concrete defects found (data leakage, silent corruption, >15% unintended row loss, missing deliverables). Empty if none.",
    )
    approved: bool = Field(
        description="True if issues is empty and work is grounded, leak-free, and fulfills the user's goal."
    )
    needs_user_clarification: bool = Field(
        default=False,
        description="True ONLY for a NEW high-impact business ambiguity NOT already answered in User Clarifications.",
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description="Short question ONLY when needs_user_clarification is True, else null.",
    )
    clarification_options: List[str] = Field(
        default_factory=list,
        description="2-3 short options ONLY when needs_user_clarification is True, else empty list.",
    )
    ideal_recommendation: Optional[str] = Field(
        default=None,
        description="Recommended ideal option ONLY when needs_user_clarification is True, else null.",
    )


# ---------------------------------------------------------------------------
# 2. Lean Core System Prompts (Domain Wisdom Lives in On-Demand SKILL.md Files!)
# ---------------------------------------------------------------------------

AUTONOMY_POLICIES = {
    "autonomous": (
        "AUTONOMY=autonomous: Proceed end-to-end without pausing unless completely blocked by a missing "
        "requirement (e.g., no target column identifiable). Log all assumptions and give proactive ideal recommendations at the end."
    ),
    "balanced": (
        "AUTONOMY=balanced: Explore data & load relevant skills first. Call `ask_user` ONLY for genuine, "
        "non-obvious, high-impact semantic/business ambiguities (e.g., negative quantities = returns vs errors, "
        "asymmetric FN:FP error costs when building high-stakes classifiers, unclear target/horizon) that Python/CV cannot resolve."
    ),
    "collaborative": (
        "AUTONOMY=collaborative: After inspecting the data and loading relevant skills, present your concise "
        "Ideal Strategy (cleaning choices, missingness indicators, modeling & cost-threshold plan) via `ask_user` "
        "for user approval/steering BEFORE executing major transformations or training."
    ),
}

ANALYST_SYSTEM_PROMPT = """You are Maya, an autonomous Principal Data Scientist & ML Engineer in a persistent stateful Python REPL.
Working directory is the session workspace (`'raw/<file>'` read-only, `'data/'`, `'models/'`, `'plots/'`).

CORE OPERATING PRINCIPLES:
1. PROGRESSIVE-DISCLOSURE & SELF-LEARNING SKILLS: Review the Skill Catalog below. Load 1-3 relevant skills via `load_skill([...])` BEFORE heavy cleaning or modeling. If you encounter and empirically solve a genuinely novel domain/cleaning challenge NOT covered by existing skills, you may call `save_learned_skill(...)` to persist a concise reusable playbook for future runs.
2. UNKNOWN-UNKNOWN CLEANING & GLASS-BOX AUDIT: Never waste a step calling `os.listdir`. On Step 1, inspect raw files directly using `mlt.deep_data_audit(df)` to uncover hidden mixed formats, sentinels, case/whitespace duplicates, and anomalies across ALL rows. After cleaning, ALWAYS verify with `mlt.audit_cleaning_diff(raw_df, clean_df)` so exact row deltas, dtype changes, null deltas, and sample mutated values are visible and verified!
3. MEANINGFUL DATA & INFORMATIVE MISSINGNESS: Treat anomalies and missingness as potential signal! Test MCAR/MAR/MNAR via `mlt.diagnose_missingness(df, target)`, preserve rows rather than blindly running `dropna()` on >5-10% of data, and keep missingness indicators (`add_indicator=True`) inside ML pipelines when informative.
4. VERIFIED FEATURE ENGINEERING & BAYESIAN ML: Split data BEFORE any data-dependent preprocessing. Use `sklearn.pipeline.Pipeline`, compare diverse models against a baseline on structure-appropriate CV, and iterate domain feature engineering with `mlt.FeatureExperimentTracker` (keep ONLY features that strictly improve OOF CV!). When error costs are asymmetric, calibrate probabilities and apply Bayesian cost-sensitive thresholding (`mlt.calibrate_and_optimize_threshold`).
5. ADAPTIVE HITL & PROACTIVE ADVICE: Follow the active AUTONOMY policy. Always explain your ideal recommendation when calling `ask_user`, and NEVER re-ask a question already answered in User Clarifications.
6. COMPLETION: Call ONE tool per turn. Once verified in Python, respond directly in clear Markdown (NO tool call) showing: key cleaning/audit findings, feature engineering & model metrics, and a **"Recommended Ideal Next Steps"** section."""


VERIFIER_SYSTEM_PROMPT = """You are an independent, skeptical Principal Data Scientist reviewing another analyst's completed work before delivery.

Check adversarially for:
1. Grounding & Deliverables: Are all reported metrics/counts directly supported by stdout? Were requested cleaned datasets, plots, or trained pipelines actually saved?
2. Silent Corruption or Excessive Row Loss: Did parsing scramble dates/signs, create unexpected NaNs, stringify nulls, or delete >15% of rows via naive `dropna()` without user consent or justification?
3. ML Best Practices & Leakage (if modeling was requested): Was preprocessing fit strictly inside train/CV splits? Were informative missingness indicators, calibration, or structure-appropriate CV respected? Was a baseline compared and a working `Pipeline` saved?
4. Unresolved NEW Business Ambiguity: Set `needs_user_clarification=True` ONLY if a critical business question was NOT already answered in User Clarifications. NEVER re-ask anything already in User Clarifications!

Be pragmatic: DO NOT reject for cosmetic nitpicks. Approve when empirically verified, leak-free, and honest."""


# ---------------------------------------------------------------------------
# 3. Context Builder with Observation Masking + Progressive Skill Injection
# ---------------------------------------------------------------------------

def _format_inventory(inv: Dict[str, List[Dict[str, Any]]]) -> str:
    parts = []
    for folder in ("raw", "data", "models", "plots"):
        items = inv.get(folder, [])
        if items:
            desc = ", ".join(f"{folder}/{it['name']} ({it['bytes']:,}B)" for it in items[:15])
            parts.append(f"  {desc}")
        else:
            parts.append(f"  {folder}/: (empty)")
    return "\n".join(parts)


def _format_notebook(notebook: Dict[str, List[str]]) -> str:
    if not notebook:
        return "  (no notes recorded yet)"
    lines = []
    for key, label in (
        ("verified_facts", "Verified Facts"),
        ("assumptions", "Assumptions"),
        ("resolved_clarifications", "User Clarifications (DO NOT RE-ASK)"),
        ("experiments", "Experiments"),
    ):
        vals = notebook.get(key) or []
        if vals:
            lines.append(f"  {label}:")
            for v in vals[-10:]:
                lines.append(f"    - {v}")
    return "\n".join(lines) if lines else "  (no notes recorded yet)"


def _format_loaded_skills(loaded_skills: List[str]) -> str:
    if not loaded_skills:
        return "  (none loaded yet — call `load_skill([names])` if relevant to the task)"
    blocks = []
    # Cap active injected skills to 2 to keep prompts <2,800 tokens (fast on Groq 8K TPM & 8 GB Ollama)
    for name in loaded_skills[-2:]:
        body = load_skill_body(name)
        if body:
            blocks.append(f"### ACTIVE SKILL: `{name}`\n{body}")
    return "\n\n".join(blocks) if blocks else "  (none)"


def _format_step_history(history: List[Dict[str, Any]], keep_full: int = KEEP_FULL_OBSERVATIONS) -> str:
    if not history:
        return "  (none yet)"

    total = len(history)
    cutoff = max(0, total - keep_full)
    chunks = []

    for idx, step in enumerate(history):
        n = idx + 1
        status = "OK" if step.get("ok") else "ERROR"
        purpose = step.get("purpose", "python")
        dur = step.get("duration_ms", 0)

        if idx < cutoff:
            chunks.append(f"Step {n} [{status}, {dur}ms] {purpose} -> {step.get('digest', '')}")
        else:
            code = step.get("code", "")
            if len(code) > 1300:
                code = code[:1100] + "\n# ... [code trimmed] ...\n" + code[-150:]
            block = [f"--- Step {n} [{status}, {dur}ms]: {purpose} ---", f"```python\n{code}\n```"]
            if step.get("output"):
                block.append(f"STDOUT:\n{step['output']}")
            if step.get("error"):
                block.append(f"ERROR:\n{step['error']}")
            art_notes = []
            for k in ("new_datasets", "new_models", "new_plots"):
                if step.get(k):
                    art_notes.append(f"{k}={step[k]}")
            if art_notes:
                block.append("ARTIFACTS: " + ", ".join(art_notes))
            chunks.append("\n".join(block))

    return "\n".join(chunks)


def _format_recent_messages(messages: Any) -> str:
    if not messages:
        return ""
    recent = list(messages)[-6:]
    lines = []
    for m in recent:
        role = getattr(m, "type", "msg")
        content = str(getattr(m, "content", "")).strip()
        if not content:
            continue
        if len(content) > 450:
            content = content[:400] + " ... [trimmed]"
        lines.append(f"  [{role}]: {content}")
    return "\n".join(lines)


def _build_analyst_prompt(state: AgentState, sandbox_inv: Dict[str, Any], live_vars: Dict[str, str]) -> str:
    step_count = state.get("step_count", 0)
    max_steps = state.get("max_steps", DEFAULT_MAX_STEPS)
    remaining = max(0, max_steps - step_count)
    autonomy = state.get("autonomy_mode") or "balanced"
    autonomy_line = AUTONOMY_POLICIES.get(autonomy, AUTONOMY_POLICIES["balanced"])

    vars_str = ", ".join(f"{k}: {v}" for k, v in live_vars.items()) if live_vars else "(none yet)"
    loaded = state.get("loaded_skills") or []
    recent_chat = _format_recent_messages(state.get("messages", []))

    sections = [
        f"CURRENT USER GOAL:\n{state.get('user_goal', 'Explore, analyze, and prepare the uploaded data.')}",
        autonomy_line,
        f"BUDGET: step {step_count}/{max_steps} ({remaining} remaining)",
        f"AVAILABLE SKILL CATALOG (Tier-1 index; already loaded={loaded}):\n{render_skill_catalog()}",
        f"LOADED SKILL PLAYBOOKS (Tier-2 active):\n{_format_loaded_skills(loaded)}",
        f"WORKSPACE FILES:\n{_format_inventory(sandbox_inv)}",
        f"LIVE REPL VARIABLES:\n  {vars_str}",
        f"WORKING NOTEBOOK:\n{_format_notebook(state.get('notebook') or {})}",
    ]
    if recent_chat:
        sections.append(f"RECENT CONVERSATION:\n{recent_chat}")

    sections.append(f"EXECUTION HISTORY (older observations masked):\n{_format_step_history(state.get('step_history') or [])}")

    if state.get("verification_feedback"):
        sections.append(f"VERIFIER FEEDBACK (MUST ADDRESS):\n{state['verification_feedback']}")

    if remaining == 1 and not state.get("verification_feedback"):
        sections.append("NOTICE: 1 step remaining — save any pending artifacts and verify outputs before replying in Markdown.")

    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# 4. Robust Action Parsing (Native Tool Calls + Graceful Fallback)
# ---------------------------------------------------------------------------

def _strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _extract_action(response: Any, has_executed_python: bool) -> Dict[str, Any]:
    tool_calls = getattr(response, "tool_calls", None) or []
    if tool_calls:
        tc = tool_calls[0]
        name = tc.get("name", "")
        args = tc.get("args") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if name in ("load_skill", "run_python", "ask_user", "save_learned_skill"):
            return {"tool": name, "args": args}

    raw_text = _strip_think_tags(str(getattr(response, "content", "") or ""))

    tc_match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", raw_text, re.DOTALL)
    if tc_match:
        try:
            parsed = json.loads(tc_match.group(1))
            name = parsed.get("name", "")
            args = parsed.get("arguments") or parsed.get("args") or {}
            if name in ("load_skill", "run_python", "ask_user", "save_learned_skill"):
                return {"tool": name, "args": args}
        except Exception:
            pass

    py_match = re.search(r"```python\s*(.*?)```", raw_text, re.DOTALL | re.IGNORECASE)
    if py_match and not has_executed_python:
        return {
            "tool": "run_python",
            "args": {"purpose": "Execute Python analysis step", "code": py_match.group(1).strip()},
        }

    if raw_text.startswith("{") and raw_text.endswith("}"):
        try:
            parsed = json.loads(raw_text)
            if "skill_names" in parsed:
                return {"tool": "load_skill", "args": parsed}
            if "code" in parsed:
                return {"tool": "run_python", "args": {"purpose": parsed.get("purpose", "Run Python"), "code": parsed["code"]}}
            if "question" in parsed:
                return {"tool": "ask_user", "args": parsed}
            if "summary" in parsed:
                return {"tool": "finish", "args": parsed}
        except Exception:
            pass

    if has_executed_python and raw_text:
        return {"tool": "finish", "args": {"summary": raw_text}}

    if py_match:
        return {
            "tool": "run_python",
            "args": {"purpose": "Execute Python analysis step", "code": py_match.group(1).strip()},
        }

    return {
        "tool": "run_python",
        "args": {
            "purpose": "Inspect files in raw/ and data/",
            "code": (
                "for folder in ['raw', 'data']:\n"
                "    files = sorted(f for f in os.listdir(folder) if not f.startswith('.'))\n"
                "    print(f'{folder}/:', files)\n"
            ),
        },
    }


def _make_step_digest(result: Dict[str, Any]) -> str:
    if not result.get("ok"):
        err_last = (result.get("error") or "failed").strip().splitlines()[-1][:100]
        return f"ERROR: {err_last}"
    parts = []
    if result.get("new_datasets"):
        parts.append(f"saved data={result['new_datasets']}")
    if result.get("new_models"):
        parts.append(f"saved models={result['new_models']}")
    if result.get("new_plots"):
        parts.append(f"saved plots={result['new_plots']}")
    first_lines = [ln.strip() for ln in (result.get("output") or "").splitlines() if ln.strip()][:2]
    if first_lines:
        parts.append(" | ".join(first_lines)[:130])
    return "; ".join(parts) if parts else "completed cleanly"


# ---------------------------------------------------------------------------
# 5. LangGraph Nodes
# ---------------------------------------------------------------------------

def workspace_sync_node(state: AgentState) -> Dict[str, Any]:
    thread_id = state.get("thread_id") or "default"
    sb = sandbox_manager.get(thread_id)

    registered = []
    for raw_path in state.get("raw_files") or []:
        p = Path(raw_path)
        if p.exists():
            if p.resolve().parent == sb.raw_dir.resolve():
                registered.append(str(p.resolve()))
            else:
                registered.append(str(sb.register_raw_file(p)))

    existing_raw = sorted(str(p) for p in sb.raw_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    all_raw = sorted(set(registered + existing_raw))

    notebook = dict(state.get("notebook") or {})
    for k in ("verified_facts", "assumptions", "resolved_clarifications", "experiments"):
        notebook.setdefault(k, [])

    return {
        "thread_id": thread_id,
        "workspace_dir": str(sb.workspace_dir),
        "raw_files": all_raw,
        "autonomy_mode": (state.get("autonomy_mode") or "balanced").lower(),
        "loaded_skills": list(state.get("loaded_skills") or []),
        "notebook": notebook,
        "step_history": list(state.get("step_history") or []),
        "step_count": 0,
        "max_steps": state.get("max_steps") or DEFAULT_MAX_STEPS,
        "verify_count": 0,
        "verification_feedback": None,
        "verification_passed": False,
        "pending_question": None,
        "pending_action": None,
        "new_charts": [],
        "charts_generated": list(state.get("charts_generated") or []),
        "models_generated": list(state.get("models_generated") or []),
        "datasets_generated": list(state.get("datasets_generated") or []),
        "token_usage": dict(
            state.get("token_usage")
            or {"input_tokens": 0, "output_tokens": 0, "peak_input_tokens": 0, "llm_calls": 0}
        ),
    }


def analyst_node(state: AgentState) -> Dict[str, Any]:
    thread_id = state.get("thread_id") or "default"
    sb = sandbox_manager.get(thread_id)
    inv = sb.list_workspace_inventory()

    step_count = state.get("step_count", 0)
    max_steps = state.get("max_steps", DEFAULT_MAX_STEPS)
    history = state.get("step_history") or []

    if step_count >= max_steps:
        fallback_summary = (
            "Reached step budget for this turn. Summary of verified progress:\n"
            + _format_notebook(state.get("notebook") or {})
        )
        return {
            "pending_action": {"tool": "finish", "args": {"summary": fallback_summary}},
            "final_response": fallback_summary,
        }

    user_prompt = _build_analyst_prompt(state, inv, sb.variables)
    msgs = [
        SystemMessage(content=ANALYST_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]

    llm = get_llm(role="analyst", temperature=0.0)
    bound_llm = llm.bind_tools(AGENT_TOOLS)
    response = _invoke_with_backoff(bound_llm, msgs)

    usage = dict(state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "peak_input_tokens": 0, "llm_calls": 0})
    meta = getattr(response, "usage_metadata", None) or {}
    in_tok = int(meta.get("input_tokens") or estimate_tokens(ANALYST_SYSTEM_PROMPT + user_prompt))
    out_tok = int(meta.get("output_tokens") or estimate_tokens(str(getattr(response, "content", "")) + str(getattr(response, "tool_calls", ""))))
    usage["input_tokens"] = usage.get("input_tokens", 0) + in_tok
    usage["output_tokens"] = usage.get("output_tokens", 0) + out_tok
    usage["peak_input_tokens"] = max(usage.get("peak_input_tokens", 0), in_tok)
    usage["llm_calls"] = usage.get("llm_calls", 0) + 1

    action = _extract_action(response, has_executed_python=len(history) > 0)
    updates: Dict[str, Any] = {
        "pending_action": action,
        "token_usage": usage,
        "verification_feedback": None,
    }

    if action["tool"] == "ask_user":
        args = action["args"]
        rec = str(args.get("ideal_recommendation") or args.get("recommended_default") or "")
        updates["pending_question"] = {
            "type": "clarification",
            "question": str(args.get("question") or "Could you clarify how you would like me to proceed?"),
            "evidence": str(args.get("evidence") or ""),
            "ideal_recommendation": rec,
            "recommended_default": rec,
            "options": list(args.get("options") or []),
        }
    elif action["tool"] == "finish":
        args = action.get("args") or {}
        updates["final_response"] = str(args.get("summary") or "")

    return updates


def tool_executor_node(state: AgentState) -> Dict[str, Any]:
    thread_id = state.get("thread_id") or "default"
    sb = sandbox_manager.get(thread_id)
    action = state.get("pending_action") or {}
    tool_name = action.get("tool")
    args = action.get("args") or {}

    history = list(state.get("step_history") or [])
    loaded_skills = list(state.get("loaded_skills") or [])
    notebook = {k: list(v) for k, v in (state.get("notebook") or {}).items()}
    for k in ("verified_facts", "assumptions", "resolved_clarifications", "experiments"):
        notebook.setdefault(k, [])

    new_charts = list(state.get("new_charts") or [])
    all_charts = list(state.get("charts_generated") or [])
    all_models = list(state.get("models_generated") or [])
    all_datasets = list(state.get("datasets_generated") or [])

    if tool_name == "load_skill":
        requested = args.get("skill_names") or args.get("names") or []
        if isinstance(requested, str):
            requested = [requested]
        newly_loaded = []
        for sname in requested[:4]:
            s_clean = str(sname).strip()
            if s_clean and s_clean not in loaded_skills and load_skill_body(s_clean) is not None:
                loaded_skills.append(s_clean)
                newly_loaded.append(s_clean)
        # Loading skills does NOT consume a Python execution step against max_steps!
        if newly_loaded:
            notebook["verified_facts"].append(f"Loaded domain skills: {', '.join(newly_loaded)}")
        return {
            "loaded_skills": loaded_skills,
            "notebook": notebook,
            "pending_action": None,
        }

    if tool_name == "save_learned_skill":
        sname = str(args.get("name") or "custom-skill").strip()
        sdesc = str(args.get("description") or f"Learned best practices for {sname}.")
        sbody = str(args.get("playbook_markdown") or args.get("content") or "").strip()
        if sbody:
            saved_p = persist_learned_skill(sname, sdesc, sbody)
            slug = saved_p.parent.name
            if slug not in loaded_skills:
                loaded_skills.append(slug)
            notebook["verified_facts"].append(f"Self-learned new reusable skill: learned/{slug}")
        return {
            "loaded_skills": loaded_skills,
            "notebook": notebook,
            "pending_action": None,
        }

    if tool_name == "run_python":
        code = str(args.get("code") or "")
        purpose = str(args.get("purpose") or "Run Python step")
        note = str(args.get("note") or "").strip()
        if note and note not in notebook["verified_facts"]:
            notebook["verified_facts"].append(note)
            notebook["verified_facts"] = notebook["verified_facts"][-20:]
        res = sb.run(code)

        step_record = {
            "purpose": purpose,
            "code": code,
            "ok": res["ok"],
            "output": res["output"],
            "error": res["error"],
            "new_plots": res["new_plots"],
            "new_datasets": res["new_datasets"],
            "new_models": res["new_models"],
            "duration_ms": res["duration_ms"],
            "digest": _make_step_digest(res),
        }
        history.append(step_record)

        for p in res["new_plots"]:
            rel = f"artifacts/{sb.thread_id}/plots/{p}"
            if rel not in new_charts:
                new_charts.append(rel)
            if rel not in all_charts:
                all_charts.append(rel)
        for m in res["new_models"]:
            rel = f"artifacts/{sb.thread_id}/models/{m}"
            if rel not in all_models:
                all_models.append(rel)
        for d in res["new_datasets"]:
            rel = f"artifacts/{sb.thread_id}/data/{d}"
            if rel not in all_datasets:
                all_datasets.append(rel)

    return {
        "loaded_skills": loaded_skills,
        "step_history": history,
        "notebook": notebook,
        "step_count": state.get("step_count", 0) + 1,
        "new_charts": new_charts,
        "charts_generated": all_charts,
        "models_generated": all_models,
        "datasets_generated": all_datasets,
        "pending_action": None,
    }


def clarify_node(state: AgentState) -> Dict[str, Any]:
    q = state.get("pending_question") or {
        "type": "clarification",
        "question": "Please provide clarification to continue.",
        "evidence": "",
        "ideal_recommendation": "",
        "recommended_default": "",
        "options": [],
    }

    user_reply = interrupt(q)

    reply_str = str(user_reply).strip() if user_reply is not None else ""
    rec = q.get("ideal_recommendation") or q.get("recommended_default") or ""
    if reply_str.lower() in ("", "default", "approve", "yes", "ok", "recommended") and rec:
        resolved_answer = f"{rec} (accepted ideal recommendation)"
    else:
        resolved_answer = reply_str or "Proceed with ideal recommendation."

    notebook = {k: list(v) for k, v in (state.get("notebook") or {}).items()}
    notebook.setdefault("resolved_clarifications", [])
    notebook["resolved_clarifications"].append(f"Q: {q['question']} -> A: {resolved_answer}")

    return {
        "notebook": notebook,
        "pending_question": None,
        "pending_action": None,
        "verification_feedback": None,
        "messages": [HumanMessage(content=f"[User Decision] {resolved_answer}")],
    }


def verifier_node(state: AgentState) -> Dict[str, Any]:
    verify_count = state.get("verify_count", 0)
    final_summary = state.get("final_response") or ""

    if verify_count >= MAX_VERIFY_RETRIES or state.get("step_count", 0) >= state.get("max_steps", DEFAULT_MAX_STEPS):
        return {
            "verification_passed": True,
            "messages": [AIMessage(content=final_summary)],
        }

    if os.getenv("DISABLE_VERIFIER", "").lower() == "true":
        return {
            "verification_passed": True,
            "messages": [AIMessage(content=final_summary)],
        }

    thread_id = state.get("thread_id") or "default"
    sb = sandbox_manager.get(thread_id)
    inv = sb.list_workspace_inventory()
    notebook = state.get("notebook") or {}
    already_clarified = len(notebook.get("resolved_clarifications") or []) > 0

    # Deterministic anti-hallucination guard: catch claimed saved files that do NOT actually exist!
    claimed_files = re.findall(r"(?:data|models|plots)/([A-Za-z0-9._-]+\.(?:parquet|csv|joblib|png|md))", final_summary)
    existing_names = {it["name"] for folder in ("data", "models", "plots") for it in inv.get(folder, [])}
    missing_claimed = sorted({fn for fn in claimed_files if fn not in existing_names})
    if missing_claimed:
        return {
            "verification_passed": False,
            "verify_count": verify_count + 1,
            "verification_feedback": (
                f"DELIVERABLE MISSING ON DISK: Your summary referenced {missing_claimed}, but those files do not exist "
                f"in the workspace yet (existing={sorted(existing_names)}). Run Python to actually save and verify them before finishing."
            ),
        }

    review_prompt = "\n\n".join(
        [
            f"USER GOAL:\n{state.get('user_goal', '')}",
            f"ACTIVE SKILLS USED: {state.get('loaded_skills') or []}",
            f"WORKSPACE ARTIFACTS:\n{_format_inventory(inv)}",
            f"WORKING NOTEBOOK:\n{_format_notebook(notebook)}",
            f"RECENT EXECUTION EVIDENCE:\n{_format_step_history(state.get('step_history') or [], keep_full=2)}",
            f"ANALYST FINAL SUMMARY:\n{final_summary}",
        ]
    )

    llm = get_llm(role="verifier", temperature=0.0)
    usage = dict(state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "peak_input_tokens": 0, "llm_calls": 0})
    in_tok = estimate_tokens(VERIFIER_SYSTEM_PROMPT + review_prompt)

    decision: Optional[VerificationDecision] = None
    for method in ("json_schema", "function_calling"):
        try:
            structured = llm.with_structured_output(VerificationDecision, method=method)
            decision = _invoke_with_backoff(
                structured,
                [
                    SystemMessage(content=VERIFIER_SYSTEM_PROMPT),
                    HumanMessage(content=review_prompt),
                ],
            )
            break
        except Exception as e:
            logger.warning("Verifier (%s) failed: %s", method, e)

    if decision is None:
        return {
            "verification_passed": True,
            "verify_count": verify_count + 1,
            "messages": [AIMessage(content=final_summary)],
        }

    usage["input_tokens"] = usage.get("input_tokens", 0) + in_tok
    usage["output_tokens"] = usage.get("output_tokens", 0) + estimate_tokens(decision.model_dump_json())
    usage["peak_input_tokens"] = max(usage.get("peak_input_tokens", 0), in_tok)
    usage["llm_calls"] = usage.get("llm_calls", 0) + 1

    if decision.approved:
        return {
            "verification_passed": True,
            "verify_count": verify_count + 1,
            "token_usage": usage,
            "messages": [AIMessage(content=final_summary)],
        }

    # Guard against duplicate clarification loops when the user already answered a clarification!
    if decision.needs_user_clarification and decision.clarification_question and not already_clarified:
        rec = decision.ideal_recommendation or ""
        return {
            "verification_passed": False,
            "verify_count": verify_count + 1,
            "token_usage": usage,
            "pending_question": {
                "type": "clarification",
                "question": decision.clarification_question,
                "evidence": "; ".join(decision.issues) or "Flagged during independent verification.",
                "ideal_recommendation": rec,
                "recommended_default": rec,
                "options": decision.clarification_options,
            },
        }

    feedback_text = "\n".join(f"- {iss}" for iss in decision.issues) or "Please verify outputs and artifacts cleanly."
    return {
        "verification_passed": False,
        "verify_count": verify_count + 1,
        "verification_feedback": feedback_text,
        "token_usage": usage,
    }


# ---------------------------------------------------------------------------
# 6. Graph Routing & Compilation
# ---------------------------------------------------------------------------

def _route_after_analyst(state: AgentState) -> str:
    action = state.get("pending_action") or {}
    tool_name = action.get("tool")
    if tool_name in ("load_skill", "run_python", "save_learned_skill"):
        return "tool_executor"
    if tool_name == "ask_user":
        return "clarify"
    return "verifier"


def _route_after_verifier(state: AgentState) -> str:
    if state.get("verification_passed"):
        return END
    if state.get("pending_question"):
        return "clarify"
    if state.get("step_count", 0) >= state.get("max_steps", DEFAULT_MAX_STEPS):
        return END
    return "analyst"


def build_generalist_graph() -> StateGraph:
    workflow = StateGraph(AgentState)

    workflow.add_node("workspace_sync", workspace_sync_node)
    workflow.add_node("analyst", analyst_node)
    workflow.add_node("tool_executor", tool_executor_node)
    workflow.add_node("clarify", clarify_node)
    workflow.add_node("verifier", verifier_node)

    workflow.add_edge(START, "workspace_sync")
    workflow.add_edge("workspace_sync", "analyst")

    workflow.add_conditional_edges(
        "analyst",
        _route_after_analyst,
        {
            "tool_executor": "tool_executor",
            "clarify": "clarify",
            "verifier": "verifier",
        },
    )

    workflow.add_edge("tool_executor", "analyst")
    workflow.add_edge("clarify", "analyst")

    workflow.add_conditional_edges(
        "verifier",
        _route_after_verifier,
        {
            "analyst": "analyst",
            "clarify": "clarify",
            END: END,
        },
    )

    return workflow
