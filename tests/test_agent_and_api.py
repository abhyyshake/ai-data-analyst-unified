# tests/test_agent_and_api.py
"""Deterministic tests for the Generalist LangGraph agent (HITL interrupt/resume, observation
masking, adversarial verifier loop) and FastAPI session-isolated endpoints.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from core.agent import VerificationDecision, _format_step_history, build_generalist_graph
from core.sandbox import sandbox_manager


class _ScriptedLLM:
    """Deterministic scripted fake LLM supporting bind_tools() and with_structured_output()."""

    def __init__(self, tool_responses: List[AIMessage], verify_decisions: List[VerificationDecision]):
        self._tool_responses = list(tool_responses)
        self._verify_decisions = list(verify_decisions)
        self.seen_prompts: List[str] = []

    def bind_tools(self, tools: Any):
        parent = self

        class _Bound:
            def invoke(self, msgs):
                parent.seen_prompts.append(msgs[-1].content)
                return parent._tool_responses.pop(0)

        return _Bound()

    def with_structured_output(self, schema: Any, method: str = "json_schema"):
        parent = self

        class _Structured:
            def invoke(self, msgs):
                return parent._verify_decisions.pop(0)

        return _Structured()


def test_agent_interrupt_resume_and_verifier_retry_loop(tmp_path: Path):
    """Verifies end-to-end: run_python -> ask_user (interrupt) -> resume -> run_python ->
    finish -> verifier rejects once -> analyst fixes -> verifier approves.
    """
    raw_csv = tmp_path / "orders.csv"
    pd.DataFrame({"qty": [10, -2, 5, -1], "price": [100.0, 50.0, 20.0, 40.0]}).to_csv(raw_csv, index=False)

    fake_llm = _ScriptedLLM(
        tool_responses=[
            # Turn 1: Inspect data
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "run_python",
                        "args": {
                            "purpose": "Inspect orders.csv",
                            "code": "df = pd.read_csv(os.path.join(RAW_DIR, 'orders.csv'))\nprint(df.describe())\nprint('neg_qty:', (df['qty'] < 0).sum())",
                        },
                    }
                ],
            ),
            # Turn 2: Ask user about negative quantities
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_2",
                        "name": "ask_user",
                        "args": {
                            "question": "Found 2 rows with negative qty (-2, -1). Are these customer returns to exclude or include?",
                            "evidence": "qty has 2 negative values out of 4 rows",
                            "options": ["Exclude negative qty as returns", "Keep negative qty in net sales"],
                            "recommended_default": "Exclude negative qty as returns",
                        },
                    }
                ],
            ),
            # Turn 3 (after resume): Clean & save
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_3",
                        "name": "run_python",
                        "args": {
                            "purpose": "Exclude returns and save clean parquet",
                            "code": "clean = df[df['qty'] > 0].copy()\nclean.to_parquet(os.path.join(DATA_DIR, 'orders_clean.parquet'), index=False)\nprint('clean_rows:', len(clean), 'rev:', (clean['qty']*clean['price']).sum())",
                        },
                    }
                ],
            ),
            # Turn 4: Finish via plain Markdown reply (verifier will reject first to test retry loop)
            AIMessage(content="Cleaned orders. Revenue is 1100."),
            # Turn 5: Address verifier feedback by double-checking assertions
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_5",
                        "name": "run_python",
                        "args": {
                            "purpose": "Verify saved file and null counts",
                            "code": "v = pd.read_parquet(os.path.join(DATA_DIR, 'orders_clean.parquet'))\nassert (v['qty'] > 0).all()\nprint('verified_rows:', len(v), 'nulls:', int(v.isna().sum().sum()))",
                        },
                    }
                ],
            ),
            # Turn 6: Final finish -> verifier approves
            AIMessage(content="Verified 2 valid rows (0 nulls), total revenue 1100.0, saved to data/orders_clean.parquet."),
        ],
        verify_decisions=[
            VerificationDecision(approved=False, issues=["Confirm zero nulls in saved parquet file."]),
            VerificationDecision(approved=True, issues=[]),
        ],
    )

    graph = build_generalist_graph().compile(checkpointer=InMemorySaver())
    tid = "test-hitl-loop"
    cfg = {"configurable": {"thread_id": tid}}

    try:
        with patch("core.agent.get_llm", return_value=fake_llm):
            # Step 1: Runs until ask_user interrupt
            graph.invoke(
                {"thread_id": tid, "raw_files": [str(raw_csv)], "user_goal": "Clean orders and compute revenue"},
                cfg,
            )
            snap = graph.get_state(cfg)
            assert snap.next == ("clarify",)
            interrupts = snap.tasks[0].interrupts
            assert len(interrupts) == 1
            assert "negative qty" in interrupts[0].value["question"]

            # Step 2: Resume with user answer -> finishes cleanly after verifier retry
            out = graph.invoke(Command(resume="Exclude negative qty as returns"), cfg)
            snap_done = graph.get_state(cfg)
            assert not snap_done.next
            assert out["verification_passed"] is True
            assert out["verify_count"] == 2
            assert "1100.0" in out["final_response"]
            assert any("orders_clean.parquet" in d for d in out["datasets_generated"])
            assert any("Exclude negative qty" in c for c in out["notebook"]["resolved_clarifications"])
    finally:
        sandbox_manager.close_all()


def test_observation_masking_compresses_old_steps():
    history = [
        {
            "purpose": f"Step purpose {i}",
            "code": f"print('very long code block ' * 20) # step {i}",
            "ok": True,
            "output": f"HUGE OUTPUT BLOCK {i} " * 40,
            "error": None,
            "duration_ms": 50,
            "digest": f"digest_{i}",
        }
        for i in range(6)
    ]
    formatted = _format_step_history(history, keep_full=2)
    # Steps 1..4 should be masked to 1-line digests (no HUGE OUTPUT BLOCK!)
    assert "digest_0" in formatted
    assert "digest_3" in formatted
    assert "HUGE OUTPUT BLOCK 0" not in formatted
    assert "HUGE OUTPUT BLOCK 3" not in formatted
    # Steps 5..6 should remain full
    assert "HUGE OUTPUT BLOCK 4" in formatted
    assert "HUGE OUTPUT BLOCK 5" in formatted


def test_fastapi_endpoints_session_isolation_and_no_stale_charts(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CHECKPOINTER_BACKEND", "memory")
    import app.main as main_mod

    fake_llm = _ScriptedLLM(
        tool_responses=[
            # Upload turn: creates a plot + clean parquet
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "u1",
                        "name": "run_python",
                        "args": {
                            "purpose": "Save clean data and plot",
                            "code": (
                                "import matplotlib.pyplot as plt\n"
                                "df = pd.read_csv(os.path.join(RAW_DIR, 'sample.csv'))\n"
                                "df.to_parquet(os.path.join(DATA_DIR, 'clean.parquet'), index=False)\n"
                                "plt.bar(df['cat'], df['val'])\n"
                                "plt.savefig(os.path.join(PLOTS_DIR, 'bar.png'))\n"
                                "plt.close('all')\n"
                                "print('saved')"
                            ),
                        },
                    }
                ],
            ),
            AIMessage(content="Uploaded and plotted bar.png."),
            # Follow-up text-only chat turn (should NOT return stale bar.png!)
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "run_python",
                        "args": {"purpose": "Compute sum", "code": "print('sum:', df['val'].sum())"},
                    }
                ],
            ),
            AIMessage(content="Total val is 30."),
        ],
        verify_decisions=[
            VerificationDecision(approved=True),
            VerificationDecision(approved=True),
        ],
    )

    with patch("core.agent.get_llm", return_value=fake_llm), TestClient(main_mod.app) as client:
        # 1. Health endpoint works without Postgres/Redis
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        # 2. Upload CSV
        tid = "api-test-session-1"
        r_up = client.post(
            "/upload",
            data={"thread_id": tid, "user_input": "Clean and plot"},
            files={"files": ("sample.csv", b"cat,val\nA,10\nB,20\n", "text/csv")},
        )
        assert r_up.status_code == 200
        body = r_up.json()
        assert body["status"] == "success"
        assert body["plot_url"] == f"/artifacts/{tid}/plots/bar.png"

        # 3. Follow-up text query MUST NOT resend stale plot_url!
        r_chat = client.post("/chat", data={"thread_id": tid, "message": "What is total val?"})
        assert r_chat.status_code == 200
        chat_body = r_chat.json()
        assert chat_body["plot_url"] is None
        assert chat_body["new_charts"] == []
        assert "30" in chat_body["response"]

        # 4. Statistics & EDA are session-scoped
        r_stats = client.get(f"/statistics?thread_id={tid}")
        assert r_stats.status_code == 200
        stats = r_stats.json()
        assert stats["total_rows"] == 2
        assert stats["columns"]["cat"]["is_numeric"] is False
        assert stats["columns"]["val"]["is_numeric"] is True

        r_other = client.get("/statistics?thread_id=completely-empty-session")
        assert r_other.status_code == 404

        r_eda = client.get(f"/generate-eda?thread_id={tid}")
        assert r_eda.status_code == 200
        assert "Exploratory Data Analysis Report" in r_eda.text

        # 5. State rehydration (GET /state/{thread_id}) works for active & missing sessions
        r_st = client.get(f"/state/{tid}")
        assert r_st.status_code == 200
        st_body = r_st.json()
        assert st_body["status"] == "complete"
        assert st_body["thread_id"] == tid
        assert len(st_body["plots"]) >= 1

        r_missing = client.get("/state/nonexistent-maya-session-xyz")
        assert r_missing.status_code == 200
        assert r_missing.json()["status"] == "not_found"

        # 6. Session reset (DELETE /reset) wipes workspace cleanly
        r_reset = client.delete(f"/reset?thread_id={tid}")
        assert r_reset.status_code == 200
        assert r_reset.json()["status"] == "reset"
        assert client.get(f"/statistics?thread_id={tid}").status_code == 404


def test_model_report_quota_ttl_and_5_provider_llm(tmp_path: Path, monkeypatch):
    import os
    import time
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    import app.main as main_mod
    from core.llm import _SerializedLLM, clear_llm_cache, get_llm_info, get_model_name
    from core.ml_toolkit import evaluate_and_save_diagnostics
    from core.sandbox import QuotaExceededError, SessionSandbox, cleanup_stale_workspaces

    # 1. Verify 5-provider LLM factory resolution
    for prov, expected_sub in (
        ("ollama", "qwen3"),
        ("groq", "gpt-oss"),
        ("openai", "gpt-4o"),
        ("anthropic", "claude"),
        ("gemini", "gemini"),
    ):
        monkeypatch.setenv("LLM_PROVIDER", prov)
        clear_llm_cache()
        assert expected_sub in get_model_name("analyst").lower()
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    clear_llm_cache()
    assert get_llm_info()["serialized_lock"] is True

    # Verify _SerializedLLM wrapper delegates cleanly
    class _Dummy:
        def invoke(self, x):
            return f"ok:{x}"
        def bind_tools(self, t):
            return self
    ser = _SerializedLLM(_Dummy())
    assert ser.bind_tools([]).invoke("hi") == "ok:hi"

    # 2. Verify workspace quota & TTL eviction
    sb = SessionSandbox("quota-test", base_dir=tmp_path)
    big_file = tmp_path / "payload.bin"
    big_file.write_bytes(b"x" * 2048)
    sb.register_raw_file(big_file)
    assert sb.storage_mb() >= 0.0
    with pytest.raises(QuotaExceededError):
        sb.check_quota(max_mb=0.0001)
    sb.close()

    # Backdate workspace mtime by 48h and confirm TTL cleanup evicts it safely (incl. read-only raw/)
    old_ts = time.time() - 48 * 3600
    for f in sb.workspace_dir.rglob("*"):
        try:
            os.utime(f, (old_ts, old_ts))
        except Exception:
            pass
    evicted = cleanup_stale_workspaces(base_dir=tmp_path, ttl_hours=24)
    assert "quota-test" in evicted
    assert not sb.workspace_dir.exists()

    # 3. Verify GET /model-report reads structured report written by evaluate_and_save_diagnostics
    tid = "model-report-test"
    ms = sandbox_manager.get(tid)
    rng = np.random.default_rng(7)
    X_te = pd.DataFrame({"a": rng.normal(0, 1, 40), "b": rng.normal(0, 1, 40)})
    y_te = pd.Series((X_te["a"] + X_te["b"] > 0).astype(int))
    clf = LogisticRegression().fit(X_te, y_te)
    evaluate_and_save_diagnostics(
        clf, X_te, y_te, task="classification",
        plots_dir=ms.plots_dir, models_dir=ms.models_dir, model_name="maya_demo_clf",
    )
    with TestClient(main_mod.app) as client:
        r = client.get(f"/model-report?thread_id={tid}")
        assert r.status_code == 200
        rep = r.json()
        assert rep["model_name"] == "maya_demo_clf"
        assert "roc_auc" in rep["holdout_metrics"]
        assert len(rep["plot_urls"]) >= 1
    sandbox_manager.reset_session(tid)

