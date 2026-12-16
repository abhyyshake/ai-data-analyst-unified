# tests/test_sandbox.py
"""Deterministic unit & security tests for SessionSandbox and SandboxManager."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from core.sandbox import SessionSandbox, SandboxManager, truncate_stdout, truncate_stderr


def test_sandbox_persistent_state_and_last_expr(tmp_path: Path):
    sb = SessionSandbox("thread-state", base_dir=tmp_path)
    try:
        r1 = sb.run("x = [1, 2, 3]\ndf = pd.DataFrame({'a': x, 'b': [10, 20, 30]})\nlen(df)")
        assert r1["ok"] is True
        assert r1["error"] is None
        assert "3" in r1["output"]
        assert "df" in r1["variables"]
        assert "DataFrame(3, 2)" in r1["variables"]["df"]

        # State persists across calls without reloading!
        r2 = sb.run("df['c'] = df['a'] * df['b']\nint(df['c'].sum())")
        assert r2["ok"] is True
        assert "140" in r2["output"]

        # `import mlt` and `from mlt import ...` both work seamlessly
        r3 = sb.run("import mlt\nfrom mlt import deep_data_audit\nprint(deep_data_audit(df)['shape'])")
        assert r3["ok"] is True
        assert "[3, 3]" in r3["output"]
    finally:
        sb.close()


def test_sandbox_strips_host_secrets_and_blocks_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "super-secret-test-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://secret:pass@host/db")

    # Place a fake .env file outside the workspace
    secret_env = tmp_path / ".env"
    secret_env.write_text("GROQ_API_KEY=leaked_value\n")

    sb = SessionSandbox("thread-sec", base_dir=tmp_path / "workspaces")
    try:
        r1 = sb.run("print('GROQ:', os.environ.get('GROQ_API_KEY'), 'DB:', os.environ.get('DATABASE_URL'))")
        assert r1["ok"] is True
        assert "super-secret-test-key" not in r1["output"]
        assert "postgresql://secret" not in r1["output"]
        assert "GROQ: None DB: None" in r1["output"]

        r2 = sb.run(f"open({str(secret_env)!r}).read()")
        assert r2["ok"] is False
        assert "PermissionError" in (r2["error"] or "")
    finally:
        sb.close()


def test_sandbox_raw_dir_is_readonly_and_writes_outside_blocked(tmp_path: Path):
    src = tmp_path / "input.csv"
    src.write_text("a,b\n1,2\n")

    sb = SessionSandbox("thread-ro", base_dir=tmp_path / "ws")
    try:
        raw_file = sb.register_raw_file(src)
        assert raw_file.exists()

        # Reading raw file works
        r_read = sb.run("df = pd.read_csv(os.path.join(RAW_DIR, 'input.csv'))\nprint(df.shape)")
        assert r_read["ok"] is True
        assert "(1, 2)" in r_read["output"]

        # Mutating raw file fails
        r_mut = sb.run("open(os.path.join(RAW_DIR, 'input.csv'), 'w').write('hacked')")
        assert r_mut["ok"] is False
        assert "PermissionError" in (r_mut["error"] or "")

        # Writing outside workspace fails
        outside = tmp_path / "escaped.txt"
        r_esc = sb.run(f"open({str(outside)!r}, 'w').write('nope')")
        assert r_esc["ok"] is False
        assert not outside.exists()
    finally:
        sb.close()


def test_sandbox_auto_captures_plots_and_artifacts(tmp_path: Path):
    sb = SessionSandbox("thread-art", base_dir=tmp_path)
    try:
        # Auto-capture matplotlib figure even without plt.savefig()
        r1 = sb.run("import matplotlib.pyplot as plt\nplt.plot([1,2,3], [1,4,9])\nplt.title('Squares')")
        assert r1["ok"] is True
        assert len(r1["new_plots"]) == 1
        assert (sb.plots_dir / r1["new_plots"][0]).exists()

        # Dataset & model artifacts tracked automatically
        r2 = sb.run(
            "pd.DataFrame({'x':[1,2]}).to_parquet(os.path.join(DATA_DIR, 'clean.parquet'))\n"
            "import joblib; joblib.dump({'acc': 0.9}, os.path.join(MODELS_DIR, 'm.joblib'))"
        )
        assert r2["ok"] is True
        assert "clean.parquet" in r2["new_datasets"]
        assert "m.joblib" in r2["new_models"]
    finally:
        sb.close()


def test_sandbox_truncates_huge_output_and_handles_timeout(tmp_path: Path):
    sb = SessionSandbox("thread-limits", base_dir=tmp_path, timeout=2)
    try:
        r1 = sb.run("for i in range(500): print('row', i, 'x' * 50)")
        assert r1["ok"] is True
        assert len(r1["output"]) <= 2300
        assert "omitted" in r1["output"]

        r2 = sb.run("import time; time.sleep(5)", timeout=1)
        assert r2["ok"] is False
        assert "timed out" in (r2["error"] or "").lower()

        # Worker cleanly recovers on next call
        r3 = sb.run("print('recovered')")
        assert r3["ok"] is True
        assert "recovered" in r3["output"]
    finally:
        sb.close()


def test_session_isolation_between_threads(tmp_path: Path):
    mgr = SandboxManager(max_sessions=4)
    try:
        s1 = mgr.get("user-a", base_dir=tmp_path)
        s2 = mgr.get("user-b", base_dir=tmp_path)
        s1.run("secret_var = 42\npd.DataFrame({'a':[1]}).to_csv(os.path.join(DATA_DIR, 'only_a.csv'), index=False)")
        r2 = s2.run("print('secret_var' in globals(), os.listdir(DATA_DIR))")
        assert r2["ok"] is True
        assert "False []" in r2["output"]
    finally:
        mgr.close_all()


def test_truncation_helpers():
    big = "\n".join(f"line {i}" for i in range(200))
    out = truncate_stdout(big, max_chars=500, max_lines=20)
    assert "omitted" in out
    assert len(out) <= 600

    tb = "\n".join(f"frame {i}" for i in range(50))
    err = truncate_stderr(tb, max_lines=10)
    assert "omitted" in err
    assert "frame 49" in err
