# tests/test_eda_and_llm.py
"""Deterministic tests for lazy LLM factory, checkpointer fallback, and EDA report invalidation."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import pytest

from core.eda_report import generate_html_eda_report, load_tabular_file, pick_primary_dataset
from core.llm import clear_llm_cache, estimate_tokens, get_llm_info, get_model_name, get_provider


def test_llm_factory_defaults_to_ollama_without_api_keys(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    clear_llm_cache()

    assert get_provider() == "ollama"
    assert get_model_name("analyst") == "qwen3:4b-instruct-2507-q4_K_M"
    info = get_llm_info()
    assert info["provider"] == "ollama"
    assert info["num_ctx"] == 4096


def test_llm_factory_switches_providers_via_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    clear_llm_cache()

    assert get_provider() == "groq"
    assert get_model_name("analyst") == "llama-3.3-70b-versatile"
    clear_llm_cache()


def test_load_tabular_file_handles_multiple_formats(tmp_path: Path):
    # Semicolon CSV
    semi = tmp_path / "euro.csv"
    semi.write_text("id;price;city\n1;12.5;Munich\n2;34.0;Zurich\n")
    df_semi = load_tabular_file(semi)
    assert list(df_semi.columns) == ["id", "price", "city"]
    assert len(df_semi) == 2

    # Parquet
    pq = tmp_path / "sample.parquet"
    df_semi.to_parquet(pq)
    df_pq = load_tabular_file(pq)
    assert df_pq.shape == (2, 3)

    # Excel
    xlsx = tmp_path / "sample.xlsx"
    df_semi.to_excel(xlsx, index=False)
    df_xlsx = load_tabular_file(xlsx)
    assert df_xlsx.shape == (2, 3)


def test_eda_report_invalidates_when_dataset_updates(tmp_path: Path):
    data_dir = tmp_path / "data"
    reports_dir = tmp_path / "reports"
    data_dir.mkdir()

    ds = data_dir / "clean.parquet"
    pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}).to_parquet(ds)

    report = reports_dir / "eda_report.html"
    generate_html_eda_report(ds, report)
    html1 = report.read_text()
    assert "3" in html1 and "clean.parquet" in html1

    # Update dataset with a new column and bump mtime
    time.sleep(0.05)
    pd.DataFrame({"a": [1, 2, 3, 4], "new_magic_col": [10, 20, 30, 40]}).to_parquet(ds)
    os.utime(ds, (time.time() + 2, time.time() + 2))

    generate_html_eda_report(ds, report)
    html2 = report.read_text()
    assert "new_magic_col" in html2


def test_pick_primary_dataset_prefers_data_over_raw(tmp_path: Path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "raw" / "orig.csv").write_text("x\n1\n")
    assert pick_primary_dataset(tmp_path).name == "orig.csv"

    pd.DataFrame({"x": [1, 2]}).to_parquet(tmp_path / "data" / "cleaned.parquet")
    assert pick_primary_dataset(tmp_path).name == "cleaned.parquet"


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert 20 <= estimate_tokens("a" * 100) <= 30
