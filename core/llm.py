# core/llm.py
"""Provider-agnostic, lazy LLM factory supporting local Ollama (Mac M1 friendly) and cloud APIs."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Dict, Optional

from dotenv import load_dotenv

load_dotenv()


def get_provider() -> str:
    """Resolve active LLM provider. Defaults to local Ollama when not explicitly set."""
    explicit = os.getenv("LLM_PROVIDER", "").strip().lower()
    if explicit:
        return explicit
    return "ollama"


def get_model_name(role: str = "analyst") -> str:
    """Resolve model name for a given role ('analyst' | 'verifier')."""
    provider = get_provider()
    role_upper = role.upper()

    if provider == "ollama":
        return (
            os.getenv(f"OLLAMA_{role_upper}_MODEL")
            or os.getenv("OLLAMA_MODEL")
            or "qwen3:4b-instruct-2507-q4_K_M"
        )
    if provider == "groq":
        return (
            os.getenv(f"GROQ_{role_upper}_MODEL")
            or os.getenv("GROQ_MODEL")
            or "openai/gpt-oss-20b"
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}. Use 'ollama' or 'groq'.")


def get_llm_info() -> Dict[str, Any]:
    """Return active LLM configuration metadata (safe for health endpoints & benchmarks)."""
    provider = get_provider()
    info: Dict[str, Any] = {
        "provider": provider,
        "analyst_model": get_model_name("analyst"),
        "verifier_model": get_model_name("verifier"),
    }
    if provider == "ollama":
        info["base_url"] = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        info["num_ctx"] = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
        info["reasoning"] = os.getenv("OLLAMA_REASONING", "false").lower() == "true"
    return info


@lru_cache(maxsize=8)
def get_llm(
    role: str = "analyst",
    temperature: float = 0.0,
    reasoning: Optional[bool] = None,
):
    """Lazily instantiate and cache an LLM client without import-time side effects."""
    provider = get_provider()
    model = get_model_name(role)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        if reasoning is None:
            reasoning = os.getenv("OLLAMA_REASONING", "false").lower() == "true"

        num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
        default_predict = "256" if role == "verifier" else "768"
        num_predict = int(os.getenv(f"OLLAMA_{role.upper()}_NUM_PREDICT", os.getenv("OLLAMA_NUM_PREDICT", default_predict)))
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        return ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
            num_ctx=num_ctx,
            num_predict=num_predict,
            reasoning=reasoning,
        )

    if provider == "groq":
        from langchain_groq import ChatGroq

        default_max_tokens = 700 if role == "verifier" else 1150
        max_tokens = int(os.getenv(f"GROQ_{role.upper()}_MAX_TOKENS", os.getenv("GROQ_MAX_TOKENS", str(default_max_tokens))))
        kwargs: Dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "max_retries": 4,
        }
        # Keep reasoning concise on gpt-oss models to conserve free-tier TPM & latency
        if "gpt-oss" in model or "qwen" in model:
            kwargs["reasoning_effort"] = os.getenv("GROQ_REASONING_EFFORT", "low")
        return ChatGroq(**kwargs)

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}. Use 'ollama' or 'groq'.")


def clear_llm_cache() -> None:
    """Clear cached LLM instances (useful when switching models/providers in tests)."""
    get_llm.cache_clear()


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimator (~4 chars/token) for context budgeting."""
    if not text:
        return 0
    return max(1, len(text) // 4)
