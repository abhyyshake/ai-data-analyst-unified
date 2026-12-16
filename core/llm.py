# core/llm.py
"""Provider-agnostic, lazy LLM factory for Maya supporting 5 backends:
  - ollama    (local Mac M1 friendly, serialized with threading.Lock)
  - groq      (fast cloud API)
  - openai    (optional: pip install langchain-openai)
  - anthropic (optional: pip install langchain-anthropic)
  - gemini    (optional: pip install langchain-google-genai)
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from functools import lru_cache
from typing import Any, Dict, Optional

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

_OLLAMA_LOCK = threading.Lock()
SUPPORTED_PROVIDERS = ("ollama", "groq", "openai", "anthropic", "gemini")


class _SerializedLLM:
    """Serialize local Ollama calls so concurrent requests never exhaust 8 GB M1 slots."""

    def __init__(self, inner: Any, sync_lock: Optional[threading.Lock] = None):
        self._inner = inner
        self._sync_lock = sync_lock

    def bind_tools(self, *args: Any, **kwargs: Any) -> "_SerializedLLM":
        return _SerializedLLM(self._inner.bind_tools(*args, **kwargs), self._sync_lock)

    def with_structured_output(self, *args: Any, **kwargs: Any) -> "_SerializedLLM":
        return _SerializedLLM(self._inner.with_structured_output(*args, **kwargs), self._sync_lock)

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        if self._sync_lock is None:
            return self._inner.invoke(*args, **kwargs)
        with self._sync_lock:
            return self._inner.invoke(*args, **kwargs)

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        if self._sync_lock is None:
            return await self._inner.ainvoke(*args, **kwargs)
        await asyncio.to_thread(self._sync_lock.acquire)
        try:
            return await self._inner.ainvoke(*args, **kwargs)
        finally:
            self._sync_lock.release()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def init_optional_redis_cache() -> bool:
    """Enable LangChain Redis LLM response caching only when REDIS_URL is explicitly configured."""
    redis_url = os.getenv("REDIS_URL", "").strip()
    if not redis_url:
        return False
    try:
        from langchain_community.cache import RedisCache
        from langchain_core.globals import set_llm_cache
        from redis import Redis

        client = Redis.from_url(redis_url, socket_connect_timeout=2)
        client.ping()
        set_llm_cache(RedisCache(redis_=client))
        logger.info("Redis LLM cache active (%s).", redis_url)
        return True
    except Exception as e:
        logger.warning("Redis cache requested but unavailable (%s); continuing without cache.", e)
        return False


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

    defaults = {
        "ollama": ("qwen3:4b-instruct-2507-q4_K_M", "qwen3:4b-instruct-2507-q4_K_M"),
        "groq": ("openai/gpt-oss-20b", "openai/gpt-oss-20b"),
        "openai": ("gpt-4o", "gpt-4o-mini"),
        "anthropic": ("claude-sonnet-4-6", "claude-haiku-4-5-20251001"),
        "gemini": ("gemini-2.5-pro", "gemini-2.5-flash"),
    }
    if provider not in defaults:
        raise ValueError(
            f"Unsupported LLM_PROVIDER: {provider!r}. Use one of {SUPPORTED_PROVIDERS}."
        )

    prefix = provider.upper()
    default_analyst, default_verifier = defaults[provider]
    fallback = default_verifier if role == "verifier" else default_analyst
    return (
        os.getenv(f"{prefix}_{role_upper}_MODEL")
        or os.getenv(f"{prefix}_MODEL")
        or fallback
    )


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
        info["serialized_lock"] = True
    return info


@lru_cache(maxsize=16)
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
        num_predict = int(
            os.getenv(
                f"OLLAMA_{role.upper()}_NUM_PREDICT",
                os.getenv("OLLAMA_NUM_PREDICT", default_predict),
            )
        )
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        client = ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
            num_ctx=num_ctx,
            num_predict=num_predict,
            reasoning=reasoning,
        )
        return _SerializedLLM(client, _OLLAMA_LOCK)

    if provider == "groq":
        from langchain_groq import ChatGroq

        default_max_tokens = 700 if role == "verifier" else 1150
        max_tokens = int(
            os.getenv(
                f"GROQ_{role.upper()}_MAX_TOKENS",
                os.getenv("GROQ_MAX_TOKENS", str(default_max_tokens)),
            )
        )
        kwargs: Dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "max_retries": 4,
        }
        if "gpt-oss" in model or "qwen" in model:
            kwargs["reasoning_effort"] = os.getenv("GROQ_REASONING_EFFORT", "low")
        return ChatGroq(**kwargs)

    if provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise ImportError("OpenAI provider requires: pip install langchain-openai") from exc
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=os.getenv("OPENAI_API_KEY"),
        )

    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise ImportError("Anthropic provider requires: pip install langchain-anthropic") from exc
        return ChatAnthropic(
            model=model,
            temperature=temperature,
            api_key=os.getenv("ANTHROPIC_API_KEY"),
        )

    if provider == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ImportError("Gemini provider requires: pip install langchain-google-genai") from exc
        return ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER: {provider!r}. Use one of {SUPPORTED_PROVIDERS}."
    )


def clear_llm_cache() -> None:
    """Clear cached LLM instances (useful when switching models/providers in tests)."""
    get_llm.cache_clear()


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimator (~4 chars/token) for context budgeting."""
    if not text:
        return 0
    return max(1, len(text) // 4)
