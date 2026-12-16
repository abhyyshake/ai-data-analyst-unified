# core/checkpointer.py
"""Async LangGraph checkpointer manager with seamless Postgres -> SQLite -> Memory fallback."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from langgraph.checkpoint.memory import InMemorySaver

logger = logging.getLogger(__name__)


@asynccontextmanager
async def open_checkpointer(workspaces_dir: Path) -> AsyncIterator[tuple[object, str]]:
    """Open an async LangGraph checkpointer.

    Priority:
      1. PostgreSQL (only when CHECKPOINTER_BACKEND=postgres or explicitly configured & reachable)
      2. Local SQLite (workspaces/checkpoints.db) — persistent across restarts, zero Docker needed!
      3. InMemorySaver fallback
    """
    backend = os.getenv("CHECKPOINTER_BACKEND", "auto").strip().lower()
    db_url = os.getenv("DATABASE_URL", "").strip()

    if backend in ("postgres", "auto") and db_url and backend != "sqlite":
        # Only attempt Postgres when explicitly requested or clearly pointed at a running DB
        if backend == "postgres" or os.getenv("USE_POSTGRES", "").lower() == "true":
            try:
                import psycopg
                from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
                from psycopg_pool import AsyncConnectionPool

                async with await psycopg.AsyncConnection.connect(
                    db_url, autocommit=True, connect_timeout=3
                ) as conn:
                    saver = AsyncPostgresSaver(conn)
                    await saver.setup()

                async with AsyncConnectionPool(conninfo=db_url, max_size=10, open=True) as pool:
                    yield AsyncPostgresSaver(pool), "postgres"
                    return
            except Exception as e:
                logger.warning("PostgreSQL unavailable (%s); falling back to local SQLite.", e)

    if backend in ("sqlite", "auto"):
        try:
            import aiosqlite
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

            workspaces_dir.mkdir(parents=True, exist_ok=True)
            sqlite_path = workspaces_dir / "checkpoints.db"
            async with aiosqlite.connect(str(sqlite_path)) as conn:
                saver = AsyncSqliteSaver(conn)
                await saver.setup()
                yield saver, f"sqlite:{sqlite_path.name}"
                return
        except Exception as e:
            logger.warning("SQLite checkpointer unavailable (%s); falling back to InMemorySaver.", e)

    yield InMemorySaver(), "memory"
