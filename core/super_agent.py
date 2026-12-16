# core/super_agent.py
"""Entry point returning the unified Generalist Autonomous Data Analyst & ML StateGraph.

Replaces the legacy 4-subgraph fixed-template ETL router with the generalist CodeAct + HITL +
Adversarial Verifier graph while keeping `build_super_graph()` for backward compatibility.
"""

from __future__ import annotations

from core.agent import build_generalist_graph


def build_super_graph():
    return build_generalist_graph()
