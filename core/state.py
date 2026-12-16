# core/state.py
"""Compact LangGraph state with progressive-disclosure skills, autonomy mode & observation masking."""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Optional, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    thread_id: str
    workspace_dir: str
    raw_files: List[str]
    user_goal: str
    # User involvement level: 'autonomous' | 'balanced' (default) | 'collaborative'
    autonomy_mode: str
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # Progressive-disclosure loaded skill names (only loaded skills enter active context!)
    loaded_skills: List[str]

    # Observation-masked execution trace (only last K full outputs sent to LLM)
    step_history: List[Dict[str, Any]]

    # Compact persistent working memory across steps & multi-turn follow-ups
    notebook: Dict[str, List[str]]

    # Active clarification request when agent invokes ask_user
    pending_question: Optional[Dict[str, Any]]
    pending_action: Optional[Dict[str, Any]]

    # Independent adversarial verifier tracking
    verification_feedback: Optional[str]
    verification_passed: bool
    verify_count: int

    # Execution budget
    step_count: int
    max_steps: int

    # Turn-scoped & cumulative outputs
    final_response: Optional[str]
    new_charts: List[str]
    charts_generated: List[str]
    models_generated: List[str]
    datasets_generated: List[str]
    token_usage: Dict[str, int]


MasterState = AgentState
