"""Explicit conditional routing functions for the HireStack LangGraph StateGraph.

Batch 2 routers:
- ``make_route_after_clarity_check``
- ``route_after_plan_approval``

Batch 3 routers:
- ``route_after_search_agent``
- ``make_route_after_coverage_check``
- ``route_after_broaden_search``

Batch 4 routers:
- ``route_after_finalize_search`` — skips analysis only if the upstream search failed
  with zero postings, otherwise proceeds to ``prepare_analysis``.
- ``make_dispatch_analysis_batches`` — uses LangGraph ``Send`` to fan out bounded
  batches of postings to parallel ``analyze_skill_batch`` workers, or routes directly
  to ``aggregate_analysis`` when zero postings exist.
"""

from __future__ import annotations

from typing import Callable, Literal, Union

from langchain_core.messages import AIMessage
from langgraph.types import Send

from app.graph.state import AgentState
from app.models.search import SearchPlanStatus
from app.services.analysis.batching import create_analysis_batches


def make_route_after_clarity_check(
    max_clarification_rounds: int,
) -> Callable[
    [AgentState],
    Literal["generate_search_plan", "clarify_with_user", "mark_unresolved"],
]:
    """Create the conditional edge router evaluated after ``assess_clarity``."""

    def route_after_clarity_check(
        state: AgentState,
    ) -> Literal["generate_search_plan", "clarify_with_user", "mark_unresolved"]:
        if state.get("is_request_clear") is True:
            return "generate_search_plan"

        rounds_completed = int(state.get("clarification_round", 0))
        if rounds_completed < max_clarification_rounds:
            return "clarify_with_user"

        return "mark_unresolved"

    return route_after_clarity_check


def route_after_plan_approval(
    state: AgentState,
) -> Literal["mark_search_ready", "mark_plan_rejected"]:
    """Conditional edge router evaluated after ``approve_search_plan``."""
    plan_status = state.get("search_plan_status")
    if plan_status in (SearchPlanStatus.APPROVED.value, SearchPlanStatus.EDITED.value):
        return "mark_search_ready"
    return "mark_plan_rejected"


def route_after_search_agent(
    state: AgentState,
) -> Literal["execute_search_tools", "process_search_results"]:
    """Route to LangGraph ToolNode when the model requested search_jobs tool calls."""
    messages = state.get("search_messages") or []
    if messages:
        last_msg = messages[-1]
        if isinstance(last_msg, AIMessage) and getattr(last_msg, "tool_calls", None):
            return "execute_search_tools"
    return "process_search_results"


def make_route_after_coverage_check(
    max_search_expansions: int,
) -> Callable[[AgentState], Literal["broaden_search", "finalize_search"]]:
    """Enforce the strict maximum-two search-expansion cap inside LangGraph routing."""

    def route_after_coverage_check(
        state: AgentState,
    ) -> Literal["broaden_search", "finalize_search"]:
        expansions_used = int(state.get("expansion_attempt_count", 0))
        decision = state.get("coverage_decision")
        if decision == "expand" and expansions_used < max_search_expansions:
            return "broaden_search"
        return "finalize_search"

    return route_after_coverage_check


def route_after_broaden_search(
    state: AgentState,
) -> Literal["search_agent", "finalize_search"]:
    """Return to search_agent only if broaden_search produced fresh queries."""
    if state.get("active_search_queries"):
        return "search_agent"
    return "finalize_search"


def route_after_finalize_search(
    state: AgentState,
) -> Literal["prepare_analysis", "end_search_failed"]:
    """Continue to Batch 4 market analysis unless the job search failed completely."""
    if state.get("search_status") == "search_failed":
        return "end_search_failed"
    return "prepare_analysis"


def make_dispatch_analysis_batches(
    batch_size: int,
) -> Callable[[AgentState], Union[list[Send], Literal["aggregate_analysis"]]]:
    """Dispatch each posting batch via LangGraph ``Send`` for parallel skill extraction.

    When zero postings exist, routes straight to ``aggregate_analysis`` without
    spawning unnecessary worker tasks.
    """

    def dispatch_analysis_batches(
        state: AgentState,
    ) -> Union[list[Send], Literal["aggregate_analysis"]]:
        postings = list(state.get("postings") or [])
        if not postings:
            return "aggregate_analysis"

        run_id = state.get("run_id", "run")
        plan = state.get("search_plan") or {}
        req = state.get("normalized_request") or state.get("original_request") or {}
        role = str(plan.get("primary_title") or req.get("role") or "")
        location = str(plan.get("location") or req.get("location") or "")

        batch_pairs = create_analysis_batches(postings, batch_size=batch_size, run_id=run_id)
        return [
            Send(
                "analyze_skill_batch",
                {
                    "batch_id": info.batch_id,
                    "batch_index": info.batch_index,
                    "posting_ids": info.posting_ids,
                    "postings": chunk,
                    "role": role,
                    "location": location,
                },
            )
            for info, chunk in batch_pairs
        ]

    return dispatch_analysis_batches
