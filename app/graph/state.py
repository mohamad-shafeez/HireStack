"""Typed LangGraph AgentState and BatchWorkerState definitions for HireStack."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict


def _merge_unique_strings(
    existing: Optional[list[str]],
    incoming: Optional[list[str]],
) -> list[str]:
    """Parallel-safe reducer that appends unique non-empty strings in insertion order."""
    merged: list[str] = list(existing or [])
    seen = set(merged)
    for item in incoming or []:
        if item and item not in seen:
            merged.append(item)
            seen.add(item)
    return merged


def _merge_batch_results(
    existing: Optional[list[dict[str, Any]]],
    incoming: Optional[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Parallel-safe, idempotent reducer for LangGraph Send worker outputs.

    Deduplicates by ``batch_id`` (preferring a ``completed`` record over a
    ``failed`` record on retry) and sorts deterministically by ``batch_index``
    so concurrent workers never overwrite or duplicate each other's outputs.
    """
    by_id: dict[str, dict[str, Any]] = {}
    for item in list(existing or []) + list(incoming or []):
        if not isinstance(item, dict):
            continue
        bid = str(item.get("batch_id") or "")
        if not bid:
            continue
        prev = by_id.get(bid)
        if prev is None:
            by_id[bid] = item
        elif prev.get("status") != "completed" and item.get("status") == "completed":
            by_id[bid] = item
    return sorted(
        by_id.values(),
        key=lambda r: (int(r.get("batch_index", 0)), str(r.get("batch_id", ""))),
    )


class AgentState(TypedDict):
    """Typed LangGraph state schema for a single HireStack research run.

    Every field is explicit, documented, and uses parallel-safe reducers where
    multiple nodes or concurrent LangGraph ``Send`` workers may emit updates.
    """

    # --- Identity & validated user input (Batches 1-2) ---
    run_id: str
    original_request: dict[str, Any]
    normalized_request: Optional[dict[str, Any]]

    # --- Cross-run user preferences via LangGraph Store (Batch 5) ---
    effective_currency: Optional[str]
    currency_loaded_from_store: bool

    # --- Clarification HITL loop (Batch 2) ---
    clarification_questions: list[str]
    clarification_answers: list[str]
    clarification_history: list[dict[str, Any]]
    clarification_round: int
    is_request_clear: Optional[bool]
    clarity_reason: Optional[str]
    missing_information: list[str]

    # --- Search planning & human approval HITL (Batch 2) ---
    search_plan: Optional[dict[str, Any]]
    search_plan_status: Optional[str]
    search_plan_rejection_reason: Optional[str]

    # --- Job search, tool calling, deduplication & expansion (Batch 3) ---
    search_messages: list[Any]
    search_tool_rounds: int
    search_tool_call_count: int
    active_search_queries: list[str]
    executed_search_queries: list[str]
    search_attempts: Annotated[list[dict[str, Any]], operator.add]
    expansion_attempt_count: int
    minimum_posting_threshold: int
    fetched_posting_count: int
    total_unique_postings: int
    postings: list[dict[str, Any]]
    duplicate_count: int
    irrelevant_count: int
    relevance_rejection_reasons: dict[str, int]
    search_status: Optional[str]
    coverage_decision: Optional[str]
    search_limitations: Annotated[list[str], _merge_unique_strings]
    api_error_details: Annotated[list[str], _merge_unique_strings]

    # --- Parallel batch analysis via LangGraph Send & Market Intelligence (Batch 4) ---
    analysis_batches: list[dict[str, Any]]
    batch_results: Annotated[list[dict[str, Any]], _merge_batch_results]
    completed_batch_ids: list[str]
    failed_batch_ids: list[str]
    analysis_status: Optional[str]
    analysis_reference_date: Optional[str]
    skill_extraction_coverage: float
    demand_metrics: Optional[dict[str, Any]]
    compensation_metrics: Optional[dict[str, Any]]
    skill_frequencies: list[dict[str, Any]]
    insight_candidates: list[dict[str, Any]]
    confidence_summary: Optional[dict[str, int]]
    hiring_outlook: Optional[dict[str, Any]]
    analysis_warnings: Annotated[list[str], _merge_unique_strings]
    analysis_limitations: Annotated[list[str], _merge_unique_strings]
    market_metrics: Optional[dict[str, Any]]

    # --- Final brief, Feature A breakdown, Feature B JD tool & reports (Batch 5) ---
    title_and_work_mode_breakdown: list[dict[str, Any]]
    job_description: Optional[dict[str, Any]]
    market_brief: Optional[dict[str, Any]]
    report_status: Optional[str]
    generation_mechanism: Optional[str]
    markdown_report: Optional[str]
    evidence_references: list[dict[str, Any]]

    # --- Auditability, diagnostics & Glass-Box trace (Batches 1-6) ---
    assumptions: Annotated[list[str], _merge_unique_strings]
    warnings: Annotated[list[str], _merge_unique_strings]
    errors: Annotated[list[str], operator.add]
    execution_trace: Annotated[list[dict[str, Any]], operator.add]
    run_status: str


class BatchWorkerState(TypedDict):
    """Isolated payload passed to each parallel worker via LangGraph ``Send`` (Batch 4)."""

    batch_id: str
    batch_index: int
    posting_ids: list[str]
    postings: list[dict[str, Any]]
    role: str
    location: str


def create_initial_state(
    run_id: str,
    original_request: dict[str, Any],
) -> AgentState:
    """Create a fresh, isolated initial state dictionary for a new research run."""
    return {
        "run_id": run_id,
        "original_request": dict(original_request),
        "normalized_request": None,
        "effective_currency": None,
        "currency_loaded_from_store": False,
        "clarification_questions": [],
        "clarification_answers": [],
        "clarification_history": [],
        "clarification_round": 0,
        "is_request_clear": None,
        "clarity_reason": None,
        "missing_information": [],
        "search_plan": None,
        "search_plan_status": None,
        "search_plan_rejection_reason": None,
        "search_messages": [],
        "search_tool_rounds": 0,
        "search_tool_call_count": 0,
        "active_search_queries": [],
        "executed_search_queries": [],
        "search_attempts": [],
        "expansion_attempt_count": 0,
        "minimum_posting_threshold": 0,
        "fetched_posting_count": 0,
        "total_unique_postings": 0,
        "postings": [],
        "duplicate_count": 0,
        "irrelevant_count": 0,
        "relevance_rejection_reasons": {},
        "search_status": None,
        "coverage_decision": None,
        "search_limitations": [],
        "api_error_details": [],
        "analysis_batches": [],
        "batch_results": [],
        "completed_batch_ids": [],
        "failed_batch_ids": [],
        "analysis_status": None,
        "analysis_reference_date": None,
        "skill_extraction_coverage": 0.0,
        "demand_metrics": None,
        "compensation_metrics": None,
        "skill_frequencies": [],
        "insight_candidates": [],
        "confidence_summary": None,
        "hiring_outlook": None,
        "analysis_warnings": [],
        "analysis_limitations": [],
        "market_metrics": None,
        "title_and_work_mode_breakdown": [],
        "job_description": None,
        "market_brief": None,
        "report_status": None,
        "generation_mechanism": None,
        "markdown_report": None,
        "evidence_references": [],
        "assumptions": [],
        "warnings": [],
        "errors": [],
        "execution_trace": [],
        "run_status": "initialized",
    }
