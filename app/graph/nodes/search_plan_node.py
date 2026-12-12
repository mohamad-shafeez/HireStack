"""Search-plan generation, second HITL approval interrupt(), and terminal status nodes (Batch 2)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Callable

from langgraph.types import interrupt
from pydantic import ValidationError as PydanticValidationError

from app.core.config import Settings
from app.core.exceptions import AppValidationError
from app.graph.state import AgentState
from app.models.requests import HiringRequest
from app.models.search import SearchPlan, SearchPlanDecisionPayload, SearchPlanStatus
from app.services.llm.factory import ScoutLLMClient

logger = logging.getLogger("talent_market_scout.graph.search_plan_node")


def make_generate_search_plan_node(
    llm_client: ScoutLLMClient,
    settings: Settings,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create the search-plan generation node bound to the LLM client and config defaults."""

    def generate_search_plan_node(state: AgentState) -> dict[str, Any]:
        run_id = state.get("run_id", "unknown")
        normalized = state.get("normalized_request")
        if not normalized:
            raise AppValidationError("Cannot generate a search plan without a validated request.")

        request = HiringRequest.model_validate(normalized)
        history = list(state.get("clarification_history") or [])

        plan = llm_client.generate_search_plan(
            request=request,
            clarification_history=history,
            default_date_range_days=settings.search_date_range_days,
            default_target_postings=settings.target_postings,
        )
        validated_plan = SearchPlan.model_validate(plan)
        now = datetime.now(timezone.utc).isoformat()

        logger.info(
            "Run %s generated search plan: primary_title='%s', location='%s', target=%d.",
            run_id,
            validated_plan.primary_title,
            validated_plan.location,
            validated_plan.target_postings,
        )

        return {
            "search_plan": validated_plan.model_dump(mode="json"),
            "search_plan_status": SearchPlanStatus.PENDING.value,
            "run_status": "search_plan_generated",
            "execution_trace": [
                {
                    "node": "generate_search_plan",
                    "status": "completed",
                    "timestamp": now,
                    "summary": (
                        f"Generated search plan for '{validated_plan.primary_title}' "
                        f"in '{validated_plan.location}' ({validated_plan.date_range_days}d, "
                        f"target {validated_plan.target_postings})."
                    ),
                }
            ],
        }

    return generate_search_plan_node


def approve_search_plan_node(state: AgentState) -> dict[str, Any]:
    """Second HITL pause using LangGraph ``interrupt()`` for search-plan approval.

    No non-idempotent side effects occur before ``interrupt(...)`` so replay on
    ``Command(resume=...)`` is completely safe.
    """
    current_plan = state.get("search_plan")
    if not current_plan:
        raise AppValidationError("No search plan is available for approval.")

    requested_at = datetime.now(timezone.utc).isoformat()

    decision_payload = interrupt(
        {
            "type": "search_plan_approval",
            "search_plan": current_plan,
        }
    )

    try:
        decision = SearchPlanDecisionPayload.model_validate(decision_payload)
    except PydanticValidationError as exc:
        raise AppValidationError(
            "Invalid search-plan approval decision.",
            details={"errors": exc.errors()},
        ) from exc

    decided_at = datetime.now(timezone.utc).isoformat()
    trace_events: list[dict[str, Any]] = [
        {
            "node": "approve_search_plan",
            "status": "paused",
            "timestamp": requested_at,
            "summary": "Paused for human review of the generated search plan.",
        }
    ]

    if decision.action == "reject":
        reason = decision.reason or "User rejected the proposed search plan."
        trace_events.append(
            {
                "node": "approve_search_plan",
                "status": "rejected",
                "timestamp": decided_at,
                "summary": f"Search plan rejected: {reason}",
            }
        )
        return {
            "search_plan_status": SearchPlanStatus.REJECTED.value,
            "search_plan_rejection_reason": reason,
            "run_status": "search_plan_rejected",
            "execution_trace": trace_events,
        }

    # Action is "approve" (with or without edits)
    if decision.edited_plan is not None:
        validated_edited = SearchPlan.model_validate(decision.edited_plan)
        trace_events.append(
            {
                "node": "approve_search_plan",
                "status": "edited",
                "timestamp": decided_at,
                "summary": (
                    f"User edited search plan to '{validated_edited.primary_title}' "
                    f"in '{validated_edited.location}'."
                ),
            }
        )
        trace_events.append(
            {
                "node": "approve_search_plan",
                "status": "approved",
                "timestamp": decided_at,
                "summary": "Edited search plan approved by user.",
            }
        )
        return {
            "search_plan": validated_edited.model_dump(mode="json"),
            "search_plan_status": SearchPlanStatus.EDITED.value,
            "run_status": "search_plan_approved",
            "execution_trace": trace_events,
        }

    trace_events.append(
        {
            "node": "approve_search_plan",
            "status": "approved",
            "timestamp": decided_at,
            "summary": "Proposed search plan approved as-is by user.",
        }
    )
    return {
        "search_plan_status": SearchPlanStatus.APPROVED.value,
        "run_status": "search_plan_approved",
        "execution_trace": trace_events,
    }


def mark_search_ready_node(state: AgentState) -> dict[str, Any]:
    """Explicit Batch 2 terminal node marking the approved plan ready for Batch 3 fetching."""
    now = datetime.now(timezone.utc).isoformat()
    plan = state.get("search_plan") or {}
    return {
        "run_status": "ready_for_search",
        "execution_trace": [
            {
                "node": "mark_search_ready",
                "status": "completed",
                "timestamp": now,
                "summary": (
                    f"Search plan finalized for '{plan.get('primary_title', 'role')}' "
                    f"in '{plan.get('location', 'location')}'. Ready for Batch 3 job search."
                ),
            }
        ],
    }


def mark_plan_rejected_node(state: AgentState) -> dict[str, Any]:
    """Graceful terminal node when the user rejects the search plan."""
    now = datetime.now(timezone.utc).isoformat()
    reason = state.get("search_plan_rejection_reason") or "Search plan rejected by user."
    return {
        "run_status": "search_plan_rejected",
        "warnings": [f"Search plan rejected: {reason}"],
        "execution_trace": [
            {
                "node": "mark_plan_rejected",
                "status": "completed",
                "timestamp": now,
                "summary": "Workflow ended gracefully after search plan rejection.",
            }
        ],
    }
