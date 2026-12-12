"""Clarity assessment, first HITL interrupt(), and unresolved-request nodes (Batch 2)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Callable

from langgraph.types import interrupt
from pydantic import ValidationError as PydanticValidationError

from app.core.exceptions import AppValidationError
from app.graph.state import AgentState
from app.models.clarification import ClarificationAnswerPayload
from app.models.requests import HiringRequest
from app.services.llm.factory import ScoutLLMClient

logger = logging.getLogger("talent_market_scout.graph.clarity_node")


def make_assess_clarity_node(
    llm_client: ScoutLLMClient,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create the clarity-assessment node bound to the injected LLM client."""

    def assess_clarity_node(state: AgentState) -> dict[str, Any]:
        run_id = state.get("run_id", "unknown")
        normalized = state.get("normalized_request")
        if not normalized:
            raise AppValidationError("Cannot assess clarity before request normalization.")

        request = HiringRequest.model_validate(normalized)
        history = list(state.get("clarification_history") or [])
        assessment = llm_client.assess_clarity(request=request, clarification_history=history)
        now = datetime.now(timezone.utc).isoformat()

        logger.info(
            "Run %s clarity assessment: is_clear=%s, questions=%d (round=%d).",
            run_id,
            assessment.is_clear,
            len(assessment.questions),
            state.get("clarification_round", 0),
        )

        return {
            "is_request_clear": assessment.is_clear,
            "clarity_reason": assessment.reason,
            "clarification_questions": assessment.questions,
            "missing_information": assessment.missing_information,
            "run_status": "clarity_assessed",
            "execution_trace": [
                {
                    "node": "assess_clarity",
                    "status": "completed",
                    "timestamp": now,
                    "summary": (
                        "Request is sufficiently clear; skipping clarification."
                        if assessment.is_clear
                        else f"Request is ambiguous ({len(assessment.questions)} question(s) prepared)."
                    ),
                }
            ],
        }

    return assess_clarity_node


def clarify_with_user_node(state: AgentState) -> dict[str, Any]:
    """First HITL pause using LangGraph ``interrupt()``.

    Important LangGraph replay semantics:
    When ``Command(resume=...)`` resumes this node, LangGraph replays the node
    from the top and returns the resumed value from ``interrupt(...)``. Therefore,
    NO non-idempotent side effects occur before ``interrupt(...)``; trace events
    and state updates are returned only once the user's validated answers arrive.
    """
    current_round = int(state.get("clarification_round", 0))
    next_round = current_round + 1
    questions = list(state.get("clarification_questions") or [])
    reason = state.get("clarity_reason") or "Additional details are needed to plan the search."
    missing_info = list(state.get("missing_information") or [])

    requested_at = datetime.now(timezone.utc).isoformat()

    # Genuine LangGraph human-in-the-loop pause on the active thread
    resume_payload = interrupt(
        {
            "type": "clarification",
            "round": next_round,
            "questions": questions,
            "reason": reason,
            "missing_information": missing_info,
        }
    )

    try:
        validated_answers = ClarificationAnswerPayload.model_validate(resume_payload)
    except PydanticValidationError as exc:
        raise AppValidationError(
            "Invalid clarification answers provided.",
            details={"errors": exc.errors()},
        ) from exc

    if len(validated_answers.answers) != len(questions):
        raise AppValidationError(
            f"Expected {len(questions)} clarification answer(s), received {len(validated_answers.answers)}.",
            details={
                "expected_count": len(questions),
                "received_count": len(validated_answers.answers),
            },
        )

    resumed_at = datetime.now(timezone.utc).isoformat()
    existing_answers = list(state.get("clarification_answers") or [])
    existing_history = list(state.get("clarification_history") or [])

    updated_history = existing_history + [
        {
            "round": next_round,
            "questions": questions,
            "answers": validated_answers.answers,
        }
    ]

    return {
        "clarification_round": next_round,
        "clarification_answers": existing_answers + validated_answers.answers,
        "clarification_history": updated_history,
        "run_status": "clarification_received",
        "execution_trace": [
            {
                "node": "clarify_with_user",
                "status": "paused",
                "timestamp": requested_at,
                "summary": f"Paused for clarification round {next_round} ({len(questions)} question(s)).",
            },
            {
                "node": "clarify_with_user",
                "status": "resumed",
                "timestamp": resumed_at,
                "summary": f"Resumed round {next_round} with {len(validated_answers.answers)} user answer(s).",
            },
        ],
    }


def make_mark_unresolved_node(
    max_clarification_rounds: int,
) -> Callable[[AgentState], dict[str, Any]]:
    """Gracefully terminate when ambiguity remains unresolved after the round cap."""

    def mark_unresolved_node(state: AgentState) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        warning_msg = (
            f"Hiring request remained ambiguous after {max_clarification_rounds} "
            "clarification round(s). Please submit a more specific role and location."
        )
        logger.info("Run %s ended unresolved after %d rounds.", state.get("run_id"), max_clarification_rounds)
        return {
            "run_status": "needs_refinement",
            "warnings": [warning_msg],
            "execution_trace": [
                {
                    "node": "mark_unresolved",
                    "status": "completed",
                    "timestamp": now,
                    "summary": warning_msg,
                }
            ],
        }

    return mark_unresolved_node
