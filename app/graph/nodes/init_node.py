"""Minimal initialization node for Batch 1 graph compilation and smoke testing."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from app.core.exceptions import AppValidationError
from app.graph.state import AgentState
from app.models.requests import HiringRequest

logger = logging.getLogger("talent_market_scout.graph.init_node")


def initialize_run_node(state: AgentState) -> dict[str, Any]:
    """Validate and normalize the incoming hiring request into graph state.

    Batch 1 intentionally stops after initialization (no simulated clarification,
    job search, or market analysis). Batch 2 connects this node to the LLM
    clarity assessment and ``interrupt()`` workflow.
    """
    run_id = state.get("run_id", "unknown")
    raw_request = state.get("original_request") or {}
    started_at = datetime.now(timezone.utc).isoformat()

    try:
        validated = HiringRequest.model_validate(raw_request)
    except PydanticValidationError as exc:
        logger.warning("Run %s failed HiringRequest validation.", run_id)
        raise AppValidationError(
            "Invalid hiring request.",
            details={"errors": exc.errors()},
        ) from exc

    logger.info(
        "Initialized run %s for role='%s', location='%s'.",
        run_id,
        validated.role,
        validated.location,
    )

    return {
        "normalized_request": validated.model_dump(mode="json"),
        "run_status": "initialized",
        "execution_trace": [
            {
                "node": "initialize_run",
                "status": "completed",
                "timestamp": started_at,
                "summary": f"Validated hiring request for {validated.role} in {validated.location}.",
            }
        ],
    }
