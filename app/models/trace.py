"""Typed Glass-Box LangGraph execution trace event schema (Feature C)."""

from __future__ import annotations

import hashlib
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

TraceStatus = Literal["completed", "interrupted", "resumed", "failed", "skipped"]


def build_trace_event_id(
    *,
    run_id: str,
    sequence: int,
    node_name: str,
    event_type: str,
    batch_id: Optional[str] = None,
) -> str:
    """Create a deterministic, replay-safe trace event identifier."""
    seed = f"{run_id}|{sequence}|{node_name}|{event_type}|{batch_id or ''}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    return f"evt_{sequence:04d}_{digest}"


class TraceEvent(BaseModel):
    """Single real execution event captured from LangGraph stream updates."""

    event_id: str = Field(..., min_length=1, description="Stable deterministic event identifier.")
    run_id: str = Field(..., min_length=1, description="HireStack research run identifier.")
    thread_id: str = Field(..., min_length=1, description="LangGraph thread identifier.")
    sequence: int = Field(..., ge=1, description="1-based chronological sequence number within the run.")
    event_type: str = Field(
        ...,
        min_length=1,
        description=(
            "Semantic event category (e.g., node_executed, interrupt_requested, "
            "interrupt_resumed, tool_call, search_expansion, batch_dispatch, "
            "analysis_worker, report_generated, run_completed, run_failed)."
        ),
    )
    node_name: str = Field(..., min_length=1, description="Actual LangGraph node name or runtime boundary.")
    timestamp_utc: str = Field(..., min_length=1, description="ISO-8601 UTC timestamp recorded at execution.")
    status: TraceStatus = Field(..., description="Observed execution outcome for this event.")
    duration_ms: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Measured wall-clock elapsed duration in milliseconds when available; None if unavailable.",
    )
    state_changes: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Sanitized before/after diffs of safe workflow state fields.",
    )
    summary: str = Field(..., min_length=1, description="Concise, sanitized human-readable event summary.")
    batch_id: Optional[str] = Field(
        default=None,
        description="Associated parallel analysis batch_id when emitted by a Send worker.",
    )
    posting_ids: list[str] = Field(
        default_factory=list,
        description="Bounded preview list of associated posting_ids where applicable.",
    )
