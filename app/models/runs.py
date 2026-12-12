"""Safe public API response schemas for research run lifecycle endpoints."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from app.models.analysis import TitleWorkModeSlice
from app.models.market_brief import JobDescriptionOutput, MarketBrief
from app.models.postings import JobPosting
from app.models.search import SearchPlan
from app.models.trace import TraceEvent


class RunStateResponse(BaseModel):
    """Safe public projection of a LangGraph research run's current state."""

    run_id: str = Field(..., description="Unique run and LangGraph thread identifier.")
    status: str = Field(
        ...,
        description=(
            "Current workflow status: waiting_for_clarification, "
            "waiting_for_search_plan_approval, ready_for_search, "
            "search_completed, search_completed_with_limitations, search_failed, "
            "analysis_completed, analysis_completed_with_limitations, analysis_failed, "
            "generated, generated_with_fallback, generated_with_limitations, report_failed, "
            "needs_refinement, search_plan_rejected, or initialized."
        ),
    )
    interruption_type: Optional[Literal["clarification", "search_plan_approval"]] = Field(
        default=None,
        description="Active LangGraph interrupt type when the run is paused.",
    )
    clarification_questions: list[str] = Field(
        default_factory=list,
        description="Active 1-3 clarification questions when paused for clarification.",
    )
    clarification_round: int = Field(default=0, ge=0)
    max_clarification_rounds: int = Field(default=2, ge=1)
    clarity_reason: Optional[str] = Field(default=None)
    missing_information: list[str] = Field(default_factory=list)
    search_plan: Optional[SearchPlan] = Field(default=None)
    search_plan_status: Optional[str] = Field(default=None)

    # --- Batch 3 real job search metrics & collected postings ---
    search_status: Optional[str] = Field(default=None)
    fetched_posting_count: int = Field(default=0, ge=0)
    total_unique_postings: int = Field(default=0, ge=0)
    duplicate_count: int = Field(default=0, ge=0)
    irrelevant_count: int = Field(default=0, ge=0)
    expansion_attempt_count: int = Field(default=0, ge=0)
    max_search_expansions: int = Field(default=2, ge=0)
    executed_search_queries: list[str] = Field(default_factory=list)
    search_limitations: list[str] = Field(default_factory=list)
    collected_postings: list[JobPosting] = Field(
        default_factory=list,
        description="Normalized, deduplicated, relevant postings collected during Batch 3.",
    )

    # --- Batch 4 parallel market analysis progress & metadata ---
    analysis_status: Optional[str] = Field(default=None)
    analysis_total_batches: int = Field(default=0, ge=0)
    analysis_completed_batches: int = Field(default=0, ge=0)
    analysis_failed_batches: int = Field(default=0, ge=0)
    skill_extraction_coverage_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    analysis_limitations: list[str] = Field(default_factory=list)
    hiring_outlook: Optional[dict[str, Any]] = Field(default=None)

    # --- Batch 5 final MarketBrief, preferences, Feature A & Feature B ---
    effective_currency: Optional[str] = Field(default=None)
    report_status: Optional[str] = Field(default=None)
    generation_mechanism: Optional[str] = Field(default=None)
    market_brief_available: bool = Field(default=False)
    market_brief: Optional[MarketBrief] = Field(default=None)
    title_and_work_mode_breakdown: list[TitleWorkModeSlice] = Field(default_factory=list)
    job_description: Optional[JobDescriptionOutput] = Field(default=None)

    # --- Batch 6 Feature C Glass-Box Execution Trace ---
    trace_events: list[TraceEvent] = Field(
        default_factory=list,
        description="Typed, sanitized Glass-Box execution trace events captured from LangGraph.",
    )

    message: str = Field(..., description="Human-readable status summary for the UI.")
    warnings: list[str] = Field(default_factory=list)
    execution_trace: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Raw node-level execution trace dicts recorded in AgentState.",
    )
